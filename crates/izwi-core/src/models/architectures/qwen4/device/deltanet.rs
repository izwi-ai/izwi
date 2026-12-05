//! Gated DeltaNet on the device.
//!
//! The four input projections run as one stacked projection over every row
//! of the forward; each sequence's rows then run the shared fused kernels
//! (`kernels::cuda::gdn`): the causal conv step and the recurrent step (decay,
//! sigmoid beta, q/k L2 norms, the delta rule and the gated RMSNorm in one
//! launch), token by token, or as one span launch where the backend has one
//! (Metal). The state stays F32 on the device.
//!
//! The kernels gate the norm with SiLU(z); Qwen4 gates it with sigmoid(z).
//! They run with z = 1 and the norm gain divided by SiLU(1), which leaves the
//! plain normed output, and the sigmoid gate is applied after.
//!
//! A geometry the kernels do not take (head widths other than 128: the test
//! fixtures) runs the host's maths on the sequence's rows.

use candle_core::{DType, Device, Tensor};

use super::super::checkpoint::{layer_prefix, Qwen4Checkpoint};
use super::super::config::{DeltaNetGeometry, OutputGate, Qwen4Config};
use super::super::deltanet::{DeltaNetCore, DeltaNetState};
use super::super::linear::KernelPhase;
use super::super::state::StateBuffer;
use super::linear::DeviceLinear;
use super::residual::sigmoid;
use crate::error::{Error, Result};
use crate::kernels::cuda::gdn::{self, GdnDecodeSpec};

/// SiLU(1): the kernels' gate at z = 1.
const SILU_ONE: f32 = 0.731_058_6;

struct Fused {
    /// `[channels, kernel]` F32.
    conv: Tensor,
    neg_a: Tensor,
    dt_bias: Tensor,
    /// The norm gain over SiLU(1), `[value_dim]` F32.
    norm: Tensor,
    /// Ones `[value_heads * value_dim]` in the trunk's dtype.
    ones: Tensor,
    spec: GdnDecodeSpec,
}

pub struct DeviceDeltaNet {
    /// `[channels + value_width + 2 * value_heads, hidden]`: qkv, z, b, a.
    in_proj: DeviceLinear,
    out_proj: DeviceLinear,
    fused: Option<Fused>,
    /// The host maths, for geometries the kernels do not take.
    core: Option<DeltaNetCore>,
    geo: DeltaNetGeometry,
    dtype: DType,
}

/// Whether the fused kernels take `geo` on `device`.
pub fn fused_supported(geo: &DeltaNetGeometry, device: &Device) -> bool {
    geo.output_gate == OutputGate::Sigmoid
        && gdn::supported(device, geo.key_dim, geo.value_dim, geo.conv_kernel)
}

impl DeviceDeltaNet {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        layer: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let geo = config.deltanet;
        let h = config.hidden;
        let x = format!("{}.linear_attn", layer_prefix(layer));
        let name = |n: &str| format!("{x}.{n}.weight");
        let in_proj = DeviceLinear::stacked(
            checkpoint,
            &[
                (&name("in_proj_qkv"), geo.conv_channels()),
                (&name("in_proj_z"), geo.value_width()),
                (&name("in_proj_b"), geo.value_heads),
                (&name("in_proj_a"), geo.value_heads),
            ],
            h,
            device,
            dtype,
        )?;
        let out_proj = DeviceLinear::stacked(
            checkpoint,
            &[(&name("out_proj"), h)],
            geo.value_width(),
            device,
            dtype,
        )?;
        let core = DeltaNetCore::load(checkpoint, config, layer)?;
        let (fused, core) = if fused_supported(&geo, device) {
            let vector = |values: &[f32]| Tensor::from_slice(values, values.len(), device);
            let norm = core.norm().iter().map(|w| w / SILU_ONE).collect::<Vec<_>>();
            let fused = Fused {
                conv: Tensor::from_slice(
                    core.conv_weight(),
                    (geo.conv_channels(), geo.conv_kernel),
                    device,
                )?,
                neg_a: vector(core.neg_a())?,
                dt_bias: vector(core.dt_bias())?,
                norm: vector(&norm)?,
                ones: Tensor::ones(geo.value_width(), dtype, device)?,
                spec: GdnDecodeSpec {
                    key_heads: geo.key_heads,
                    value_heads: geo.value_heads,
                    grouped: true,
                    norm_eps: config.rms_eps as f32,
                },
            };
            (Some(fused), None)
        } else {
            (None, Some(core))
        };
        Ok(Self {
            in_proj,
            out_proj,
            fused,
            core,
            geo,
            dtype,
        })
    }

    pub fn is_fused(&self) -> bool {
        self.fused.is_some()
    }

    /// Device bytes held (the host maths of an unfused layer are not).
    pub fn bytes(&self) -> usize {
        let tensor = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        self.in_proj.bytes()
            + self.out_proj.bytes()
            + self.fused.as_ref().map_or(0, |f| {
                tensor(&f.conv)
                    + tensor(&f.neg_a)
                    + tensor(&f.dt_bias)
                    + tensor(&f.norm)
                    + tensor(&f.ones)
            })
    }

    /// The mixer output `[rows, hidden]` (the trunk's dtype) of `input`
    /// `[rows, hidden]`, whose rows `spans[i]` belong to the sequence with
    /// state `states[i]`.
    pub fn forward(
        &self,
        input: &Tensor,
        spans: &[std::ops::Range<usize>],
        states: &mut [&mut DeltaNetState],
        phase: KernelPhase,
    ) -> Result<Tensor> {
        let geo = &self.geo;
        let (c, vw, hv) = (geo.conv_channels(), geo.value_width(), geo.value_heads);
        let proj = self.in_proj.forward(input, phase, self.dtype)?;
        let mut outputs = Vec::with_capacity(spans.len());
        for (span, state) in spans.iter().zip(states.iter_mut()) {
            let rows = proj.narrow(0, span.start, span.len())?;
            let part = |at: usize, width: usize| rows.narrow(1, at, width)?.contiguous();
            let (mixed, z, b, a) = (
                part(0, c)?,
                part(c, vw)?,
                part(c + vw, hv)?,
                part(c + vw + hv, hv)?,
            );
            let y = match (&self.fused, &self.core) {
                (Some(fused), _) => self.fused_rows(fused, &mixed, &z, &b, &a, state)?,
                (None, Some(core)) => {
                    let host = |t: &Tensor| -> Result<Vec<f32>> {
                        Ok(t.to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_device(&Device::Cpu)?
                            .to_vec1()?)
                    };
                    let n = span.len();
                    let gated = core.forward(
                        &host(&mixed)?,
                        &host(&z)?,
                        &host(&b)?,
                        &host(&a)?,
                        n,
                        state,
                        phase,
                    )?;
                    Tensor::from_vec(gated, (n, vw), &Device::Cpu)?
                        .to_dtype(self.dtype)?
                        .to_device(input.device())?
                }
                (None, None) => {
                    return Err(Error::InferenceError(
                        "a DeltaNet layer has no kernels".into(),
                    ))
                }
            };
            outputs.push(y);
        }
        let gated = if outputs.len() == 1 {
            outputs.remove(0)
        } else {
            Tensor::cat(&outputs, 0)?
        };
        self.out_proj.forward(&gated, phase, self.dtype)
    }

    /// One sequence's rows through the fused kernels: `[n, value_width]`.
    fn fused_rows(
        &self,
        fused: &Fused,
        mixed: &Tensor,
        z: &Tensor,
        b: &Tensor,
        a: &Tensor,
        state: &mut DeltaNetState,
    ) -> Result<Tensor> {
        let geo = &self.geo;
        let (c, hv, dk, dv) = (
            geo.conv_channels(),
            geo.value_heads,
            geo.key_dim,
            geo.value_dim,
        );
        let device = mixed.device();
        let n = mixed.dim(0)?;
        let history = state
            .conv
            .tensor(device)?
            .reshape((geo.conv_kernel - 1, c))?;
        let slots = [history.get(0)?, history.get(1)?, history.get(2)?];
        let mut recurrent = state.recurrent.tensor(device)?.reshape((1, hv, dk, dv))?;
        let (normed, next_history) = if n > 1 && gdn::span_supported(device) {
            let (conv, next) =
                gdn::conv_span(mixed, &fused.conv, [&slots[0], &slots[1], &slots[2]])?;
            let ones = fused
                .ones
                .unsqueeze(0)?
                .broadcast_as((n, geo.value_width()))?
                .contiguous()?;
            let (y, next_state) = gdn::recurrent_span(
                &conv,
                &ones,
                b,
                a,
                &fused.dt_bias,
                &fused.neg_a,
                &fused.norm,
                &recurrent,
                &fused.spec,
            )?;
            recurrent = next_state;
            (y, next)
        } else {
            let mut slots = slots;
            let mut rows = Vec::with_capacity(n);
            for t in 0..n {
                let (conv, next) = gdn::conv_decode(
                    &mixed.get(t)?,
                    &fused.conv,
                    [&slots[0], &slots[1], &slots[2]],
                )?;
                let (y, next_state) = gdn::recurrent_decode(
                    &conv,
                    &fused.ones,
                    &b.get(t)?,
                    &a.get(t)?,
                    &fused.dt_bias,
                    &fused.neg_a,
                    &fused.norm,
                    &recurrent,
                    &fused.spec,
                )?;
                slots = [next.get(0)?, next.get(1)?, next.get(2)?];
                recurrent = next_state;
                rows.push(y);
            }
            (Tensor::stack(&rows, 0)?, Tensor::stack(&slots, 0)?)
        };
        state.conv = StateBuffer::Device(next_history.flatten_all()?);
        state.recurrent = StateBuffer::Device(recurrent.flatten_all()?);
        let gate = sigmoid(&z.to_dtype(DType::F32)?)?;
        Ok((normed.to_dtype(DType::F32)? * gate)?.to_dtype(self.dtype)?)
    }
}
