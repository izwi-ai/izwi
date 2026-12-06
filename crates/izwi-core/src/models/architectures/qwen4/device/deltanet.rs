//! Gated DeltaNet on the device.
//!
//! The four input projections run as one stacked projection over every row
//! of the forward; each sequence's rows then run the shared fused kernels
//! (`kernels::cuda::gdn`): the causal conv step and the recurrent step (decay,
//! sigmoid beta, q/k L2 norms, the delta rule and the gated RMSNorm in one
//! launch), token by token, or as one span launch where the backend has one
//! (Metal). On CUDA a span of [`CHUNKED_MIN_ROWS`] rows or more runs the
//! causal conv over the span and the chunked delta rule instead (FLA's chunk
//! rule, `kernels::cuda`), once a load's device check has passed them. The
//! state stays F32 on the device.
//!
//! The kernels gate the norm with SiLU(z); Qwen4 gates it with sigmoid(z).
//! They run with z = 1 and the norm gain divided by SiLU(1), which leaves the
//! plain normed output, and the sigmoid gate is applied after.
//!
//! A geometry the kernels do not take (head widths other than 128: the test
//! fixtures) runs the host's maths on the sequence's rows.

use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor};

use super::super::checkpoint::{layer_prefix, Qwen4Checkpoint};
use super::super::config::{DeltaNetGeometry, OutputGate, Qwen4Config};
use super::super::deltanet::{DeltaNetCore, DeltaNetState, L2_NORM_EPS};
use super::super::linear::KernelPhase;
use super::super::state::StateBuffer;
use super::linear::DeviceLinear;
use super::residual::sigmoid;
use crate::error::{Error, Result};
use crate::kernels::cuda::gdn::{self, GdnDecodeSpec};

/// SiLU(1): the kernels' gate at z = 1.
const SILU_ONE: f32 = 0.731_058_6;

/// Spans of this many rows or more run the chunked kernels where a load has
/// switched them on; shorter ones gain nothing over the per-token kernels.
pub const CHUNKED_MIN_ROWS: usize = 32;

/// The sequence kernels a chunked span runs: the causal conv over the span
/// (`[1, n, channels]` F32 rows, `[channels, kernel]` weight, `[channels,
/// kernel - 1]` history oldest first → SiLU(conv) rows and the next history)
/// and the chunked delta rule (q and k L2-normed, unscaled, per value head;
/// log decay; post-sigmoid beta; state `[1, heads, key_dim, value_dim]`).
/// Each returns `None` for inputs it does not take.
#[derive(Clone, Copy)]
pub struct SequenceKernels {
    pub conv: fn(&Tensor, &Tensor, &Tensor) -> Option<(Tensor, Tensor)>,
    #[allow(clippy::type_complexity)]
    pub delta_rule:
        fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> Option<(Tensor, Tensor)>,
}

impl SequenceKernels {
    /// CUDA's kernels.
    pub const CUDA: Self = Self {
        conv: crate::kernels::cuda::try_qwen35_causal_conv_sequence,
        delta_rule: crate::kernels::cuda::try_chunked_deltanet_recurrence,
    };
}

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
    /// The kernels long spans run, once a load has checked them.
    chunked: Option<SequenceKernels>,
    chunked_spans: AtomicU64,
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
            chunked: None,
            chunked_spans: AtomicU64::new(0),
            core,
            geo,
            dtype,
        })
    }

    pub fn is_fused(&self) -> bool {
        self.fused.is_some()
    }

    /// Long spans of a fused layer run `kernels` (`None`: the per-token or
    /// span kernels).
    pub fn set_chunked(&mut self, kernels: Option<SequenceKernels>) {
        self.chunked = kernels.filter(|_| self.fused.is_some());
    }

    /// Spans the chunked kernels have run.
    pub fn chunked_spans(&self) -> u64 {
        self.chunked_spans.load(Ordering::Relaxed)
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
            let chunked = match (&self.fused, self.chunked) {
                (Some(fused), Some(kernels))
                    if phase == KernelPhase::Span && span.len() >= CHUNKED_MIN_ROWS =>
                {
                    self.chunked_rows(fused, kernels, &mixed, &z, &b, &a, state)?
                }
                _ => None,
            };
            let y = match chunked {
                Some(y) => {
                    self.chunked_spans.fetch_add(1, Ordering::Relaxed);
                    y
                }
                None => self.recurrent_rows(&mixed, &z, &b, &a, state, phase)?,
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

    /// [`Self::forward`] of one sequence's rows with the recurrence run one
    /// token at a time (as single steps run it), also returning the state
    /// after each row but the last (a speculative span's rollback points).
    pub fn forward_recording(
        &self,
        input: &Tensor,
        state: &mut DeltaNetState,
        phase: KernelPhase,
    ) -> Result<(Tensor, Vec<DeltaNetState>)> {
        let geo = &self.geo;
        let (c, vw, hv) = (geo.conv_channels(), geo.value_width(), geo.value_heads);
        let proj = self.in_proj.forward(input, phase, self.dtype)?;
        let n = proj.dim(0)?;
        let mut outputs = Vec::with_capacity(n);
        let mut snapshots = Vec::with_capacity(n.saturating_sub(1));
        for t in 0..n {
            let row = proj.narrow(0, t, 1)?;
            let part = |at: usize, width: usize| row.narrow(1, at, width)?.contiguous();
            outputs.push(self.recurrent_rows(
                &part(0, c)?,
                &part(c, vw)?,
                &part(c + vw, hv)?,
                &part(c + vw + hv, hv)?,
                state,
                KernelPhase::Step,
            )?);
            if t + 1 < n {
                snapshots.push(state.clone());
            }
        }
        let gated = Tensor::cat(&outputs, 0)?;
        Ok((self.out_proj.forward(&gated, phase, self.dtype)?, snapshots))
    }

    /// One sequence's rows through the recurrent kernels (or the host core):
    /// `[n, value_width]` in the trunk's dtype.
    fn recurrent_rows(
        &self,
        mixed: &Tensor,
        z: &Tensor,
        b: &Tensor,
        a: &Tensor,
        state: &mut DeltaNetState,
        phase: KernelPhase,
    ) -> Result<Tensor> {
        match (&self.fused, &self.core) {
            (Some(fused), _) => self.fused_rows(fused, mixed, z, b, a, state),
            (None, Some(core)) => {
                let host = |t: &Tensor| -> Result<Vec<f32>> {
                    Ok(t.to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_device(&Device::Cpu)?
                        .to_vec1()?)
                };
                let n = mixed.dim(0)?;
                let gated = core.forward(
                    &host(mixed)?,
                    &host(z)?,
                    &host(b)?,
                    &host(a)?,
                    n,
                    state,
                    phase,
                )?;
                Ok(
                    Tensor::from_vec(gated, (n, self.geo.value_width()), &Device::Cpu)?
                        .to_dtype(self.dtype)?
                        .to_device(mixed.device())?,
                )
            }
            (None, None) => Err(Error::InferenceError(
                "a DeltaNet layer has no kernels".into(),
            )),
        }
    }

    /// One sequence's span through `kernels`: `[n, value_width]`, or `None`
    /// (the state untouched) when they do not take its tensors.
    #[allow(clippy::too_many_arguments)]
    fn chunked_rows(
        &self,
        fused: &Fused,
        kernels: SequenceKernels,
        mixed: &Tensor,
        z: &Tensor,
        b: &Tensor,
        a: &Tensor,
        state: &mut DeltaNetState,
    ) -> Result<Option<Tensor>> {
        let geo = &self.geo;
        let (c, hk, hv, dk, dv) = (
            geo.conv_channels(),
            geo.key_heads,
            geo.value_heads,
            geo.key_dim,
            geo.value_dim,
        );
        let kw = hk * dk;
        let n = mixed.dim(0)?;
        let device = mixed.device();
        let history = state
            .conv
            .tensor(device)?
            .reshape((geo.conv_kernel - 1, c))?
            .t()?
            .contiguous()?;
        let input = mixed
            .to_dtype(DType::F32)?
            .contiguous()?
            .reshape((1, n, c))?;
        let Some((conv, next_history)) = (kernels.conv)(&input, &fused.conv, &history) else {
            return Ok(None);
        };
        let conv = conv.reshape((n, c))?;
        let l2 = |t: Tensor| -> Result<Tensor> {
            let norm = (t.sqr()?.sum_keepdim(2)? + f64::from(L2_NORM_EPS))?.sqrt()?;
            Ok(t.broadcast_div(&norm)?)
        };
        // Value head j reads key head j / (value_heads / key_heads).
        let expand = |t: Tensor| -> Result<Tensor> {
            Ok(t.unsqueeze(2)?
                .broadcast_as((n, hk, hv / hk, dk))?
                .reshape((1, n, hv, dk))?
                .contiguous()?)
        };
        let heads = |at: usize| -> Result<Tensor> {
            expand(l2(conv
                .narrow(1, at, kw)?
                .contiguous()?
                .reshape((n, hk, dk))?)?)
        };
        let (q, k) = (heads(0)?, heads(kw)?);
        let v = conv
            .narrow(1, 2 * kw, hv * dv)?
            .contiguous()?
            .reshape((1, n, hv, dv))?;
        // g = -exp(A_log) * softplus(a + dt_bias), softplus without overflow;
        // beta = sigmoid(b).
        let gate_in = a.to_dtype(DType::F32)?.broadcast_add(&fused.dt_bias)?;
        let softplus = (gate_in.relu()? + (gate_in.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
        let g = softplus
            .broadcast_mul(&fused.neg_a)?
            .contiguous()?
            .reshape((1, n, hv))?;
        let beta = sigmoid(&b.to_dtype(DType::F32)?)?
            .contiguous()?
            .reshape((1, n, hv))?;
        let initial = state.recurrent.tensor(device)?.reshape((1, hv, dk, dv))?;
        let Some((out, next)) = (kernels.delta_rule)(&q, &k, &v, &g, &beta, &initial) else {
            return Ok(None);
        };
        let out = out.contiguous()?.reshape((n * hv, dv))?;
        let normed = (candle_nn::ops::rms_norm(&out, &fused.norm, fused.spec.norm_eps)?
            * f64::from(SILU_ONE))?;
        let gate = sigmoid(&z.to_dtype(DType::F32)?)?.reshape((n * hv, dv))?;
        let gated = (normed * gate)?.reshape((n, hv * dv))?;
        // Copied out of the kernels' packed outputs, so the span's outputs
        // are not kept alive with the state.
        state.conv = StateBuffer::Device(next_history.t()?.contiguous()?.flatten_all()?.copy()?);
        state.recurrent = StateBuffer::Device(next.flatten_all()?.copy()?);
        Ok(Some(gated.to_dtype(self.dtype)?))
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
