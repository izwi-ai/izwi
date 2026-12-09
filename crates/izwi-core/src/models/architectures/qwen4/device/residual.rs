//! The gated residual and the PLE n-gram memory on the device, F32 (the
//! host modules' maths: `residual.rs`, `ple.rs`).

use candle_core::{DType, Device, Tensor, D};

use super::super::checkpoint::{layer_prefix, Qwen4Checkpoint};
use super::super::config::Qwen4Config;
use super::super::linear::KernelPhase;
use super::super::state::StateBuffer;
use super::linear::DeviceLinear;
use crate::error::{Error, Result};

/// `x * rsqrt(mean(x²) + eps) * gain` over each `group` values of each row
/// of `x` `[n, width]`; `gain` `[width / group, group]`.
pub fn rms_norm_groups(x: &Tensor, gain: &Tensor, group: usize, eps: f32) -> Result<Tensor> {
    let (n, width) = x.dims2()?;
    let x = x.reshape((n, width / group, group))?;
    let inverse = (x.sqr()?.mean_keepdim(D::Minus1)? + eps as f64)?
        .sqrt()?
        .recip()?;
    Ok(x.broadcast_mul(&inverse)?
        .broadcast_mul(gain)?
        .reshape((n, width))?)
}

pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::sigmoid(x)?)
}

/// A zero-centred gain `1 + w` of `{name}` (`[width]`) as `[width / group, group]` F32.
pub(super) fn gain(
    checkpoint: &Qwen4Checkpoint,
    name: &str,
    width: usize,
    group: usize,
    device: &Device,
) -> Result<Tensor> {
    let values = checkpoint
        .host_f32(name, &[width])?
        .into_iter()
        .map(|w| 1.0 + w)
        .collect::<Vec<_>>();
    Ok(Tensor::from_vec(values, (width / group, group), device)?)
}

pub struct DeviceResidual {
    norm: Tensor,
    /// `norm` as `[streams * hidden]`, for the fused kernels.
    gain: Tensor,
    /// `[rank (+ streams), streams * hidden]`: the low-rank down rows, then
    /// the inject rows.
    down: DeviceLinear,
    /// `[streams * hidden, rank]`.
    up: DeviceLinear,
    rank: usize,
    inject: bool,
    streams: usize,
    hidden: usize,
    eps: f32,
    /// Whether decode steps may run `kernels::cuda::gated_residual` (a CUDA
    /// load whose geometry the kernels take, with [`FUSED_RESIDUAL_ENV`]
    /// on); they do once the load's device check has passed.
    fused: bool,
}

/// Any false value keeps the gated residual on tensor operators on CUDA.
pub const FUSED_RESIDUAL_ENV: &str = "IZWI_QWEN4_FUSED_RESIDUAL";

/// Whether [`FUSED_RESIDUAL_ENV`] lets the fused kernels serve.
pub fn fused_residual_requested() -> bool {
    crate::env::flag_or(FUSED_RESIDUAL_ENV, true)
}

/// What a sublayer reads and how its output goes back.
pub struct Mixed {
    /// `[n, hidden]` in the dtype the caller asked for.
    pub input: Tensor,
    /// `[n, streams]` F32; `None` for the final mixer.
    pub inject: Option<Tensor>,
}

impl DeviceResidual {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        prefix: &str,
        inject: bool,
        device: &Device,
    ) -> Result<Self> {
        let width = config.stream_width();
        let rank = config.residual.rank;
        let streams = config.residual.streams;
        let host = |name: &str, rows: usize| {
            checkpoint.host_f32(&format!("{prefix}.{name}.weight"), &[rows, width])
        };
        let mut down = host("input_mix_weight_down", rank)?;
        if inject {
            down.extend(host("block_inject_weight", streams)?);
        }
        let down_rows = rank + if inject { streams } else { 0 };
        let norm = gain(
            checkpoint,
            &format!("{prefix}.hc_norm.weight"),
            width,
            config.hidden,
            device,
        )?;
        let mut residual = Self {
            gain: norm.flatten_all()?,
            norm,
            down: DeviceLinear::from_host(down, down_rows, width, device, DType::F32)?,
            up: DeviceLinear::from_host(
                checkpoint.host_f32(
                    &format!("{prefix}.input_mix_weight_up.weight"),
                    &[width, rank],
                )?,
                width,
                rank,
                device,
                DType::F32,
            )?,
            rank,
            inject,
            streams,
            hidden: config.hidden,
            eps: config.rms_eps as f32,
            fused: false,
        };
        residual.fused = device.is_cuda()
            && fused_residual_requested()
            && crate::kernels::cuda::gated_residual::supported(&residual.kernel_weights());
        Ok(residual)
    }

    fn kernel_weights(&self) -> crate::kernels::cuda::gated_residual::GatedResidual<'_> {
        crate::kernels::cuda::gated_residual::GatedResidual {
            gain: &self.gain,
            down: self.down.weight(),
            up: self.up.weight(),
            streams: self.streams,
            hidden: self.hidden,
            rank: self.rank,
            eps: self.eps,
        }
    }

    /// Whether decode steps run the fused kernels.
    pub fn is_fused(&self) -> bool {
        self.fused && crate::kernels::cuda::gated_residual::enabled()
    }

    pub fn bytes(&self) -> usize {
        self.norm.elem_count() * 4 + self.down.bytes() + self.up.bytes()
    }

    /// The sublayer input (in `out`) and inject weights of the residual
    /// rows `x` (`[n, streams * hidden]` F32).
    pub fn mix(&self, x: &Tensor, phase: KernelPhase, out: DType) -> Result<Mixed> {
        let (n, width) = x.dims2()?;
        let (s, h) = (self.streams, self.hidden);
        if self.is_fused() {
            use crate::kernels::cuda::gated_residual as fused;
            let weights = self.kernel_weights();
            let (input, inject) = match phase {
                KernelPhase::Step => fused::mix(x, &weights, out)?,
                KernelPhase::Span => fused::mix_span(x, &weights, out)?,
            };
            return Ok(Mixed { input, inject });
        }
        let inv_streams = 1.0 / s as f64;
        let normed = rms_norm_groups(x, &self.norm, h, self.eps)?;
        let down = self.down.forward(&normed, phase, DType::F32)?;
        let low = (down.narrow(1, 0, self.rank)?.contiguous()? * inv_streams)?.silu()?;
        let mix = self.up.forward(&low, phase, DType::F32)?;
        let input = (sigmoid(&mix)? * &normed)?
            .reshape((n, s, h))?
            .sum(1)?
            .affine(inv_streams, 0.0)?
            .to_dtype(out)?;
        debug_assert_eq!(width, s * h);
        let inject = if self.inject {
            let raw = (down.narrow(1, self.rank, s)?.contiguous()? * inv_streams)?;
            Some((sigmoid(&raw)? * 2.0)?)
        } else {
            None
        };
        Ok(Mixed { input, inject })
    }

    /// `x_s + inject_s * out` for the rows `x` `[n, streams * hidden]`,
    /// `out` `[n, hidden]` and `inject` `[n, streams]`.
    pub fn combine(&self, x: &Tensor, out: &Tensor, inject: &Tensor) -> Result<Tensor> {
        let (n, width) = x.dims2()?;
        let (s, h) = (self.streams, self.hidden);
        if self.is_fused() {
            // One launch, the same rounded product and sum.
            return Ok(crate::kernels::cuda::gated_residual::combine(
                x, out, inject,
            )?);
        }
        let delta = inject
            .reshape((n, s, 1))?
            .broadcast_mul(&out.to_dtype(DType::F32)?.reshape((n, 1, h))?)?;
        Ok((x + delta.reshape((n, width))?)?)
    }
}

pub struct DevicePle {
    /// `[streams * hidden + hidden, embed]`: key rows, then value rows.
    proj: DeviceLinear,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// Tap `j` of the dilated conv, `[streams * hidden]`; tap 0 reads the
    /// oldest input.
    taps: Vec<Tensor>,
    dilation: usize,
    streams: usize,
    hidden: usize,
    eps: f32,
}

impl DevicePle {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        layer: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let p = &config.ple;
        let l = format!("{}.ple", layer_prefix(layer));
        let width = config.stream_width();
        let h = config.hidden;
        let conv =
            checkpoint.host_f32(&format!("{l}.conv1d.weight"), &[width, 1, p.conv_kernel])?;
        let taps = (0..p.conv_kernel)
            .map(|j| {
                let tap = (0..width)
                    .map(|c| conv[c * p.conv_kernel + j])
                    .collect::<Vec<_>>();
                Ok(Tensor::from_vec(tap, width, device)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            proj: DeviceLinear::stacked(
                checkpoint,
                &[
                    (&format!("{l}.key_proj.weight"), width),
                    (&format!("{l}.value_proj.weight"), h),
                ],
                p.embed_dim,
                device,
                dtype,
            )?,
            norm_key: gain(
                checkpoint,
                &format!("{l}.norm_key.weight"),
                width,
                h,
                device,
            )?,
            norm_query: gain(
                checkpoint,
                &format!("{l}.norm_query.weight"),
                width,
                h,
                device,
            )?,
            norm_conv: gain(
                checkpoint,
                &format!("{l}.norm_conv.weight"),
                width,
                h,
                device,
            )?,
            taps,
            dilation: p.conv_dilation,
            streams: config.residual.streams,
            hidden: h,
            eps: config.rms_eps as f32,
        })
    }

    pub fn bytes(&self) -> usize {
        self.proj.bytes()
            + (3 * self.norm_key.elem_count() + self.taps.len() * self.streams * self.hidden) * 4
    }

    fn history_len(&self) -> usize {
        (self.taps.len() - 1) * self.dilation
    }

    /// The PLE output `[n, streams * hidden]` F32 for one sequence's residual
    /// rows `x` (F32) and n-gram embeddings `e` `[n, embed]`; `history` is
    /// read and replaced.
    pub fn forward(
        &self,
        x: &Tensor,
        e: &Tensor,
        history: &mut StateBuffer,
        phase: KernelPhase,
    ) -> Result<Tensor> {
        self.run(x, e, history, phase, None)
    }

    /// [`Self::forward`], also returning the history after each row but the
    /// last (a speculative span's rollback points).
    pub fn forward_recording(
        &self,
        x: &Tensor,
        e: &Tensor,
        history: &mut StateBuffer,
        phase: KernelPhase,
    ) -> Result<(Tensor, Vec<StateBuffer>)> {
        let mut snapshots = Vec::new();
        let out = self.run(x, e, history, phase, Some(&mut snapshots))?;
        Ok((out, snapshots))
    }

    fn run(
        &self,
        x: &Tensor,
        e: &Tensor,
        history: &mut StateBuffer,
        phase: KernelPhase,
        snapshots: Option<&mut Vec<StateBuffer>>,
    ) -> Result<Tensor> {
        let (n, width) = x.dims2()?;
        let (s, h) = (self.streams, self.hidden);
        let past = self.history_len();
        if history.len() != past * width {
            return Err(Error::InferenceError(
                "the PLE history does not match the layer".into(),
            ));
        }
        let kv = self.proj.forward(e, phase, DType::F32)?;
        let key = rms_norm_groups(
            &kv.narrow(1, 0, width)?.contiguous()?,
            &self.norm_key,
            h,
            self.eps,
        )?;
        let value = kv.narrow(1, width, h)?.contiguous()?;
        let query = rms_norm_groups(x, &self.norm_query, h, self.eps)?;
        let g = (key * query)?
            .reshape((n, s, h))?
            .sum(D::Minus1)?
            .affine(1.0 / (h as f64).sqrt(), 0.0)?;
        // sign(g) * sqrt(max(|g|, 1e-6)), zero for zero.
        let magnitude = g.abs()?.maximum(1e-6)?.sqrt()?;
        let signed = g
            .gt(0.0)?
            .to_dtype(DType::F32)?
            .sub(&g.lt(0.0)?.to_dtype(DType::F32)?)?;
        let gate = sigmoid(&(magnitude * signed)?)?;
        let gated = gate
            .reshape((n, s, 1))?
            .broadcast_mul(&value.reshape((n, 1, h))?)?
            .reshape((n, width))?;
        let normed = rms_norm_groups(&gated, &self.norm_conv, h, self.eps)?;
        let padded = Tensor::cat(
            &[
                &history.tensor(x.device())?.reshape((past, width))?,
                &normed,
            ],
            0,
        )?;
        let k = self.taps.len();
        let mut conv: Option<Tensor> = None;
        for (j, tap) in self.taps.iter().enumerate() {
            // Tap j reads (k - 1 - j) * dilation back.
            let term = padded
                .narrow(0, past - (k - 1 - j) * self.dilation, n)?
                .broadcast_mul(tap)?;
            conv = Some(match conv {
                Some(sum) => (sum + term)?,
                None => term,
            });
        }
        let conv = conv.ok_or_else(|| Error::InferenceError("a PLE conv has no taps".into()))?;
        if let Some(snapshots) = snapshots {
            // The history after row t is the `past` rows that end with it.
            for t in 0..n.saturating_sub(1) {
                snapshots.push(StateBuffer::Device(
                    padded.narrow(0, t + 1, past)?.flatten_all()?.copy()?,
                ));
            }
        }
        *history = StateBuffer::Device(padded.narrow(0, n, past)?.flatten_all()?.copy()?);
        Ok((gated + conv.silu()?)?)
    }
}
