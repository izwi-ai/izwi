//! A gated multi-stream residual for decode steps, in four launches.
//!
//! A model whose residual is several streams per token (Qwen4's gated
//! residual) reads each sublayer's input as a gated mix of the normed streams
//! and writes the sublayer's output back into each stream with its own
//! weight:
//!
//! ```text
//! normed = x * inv_rms(stream) * gain
//! y      = normed @ downᵀ                     [rank (+ streams)]
//! low    = silu(y[..rank] / streams)
//! inject = 2 * sigmoid(y[rank..] / streams)   (a layer that writes back)
//! input  = mean over streams of sigmoid(low @ upᵀ) * normed
//! next   = x_s + inject_s * out
//! ```
//!
//! Composed from tensor operators that is about two dozen small kernels and
//! two tile GEMMs a sublayer, and on a decode step the launches cost more
//! than the arithmetic. `gated_residual.cu` runs it as [`mix`] (three
//! launches: the stream norms, the down projection with its activations, the
//! up projection with the gate and the stream mean) and [`combine`] (one).
//! Every row's arithmetic is its own, in a fixed order, so a row has the same
//! bits alone or beside others; calls of more than [`MAX_ROWS`] rows split
//! into launches of that many.
//!
//! A long span (prefill) keeps its two projections on the tile GEMMs, which
//! is where a few hundred rows belong, and runs what lies between them in
//! three launches ([`mix_span`]): the norm applied, the down projection's
//! activations, and the gate with the stream mean.
//!
//! [`reference_mix`] and [`reference_combine`] are the same sums on the
//! host. [`verify`] holds the device kernels to them and checks every row's
//! bits at several row counts before [`verify_and_enable`] lets a caller in.

use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::{DType, Device, Result, Tensor};

/// Most rows one launch takes.
pub const MAX_ROWS: usize = 32;
/// Rows of the small accumulator file (`_r8` kernels).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const SMALL_ROWS: usize = 8;
/// Most streams the kernels take.
pub const MAX_STREAMS: usize = 8;
const CHUNK: usize = 8;
const LANES: usize = 32;
const NORM_THREADS: usize = 256;

/// One sublayer's residual weights, all F32 on one device.
#[derive(Debug, Clone, Copy)]
pub struct GatedResidual<'a> {
    /// `[streams * hidden]`: the norm's gain.
    pub gain: &'a Tensor,
    /// `[rank (+ streams), streams * hidden]`: the low-rank down rows, then
    /// the inject rows of a layer that writes back.
    pub down: &'a Tensor,
    /// `[streams * hidden, rank]`.
    pub up: &'a Tensor,
    pub streams: usize,
    pub hidden: usize,
    pub rank: usize,
    pub eps: f32,
}

/// `(rows, channels)` of a checked [`mix`] call; `channels` is `down`'s rows.
fn validate(x: &Tensor, w: &GatedResidual<'_>, out: DType) -> Result<(usize, usize)> {
    let width = w.streams * w.hidden;
    let (n, x_width) = x.dims2()?;
    let (channels, down_width) = w.down.dims2()?;
    let same = |t: &Tensor| t.device().same_device(x.device()) && t.dtype() == DType::F32;
    let shapes = x_width == width
        && down_width == width
        && w.gain.dims() == [width]
        && w.up.dims() == [width, w.rank]
        && (channels == w.rank || channels == w.rank + w.streams);
    let geometry = n > 0
        && w.streams > 0
        && w.streams <= MAX_STREAMS
        && w.hidden > 0
        && w.hidden.is_multiple_of(CHUNK)
        && w.rank > 0
        && w.rank.is_multiple_of(CHUNK)
        && width * channels.max(w.rank) <= i32::MAX as usize;
    if !(shapes
        && geometry
        && x.dtype() == DType::F32
        && same(w.gain)
        && same(w.down)
        && same(w.up)
        && matches!(out, DType::F32 | DType::F16 | DType::BF16))
    {
        candle_core::bail!(
            "invalid gated residual contract: x {:?} {:?}, gain {:?}, down {:?}, up {:?}, streams {}, hidden {}, rank {}, output {out:?}",
            x.dims(),
            x.dtype(),
            w.gain.dims(),
            w.down.dims(),
            w.up.dims(),
            w.streams,
            w.hidden,
            w.rank
        )
    }
    Ok((n, channels))
}

/// Whether [`mix`] takes these weights (their geometry, not their device).
pub fn supported(w: &GatedResidual<'_>) -> bool {
    w.streams > 0
        && w.streams <= MAX_STREAMS
        && w.hidden.is_multiple_of(CHUNK)
        && w.rank.is_multiple_of(CHUNK)
        && w.hidden > 0
        && w.rank > 0
        && [w.gain, w.down, w.up]
            .iter()
            .all(|t| t.dtype() == DType::F32)
}

/// The sublayer input `[n, hidden]` in `out` and, for a layer that writes
/// back, the inject weights `[n, streams]` F32, of the residual rows `x`
/// (`[n, streams * hidden]` F32): the CUDA kernels on CUDA, the reference on
/// the CPU.
pub fn mix(x: &Tensor, w: &GatedResidual<'_>, out: DType) -> Result<(Tensor, Option<Tensor>)> {
    let (n, channels) = validate(x, w, out)?;
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() {
        return cuda_impl::mix(x, w, out, n, channels);
    }
    let _ = (n, channels);
    if !x.device().is_cpu() {
        candle_core::bail!("the gated residual kernels run on CUDA, and their reference on the CPU")
    }
    reference_mix(x, w, out)
}

/// [`mix`] for a span of rows: the same sublayer with its two projections on
/// the tile GEMMs (whose reduction order follows the row count, as a span's
/// may) and the rest in four launches. On the CPU, the reference.
pub fn mix_span(x: &Tensor, w: &GatedResidual<'_>, out: DType) -> Result<(Tensor, Option<Tensor>)> {
    let (n, channels) = validate(x, w, out)?;
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() {
        return cuda_impl::mix_span(x, w, out, n, channels);
    }
    let _ = (n, channels);
    if !x.device().is_cpu() {
        candle_core::bail!("the gated residual kernels run on CUDA, and their reference on the CPU")
    }
    reference_mix(x, w, out)
}

/// `x_s + inject_s * out`: `x` `[n, streams * hidden]` F32, `out`
/// `[n, hidden]` (F32, F16 or BF16), `inject` `[n, streams]` F32.
pub fn combine(x: &Tensor, out: &Tensor, inject: &Tensor) -> Result<Tensor> {
    let (n, width) = x.dims2()?;
    let (on, hidden) = out.dims2()?;
    let (inn, streams) = inject.dims2()?;
    if on != n
        || inn != n
        || n == 0
        || streams * hidden != width
        || x.dtype() != DType::F32
        || inject.dtype() != DType::F32
        || !matches!(out.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || !out.device().same_device(x.device())
        || !inject.device().same_device(x.device())
    {
        candle_core::bail!(
            "invalid gated residual combine: x {:?} {:?}, out {:?} {:?}, inject {:?} {:?}",
            x.dims(),
            x.dtype(),
            out.dims(),
            out.dtype(),
            inject.dims(),
            inject.dtype()
        )
    }
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() {
        return cuda_impl::combine(x, out, inject, n, streams, hidden);
    }
    if !x.device().is_cpu() {
        candle_core::bail!("the gated residual kernels run on CUDA, and their reference on the CPU")
    }
    reference_combine(x, out, inject)
}

fn host_f32(tensor: &Tensor) -> Result<Vec<f32>> {
    tensor
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

/// Warps of the down kernel's block: the segments of a channel's weight row.
const SEGMENTS: usize = 8;

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// A warp's dot of `a` and `w`: lane `l` sums the fmaf chains of its 8-wide
/// chunks (`8l`, `8l + 256`, ...), then the xor butterfly over the lanes.
fn warp_dot(len: usize, product: impl Fn(usize) -> (f32, f32)) -> f32 {
    let mut lanes = [0f32; LANES];
    for (lane, total) in lanes.iter_mut().enumerate() {
        let mut acc = 0f32;
        let mut k0 = lane * CHUNK;
        while k0 < len {
            let mut part = 0f32;
            for k in k0..k0 + CHUNK {
                let (a, b) = product(k);
                part = a.mul_add(b, part);
            }
            acc += part;
            k0 += LANES * CHUNK;
        }
        *total = acc;
    }
    let mut offset = LANES / 2;
    while offset > 0 {
        let previous = lanes;
        for (lane, total) in lanes.iter_mut().enumerate() {
            *total = previous[lane] + previous[lane ^ offset];
        }
        offset /= 2;
    }
    lanes[0]
}

/// `1 / sqrt(mean(group²) + eps)` in the norm kernel's order: 256 strided
/// partial sums folded pairwise.
fn inverse_rms(group: &[f32], eps: f32) -> f32 {
    let mut partial = [0f32; NORM_THREADS];
    for (thread, acc) in partial.iter_mut().enumerate() {
        let mut k = thread;
        while k < group.len() {
            *acc = group[k].mul_add(group[k], *acc);
            k += NORM_THREADS;
        }
    }
    let mut offset = NORM_THREADS / 2;
    while offset > 0 {
        for i in 0..offset {
            partial[i] += partial[i + offset];
        }
        offset /= 2;
    }
    1.0 / (partial[0] / group.len() as f32 + eps).sqrt()
}

/// [`mix`]'s arithmetic on the host, for any device's tensors; the results
/// live on `x`'s device. Agrees with the device kernels up to `expf`.
pub fn reference_mix(
    x: &Tensor,
    w: &GatedResidual<'_>,
    out: DType,
) -> Result<(Tensor, Option<Tensor>)> {
    let (n, channels) = validate(x, w, out)?;
    let (s, h, rank) = (w.streams, w.hidden, w.rank);
    let width = s * h;
    let (xs, gain, down, up) = (
        host_f32(x)?,
        host_f32(w.gain)?,
        host_f32(w.down)?,
        host_f32(w.up)?,
    );
    let inv_streams = 1.0 / s as f32;
    let injects = channels - rank;
    let mut input = Vec::with_capacity(n * h);
    let mut inject = Vec::with_capacity(n * injects);
    for row in xs.chunks_exact(width) {
        let inv = row
            .chunks_exact(h)
            .map(|group| inverse_rms(group, w.eps))
            .collect::<Vec<_>>();
        let normed = |k: usize| (row[k] * inv[k / h]) * gain[k];
        // A channel's weight row in `SEGMENTS` contiguous segments, one
        // warp's dot each, summed in order (the down kernel's block).
        let span = (width / CHUNK).div_ceil(SEGMENTS) * CHUNK;
        let y = (0..channels)
            .map(|c| {
                let mut total = 0f32;
                for first in (0..SEGMENTS).map(|segment| segment * span) {
                    let len = span.min(width.saturating_sub(first));
                    let part = warp_dot(len, |k| (normed(first + k), down[c * width + first + k]));
                    total = if first == 0 { part } else { total + part };
                }
                total * inv_streams
            })
            .collect::<Vec<_>>();
        let low = y[..rank]
            .iter()
            .map(|v| v * sigmoid(*v))
            .collect::<Vec<_>>();
        inject.extend(y[rank..].iter().map(|v| 2.0 * sigmoid(*v)));
        for i in 0..h {
            let mut sum = 0f32;
            for stream in 0..s {
                let c = stream * h + i;
                let dot = warp_dot(rank, |k| (low[k], up[c * rank + k]));
                let gated = sigmoid(dot) * normed(c);
                sum = if stream == 0 { gated } else { sum + gated };
            }
            input.push(sum * inv_streams);
        }
    }
    let input = Tensor::from_vec(input, (n, h), &Device::Cpu)?
        .to_dtype(out)?
        .to_device(x.device())?;
    let inject = if injects == 0 {
        None
    } else {
        Some(Tensor::from_vec(inject, (n, injects), &Device::Cpu)?.to_device(x.device())?)
    };
    Ok((input, inject))
}

/// [`combine`]'s arithmetic on the host.
pub fn reference_combine(x: &Tensor, out: &Tensor, inject: &Tensor) -> Result<Tensor> {
    let (n, width) = x.dims2()?;
    let (_, hidden) = out.dims2()?;
    let (_, streams) = inject.dims2()?;
    let (xs, os, is) = (host_f32(x)?, host_f32(out)?, host_f32(inject)?);
    let y = (0..n * width)
        .map(|i| {
            let (r, c) = (i / width, i % width);
            xs[i] + is[r * streams + c / hidden] * os[r * hidden + c % hidden]
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(y, (n, width), &Device::Cpu)?.to_device(x.device())
}

static VERIFIED: AtomicBool = AtomicBool::new(false);

/// Whether [`verify_and_enable`] has passed on this process's device.
pub fn enabled() -> bool {
    VERIFIED.load(Ordering::Relaxed)
}

/// [`verify`] on `device`, then the process-wide switch. Idempotent.
pub fn verify_and_enable(device: &Device) -> Result<()> {
    if enabled() {
        return Ok(());
    }
    verify(device)?;
    VERIFIED.store(true, Ordering::Relaxed);
    Ok(())
}

/// The device kernels against the host reference at 1, 2, 3, 8, 9 and 32
/// rows (both accumulator files), with and without inject rows, into F32 and
/// 16-bit outputs, on xorshift inputs: every value within 1e-4 of the
/// reference's largest magnitude (the two differ only in `expf`), and every
/// row's bits the same at every row count. Sets no flag.
pub fn verify(device: &Device) -> Result<()> {
    if !device.is_cuda() {
        candle_core::bail!("the gated residual kernels run on CUDA only")
    }
    use crate::kernels::numeric_check::xorshift_values;
    const COUNTS: [usize; 6] = [1, 2, 3, 8, 9, MAX_ROWS];
    let (streams, hidden, rank) = (4usize, 256usize, 64usize);
    let width = streams * hidden;
    let tensor = |len: usize, shape: &[usize], seed: u64, scale: f32| {
        Tensor::from_vec(xorshift_values(len, seed, scale), shape, device)
    };
    let x = tensor(MAX_ROWS * width, &[MAX_ROWS, width], 0x4731, 2.0)?;
    let gain = (tensor(width, &[width], 0x4732, 0.5)? + 1.0)?;
    let up = tensor(width * rank, &[width, rank], 0x4733, 0.2)?;
    for injects in [0, streams] {
        let down = tensor(
            (rank + injects) * width,
            &[rank + injects, width],
            0x4734,
            0.05,
        )?;
        let w = GatedResidual {
            gain: &gain,
            down: &down,
            up: &up,
            streams,
            hidden,
            rank,
            eps: 1e-6,
        };
        for out in [DType::F32, DType::BF16, DType::F16] {
            let label = format!("gated residual (inject {injects}) -> {out:?}");
            let (want_input, want_inject) = reference_mix(&x, &w, out)?;
            let mut top: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = None;
            for &m in COUNTS.iter().rev() {
                let rows = x.narrow(0, 0, m)?;
                let (input, inject) = mix(&rows, &w, out)?;
                // The write-back, with the sublayer input standing in for
                // the sublayer's output.
                let stand_in = Tensor::ones((m, streams), DType::F32, device)?;
                let weights = inject.as_ref().unwrap_or(&stand_in);
                let next = combine(&rows, &input, weights)?;
                let want_next = reference_combine(&rows, &input, weights)?;
                let close = |name: &str, got: &Tensor, want: &Tensor, tolerance: f32| {
                    let (got, want) = (host_f32(got)?, host_f32(want)?);
                    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                    for (i, (a, e)) in got.iter().zip(&want).enumerate() {
                        if !a.is_finite() || (a - e).abs() > tolerance * peak.max(1e-6) {
                            candle_core::bail!(
                                "{label} {name} at m={m}, index {i}: {a} vs reference {e}"
                            )
                        }
                    }
                    Ok(got)
                };
                // 16-bit outputs round a value the two sides compute within
                // 1e-4: allow the rounding step on top.
                let tolerance = match out {
                    DType::F32 => 1e-4,
                    DType::F16 => 2e-3,
                    _ => 2e-2,
                };
                let got_input = close("input", &input, &want_input.narrow(0, 0, m)?, tolerance)?;
                let got_inject = match (&inject, &want_inject) {
                    (Some(got), Some(want)) => close("inject", got, &want.narrow(0, 0, m)?, 1e-4)?,
                    (None, None) => Vec::new(),
                    _ => candle_core::bail!("{label}: inject rows disagree with the reference"),
                };
                let got_next = close("write-back", &next, &want_next, 1e-6)?;
                match &top {
                    None => top = Some((got_input, got_inject, got_next)),
                    Some((top_input, top_inject, top_next)) => {
                        let same = |a: &[f32], b: &[f32]| {
                            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
                        };
                        if !same(&got_input, top_input)
                            || !same(&got_inject, top_inject)
                            || !same(&got_next, top_next)
                        {
                            candle_core::bail!(
                                "{label}: a row changes bits between m={m} and m={MAX_ROWS}"
                            )
                        }
                    }
                }
            }
            // The span form: the same values through the tile GEMMs.
            let (input, inject) = mix_span(&x, &w, out)?;
            let tolerance = match out {
                DType::F32 => 1e-4,
                DType::F16 => 2e-3,
                _ => 2e-2,
            };
            let mut pairs = vec![("input", input, want_input.clone(), tolerance)];
            match (inject, &want_inject) {
                (Some(got), Some(want)) => pairs.push(("inject", got, want.clone(), 1e-4)),
                (None, None) => {}
                _ => candle_core::bail!("{label}: span inject rows disagree with the reference"),
            }
            for (name, got, want, tolerance) in pairs {
                let (got, want) = (host_f32(&got)?, host_f32(&want)?);
                let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (i, (a, e)) in got.iter().zip(&want).enumerate() {
                    if !a.is_finite() || (a - e).abs() > tolerance * peak.max(1e-6) {
                        candle_core::bail!("{label} span {name} at index {i}: {a} vs reference {e}")
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaDType, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{CudaStorage, DType, Result, Storage, Tensor};

    use super::{GatedResidual, MAX_ROWS, NORM_THREADS, SMALL_ROWS};

    const MODULE: &str = "izwi_gated_residual";
    const WARPS: usize = super::SEGMENTS;

    /// `tensor` contiguous with its start aligned to 16 bytes (a copy when
    /// it is not): the kernels load rows in 16-byte vectors.
    fn aligned(tensor: &Tensor) -> Result<Tensor> {
        let tensor = tensor.contiguous()?;
        let start = tensor
            .layout()
            .contiguous_offsets()
            .map(|(start, _)| start * tensor.dtype().size_in_bytes());
        if start.is_some_and(|start| start.is_multiple_of(16)) {
            Ok(tensor)
        } else {
            tensor.force_contiguous()
        }
    }

    fn view<'a, T: CudaDType>(storage: &'a Storage, tensor: &Tensor) -> Result<CudaView<'a, T>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("gated residual operands must be CUDA tensors")
        };
        let Some((start, end)) = tensor.layout().contiguous_offsets() else {
            candle_core::bail!("gated residual operands must be contiguous")
        };
        Ok(cuda.as_cuda_slice::<T>()?.slice(start..end))
    }

    fn int(value: usize) -> Result<i32> {
        i32::try_from(value)
            .map_err(|_| candle_core::Error::Msg(format!("gated residual argument {value}")))
    }

    fn grid(blocks: usize, threads: usize) -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (
                u32::try_from(blocks)
                    .map_err(|_| candle_core::Error::Msg("gated residual grid".into()))?,
                1,
                1,
            ),
            block_dim: (threads as u32, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    fn suffix(dtype: DType) -> &'static str {
        match dtype {
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            _ => "f32",
        }
    }

    fn tensor(storage: CudaStorage, shape: (usize, usize)) -> Tensor {
        Tensor::from_storage(Storage::Cuda(storage), shape, BackpropOp::none(), false)
    }

    fn cat(mut parts: Vec<Tensor>) -> Result<Tensor> {
        if parts.len() == 1 {
            Ok(parts.remove(0))
        } else {
            Tensor::cat(&parts, 0)
        }
    }

    pub(super) fn mix(
        x: &Tensor,
        w: &GatedResidual<'_>,
        out: DType,
        n: usize,
        channels: usize,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let device = x.device().as_cuda_device()?;
        let (s, h, rank) = (w.streams, w.hidden, w.rank);
        let injects = channels - rank;
        let x = aligned(x)?;
        let (gain, down, up) = (aligned(w.gain)?, aligned(w.down)?, aligned(w.up)?);
        let (gain_storage, _) = gain.storage_and_layout();
        let (down_storage, _) = down.storage_and_layout();
        let (up_storage, _) = up.storage_and_layout();
        let gain_view = view::<f32>(&gain_storage, &gain)?;
        let down_view = view::<f32>(&down_storage, &down)?;
        let up_view = view::<f32>(&up_storage, &up)?;
        let ptx = super::super::cuda_ptx::GATED_RESIDUAL;
        let norm = device.get_or_load_custom_func("izwi_gres_norm", MODULE, ptx)?;
        let (mut inputs, mut injected) = (Vec::new(), Vec::new());
        for start in (0..n).step_by(MAX_ROWS) {
            let rows = (n - start).min(MAX_ROWS);
            let file = if rows <= SMALL_ROWS {
                SMALL_ROWS
            } else {
                MAX_ROWS
            };
            // The width is a multiple of 8 F32 values, so every chunk of
            // rows starts as aligned as `x` does.
            let chunk = x.narrow(0, start, rows)?;
            let (x_storage, _) = chunk.storage_and_layout();
            let x_view = view::<f32>(&x_storage, &chunk)?;
            // SAFETY: each kernel below writes every element of the buffer
            // it is handed before anything reads it.
            let inv = unsafe { device.alloc::<f32>(rows * s)? };
            let low = unsafe { device.alloc::<f32>(rows * rank)? };
            let inject = unsafe { device.alloc::<f32>((rows * injects).max(1))? };
            {
                let mut builder = norm.builder();
                builder.arg(&x_view);
                builder.arg(&inv);
                candle_core::builder_arg!(builder, int(h)?, w.eps);
                // SAFETY: one block per (row, stream) of `x`, `inv` holds
                // rows * streams values.
                unsafe { builder.launch(grid(rows * s, NORM_THREADS)?) }.w()?;
            }
            {
                let name = format!("izwi_gres_down_r{file}");
                let function = device.get_or_load_custom_func(&name, MODULE, ptx)?;
                let mut builder = function.builder();
                builder.arg(&x_view);
                builder.arg(&inv);
                builder.arg(&gain_view);
                builder.arg(&down_view);
                builder.arg(&low);
                builder.arg(&inject);
                candle_core::builder_arg!(
                    builder,
                    int(rows)?,
                    int(s)?,
                    int(h)?,
                    int(rank)?,
                    int(channels)?
                );
                // SAFETY: argument order and types match the kernel; the
                // host checked every shape and alignment.
                unsafe { builder.launch(grid(channels, WARPS * 32)?) }.w()?;
            }
            let name = format!("izwi_gres_upmix_{}_r{file}", suffix(out));
            let function = device.get_or_load_custom_func(&name, MODULE, ptx)?;
            macro_rules! upmix {
                ($ty:ty) => {{
                    // SAFETY: the kernel writes every element of `y`.
                    let y = unsafe { device.alloc::<$ty>(rows * h)? };
                    let mut builder = function.builder();
                    builder.arg(&x_view);
                    builder.arg(&inv);
                    builder.arg(&gain_view);
                    builder.arg(&up_view);
                    builder.arg(&low);
                    builder.arg(&y);
                    candle_core::builder_arg!(builder, int(rows)?, int(s)?, int(h)?, int(rank)?);
                    // SAFETY: one block per hidden index, one warp per
                    // stream; shapes and alignment checked on the host.
                    unsafe { builder.launch(grid(h, s * 32)?) }.w()?;
                    CudaStorage::wrap_cuda_slice(y, device.clone())
                }};
            }
            let storage = match out {
                DType::BF16 => upmix!(half::bf16),
                DType::F16 => upmix!(half::f16),
                _ => upmix!(f32),
            };
            inputs.push(tensor(storage, (rows, h)));
            if injects > 0 {
                injected.push(tensor(
                    CudaStorage::wrap_cuda_slice(inject, device.clone()),
                    (rows, injects),
                ));
            }
        }
        let inject = if injected.is_empty() {
            None
        } else {
            Some(cat(injected)?)
        };
        Ok((cat(inputs)?, inject))
    }

    /// An elementwise grid over `total` values.
    fn elementwise(total: usize) -> Result<LaunchConfig> {
        grid(total.div_ceil(256).clamp(1, 16384), 256)
    }

    pub(super) fn mix_span(
        x: &Tensor,
        w: &GatedResidual<'_>,
        out: DType,
        n: usize,
        channels: usize,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let device = x.device().as_cuda_device()?;
        let (s, h, rank) = (w.streams, w.hidden, w.rank);
        let (width, injects) = (s * h, channels - rank);
        let ptx = super::super::cuda_ptx::GATED_RESIDUAL;
        let x = x.contiguous()?;
        let gain = w.gain.contiguous()?;
        // normed = x * inv_rms * gain.
        let normed = {
            let (x_storage, _) = x.storage_and_layout();
            let (gain_storage, _) = gain.storage_and_layout();
            let x_view = view::<f32>(&x_storage, &x)?;
            let gain_view = view::<f32>(&gain_storage, &gain)?;
            // SAFETY: each kernel writes every element of its buffer before
            // anything reads it.
            let inv = unsafe { device.alloc::<f32>(n * s)? };
            let normed = unsafe { device.alloc::<f32>(n * width)? };
            let norm = device.get_or_load_custom_func("izwi_gres_norm", MODULE, ptx)?;
            let mut builder = norm.builder();
            builder.arg(&x_view);
            builder.arg(&inv);
            candle_core::builder_arg!(builder, int(h)?, w.eps);
            // SAFETY: one block per (row, stream); `inv` holds n * streams.
            unsafe { builder.launch(grid(n * s, NORM_THREADS)?) }.w()?;
            let apply = device.get_or_load_custom_func("izwi_gres_apply", MODULE, ptx)?;
            let mut builder = apply.builder();
            builder.arg(&x_view);
            builder.arg(&inv);
            builder.arg(&gain_view);
            builder.arg(&normed);
            candle_core::builder_arg!(builder, n as i64, int(s)?, int(h)?);
            // SAFETY: argument order and types match the kernel; `normed`
            // holds n * width values.
            unsafe { builder.launch(elementwise(n * width)?) }.w()?;
            tensor(
                CudaStorage::wrap_cuda_slice(normed, device.clone()),
                (n, width),
            )
        };
        // The down projection and its activations.
        let down = normed.matmul(&w.down.t()?)?.contiguous()?;
        let (low, inject) = {
            let (down_storage, _) = down.storage_and_layout();
            let down_view = view::<f32>(&down_storage, &down)?;
            // SAFETY: as above.
            let low = unsafe { device.alloc::<f32>(n * rank)? };
            let inject = unsafe { device.alloc::<f32>((n * injects).max(1))? };
            let act = device.get_or_load_custom_func("izwi_gres_act", MODULE, ptx)?;
            let mut builder = act.builder();
            builder.arg(&down_view);
            builder.arg(&low);
            builder.arg(&inject);
            candle_core::builder_arg!(builder, n as i64, int(rank)?, int(channels)?, int(s)?);
            // SAFETY: argument order and types match the kernel; `low` and
            // `inject` hold n * rank and n * (channels - rank) values.
            unsafe { builder.launch(elementwise(n * channels)?) }.w()?;
            (
                tensor(CudaStorage::wrap_cuda_slice(low, device.clone()), (n, rank)),
                (injects > 0).then(|| {
                    tensor(
                        CudaStorage::wrap_cuda_slice(inject, device.clone()),
                        (n, injects),
                    )
                }),
            )
        };
        // The up projection, the gate and the stream mean.
        let mix = low.matmul(&w.up.t()?)?.contiguous()?;
        let (mix_storage, _) = mix.storage_and_layout();
        let (normed_storage, _) = normed.storage_and_layout();
        let mix_view = view::<f32>(&mix_storage, &mix)?;
        let normed_view = view::<f32>(&normed_storage, &normed)?;
        let name = format!("izwi_gres_gate_{}", suffix(out));
        let gate = device.get_or_load_custom_func(&name, MODULE, ptx)?;
        macro_rules! run {
            ($ty:ty) => {{
                // SAFETY: the kernel writes every element of `y`.
                let y = unsafe { device.alloc::<$ty>(n * h)? };
                let mut builder = gate.builder();
                builder.arg(&mix_view);
                builder.arg(&normed_view);
                builder.arg(&y);
                candle_core::builder_arg!(builder, n as i64, int(s)?, int(h)?);
                // SAFETY: argument order and types match the kernel; `y`
                // holds n * hidden values.
                unsafe { builder.launch(elementwise(n * h)?) }.w()?;
                CudaStorage::wrap_cuda_slice(y, device.clone())
            }};
        }
        let storage = match out {
            DType::BF16 => run!(half::bf16),
            DType::F16 => run!(half::f16),
            _ => run!(f32),
        };
        Ok((tensor(storage, (n, h)), inject))
    }

    pub(super) fn combine(
        x: &Tensor,
        out: &Tensor,
        inject: &Tensor,
        n: usize,
        streams: usize,
        hidden: usize,
    ) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let (x, out, inject) = (x.contiguous()?, out.contiguous()?, inject.contiguous()?);
        let (x_storage, _) = x.storage_and_layout();
        let (out_storage, _) = out.storage_and_layout();
        let (inject_storage, _) = inject.storage_and_layout();
        let x_view = view::<f32>(&x_storage, &x)?;
        let inject_view = view::<f32>(&inject_storage, &inject)?;
        let total = n * streams * hidden;
        let name = format!("izwi_gres_combine_{}", suffix(out.dtype()));
        let function = device.get_or_load_custom_func(
            &name,
            MODULE,
            super::super::cuda_ptx::GATED_RESIDUAL,
        )?;
        // SAFETY: the kernel writes every element of `y`.
        let y = unsafe { device.alloc::<f32>(total)? };
        macro_rules! run {
            ($to:ty) => {{
                let out_view = view::<$to>(&out_storage, &out)?;
                let mut builder = function.builder();
                builder.arg(&x_view);
                builder.arg(&out_view);
                builder.arg(&inject_view);
                builder.arg(&y);
                candle_core::builder_arg!(builder, n as i64, int(streams)?, int(hidden)?);
                // SAFETY: argument order and types match the kernel; the
                // host checked every shape.
                unsafe { builder.launch(elementwise(total)?) }.w()?;
            }};
        }
        match out.dtype() {
            DType::BF16 => run!(half::bf16),
            DType::F16 => run!(half::f16),
            _ => run!(f32),
        }
        Ok(tensor(
            CudaStorage::wrap_cuda_slice(y, device.clone()),
            (n, streams * hidden),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::numeric_check::xorshift_values;

    fn host(t: &Tensor) -> Vec<f32> {
        host_f32(t).unwrap()
    }

    /// The reference against the plain formulas in F64.
    #[test]
    fn the_reference_computes_the_gated_mix() {
        let (streams, hidden, rank, n) = (4usize, 64usize, 16usize, 3usize);
        let width = streams * hidden;
        let cpu = Device::Cpu;
        let t = |len: usize, shape: &[usize], seed: u64, scale: f32| {
            Tensor::from_vec(xorshift_values(len, seed, scale), shape, &cpu).unwrap()
        };
        let x = t(n * width, &[n, width], 1, 2.0);
        let gain = (t(width, &[width], 2, 0.5) + 1.0).unwrap();
        let down = t((rank + streams) * width, &[rank + streams, width], 3, 0.05);
        let up = t(width * rank, &[width, rank], 4, 0.2);
        let eps = 1e-6f32;
        let w = GatedResidual {
            gain: &gain,
            down: &down,
            up: &up,
            streams,
            hidden,
            rank,
            eps,
        };
        let (input, inject) = mix(&x, &w, DType::F32).unwrap();
        let (input, inject) = (host(&input), host(&inject.unwrap()));
        let (xs, gs, ds, us) = (host(&x), host(&gain), host(&down), host(&up));
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        for r in 0..n {
            let row = &xs[r * width..(r + 1) * width];
            let normed = (0..width)
                .map(|k| {
                    let group = &row[k / hidden * hidden..(k / hidden + 1) * hidden];
                    let mean =
                        group.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / hidden as f64;
                    f64::from(row[k]) / (mean + f64::from(eps)).sqrt() * f64::from(gs[k])
                })
                .collect::<Vec<_>>();
            let y = (0..rank + streams)
                .map(|c| {
                    (0..width)
                        .map(|k| normed[k] * f64::from(ds[c * width + k]))
                        .sum::<f64>()
                        / streams as f64
                })
                .collect::<Vec<_>>();
            let low = y[..rank].iter().map(|v| v * sig(*v)).collect::<Vec<_>>();
            for s in 0..streams {
                let want = 2.0 * sig(y[rank + s]);
                assert!((f64::from(inject[r * streams + s]) - want).abs() < 1e-5);
            }
            for i in 0..hidden {
                let want = (0..streams)
                    .map(|s| {
                        let c = s * hidden + i;
                        let dot = (0..rank)
                            .map(|k| low[k] * f64::from(us[c * rank + k]))
                            .sum::<f64>();
                        sig(dot) * normed[c]
                    })
                    .sum::<f64>()
                    / streams as f64;
                assert!(
                    (f64::from(input[r * hidden + i]) - want).abs() < 1e-5,
                    "row {r} index {i}: {} vs {want}",
                    input[r * hidden + i]
                );
            }
        }
        // The write-back.
        let out = t(n * hidden, &[n, hidden], 5, 1.0);
        let inject = t(n * streams, &[n, streams], 6, 1.0);
        let next = host(&combine(&x, &out, &inject).unwrap());
        let (os, is) = (host(&out), host(&inject));
        for (i, value) in next.iter().enumerate() {
            let (r, c) = (i / width, i % width);
            let want = xs[i] + is[r * streams + c / hidden] * os[r * hidden + c % hidden];
            assert_eq!(*value, want);
        }
    }

    /// A row's values do not depend on the rows beside it, and a final mixer
    /// (no inject rows) returns none.
    #[test]
    fn the_reference_is_row_invariant() {
        let (streams, hidden, rank, n) = (2usize, 32usize, 8usize, 5usize);
        let width = streams * hidden;
        let cpu = Device::Cpu;
        let t = |len: usize, shape: &[usize], seed: u64| {
            Tensor::from_vec(xorshift_values(len, seed, 1.0), shape, &cpu).unwrap()
        };
        let x = t(n * width, &[n, width], 11);
        let gain = t(width, &[width], 12);
        let down = t(rank * width, &[rank, width], 13);
        let up = t(width * rank, &[width, rank], 14);
        let w = GatedResidual {
            gain: &gain,
            down: &down,
            up: &up,
            streams,
            hidden,
            rank,
            eps: 1e-6,
        };
        let (all, inject) = mix(&x, &w, DType::F32).unwrap();
        assert!(inject.is_none());
        let (alone, _) = mix(&x.narrow(0, 3, 1).unwrap(), &w, DType::F32).unwrap();
        assert_eq!(host(&all.get(3).unwrap()), host(&alone.get(0).unwrap()));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_kernels_match_the_reference() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        verify(&device).unwrap();
    }
}
