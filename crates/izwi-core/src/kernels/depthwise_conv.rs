//! Depthwise (groups == channels) 1-D convolution as shift-and-accumulate,
//! plus the transposed and strided 2-D variants built the same way.
//!
//! Candle's grouped `conv1d` splits the input and kernel into `groups` chunks
//! and runs one single-group convolution per chunk before concatenating them
//! (candle-core `conv.rs`). For a depthwise layer that is one im2col/matmul
//! pair per channel: 1024-2048 dispatches per layer, 25k-100k per encoder
//! pass. Here the output is the sum over the K taps of a shifted input slice
//! scaled by that tap's per-channel weight,
//!
//! `y[b, c, t] = bias[c] + Σ_k x_pad[b, c, t + k·dilation] · w[c, k]`,
//!
//! which is 2K + 2 element-wise ops whatever the channel count. It uses only
//! ordinary tensor ops, so it is valid on every backend and dtype. Half
//! precision inputs accumulate in F32 and are cast back once.
//!
//! A folded inference BatchNorm (or any per-channel affine applied after the
//! convolution) is expressed through [`fold_channel_affine`] at load time and
//! passed as `weight`/`bias`.
//!
//! On CUDA, [`depthwise_conv1d`] runs as one kernel
//! (`kernels/cuda/depthwise_conv.cu`) instead of the composition's 2K + 2
//! launches plus its padding copies and dtype casts: the conformer encoders
//! are launch-bound there. The kernel forms the same F32 products and partial
//! sums in the same order (never an FMA), so it matches the composition bit
//! for bit. Each CUDA device checks it against the composition once
//! ([`prepare_cuda_kernel`]) and keeps the composition on any difference;
//! `IZWI_CUDA_DEPTHWISE_CONV=0` keeps it too. CPU and Metal always run the
//! composition.

use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Result, Tensor};

static SHIFT_ACCUMULATE_CALLS: AtomicU64 = AtomicU64::new(0);
static SHIFT_ACCUMULATE_TAPS: AtomicU64 = AtomicU64::new(0);
static CUDA_KERNEL_CALLS: AtomicU64 = AtomicU64::new(0);

/// Kill switch for the single-launch CUDA kernel (any false boolean, e.g.
/// `0`), read once per process.
pub const CUDA_DEPTHWISE_CONV_ENV: &str = "IZWI_CUDA_DEPTHWISE_CONV";

/// Process-wide count of depthwise convolutions served by the shared op
/// (diagnostics: shows the path engaged), on either path.
pub fn depthwise_conv1d_calls() -> u64 {
    SHIFT_ACCUMULATE_CALLS.load(Ordering::Relaxed)
}

/// Process-wide count of taps accumulated by the shared op. Each tap is one
/// multiply plus one add, independent of the channel count.
pub fn depthwise_conv1d_taps() -> u64 {
    SHIFT_ACCUMULATE_TAPS.load(Ordering::Relaxed)
}

/// Process-wide count of [`depthwise_conv1d`] calls that ran as the single
/// CUDA kernel (a subset of [`depthwise_conv1d_calls`]).
pub fn depthwise_conv1d_cuda_kernel_calls() -> u64 {
    CUDA_KERNEL_CALLS.load(Ordering::Relaxed)
}

/// Whether [`depthwise_conv1d`] runs as one CUDA kernel on `device`. The
/// first call for a CUDA device runs the kernel's self-check against the
/// composition and logs the verdict; later calls read it. Loaders call this
/// so the check runs at load, not in the first request. False off CUDA,
/// without the `cuda` feature, or with `IZWI_CUDA_DEPTHWISE_CONV=0`.
pub fn prepare_cuda_kernel(device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::enabled(device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        false
    }
}

/// Memory layout of the activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvLayout {
    /// `(batch, channels, time)`, as Candle's `conv1d`.
    ChannelsFirst,
    /// `(batch, time, channels)`.
    ChannelsLast,
}

/// Geometry of a stride-1 depthwise convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthwiseConv1dSpec {
    pub pad_left: usize,
    pub pad_right: usize,
    pub dilation: usize,
    pub layout: ConvLayout,
}

impl DepthwiseConv1dSpec {
    /// Candle-style symmetric zero padding on both sides.
    pub fn symmetric(padding: usize) -> Self {
        Self::padded(padding, padding)
    }

    /// Explicit left/right zero padding (`0, 0` for pre-padded inputs).
    pub fn padded(pad_left: usize, pad_right: usize) -> Self {
        Self {
            pad_left,
            pad_right,
            dilation: 1,
            layout: ConvLayout::ChannelsFirst,
        }
    }

    pub fn with_dilation(mut self, dilation: usize) -> Self {
        self.dilation = dilation;
        self
    }

    pub fn with_layout(mut self, layout: ConvLayout) -> Self {
        self.layout = layout;
        self
    }
}

/// Whether `weight` is a depthwise kernel for a `stride`-strided convolution
/// with `groups` groups over `channels` channels that [`depthwise_conv1d`]
/// can serve.
pub fn is_depthwise_conv1d(weight: &Tensor, channels: usize, groups: usize, stride: usize) -> bool {
    stride == 1
        && groups == channels
        && channels > 0
        && matches!(weight.dims(), [c, 1, k] if *c == channels && *k > 0)
}

/// The checked geometry of one [`depthwise_conv1d`] call.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    channels: usize,
    taps: usize,
    dilation: usize,
    out_len: usize,
}

impl Geometry {
    fn of(x: &Tensor, weight: &Tensor, spec: DepthwiseConv1dSpec) -> Result<Self> {
        let (channel_dim, time_dim) = channel_and_time_dims(spec.layout);
        let (_batch, _, _) = x.dims3()?;
        let channels = x.dim(channel_dim)?;
        let taps = match weight.dims() {
            [c, 1, k] | [c, k] if *c == channels && *k > 0 => *k,
            dims => candle_core::bail!(
                "depthwise conv1d weight {dims:?} does not match {channels} channels"
            ),
        };
        let dilation = spec.dilation.max(1);
        let padded_len = x.dim(time_dim)? + spec.pad_left + spec.pad_right;
        let span = dilation * (taps - 1) + 1;
        if padded_len < span {
            candle_core::bail!(
                "depthwise conv1d input of padded length {padded_len} is shorter than the kernel span {span}"
            );
        }
        Ok(Self {
            channels,
            taps,
            dilation,
            out_len: padded_len - span + 1,
        })
    }
}

/// `(channel_dim, time_dim)` of the activation.
fn channel_and_time_dims(layout: ConvLayout) -> (usize, usize) {
    match layout {
        ConvLayout::ChannelsFirst => (1, 2),
        ConvLayout::ChannelsLast => (2, 1),
    }
}

/// Depthwise 1-D convolution. `weight` is `(C, 1, K)` or `(C, K)`; `bias` is
/// `(C,)`. Matches `conv1d(pad(x), weight, padding=0, stride=1, dilation,
/// groups=C) + bias` up to summation order. One kernel launch on CUDA once
/// [`prepare_cuda_kernel`] has passed there, the composition otherwise.
pub fn depthwise_conv1d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    spec: DepthwiseConv1dSpec,
) -> Result<Tensor> {
    let geometry = Geometry::of(x, weight, spec)?;
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && cuda_impl::enabled(x.device()) {
        if let Some(y) = cuda_impl::run(x, weight, bias, spec, geometry)? {
            CUDA_KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
            SHIFT_ACCUMULATE_CALLS.fetch_add(1, Ordering::Relaxed);
            SHIFT_ACCUMULATE_TAPS.fetch_add(geometry.taps as u64, Ordering::Relaxed);
            return Ok(y);
        }
    }
    let y = shift_accumulate(x, weight, bias, spec, geometry)?;
    SHIFT_ACCUMULATE_CALLS.fetch_add(1, Ordering::Relaxed);
    SHIFT_ACCUMULATE_TAPS.fetch_add(geometry.taps as u64, Ordering::Relaxed);
    Ok(y)
}

/// The composition: 2K + 2 element-wise ops whatever the channel count, on
/// every backend and dtype. The first tap's product starts the sum, each
/// further tap adds its product, then the bias: the order the CUDA kernel
/// keeps.
fn shift_accumulate(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    spec: DepthwiseConv1dSpec,
    geometry: Geometry,
) -> Result<Tensor> {
    let (_, time_dim) = channel_and_time_dims(spec.layout);
    let Geometry {
        channels,
        taps,
        dilation,
        out_len,
    } = geometry;

    let out_dtype = x.dtype();
    let acc_dtype = match out_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        dtype => dtype,
    };
    let x = x.to_dtype(acc_dtype)?;
    let x = if spec.pad_left > 0 || spec.pad_right > 0 {
        x.pad_with_zeros(time_dim, spec.pad_left, spec.pad_right)?
    } else {
        x
    };
    // Per-tap weight rows shaped to broadcast against the activation.
    let weight = weight.reshape((channels, taps))?.to_dtype(acc_dtype)?;
    let weight = match spec.layout {
        ConvLayout::ChannelsFirst => weight.reshape((1, channels, taps))?,
        ConvLayout::ChannelsLast => weight.t()?.contiguous()?.reshape((1, taps, channels))?,
    };
    let tap_weight = |k: usize| -> Result<Tensor> {
        match spec.layout {
            ConvLayout::ChannelsFirst => weight.narrow(2, k, 1),
            ConvLayout::ChannelsLast => weight.narrow(1, k, 1),
        }
    };

    let mut acc = x
        .narrow(time_dim, 0, out_len)?
        .broadcast_mul(&tap_weight(0)?)?;
    for k in 1..taps {
        let shifted = x.narrow(time_dim, k * dilation, out_len)?;
        acc = (acc + shifted.broadcast_mul(&tap_weight(k)?)?)?;
    }
    if let Some(bias) = bias {
        let bias = bias.to_dtype(acc_dtype)?;
        let bias = match spec.layout {
            ConvLayout::ChannelsFirst => bias.reshape((1, channels, 1))?,
            ConvLayout::ChannelsLast => bias.reshape((1, 1, channels))?,
        };
        acc = acc.broadcast_add(&bias)?;
    }
    acc.to_dtype(out_dtype)
}

/// The single-launch CUDA form of [`depthwise_conv1d`] and its per-device
/// self-check.
#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Mutex, PoisonError};

    use candle_core::cuda_backend::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaDType, CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Device, DeviceLocation, Result, Shape, Storage, Tensor};

    use super::{
        shift_accumulate, ConvLayout, DepthwiseConv1dSpec, Geometry, CUDA_DEPTHWISE_CONV_ENV,
    };

    const MODULE: &str = "izwi_depthwise_conv";
    const THREADS: u32 = 256;
    /// Devices past this ordinal keep the composition.
    const MAX_DEVICES: usize = 16;
    const UNCHECKED: u8 = 0;
    const ON: u8 = 1;
    const OFF: u8 = 2;
    /// Each device's self-check verdict.
    static VERDICT: [AtomicU8; MAX_DEVICES] = [const { AtomicU8::new(UNCHECKED) }; MAX_DEVICES];
    static CHECKING: Mutex<()> = Mutex::new(());

    fn switched_on() -> bool {
        static SWITCH: crate::env::ReadOnce<bool> =
            crate::env::ReadOnce::new(|| crate::env::flag_or(CUDA_DEPTHWISE_CONV_ENV, true));
        SWITCH.get()
    }

    /// Whether the kernel serves `device`, running its self-check first if
    /// this device has none yet.
    pub(super) fn enabled(device: &Device) -> bool {
        if !switched_on() {
            return false;
        }
        let DeviceLocation::Cuda { gpu_id } = device.location() else {
            return false;
        };
        let Some(verdict) = VERDICT.get(gpu_id) else {
            return false;
        };
        match verdict.load(Ordering::Acquire) {
            ON => true,
            OFF => false,
            _ => decide(device, gpu_id, verdict),
        }
    }

    fn decide(device: &Device, gpu_id: usize, verdict: &AtomicU8) -> bool {
        let _checking = CHECKING.lock().unwrap_or_else(PoisonError::into_inner);
        match verdict.load(Ordering::Acquire) {
            ON => return true,
            OFF => return false,
            _ => {}
        }
        let passed = match self_check(device) {
            Ok(report) => match &report.failure {
                None => {
                    tracing::info!(
                        "depthwise conv1d CUDA kernel passed its self-check on cuda:{gpu_id}: \
                         {} cases, {} values, {} differ from the shift-and-accumulate \
                         composition (max |diff| {:e}); one launch per depthwise conv",
                        report.cases,
                        report.values,
                        report.differing,
                        report.max_abs_diff,
                    );
                    true
                }
                Some(failure) => {
                    tracing::warn!(
                        "depthwise conv1d CUDA kernel failed its self-check on cuda:{gpu_id} \
                         ({failure}; {} of {} values differ); keeping the shift-and-accumulate \
                         composition",
                        report.differing,
                        report.values,
                    );
                    false
                }
            },
            Err(error) => {
                tracing::warn!(
                    %error,
                    "depthwise conv1d CUDA kernel self-check could not run on cuda:{gpu_id}; \
                     keeping the shift-and-accumulate composition"
                );
                false
            }
        };
        verdict.store(if passed { ON } else { OFF }, Ordering::Release);
        passed
    }

    fn slice<T: CudaDType>(storage: &Storage) -> Result<&CudaSlice<T>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("the CUDA depthwise conv1d needs CUDA tensors")
        };
        cuda.as_cuda_slice::<T>()
    }

    /// One launch: `None` for what the kernel does not take (F64 or integer
    /// activations, operands on another device, an empty output, sizes past
    /// `i32`), which the composition then serves.
    pub(super) fn run(
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        spec: DepthwiseConv1dSpec,
        geometry: Geometry,
    ) -> Result<Option<Tensor>> {
        let x_dtype = x.dtype();
        let x_tag = match x_dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            _ => return Ok(None),
        };
        let on_device = |t: &Tensor| t.device().same_device(x.device());
        if !on_device(weight) || bias.is_some_and(|b| !on_device(b)) {
            return Ok(None);
        }
        let Geometry {
            channels,
            taps,
            dilation,
            out_len,
        } = geometry;
        let (batch, _, _) = x.dims3()?;
        let len = x.dim(super::channel_and_time_dims(spec.layout).1)?;
        let total = batch * channels * out_len;
        let fits = |v: usize| i32::try_from(v).is_ok();
        if total == 0
            || ![channels, len, out_len, taps, dilation, spec.pad_left]
                .into_iter()
                .all(fits)
        {
            return Ok(None);
        }
        let Ok(blocks) = u32::try_from(total.div_ceil(THREADS as usize)) else {
            return Ok(None);
        };
        // The weight and bias stay in the activation's dtype when both already
        // are, else go to F32: exact either way, as the composition widens
        // them to F32 too.
        let w_dtype = if weight.dtype() == x_dtype && bias.is_none_or(|b| b.dtype() == x_dtype) {
            x_dtype
        } else {
            DType::F32
        };
        let w_tag = if w_dtype == DType::F32 { "f32" } else { x_tag };
        let weight = weight.to_dtype(w_dtype)?.contiguous()?;
        let bias = bias
            .map(|b| b.to_dtype(w_dtype)?.contiguous())
            .transpose()?;

        let device = x.device().as_cuda_device()?;
        let function = device.get_or_load_custom_func(
            &format!("izwi_depthwise_conv1d_{x_tag}_{w_tag}"),
            MODULE,
            crate::kernels::cuda::cuda_ptx_depthwise_conv(),
        )?;
        let (x_storage, x_layout) = x.storage_and_layout();
        let (w_storage, w_layout) = weight.storage_and_layout();
        let bias_storage = bias.as_ref().map(Tensor::storage_and_layout);
        let strides = x_layout.stride();
        let (stride_b, stride_c, stride_t, shape) = match spec.layout {
            ConvLayout::ChannelsFirst => (
                strides[0],
                strides[1],
                strides[2],
                Shape::from((batch, channels, out_len)),
            ),
            ConvLayout::ChannelsLast => (
                strides[0],
                strides[2],
                strides[1],
                Shape::from((batch, out_len, channels)),
            ),
        };
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let null = 0u64;
        macro_rules! go {
            ($x:ty, $w:ty) => {{
                let xs = slice::<$x>(&x_storage)?.slice(x_layout.start_offset()..);
                let w_start = w_layout.start_offset();
                let ws = slice::<$w>(&w_storage)?.slice(w_start..w_start + channels * taps);
                let bs = match &bias_storage {
                    Some((storage, layout)) => {
                        let start = layout.start_offset();
                        Some(slice::<$w>(storage)?.slice(start..start + channels))
                    }
                    None => None,
                };
                // SAFETY: the kernel writes every output element.
                let y = unsafe { device.alloc::<$x>(total)? };
                let mut builder = function.builder();
                builder.arg(&xs);
                builder.arg(&ws);
                match &bs {
                    Some(bs) => builder.arg(bs),
                    None => builder.arg(&null),
                };
                builder.arg(&y);
                candle_core::builder_arg!(
                    builder,
                    channels as i32,
                    len as i32,
                    out_len as i32,
                    taps as i32,
                    dilation as i32,
                    spec.pad_left as i32,
                    stride_b as i64,
                    stride_c as i64,
                    stride_t as i64,
                    i32::from(spec.layout == ConvLayout::ChannelsLast),
                    total as i64
                );
                // SAFETY: argument order and types match the kernel. It reads
                // x only through its layout's strides from its start offset,
                // C·K weights and C biases, and writes `total` outputs.
                unsafe { builder.launch(config) }.w()?;
                Tensor::from_storage(
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(y, device.clone())),
                    shape,
                    BackpropOp::none(),
                    false,
                )
            }};
        }
        use half::{bf16, f16};
        Ok(Some(match (x_dtype, w_dtype) {
            (DType::F32, _) => go!(f32, f32),
            (DType::F16, DType::F16) => go!(f16, f16),
            (DType::BF16, DType::BF16) => go!(bf16, bf16),
            (DType::F16, _) => go!(f16, f32),
            _ => go!(bf16, f32),
        }))
    }

    /// What [`self_check`] compared.
    pub(super) struct SelfCheck {
        pub(super) cases: usize,
        pub(super) values: usize,
        /// Values whose bits differ from the composition's.
        pub(super) differing: usize,
        pub(super) max_abs_diff: f32,
        /// The first case past the tolerance, if any.
        pub(super) failure: Option<String>,
    }

    /// The kernel against the composition on `device`, for every exported
    /// dtype mix over the callers' geometries: symmetric, causal and
    /// pre-padded, K from 4 to 31, dilation, one frame, an input shorter than
    /// the kernel, a transposed view and the channels-last layout, with
    /// xorshift values. A case passes within the output's rounding of the
    /// composition (F32: 1e-5 of the largest magnitude; 16-bit: 2 units of
    /// its last place); the two are expected to agree bit for bit. Sets no
    /// verdict.
    pub(super) fn self_check(device: &Device) -> Result<SelfCheck> {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_values};

        #[derive(Clone, Copy)]
        enum View {
            First,
            Transposed,
            Last,
        }
        // (batch, channels, len, taps, pad_left, pad_right, dilation, bias, view)
        const CASES: [(usize, usize, usize, usize, usize, usize, usize, bool, View); 7] = [
            (2, 24, 37, 9, 4, 4, 1, true, View::First), // Parakeet / FastConformer
            (2, 16, 29, 9, 8, 0, 1, false, View::First), // causal
            (1, 16, 21, 9, 0, 0, 1, false, View::First), // pre-padded (Nemotron)
            (1, 12, 1, 15, 7, 7, 1, true, View::First), // Granite, one frame
            (2, 8, 5, 31, 15, 15, 1, true, View::Transposed), // shorter than K
            (1, 10, 20, 4, 2, 1, 2, true, View::First), // even kernel, dilated
            (1, 20, 33, 9, 4, 4, 1, true, View::Last),  // channels-last
        ];
        const MIXES: [(DType, DType); 5] = [
            (DType::F32, DType::F32),
            (DType::BF16, DType::BF16),
            (DType::F16, DType::F16),
            (DType::BF16, DType::F32),
            (DType::F16, DType::F32),
        ];
        let mut report = SelfCheck {
            cases: 0,
            values: 0,
            differing: 0,
            max_abs_diff: 0.0,
            failure: None,
        };
        let mut seed = 0xD3_5700u64;
        for (x_dtype, w_dtype) in MIXES {
            for (batch, channels, len, taps, left, right, dilation, with_bias, view) in CASES {
                seed += 3;
                let values = xorshift_values(batch * channels * len, seed, 2.0);
                let mut spec = DepthwiseConv1dSpec::padded(left, right).with_dilation(dilation);
                let x = match view {
                    View::First => Tensor::from_vec(values, (batch, channels, len), device)?
                        .to_dtype(x_dtype)?,
                    View::Transposed => Tensor::from_vec(values, (batch, len, channels), device)?
                        .to_dtype(x_dtype)?
                        .transpose(1, 2)?,
                    View::Last => {
                        spec = spec.with_layout(ConvLayout::ChannelsLast);
                        Tensor::from_vec(values, (batch, len, channels), device)?
                            .to_dtype(x_dtype)?
                    }
                };
                let weight = Tensor::from_vec(
                    xorshift_values(channels * taps, seed + 1, 1.0),
                    (channels, 1, taps),
                    device,
                )?
                .to_dtype(w_dtype)?;
                let bias = with_bias
                    .then(|| {
                        Tensor::from_vec(
                            xorshift_values(channels, seed + 2, 1.0),
                            channels,
                            device,
                        )?
                        .to_dtype(w_dtype)
                    })
                    .transpose()?;
                let geometry = Geometry::of(&x, &weight, spec)?;
                let Some(kernel) = run(&x, &weight, bias.as_ref(), spec, geometry)? else {
                    report.failure = Some(format!("the kernel refused {x_dtype:?}/{w_dtype:?}"));
                    return Ok(report);
                };
                let composed = shift_accumulate(&x, &weight, bias.as_ref(), spec, geometry)?;
                if kernel.dims() != composed.dims() || kernel.dtype() != composed.dtype() {
                    report.failure = Some(format!(
                        "the kernel returned {:?} {:?} for {:?} {:?}",
                        kernel.dims(),
                        kernel.dtype(),
                        composed.dims(),
                        composed.dtype()
                    ));
                    return Ok(report);
                }
                let (got, want) = (host_f32(&kernel)?, host_f32(&composed)?);
                let diff = max_abs_diff(&got, &want);
                let peak = want.iter().fold(0f32, |peak, v| peak.max(v.abs()));
                let unit = match x_dtype {
                    DType::F16 => 2f32.powi(-9),
                    DType::BF16 => 2f32.powi(-6),
                    _ => 1e-5,
                };
                report.cases += 1;
                report.values += got.len();
                report.differing += got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                report.max_abs_diff = report.max_abs_diff.max(diff);
                // `diff` is infinite, never NaN, for a non-finite value.
                let limit = unit * peak.max(1e-6);
                if diff > limit && report.failure.is_none() {
                    report.failure = Some(format!(
                        "{x_dtype:?} activations, {w_dtype:?} weights, K={taps}: max |diff| \
                         {diff:e} above {limit:e}"
                    ));
                }
            }
        }
        Ok(report)
    }
}

static TRANSPOSED_CALLS: AtomicU64 = AtomicU64::new(0);

/// Process-wide count of depthwise transposed convolutions served by
/// [`depthwise_conv_transpose1d`].
pub fn depthwise_conv_transpose1d_calls() -> u64 {
    TRANSPOSED_CALLS.load(Ordering::Relaxed)
}

/// Whether `weight` is a depthwise transposed-conv kernel (`groups == C`,
/// one output channel per group, dilation 1) that
/// [`depthwise_conv_transpose1d`] can serve.
pub fn is_depthwise_conv_transpose1d(
    weight: &Tensor,
    channels: usize,
    groups: usize,
    dilation: usize,
) -> bool {
    dilation == 1
        && groups == channels
        && channels > 0
        && matches!(weight.dims(), [c, 1, k] if *c == channels && *k > 0)
}

/// Depthwise (`groups == channels`) transposed 1-D convolution on
/// `(batch, channels, time)`, matching Candle's grouped `conv_transpose1d`
/// (`weight` `(C, 1, K)`, dilation 1) up to summation order.
///
/// Candle splits a grouped transposed conv into one transposed conv per
/// channel plus a concatenation. Here each output phase `r` (of `stride`) is
/// a sum of shifted input slices, `phase_r[m] = Σ_q w[r + stride·q]·x[m − q]`;
/// the phases are interleaved and the padding trimmed. That is about
/// `K + stride + 3` element-wise ops whatever the channel count.
pub fn depthwise_conv_transpose1d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
    output_padding: usize,
) -> Result<Tensor> {
    let (batch, channels, len) = x.dims3()?;
    let taps = match weight.dims() {
        [c, 1, k] if *c == channels && *k > 0 => *k,
        dims => candle_core::bail!(
            "depthwise conv_transpose1d weight {dims:?} does not match {channels} channels"
        ),
    };
    let stride = stride.max(1);
    let full_len = (len.max(1) - 1) * stride + taps + output_padding;
    if len == 0 || full_len < 2 * padding + 1 {
        candle_core::bail!("depthwise conv_transpose1d input of length {len} is too short");
    }
    let out_len = full_len - 2 * padding;
    let phase_len = (out_len + padding).div_ceil(stride);
    let shifts = taps.div_ceil(stride);

    let out_dtype = x.dtype();
    let acc_dtype = match out_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        dtype => dtype,
    };
    // x[m − q] for q < shifts and m < phase_len: shift q starts at
    // `shifts − 1 − q` in the left-padded input.
    let right_pad = phase_len.saturating_sub(len);
    let x = x
        .to_dtype(acc_dtype)?
        .pad_with_zeros(2, shifts - 1, right_pad)?;
    let weight = weight.reshape((1, channels, taps))?.to_dtype(acc_dtype)?;
    let mut phases = Vec::with_capacity(stride);
    for r in 0..stride {
        let mut phase: Option<Tensor> = None;
        for q in 0..shifts {
            let k = r + stride * q;
            if k >= taps {
                break;
            }
            let term = x
                .narrow(2, shifts - 1 - q, phase_len)?
                .broadcast_mul(&weight.narrow(2, k, 1)?)?;
            phase = Some(match phase {
                Some(acc) => (acc + term)?,
                None => term,
            });
        }
        phases.push(match phase {
            Some(phase) => phase,
            None => Tensor::zeros((batch, channels, phase_len), acc_dtype, x.device())?,
        });
    }
    let mut out = Tensor::stack(&phases, 3)?
        .reshape((batch, channels, phase_len * stride))?
        .narrow(2, padding, out_len)?;
    if let Some(bias) = bias {
        out = out.broadcast_add(&bias.to_dtype(acc_dtype)?.reshape((1, channels, 1))?)?;
    }
    TRANSPOSED_CALLS.fetch_add(1, Ordering::Relaxed);
    out.to_dtype(out_dtype)
}

static DEPTHWISE_CONV2D_CALLS: AtomicU64 = AtomicU64::new(0);

/// Process-wide count of depthwise 2-D convolutions served by
/// [`depthwise_conv2d`].
pub fn depthwise_conv2d_calls() -> u64 {
    DEPTHWISE_CONV2D_CALLS.load(Ordering::Relaxed)
}

/// Geometry of a depthwise 2-D convolution: one stride and one zero padding
/// for both spatial axes, dilation 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthwiseConv2dSpec {
    pub padding: usize,
    pub stride: usize,
}

/// Depthwise (`groups == channels`) 2-D convolution on
/// `(batch, channels, height, width)`, matching Candle's grouped `conv2d`
/// (`weight` `(C, 1, KH, KW)`, dilation 1) up to summation order.
///
/// Candle runs one convolution per channel and concatenates them. Here the
/// zero-padded input is viewed as `(…, H/s, s, W/s, s)`, so tap `(i, j)` is
/// the strided view at rows `i + s·q` and columns `j + s·p` without a copy,
/// and the output is the sum of the KH·KW scaled views: about
/// `2·KH·KW + 4` ops whatever the channel count.
///
/// On CUDA an F32 input runs as one kernel launch
/// (`kernels/cuda/depthwise_conv.cu`) once the kernel has matched this
/// composition on the device (bit for bit expected; the composition stays
/// on any difference, or with `IZWI_CUDA_DEPTHWISE_CONV=0`). The
/// composition pads and copies the whole input twice and reads the output
/// 2·KH·KW times: 29 ms for eight 26 s rows of a 256-channel first stage on
/// an L40S.
pub fn depthwise_conv2d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    spec: DepthwiseConv2dSpec,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && x.dtype() == DType::F32 && cuda2d_impl::enabled(x.device()) {
        if let Some(y) = cuda2d_impl::run(x, weight, bias, spec)? {
            DEPTHWISE_CONV2D_CALLS.fetch_add(1, Ordering::Relaxed);
            DEPTHWISE_CONV2D_CUDA_KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
            return Ok(y);
        }
    }
    let out = conv2d_composition(x, weight, bias, spec)?;
    DEPTHWISE_CONV2D_CALLS.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

static DEPTHWISE_CONV2D_CUDA_KERNEL_CALLS: AtomicU64 = AtomicU64::new(0);

/// Process-wide count of [`depthwise_conv2d`] calls the CUDA kernel served.
pub fn depthwise_conv2d_cuda_kernel_calls() -> u64 {
    DEPTHWISE_CONV2D_CUDA_KERNEL_CALLS.load(Ordering::Relaxed)
}

/// [`depthwise_conv2d`] as Candle ops: the reference the CUDA kernel is
/// checked against, and every other backend's path.
fn conv2d_composition(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    spec: DepthwiseConv2dSpec,
) -> Result<Tensor> {
    let (batch, channels, height, width) = x.dims4()?;
    let (kernel_h, kernel_w) = match weight.dims() {
        [c, 1, kh, kw] if *c == channels && *kh > 0 && *kw > 0 => (*kh, *kw),
        dims => candle_core::bail!(
            "depthwise conv2d weight {dims:?} does not match {channels} channels"
        ),
    };
    let stride = spec.stride.max(1);
    let (padded_h, padded_w) = (height + 2 * spec.padding, width + 2 * spec.padding);
    if padded_h < kernel_h || padded_w < kernel_w {
        candle_core::bail!(
            "depthwise conv2d input {padded_h}x{padded_w} (padded) is smaller than the kernel {kernel_h}x{kernel_w}"
        );
    }
    let out_h = (padded_h - kernel_h) / stride + 1;
    let out_w = (padded_w - kernel_w) / stride + 1;
    // Each stride phase must hold the furthest tap offset plus the output.
    let phase_h = (kernel_h - 1) / stride + out_h;
    let phase_w = (kernel_w - 1) / stride + out_w;

    let out_dtype = x.dtype();
    let acc_dtype = match out_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        dtype => dtype,
    };
    // Zero-pad (or trim never-read trailing rows) to exactly
    // `stride * phase` along each spatial axis.
    let fit = |x: Tensor, dim: usize, size: usize, len: usize| -> Result<Tensor> {
        let right = len.saturating_sub(size + spec.padding);
        let x = x.pad_with_zeros(dim, spec.padding, right)?;
        if x.dim(dim)? > len {
            x.narrow(dim, 0, len)
        } else {
            Ok(x)
        }
    };
    let x = fit(x.to_dtype(acc_dtype)?, 2, height, stride * phase_h)?;
    let x = fit(x, 3, width, stride * phase_w)?;
    // A free view: row `r = stride·q + a` is `grid[.., q, a, ..]`, and the
    // same for columns.
    let grid = x.reshape((batch, channels, phase_h, stride, phase_w, stride))?;
    // One contiguous `(1, C, 1, 1, 1, 1)` weight row per tap.
    let taps = weight
        .reshape((channels, kernel_h * kernel_w))?
        .to_dtype(acc_dtype)?
        .t()?
        .contiguous()?;
    let mut acc: Option<Tensor> = None;
    for i in 0..kernel_h {
        for j in 0..kernel_w {
            let view = grid
                .narrow(2, i / stride, out_h)?
                .narrow(3, i % stride, 1)?
                .narrow(4, j / stride, out_w)?
                .narrow(5, j % stride, 1)?;
            let tap = taps
                .narrow(0, i * kernel_w + j, 1)?
                .reshape((1, channels, 1, 1, 1, 1))?;
            let term = view.broadcast_mul(&tap)?;
            acc = Some(match acc {
                Some(acc) => (acc + term)?,
                None => term,
            });
        }
    }
    let mut out = acc
        .expect("the kernel has at least one tap")
        .reshape((batch, channels, out_h, out_w))?;
    if let Some(bias) = bias {
        out = out.broadcast_add(&bias.to_dtype(acc_dtype)?.reshape((1, channels, 1, 1))?)?;
    }
    out.to_dtype(out_dtype)
}

#[cfg(feature = "cuda")]
mod cuda2d_impl {
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Mutex, PoisonError};

    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Device, DeviceLocation, Result, Shape, Storage, Tensor};

    use super::{conv2d_composition, DepthwiseConv2dSpec, CUDA_DEPTHWISE_CONV_ENV};

    const MODULE: &str = "izwi_depthwise_conv";
    const THREADS: u32 = 256;
    const MAX_DEVICES: usize = 16;
    const UNCHECKED: u8 = 0;
    const ON: u8 = 1;
    const OFF: u8 = 2;
    static VERDICT: [AtomicU8; MAX_DEVICES] = [const { AtomicU8::new(UNCHECKED) }; MAX_DEVICES];
    static CHECKING: Mutex<()> = Mutex::new(());

    fn switched_on() -> bool {
        static SWITCH: crate::env::ReadOnce<bool> =
            crate::env::ReadOnce::new(|| crate::env::flag_or(CUDA_DEPTHWISE_CONV_ENV, true));
        SWITCH.get()
    }

    /// Whether the kernel serves `device`, running its self-check first if
    /// this device has none yet.
    pub(super) fn enabled(device: &Device) -> bool {
        if !switched_on() {
            return false;
        }
        let DeviceLocation::Cuda { gpu_id } = device.location() else {
            return false;
        };
        let Some(verdict) = VERDICT.get(gpu_id) else {
            return false;
        };
        match verdict.load(Ordering::Acquire) {
            ON => true,
            OFF => false,
            _ => {
                let _checking = CHECKING.lock().unwrap_or_else(PoisonError::into_inner);
                match verdict.load(Ordering::Acquire) {
                    ON => return true,
                    OFF => return false,
                    _ => {}
                }
                let passed = match self_check(device) {
                    Ok((values, differing)) if differing == 0 => {
                        tracing::info!(
                            "depthwise conv2d CUDA kernel passed its self-check on cuda:{gpu_id}: \
                             {values} values equal the composition's bit for bit; one launch per \
                             depthwise conv"
                        );
                        true
                    }
                    Ok((values, differing)) => {
                        tracing::warn!(
                            "depthwise conv2d CUDA kernel failed its self-check on cuda:{gpu_id} \
                             ({differing} of {values} values differ); keeping the composition"
                        );
                        false
                    }
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            "depthwise conv2d CUDA kernel self-check could not run on \
                             cuda:{gpu_id}; keeping the composition"
                        );
                        false
                    }
                };
                verdict.store(if passed { ON } else { OFF }, Ordering::Release);
                passed
            }
        }
    }

    /// One launch: `None` for what the kernel does not take (operands on
    /// another device or not F32, an empty output, sizes past `i32`), which
    /// the composition then serves.
    pub(super) fn run(
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        spec: DepthwiseConv2dSpec,
    ) -> Result<Option<Tensor>> {
        let (batch, channels, height, width) = x.dims4()?;
        let (kernel_h, kernel_w) = match weight.dims() {
            [c, 1, kh, kw] if *c == channels && *kh > 0 && *kw > 0 => (*kh, *kw),
            _ => return Ok(None),
        };
        let on_device = |t: &Tensor| t.device().same_device(x.device());
        if x.dtype() != DType::F32
            || !on_device(weight)
            || bias.is_some_and(|bias| !on_device(bias) || bias.elem_count() != channels)
        {
            return Ok(None);
        }
        let stride = spec.stride.max(1);
        let (padded_h, padded_w) = (height + 2 * spec.padding, width + 2 * spec.padding);
        if padded_h < kernel_h || padded_w < kernel_w {
            return Ok(None);
        }
        let out_h = (padded_h - kernel_h) / stride + 1;
        let out_w = (padded_w - kernel_w) / stride + 1;
        let total = batch * channels * out_h * out_w;
        let fits = |v: usize| i32::try_from(v).is_ok();
        if total == 0
            || ![
                channels,
                height,
                width,
                out_h,
                out_w,
                kernel_h,
                kernel_w,
                stride,
                spec.padding,
                padded_h + stride * out_h,
                padded_w + stride * out_w,
            ]
            .into_iter()
            .all(fits)
        {
            return Ok(None);
        }
        let Ok(blocks) = u32::try_from(total.div_ceil(THREADS as usize)) else {
            return Ok(None);
        };
        let weight = weight.to_dtype(DType::F32)?.contiguous()?;
        let bias = bias
            .map(|bias| bias.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        let device = x.device().as_cuda_device()?;
        let function = device.get_or_load_custom_func(
            "izwi_depthwise_conv2d_f32",
            MODULE,
            crate::kernels::cuda::cuda_ptx_depthwise_conv(),
        )?;
        let (x_storage, x_layout) = x.storage_and_layout();
        let (w_storage, w_layout) = weight.storage_and_layout();
        let bias_storage = bias.as_ref().map(Tensor::storage_and_layout);
        let slice = |storage: &Storage| match storage {
            Storage::Cuda(cuda) => cuda.as_cuda_slice::<f32>().cloned(),
            _ => candle_core::bail!("the CUDA depthwise conv2d needs CUDA tensors"),
        };
        let strides = x_layout.stride();
        let xs = slice(&x_storage)?;
        let xs = xs.slice(x_layout.start_offset()..);
        let ws = slice(&w_storage)?;
        let w_start = w_layout.start_offset();
        let ws = ws.slice(w_start..w_start + channels * kernel_h * kernel_w);
        let bs = match &bias_storage {
            Some((storage, layout)) => {
                let start = layout.start_offset();
                Some((slice(storage)?, start))
            }
            None => None,
        };
        let bs = bs
            .as_ref()
            .map(|(slice, start)| slice.slice(*start..*start + channels));
        // SAFETY: the kernel writes every output element.
        let y = unsafe { device.alloc::<f32>(total)? };
        let null = 0u64;
        let mut builder = function.builder();
        builder.arg(&xs);
        builder.arg(&ws);
        match &bs {
            Some(bs) => builder.arg(bs),
            None => builder.arg(&null),
        };
        builder.arg(&y);
        candle_core::builder_arg!(
            builder,
            channels as i32,
            height as i32,
            width as i32,
            out_h as i32,
            out_w as i32,
            kernel_h as i32,
            kernel_w as i32,
            stride as i32,
            spec.padding as i32,
            strides[0] as i64,
            strides[1] as i64,
            strides[2] as i64,
            strides[3] as i64,
            total as i64
        );
        // SAFETY: argument order and types match the kernel. It reads x only
        // through its layout's strides from its start offset and inside the
        // input's bounds, C·KH·KW weights and C biases, and writes `total`
        // outputs.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok(Some(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(y, device.clone())),
            Shape::from((batch, channels, out_h, out_w)),
            BackpropOp::none(),
            false,
        )))
    }

    /// The kernel against the composition on `device` over the callers'
    /// geometries (3x3 stride 2 padded, stride 1, an unpadded 5x3, odd
    /// sizes, a permuted view, with and without a bias), xorshift values:
    /// `(values compared, values whose bits differ)`. Sets no verdict.
    pub(super) fn self_check(device: &Device) -> Result<(usize, usize)> {
        use crate::kernels::numeric_check::{host_f32, xorshift_values};

        // (batch, channels, height, width, kh, kw, stride, padding, bias, permuted)
        const CASES: [(
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            bool,
            bool,
        ); 6] = [
            (2, 16, 37, 32, 3, 3, 2, 1, true, false),
            (1, 24, 20, 17, 3, 3, 2, 1, false, false),
            (2, 8, 9, 11, 3, 3, 1, 1, true, false),
            (1, 6, 12, 7, 5, 3, 1, 0, true, false),
            (2, 12, 21, 16, 3, 3, 2, 1, true, true),
            (1, 4, 3, 3, 3, 3, 2, 1, false, false),
        ];
        let (mut values, mut differing) = (0usize, 0usize);
        let mut seed = 0xD2_C0_2Du64;
        for (batch, channels, height, width, kh, kw, stride, padding, with_bias, permuted) in CASES
        {
            seed += 3;
            let data = xorshift_values(batch * channels * height * width, seed, 2.0);
            let x = if permuted {
                Tensor::from_vec(data, (batch, height, width, channels), device)?
                    .permute((0, 3, 1, 2))?
            } else {
                Tensor::from_vec(data, (batch, channels, height, width), device)?
            };
            let weight = Tensor::from_vec(
                xorshift_values(channels * kh * kw, seed + 1, 1.0),
                (channels, 1, kh, kw),
                device,
            )?;
            let bias = with_bias
                .then(|| {
                    Tensor::from_vec(xorshift_values(channels, seed + 2, 1.0), channels, device)
                })
                .transpose()?;
            let spec = DepthwiseConv2dSpec { padding, stride };
            let Some(kernel) = run(&x, &weight, bias.as_ref(), spec)? else {
                candle_core::bail!("the depthwise conv2d kernel refused a self-check case")
            };
            let composed = conv2d_composition(&x, &weight, bias.as_ref(), spec)?;
            if kernel.dims() != composed.dims() {
                candle_core::bail!(
                    "the depthwise conv2d kernel returned {:?} for {:?}",
                    kernel.dims(),
                    composed.dims()
                )
            }
            let (got, want) = (host_f32(&kernel)?, host_f32(&composed)?);
            values += got.len();
            differing += got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        Ok((values, differing))
    }
}

/// Fold a per-channel affine `y' = y * scale + shift` applied after a
/// depthwise convolution into its weight and bias.
pub fn fold_channel_affine(
    weight: &Tensor,
    bias: Option<&Tensor>,
    scale: &Tensor,
    shift: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let channels = scale.dims1()?;
    let mut scale_shape = vec![1usize; weight.rank()];
    scale_shape[0] = channels;
    let folded_weight = weight
        .broadcast_mul(&scale.reshape(scale_shape)?)?
        .contiguous()?;
    let folded_bias = match bias {
        Some(bias) => bias.broadcast_mul(scale)?.broadcast_add(shift)?,
        None => shift.clone(),
    };
    Ok((folded_weight, folded_bias.contiguous()?))
}

/// The per-channel `(scale, shift)` of an inference BatchNorm:
/// `scale = gamma / sqrt(var + eps)`, `shift = beta - mean * scale`.
pub fn batch_norm_affine(
    running_mean: &Tensor,
    running_var: &Tensor,
    eps: f64,
    weight_and_bias: Option<(&Tensor, &Tensor)>,
) -> Result<(Tensor, Tensor)> {
    let std = (running_var + eps)?.sqrt()?;
    let (scale, shift) = match weight_and_bias {
        Some((gamma, beta)) => {
            let scale = gamma.broadcast_div(&std)?;
            let shift = beta.broadcast_sub(&scale.broadcast_mul(running_mean)?)?;
            (scale, shift)
        }
        None => {
            let scale = std.recip()?;
            let shift = scale.broadcast_mul(running_mean)?.neg()?;
            (scale, shift)
        }
    };
    Ok((scale, shift))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    struct XorShift(u64);

    impl XorShift {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        fn tensor(&mut self, shape: &[usize]) -> Tensor {
            let n = shape.iter().product::<usize>();
            let data = (0..n).map(|_| self.next_f32()).collect::<Vec<_>>();
            Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
        }
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.dims(), b.dims());
        let a = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        a.iter()
            .zip(&b)
            .map(|(x, y)| {
                let d = (x - y).abs();
                if d.is_finite() {
                    d
                } else {
                    f32::INFINITY
                }
            })
            .fold(0.0, f32::max)
    }

    fn candle_reference(
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        pad_left: usize,
        pad_right: usize,
        dilation: usize,
    ) -> Tensor {
        let channels = x.dim(1).unwrap();
        let padded = x.pad_with_zeros(2, pad_left, pad_right).unwrap();
        let y = padded.conv1d(weight, 0, 1, dilation, channels).unwrap();
        match bias {
            Some(bias) => y
                .broadcast_add(&bias.reshape((1, channels, 1)).unwrap())
                .unwrap(),
            None => y,
        }
    }

    #[test]
    fn max_abs_diff_saturates_nan() {
        let a = Tensor::new(&[f32::NAN, 0.0], &Device::Cpu).unwrap();
        let b = Tensor::new(&[0.0f32, 0.0], &Device::Cpu).unwrap();
        assert_eq!(max_abs_diff(&a, &b), f32::INFINITY);
    }

    #[test]
    fn shift_accumulate_matches_candle_grouped_conv1d() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        // (batch, channels, time, taps, pad_left, pad_right, dilation, bias)
        let cases = [
            (1, 64, 37, 9, 4, 4, 1, false), // Parakeet / LFM symmetric
            (2, 48, 50, 15, 7, 7, 1, true), // Granite odd kernel
            (1, 32, 41, 4, 2, 1, 1, false), // Granite-style even kernel
            (2, 16, 29, 9, 8, 0, 1, true),  // causal (Nemotron / VibeVoice)
            (1, 24, 33, 7, 12, 0, 2, true), // dilated causal
            (1, 8, 9, 9, 0, 0, 1, false),   // pre-padded, single output
            (1, 12, 20, 1, 0, 0, 1, true),  // pointwise depthwise
        ];
        for (batch, channels, time, taps, left, right, dilation, with_bias) in cases {
            let x = rng.tensor(&[batch, channels, time]);
            let weight = rng.tensor(&[channels, 1, taps]);
            let bias = with_bias.then(|| rng.tensor(&[channels]));
            let expected = candle_reference(&x, &weight, bias.as_ref(), left, right, dilation);
            let spec = DepthwiseConv1dSpec::padded(left, right).with_dilation(dilation);
            let actual = depthwise_conv1d(&x, &weight, bias.as_ref(), spec).unwrap();
            let diff = max_abs_diff(&expected, &actual);
            assert!(
                diff <= 1e-5,
                "case {:?}: max |diff| {diff}",
                (batch, channels, time, taps, left, right, dilation)
            );

            // (C, K) weights and the channels-last layout give the same result.
            let last = depthwise_conv1d(
                &x.transpose(1, 2).unwrap().contiguous().unwrap(),
                &weight.reshape((channels, taps)).unwrap(),
                bias.as_ref(),
                spec.with_layout(ConvLayout::ChannelsLast),
            )
            .unwrap()
            .transpose(1, 2)
            .unwrap();
            assert!(max_abs_diff(&expected, &last) <= 1e-5);
        }
    }

    #[test]
    fn shift_accumulate_accepts_strided_inputs_and_half_precision() {
        let mut rng = XorShift(0xD1B5_4A32_D192_ED03);
        let (channels, time, taps) = (40, 64, 9);
        // A transposed (non-contiguous) channels-first view.
        let x = rng.tensor(&[1, time, channels]).transpose(1, 2).unwrap();
        let weight = rng.tensor(&[channels, 1, taps]);
        let bias = rng.tensor(&[channels]);
        let expected = candle_reference(&x.contiguous().unwrap(), &weight, Some(&bias), 4, 4, 1);
        let actual =
            depthwise_conv1d(&x, &weight, Some(&bias), DepthwiseConv1dSpec::symmetric(4)).unwrap();
        assert!(max_abs_diff(&expected, &actual) <= 1e-5);

        let half = depthwise_conv1d(
            &x.to_dtype(DType::F16).unwrap(),
            &weight.to_dtype(DType::F16).unwrap(),
            Some(&bias.to_dtype(DType::F16).unwrap()),
            DepthwiseConv1dSpec::symmetric(4),
        )
        .unwrap();
        assert_eq!(half.dtype(), DType::F16);
        // F16 storage of inputs and the output bounds the error, not the sum.
        let half = half.to_dtype(DType::F32).unwrap();
        assert!(max_abs_diff(&expected, &half) <= 2e-2);
    }

    #[test]
    fn folded_batch_norm_matches_conv_then_batch_norm() {
        let mut rng = XorShift(0x2545_F491_4F6C_DD1D);
        let (channels, time, taps) = (32, 45, 15);
        let x = rng.tensor(&[2, channels, time]);
        let weight = rng.tensor(&[channels, 1, taps]);
        let mean = rng.tensor(&[channels]);
        let var = rng
            .tensor(&[channels])
            .abs()
            .unwrap()
            .affine(1.0, 0.1)
            .unwrap();
        let gamma = rng.tensor(&[channels]);
        let beta = rng.tensor(&[channels]);
        let bn = candle_nn::BatchNorm::new(
            channels,
            mean.clone(),
            var.clone(),
            gamma.clone(),
            beta.clone(),
            1e-5,
        )
        .unwrap();
        let conv = candle_reference(&x, &weight, None, 7, 7, 1);
        let expected = candle_nn::ModuleT::forward_t(&bn, &conv, false).unwrap();

        let (scale, shift) = batch_norm_affine(&mean, &var, 1e-5, Some((&gamma, &beta))).unwrap();
        let (w, b) = fold_channel_affine(&weight, None, &scale, &shift).unwrap();
        let actual = depthwise_conv1d(&x, &w, Some(&b), DepthwiseConv1dSpec::symmetric(7)).unwrap();
        let diff = max_abs_diff(&expected, &actual);
        // Relative to the output scale (|y| up to ~30 here), 1e-5 relative.
        let scale_max = expected
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff <= 1e-5 * scale_max.max(1.0), "max |diff| {diff}");
    }

    #[test]
    fn rejects_mismatched_weights_and_short_inputs() {
        let x = Tensor::zeros((1, 4, 3), DType::F32, &Device::Cpu).unwrap();
        let wrong = Tensor::zeros((5, 1, 3), DType::F32, &Device::Cpu).unwrap();
        assert!(depthwise_conv1d(&x, &wrong, None, DepthwiseConv1dSpec::symmetric(1)).is_err());
        let long = Tensor::zeros((4, 1, 9), DType::F32, &Device::Cpu).unwrap();
        assert!(depthwise_conv1d(&x, &long, None, DepthwiseConv1dSpec::padded(0, 0)).is_err());
        assert!(is_depthwise_conv1d(&long, 4, 4, 1));
        assert!(!is_depthwise_conv1d(&long, 4, 4, 2));
        assert!(!is_depthwise_conv1d(&long, 4, 1, 1));
    }

    fn host(t: &Tensor) -> Vec<f32> {
        crate::kernels::numeric_check::host_f32(t).unwrap()
    }

    /// The composition against a float64 sum of the same (rounded) inputs,
    /// for K = 3, 9, 15 and 31 under symmetric and causal padding, over one
    /// frame, inputs shorter than the kernel and longer ones, with and
    /// without bias, in F32, BF16 and F16. The bound is F32 accumulation over
    /// K + 1 terms plus one rounding to the output dtype.
    #[test]
    fn shift_accumulate_matches_a_float64_reference() {
        let mut rng = XorShift(0x6A09_E667_F3BC_C908);
        let shapes = [(1, 1, 1), (2, 5, 1), (1, 7, 2), (2, 6, 13), (1, 16, 40)];
        for taps in [3, 9, 15, 31] {
            let half = (taps - 1) / 2;
            for (batch, channels, time) in shapes {
                for (left, right) in [(half, half), (taps - 1, 0)] {
                    for with_bias in [false, true] {
                        for dtype in [DType::F32, DType::BF16, DType::F16] {
                            let x = rng
                                .tensor(&[batch, channels, time])
                                .to_dtype(dtype)
                                .unwrap();
                            let w = rng.tensor(&[channels, 1, taps]).to_dtype(dtype).unwrap();
                            let bias =
                                with_bias.then(|| rng.tensor(&[channels]).to_dtype(dtype).unwrap());
                            let spec = DepthwiseConv1dSpec::padded(left, right);
                            let y = depthwise_conv1d(&x, &w, bias.as_ref(), spec).unwrap();
                            assert_eq!(y.dims(), [batch, channels, time]);
                            assert_eq!(y.dtype(), dtype);
                            let (xs, ws, ys) = (host(&x), host(&w), host(&y));
                            let bs = bias.as_ref().map(host);
                            let output_rounding = match dtype {
                                DType::F16 => 2f64.powi(-11),
                                DType::BF16 => 2f64.powi(-8),
                                _ => 0.0,
                            };
                            for (i, &got) in ys.iter().enumerate() {
                                let (t, c, b) =
                                    (i % time, (i / time) % channels, i / time / channels);
                                let mut sum = bs.as_ref().map_or(0.0, |bs| f64::from(bs[c]));
                                let mut scale = sum.abs();
                                for k in 0..taps {
                                    let Some(s) = (t + k).checked_sub(left).filter(|s| *s < time)
                                    else {
                                        continue;
                                    };
                                    let term = f64::from(xs[(b * channels + c) * time + s])
                                        * f64::from(ws[c * taps + k]);
                                    sum += term;
                                    scale += term.abs();
                                }
                                let tolerance = (taps + 2) as f64 * scale * 2f64.powi(-24)
                                    + sum.abs() * output_rounding
                                    + 1e-7;
                                assert!(
                                    (f64::from(got) - sum).abs() <= tolerance,
                                    "{dtype:?} K={taps} pad {left}/{right} {:?} at {i}: {got} vs {sum}",
                                    (batch, channels, time)
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The CUDA kernel's per-element arithmetic
    /// (`kernels/cuda/depthwise_conv.cu`), on the host: F32 products in tap
    /// order, the first product as the start value, each further one added,
    /// then the bias, then one rounding to the activation's dtype.
    fn kernel_order(
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        spec: DepthwiseConv1dSpec,
    ) -> Tensor {
        let (batch, channels, len) = x.dims3().unwrap();
        let taps = weight.dim(2).unwrap();
        let out_len = len + spec.pad_left + spec.pad_right - spec.dilation * (taps - 1);
        let (xs, ws) = (host(x), host(weight));
        let bs = bias.map(host);
        let mut out = Vec::with_capacity(batch * channels * out_len);
        for b in 0..batch {
            for c in 0..channels {
                for t in 0..out_len {
                    let mut acc = 0f32;
                    for k in 0..taps {
                        let v = (t + k * spec.dilation)
                            .checked_sub(spec.pad_left)
                            .filter(|s| *s < len)
                            .map_or(0.0, |s| xs[(b * channels + c) * len + s]);
                        let term = v * ws[c * taps + k];
                        acc = if k == 0 { term } else { acc + term };
                    }
                    if let Some(bs) = &bs {
                        acc += bs[c];
                    }
                    out.push(acc);
                }
            }
        }
        Tensor::from_vec(out, (batch, channels, out_len), &Device::Cpu)
            .unwrap()
            .to_dtype(x.dtype())
            .unwrap()
    }

    /// The composition and the kernel's arithmetic agree bit for bit (what
    /// the CUDA self-check expects), signed zeros and a transposed view
    /// included.
    #[test]
    fn shift_accumulate_is_the_kernel_order_bit_for_bit() {
        let mut rng = XorShift(0xBB67_AE85_84CA_A73B);
        // (batch, channels, time, taps, pad_left, pad_right, dilation, bias)
        let cases = [
            (2, 24, 37, 9, 4, 4, 1, true),
            (2, 16, 29, 9, 8, 0, 1, false),
            (1, 16, 21, 9, 0, 0, 1, false),
            (1, 12, 1, 15, 7, 7, 1, true),
            (2, 8, 5, 31, 15, 15, 1, true),
            (1, 10, 20, 4, 2, 1, 2, true),
            (1, 6, 30, 7, 12, 0, 2, false),
        ];
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            for (batch, channels, time, taps, left, right, dilation, with_bias) in cases {
                let x = rng
                    .tensor(&[batch, channels, time])
                    .to_dtype(dtype)
                    .unwrap();
                let w = rng.tensor(&[channels, 1, taps]).to_dtype(dtype).unwrap();
                let bias = with_bias.then(|| rng.tensor(&[channels]).to_dtype(dtype).unwrap());
                let spec = DepthwiseConv1dSpec::padded(left, right).with_dilation(dilation);
                let want = host(&kernel_order(&x, &w, bias.as_ref(), spec));
                let got = host(&depthwise_conv1d(&x, &w, bias.as_ref(), spec).unwrap());
                let differing = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differing,
                    0,
                    "{dtype:?} {:?}",
                    (batch, channels, time, taps, left, right, dilation)
                );
            }
        }
        // All-zero input with negative weights: every output is -0.0.
        let x = Tensor::zeros((1, 3, 6), DType::F32, &Device::Cpu).unwrap();
        let w = rng
            .tensor(&[3, 1, 5])
            .abs()
            .unwrap()
            .affine(-1.0, -0.5)
            .unwrap();
        let spec = DepthwiseConv1dSpec::symmetric(2);
        let got = host(&depthwise_conv1d(&x, &w, None, spec).unwrap());
        let want = host(&kernel_order(&x, &w, None, spec));
        assert!(got.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // A transposed (strided) view gives the same bits as its copy.
        let x = rng.tensor(&[2, 33, 24]).transpose(1, 2).unwrap();
        let w = rng.tensor(&[24, 1, 9]);
        let spec = DepthwiseConv1dSpec::symmetric(4);
        let got = host(&depthwise_conv1d(&x, &w, None, spec).unwrap());
        let want = host(&kernel_order(&x.contiguous().unwrap(), &w, None, spec));
        assert!(got
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn the_cuda_kernel_is_off_the_cpu() {
        assert!(!prepare_cuda_kernel(&Device::Cpu));
    }

    /// On a CUDA device: the self-check passes bit for bit, and the shared op
    /// then serves a Parakeet-sized convolution with one launch, equal to the
    /// CPU composition bit for bit.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_conv2d_kernel_matches_the_composition_bit_for_bit() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let (values, differing) = cuda2d_impl::self_check(&device).unwrap();
        assert!(values > 0);
        assert_eq!(differing, 0, "of {values} values");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_kernel_matches_the_composition_bit_for_bit() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let report = cuda_impl::self_check(&device).unwrap();
        assert!(report.failure.is_none(), "{:?}", report.failure);
        assert!(report.cases > 0 && report.values > 0);
        assert_eq!(report.differing, 0, "max |diff| {}", report.max_abs_diff);
        if !prepare_cuda_kernel(&device) {
            return; // IZWI_CUDA_DEPTHWISE_CONV=0
        }
        let mut rng = XorShift(0x3C6E_F372_FE94_F82B);
        let x = rng.tensor(&[2, 1024, 125]);
        let w = rng.tensor(&[1024, 1, 9]);
        let bias = rng.tensor(&[1024]);
        let spec = DepthwiseConv1dSpec::symmetric(4);
        let before = depthwise_conv1d_cuda_kernel_calls();
        let on_device = depthwise_conv1d(
            &x.to_device(&device).unwrap(),
            &w.to_device(&device).unwrap(),
            Some(&bias.to_device(&device).unwrap()),
            spec,
        )
        .unwrap();
        assert!(depthwise_conv1d_cuda_kernel_calls() > before);
        let cpu = depthwise_conv1d(&x, &w, Some(&bias), spec).unwrap();
        assert!(host(&on_device)
            .iter()
            .zip(&host(&cpu))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn counts_calls_and_taps() {
        let x = Tensor::zeros((1, 4, 16), DType::F32, &Device::Cpu).unwrap();
        let w = Tensor::zeros((4, 1, 9), DType::F32, &Device::Cpu).unwrap();
        let (calls, taps) = (depthwise_conv1d_calls(), depthwise_conv1d_taps());
        depthwise_conv1d(&x, &w, None, DepthwiseConv1dSpec::symmetric(4)).unwrap();
        // Other tests may run concurrently; the counters only grow.
        assert!(depthwise_conv1d_calls() > calls);
        assert!(depthwise_conv1d_taps() >= taps + 9);
    }

    /// CPU micro-benchmark against Candle's per-group loop (Parakeet geometry:
    /// 1024 channels, kernel 9, ~60 s of encoder frames).
    #[test]
    #[ignore]
    fn bench_shift_accumulate_vs_candle_grouped_conv1d() {
        let mut rng = XorShift(0x0123_4567_89AB_CDEF);
        for (channels, taps, time) in [(1024, 9, 750), (2048, 15, 200), (512, 9, 1500)] {
            let x = rng.tensor(&[1, channels, time]);
            let weight = rng.tensor(&[channels, 1, taps]);
            let pad = (taps - 1) / 2;
            let iters = 5;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                candle_reference(&x, &weight, None, pad, pad, 1);
            }
            let candle = start.elapsed() / iters;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                depthwise_conv1d(&x, &weight, None, DepthwiseConv1dSpec::symmetric(pad)).unwrap();
            }
            let shared = start.elapsed() / iters;
            eprintln!(
                "C={channels} K={taps} T={time}: candle grouped {candle:?}, shift-accumulate {shared:?} ({:.1}x)",
                candle.as_secs_f64() / shared.as_secs_f64()
            );
        }
    }

    #[test]
    #[ignore = "timing only: cargo test --release ... -- --ignored --nocapture"]
    fn bench_depthwise_transposed_vs_candle_grouped_conv_transpose1d() {
        let mut rng = XorShift(0x0FED_CBA9_8765_4321);
        for (channels, time) in [(512, 400), (1090, 400)] {
            let x = rng.tensor(&[1, channels, time]);
            let weight = rng.tensor(&[channels, 1, 3]);
            let iters = 5;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                x.conv_transpose1d(&weight, 1, 1, 2, 1, channels).unwrap();
            }
            let candle = start.elapsed() / iters;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                depthwise_conv_transpose1d(&x, &weight, None, 2, 1, 1).unwrap();
            }
            let shared = start.elapsed() / iters;
            eprintln!(
                "C={channels} T={time} k3 s2: candle grouped {candle:?}, phase-decomposed {shared:?} ({:.1}x)",
                candle.as_secs_f64() / shared.as_secs_f64()
            );
        }
    }

    /// The depthwise transposed conv matches Candle's grouped
    /// `conv_transpose1d` (which runs one transposed conv per channel) across
    /// Kokoro's k3/s2/p1/op1 upsampler and other strides, kernels and
    /// paddings, with and without bias.
    #[test]
    fn depthwise_transposed_conv_matches_candle_grouped_conv_transpose1d() {
        let mut rng = XorShift(0x5DEE_CE66_D1CE_4E5B);
        // (batch, channels, time, taps, stride, padding, output_padding, bias)
        let cases = [
            (1, 512, 37, 3, 2, 1, 1, true), // Kokoro F0.1 / N.1 pool
            (2, 64, 23, 3, 2, 1, 1, false), // batched
            (1, 16, 11, 4, 2, 1, 0, true),
            (1, 8, 9, 5, 3, 2, 1, true),
            (1, 8, 6, 2, 2, 0, 0, false),
            (1, 4, 5, 1, 2, 0, 1, true), // fewer taps than stride
            (1, 4, 7, 3, 1, 1, 0, true), // stride 1
        ];
        for (batch, channels, time, taps, stride, padding, output_padding, with_bias) in cases {
            let x = rng.tensor(&[batch, channels, time]);
            let weight = rng.tensor(&[channels, 1, taps]);
            let bias = with_bias.then(|| rng.tensor(&[channels]));
            let mut expected = x
                .conv_transpose1d(&weight, padding, output_padding, stride, 1, channels)
                .unwrap();
            if let Some(bias) = &bias {
                expected = expected
                    .broadcast_add(&bias.reshape((1, channels, 1)).unwrap())
                    .unwrap();
            }
            let before = depthwise_conv_transpose1d_calls();
            let actual = depthwise_conv_transpose1d(
                &x,
                &weight,
                bias.as_ref(),
                stride,
                padding,
                output_padding,
            )
            .unwrap();
            assert!(depthwise_conv_transpose1d_calls() > before);
            let diff = max_abs_diff(&expected, &actual);
            assert!(
                diff <= 1e-5,
                "case {:?}: max |diff| {diff}",
                (batch, channels, time, taps, stride, padding, output_padding)
            );
        }
        assert!(is_depthwise_conv_transpose1d(
            &rng.tensor(&[512, 1, 3]),
            512,
            512,
            1
        ));
        assert!(!is_depthwise_conv_transpose1d(
            &rng.tensor(&[8, 2, 3]),
            8,
            8,
            1
        ));
    }

    /// The strided-tap depthwise conv2d matches Candle's grouped `conv2d`
    /// (one convolution per channel) across the dw_striding k3/s2/p1 geometry
    /// and other strides, kernels, paddings and odd sizes.
    #[test]
    fn depthwise_conv2d_matches_candle_grouped_conv2d() {
        let mut rng = XorShift(0x7A3C_91E5_0B2D_4F61);
        // (batch, channels, height, width, kh, kw, stride, padding, bias)
        let cases = [
            (1, 32, 41, 64, 3, 3, 2, 1, true), // Sortformer / Parakeet dw_striding
            (2, 8, 37, 17, 3, 3, 2, 1, true),  // batched, odd sizes
            (1, 8, 1, 1, 3, 3, 2, 1, false),   // single pixel
            (1, 4, 9, 6, 3, 3, 4, 0, true),    // stride 4 trims a tail row
            (1, 6, 10, 11, 5, 3, 3, 2, true),  // rectangular kernel
            (1, 5, 7, 8, 3, 3, 1, 1, false),   // stride 1
            (1, 3, 8, 9, 1, 1, 2, 0, true),    // 1x1 strided
            (1, 4, 6, 7, 2, 2, 2, 0, true),    // even kernel
        ];
        for (batch, channels, height, width, kh, kw, stride, padding, with_bias) in cases {
            let x = rng.tensor(&[batch, channels, height, width]);
            let weight = rng.tensor(&[channels, 1, kh, kw]);
            let bias = with_bias.then(|| rng.tensor(&[channels]));
            let mut expected = x.conv2d(&weight, padding, stride, 1, channels).unwrap();
            if let Some(bias) = &bias {
                expected = expected
                    .broadcast_add(&bias.reshape((1, channels, 1, 1)).unwrap())
                    .unwrap();
            }
            let before = depthwise_conv2d_calls();
            let actual = depthwise_conv2d(
                &x,
                &weight,
                bias.as_ref(),
                DepthwiseConv2dSpec { padding, stride },
            )
            .unwrap();
            assert!(depthwise_conv2d_calls() > before);
            let diff = max_abs_diff(&expected, &actual);
            assert!(
                diff <= 1e-5,
                "case {:?}: max |diff| {diff}",
                (batch, channels, height, width, kh, kw, stride, padding)
            );
        }
        // Mismatched weights and inputs smaller than the kernel are rejected.
        let x = rng.tensor(&[1, 4, 2, 2]);
        let spec = DepthwiseConv2dSpec {
            padding: 0,
            stride: 1,
        };
        assert!(depthwise_conv2d(&x, &rng.tensor(&[4, 2, 1, 1]), None, spec).is_err());
        assert!(depthwise_conv2d(&x, &rng.tensor(&[4, 1, 3, 3]), None, spec).is_err());
    }

    /// CPU micro-benchmark against Candle's per-group loop (Sortformer
    /// dw_striding conv.2 geometry for a 15 s chunk: 256 channels, 760x64).
    #[test]
    #[ignore = "timing only: cargo test --release ... -- --ignored --nocapture"]
    fn bench_depthwise_conv2d_vs_candle_grouped_conv2d() {
        let mut rng = XorShift(0x2468_ACE0_1357_9BDF);
        for (channels, height, width) in [(256, 760, 64), (256, 380, 32), (256, 52, 64)] {
            let x = rng.tensor(&[1, channels, height, width]);
            let weight = rng.tensor(&[channels, 1, 3, 3]);
            let spec = DepthwiseConv2dSpec {
                padding: 1,
                stride: 2,
            };
            let iters = 5;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                x.conv2d(&weight, 1, 2, 1, channels).unwrap();
            }
            let candle = start.elapsed() / iters;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                depthwise_conv2d(&x, &weight, None, spec).unwrap();
            }
            let shared = start.elapsed() / iters;
            eprintln!(
                "C={channels} {height}x{width} k3 s2: candle grouped {candle:?}, strided taps {shared:?} ({:.1}x)",
                candle.as_secs_f64() / shared.as_secs_f64()
            );
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_depthwise_conv2d_matches_cpu() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_depthwise_conv2d_matches_cpu")
        else {
            return;
        };
        let mut rng = XorShift(0x0BAD_5EED_1234_5678);
        let x = rng.tensor(&[1, 16, 37, 33]);
        let weight = rng.tensor(&[16, 1, 3, 3]);
        let bias = rng.tensor(&[16]);
        let spec = DepthwiseConv2dSpec {
            padding: 1,
            stride: 2,
        };
        let cpu = depthwise_conv2d(&x, &weight, Some(&bias), spec).unwrap();
        let metal = depthwise_conv2d(
            &x.to_device(&device).unwrap(),
            &weight.to_device(&device).unwrap(),
            Some(&bias.to_device(&device).unwrap()),
            spec,
        )
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
        assert!(max_abs_diff(&cpu, &metal) <= 1e-5);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_depthwise_transposed_conv_matches_cpu() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "metal_depthwise_transposed_conv_matches_cpu",
        ) else {
            return;
        };
        let mut rng = XorShift(0x1234_5678_9ABC_DEF1);
        let x = rng.tensor(&[1, 512, 37]);
        let weight = rng.tensor(&[512, 1, 3]);
        let bias = rng.tensor(&[512]);
        let cpu = depthwise_conv_transpose1d(&x, &weight, Some(&bias), 2, 1, 1).unwrap();
        let metal = depthwise_conv_transpose1d(
            &x.to_device(&device).unwrap(),
            &weight.to_device(&device).unwrap(),
            Some(&bias.to_device(&device).unwrap()),
            2,
            1,
            1,
        )
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap();
        assert!(max_abs_diff(&cpu, &metal) <= 1e-5);
    }
}
