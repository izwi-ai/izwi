//! The steps between a Conformer block's GEMMs as one launch each on CUDA.
//!
//! A block that keeps its residual stream in F32 and multiplies BF16 rows
//! into F32 products ([`super::bf16_gemm`]) runs, between two GEMMs, a bias
//! add, the residual add, a norm and a cast to BF16, or a bias add, a gate
//! and a cast. As separate launches those read and write the rows five to
//! ten times, and the memory traffic costs more than the products. Each
//! function here does one such run in one pass over the rows, with the
//! separate launches' arithmetic step by step, so the values are theirs bit
//! for bit; [`prepare`] holds the kernels to that on the device before the
//! first use.

use candle_core::{DType, Device, Result, Tensor};

/// Whether the kernels serve on `device`: a CUDA device on which they
/// reproduce the separate launches. Checked once per process, at a load.
pub fn prepare(device: &Device) -> bool {
    static VERDICT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !device.is_cuda() || !cfg!(feature = "cuda") {
        return false;
    }
    *VERDICT.get_or_init(|| match verify(device) {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!("Conformer step kernels are off: {error}");
            false
        }
    })
}

/// `stream + (delta + bias)`, and `RMSNorm(sum) * gain` in BF16: `stream` and
/// `delta` `[rows, width]`, `bias` and `gain` `[width]`, F32. The norm runs in
/// F32 and rounds once.
pub fn add_norm(
    stream: &Tensor,
    delta: &Tensor,
    bias: Option<&Tensor>,
    gain: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let (_, width) = stream.dims2()?;
    let optional = bias.map(|bias| (bias, width));
    checked(
        &[(gain, width), (delta, stream.elem_count())],
        optional.as_slice(),
        stream,
    )?;
    let (sum, normed) = run::add_norm(stream, Some((delta, bias)), gain, eps)?;
    Ok((sum.expect("a residual add returns its sum"), normed))
}

/// `RMSNorm(stream) * gain` in BF16, the norm in F32.
pub fn norm(stream: &Tensor, gain: &Tensor, eps: f32) -> Result<Tensor> {
    let (_, width) = stream.dims2()?;
    checked(&[(gain, width)], &[], stream)?;
    Ok(run::add_norm(stream, None, gain, eps)?.1)
}

/// SwiGLU of `packed + bias` in BF16: `packed` `[rows, 2 * width]` (gate
/// first) and `bias` `[2 * width]`, F32.
pub fn bias_swiglu(packed: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let (_, columns) = packed.dims2()?;
    checked(&[(bias, columns)], &[], packed)?;
    run::bias_swiglu(packed, bias)
}

/// The longest filter [`glu_conv`] takes (the kernel's CF_MAX_TAPS).
const MAX_TAPS: usize = 17;

/// The middle of the convolution module, in BF16: with `[a | g] = packed +
/// bias`, the depthwise convolution of `a * sigmoid(g) * mask` over the frames
/// of each recording, and its SiLU. All F32: `packed` `[recordings * frames,
/// 2 * width]`, `bias` `[2 * width]`, `mask` one value a row, `conv.weight`
/// `[width, 1, taps]` and `conv.bias` `[width]`. A tap outside its recording
/// reads zero.
pub fn glu_conv(
    packed: &Tensor,
    bias: &Tensor,
    mask: Option<&Tensor>,
    frames: usize,
    conv: Conv,
    pad: usize,
) -> Result<Tensor> {
    let (rows, columns) = packed.dims2()?;
    let width = columns / 2;
    let taps = conv.weight.elem_count() / width.max(1);
    let optional = mask.map(|mask| (mask, rows));
    checked(
        &[
            (bias, columns),
            (conv.weight, width * taps),
            (conv.bias, width),
        ],
        optional.as_slice(),
        packed,
    )?;
    if frames == 0 || rows % frames != 0 || taps == 0 || taps > MAX_TAPS || pad >= taps {
        candle_core::bail!("{rows} rows of {frames} frames, {taps} taps after {pad} have no kernel")
    }
    run::glu_conv(packed, bias, mask, frames, conv, taps, pad)
}

/// Frames or bins after one 3x3 convolution of stride 2 and padding 1.
pub fn halved(length: usize) -> usize {
    length.div_ceil(2)
}

/// One convolution of the subsampling stem: `weight` `[channels, 1, 3, 3]`
/// and `bias` `[channels]`, F32.
#[derive(Clone, Copy)]
pub struct Conv<'a> {
    pub weight: &'a Tensor,
    pub bias: &'a Tensor,
}

/// The first two convolutions of the stem over `mel` `[batch, frames,
/// bins]`: `depthwise(silu(first(mel)))`, BF16 `[batch * times * bins',
/// channels]`. `lengths` (`[batch]`, U32) holds each recording's frames
/// after the first convolution; its output is zero from there.
pub fn stem(mel: &Tensor, lengths: &Tensor, first: Conv, depthwise: Conv) -> Result<Tensor> {
    let (batch, frames, bins) = mel.dims3()?;
    let channels = first.bias.elem_count();
    checked(
        &[
            (first.weight, channels * 9),
            (first.bias, channels),
            (depthwise.weight, channels * 9),
            (depthwise.bias, channels),
        ],
        &[],
        mel,
    )?;
    checked_lengths(lengths, batch, channels)?;
    run::stem(
        mel,
        lengths,
        first,
        depthwise,
        (batch, frames, bins, channels),
    )
}

/// The next depthwise convolution: `depthwise(silu(product + bias))`, BF16
/// `[batch * times' * bins', channels]`, from a pointwise product `[batch *
/// times * bins, channels]` without its bias.
pub fn stage(
    product: &Tensor,
    lengths: &Tensor,
    bias: &Tensor,
    depthwise: Conv,
    (batch, times, bins): (usize, usize, usize),
) -> Result<Tensor> {
    let channels = bias.elem_count();
    checked(
        &[
            (product, batch * times * bins * channels),
            (depthwise.weight, channels * 9),
            (depthwise.bias, channels),
        ],
        &[],
        bias,
    )?;
    checked_lengths(lengths, batch, channels)?;
    run::stage(
        product,
        lengths,
        bias,
        Some(depthwise),
        (batch, times, bins, channels),
    )
}

/// `silu(product + bias)` with each frame's bins side by side, channel by
/// channel: BF16 `[batch * times, channels * bins]`.
pub fn flatten(
    product: &Tensor,
    lengths: &Tensor,
    bias: &Tensor,
    (batch, times, bins): (usize, usize, usize),
) -> Result<Tensor> {
    let channels = bias.elem_count();
    checked(&[(product, batch * times * bins * channels)], &[], bias)?;
    checked_lengths(lengths, batch, channels)?;
    run::stage(product, lengths, bias, None, (batch, times, bins, channels))
}

fn checked_lengths(lengths: &Tensor, batch: usize, channels: usize) -> Result<()> {
    if lengths.dims() != [batch] || lengths.dtype() != DType::U32 || channels > 1024 {
        candle_core::bail!(
            "{:?} {:?} are no lengths of {batch} recordings at {channels} channels",
            lengths.dims(),
            lengths.dtype()
        )
    }
    Ok(())
}

/// Every operand is F32, on `first`'s device and of its element count.
fn checked(
    operands: &[(&Tensor, usize)],
    optional: &[(&Tensor, usize)],
    first: &Tensor,
) -> Result<()> {
    for (tensor, elements) in operands
        .iter()
        .chain(optional)
        .chain(&[(first, first.elem_count())])
    {
        if tensor.dtype() != DType::F32
            || tensor.elem_count() != *elements
            || *elements == 0
            || !tensor.device().same_device(first.device())
        {
            candle_core::bail!(
                "a Conformer step operand is {:?} {:?}, wanted {elements} F32 values",
                tensor.dims(),
                tensor.dtype()
            )
        }
    }
    Ok(())
}

/// The kernels against the launches they replace, bit for bit, on xorshift
/// values.
pub fn verify(device: &Device) -> Result<()> {
    use crate::kernels::depthwise_conv::{depthwise_conv1d, ConvLayout, DepthwiseConv1dSpec};
    let (rows, width, taps) = (23usize, 320usize, 9usize);
    let values = |seed: u64, scale: f32, shape: &[usize]| {
        let len = shape.iter().product();
        Tensor::from_vec(
            crate::kernels::numeric_check::xorshift_values(len, seed, scale),
            shape,
            device,
        )
    };
    let same = |what: &str, got: &Tensor, want: &Tensor| -> Result<()> {
        let bits = |tensor: &Tensor| -> Result<Vec<u32>> {
            Ok(tensor
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        if got.dtype() != want.dtype() || bits(got)? != bits(want)? {
            candle_core::bail!("the fused {what} differs from the separate launches")
        }
        Ok(())
    };
    let f32_norm = |x: &Tensor, gain: &Tensor| {
        crate::kernels::residual_norm::rms_norm(x, gain, 1e-6, DType::F32)?.to_dtype(DType::BF16)
    };
    let stream = values(0xC0F1, 3.0, &[rows, width])?;
    let delta = values(0xC0F2, 1.0, &[rows, width])?;
    let bias = values(0xC0F3, 0.5, &[width])?;
    let gain = values(0xC0F4, 1.5, &[width])?;
    same(
        "norm",
        &norm(&stream, &gain, 1e-6)?,
        &f32_norm(&stream, &gain)?,
    )?;
    for bias in [None, Some(&bias)] {
        let (sum, normed) = add_norm(&stream, &delta, bias, &gain, 1e-6)?;
        let delta = match bias {
            Some(bias) => delta.broadcast_add(bias)?,
            None => delta.clone(),
        };
        let want = (&stream + delta)?;
        same("residual add", &sum, &want)?;
        same("residual add and norm", &normed, &f32_norm(&want, &gain)?)?;
    }
    let packed = values(0xC0F5, 4.0, &[rows, 2 * width])?;
    let packed_bias = values(0xC0F6, 0.5, &[2 * width])?;
    let biased = packed.broadcast_add(&packed_bias)?;
    same(
        "SwiGLU",
        &bias_swiglu(&packed, &packed_bias)?,
        &crate::kernels::swiglu::swiglu(&biased, DType::F32)?.to_dtype(DType::BF16)?,
    )?;

    // Two recordings longer than a block's frames.
    let (recordings, frames) = (2usize, 45usize);
    let rows = recordings * frames;
    let packed = values(0xC0F8, 3.0, &[rows, 2 * width])?;
    let weight = values(0xC0F7, 0.8, &[width, 1, taps])?;
    let shift = values(0xC0F9, 0.5, &[width])?;
    let conv = Conv {
        weight: &weight,
        bias: &shift,
    };
    let pad = (taps - 1) / 2;
    let mask = (0..rows).map(|row| f32::from(u8::from(row % 7 != 3)));
    let mask = Tensor::from_iter(mask, device)?;
    let biased = packed.broadcast_add(&packed_bias)?;
    let gate = candle_nn::ops::sigmoid(&biased.narrow(1, width, width)?)?;
    let open = (biased.narrow(1, 0, width)? * gate)?;
    for mask in [Some(&mask), None] {
        let got = glu_conv(&packed, &packed_bias, mask, frames, conv, pad)?;
        let mut gated = open.clone();
        if let Some(mask) = mask {
            gated = gated.broadcast_mul(&mask.reshape((rows, 1))?)?;
        }
        let convolved = depthwise_conv1d(
            &gated.reshape((recordings, frames, width))?,
            &weight,
            Some(&shift),
            DepthwiseConv1dSpec::symmetric(pad).with_layout(ConvLayout::ChannelsLast),
        )?;
        same(
            "gated convolution",
            &got,
            &candle_nn::ops::silu(&convolved)?
                .to_dtype(DType::BF16)?
                .reshape((rows, width))?,
        )?;
    }
    verify_stem(device, &values, &same)
}

/// The stem's kernels against the convolutions they replace: the stages bit
/// for bit, the stem to the first convolution's rounding.
fn verify_stem(
    device: &Device,
    values: &dyn Fn(u64, f32, &[usize]) -> Result<Tensor>,
    same: &dyn Fn(&str, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    use crate::kernels::depthwise_conv::{depthwise_conv2d, DepthwiseConv2dSpec};
    let spec = DepthwiseConv2dSpec {
        padding: 1,
        stride: 2,
    };
    let (batch, frames, bins, channels) = (2usize, 37usize, 16usize, 32usize);
    let (times0, bins0) = (halved(frames), halved(bins));
    let (times1, bins1) = (halved(times0), halved(bins0));
    let lengths = Tensor::new(&[times0 as u32, times0 as u32 - 6], device)?;
    let mask = |times: usize, short: usize| -> Result<Tensor> {
        let valid = (0..batch * times).map(|n| f32::from(u8::from(n < times || n - times < short)));
        Tensor::from_iter(valid, device)?.reshape((batch, 1, times, 1))
    };
    let mel = values(0xC0E1, 2.0, &[batch, frames, bins])?;
    let weight0 = values(0xC0E2, 0.7, &[channels, 1, 3, 3])?;
    let bias0 = values(0xC0E3, 0.3, &[channels])?;
    let weight1 = values(0xC0E4, 0.6, &[channels, 1, 3, 3])?;
    let bias1 = values(0xC0E5, 0.3, &[channels])?;
    let depthwise = Conv {
        weight: &weight1,
        bias: &bias1,
    };
    let masked = mel
        .unsqueeze(1)?
        .conv2d(&weight0, 1, 2, 1, 1)?
        .broadcast_add(&bias0.reshape((1, channels, 1, 1))?)?
        .broadcast_mul(&mask(times0, times0 - 6)?)?;
    let want = depthwise_conv2d(
        &candle_nn::ops::silu(&masked)?,
        &weight1,
        Some(&bias1),
        spec,
    )?;
    let first = Conv {
        weight: &weight0,
        bias: &bias0,
    };
    let got = stem(&mel, &lengths, first, depthwise)?
        .to_dtype(DType::F32)?
        .reshape((batch, times1, bins1, channels))?
        .permute((0, 3, 1, 2))?;
    let error = (got - &want)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()?;
    let largest = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    if error.is_nan() || error > largest * 0.005 {
        candle_core::bail!("the fused stem is off by {error} of {largest}")
    }

    let product = values(0xC0E6, 3.0, &[batch * times0 * bins0, channels])?;
    let geometry = (batch, times0, bins0);
    let activated = candle_nn::ops::silu(
        &product
            .broadcast_add(&bias0)?
            .reshape((batch, times0, bins0, channels))?
            .permute((0, 3, 1, 2))?
            .broadcast_mul(&mask(times0, times0 - 6)?)?,
    )?;
    let want = depthwise_conv2d(&activated, &weight1, Some(&bias1), spec)?;
    same(
        "subsampling stage",
        &stage(&product, &lengths, &bias0, depthwise, geometry)?,
        &want
            .permute((0, 2, 3, 1))?
            .reshape((batch * times1 * bins1, channels))?
            .to_dtype(DType::BF16)?,
    )?;
    same(
        "subsampling output",
        &flatten(&product, &lengths, &bias0, geometry)?,
        &activated
            .transpose(1, 2)?
            .reshape((batch * times0, channels * bins0))?
            .to_dtype(DType::BF16)?,
    )
}

#[cfg(not(feature = "cuda"))]
mod run {
    use candle_core::{Result, Tensor};

    fn no_cuda<T>() -> Result<T> {
        candle_core::bail!("the Conformer step kernels run on CUDA only")
    }

    pub(super) fn add_norm(
        _: &Tensor,
        _: Option<(&Tensor, Option<&Tensor>)>,
        _: &Tensor,
        _: f32,
    ) -> Result<(Option<Tensor>, Tensor)> {
        no_cuda()
    }

    pub(super) fn bias_swiglu(_: &Tensor, _: &Tensor) -> Result<Tensor> {
        no_cuda()
    }

    pub(super) fn glu_conv(
        _: &Tensor,
        _: &Tensor,
        _: Option<&Tensor>,
        _: usize,
        _: super::Conv,
        _: usize,
        _: usize,
    ) -> Result<Tensor> {
        no_cuda()
    }

    pub(super) fn stem(
        _: &Tensor,
        _: &Tensor,
        _: super::Conv,
        _: super::Conv,
        _: (usize, usize, usize, usize),
    ) -> Result<Tensor> {
        no_cuda()
    }

    pub(super) fn stage(
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: Option<super::Conv>,
        _: (usize, usize, usize, usize),
    ) -> Result<Tensor> {
        no_cuda()
    }
}

#[cfg(feature = "cuda")]
mod run {
    use candle_core::cuda_backend::cudarc::driver::{
        CudaSlice, CudaView, LaunchConfig, PushKernelArg,
    };
    use candle_core::cuda_backend::{CudaDType, CudaDevice, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{CudaStorage, Result, Shape, Storage, Tensor};
    use half::bf16;

    const MODULE: &str = "izwi_conformer_step";
    const PTX: &str = super::super::cuda_ptx::CONFORMER_STEP;
    const THREADS: usize = 256;

    fn view<'a, T: CudaDType>(storage: &'a Storage, tensor: &Tensor) -> Result<CudaView<'a, T>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("the Conformer step kernels need CUDA tensors")
        };
        let Some((start, end)) = tensor.layout().contiguous_offsets() else {
            candle_core::bail!("the Conformer step kernels need contiguous tensors")
        };
        Ok(cuda.as_cuda_slice::<T>()?.slice(start..end))
    }

    fn optional_view<'a>(
        storage: Option<&'a Storage>,
        tensor: Option<&Tensor>,
    ) -> Result<Option<CudaView<'a, f32>>> {
        storage
            .zip(tensor)
            .map(|(storage, tensor)| view(storage, tensor))
            .transpose()
    }

    fn wrap<T: CudaDType>(slice: CudaSlice<T>, device: &CudaDevice, shape: &[usize]) -> Tensor {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, device.clone())),
            Shape::from(shape),
            BackpropOp::none(),
            false,
        )
    }

    fn int(value: usize) -> Result<i32> {
        i32::try_from(value).map_err(|_| candle_core::Error::Msg("Conformer step size".into()))
    }

    /// One block a row (`columns` `None`), or blocks over `columns` by rows.
    fn grid(rows: usize, columns: Option<usize>) -> Result<LaunchConfig> {
        let rows = int(rows)? as u32;
        Ok(LaunchConfig {
            grid_dim: match columns {
                Some(columns) => (int(columns.div_ceil(THREADS))? as u32, rows, 1),
                None => (rows, 1, 1),
            },
            block_dim: (THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    pub(super) fn add_norm(
        stream: &Tensor,
        delta: Option<(&Tensor, Option<&Tensor>)>,
        gain: &Tensor,
        eps: f32,
    ) -> Result<(Option<Tensor>, Tensor)> {
        let device = stream.device().as_cuda_device()?;
        let (rows, width) = stream.dims2()?;
        let function = device.get_or_load_custom_func("izwi_cf_add_norm", MODULE, PTX)?;
        let bias = delta.and_then(|(_, bias)| bias);
        let delta = delta.map(|(delta, _)| delta);
        let (stream_storage, _) = stream.storage_and_layout();
        let (gain_storage, _) = gain.storage_and_layout();
        let delta_storage = delta.map(|delta| delta.storage_and_layout().0);
        let bias_storage = bias.map(|bias| bias.storage_and_layout().0);
        let stream_view = view::<f32>(&stream_storage, stream)?;
        let gain_view = view::<f32>(&gain_storage, gain)?;
        let delta_view = optional_view(delta_storage.as_deref(), delta)?;
        let bias_view = optional_view(bias_storage.as_deref(), bias)?;
        // SAFETY: the kernel writes every element of both outputs.
        let normed = unsafe { device.alloc::<bf16>(rows * width)? };
        let sum = match delta {
            Some(_) => Some(unsafe { device.alloc::<f32>(rows * width)? }),
            None => None,
        };
        let null = 0u64;
        let (config, columns) = (grid(rows, None)?, int(width)?);
        let mut builder = function.builder();
        builder.arg(&stream_view);
        for operand in [&delta_view, &bias_view] {
            match operand {
                Some(operand) => builder.arg(operand),
                None => builder.arg(&null),
            };
        }
        builder.arg(&gain_view);
        match &sum {
            Some(sum) => builder.arg(sum),
            None => builder.arg(&null),
        };
        builder.arg(&normed);
        candle_core::builder_arg!(builder, columns, eps);
        // SAFETY: argument order and types match the kernel, and the caller
        // checked the element counts.
        unsafe { builder.launch(config) }.w()?;
        Ok((
            sum.map(|sum| wrap(sum, device, &[rows, width])),
            wrap(normed, device, &[rows, width]),
        ))
    }

    pub(super) fn bias_swiglu(packed: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let device = packed.device().as_cuda_device()?;
        let (rows, columns) = packed.dims2()?;
        let width = columns / 2;
        let function = device.get_or_load_custom_func("izwi_cf_bias_swiglu", MODULE, PTX)?;
        let (packed_storage, _) = packed.storage_and_layout();
        let (bias_storage, _) = bias.storage_and_layout();
        let packed_view = view::<f32>(&packed_storage, packed)?;
        let bias_view = view::<f32>(&bias_storage, bias)?;
        // SAFETY: the kernel writes every element.
        let out = unsafe { device.alloc::<bf16>(rows * width)? };
        let (config, width_arg) = (grid(rows, Some(width))?, int(width)?);
        let mut builder = function.builder();
        builder.arg(&packed_view);
        builder.arg(&bias_view);
        builder.arg(&out);
        candle_core::builder_arg!(builder, width_arg);
        // SAFETY: argument order and types match the kernel.
        unsafe { builder.launch(config) }.w()?;
        Ok(wrap(out, device, &[rows, width]))
    }

    pub(super) fn glu_conv(
        packed: &Tensor,
        bias: &Tensor,
        mask: Option<&Tensor>,
        frames: usize,
        conv: super::Conv,
        taps: usize,
        pad: usize,
    ) -> Result<Tensor> {
        /// The kernel's CF_FRAMES, CF_COLUMNS and threads.
        const TILE: (usize, usize, u32) = (32, 32, 256);
        let device = packed.device().as_cuda_device()?;
        let (rows, columns) = packed.dims2()?;
        let width = columns / 2;
        let function = device.get_or_load_custom_func("izwi_cf_glu_conv", MODULE, PTX)?;
        let (packed_storage, _) = packed.storage_and_layout();
        let (bias_storage, _) = bias.storage_and_layout();
        let mask_storage = mask.map(|mask| mask.storage_and_layout().0);
        let (weight_storage, _) = conv.weight.storage_and_layout();
        let (shift_storage, _) = conv.bias.storage_and_layout();
        let packed_view = view::<f32>(&packed_storage, packed)?;
        let bias_view = view::<f32>(&bias_storage, bias)?;
        let mask_view = optional_view(mask_storage.as_deref(), mask)?;
        let weight_view = view::<f32>(&weight_storage, conv.weight)?;
        let shift_view = view::<f32>(&shift_storage, conv.bias)?;
        // SAFETY: the kernel writes every element.
        let out = unsafe { device.alloc::<bf16>(rows * width)? };
        let config = LaunchConfig {
            grid_dim: (
                int(width.div_ceil(TILE.1))? as u32,
                int(frames.div_ceil(TILE.0))? as u32,
                int(rows / frames)? as u32,
            ),
            block_dim: (TILE.2, 1, 1),
            shared_mem_bytes: 0,
        };
        let sizes = (int(frames)?, int(width)?, int(taps)?, int(pad)?);
        let null = 0u64;
        let mut builder = function.builder();
        builder.arg(&packed_view);
        builder.arg(&bias_view);
        match &mask_view {
            Some(mask) => builder.arg(mask),
            None => builder.arg(&null),
        };
        builder.arg(&weight_view);
        builder.arg(&shift_view);
        builder.arg(&out);
        candle_core::builder_arg!(builder, sizes.0, sizes.1, sizes.2, sizes.3);
        // SAFETY: argument order and types match the kernel.
        unsafe { builder.launch(config) }.w()?;
        Ok(wrap(out, device, &[rows, width]))
    }

    /// One block of `channels` threads per output (time, bin).
    fn places(count: usize, channels: usize) -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (int(count)? as u32, 1, 1),
            block_dim: (channels as u32, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    pub(super) fn stem(
        mel: &Tensor,
        lengths: &Tensor,
        first: super::Conv,
        depthwise: super::Conv,
        (batch, frames, bins, channels): (usize, usize, usize, usize),
    ) -> Result<Tensor> {
        let device = mel.device().as_cuda_device()?;
        let function = device.get_or_load_custom_func("izwi_cf_stem", MODULE, PTX)?;
        let (times0, bins0) = (super::halved(frames), super::halved(bins));
        let (times1, bins1) = (super::halved(times0), super::halved(bins0));
        let operands = [
            mel,
            first.weight,
            first.bias,
            depthwise.weight,
            depthwise.bias,
        ];
        let storages = operands.map(|tensor| tensor.storage_and_layout().0);
        let views = operands
            .iter()
            .zip(&storages)
            .map(|(tensor, storage)| view::<f32>(storage, tensor))
            .collect::<Result<Vec<_>>>()?;
        let (lengths_storage, _) = lengths.storage_and_layout();
        let lengths = view::<u32>(&lengths_storage, lengths)?;
        let count = batch * times1 * bins1;
        // SAFETY: the kernel writes every element.
        let out = unsafe { device.alloc::<bf16>(count * channels)? };
        let config = places(count, channels)?;
        let sizes = [frames, bins, times0, bins0, times1, bins1]
            .into_iter()
            .map(int)
            .collect::<Result<Vec<_>>>()?;
        let mut builder = function.builder();
        builder.arg(&views[0]);
        builder.arg(&lengths);
        for operand in &views[1..] {
            builder.arg(operand);
        }
        builder.arg(&out);
        for size in &sizes {
            builder.arg(size);
        }
        // SAFETY: argument order and types match the kernel.
        unsafe { builder.launch(config) }.w()?;
        Ok(wrap(out, device, &[count, channels]))
    }

    /// A depthwise stage, or without one the flattened activations.
    pub(super) fn stage(
        product: &Tensor,
        lengths: &Tensor,
        bias: &Tensor,
        depthwise: Option<super::Conv>,
        (batch, times, bins, channels): (usize, usize, usize, usize),
    ) -> Result<Tensor> {
        let device = product.device().as_cuda_device()?;
        let (product_storage, _) = product.storage_and_layout();
        let (bias_storage, _) = bias.storage_and_layout();
        let (lengths_storage, _) = lengths.storage_and_layout();
        let product_view = view::<f32>(&product_storage, product)?;
        let bias_view = view::<f32>(&bias_storage, bias)?;
        let lengths_view = view::<u32>(&lengths_storage, lengths)?;
        let (times_arg, bins_arg) = (int(times)?, int(bins)?);
        let Some(depthwise) = depthwise else {
            let function = device.get_or_load_custom_func("izwi_cf_flatten", MODULE, PTX)?;
            let count = batch * times * bins;
            // SAFETY: the kernel writes every element.
            let out = unsafe { device.alloc::<bf16>(count * channels)? };
            let config = places(count, channels)?;
            let mut builder = function.builder();
            builder.arg(&product_view);
            builder.arg(&lengths_view);
            builder.arg(&bias_view);
            builder.arg(&out);
            candle_core::builder_arg!(builder, times_arg, bins_arg);
            // SAFETY: argument order and types match the kernel.
            unsafe { builder.launch(config) }.w()?;
            return Ok(wrap(out, device, &[batch * times, channels * bins]));
        };
        let function = device.get_or_load_custom_func("izwi_cf_stage", MODULE, PTX)?;
        let (weight_storage, _) = depthwise.weight.storage_and_layout();
        let (shift_storage, _) = depthwise.bias.storage_and_layout();
        let weight_view = view::<f32>(&weight_storage, depthwise.weight)?;
        let shift_view = view::<f32>(&shift_storage, depthwise.bias)?;
        let (times1, bins1) = (super::halved(times), super::halved(bins));
        let count = batch * times1 * bins1;
        // SAFETY: the kernel writes every element.
        let out = unsafe { device.alloc::<bf16>(count * channels)? };
        let config = places(count, channels)?;
        let (times1, bins1) = (int(times1)?, int(bins1)?);
        let mut builder = function.builder();
        builder.arg(&product_view);
        builder.arg(&lengths_view);
        builder.arg(&bias_view);
        builder.arg(&weight_view);
        builder.arg(&shift_view);
        builder.arg(&out);
        candle_core::builder_arg!(builder, times_arg, bins_arg, times1, bins1);
        // SAFETY: argument order and types match the kernel.
        unsafe { builder.launch(config) }.w()?;
        Ok(wrap(out, device, &[count, channels]))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    #[test]
    fn cuda_kernels_match_the_separate_launches() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        super::verify(&device).unwrap();
    }
}
