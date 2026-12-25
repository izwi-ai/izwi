//! A residual add and the LayerNorm after it as one launch on CUDA.
//!
//! A pre-norm transformer block adds a sublayer's output to its stream and
//! norms the sum for the next sublayer. Between two products that is three
//! launches over the same rows (the projection's bias, the add, the norm),
//! seven reads and writes; this one makes four. The values are the separate
//! launches' bit for bit, which [`prepare`] checks on the device.

use candle_core::{Device, Result, Tensor};

/// `sum = stream + (delta + shift)` and `LayerNorm(sum) * gain + bias`:
/// `stream` and `delta` `[.., width]` of one shape, `shift` (the bias the
/// delta's projection still owes), `gain` and `bias` `[width]`, all in one
/// dtype of F32, F16 and BF16. CUDA only.
pub fn add_layer_norm(
    stream: &Tensor,
    delta: &Tensor,
    shift: Option<&Tensor>,
    gain: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let width = gain.elem_count();
    let rows = stream.elem_count() / width.max(1);
    if delta.dims() != stream.dims()
        || stream.dims().last() != Some(&width)
        || rows == 0
        || [Some(delta), shift, Some(gain), Some(bias)]
            .into_iter()
            .flatten()
            .any(|t| t.dtype() != stream.dtype() || !t.device().same_device(stream.device()))
        || [shift, Some(bias)]
            .into_iter()
            .flatten()
            .any(|t| t.dims() != [width])
    {
        candle_core::bail!(
            "a residual LayerNorm of {:?} {:?} and {:?} {:?} over {width} columns",
            stream.dims(),
            stream.dtype(),
            delta.dims(),
            delta.dtype()
        )
    }
    #[cfg(feature = "cuda")]
    return cuda_impl::run(stream, delta, shift, gain, bias, eps, rows, width);
    #[cfg(not(feature = "cuda"))]
    {
        let _ = eps;
        candle_core::bail!("the residual LayerNorm kernel runs on CUDA only")
    }
}

/// Whether [`add_layer_norm`] serves on `device`: a CUDA device on which it
/// reproduces the separate launches. Checked once per process, at a load.
pub fn prepare(device: &Device) -> bool {
    static VERDICT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !device.is_cuda() || !cfg!(feature = "cuda") {
        return false;
    }
    *VERDICT.get_or_init(|| match verify(device) {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!("the residual LayerNorm kernel is off: {error}");
            false
        }
    })
}

/// The kernel against a bias add, a residual add and Candle's LayerNorm, bit
/// for bit, on xorshift values.
pub fn verify(device: &Device) -> Result<()> {
    use candle_core::DType;
    let values = |seed: u64, scale: f32, shape: &[usize]| {
        let len = shape.iter().product();
        Tensor::from_vec(
            crate::kernels::numeric_check::xorshift_values(len, seed, scale),
            shape,
            device,
        )
    };
    let bits = |tensor: &Tensor| -> Result<Vec<u32>> {
        Ok(tensor
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    // Candle norms rows of 1,024 columns and more in blocks of 1,024
    // threads and narrower ones in blocks of 32.
    for width in [96usize, 1280] {
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let make = |seed, scale, shape: &[usize]| values(seed, scale, shape)?.to_dtype(dtype);
            let stream = make(0xA1A1, 3.0, &[2, 5, width])?;
            let delta = make(0xA1A2, 1.0, &[2, 5, width])?;
            let shift = make(0xA1A3, 0.5, &[width])?;
            let gain = make(0xA1A4, 1.5, &[width])?;
            let bias = make(0xA1A5, 0.5, &[width])?;
            for shift in [None, Some(&shift)] {
                let (sum, normed) = add_layer_norm(&stream, &delta, shift, &gain, &bias, 1e-5)?;
                let delta = match shift {
                    Some(shift) => delta.broadcast_add(shift)?,
                    None => delta.clone(),
                };
                let want = (&stream + delta)?;
                let want_normed = candle_nn::ops::layer_norm(&want, &gain, &bias, 1e-5)?;
                if bits(&sum)? != bits(&want)? || bits(&normed)? != bits(&want_normed)? {
                    candle_core::bail!(
                        "{width} {dtype:?} columns differ from the separate launches"
                    )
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

    fn view<'a, T: CudaDType>(storage: &'a Storage, tensor: &Tensor) -> Result<CudaView<'a, T>> {
        let (Storage::Cuda(cuda), Some((start, end))) =
            (storage, tensor.layout().contiguous_offsets())
        else {
            candle_core::bail!("the residual LayerNorm needs contiguous CUDA tensors")
        };
        Ok(cuda.as_cuda_slice::<T>()?.slice(start..end))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        stream: &Tensor,
        delta: &Tensor,
        shift: Option<&Tensor>,
        gain: &Tensor,
        bias: &Tensor,
        eps: f32,
        rows: usize,
        width: usize,
    ) -> Result<(Tensor, Tensor)> {
        let device = stream.device().as_cuda_device()?;
        let name = match stream.dtype() {
            DType::F16 => "izwi_add_layer_norm_f16",
            DType::BF16 => "izwi_add_layer_norm_bf16",
            DType::F32 => "izwi_add_layer_norm_f32",
            other => candle_core::bail!("the residual LayerNorm has no {other:?} form"),
        };
        let function = device.get_or_load_custom_func(
            name,
            "izwi_add_layer_norm",
            super::super::cuda_ptx::ADD_LAYER_NORM,
        )?;
        let size = |value: usize| {
            i32::try_from(value)
                .map_err(|_| candle_core::Error::Msg("residual LayerNorm size".into()))
        };
        let config = LaunchConfig {
            grid_dim: (size(rows)? as u32, 1, 1),
            // The kernel's THREADS for each width.
            block_dim: (if width < 1024 { 32 } else { 256 }, 1, 1),
            shared_mem_bytes: 0,
        };
        let width_arg = size(width)?;
        let null = 0u64;
        let operands = [stream, delta, gain, bias].map(|t| t.storage_and_layout().0);
        let shift_storage = shift.map(|t| t.storage_and_layout().0);
        macro_rules! run {
            ($t:ty) => {{
                let stream_view = view::<$t>(&operands[0], stream)?;
                let delta_view = view::<$t>(&operands[1], delta)?;
                let gain_view = view::<$t>(&operands[2], gain)?;
                let bias_view = view::<$t>(&operands[3], bias)?;
                let shift_view = match (&shift_storage, shift) {
                    (Some(storage), Some(shift)) => Some(view::<$t>(storage, shift)?),
                    _ => None,
                };
                // SAFETY: the kernel writes every element of both outputs.
                let sum = unsafe { device.alloc::<$t>(rows * width)? };
                let normed = unsafe { device.alloc::<$t>(rows * width)? };
                let mut builder = function.builder();
                builder.arg(&stream_view);
                builder.arg(&delta_view);
                match &shift_view {
                    Some(shift) => builder.arg(shift),
                    None => builder.arg(&null),
                };
                builder.arg(&gain_view);
                builder.arg(&bias_view);
                builder.arg(&sum);
                builder.arg(&normed);
                candle_core::builder_arg!(builder, width_arg, eps);
                // SAFETY: argument order and types match the kernel, and the
                // caller checked the element counts.
                unsafe { builder.launch(config) }.w()?;
                (
                    CudaStorage::wrap_cuda_slice(sum, device.clone()),
                    CudaStorage::wrap_cuda_slice(normed, device.clone()),
                )
            }};
        }
        let (sum, normed) = match stream.dtype() {
            DType::F16 => run!(half::f16),
            DType::BF16 => run!(half::bf16),
            _ => run!(f32),
        };
        let wrap = |storage| {
            Tensor::from_storage(
                Storage::Cuda(storage),
                stream.shape().clone(),
                BackpropOp::none(),
                false,
            )
        };
        Ok((wrap(sum), wrap(normed)))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    #[test]
    fn cuda_kernel_matches_the_separate_launches() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        super::verify(&device).unwrap();
    }
}
