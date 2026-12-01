//! AdaIN1d, optionally followed by Snake, over the rows of a padded batch
//! as one CUDA launch (`kernels/cuda/adain1d.cu`).
//!
//! As tensor ops the masked form is about fourteen full-size launches
//! (mask, sum, subtract, mask, square, sum, sqrt, divide, scale, shift,
//! mask, then Snake's four): a third of a padded Kokoro batch on an H100.
//! The kernel takes one block per (row, channel), sums the row's valid
//! steps in double, and writes zeros past them.

use candle_core::{Result, Tensor};

/// `IZWI_KOKORO_CUDA_ADAIN` (default true).
#[cfg(feature = "cuda")]
fn switched_on() -> bool {
    static SWITCH: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_CUDA_ADAIN", true));
    SWITCH.get()
}

/// AdaIN (`h` is `[B, 2C]`: gamma then beta) then Snake (when `alpha`,
/// `C` values, is given) of `x` (`[B, C, T]`) in one CUDA launch. Row `b`
/// is normalized over its first `lengths[b]` steps and zero past them.
///
/// `None` when the kernel does not apply (not CUDA, not F32, an `alpha` that
/// is not per channel, or switched off); the caller then composes the ops.
pub fn cuda_adain1d(
    x: &Tensor,
    h: &Tensor,
    alpha: Option<&Tensor>,
    lengths: Option<&[usize]>,
    eps: f64,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::DType;
        if !x.device().is_cuda()
            || !switched_on()
            || x.dtype() != DType::F32
            || h.dtype() != DType::F32
            || alpha.is_some_and(|alpha| alpha.dtype() != DType::F32)
        {
            return Ok(None);
        }
        let (batch, channels, time) = x.dims3()?;
        if h.dims() != [batch, channels * 2]
            || alpha.is_some_and(|alpha| alpha.elem_count() != channels)
            || lengths.is_some_and(|lengths| {
                lengths.len() != batch || lengths.iter().any(|&len| len == 0 || len > time)
            })
            || time < 1
            || i32::try_from(time).is_err()
            || i32::try_from(channels).is_err()
            || u32::try_from(batch * channels).is_err()
        {
            return Ok(None);
        }
        let lengths = match lengths {
            Some(lengths) => Some(Tensor::from_vec(
                lengths.iter().map(|&len| len as u32).collect::<Vec<_>>(),
                batch,
                x.device(),
            )?),
            None => None,
        };
        let alpha = match alpha {
            Some(alpha) => Some(alpha.flatten_all()?.contiguous()?),
            None => None,
        };
        return cuda_impl::run(
            &x.contiguous()?,
            &h.contiguous()?,
            alpha.as_ref(),
            lengths.as_ref(),
            eps as f32,
        )
        .map(Some);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, h, alpha, lengths, eps);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{Result, Shape, Storage, Tensor};

    pub(super) fn run(
        x: &Tensor,
        h: &Tensor,
        alpha: Option<&Tensor>,
        lengths: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let (batch, channels, time) = x.dims3()?;
        let total = batch * channels * time;
        let function = device.get_or_load_custom_func(
            "izwi_adain1d_f32",
            "izwi_adain1d",
            super::super::cuda::cuda_ptx_adain1d(),
        )?;
        let (x_storage, x_layout) = x.storage_and_layout();
        let (h_storage, h_layout) = h.storage_and_layout();
        let Storage::Cuda(x_cuda) = &*x_storage else {
            candle_core::bail!("the CUDA AdaIN needs CUDA tensors")
        };
        let Storage::Cuda(h_cuda) = &*h_storage else {
            candle_core::bail!("the CUDA AdaIN needs CUDA tensors")
        };
        let x_start = x_layout.start_offset();
        let xs = x_cuda
            .as_cuda_slice::<f32>()?
            .slice(x_start..x_start + total);
        let h_start = h_layout.start_offset();
        let hs = h_cuda
            .as_cuda_slice::<f32>()?
            .slice(h_start..h_start + batch * channels * 2);
        let alpha_parts = alpha.map(|alpha| alpha.storage_and_layout());
        let lengths_parts = lengths.map(|lengths| lengths.storage_and_layout());
        // SAFETY: the kernel writes every output element.
        let y = unsafe { device.alloc::<f32>(total)? };
        let config = LaunchConfig {
            grid_dim: ((batch * channels) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let null = 0u64;
        let mut builder = function.builder();
        builder.arg(&xs);
        builder.arg(&hs);
        let alpha_slice = match &alpha_parts {
            Some((storage, layout)) => {
                let Storage::Cuda(cuda) = &**storage else {
                    candle_core::bail!("the CUDA AdaIN needs CUDA tensors")
                };
                let start = layout.start_offset();
                Some(cuda.as_cuda_slice::<f32>()?.slice(start..start + channels))
            }
            None => None,
        };
        match &alpha_slice {
            Some(slice) => builder.arg(slice),
            None => builder.arg(&null),
        };
        let lengths_slice = match &lengths_parts {
            Some((storage, layout)) => {
                let Storage::Cuda(cuda) = &**storage else {
                    candle_core::bail!("the CUDA AdaIN needs CUDA tensors")
                };
                let start = layout.start_offset();
                Some(cuda.as_cuda_slice::<u32>()?.slice(start..start + batch))
            }
            None => None,
        };
        match &lengths_slice {
            Some(slice) => builder.arg(slice),
            None => builder.arg(&null),
        };
        builder.arg(&y);
        candle_core::builder_arg!(builder, channels as i32, time as i32, eps);
        // SAFETY: argument order and types match the kernel. It reads
        // B·C·T inputs, B·2C affine values, C alphas and B lengths when
        // given, and writes B·C·T outputs.
        unsafe { builder.launch(config) }.w()?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(y, device.clone())),
            Shape::from((batch, channels, time)),
            BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off CUDA the kernel declines and the caller composes the ops.
    #[test]
    fn the_cuda_adain_declines_off_cuda() {
        let device = candle_core::Device::Cpu;
        let x = Tensor::zeros((1, 2, 8), candle_core::DType::F32, &device).unwrap();
        let h = Tensor::zeros((1, 4), candle_core::DType::F32, &device).unwrap();
        assert!(cuda_adain1d(&x, &h, None, None, 1e-5).unwrap().is_none());
    }

    /// On a GPU: the kernel against the composed masked ops, with and
    /// without Snake and row lengths.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_adain_matches_the_composed_ops() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let (batch, channels, time) = (3usize, 5usize, 700usize);
        let x = xorshift_tensor(&[batch, channels, time], 1, 1.0, &device).unwrap();
        let h = xorshift_tensor(&[batch, channels * 2], 2, 0.4, &device).unwrap();
        let alpha = (xorshift_tensor(&[1, channels, 1], 3, 0.3, &device).unwrap() + 1.0).unwrap();
        for lengths in [None, Some(vec![700usize, 333, 1])] {
            for snake in [false, true] {
                let got = cuda_adain1d(&x, &h, snake.then_some(&alpha), lengths.as_deref(), 1e-5)
                    .unwrap()
                    .expect("the kernel takes F32 CUDA tensors");
                let got = host_f32(&got).unwrap();
                let (xv, hv, av) = (
                    host_f32(&x).unwrap(),
                    host_f32(&h).unwrap(),
                    host_f32(&alpha).unwrap(),
                );
                let mut expected = vec![0.0f32; got.len()];
                for b in 0..batch {
                    let len = lengths.as_ref().map_or(time, |l| l[b]);
                    for c in 0..channels {
                        let row = &xv[(b * channels + c) * time..][..len];
                        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / len as f64;
                        let var = row
                            .iter()
                            .map(|&v| (f64::from(v) - mean).powi(2))
                            .sum::<f64>()
                            / len as f64;
                        let inv_std = 1.0 / (var as f32 + 1e-5).sqrt();
                        let scale = hv[b * channels * 2 + c] + 1.0;
                        let bias = hv[b * channels * 2 + channels + c];
                        for (t, &v) in row.iter().enumerate() {
                            let mut y = (v - mean as f32) * inv_std * scale + bias;
                            if snake {
                                let s = (y * av[c]).sin();
                                y += s * s / av[c];
                            }
                            expected[(b * channels + c) * time + t] = y;
                        }
                    }
                }
                let diff = max_abs_diff(&got, &expected);
                assert!(diff < 1e-4, "lengths {lengths:?} snake {snake}: {diff}");
            }
        }
    }
}
