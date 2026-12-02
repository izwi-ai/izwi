//! The Snake activation of a neural codec's decoder,
//! `out = x + sin²(α·x) · (1 / α)` with `α` per channel, as one launch on
//! CUDA where the eager chain ran a product, a sine, a square, a second
//! product and a sum over the whole waveform-rate tensor.
//!
//! An element's bits depend on that element and its channel's `α` alone.
use candle_core::{DType, Result, Tensor};

/// The eager chain on any device: `alpha` and `inv_alpha` broadcast over
/// `x` `[rows, channels, time]` as `[1, channels, 1]`.
pub fn reference(x: &Tensor, alpha: &Tensor, inv_alpha: &Tensor) -> Result<Tensor> {
    let sin = x.broadcast_mul(alpha)?.sin()?;
    x.add(&sin.sqr()?.broadcast_mul(inv_alpha)?)
}

/// Snake of `x` `[rows, channels, time]` with `alpha` and `inv_alpha`
/// `[1, channels, 1]`: the kernel for F32 on CUDA, the eager chain elsewhere.
pub fn snake(x: &Tensor, alpha: &Tensor, inv_alpha: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda()
        && [x, alpha, inv_alpha]
            .iter()
            .all(|t| t.dtype() == DType::F32)
        && x.rank() == 3
        && alpha.elem_count() == x.dim(1)?
        && inv_alpha.elem_count() == x.dim(1)?
        && x.elem_count() > 0
    {
        return cuda_impl::run(x, alpha, inv_alpha);
    }
    let _ = DType::F32;
    reference(x, alpha, inv_alpha)
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{Result, Storage, Tensor};

    pub(super) fn run(x: &Tensor, alpha: &Tensor, inv_alpha: &Tensor) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let (_, channels, time) = x.dims3()?;
        let total = x.elem_count();
        let (x, alpha, inv_alpha) = (
            x.contiguous()?,
            alpha.contiguous()?,
            inv_alpha.contiguous()?,
        );
        let function = device.get_or_load_custom_func(
            "izwi_snake_f32",
            "izwi_snake",
            super::super::cuda::cuda_ptx_snake(),
        )?;
        let (x_storage, x_layout) = x.storage_and_layout();
        let (a_storage, a_layout) = alpha.storage_and_layout();
        let (i_storage, i_layout) = inv_alpha.storage_and_layout();
        let (Storage::Cuda(x_cuda), Storage::Cuda(a_cuda), Storage::Cuda(i_cuda)) =
            (&*x_storage, &*a_storage, &*i_storage)
        else {
            candle_core::bail!("the CUDA Snake needs CUDA tensors")
        };
        let xs = x_cuda
            .as_cuda_slice::<f32>()?
            .slice(x_layout.start_offset()..x_layout.start_offset() + total);
        let a = a_cuda
            .as_cuda_slice::<f32>()?
            .slice(a_layout.start_offset()..a_layout.start_offset() + channels);
        let inv = i_cuda
            .as_cuda_slice::<f32>()?
            .slice(i_layout.start_offset()..i_layout.start_offset() + channels);
        // SAFETY: the kernel writes every output element.
        let y = unsafe { device.alloc::<f32>(total)? };
        let config = LaunchConfig {
            grid_dim: (total.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = function.builder();
        builder.arg(&xs);
        builder.arg(&a);
        builder.arg(&inv);
        builder.arg(&y);
        candle_core::builder_arg!(builder, total as i64, channels as i32, time as i32);
        // SAFETY: argument order and types match the kernel.
        unsafe { builder.launch(config) }.w()?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(y, device.clone())),
            x.shape().clone(),
            BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::numeric_check::xorshift_values;
    use candle_core::Device;

    fn operands(device: &Device) -> (Tensor, Tensor, Tensor) {
        let make = |n: usize, seed: u64, scale: f32, shape: (usize, usize, usize)| {
            Tensor::from_vec(xorshift_values(n, seed, scale), shape, &Device::Cpu)
                .unwrap()
                .to_device(device)
                .unwrap()
        };
        let x = make(3 * 5 * 700, 11, 4.0, (3, 5, 700));
        let alpha = (make(5, 12, 1.0, (1, 5, 1)).abs().unwrap() + 0.5).unwrap();
        let inv = alpha.affine(1.0, 1e-9).unwrap().recip().unwrap();
        (x, alpha, inv)
    }

    #[test]
    fn the_cpu_form_is_the_eager_chain() {
        let (x, alpha, inv) = operands(&Device::Cpu);
        let got = snake(&x, &alpha, &inv).unwrap();
        let want = reference(&x, &alpha, &inv).unwrap();
        assert_eq!(
            got.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            want.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_the_eager_chain() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let (x, alpha, inv) = operands(&device);
        let host = |t: &Tensor| {
            t.flatten_all()
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let got = host(&snake(&x, &alpha, &inv).unwrap());
        let want = host(&reference(&x, &alpha, &inv).unwrap());
        for (a, e) in got.iter().zip(&want) {
            assert!((a - e).abs() <= 1e-5 * e.abs().max(1.0), "{a} {e}");
        }
        // A row alone has the bits it has in the batch.
        let alone = host(&snake(&x.narrow(0, 1, 1).unwrap(), &alpha, &inv).unwrap());
        assert_eq!(alone[..], got[5 * 700..2 * 5 * 700]);
    }
}
