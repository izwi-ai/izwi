//! A linear layer's product from BF16 operands into F32, for one caller.
//!
//! A checkpoint stored in BF16 kept at F32 doubles its resident size, and
//! its products run on tensor cores only in TF32
//! ([`super::tf32_gemm`]). This op multiplies the BF16 weight as stored
//! with activations rounded to BF16 and writes F32: `x · Wᵀ` through
//! `cublasGemmEx` with `CUBLAS_COMPUTE_32F`, so each product is of two
//! 8-bit mantissas and the accumulation and the output are F32. A fixed
//! shape picks a fixed algorithm, so a row's bits depend on the call's
//! shape alone.

use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};

/// `x` [rows, in] · `weight` [out, in]ᵀ: [rows, out] in F32, from BF16
/// operands, on CUDA only (see [`serves`]).
pub fn matmul_t(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (_, input) = x.dims2()?;
    let (_, w_input) = weight.dims2()?;
    if input != w_input
        || x.dtype() != candle_core::DType::BF16
        || weight.dtype() != candle_core::DType::BF16
    {
        candle_core::bail!(
            "izwi-bf16-gemm operands disagree: x {:?} {:?}, weight {:?} {:?}",
            x.dims(),
            x.dtype(),
            weight.dims(),
            weight.dtype()
        )
    }
    x.contiguous()?
        .apply_op2_no_bwd(&weight.contiguous()?, &Bf16Gemm)
}

/// Whether [`matmul_t`] can run on `device`. The library decides per call
/// whether it takes the operand types; [`verified`] asks it once.
pub fn serves(device: &candle_core::Device) -> bool {
    cfg!(feature = "cuda") && device.is_cuda()
}

/// Whether `device`'s cuBLAS multiplies BF16 operands into F32 and the
/// result tracks the F32 product: one small product, run once per call.
/// A load that wants this form asks before choosing it.
pub fn verified(device: &candle_core::Device) -> bool {
    if !serves(device) {
        return false;
    }
    let check = || -> Result<bool> {
        let values =
            |len: usize, seed: u64| crate::kernels::numeric_check::xorshift_values(len, seed, 1.0);
        let (rows, input, out) = (5, 64, 24);
        let x = Tensor::from_vec(values(rows * input, 11), (rows, input), device)?
            .to_dtype(candle_core::DType::BF16)?;
        let w = Tensor::from_vec(values(out * input, 12), (out, input), device)?
            .to_dtype(candle_core::DType::BF16)?;
        let got = matmul_t(&x, &w)?.flatten_all()?.to_vec1::<f32>()?;
        let want = x
            .to_dtype(candle_core::DType::F32)?
            .matmul(&w.to_dtype(candle_core::DType::F32)?.t()?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(crate::kernels::numeric_check::relative_l2(&got, &want) < 1e-5)
    };
    check().unwrap_or(false)
}

struct Bf16Gemm;

impl CustomOp2 for Bf16Gemm {
    fn name(&self) -> &'static str {
        "izwi-bf16-gemm"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("izwi-bf16-gemm runs on CUDA only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &Layout,
        w: &candle_core::CudaStorage,
        wl: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::cublas::sys as cublas_sys;
        use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
        use candle_core::cuda_backend::CudaStorageSlice;
        let (rows, input) = xl.shape().dims2()?;
        let (out, _) = wl.shape().dims2()?;
        if [rows, input, out].iter().any(|v| *v > i32::MAX as usize) {
            candle_core::bail!("izwi-bf16-gemm size overflow")
        }
        let (CudaStorageSlice::BF16(xs), CudaStorageSlice::BF16(ws)) = (&x.slice, &w.slice) else {
            candle_core::bail!("izwi-bf16-gemm takes BF16")
        };
        let device = x.device().clone();
        let stream = device.cuda_stream();
        let blas = device.cublas_handle();
        let xs = xs.slice(xl.start_offset()..xl.start_offset() + rows * input);
        let ws = ws.slice(wl.start_offset()..wl.start_offset() + out * input);
        // SAFETY: the GEMM writes every element of the output (beta = 0).
        let mut y = unsafe { device.alloc::<f32>(rows * out)? };
        {
            let (x_ptr, _x) = xs.device_ptr(&stream);
            let (w_ptr, _w) = ws.device_ptr(&stream);
            let (y_ptr, _y) = y.device_ptr_mut(&stream);
            let (alpha, beta) = (1f32, 0f32);
            // Column-major: y[out, rows] = W ([input, out] as stored,
            // transposed) times x ([input, rows]).
            // SAFETY: the pointers cover [out, input] and [rows, input]
            // BF16 and [rows, out] F32 at the leading dimensions given, on
            // the handle's stream; the scalars are F32, the compute type's.
            let status = unsafe {
                cublas_sys::cublasGemmEx(
                    *blas.handle(),
                    cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                    cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                    out as i32,
                    rows as i32,
                    input as i32,
                    (&alpha) as *const f32 as *const _,
                    w_ptr as *const _,
                    cublas_sys::cudaDataType_t::CUDA_R_16BF,
                    input as i32,
                    x_ptr as *const _,
                    cublas_sys::cudaDataType_t::CUDA_R_16BF,
                    input as i32,
                    (&beta) as *const f32 as *const _,
                    y_ptr as *mut _,
                    cublas_sys::cudaDataType_t::CUDA_R_32F,
                    out as i32,
                    cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            };
            if status != cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                candle_core::bail!("izwi-bf16-gemm failed: {status:?}")
            }
        }
        Ok((
            candle_core::CudaStorage {
                slice: CudaStorageSlice::F32(y),
                device,
            },
            Shape::from((rows, out)),
        ))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn cuda_bf16_gemm_is_the_f32_product_of_its_bf16_operands() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        assert!(verified(&device), "cuBLAS takes BF16 operands into F32");
        let values =
            |len: usize, seed: u64| crate::kernels::numeric_check::xorshift_values(len, seed, 1.0);
        let (rows, input, out) = (37, 256, 96);
        let x = Tensor::from_vec(values(rows * input, 1), (rows, input), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let w = Tensor::from_vec(values(out * input, 2), (out, input), &device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let got = matmul_t(&x, &w).unwrap();
        assert_eq!(got.dtype(), DType::F32);
        let want = x
            .to_dtype(DType::F32)
            .unwrap()
            .matmul(&w.to_dtype(DType::F32).unwrap().t().unwrap())
            .unwrap();
        let flat = |tensor: &Tensor| {
            tensor
                .to_device(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        // The operands are exact in F32, so only the order of the sum
        // differs.
        let error = crate::kernels::numeric_check::relative_l2(&flat(&got), &flat(&want));
        assert!(error < 1e-5, "relative error {error}");
    }

    /// TF32 against BF16 operands at the Cohere Transcribe 2.0 encoder's
    /// shapes (8 rows of a 35 s window: 3,496 positions of 1,280). Run it
    /// by hand: `cargo test -p izwi-core --release --lib --features
    /// cuda,cudnn,flash-attn -- --ignored --nocapture cuda_bf16_gemm_timings`
    #[test]
    #[ignore = "a timing probe, not an assertion"]
    fn cuda_bf16_gemm_timings() {
        use std::time::Instant;
        let device = Device::new_cuda(0).expect("a CUDA device");
        for positions in [437usize, 3_496, 13_984] {
            for (input, out) in [(1_280usize, 1_280usize), (1_280, 3_840), (3_840, 1_280)] {
                let x = Tensor::randn(0f32, 0.5, (positions, input), &device).unwrap();
                let w = Tensor::randn(0f32, 0.05, (out, input), &device).unwrap();
                let x16 = x.to_dtype(DType::BF16).unwrap();
                let w16 = w.to_dtype(DType::BF16).unwrap();
                let wt = w.t().unwrap().contiguous().unwrap();
                let w16t = w16.t().unwrap().contiguous().unwrap();
                let time = |op: &dyn Fn() -> Tensor| {
                    for _ in 0..3 {
                        drop(op());
                    }
                    device.synchronize().unwrap();
                    let runs = 20;
                    let started = Instant::now();
                    for _ in 0..runs {
                        drop(op());
                    }
                    device.synchronize().unwrap();
                    started.elapsed().as_secs_f64() * 1e3 / runs as f64
                };
                let f32_ms = time(&|| x.matmul(&wt).unwrap());
                let tf32_ms = time(&|| crate::kernels::cuda::tf32_gemm::matmul_t(&x, &w).unwrap());
                let cast_ms = time(&|| x.to_dtype(DType::BF16).unwrap());
                let bf16_ms = time(&|| matmul_t(&x16, &w16).unwrap());
                let with_cast_ms =
                    time(&|| matmul_t(&x.to_dtype(DType::BF16).unwrap(), &w16).unwrap());
                let all_bf16_ms = time(&|| x16.matmul(&w16t).unwrap());
                println!(
                    "[{positions} x {input}] -> {out}: F32 {f32_ms:.3} ms, TF32 {tf32_ms:.3}, BF16 into F32 {bf16_ms:.3} (cast {cast_ms:.3}, with the cast {with_cast_ms:.3}), BF16 into BF16 {all_bf16_ms:.3}"
                );
            }
        }
    }
}
