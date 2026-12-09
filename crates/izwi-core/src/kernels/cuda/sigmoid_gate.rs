//! Sigmoid gates as one launch each on CUDA.
//!
//! A gated mixer output is `a * sigmoid(g)` cast to the trunk's 16-bit
//! dtype, and a MoE block's is `routed + shared * sigmoid(gate)` in F32. As
//! tensor operators each is four or five launches (casts, the sigmoid, the
//! product, the sum); [`gate`] and [`gated_add`] run each as one kernel with
//! the operators' own arithmetic, step by step, so the values are theirs
//! bit for bit. [`verify`] holds the kernels to the operators on the device;
//! until [`verify_and_enable`] has passed, and off CUDA or for dtypes the
//! kernels do not take, both functions run the operators.

use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::{DType, Device, Result, Tensor};

static VERIFIED: AtomicBool = AtomicBool::new(false);

/// Whether the kernels serve ([`verify_and_enable`] has passed here).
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

fn half(dtype: DType) -> bool {
    matches!(dtype, DType::BF16 | DType::F16)
}

/// `a * sigmoid(g)` as tensor operators, in `out`.
pub fn reference_gate(a: &Tensor, g: &Tensor, out: DType) -> Result<Tensor> {
    let gate = candle_nn::ops::sigmoid(&g.to_dtype(DType::F32)?)?;
    (a.to_dtype(DType::F32)? * gate)?.to_dtype(out)
}

/// `routed + shared * sigmoid(gate)` as tensor operators: F32.
pub fn reference_gated_add(routed: &Tensor, shared: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let gate = candle_nn::ops::sigmoid(gate)?;
    routed.to_dtype(DType::F32)? + shared.broadcast_mul(&gate)?
}

/// `a * sigmoid(g)` in `out`, the shape of `a`. `a` and `g` hold the same
/// number of values; the kernel takes `g` and `out` in one 16-bit dtype and
/// `a` in it or in F32.
pub fn gate(a: &Tensor, g: &Tensor, out: DType) -> Result<Tensor> {
    if a.elem_count() != g.elem_count() {
        candle_core::bail!(
            "a sigmoid gate of {:?} over values of {:?}",
            g.shape(),
            a.shape()
        )
    }
    #[cfg(feature = "cuda")]
    if enabled()
        && a.device().is_cuda()
        && half(out)
        && g.dtype() == out
        && (a.dtype() == out || a.dtype() == DType::F32)
        && a.elem_count() > 0
    {
        return cuda_impl::gate(a, g, out);
    }
    reference_gate(a, &g.reshape(a.shape())?, out)
}

/// `routed + shared * sigmoid(gate)` in F32: `routed` `[n, hidden]` in a
/// 16-bit dtype, `shared` `[n, hidden]` and `gate` `[n, 1]` in F32.
pub fn gated_add(routed: &Tensor, shared: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (n, hidden) = routed.dims2()?;
    if shared.dims2()? != (n, hidden) || gate.dims2()? != (n, 1) {
        candle_core::bail!(
            "a gated sum of {:?} and {:?} gated by {:?}",
            routed.shape(),
            shared.shape(),
            gate.shape()
        )
    }
    #[cfg(feature = "cuda")]
    if enabled()
        && routed.device().is_cuda()
        && half(routed.dtype())
        && shared.dtype() == DType::F32
        && gate.dtype() == DType::F32
        && n * hidden > 0
    {
        return cuda_impl::gated_add(routed, shared, gate, n, hidden);
    }
    reference_gated_add(routed, shared, gate)
}

/// The kernels against the tensor operators on xorshift values (gates out
/// to +-12, so both tails of the sigmoid), every form, bit for bit. Sets no
/// flag.
pub fn verify(device: &Device) -> Result<()> {
    if !device.is_cuda() {
        candle_core::bail!("the sigmoid gate kernels run on CUDA only")
    }
    #[cfg(feature = "cuda")]
    {
        use crate::kernels::numeric_check::xorshift_values;
        let (n, hidden) = (37usize, 96usize);
        let values = |seed: u64, scale: f32, shape: (usize, usize)| {
            Tensor::from_vec(
                xorshift_values(shape.0 * shape.1, seed, scale),
                shape,
                device,
            )
        };
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            Ok(t.to_dtype(DType::F32)?
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        let a = values(0x5A01, 3.0, (n, hidden))?;
        let g = values(0x5A02, 12.0, (n, hidden))?;
        let shared = values(0x5A03, 2.0, (n, hidden))?;
        let row_gate = values(0x5A04, 12.0, (n, 1))?;
        for t in [DType::BF16, DType::F16] {
            let g = g.to_dtype(t)?;
            for a in [a.clone(), a.to_dtype(t)?] {
                let got = cuda_impl::gate(&a, &g, t)?;
                if got.dtype() != t || bits(&got)? != bits(&reference_gate(&a, &g, t)?)? {
                    candle_core::bail!(
                        "sigmoid gate of {:?} values into {t:?} differs from the operators",
                        a.dtype()
                    )
                }
            }
            let routed = a.to_dtype(t)?;
            let got = cuda_impl::gated_add(&routed, &shared, &row_gate, n, hidden)?;
            if bits(&got)? != bits(&reference_gated_add(&routed, &shared, &row_gate)?)? {
                candle_core::bail!("gated sum over {t:?} rows differs from the operators")
            }
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    candle_core::bail!("built without CUDA")
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaDType, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{CudaStorage, DType, Result, Shape, Storage, Tensor};

    const MODULE: &str = "izwi_sigmoid_gate";
    const THREADS: usize = 256;

    fn view<'a, T: CudaDType>(storage: &'a Storage, tensor: &Tensor) -> Result<CudaView<'a, T>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("sigmoid gate operands must be CUDA tensors")
        };
        let Some((start, end)) = tensor.layout().contiguous_offsets() else {
            candle_core::bail!("sigmoid gate operands must be contiguous")
        };
        Ok(cuda.as_cuda_slice::<T>()?.slice(start..end))
    }

    fn grid(total: usize) -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (
                u32::try_from(total.div_ceil(THREADS))
                    .map_err(|_| candle_core::Error::Msg("sigmoid gate grid".into()))?,
                1,
                1,
            ),
            block_dim: (THREADS as u32, 1, 1),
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

    fn tensor(storage: CudaStorage, shape: &Shape) -> Tensor {
        Tensor::from_storage(
            Storage::Cuda(storage),
            shape.clone(),
            BackpropOp::none(),
            false,
        )
    }

    pub(super) fn gate(a: &Tensor, g: &Tensor, out: DType) -> Result<Tensor> {
        let device = a.device().as_cuda_device()?;
        let (a, g) = (a.contiguous()?, g.contiguous()?);
        let total = a.elem_count();
        let (a_storage, _) = a.storage_and_layout();
        let (g_storage, _) = g.storage_and_layout();
        let name = format!("izwi_sgate_{}_{}", suffix(a.dtype()), suffix(out));
        let function =
            device.get_or_load_custom_func(&name, MODULE, super::super::cuda_ptx::SIGMOID_GATE)?;
        macro_rules! run {
            ($a:ty, $t:ty) => {{
                let a_view = view::<$a>(&a_storage, &a)?;
                let g_view = view::<$t>(&g_storage, &g)?;
                // SAFETY: the kernel writes every element of `y`.
                let y = unsafe { device.alloc::<$t>(total)? };
                let mut builder = function.builder();
                builder.arg(&a_view);
                builder.arg(&g_view);
                builder.arg(&y);
                candle_core::builder_arg!(builder, total as i64);
                // SAFETY: argument order and types match the kernel; the
                // three buffers hold `total` values.
                unsafe { builder.launch(grid(total)?) }.w()?;
                CudaStorage::wrap_cuda_slice(y, device.clone())
            }};
        }
        let storage = match (a.dtype(), out) {
            (DType::F32, DType::BF16) => run!(f32, half::bf16),
            (DType::BF16, DType::BF16) => run!(half::bf16, half::bf16),
            (DType::F32, DType::F16) => run!(f32, half::f16),
            (DType::F16, DType::F16) => run!(half::f16, half::f16),
            (from, to) => candle_core::bail!("no sigmoid gate kernel from {from:?} to {to:?}"),
        };
        Ok(tensor(storage, a.shape()))
    }

    pub(super) fn gated_add(
        routed: &Tensor,
        shared: &Tensor,
        gate: &Tensor,
        n: usize,
        hidden: usize,
    ) -> Result<Tensor> {
        let device = routed.device().as_cuda_device()?;
        let (routed, shared, gate) = (
            routed.contiguous()?,
            shared.contiguous()?,
            gate.contiguous()?,
        );
        let total = n * hidden;
        let (routed_storage, _) = routed.storage_and_layout();
        let (shared_storage, _) = shared.storage_and_layout();
        let (gate_storage, _) = gate.storage_and_layout();
        let shared_view = view::<f32>(&shared_storage, &shared)?;
        let gate_view = view::<f32>(&gate_storage, &gate)?;
        let name = format!("izwi_sgate_add_{}", suffix(routed.dtype()));
        let function =
            device.get_or_load_custom_func(&name, MODULE, super::super::cuda_ptx::SIGMOID_GATE)?;
        // SAFETY: the kernel writes every element of `y`.
        let y = unsafe { device.alloc::<f32>(total)? };
        let hidden_arg = i32::try_from(hidden)
            .map_err(|_| candle_core::Error::Msg("sigmoid gate width".into()))?;
        macro_rules! run {
            ($t:ty) => {{
                let routed_view = view::<$t>(&routed_storage, &routed)?;
                let mut builder = function.builder();
                builder.arg(&routed_view);
                builder.arg(&shared_view);
                builder.arg(&gate_view);
                builder.arg(&y);
                candle_core::builder_arg!(builder, total as i64, hidden_arg);
                // SAFETY: argument order and types match the kernel; `gate`
                // holds one value a row of `hidden` values.
                unsafe { builder.launch(grid(total)?) }.w()?;
            }};
        }
        match routed.dtype() {
            DType::BF16 => run!(half::bf16),
            DType::F16 => run!(half::f16),
            other => candle_core::bail!("no gated sum kernel over {other:?} rows"),
        }
        Ok(tensor(
            CudaStorage::wrap_cuda_slice(y, device.clone()),
            &Shape::from((n, hidden)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off CUDA both functions are the operators.
    #[test]
    fn the_cpu_runs_the_operators() -> Result<()> {
        let device = Device::Cpu;
        let a = Tensor::new(&[[1.0f32, -2.0], [0.5, 4.0]], &device)?;
        let g = Tensor::new(&[[0.0f32, 1.0], [-1.0, 30.0]], &device)?;
        let got = gate(&a, &g, DType::F32)?.to_vec2::<f32>()?;
        assert_eq!(got[0][0], 0.5);
        assert!((got[1][1] - 4.0).abs() < 1e-6);
        let row_gate = Tensor::new(&[[0.0f32], [30.0]], &device)?;
        let sum = gated_add(&a, &g, &row_gate)?.to_vec2::<f32>()?;
        assert_eq!(sum[0][0], 1.0);
        assert!((sum[1][1] - 34.0).abs() < 1e-5);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_kernels_match_the_operators() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        verify(&device).unwrap();
    }
}
