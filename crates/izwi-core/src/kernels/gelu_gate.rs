//! The tanh-GELU gate over a packed `[gate | up]` projection, on CPU and
//! CUDA: `out[r, i] = O(gelu_tanh(gate[r, i]) * up[r, i])` with the
//! arithmetic in F32 and
//! `gelu_tanh(v) = 0.5 v (1 + tanh(sqrt(2 / pi) (v + 0.044715 v^3)))`
//! (PyTorch's `gelu(approximate="tanh")`, Gemma's `gelu_pytorch_tanh`).
//!
//! A gated MLP that packs its gate and up weights into one projection runs
//! one product and this one launch, where the eager form ran a slice, the
//! activation (several launches), a second slice and a product. Each value
//! is computed in F32 and rounded once; the eager chain in a 16-bit dtype
//! rounds after the activation and again after the product, so the two
//! differ by rounding. A row's bits depend on that row alone. Metal has no
//! form of its own and runs the reference.
use candle_core::{DType, Device, Result, Tensor};

fn tag(dtype: DType) -> Result<&'static str> {
    Ok(match dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        other => candle_core::bail!("the GELU gate does not take {other:?}"),
    })
}

/// The kernels' operands: `packed`'s rows and width, and the dtype mix's
/// name.
#[cfg(feature = "cuda")]
fn launch(packed: &Tensor, out: DType) -> Result<(usize, usize, String)> {
    let (rows, columns) = packed.dims2()?;
    let name = format!("{}_{}", tag(packed.dtype())?, tag(out)?);
    Ok((rows, columns / 2, name))
}

/// The gate of `packed` `[rows, 2 * width]` (gate columns first) into `out`.
pub fn gelu_gate(packed: &Tensor, out: DType) -> Result<Tensor> {
    let (_, columns) = packed.dims2()?;
    if columns == 0 || !columns.is_multiple_of(2) {
        candle_core::bail!(
            "the GELU gate takes [rows, 2 * width], got {:?}",
            packed.dims()
        )
    }
    tag(packed.dtype())?;
    tag(out)?;
    let packed = packed.contiguous()?;
    match packed.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda_impl::run(&packed, out),
        Device::Cpu => reference(&packed, out),
        #[allow(unreachable_patterns)]
        _ => reference(&packed, out),
    }
}

/// The eager chain in F32: both halves to F32, tanh-GELU of the gate, the
/// product.
pub fn reference(packed: &Tensor, out: DType) -> Result<Tensor> {
    let width = packed.dim(1)? / 2;
    let gate = packed.narrow(1, 0, width)?.to_dtype(DType::F32)?;
    let up = packed.narrow(1, width, width)?.to_dtype(DType::F32)?;
    (gate.gelu()? * up)?.to_dtype(out)
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Result, Shape, Storage, Tensor};

    pub(super) fn run(packed: &Tensor, out: DType) -> Result<Tensor> {
        let device = packed.device().as_cuda_device()?;
        let (rows, width, name) = super::launch(packed, out)?;
        let exported = ["f32_f32", "f16_f16", "bf16_bf16", "f32_f16", "f32_bf16"];
        if !exported.contains(&name.as_str()) {
            candle_core::bail!("the CUDA GELU gate has no {name} form")
        }
        let function = device.get_or_load_custom_func(
            &format!("izwi_gelu_gate_{name}"),
            "izwi_gelu_gate",
            super::super::cuda::cuda_ptx_gelu_gate(),
        )?;
        let (storage, layout) = packed.storage_and_layout();
        let Storage::Cuda(cuda) = &*storage else {
            candle_core::bail!("the CUDA GELU gate needs a CUDA tensor")
        };
        let start = layout.start_offset();
        let count = rows * 2 * width;
        let config = LaunchConfig {
            grid_dim: (width.div_ceil(256) as u32, rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! go {
            ($i:ty, $o:ty) => {{
                let x = cuda.as_cuda_slice::<$i>()?.slice(start..start + count);
                // SAFETY: the kernel writes every output element.
                let y = unsafe { device.alloc::<$o>(rows * width)? };
                let mut builder = function.builder();
                builder.arg(&x);
                builder.arg(&y);
                candle_core::builder_arg!(builder, width as i32);
                // SAFETY: argument order and types match the kernel.
                unsafe { builder.launch(config) }.w()?;
                Tensor::from_storage(
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(y, device.clone())),
                    Shape::from((rows, width)),
                    BackpropOp::none(),
                    false,
                )
            }};
        }
        use half::{bf16, f16};
        Ok(match (packed.dtype(), out) {
            (DType::F32, DType::F32) => go!(f32, f32),
            (DType::F16, DType::F16) => go!(f16, f16),
            (DType::BF16, DType::BF16) => go!(bf16, bf16),
            (DType::F32, DType::F16) => go!(f32, f16),
            _ => go!(f32, bf16),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::numeric_check::xorshift_values;

    fn packed(rows: usize, width: usize, dtype: DType, device: &Device) -> Tensor {
        Tensor::from_vec(
            xorshift_values(rows * 2 * width, 41, 6.0),
            (rows, 2 * width),
            &Device::Cpu,
        )
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .to_device(device)
        .unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    fn matches_the_eager_chain(device: &Device, mixes: &[(DType, DType)]) {
        for &(input, out) in mixes {
            let x = packed(3, 6144, input, device);
            let got = gelu_gate(&x, out).unwrap();
            assert_eq!(got.dims(), [3, 6144]);
            assert_eq!(got.dtype(), out);
            let want = reference(&packed(3, 6144, input, &Device::Cpu), out).unwrap();
            let tolerance = if out == DType::F32 { 1e-5 } else { 1e-2 };
            for (a, e) in host(&got).iter().zip(&host(&want)) {
                assert!(
                    (a - e).abs() <= tolerance * e.abs().max(1.0),
                    "{input:?}->{out:?}: {a} {e}"
                );
            }
        }
    }

    #[test]
    fn the_cpu_form_is_the_eager_chain() {
        matches_the_eager_chain(
            &Device::Cpu,
            &[(DType::F32, DType::F32), (DType::BF16, DType::BF16)],
        );
        assert!(gelu_gate(
            &packed(1, 3, DType::F32, &Device::Cpu)
                .narrow(1, 0, 5)
                .unwrap(),
            DType::F32
        )
        .is_err());
    }

    #[test]
    fn the_reference_is_the_published_formula() {
        let (g, u) = (1.25f32, -0.5f32);
        let x = Tensor::new(&[[g, -g, u, u]], &Device::Cpu).unwrap();
        let got = host(&reference(&x, DType::F32).unwrap());
        let gelu = |v: f32| {
            0.5 * v
                * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh())
        };
        assert!((got[0] - gelu(g) * u).abs() < 1e-6);
        assert!((got[1] - gelu(-g) * u).abs() < 1e-6);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_the_eager_chain() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        matches_the_eager_chain(
            &device,
            &[
                (DType::F32, DType::F32),
                (DType::BF16, DType::BF16),
                (DType::F16, DType::F16),
            ],
        );
    }
}
