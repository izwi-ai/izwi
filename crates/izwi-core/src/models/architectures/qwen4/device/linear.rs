//! A dense projection on the device, `y = x Wᵀ`.
//!
//! A decode step's rows must not depend on how many rows share the call, so
//! a [`KernelPhase::Step`] runs a row-invariant kernel: CUDA's multi-row
//! GEMV (once its load-time check passes), Metal's multi-row mat-vec, or
//! one product per row. A span runs the tiled matmul.

use candle_core::{DType, Device, Tensor};

use super::super::checkpoint::Qwen4Checkpoint;
use super::super::linear::KernelPhase;
use crate::error::{Error, Result};

pub struct DeviceLinear {
    /// `[rows, cols]`.
    weight: Tensor,
    /// Zeros `[rows]` for Metal's mat-vec, which adds a bias.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    bias: Option<Tensor>,
    rows: usize,
    cols: usize,
}

impl DeviceLinear {
    pub fn new(weight: Tensor) -> Result<Self> {
        let (rows, cols) = weight.dims2()?;
        let bias = if weight.device().is_metal() {
            Some(Tensor::zeros(rows, weight.dtype(), weight.device())?)
        } else {
            None
        };
        Ok(Self {
            weight: weight.contiguous()?,
            bias,
            rows,
            cols,
        })
    }

    /// The BF16 matrices `names` (each `[rows_i, cols]`) stacked by rows, on
    /// `device` as `dtype`.
    pub fn stacked(
        checkpoint: &Qwen4Checkpoint,
        names: &[(&str, usize)],
        cols: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mut parts = names
            .iter()
            .map(|(name, rows)| checkpoint.tensor(name, &[*rows, cols], device, dtype))
            .collect::<Result<Vec<_>>>()?;
        Self::new(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Tensor::cat(&parts, 0)?
        })
    }

    /// Host F32 values `[rows, cols]` on `device` as `dtype`.
    pub fn from_host(
        values: Vec<f32>,
        rows: usize,
        cols: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::new(
            Tensor::from_vec(values, (rows, cols), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(device)?,
        )
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The weight `[rows, cols]`.
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bytes(&self) -> usize {
        self.weight.elem_count() * self.weight.dtype().size_in_bytes()
    }

    /// `x` `[n, cols]` → `[n, rows]` in `out`.
    pub fn forward(&self, x: &Tensor, phase: KernelPhase, out: DType) -> Result<Tensor> {
        let (n, cols) = x.dims2()?;
        if cols != self.cols {
            return Err(Error::InferenceError(format!(
                "a Qwen4 projection of {} columns got {cols}",
                self.cols
            )));
        }
        if phase == KernelPhase::Step {
            if let Some(y) = self.step_kernel(x, out)? {
                return Ok(y);
            }
        }
        let x = x.to_dtype(self.weight.dtype())?;
        let weight_t = self.weight.t()?;
        let y = if phase == KernelPhase::Step && n > 1 {
            let rows = (0..n)
                .map(|row| x.narrow(0, row, 1)?.matmul(&weight_t))
                .collect::<candle_core::Result<Vec<_>>>()?;
            Tensor::cat(&rows, 0)?
        } else {
            x.matmul(&weight_t)?
        };
        Ok(y.to_dtype(out)?)
    }

    /// The backend's row-invariant multi-row kernel, where it serves.
    #[allow(unused_variables)]
    fn step_kernel(&self, x: &Tensor, out: DType) -> Result<Option<Tensor>> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && crate::kernels::cuda::row_gemv::enabled() {
            use crate::kernels::cuda::row_gemv::{row_gemv, supported, RowGemvWeight};
            let weight = RowGemvWeight::Dense(&self.weight);
            if supported(x.dtype(), weight, out) {
                return Ok(Some(row_gemv(&x.contiguous()?, weight, out)?));
            }
        }
        #[cfg(feature = "metal")]
        if let Some(bias) = &self.bias {
            let x = x.to_dtype(self.weight.dtype())?.contiguous()?;
            if crate::kernels::metal_dense_mv::serves(&x, &self.weight, bias) {
                return Ok(Some(
                    crate::kernels::metal_dense_mv::linear(&x, &self.weight, bias)?
                        .to_dtype(out)?,
                ));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_row_does_not_depend_on_its_batch() {
        let values = (0..24 * 16)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect::<Vec<_>>();
        let linear = DeviceLinear::from_host(values, 24, 16, &Device::Cpu, DType::F32).unwrap();
        let x = Tensor::from_vec(
            (0..5 * 16).map(|i| (i as f32).sin()).collect::<Vec<_>>(),
            (5, 16),
            &Device::Cpu,
        )
        .unwrap();
        let batch = linear.forward(&x, KernelPhase::Step, DType::F32).unwrap();
        let alone = linear
            .forward(&x.narrow(0, 3, 1).unwrap(), KernelPhase::Step, DType::F32)
            .unwrap();
        assert_eq!(
            batch.get(3).unwrap().to_vec1::<f32>().unwrap(),
            alone.get(0).unwrap().to_vec1::<f32>().unwrap()
        );
        let span = linear.forward(&x, KernelPhase::Span, DType::F32).unwrap();
        let diff = (span - batch)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5);
    }
}
