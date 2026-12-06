//! Projections of the host trunk in their resident form.
//!
//! | Weight | CPU form |
//! |---|---|
//! | Routed experts (E4M3 x F32 block scales) | Q8_0 of the exact F32 dequantization |
//! | Dense projections, shared expert, LM head (BF16) | Q8_0 |
//! | A projection class whose Q8_0 self-check fails | F32 |
//! | Router, gates, gated-residual projections, n-gram key/value | F32 |
//!
//! Every layer takes and returns F32 rows `[m, cols]` -> `[m, rows]`. The
//! caller names the [`KernelPhase`]: a step (decode rows of several requests)
//! runs Candle's row-wise Q8_0 kernel, so a row never depends on its batch; a
//! span (one request's prefill) expands Q8_0 tiles to F32 and multiplies them.

use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use half::f16;

use crate::error::{Error, Result};

/// Q8_0 holds 32 values per block.
pub const Q8_0_BLOCK: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
/// A span expands Q8_0 weights in tiles of this many rows.
const CPU_TILE_ROWS: usize = 256;

/// Which kernels a forward runs. The caller chooses it, never the row count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelPhase {
    /// Decode: one row per request, row-wise kernels only.
    Step,
    /// Prefill: rows of one request, tile kernels allowed.
    Span,
}

/// How a CPU projection is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightForm {
    Q8_0,
    F32,
}

impl WeightForm {
    pub fn bytes(self, rows: usize, cols: usize) -> usize {
        match self {
            Self::Q8_0 => rows * cols / Q8_0_BLOCK * Q8_0_BLOCK_BYTES,
            Self::F32 => rows * cols * 4,
        }
    }
}

enum Weight {
    Q8_0(QMatMul),
    F32(Tensor),
}

/// A loaded projection `[rows, cols]` (no bias).
pub struct Qwen4Linear {
    weight: Weight,
    rows: usize,
    cols: usize,
}

impl std::fmt::Debug for Qwen4Linear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Linear")
            .field("form", &self.form())
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

fn load_error(message: impl Into<String>) -> Error {
    Error::ModelLoadError(format!("Qwen4 linear: {}", message.into()))
}

/// Q8_0 blocks (an F16 scale, then 32 signed bytes) of the row-major
/// `[rows, cols]` matrix whose row `r` `value` writes, quantized as ggml's
/// reference quantizer does (`d = amax / 127`, `round(x / d)`).
pub(crate) fn q8_0_bytes(
    rows: usize,
    cols: usize,
    value: impl Fn(usize, &mut [f32]) + Sync,
) -> Vec<u8> {
    use rayon::prelude::*;
    let row_bytes = cols / Q8_0_BLOCK * Q8_0_BLOCK_BYTES;
    let mut out = vec![0u8; rows * row_bytes];
    out.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(row, bytes)| {
            let mut values = vec![0f32; cols];
            value(row, &mut values);
            for (block, chunk) in values.as_chunks::<Q8_0_BLOCK>().0.iter().enumerate() {
                let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let inverse = if d != 0.0 { 1.0 / d } else { 0.0 };
                let dst = &mut bytes[block * Q8_0_BLOCK_BYTES..(block + 1) * Q8_0_BLOCK_BYTES];
                dst[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for (slot, v) in dst[2..].iter_mut().zip(chunk) {
                    *slot = (v * inverse).round() as i8 as u8;
                }
            }
        });
    out
}

fn q8_matmul(rows: usize, cols: usize, bytes: Vec<u8>) -> Result<QMatMul> {
    let storage = QStorage::from_data(
        std::borrow::Cow::Owned(bytes),
        &Device::Cpu,
        GgmlDType::Q8_0,
    )?;
    Ok(QMatMul::QTensor(std::sync::Arc::new(QTensor::new(
        storage,
        (rows, cols),
    )?)))
}

impl Qwen4Linear {
    /// The layer whose row-major `[rows, cols]` weights row `r` `value`
    /// writes (exact F32), in `form`. A form that cannot hold the shape
    /// (Q8_0 needs whole 32-column blocks) falls back to F32.
    pub fn from_rows(
        rows: usize,
        cols: usize,
        form: WeightForm,
        value: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(load_error(format!("an empty projection [{rows}, {cols}]")));
        }
        let weight = match form {
            WeightForm::Q8_0 if cols.is_multiple_of(Q8_0_BLOCK) => {
                Weight::Q8_0(q8_matmul(rows, cols, q8_0_bytes(rows, cols, value))?)
            }
            _ => {
                let mut values = vec![0f32; rows * cols];
                for (row, out) in values.chunks_exact_mut(cols).enumerate() {
                    value(row, out);
                }
                Weight::F32(Tensor::from_vec(values, (rows, cols), &Device::Cpu)?)
            }
        };
        Ok(Self { weight, rows, cols })
    }

    /// The layer over row-major `values` `[rows, cols]`.
    pub fn from_values(
        values: Vec<f32>,
        rows: usize,
        cols: usize,
        form: WeightForm,
    ) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(load_error(format!(
                "{} values do not fill [{rows}, {cols}]",
                values.len()
            )));
        }
        if form == WeightForm::F32 || !cols.is_multiple_of(Q8_0_BLOCK) {
            return Ok(Self {
                weight: Weight::F32(Tensor::from_vec(values, (rows, cols), &Device::Cpu)?),
                rows,
                cols,
            });
        }
        Self::from_rows(rows, cols, form, |row, out| {
            out.copy_from_slice(&values[row * cols..(row + 1) * cols])
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn form(&self) -> WeightForm {
        match &self.weight {
            Weight::Q8_0(_) => WeightForm::Q8_0,
            Weight::F32(_) => WeightForm::F32,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.form().bytes(self.rows, self.cols)
    }

    /// `x @ W.T` for host rows `x` (`m` rows of `cols`): `m` rows of `rows`.
    pub fn forward(&self, x: &[f32], m: usize, phase: KernelPhase) -> Result<Vec<f32>> {
        if x.len() != m * self.cols {
            return Err(Error::InferenceError(format!(
                "linear [{}, {}] got {} values for {m} rows",
                self.rows,
                self.cols,
                x.len()
            )));
        }
        if m == 0 {
            return Ok(Vec::new());
        }
        let input = Tensor::from_slice(x, (m, self.cols), &Device::Cpu)?;
        let out = match &self.weight {
            Weight::Q8_0(q) => match (phase, q) {
                (KernelPhase::Span, QMatMul::QTensor(qt)) => {
                    crate::kernels::cpu_q8::dequant_tile_matmul(&input, qt, CPU_TILE_ROWS)?
                }
                _ => q.forward(&input)?,
            },
            // A step multiplies row by row: the matmul's blocking depends on
            // the row count, and a row must not depend on its batch.
            Weight::F32(w) if phase == KernelPhase::Step && m > 1 => {
                let wt = w.t()?;
                let rows = (0..m)
                    .map(|row| input.narrow(0, row, 1)?.matmul(&wt))
                    .collect::<candle_core::Result<Vec<_>>>()?;
                Tensor::cat(&rows, 0)?
            }
            Weight::F32(w) => input.matmul(&w.t()?)?,
        };
        Ok(out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(values: &[f32], x: &[f32], cols: usize) -> Vec<f32> {
        x.chunks_exact(cols)
            .flat_map(|row| {
                values
                    .chunks_exact(cols)
                    .map(move |w| w.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
            })
            .collect()
    }

    #[test]
    fn both_forms_compute_the_projection_on_both_phases() {
        let (rows, cols, m) = (48, 64, 3);
        let values = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 97.0)
            .collect::<Vec<_>>();
        let x = (0..m * cols)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 11.0)
            .collect::<Vec<_>>();
        let expected = reference(&values, &x, cols);
        for form in [WeightForm::F32, WeightForm::Q8_0] {
            let layer = Qwen4Linear::from_values(values.clone(), rows, cols, form).unwrap();
            assert_eq!(layer.form(), form);
            for phase in [KernelPhase::Step, KernelPhase::Span] {
                let out = layer.forward(&x, m, phase).unwrap();
                let worst = out
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let bound = if form == WeightForm::F32 { 1e-5 } else { 0.05 };
                assert!(worst < bound, "{form:?} {phase:?}: {worst}");
            }
        }
        // A width Q8_0 cannot block stays F32.
        let odd = Qwen4Linear::from_values(vec![0.5; 4 * 5], 4, 5, WeightForm::Q8_0).unwrap();
        assert_eq!(odd.form(), WeightForm::F32);
    }
}
