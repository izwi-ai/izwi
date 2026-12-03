//! Dense projections of a few rows on the CPU: `y = x Wᵀ` for `x`
//! `[rows, in]` F32, threaded over the weight's rows, the weight kept in
//! BF16 when its values are BF16's.
//!
//! Candle's CPU matmul sizes its threads from the product's shape and runs a
//! one-row product (a decode step) on one thread: a 3B decoder read its
//! 12.8 GB of F32 weights at one core's memory bandwidth, one token a second
//! on a 26-core Xeon. Here every output is one dot product of a weight row
//! with an activation row, output rows are split across the rayon pool, and
//! a checkpoint stored in BF16 stays 16 bits a weight (widening BF16 to F32
//! is a shift), which halves the bytes a token reads and the model's memory.
//!
//! Each dot product sums in one fixed order ([`LANES`] running sums over the
//! row, then the lanes in order), whatever the row count, the thread count
//! or the instruction set, so a decode row's output does not depend on the
//! rows beside it.
//!
//! A call of more than [`DOT_ROWS`] rows is a prompt: there a tile of weight
//! rows is widened to F32 once and multiplied by the platform's SGEMM, which
//! reads the tile once for every row.

use std::sync::Arc;

use candle_core::{CpuStorage, CustomOp1, DType, Layout, Result, Shape, Tensor};
use rayon::prelude::*;

/// Running sums of a dot product.
const LANES: usize = 16;

/// The most rows the dot-product form takes; more go through SGEMM tiles.
pub const DOT_ROWS: usize = 32;

/// Weight rows an SGEMM tile widens at a time (6 MB of F32 at 3,072 inputs).
const TILE_ROWS: usize = 512;

/// Weight rows a task takes: enough work to be worth a task, small enough
/// that a 3,072-row projection spreads over every core.
const TASK_ROWS: usize = 16;

/// Kill switch for this kernel in the families that use it.
pub(crate) const CPU_ROWS_LINEAR_ENV: &str = "IZWI_CPU_ROWS_LINEAR";

/// Whether dense CPU projections run through [`CpuRowsLinear`]
/// (`IZWI_CPU_ROWS_LINEAR`, default on).
pub(crate) fn cpu_rows_linear_enabled() -> bool {
    static ON: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(CPU_ROWS_LINEAR_ENV, true));
    ON.get()
}

#[derive(Debug)]
enum Weights {
    /// BF16 bit patterns, row-major `[out, in]`.
    Bf16(Vec<u16>),
    F32(Vec<f32>),
}

#[derive(Debug)]
struct Inner {
    weights: Weights,
    out: usize,
    input: usize,
}

/// A CPU `[out, in]` weight prepared for [`CpuRowsLinear::forward`].
#[derive(Debug, Clone)]
pub struct CpuRowsLinear {
    inner: Arc<Inner>,
}

impl CpuRowsLinear {
    /// `weight` `[out, in]` (any float dtype, on the CPU), kept as BF16 when
    /// every value is one (a BF16 checkpoint loaded as F32), else as F32.
    pub fn new(weight: &Tensor) -> Result<Self> {
        let (out, input) = weight.dims2()?;
        if !weight.device().is_cpu() {
            candle_core::bail!("cpu-rows-linear needs a CPU weight")
        }
        let values = weight
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let is_bf16 = values
            .par_chunks(1 << 16)
            .all(|chunk| chunk.iter().all(|value| value.to_bits() & 0xffff == 0));
        let weights = if is_bf16 {
            Weights::Bf16(
                values
                    .par_iter()
                    .map(|value| (value.to_bits() >> 16) as u16)
                    .collect(),
            )
        } else {
            Weights::F32(values)
        };
        Ok(Self {
            inner: Arc::new(Inner {
                weights,
                out,
                input,
            }),
        })
    }

    /// Whether the weight is held in 16 bits.
    pub fn is_bf16(&self) -> bool {
        matches!(self.inner.weights, Weights::Bf16(_))
    }

    pub fn out_features(&self) -> usize {
        self.inner.out
    }

    /// `x` `[rows, in]` F32 on the CPU → `[rows, out]` F32: dot products up
    /// to [`DOT_ROWS`] rows, SGEMM tiles above.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.contiguous()?.apply_op1_no_bwd(&RowsOp {
            inner: self.inner.clone(),
            dots_only: false,
        })
    }

    /// [`Self::forward`] as dot products whatever the row count, so every
    /// row is the same bits in any call.
    pub fn forward_rows_apart(&self, x: &Tensor) -> Result<Tensor> {
        x.contiguous()?.apply_op1_no_bwd(&RowsOp {
            inner: self.inner.clone(),
            dots_only: true,
        })
    }
}

/// A dense `[out, in]` weight as its family multiplies it: the tensor, or on
/// the CPU the row kernel (which then holds the only copy of the weight).
#[derive(Debug, Clone)]
pub enum DenseWeight {
    Tensor(Tensor),
    CpuRows(CpuRowsLinear),
}

impl DenseWeight {
    /// The row kernel for an F32 weight on the CPU (unless
    /// `IZWI_CPU_ROWS_LINEAR` is off), else the tensor as it is.
    pub fn new(weight: Tensor) -> Result<Self> {
        if weight.device().is_cpu()
            && weight.dtype() == DType::F32
            && weight.rank() == 2
            && cpu_rows_linear_enabled()
        {
            return Ok(Self::CpuRows(CpuRowsLinear::new(&weight)?));
        }
        Ok(Self::Tensor(weight))
    }

    pub fn out_features(&self) -> Result<usize> {
        Ok(match self {
            Self::Tensor(weight) => weight.dim(0)?,
            Self::CpuRows(weight) => weight.out_features(),
        })
    }
}

/// `y = x Wᵀ` for a few rows of `x` against a weight the caller keeps as an
/// ordinary F32 CPU tensor: the same threaded dot products as
/// [`CpuRowsLinear`], reading the weight where it is stored, with no second
/// copy. `x` is `[.., in]` and the result `[.., out]`.
///
/// `None` when the kernel does not apply (not the CPU, not F32, a strided
/// weight, more than [`DOT_ROWS`] rows, or `IZWI_CPU_ROWS_LINEAR` off); the
/// caller then multiplies as it always did.
pub fn few_rows_product(weight: &Tensor, x: &Tensor) -> Result<Option<Tensor>> {
    if !(x.device().is_cpu() && weight.device().is_cpu())
        || x.dtype() != DType::F32
        || weight.dtype() != DType::F32
        || weight.rank() != 2
        || x.rank() == 0
        || !weight.is_contiguous()
        || !cpu_rows_linear_enabled()
    {
        return Ok(None);
    }
    let (out, input) = weight.dims2()?;
    let dims = x.dims();
    if input == 0 || dims[dims.len() - 1] != input {
        return Ok(None);
    }
    let rows = x.elem_count() / input;
    if rows == 0 || rows > DOT_ROWS {
        return Ok(None);
    }
    let product = x
        .contiguous()?
        .reshape((rows, input))?
        .apply_op2_no_bwd(weight, &BorrowedRowsOp)?;
    let mut shape = dims[..dims.len() - 1].to_vec();
    shape.push(out);
    product.reshape(shape).map(Some)
}

/// [`few_rows_product`]'s op: `[rows, in]` activations and an `[out, in]`
/// weight to `[rows, out]`.
struct BorrowedRowsOp;

impl candle_core::CustomOp2 for BorrowedRowsOp {
    fn name(&self) -> &'static str {
        "cpu-few-rows-product"
    }

    fn cpu_fwd(
        &self,
        x_storage: &CpuStorage,
        x_layout: &Layout,
        weight_storage: &CpuStorage,
        weight_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (CpuStorage::F32(x), CpuStorage::F32(weight)) = (x_storage, weight_storage) else {
            candle_core::bail!("cpu-few-rows-product only supports F32")
        };
        let (Some((x_start, x_end)), Some((weight_start, weight_end))) = (
            x_layout.contiguous_offsets(),
            weight_layout.contiguous_offsets(),
        ) else {
            candle_core::bail!("cpu-few-rows-product requires contiguous operands")
        };
        let (rows, input) = x_layout.shape().dims2()?;
        let (out, weight_input) = weight_layout.shape().dims2()?;
        if input != weight_input || rows == 0 || input == 0 {
            candle_core::bail!(
                "cpu-few-rows-product got [{rows}, {input}] against [{out}, {weight_input}]"
            )
        }
        let x = &x[x_start..x_end];
        let weight = &weight[weight_start..weight_end];
        // Weight-row major, so each task writes its own rows: `[out, rows]`.
        let mut products = vec![0f32; out * rows];
        products
            .par_chunks_mut(TASK_ROWS * rows)
            .enumerate()
            .for_each(|(task, block)| {
                borrowed_task_rows(weight, input, task * TASK_ROWS, x, rows, block);
            });
        if rows == 1 {
            return Ok((CpuStorage::F32(products), Shape::from((rows, out))));
        }
        let mut y = vec![0f32; rows * out];
        for (o, row) in products.chunks_exact(rows).enumerate() {
            for (r, value) in row.iter().enumerate() {
                y[r * out + o] = *value;
            }
        }
        Ok((CpuStorage::F32(y), Shape::from((rows, out))))
    }
}

/// [`task_rows`] for a borrowed F32 weight.
fn borrowed_task_rows(
    weight: &[f32],
    input: usize,
    first: usize,
    x: &[f32],
    rows: usize,
    block: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected on this CPU.
            unsafe { borrowed_task_rows_avx2(weight, input, first, x, rows, block) };
            return;
        }
    }
    borrowed_task_rows_body(weight, input, first, x, rows, block);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn borrowed_task_rows_avx2(
    weight: &[f32],
    input: usize,
    first: usize,
    x: &[f32],
    rows: usize,
    block: &mut [f32],
) {
    borrowed_task_rows_body(weight, input, first, x, rows, block);
}

#[inline(always)]
fn borrowed_task_rows_body(
    weight: &[f32],
    input: usize,
    first: usize,
    x: &[f32],
    rows: usize,
    block: &mut [f32],
) {
    for (index, products) in block.chunks_exact_mut(rows).enumerate() {
        let weight = &weight[(first + index) * input..(first + index + 1) * input];
        for (product, activation) in products.iter_mut().zip(x.chunks_exact(input)) {
            *product = dot(weight, activation);
        }
    }
}

struct RowsOp {
    inner: Arc<Inner>,
    dots_only: bool,
}

impl CustomOp1 for RowsOp {
    fn name(&self) -> &'static str {
        "cpu-rows-linear"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let inner = &*self.inner;
        let CpuStorage::F32(values) = storage else {
            candle_core::bail!("cpu-rows-linear only supports F32 input")
        };
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("cpu-rows-linear requires contiguous input")
        };
        let (rows, input) = layout.shape().dims2()?;
        if input != inner.input {
            candle_core::bail!(
                "cpu-rows-linear expects [rows, {}], got [{rows}, {input}]",
                inner.input
            )
        }
        let x = &values[start..end];
        let out = inner.out;
        if rows > DOT_ROWS && !self.dots_only {
            let mut y = vec![0f32; rows * out];
            let mut wide = Vec::new();
            for first in (0..out).step_by(TILE_ROWS) {
                let tile_rows = TILE_ROWS.min(out - first);
                let span = first * input..(first + tile_rows) * input;
                let tile = match &inner.weights {
                    Weights::F32(values) => &values[span],
                    Weights::Bf16(bits) => {
                        wide.resize(tile_rows * input, 0f32);
                        wide.par_chunks_mut(input)
                            .zip(bits[span].par_chunks(input))
                            .for_each(|(wide, bits)| widen(bits, wide));
                        &wide[..]
                    }
                };
                super::cpu_q8::tile_product(x, rows, input, tile, tile_rows, &mut y, out, first);
            }
            return Ok((CpuStorage::F32(y), Shape::from((rows, out))));
        }
        // Weight-row major, so each task writes its own rows: `[out, rows]`.
        let mut products = vec![0f32; out * rows];
        if rows > 0 && input > 0 {
            products
                .par_chunks_mut(TASK_ROWS * rows)
                .enumerate()
                .for_each(|(task, block)| {
                    let first = task * TASK_ROWS;
                    task_rows(&inner.weights, input, first, x, rows, block);
                });
        }
        let mut y = vec![0f32; rows * out];
        if rows == 1 {
            y.copy_from_slice(&products);
        } else {
            for (o, row) in products.chunks_exact(rows.max(1)).enumerate() {
                for (r, value) in row.iter().enumerate() {
                    y[r * out + o] = *value;
                }
            }
        }
        Ok((CpuStorage::F32(y), Shape::from((rows, out))))
    }
}

/// Weight rows `first..` (as many as `block` holds) against every row of
/// `x`, with the widest instruction set the CPU has (the sums are the same
/// in each).
fn task_rows(
    weights: &Weights,
    input: usize,
    first: usize,
    x: &[f32],
    rows: usize,
    block: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected on this CPU.
            unsafe { task_rows_avx2(weights, input, first, x, rows, block) };
            return;
        }
    }
    task_rows_body(weights, input, first, x, rows, block);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn task_rows_avx2(
    weights: &Weights,
    input: usize,
    first: usize,
    x: &[f32],
    rows: usize,
    block: &mut [f32],
) {
    task_rows_body(weights, input, first, x, rows, block);
}

#[inline(always)]
fn task_rows_body(
    weights: &Weights,
    input: usize,
    first: usize,
    x: &[f32],
    rows: usize,
    block: &mut [f32],
) {
    match weights {
        Weights::F32(values) => {
            for (index, products) in block.chunks_exact_mut(rows).enumerate() {
                let weight = &values[(first + index) * input..(first + index + 1) * input];
                for (product, activation) in products.iter_mut().zip(x.chunks_exact(input)) {
                    *product = dot(weight, activation);
                }
            }
        }
        Weights::Bf16(bits) => {
            let mut wide = vec![0f32; input];
            for (index, products) in block.chunks_exact_mut(rows).enumerate() {
                let weight = &bits[(first + index) * input..(first + index + 1) * input];
                widen(weight, &mut wide);
                for (product, activation) in products.iter_mut().zip(x.chunks_exact(input)) {
                    *product = dot(&wide, activation);
                }
            }
        }
    }
}

/// BF16 bit patterns as F32.
#[inline(always)]
fn widen(bits: &[u16], wide: &mut [f32]) {
    for (value, &half) in wide.iter_mut().zip(bits) {
        *value = f32::from_bits((half as u32) << 16);
    }
}

/// `Σ a·b` in [`LANES`] running sums, then the lanes and the tail in order.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; LANES];
    let chunks = a.len() / LANES;
    for (a, b) in a
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(b.as_chunks::<LANES>().0)
    {
        for lane in 0..LANES {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    let mut sum = 0f32;
    for lane in lanes {
        sum += lane;
    }
    for index in chunks * LANES..a.len() {
        sum += a[index] * b[index];
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn matrix(rows: usize, cols: usize, seed: u64) -> Tensor {
        let mut state = seed;
        let values = (0..rows * cols)
            .map(|_| {
                state = crate::models::shared::noise::mix(state.wrapping_add(1));
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (rows, cols), &Device::Cpu).unwrap()
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    /// The kernel is the matmul up to summation order, in F32 and (for a
    /// weight whose values are BF16's) in 16 bits, at widths with and
    /// without a tail.
    #[test]
    fn products_match_the_dense_matmul() {
        for (out, input) in [(37, 96), (5, 19), (64, 130)] {
            let weight = matrix(out, input, 7);
            for rows in [6, DOT_ROWS + 3] {
                let x = matrix(rows, input, 11);
                let expected = x.matmul(&weight.t().unwrap()).unwrap();
                let linear = CpuRowsLinear::new(&weight).unwrap();
                assert!(!linear.is_bf16());
                assert!(max_diff(&linear.forward(&x).unwrap(), &expected) < 1e-5);

                let rounded = weight
                    .to_dtype(DType::BF16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                let expected = x.matmul(&rounded.t().unwrap()).unwrap();
                let linear = CpuRowsLinear::new(&rounded).unwrap();
                assert!(linear.is_bf16());
                assert_eq!(linear.out_features(), out);
                assert!(max_diff(&linear.forward(&x).unwrap(), &expected) < 1e-5);
            }
        }
    }

    /// A row's products are the same bits alone as beside any other rows,
    /// past [`DOT_ROWS`] too when the rows are kept apart.
    #[test]
    fn a_row_gets_the_same_bits_alone_as_in_a_batch() {
        let weight = matrix(70, 200, 3);
        let x = matrix(DOT_ROWS + 9, 200, 5);
        let linear = CpuRowsLinear::new(&weight).unwrap();
        let together = linear
            .forward_rows_apart(&x)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        for (row, together) in together.iter().enumerate() {
            let alone = linear
                .forward(&x.narrow(0, row, 1).unwrap())
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            assert!(alone[0]
                .iter()
                .zip(together)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// A borrowed weight gives the bits of the owned kernel, for a flat or a
    /// batched activation, and steps aside where it does not apply.
    #[test]
    fn few_rows_product_matches_the_owned_kernel() {
        let weight = matrix(37, 50, 3);
        let owned = CpuRowsLinear::new(&weight).unwrap();
        for rows in [1usize, 2, 5, DOT_ROWS] {
            let x = matrix(rows, 50, 7 + rows as u64);
            let expected = owned.forward_rows_apart(&x).unwrap();
            let product = few_rows_product(&weight, &x).unwrap().expect("applies");
            assert_eq!(product.dims(), [rows, 37]);
            assert_eq!(
                product.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
            let batched = x.reshape((1, rows, 50)).unwrap();
            let product = few_rows_product(&weight, &batched)
                .unwrap()
                .expect("applies");
            assert_eq!(product.dims(), [1, rows, 37]);
            assert_eq!(
                product.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }
        let dense = matrix(3, 50, 11).matmul(&weight.t().unwrap()).unwrap();
        let product = few_rows_product(&weight, &matrix(3, 50, 11))
            .unwrap()
            .unwrap();
        let largest = (product - dense)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(largest < 1e-4, "{largest}");

        // Too many rows, another dtype or a strided weight: the caller's own
        // product.
        assert!(few_rows_product(&weight, &matrix(DOT_ROWS + 1, 50, 1))
            .unwrap()
            .is_none());
        let half = weight.to_dtype(DType::F16).unwrap();
        assert!(few_rows_product(&half, &matrix(1, 50, 1))
            .unwrap()
            .is_none());
        let strided = matrix(50, 37, 5).t().unwrap();
        assert!(few_rows_product(&strided, &matrix(1, 50, 1))
            .unwrap()
            .is_none());
    }
}
