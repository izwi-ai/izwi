//! Stride-1 conv1d on the CPU as shifted matrix products, with no im2col.
//!
//! Candle lowers a CPU conv1d to im2col + matmul: it gathers a
//! `[T, C_in·k]` matrix on one thread, multiplies, then copies the
//! time-major result back to `[C_out, T]`. For long audio decoders the two
//! copies cost more than the multiply. A stride-1 convolution is also a sum
//! of `k` plain products on the channel-major input,
//!
//! ```text
//! y[:, t] += W_j · x[:, t + j·dilation − padding]      for each tap j
//! ```
//!
//! so each tap is one GEMM whose operands are column ranges of the input
//! and the output as they already lie in memory. Time is cut into blocks
//! that fit the cache; blocks are independent and run on the rayon pool.

use std::sync::Arc;

use candle_core::{CpuStorage, CustomOp1, DType, Layout, Result, Shape, Tensor};
use candle_nn::Conv1d;
use rayon::prelude::*;

/// Output steps per block. With 128-256 channels a block's input and output
/// windows (64-128 KB each) stay in the core's first-level cache across the
/// `k` taps, and a second of 24 kHz audio is tens of blocks for the pool.
/// Measured on an M1 Pro with Kokoro's generator: 128 steps ran a 22 s chunk
/// in 2.96 s, 32 in 3.31 s, 1,024 in 3.43 s, 8,192 in 4.39 s (im2col: 5.40 s).
const BLOCK_STEPS: usize = 128;

/// A stride-1, ungrouped conv1d prepared for [`DirectConv1d::forward`].
#[derive(Debug, Clone)]
pub struct DirectConv1d {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    /// `[k][c_out][c_in]`: one row-major matrix per tap.
    taps: Vec<f32>,
    bias: Option<Vec<f32>>,
    c_out: usize,
    c_in: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
}

impl DirectConv1d {
    /// The direct form of `conv`, or `None` when it is strided, grouped,
    /// not F32, or its weights are not on the CPU.
    pub fn from_conv(conv: &Conv1d) -> Result<Option<Self>> {
        let cfg = conv.config();
        let weight = conv.weight();
        if cfg.stride != 1
            || cfg.groups != 1
            || cfg.dilation == 0
            || weight.dtype() != DType::F32
            || !weight.device().is_cpu()
        {
            return Ok(None);
        }
        let (c_out, c_in, kernel) = weight.dims3()?;
        let flat = weight.flatten_all()?.to_vec1::<f32>()?;
        let mut taps = vec![0.0f32; flat.len()];
        for o in 0..c_out {
            for i in 0..c_in {
                for j in 0..kernel {
                    taps[(j * c_out + o) * c_in + i] = flat[(o * c_in + i) * kernel + j];
                }
            }
        }
        let bias = match conv.bias() {
            Some(bias) => Some(bias.flatten_all()?.to_vec1::<f32>()?),
            None => None,
        };
        Ok(Some(Self {
            inner: Arc::new(Inner {
                taps,
                bias,
                c_out,
                c_in,
                kernel,
                padding: cfg.padding,
                dilation: cfg.dilation,
            }),
        }))
    }

    /// The convolution of an F32 CPU tensor `[B, C_in, T]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.contiguous()?.apply_op1_no_bwd(self)
    }

    /// Whether `x` can take [`Self::forward`].
    pub fn accepts(&self, x: &Tensor) -> bool {
        x.device().is_cpu() && x.dtype() == DType::F32
    }
}

impl CustomOp1 for DirectConv1d {
    fn name(&self) -> &'static str {
        "conv1d-direct-cpu"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let inner = &*self.inner;
        let CpuStorage::F32(values) = storage else {
            candle_core::bail!("conv1d-direct-cpu only supports F32 input")
        };
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("conv1d-direct-cpu requires contiguous input")
        };
        let x = &values[start..end];
        let (batch, c_in, time) = layout.shape().dims3()?;
        if c_in != inner.c_in {
            candle_core::bail!(
                "conv1d-direct-cpu expects {} input channels, got {c_in}",
                inner.c_in
            )
        }
        let reach = inner.dilation * (inner.kernel - 1);
        let padded = time + 2 * inner.padding;
        if padded <= reach {
            candle_core::bail!("conv1d-direct-cpu input of {time} steps is shorter than its kernel")
        }
        let t_out = padded - reach;
        let c_out = inner.c_out;

        let mut out = vec![0.0f32; batch * c_out * t_out];
        if let Some(bias) = &inner.bias {
            for (row, out_row) in out.chunks_mut(t_out).enumerate() {
                out_row.fill(bias[row % c_out]);
            }
        }
        let blocks = t_out.div_ceil(BLOCK_STEPS);
        let out_ptr = SendPtr(out.as_mut_ptr());
        (0..batch * blocks).into_par_iter().for_each(|job| {
            let (b, block) = (job / blocks, job % blocks);
            let (b0, b1) = (block * BLOCK_STEPS, ((block + 1) * BLOCK_STEPS).min(t_out));
            let x_row = &x[b * c_in * time..(b + 1) * c_in * time];
            for j in 0..inner.kernel {
                // Output step t reads input step t + shift − padding.
                let shift = j * inner.dilation;
                let lo = b0.max(inner.padding.saturating_sub(shift));
                let hi = b1.min((time + inner.padding).saturating_sub(shift));
                if lo >= hi {
                    continue;
                }
                let tap = &inner.taps[j * c_out * c_in..(j + 1) * c_out * c_in];
                // SAFETY: columns `lo..hi` of this batch row's output belong
                // to this block alone (blocks partition the output steps),
                // and lie within `out`; the input columns
                // `lo + shift − padding ..` of width `hi − lo` lie within
                // `x_row` by the bounds above.
                unsafe {
                    gemm_accumulate(
                        c_out,
                        hi - lo,
                        c_in,
                        tap.as_ptr(),
                        x_row.as_ptr().add(lo + shift - inner.padding),
                        time,
                        out_ptr.get().add(b * c_out * t_out + lo),
                        t_out,
                    );
                }
            }
        });
        Ok((CpuStorage::F32(out), Shape::from((batch, c_out, t_out))))
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: the pointer is only used to write disjoint column ranges.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// `C += A · B` for row-major `A [m, k]` (dense), `B [k, n]` with row stride
/// `ldb` and `C [m, n]` with row stride `ldc`.
///
/// # Safety
/// The three pointers must cover those matrices.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_accumulate(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
) {
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    {
        const ROW_MAJOR: i32 = 101;
        const NO_TRANS: i32 = 111;
        #[link(name = "Accelerate", kind = "framework")]
        extern "C" {
            fn cblas_sgemm(
                order: i32,
                trans_a: i32,
                trans_b: i32,
                m: i32,
                n: i32,
                k: i32,
                alpha: f32,
                a: *const f32,
                lda: i32,
                b: *const f32,
                ldb: i32,
                beta: f32,
                c: *mut f32,
                ldc: i32,
            );
        }
        cblas_sgemm(
            ROW_MAJOR, NO_TRANS, NO_TRANS, m as i32, n as i32, k as i32, 1.0, a, k as i32, b,
            ldb as i32, 1.0, c, ldc as i32,
        );
    }
    #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
    {
        gemm_accumulate_portable(m, n, k, a, b, ldb, c, ldc);
    }
}

/// [`gemm_accumulate`] through the `gemm` crate (every platform).
///
/// # Safety
/// As [`gemm_accumulate`].
#[allow(clippy::too_many_arguments)]
#[cfg_attr(all(target_os = "macos", feature = "accelerate"), allow(dead_code))]
unsafe fn gemm_accumulate_portable(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
) {
    gemm::gemm(
        m,
        n,
        k,
        c,
        1,
        ldc as isize,
        true,
        a,
        1,
        k as isize,
        b,
        1,
        ldb as isize,
        1.0f32,
        1.0f32,
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::{Conv1dConfig, Module};

    fn conv(c_in: usize, c_out: usize, k: usize, cfg: Conv1dConfig, bias: bool) -> Conv1d {
        let dev = Device::Cpu;
        let weight = Tensor::randn(0f32, 1.0, (c_out, c_in, k), &dev).unwrap();
        let bias = bias.then(|| Tensor::randn(0f32, 1.0, c_out, &dev).unwrap());
        Conv1d::new(weight, bias, cfg)
    }

    fn cfg(padding: usize, dilation: usize) -> Conv1dConfig {
        Conv1dConfig {
            padding,
            stride: 1,
            dilation,
            groups: 1,
            cudnn_fwd_algo: None,
        }
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.dims(), b.dims());
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    /// The direct form equals Candle's conv1d for the generator's shapes:
    /// same-padded dilated kernels, several blocks, a batch, with and
    /// without bias, and inputs shorter than one block or one kernel reach.
    #[test]
    fn direct_conv1d_matches_candle() {
        for (c_in, c_out, k, dilation, time, batch, bias) in [
            (8, 6, 3, 1, 37, 1, true),
            (8, 8, 7, 3, 2 * BLOCK_STEPS + 5, 2, true),
            (6, 8, 11, 5, BLOCK_STEPS + 1, 1, false),
            (4, 4, 11, 5, 9, 1, true),
            (5, 3, 1, 1, 50, 3, true),
            (3, 7, 7, 1, BLOCK_STEPS, 1, true),
        ] {
            let padding = dilation * (k - 1) / 2;
            let conv = conv(c_in, c_out, k, cfg(padding, dilation), bias);
            let x = Tensor::randn(0f32, 1.0, (batch, c_in, time), &Device::Cpu).unwrap();
            let direct = DirectConv1d::from_conv(&conv).unwrap().unwrap();
            assert!(direct.accepts(&x));
            let diff = max_abs_diff(&direct.forward(&x).unwrap(), &conv.forward(&x).unwrap());
            assert!(diff < 1e-3, "k={k} d={dilation} T={time}: diff {diff}");
        }
    }

    /// Unpadded and over-padded convolutions change the output length.
    #[test]
    fn direct_conv1d_handles_other_paddings() {
        for padding in [0usize, 1, 9] {
            let conv = conv(4, 5, 5, cfg(padding, 2), true);
            let x = Tensor::randn(0f32, 1.0, (2, 4, 300), &Device::Cpu).unwrap();
            let direct = DirectConv1d::from_conv(&conv).unwrap().unwrap();
            let diff = max_abs_diff(&direct.forward(&x).unwrap(), &conv.forward(&x).unwrap());
            assert!(diff < 1e-3, "padding {padding}: diff {diff}");
        }
    }

    /// Strided and grouped convolutions keep Candle's path.
    #[test]
    fn direct_conv1d_declines_strided_and_grouped_convs() {
        let strided = conv(
            4,
            4,
            3,
            Conv1dConfig {
                stride: 2,
                ..cfg(1, 1)
            },
            true,
        );
        assert!(DirectConv1d::from_conv(&strided).unwrap().is_none());
        let dev = Device::Cpu;
        let grouped = Conv1d::new(
            Tensor::randn(0f32, 1.0, (4, 1, 3), &dev).unwrap(),
            None,
            Conv1dConfig {
                groups: 4,
                ..cfg(1, 1)
            },
        );
        assert!(DirectConv1d::from_conv(&grouped).unwrap().is_none());
    }

    /// The portable GEMM accumulates like the reference triple loop, with
    /// operand row strides wider than the product (column windows).
    #[test]
    fn portable_gemm_accumulates_into_strided_windows() {
        let (m, n, k, ldb, ldc) = (3usize, 5usize, 4usize, 9usize, 7usize);
        let a = (0..m * k).map(|v| v as f32 * 0.5 - 2.0).collect::<Vec<_>>();
        let b = (0..k * ldb)
            .map(|v| (v % 11) as f32 - 4.0)
            .collect::<Vec<_>>();
        let mut c = (0..m * ldc).map(|v| v as f32).collect::<Vec<_>>();
        let mut expected = c.clone();
        for i in 0..m {
            for col in 0..n {
                for p in 0..k {
                    expected[i * ldc + 1 + col] += a[i * k + p] * b[p * ldb + 2 + col];
                }
            }
        }
        unsafe {
            gemm_accumulate_portable(
                m,
                n,
                k,
                a.as_ptr(),
                b.as_ptr().add(2),
                ldb,
                c.as_mut_ptr().add(1),
                ldc,
            );
        }
        for (got, want) in c.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-3, "{got} vs {want}");
        }
    }
}
