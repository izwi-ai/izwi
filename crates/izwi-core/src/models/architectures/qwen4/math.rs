//! Scalar and row helpers of the host trunk (F32).
//!
//! Row helpers split their rows across threads once an input holds
//! [`PARALLEL_MIN_VALUES`] values (prefill spans, wide decode batches). A
//! row is computed by the same code either way, so it never depends on how
//! many rows run beside it.

use rayon::prelude::*;

/// Inputs smaller than this run on the calling thread: below it the thread
/// handoff costs more than the arithmetic.
pub(crate) const PARALLEL_MIN_VALUES: usize = 1 << 16;

/// Runs `body(row, chunk)` over the `width`-value rows of `out`, on threads
/// when `out` is large.
pub(crate) fn for_each_row<F>(out: &mut [f32], width: usize, body: F)
where
    F: Fn(usize, &mut [f32]) + Sync + Send,
{
    if out.len() >= PARALLEL_MIN_VALUES {
        out.par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(row, chunk)| body(row, chunk));
    } else {
        out.chunks_exact_mut(width)
            .enumerate()
            .for_each(|(row, chunk)| body(row, chunk));
    }
}

/// `x / (1 + exp(-x))`.
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `log(1 + exp(x))` without overflow.
pub(crate) fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `torch.sign`: zero for zero.
pub(crate) fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `x * rsqrt(mean(x²) + eps) * gain` over each group of `group` values of
/// each row; `gain` covers one row (`gain.len()` values per row).
pub(crate) fn rms_norm_groups(x: &[f32], gain: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let width = gain.len();
    debug_assert_eq!(width % group, 0);
    debug_assert_eq!(x.len() % width, 0);
    let mut out = vec![0f32; x.len()];
    for_each_row(&mut out, width, |row, out_row| {
        let row = &x[row * width..(row + 1) * width];
        for ((values, out), gain) in row
            .chunks_exact(group)
            .zip(out_row.chunks_exact_mut(group))
            .zip(gain.chunks_exact(group))
        {
            let mean = values.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let inverse = 1.0 / (mean + eps).sqrt();
            for ((o, v), g) in out.iter_mut().zip(values).zip(gain) {
                *o = v * inverse * g;
            }
        }
    });
    out
}

/// [`rms_norm_groups`] with one group per gain row repeated over every
/// `gain.len()` values (a per-head norm over `[.., heads, dim]`).
pub(crate) fn rms_norm_heads(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let dim = gain.len();
    let mut out = vec![0f32; x.len()];
    for_each_row(&mut out, dim, |row, out| {
        let values = &x[row * dim..(row + 1) * dim];
        let mean = values.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inverse = 1.0 / (mean + eps).sqrt();
        for ((o, v), g) in out.iter_mut().zip(values).zip(gain) {
            *o = v * inverse * g;
        }
    });
    out
}

/// `x / sqrt(sum(x²) + eps)` per row of `width`, in place.
pub(crate) fn l2_normalize(x: &mut [f32], width: usize, eps: f32) {
    for_each_row(x, width, |_, row| {
        let inverse = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
        row.iter_mut().for_each(|v| *v *= inverse);
    });
}

/// The zero-centred gain `1 + w` of a stored norm weight.
pub(crate) fn zero_centred(weight: Vec<f32>) -> Vec<f32> {
    weight.into_iter().map(|w| 1.0 + w).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows split across threads come out exactly as each row alone.
    #[test]
    fn threaded_rows_match_each_row_alone() {
        let (width, group) = (256, 64);
        let rows = PARALLEL_MIN_VALUES / width + 3;
        let x = (0..rows * width)
            .map(|i| ((i * 7919) % 1013) as f32 / 97.0 - 5.0)
            .collect::<Vec<_>>();
        let gain = (0..width)
            .map(|i| 0.5 + i as f32 / 512.0)
            .collect::<Vec<_>>();
        let all = rms_norm_groups(&x, &gain, group, 1e-6);
        let heads = rms_norm_heads(&x, &gain[..group], 1e-6);
        let mut l2 = x.clone();
        l2_normalize(&mut l2, width, 1e-6);
        for row in 0..rows {
            let span = row * width..(row + 1) * width;
            assert_eq!(
                rms_norm_groups(&x[span.clone()], &gain, group, 1e-6),
                all[span.clone()]
            );
            assert_eq!(
                rms_norm_heads(&x[span.clone()], &gain[..group], 1e-6),
                heads[span.clone()]
            );
            let mut alone = x[span.clone()].to_vec();
            l2_normalize(&mut alone, width, 1e-6);
            assert_eq!(alone, l2[span]);
        }
    }
}
