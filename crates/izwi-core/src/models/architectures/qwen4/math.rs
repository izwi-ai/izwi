//! Scalar and row helpers of the host trunk (F32).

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
    for (row, out_row) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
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
    }
    out
}

/// [`rms_norm_groups`] with one group per gain row repeated over every
/// `gain.len()` values (a per-head norm over `[.., heads, dim]`).
pub(crate) fn rms_norm_heads(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let dim = gain.len();
    let mut out = vec![0f32; x.len()];
    for (values, out) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean = values.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inverse = 1.0 / (mean + eps).sqrt();
        for ((o, v), g) in out.iter_mut().zip(values).zip(gain) {
            *o = v * inverse * g;
        }
    }
    out
}

/// `x / sqrt(sum(x²) + eps)` per row of `width`, in place.
pub(crate) fn l2_normalize(x: &mut [f32], width: usize, eps: f32) {
    for row in x.chunks_exact_mut(width) {
        let inverse = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
        row.iter_mut().for_each(|v| *v *= inverse);
    }
}

/// The zero-centred gain `1 + w` of a stored norm weight.
pub(crate) fn zero_centred(weight: Vec<f32>) -> Vec<f32> {
    weight.into_iter().map(|w| 1.0 + w).collect()
}
