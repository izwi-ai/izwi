//! Decode rows of several requests through one matmul of a fixed row count.
//!
//! A matmul's kernel and tiles follow its row count, so a request's row
//! rounds differently beside other rows than alone. Running every call at
//! one row count (spare rows zero) gives each row the same sums whatever it
//! is batched with, and N requests then cost one product, not N.
//!
//! CUDA pads this way always. On Metal a lone row is cheapest through the
//! single-row kernels (a 2 to 32 row product costs about what 2.4 single
//! rows do on an M1 Pro), so a desktop serving one request at a time keeps
//! one product per row, and a Metal server opts in with
//! `IZWI_METAL_SHARED_ROW_GROUP`.

use candle_core::Tensor;

use crate::error::Result;

/// Opt-in: the row count of every shared decode product on Metal (2 to 32).
pub(crate) const METAL_SHARED_ROW_GROUP_ENV: &str = "IZWI_METAL_SHARED_ROW_GROUP";

/// The rows a Metal decode product is padded to, when an operator asked for
/// shared products.
pub(crate) fn metal_shared_row_group() -> Option<usize> {
    static ROWS: crate::env::ReadOnce<Option<usize>> = crate::env::ReadOnce::new(|| {
        crate::env::value(METAL_SHARED_ROW_GROUP_ENV)
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|rows| (2..=32).contains(rows))
    });
    ROWS.get()
}

/// `product` over `x` `[rows, in]` in groups of exactly `group` rows, the
/// last padded with zeros: `[rows, out]`.
pub(crate) fn padded_row_groups(
    x: &Tensor,
    group: usize,
    product: impl Fn(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let rows = x.dim(0)?;
    let mut parts = Vec::with_capacity(rows.div_ceil(group).max(1));
    let mut start = 0;
    while start < rows {
        let count = (rows - start).min(group);
        let part = x.narrow(0, start, count)?;
        let part = if count < group {
            part.pad_with_zeros(0, 0, group - count)?
        } else {
            part.contiguous()?
        };
        parts.push(product(&part)?.narrow(0, 0, count)?);
        start += count;
    }
    Ok(if parts.len() == 1 {
        parts.remove(0)
    } else {
        Tensor::cat(&parts, 0)?
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    fn rows_match_alone(device: &Device, dtype: DType) {
        let weight = Tensor::randn(0f32, 1.0, (48, 64), device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let x = Tensor::randn(0f32, 1.0, (11, 64), device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let product = |x: &Tensor| -> Result<Tensor> { Ok(x.matmul(&weight.t()?)?) };
        let bits = |t: Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap()
                .into_iter()
                .map(|row| row.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let together = bits(padded_row_groups(&x, 4, product).unwrap());
        assert_eq!(together.len(), 11);
        for (row, together) in together.iter().enumerate() {
            let alone = bits(padded_row_groups(&x.narrow(0, row, 1).unwrap(), 4, product).unwrap());
            assert_eq!(&alone[0], together, "row {row}");
        }
    }

    #[test]
    fn a_row_is_the_same_bits_alone_as_in_any_group_on_the_cpu() {
        rows_match_alone(&Device::Cpu, DType::F32);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn a_row_is_the_same_bits_alone_as_in_any_group_on_metal() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "a_row_is_the_same_bits_alone_as_in_any_group_on_metal",
        ) else {
            return;
        };
        rows_match_alone(&device, DType::F16);
    }
}
