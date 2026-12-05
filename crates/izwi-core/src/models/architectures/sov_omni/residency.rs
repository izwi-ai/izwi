//! What a load holds, priced from the config's census before any weight is
//! read, so load admission can refuse a device that cannot hold the model
//! with a clear message instead of failing mid-load.
//!
//! | Weight | Resident as |
//! |---|---|
//! | Encoder blocks, projector linears, decoder projections, MLPs, embedding | the compute dtype (BF16 on CUDA) |
//! | Encoder stem convolutions | F32 |
//! | Projector and decoder norm gains | F32 |
//! | Rotation tables (cos, sin for every context position) | the compute dtype |
//!
//! The output head is the embedding (tied); the checkpoint stores no copy.

use super::checkpoint::{expected_census, DECODER_PREFIX, PROJECTOR_PREFIX};
use super::config::SovOmniConfig;

/// A load's resident bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OmniResidency {
    /// Weights the device holds.
    pub device_bytes: u64,
    /// The largest single tensor a load stages on the host at once.
    pub largest_tensor_bytes: u64,
}

/// The resident weights of `config` with `compute_bytes` bytes per value of
/// the compute dtype (2 for BF16, 4 for the F32 test reference).
pub fn residency(config: &SovOmniConfig, compute_bytes: u64) -> OmniResidency {
    let mut out = OmniResidency::default();
    for entry in expected_census(config) {
        let elements = entry.shape.iter().product::<usize>().max(1) as u64;
        let name = entry.name.as_str();
        let gain = (name.starts_with(DECODER_PREFIX) && name.ends_with("norm.weight"))
            || (name.starts_with(PROJECTOR_PREFIX) && name.contains(".ln_"));
        let width = if gain || name.contains(".conv1.") || name.contains(".conv2.") {
            4
        } else {
            compute_bytes
        };
        out.device_bytes += elements * width;
        // A tensor is read from the mapping in its stored dtype (BF16).
        out.largest_tensor_bytes = out.largest_tensor_bytes.max(elements * 2);
    }
    // The rotation tables, `(cos, sin)` per position for each geometry.
    let d = &config.decoder;
    out.device_bytes += (super::decoder::ROPE_POSITIONS
        * (d.sliding.head_dim / 2 + d.full.head_dim / 2)
        * 2) as u64
        * compute_bytes;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_published_model_holds_58_gib_in_bf16() {
        let config = super::super::config::tests::published();
        let priced = residency(&config, 2);
        // 62.77 GB stored as BF16, plus the F32 gains and the tables.
        let gib = priced.device_bytes as f64 / (1u64 << 30) as f64;
        assert!((58.4..58.6).contains(&gib), "{gib}");
        // The embedding table is the largest tensor: 262,144 × 5,376 BF16.
        assert_eq!(priced.largest_tensor_bytes, 262_144 * 5_376 * 2);
    }

    #[test]
    fn the_loaded_synthetic_model_holds_what_the_plan_prices() {
        let dir = super::super::synthetic::temp_checkpoint();
        let model =
            super::super::model::SovOmniModel::load_on(dir.path(), &candle_core::Device::Cpu)
                .unwrap();
        let config = SovOmniConfig::load(dir.path()).unwrap();
        assert_eq!(
            model.resident_bytes() as u64,
            residency(&config, 4).device_bytes
        );
    }
}
