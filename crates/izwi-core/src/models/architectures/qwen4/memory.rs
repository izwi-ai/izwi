//! What a Qwen4 load holds, priced from the tensor census before a weight
//! is read.
//!
//! | Part | Held as |
//! |---|---|
//! | Routed and shared experts, DeltaNet and QSA projections, LM head | the trunk's form for its class (Q8_0 served, F32 exact) |
//! | Norms, gates, routers, residual mixers, PLE projections | F32 |
//! | Token embeddings, n-gram tables | mapped from the files (page cache, not resident) |
//! | Vision tower | loaded on the first image, priced from the start ([`Qwen4Footprint::vision_bytes`]) |
//! | MTP head | as the trunk's own layers when the load serves it (`draft`), else not held |
//!
//! The load's transient is one dense tensor read whole as F32 before it is
//! requantized (the experts are requantized row by row from the mapped
//! bytes). A class whose Q8_0 self-check fails stays F32 and grows the load
//! past this plan; the trunk's diagnostics count such classes.
//!
//! The device trunk ([`Qwen4Footprint::on_device`]) holds its weights on the
//! GPU: routed experts as their FP8 bytes and F32 block scales, the other
//! projections (and the PLE projections, DeltaNet `a`/`b`) in the 16-bit
//! activation dtype, the residual mixers, routers, gates and norms F32. Its
//! host transient is the larger of one layer's stacked experts and one
//! dense tensor read as F32.

use std::path::Path;

use super::checkpoint::{expected_census, CensusEntry, Stored, FP8_SCALE_SUFFIX, LM_HEAD};
use super::config::Qwen4Config;
use super::linear::{WeightForm, Q8_0_BLOCK};
use super::precision::ProjectionClass;
use super::trunk::Qwen4CpuPrecision;
use crate::error::Result;

/// Where a census tensor goes on load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// A projection of `class`, held in that class's form.
    Projection(ProjectionClass),
    /// Held as F32.
    Dense,
    /// Read from the mapped files while serving.
    Mapped,
    /// Read only at load (FP8 block scales) or not by the text trunk.
    NotHeld,
}

/// Whether `name` is one of the MTP head's tensors, which a load holds only
/// when it serves the head.
fn is_mtp(name: &str) -> bool {
    name.starts_with(&format!("{}.", super::checkpoint::MTP_PREFIX))
}

fn placement(entry: &CensusEntry, config: &Qwen4Config) -> Placement {
    let name = entry.name.as_str();
    let ends = |suffix: &str| name.ends_with(suffix);
    if (is_mtp(name) && !config.serves_mtp)
        || name.starts_with(super::checkpoint::VISION_PREFIX)
        || ends(FP8_SCALE_SUFFIX)
        || entry.stored == Stored::I64
    {
        return Placement::NotHeld;
    }
    if name.contains(".ple.ple_embedding.") || ends(".embed_tokens.weight") {
        return Placement::Mapped;
    }
    let class = if name == LM_HEAD {
        Some(ProjectionClass::LmHead)
    } else if is_mtp(name) && (ends(".fc_embedding.weight") || ends(".fc_hidden.weight")) {
        // The head's input projections take the attention class's form.
        Some(ProjectionClass::Attention)
    } else if name.contains(".mlp.experts.") {
        Some(ProjectionClass::RoutedExperts)
    } else if name.contains(".mlp.shared_expert.") {
        Some(ProjectionClass::SharedExperts)
    } else if name.contains(".linear_attn.")
        && (ends(".in_proj_qkv.weight") || ends(".in_proj_z.weight") || ends(".out_proj.weight"))
    {
        Some(ProjectionClass::DeltaNet)
    } else if name.contains(".self_attn.")
        && [
            ".q_proj.weight",
            ".k_proj.weight",
            ".v_proj.weight",
            ".o_proj.weight",
            ".index_qk_proj.weight",
        ]
        .iter()
        .any(|suffix| ends(suffix))
    {
        Some(ProjectionClass::Attention)
    } else {
        None
    };
    class.map_or(Placement::Dense, Placement::Projection)
}

fn values(entry: &CensusEntry) -> u64 {
    entry.shape.iter().map(|&d| d as u64).product()
}

fn stored_bytes(entry: &CensusEntry) -> u64 {
    let width = match entry.stored {
        Stored::Fp8 => 1,
        Stored::Bf16 => 2,
        Stored::F32 => 4,
        Stored::I64 => 8,
    };
    values(entry) * width
}

/// Bytes of a `[rows, cols]` projection held in `form` (a Q8_0 form that
/// cannot block the columns holds F32, as the trunk does).
fn projection_bytes(entry: &CensusEntry, form: WeightForm) -> u64 {
    let cols = entry.shape.last().copied().unwrap_or(1);
    match form {
        WeightForm::Q8_0 if cols.is_multiple_of(Q8_0_BLOCK) => {
            let rows = values(entry) / cols as u64;
            WeightForm::Q8_0.bytes(rows as usize, cols) as u64
        }
        _ => values(entry) * 4,
    }
}

/// What a text trunk load holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4Footprint {
    /// Weights resident in host memory.
    pub resident_bytes: u64,
    /// Bytes mapped from the files and read while serving: the token
    /// embeddings and the n-gram tables.
    pub mapped_bytes: u64,
    /// The largest dense tensor read whole as F32 at load.
    pub transient_bytes: u64,
    /// The vision tower, which loads on the first image (zero for a
    /// checkpoint without one): its weights in the trunk's dtype (F32 on the
    /// host trunk), biases, norms and the position grid F32.
    pub vision_bytes: u64,
}

/// Bytes of the vision tower held with its weight matrices `width` bytes a
/// value (`Qwen4Vision::bytes`).
fn vision_bytes(config: &Qwen4Config, width: u64) -> Result<u64> {
    let prefix = format!("{}.", super::checkpoint::VISION_PREFIX);
    Ok(expected_census(config)?
        .iter()
        .filter(|entry| entry.name.starts_with(&prefix))
        .map(|entry| {
            let matrix = entry.name.ends_with(".weight")
                && entry.shape.len() >= 2
                && !entry.name.contains(".pos_embed.");
            values(entry) * if matrix { width } else { 4 }
        })
        .sum())
}

impl Qwen4Footprint {
    /// The footprint of a checkpoint with `config`'s geometry, every class
    /// in `precision`'s form.
    pub fn of(config: &Qwen4Config, precision: Qwen4CpuPrecision) -> Result<Self> {
        let form = match precision {
            Qwen4CpuPrecision::Q8_0 => WeightForm::Q8_0,
            Qwen4CpuPrecision::F32 => WeightForm::F32,
        };
        let mut footprint = Self {
            resident_bytes: 0,
            mapped_bytes: 0,
            transient_bytes: 0,
            vision_bytes: vision_bytes(config, 4)?,
        };
        for entry in expected_census(config)? {
            match placement(&entry, config) {
                Placement::Projection(class) => {
                    footprint.resident_bytes += projection_bytes(&entry, form);
                    if class != ProjectionClass::RoutedExperts {
                        footprint.transient_bytes =
                            footprint.transient_bytes.max(values(&entry) * 4);
                    }
                }
                Placement::Dense => {
                    footprint.resident_bytes += values(&entry) * 4;
                    footprint.transient_bytes = footprint.transient_bytes.max(values(&entry) * 4);
                }
                Placement::Mapped => footprint.mapped_bytes += stored_bytes(&entry),
                Placement::NotHeld => {}
            }
        }
        Ok(footprint)
    }

    /// The footprint of the checkpoint at `model_dir` as the served load
    /// holds it.
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::of(
            &super::draft::served_config(model_dir)?,
            Qwen4CpuPrecision::default(),
        )
    }

    /// The footprint of the device trunk for `config`'s geometry: weights on
    /// the device in `resident_bytes`, 16-bit activations.
    pub fn on_device(config: &Qwen4Config) -> Result<Self> {
        // The fused DeltaNet's 16-bit row of ones (its kernels' gate input).
        let ones = config.deltanet_layer_count() * config.deltanet.value_width() * 2;
        let mut footprint = Self {
            resident_bytes: ones as u64,
            mapped_bytes: 0,
            transient_bytes: 0,
            vision_bytes: vision_bytes(config, 2)?,
        };
        // One layer's stacked expert codes (the scales are 1/16384 of them).
        footprint.transient_bytes =
            (config.experts * 3 * config.hidden * config.expert_width) as u64;
        for entry in expected_census(config)? {
            let name = entry.name.as_str();
            let held_16 = |entry: &CensusEntry| values(entry) * 2;
            match placement(&entry, config) {
                Placement::Projection(ProjectionClass::RoutedExperts) => {
                    footprint.resident_bytes += values(&entry);
                }
                Placement::Projection(_) => {
                    footprint.resident_bytes += held_16(&entry);
                    footprint.transient_bytes = footprint.transient_bytes.max(values(&entry) * 4);
                }
                Placement::Dense => {
                    let sixteen = name.ends_with(".in_proj_a.weight")
                        || name.ends_with(".in_proj_b.weight")
                        || name.ends_with(".ple.key_proj.weight")
                        || name.ends_with(".ple.value_proj.weight");
                    footprint.resident_bytes += if sixteen {
                        held_16(&entry)
                    } else {
                        values(&entry) * 4
                    };
                }
                Placement::Mapped => footprint.mapped_bytes += stored_bytes(&entry),
                Placement::NotHeld => {
                    if name.contains(".mlp.experts.")
                        && name.ends_with(FP8_SCALE_SUFFIX)
                        && (!is_mtp(name) || config.serves_mtp)
                    {
                        footprint.resident_bytes += values(&entry) * 4;
                    }
                }
            }
        }
        Ok(footprint)
    }

    /// What serving holds: the trunk's weights and the vision tower.
    pub fn served_bytes(&self) -> u64 {
        self.resident_bytes + self.vision_bytes
    }

    /// The load's peak: what serving holds and one tensor in flight.
    pub fn load_peak_bytes(&self) -> u64 {
        self.served_bytes() + self.transient_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::super::checkpoint::Qwen4Checkpoint;
    use super::super::tests::golden_dir;
    use super::super::trunk::Qwen4Trunk;
    use super::*;

    /// The census prices exactly what the trunk holds, in both forms.
    #[test]
    fn the_census_prices_what_the_trunk_holds() {
        let dir = golden_dir();
        let config = Qwen4Config::load(&dir).unwrap();
        let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
        for precision in [Qwen4CpuPrecision::F32, Qwen4CpuPrecision::Q8_0] {
            let trunk = Qwen4Trunk::load(&checkpoint, &config, precision).unwrap();
            let footprint = Qwen4Footprint::of(&config, precision).unwrap();
            assert_eq!(
                footprint.resident_bytes,
                trunk.resident_bytes() as u64,
                "{precision:?}"
            );
            assert!(footprint.mapped_bytes > 0);
            assert!(footprint.transient_bytes > 0);
        }
    }

    /// A load that serves the MTP head prices it as the host head holds it,
    /// in both forms.
    #[test]
    fn the_census_prices_the_served_head() {
        let dir = golden_dir();
        let plain = Qwen4Config::load(&dir).unwrap();
        let config = plain.clone().serving_mtp().unwrap();
        let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
        for precision in [Qwen4CpuPrecision::F32, Qwen4CpuPrecision::Q8_0] {
            let trunk = Qwen4Trunk::load(&checkpoint, &config, precision).unwrap();
            let head = super::super::mtp::Qwen4MtpHead::load(
                &checkpoint,
                &config,
                &trunk.precision_report().forms,
            )
            .unwrap();
            let price = |config: &Qwen4Config| {
                Qwen4Footprint::of(config, precision)
                    .unwrap()
                    .resident_bytes
            };
            assert_eq!(
                price(&config) - price(&plain),
                head.resident_bytes() as u64,
                "{precision:?}"
            );
        }
    }

    /// The census prices the vision tower as it loads: F32 on the host
    /// trunk, 16-bit matrices on the device trunk.
    #[test]
    fn the_census_prices_the_vision_tower() {
        use candle_core::{DType, Device};
        let dir = golden_dir();
        let config = Qwen4Config::load(&dir).unwrap();
        let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
        let vision = config.vision.clone().unwrap();
        for (dtype, footprint) in [
            (
                DType::F32,
                Qwen4Footprint::of(&config, Qwen4CpuPrecision::Q8_0).unwrap(),
            ),
            (DType::F16, Qwen4Footprint::on_device(&config).unwrap()),
        ] {
            let tower =
                super::super::vision::Qwen4Vision::load(&checkpoint, &vision, &Device::Cpu, dtype)
                    .unwrap();
            assert_eq!(footprint.vision_bytes, tower.bytes() as u64, "{dtype:?}");
            assert_eq!(
                footprint.served_bytes(),
                footprint.resident_bytes + footprint.vision_bytes
            );
        }
    }

    /// The published geometry: about 34 GiB resident on the CPU, the 19.1
    /// GiB n-gram tables and the embeddings mapped.
    #[test]
    fn the_published_model_holds_its_projections_as_q8_0() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4");
        let config = Qwen4Config::load(&dir).unwrap();
        let footprint = Qwen4Footprint::of(&config, Qwen4CpuPrecision::Q8_0).unwrap();
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let resident = gib(footprint.resident_bytes);
        assert!((32.0..37.0).contains(&resident), "{resident:.2} GiB");
        let mapped = gib(footprint.mapped_bytes);
        assert!((19.5..20.5).contains(&mapped), "{mapped:.2} GiB");
        // The LM head read whole as F32.
        assert_eq!(footprint.transient_bytes, 248_320 * 2048 * 4);
    }

    /// The published geometry on the device trunk: FP8 experts and 16-bit
    /// projections on the GPU, the same tables mapped.
    #[test]
    fn the_published_model_fits_the_device_trunk() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4");
        let config = Qwen4Config::load(&dir).unwrap();
        let footprint = Qwen4Footprint::on_device(&config).unwrap();
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let resident = gib(footprint.resident_bytes);
        eprintln!(
            "device trunk: {resident:.2} GiB resident, {:.2} GiB mapped, {:.2} GiB transient",
            gib(footprint.mapped_bytes),
            gib(footprint.transient_bytes)
        );
        assert!((30.0..40.0).contains(&resident), "{resident:.2} GiB");
        // The vision tower's 0.4 B parameters in 16 bits.
        let vision = gib(footprint.vision_bytes);
        assert!((0.7..0.9).contains(&vision), "{vision:.2} GiB");
        let host = Qwen4Footprint::of(&config, Qwen4CpuPrecision::Q8_0).unwrap();
        assert_eq!(footprint.mapped_bytes, host.mapped_bytes);
    }
}
