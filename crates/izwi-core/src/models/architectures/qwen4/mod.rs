//! Qwen4 (`Qwen/Qwen4-35B-A3B-FP8`): a 35B-parameter mixture-of-experts chat
//! model with about 3B active per token, as its own family.
//!
//! The decoder is 40 layers, three Gated DeltaNet layers then one QSA layer,
//! ten times, each followed by a 256-expert top-8 MoE with a gated shared
//! expert. What sets it apart from the Qwen3.6 trunk it grows from:
//! * a **gated residual** of four streams (`hc_count`): each sublayer reads a
//!   learned, input-dependent mix of the streams and writes its output back
//!   into every stream with its own weight; a final mixer folds the streams
//!   into the hidden state the LM head reads (there is no final norm);
//! * a **hashed n-gram memory** ("PLE") added to the residual before one
//!   DeltaNet layer: the bigram and trigram ending at each token pick 16 rows
//!   of a 19 GiB FP8 table, gated per stream and smoothed by a dilated
//!   convolution. The table stays in the memory-mapped checkpoint;
//! * **QSA** sparse attention: a small indexer scores 4-token key blocks and
//!   each query attends the 512 best blocks plus its unfinished block, which
//!   is dense attention up to 2,051 tokens;
//! * a sigmoid (not SiLU) output gate in the DeltaNet layers.
//!
//! Routed experts are FP8 with F32 128x128 block scales; the rest is BF16.
//! The chat protocol is the published Python encoder (control tokens and
//! plain-text segments), not a jinja template.
//!
//! Nothing here imports another family: the family may use `kernels`,
//! `models::shared`, `kv`, `backends`, `engine` and `catalog`, and keeps its
//! own reader, trunk, state contract and chat surface. The isolation test at
//! the bottom of this file holds that line.

pub mod cache;
pub mod chat;
pub mod checkpoint;
pub mod config;
pub mod deltanet;
pub mod device;
pub mod draft;
pub mod linear;
pub(crate) mod math;
pub mod memory;
pub mod moe;
pub mod mtp;
pub mod ngram;
pub mod ple;
pub mod precision;
pub mod prompt;
pub mod qsa;
#[cfg(test)]
mod reference_tests;
pub mod residual;
pub mod rope;
pub mod state;
#[cfg(test)]
pub(crate) mod synthetic;
#[cfg(test)]
pub(crate) mod tests;
pub mod text;
pub mod trunk;
pub mod vision;

pub use chat::{ChatDecodeState as Qwen4ChatDecodeState, Qwen4ChatModel, Qwen4PreparedPrompt};
pub use checkpoint::Qwen4Checkpoint;
pub use config::{Qwen4Config, Qwen4GenerationConfig, Qwen4LayerKind};
pub use linear::KernelPhase as Qwen4KernelPhase;
pub use rope::{Position3 as Qwen4Position, PositionPlan as Qwen4PositionPlan};
pub use state::Qwen4SequenceState;
pub use trunk::{Qwen4CpuPrecision, Qwen4Trunk, Segment as Qwen4Segment};

#[cfg(test)]
mod isolation_tests {
    use std::path::{Path, PathBuf};

    /// Walks the family's sources: the only architecture path any of them
    /// may name is this family's own.
    #[test]
    fn the_family_imports_no_other_architecture() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/models/architectures/qwen4");
        fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    sources(&path, out);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        sources(&root, &mut files);
        assert!(files.len() >= 3);
        // Every sibling family, so a relative `super::super::<family>::`
        // path is caught as well.
        let others = std::fs::read_dir(root.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter_map(|path| Some(path.file_stem()?.to_str()?.to_string()))
            .filter(|name| name != "mod" && name != "qwen4")
            .collect::<Vec<_>>();
        assert!(others.iter().any(|name| name == "qwen36moe"));
        let needle = concat!("architectures", "::");
        let own = concat!("architectures", "::", "qwen4");
        for file in files {
            let source = std::fs::read_to_string(&file).unwrap();
            for (offset, _) in source.match_indices(needle) {
                let rest = &source[offset..];
                assert!(
                    rest.starts_with(own)
                        && !rest[own.len()..]
                            .starts_with(|c: char| c.is_alphanumeric() || c == '_'),
                    "{} names another architecture at byte {offset}",
                    file.display()
                );
            }
            assert!(
                !source.contains(concat!("super::super::super::", "architectures")),
                "{}",
                file.display()
            );
            for other in &others {
                let path = format!("{other}::");
                for (offset, _) in source.match_indices(&path) {
                    let before = source[..offset].chars().next_back();
                    assert!(
                        before.is_some_and(|c| c.is_alphanumeric() || c == '_'),
                        "{} names the {other} family at byte {offset}",
                        file.display()
                    );
                }
            }
        }
    }
}
