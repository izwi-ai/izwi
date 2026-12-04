//! SOV-Omni-1-Mini: Salesforce's audio-in chat model, as its own family.
//!
//! The model is three parts:
//! * a Whisper log-mel front end over each clip, cut into 30 s windows that
//!   are extracted and normalized on their own (`frontend`);
//! * the Whisper large-v3-turbo encoder, one batch row per window, and a
//!   projector that stacks eight frames into one audio embedding (`encoder`,
//!   `projector`, `audio`);
//! * the dense Gemma 4 31B decoder: sliding and full attention layers with
//!   different head geometries and a tanh-GELU MLP (`decoder`).
//!
//! It answers in text: chat with thinking and tool calls, over text and any
//! number of audio clips per turn (`prompt`, `reply`, `chat`).
//!
//! It is served on CUDA only (`precision`); the CPU runs a tiny synthetic
//! checkpoint as the test reference. It is separate from `sov_transcribe`
//! (whose layout it resembles), from `whisper` and from `gemma3`. Nothing
//! here imports another family: the family may use `kernels`,
//! `models::shared`, `kv`, `backends`, `engine` and `audio`, and builds its
//! own state contract. The isolation test at the bottom of this file holds
//! that line.

pub mod audio;
pub mod chat;
pub mod checkpoint;
pub mod config;
pub mod decoder;
pub mod encoder;
pub mod frontend;
pub mod graphs;
pub mod model;
pub mod precision;
pub mod projector;
pub mod prompt;
pub mod reply;
pub mod residency;

#[cfg(test)]
mod chat_tests;
#[cfg(test)]
mod model_tests;
#[cfg(test)]
mod reference_tests;
#[cfg(test)]
pub(crate) mod synthetic;

/// Prompt and completion share this many positions.
pub const MAX_CONTEXT_TOKENS: usize = 32_768;

pub use audio::{OmniClip, MAX_CLIPS, MAX_CLIP_SECONDS};
pub use chat::{SovOmniChatModel, SovOmniPreparedPrompt};
pub use model::SovOmniModel;
pub use precision::{cuda_only_message, require_serving_backend};

#[cfg(test)]
mod isolation_tests {
    use std::path::Path;

    fn visit(dir: &Path, files: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, files);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                files.push(path);
            }
        }
    }

    /// The family imports no other architecture: every `architectures::`
    /// path and every `super::super::<family>` reach stays inside
    /// `sov_omni`.
    #[test]
    fn the_family_imports_no_other_architecture() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/models/architectures");
        let families = std::fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .filter(|name| name != "sov_omni")
            .collect::<Vec<_>>();
        assert!(families.contains(&"sov_transcribe".to_string()));
        assert!(families.contains(&"whisper".to_string()));
        let mut files = Vec::new();
        visit(&root.join("sov_omni"), &mut files);
        assert!(files.len() >= 15);
        for file in files {
            let source = std::fs::read_to_string(&file).unwrap();
            for (number, line) in source.lines().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                for family in &families {
                    for pattern in [
                        format!("architectures::{family}::"),
                        format!("architectures::{family};"),
                        format!("architectures::{{{family}"),
                        format!("super::super::{family}::"),
                        format!("super::super::super::{family}::"),
                    ] {
                        assert!(
                            !code.contains(&pattern),
                            "{}:{} imports the {family} family: {line}",
                            file.display(),
                            number + 1
                        );
                    }
                }
            }
        }
    }
}
