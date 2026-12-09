//! Native Cohere Transcribe 2 ASR (Transcribe 2.0 and Transcribe 2.0 Nano).
//!
//! A family of its own: a Conformer encoder with rotary positions and
//! per-head q/k RMSNorm reads log-mel features, a small Transformer decoder
//! with cross-attention writes the transcript after a six-token prompt, and
//! two heads on the encoder (CTC and word boundary) time the words. The
//! checkpoint keeps its training framework's tensor names and is read as
//! stored.
//!
//! Nothing here calls another family's module and no other family calls
//! this one; a test below keeps it so. Shared code comes from
//! `models::shared`, `kernels`, `backends` and the KV state contracts.

mod alignment;
mod checkpoint;
mod config;
mod decode_graph;
mod decoder;
mod encoder;
mod frontend;
mod gauge;
mod heads;
mod linear;
#[cfg(feature = "metal")]
mod metal_kernels;
mod model;
mod precision;
mod prompt;
#[cfg(test)]
mod reference_tests;
mod retained;
mod state;
#[cfg(test)]
mod synthetic;
#[cfg(test)]
mod tests;
mod tokenizer;

pub use checkpoint::ensure_cohere_transcribe2_artifacts;
#[cfg(test)]
pub(crate) use checkpoint::COHERE_TRANSCRIBE2_CONFIG_ARTIFACTS;
pub use config::{
    cohere_transcribe2_encoder_frames, CohereTranscribe2AlignmentHeadConfig,
    CohereTranscribe2Config, CohereTranscribe2DecoderConfig, CohereTranscribe2EncoderConfig,
    CohereTranscribe2GenerationConfig, CohereTranscribe2ProcessorConfig,
};
pub(crate) use decode_graph::cohere_transcribe2_decode_graph_device_bytes;
pub use frontend::{
    CohereTranscribe2Features, CohereTranscribe2Frontend,
    COHERE_TRANSCRIBE2_ENCODER_FRAMES_PER_SECOND, COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS,
    COHERE_TRANSCRIBE2_SAMPLE_RATE, COHERE_TRANSCRIBE2_WHOLE_AUDIO_SECONDS,
};
pub use model::{
    CohereTranscribe2AsrModel, CohereTranscribe2GenerationOptions, CohereTranscribe2RequestOptions,
    CohereTranscribe2TimedWord, CohereTranscribe2Transcription,
};
pub(crate) use precision::{
    cohere_transcribe2_selected_weight_form, cohere_transcribe2_tensor_use,
    TensorUse as CohereTranscribe2TensorUse, WeightForm as CohereTranscribe2WeightForm,
};
pub use prompt::{
    resolve_cohere_transcribe2_language, CohereTranscribe2Prompt, CohereTranscribe2PromptOptions,
    CohereTranscribe2TranscriptMode, COHERE_TRANSCRIBE2_LANGUAGES,
    COHERE_TRANSCRIBE2_PROMPT_TOKENS,
};
pub(crate) use retained::{
    CohereTranscribe2AudioPreparationStageSeal, CohereTranscribe2DecodeCheckpoint,
    CohereTranscribe2DecodeState, CohereTranscribe2HostFeatures, CohereTranscribe2PreparedWindow,
    CohereTranscribe2WindowBatchGeometry, CohereTranscribe2WindowGeometry,
    COHERE_TRANSCRIBE2_STATIC_PREFILL_STAGE,
};
pub(crate) use state::CohereTranscribe2PhysicalStateSpec;
#[cfg(test)]
pub(crate) use tests::cohere_transcribe2_test_physical_state_spec;
pub use tokenizer::{CohereTranscribe2SpecialTokens, CohereTranscribe2Tokenizer};

#[cfg(test)]
mod family_separation {
    use std::fs;
    use std::path::Path;

    fn rust_sources(dir: &Path, sources: &mut Vec<(String, String)>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_sources(&path, sources);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                sources.push((
                    path.display().to_string(),
                    fs::read_to_string(&path).unwrap(),
                ));
            }
        }
    }

    /// This family names no other family's module, and no other family
    /// names this one.
    #[test]
    fn cohere_transcribe2_and_other_families_do_not_import_each_other() {
        let architectures = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/models/architectures");
        let own = "cohere_transcribe2";
        let mut families = Vec::new();
        for entry in fs::read_dir(&architectures).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                families.push(path.file_name().unwrap().to_string_lossy().to_string());
            }
        }
        assert!(families.iter().any(|family| family == own));
        assert!(families.len() > 20, "family folders not found");

        let mut sources = Vec::new();
        rust_sources(&architectures.join(own), &mut sources);
        assert!(!sources.is_empty());
        for (path, source) in &sources {
            for family in families.iter().filter(|family| *family != own) {
                let forbidden = ["architectures::", family, "::"].concat();
                assert!(
                    !source.contains(&forbidden),
                    "{path} reaches into the {family} family"
                );
            }
        }

        let forbidden = ["architectures::", own].concat();
        for family in families.iter().filter(|family| *family != own) {
            let mut sources = Vec::new();
            rust_sources(&architectures.join(family), &mut sources);
            for (path, source) in &sources {
                assert!(
                    !source.contains(&forbidden),
                    "{path} reaches into the Cohere Transcribe 2 family"
                );
            }
        }
    }
}
