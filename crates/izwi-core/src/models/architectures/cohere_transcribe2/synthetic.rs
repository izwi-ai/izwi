//! A tiny checkpoint in the published layout, for tests: the three configs,
//! a small text tokenizer with the prompt's tokens, an alignment tokenizer
//! and one `model.safetensors` holding every tensor the plan names. The
//! weights are deterministic noise, so transcripts are arbitrary; the tests
//! check the loader, the folds, the masks, the decode loop and its
//! bookkeeping.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};

use crate::kernels::numeric_check::xorshift_values;

use super::checkpoint::{cohere_transcribe2_tensor_plan, COHERE_TRANSCRIBE2_WEIGHTS_FILE};
use super::config::CohereTranscribe2Config;

/// Special tokens first, as in the published vocabulary.
const SPECIAL_TOKENS: &[&str] = &[
    "<unk>",
    "<|nospeech|>",
    "<pad>",
    "<|endoftext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|startofcontext|>",
    "<|unklang|>",
    "<|en|>",
    "<|ja|>",
    "<|verbatim|>",
    "<|clean|>",
];
/// Word pieces after the special tokens: the word-start marker alone, then
/// marked and unmarked letters.
const LETTERS: &str = "abcdefghijklmnopqrstuvwxyz";
pub(crate) const SYNTHETIC_VOCAB: usize = SPECIAL_TOKENS.len() + 1 + 2 * 26;
pub(crate) const SYNTHETIC_CTC_VOCAB: usize = 1 + 2 * 26 + 1;
pub(crate) const SYNTHETIC_MEL_BINS: usize = 16;

pub(crate) fn synthetic_token_id(content: &str) -> u32 {
    SPECIAL_TOKENS
        .iter()
        .position(|token| *token == content)
        .expect("synthetic special token") as u32
}

/// The id of `▁`.
pub(crate) fn synthetic_word_start_id() -> u32 {
    SPECIAL_TOKENS.len() as u32
}

pub(crate) fn synthetic_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "dtype": "bfloat16",
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": 16,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "intermediate_size": 24,
            "hidden_act": "silu",
            "attention_bias": false,
            "mlp_bias": true,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": { "rope_type": "default", "rope_theta": 10000.0 },
            "convolution_bias": true,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 4,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": SYNTHETIC_MEL_BINS,
            "attention_output_bias": true,
            "feed_forward_residual_scale": 0.5,
            "qk_norm": true,
            "subsampling_act": "silu",
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": SYNTHETIC_VOCAB,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "intermediate_size": 24,
            "hidden_act": "silu",
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": { "rope_type": "default", "rope_theta": 10000.0 },
            "attention_bias": false,
            "mlp_bias": false,
            "max_position_embeddings": 64,
            "pad_token_id": synthetic_token_id("<pad>"),
            "bos_token_id": synthetic_token_id("<|startoftranscript|>"),
            "eos_token_id": synthetic_token_id("<|endoftext|>"),
            "encoder_hidden_size": 16,
        },
        "vocab_size": SYNTHETIC_VOCAB,
        "tie_word_embeddings": true,
        "is_encoder_decoder": true,
        "pad_token_id": synthetic_token_id("<pad>"),
        "bos_token_id": synthetic_token_id("<|startoftranscript|>"),
        "eos_token_id": synthetic_token_id("<|endoftext|>"),
        "decoder_start_token_id": synthetic_word_start_id(),
        "alignment_head_config": {
            "model_type": "cohere_asr_v2_alignment_head",
            "word_timestamp_layer": 0,
            "vocab_size": SYNTHETIC_CTC_VOCAB,
            "word_boundary_layer": 1,
            "hidden_size": 8,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2],
        },
    })
}

pub(crate) fn synthetic_processor_json() -> serde_json::Value {
    serde_json::json!({
        "feature_extractor": {
            "feature_extractor_type": "CohereAsrFeatureExtractor",
            "feature_size": SYNTHETIC_MEL_BINS,
            "sampling_rate": 16000,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "preemphasis": 0.97,
            "padding_value": 0.0,
            "dither": 1e-05,
            "max_audio_clip_s": 35,
            "overlap_chunk_second": 5,
        },
        "processor_class": "CohereAsrV2Processor",
        "subsampling_factor": 8,
        "word_boundary_window_frames": 48,
        "word_boundary_penalty": 0.05,
        "word_boundary_min_duration_frames": 6,
        "prompt_template": [
            "\u{2581}",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|{transcript_mode}|>",
            "<|{language}|>",
        ],
        "prompt_slots": {
            "language": { "values": ["en", "ja"], "default": null, "auto": "unklang" },
            "transcript_mode": { "values": ["verbatim", "clean"], "default": "verbatim" },
        },
    })
}

/// `▁`, then `▁a`..`▁z`, then `a`..`z`, starting at `first_id`.
fn word_pieces(first_id: usize) -> serde_json::Map<String, serde_json::Value> {
    let mut vocab = serde_json::Map::new();
    vocab.insert("\u{2581}".into(), first_id.into());
    for (index, letter) in LETTERS.chars().enumerate() {
        vocab.insert(format!("\u{2581}{letter}"), (first_id + 1 + index).into());
        vocab.insert(letter.to_string(), (first_id + 27 + index).into());
    }
    vocab
}

/// A word-piece tokenizer: `specials` first, then the word pieces; with
/// `blank_last` the word-start marker alone takes the last id (the CTC
/// blank) instead of the first after the specials.
fn tokenizer_json(specials: &[&str], blank_last: bool) -> serde_json::Value {
    let mut vocab = serde_json::Map::new();
    for (index, token) in specials.iter().enumerate() {
        vocab.insert((*token).into(), index.into());
    }
    let pieces = word_pieces(specials.len());
    let last = specials.len() + pieces.len() - 1;
    for (piece, id) in pieces {
        let id = id.as_u64().expect("id") as usize;
        let id = match (blank_last, id == specials.len()) {
            (false, _) => id,
            (true, true) => last,
            (true, false) => id - 1,
        };
        vocab.insert(piece, id.into());
    }
    let added = specials
        .iter()
        .enumerate()
        .map(|(index, content)| {
            serde_json::json!({
                "id": index,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u{2581}",
            "prepend_scheme": "always",
            "split": true,
        },
        "post_processor": null,
        "decoder": {
            "type": "Metaspace",
            "replacement": "\u{2581}",
            "prepend_scheme": "always",
            "split": true,
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": true,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": LETTERS
                .chars()
                .map(|letter| format!("\u{2581} {letter}"))
                .collect::<Vec<_>>(),
        },
    })
}

/// Deterministic weights for every tensor of the plan: norm gains near one,
/// positive BatchNorm variances, everything else small noise.
pub(crate) fn synthetic_tensors(config: &CohereTranscribe2Config) -> HashMap<String, Tensor> {
    let device = Device::Cpu;
    // Sorted names, so two calls give the same weights.
    cohere_transcribe2_tensor_plan(config)
        .into_iter()
        .enumerate()
        .map(|(index, (name, planned))| {
            if name.ends_with("num_batches_tracked") {
                let tensor = Tensor::new(1_i64, &device).expect("synthetic counter");
                return (name, tensor);
            }
            let elements = planned.shape.iter().product::<usize>();
            let noise = xorshift_values(elements, 0xC0E2 + index as u64, 0.4);
            let is_gain = name.ends_with("norm.weight")
                || name.contains("norm_")
                || name.ends_with("_norm.weight");
            let values: Vec<f32> = if name.ends_with("running_var") {
                noise.into_iter().map(|value| 0.6 + value.abs()).collect()
            } else if is_gain && !name.contains("batch_norm") && !name.contains("boundary_head") {
                noise.into_iter().map(|value| 1.0 + value * 0.2).collect()
            } else {
                noise
            };
            let tensor =
                Tensor::from_vec(values, planned.shape, &device).expect("synthetic tensor");
            (name, tensor)
        })
        .collect()
}

/// A temporary directory holding one synthetic checkpoint; removed on drop.
pub(crate) struct SyntheticCohereTranscribe2Checkpoint {
    dir: PathBuf,
}

impl SyntheticCohereTranscribe2Checkpoint {
    pub(crate) fn write() -> Self {
        Self::write_with(|_| {})
    }

    /// Writes the checkpoint after `edit` has changed its tensors.
    pub(crate) fn write_with(edit: impl FnOnce(&mut HashMap<String, Tensor>)) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "izwi-cohere-transcribe2-synthetic-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(dir.join("alignment_tokenizer")).expect("synthetic dir");
        let config_json = synthetic_config_json();
        std::fs::write(dir.join("config.json"), config_json.to_string()).expect("config");
        std::fs::write(
            dir.join("processor_config.json"),
            synthetic_processor_json().to_string(),
        )
        .expect("processor config");
        std::fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({ "max_length": 24 }).to_string(),
        )
        .expect("generation config");
        std::fs::write(
            dir.join("tokenizer.json"),
            tokenizer_json(SPECIAL_TOKENS, false).to_string(),
        )
        .expect("tokenizer");
        // The alignment vocabulary: `<unk>`, the word pieces, and the
        // word-start marker alone as the blank, which is the last class.
        std::fs::write(
            dir.join("alignment_tokenizer/tokenizer.json"),
            tokenizer_json(&["<unk>"], true).to_string(),
        )
        .expect("alignment tokenizer");
        let config =
            CohereTranscribe2Config::from_json(&config_json.to_string()).expect("synthetic config");
        let mut tensors = synthetic_tensors(&config);
        edit(&mut tensors);
        candle_core::safetensors::save(&tensors, dir.join(COHERE_TRANSCRIBE2_WEIGHTS_FILE))
            .expect("synthetic weights");
        Self { dir }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for SyntheticCohereTranscribe2Checkpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
