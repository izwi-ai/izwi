//! A tiny checkpoint in the published layout, for tests: every real tensor
//! name (all BF16), two shards behind an index, configs that pass the same
//! validation, and a byte-level tokenizer with the chat, tool and audio
//! control tokens.
//!
//! Geometry: an 8-bin, 24-frame window (12 encoder positions, padded to 16
//! and stacked by 8 into 2 audio embeddings, as the published 1,500 pad to
//! 1,504); a 2-layer encoder of width 16; a projector of 24 (12 after
//! SwiGLU); a decoder of hidden 32 with layers `sliding sliding full
//! sliding sliding full`, 4 query heads, sliding 2 KV heads of 8 dims with a
//! 6-token window, full 1 KV head of 16 dims rotating 2 of its 8 pairs, and
//! a dense MLP of 48.

use std::collections::BTreeMap;
use std::path::Path;

use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use serde_json::json;

use super::checkpoint::{expected_census, shard_files, EMBEDDING, INDEX_FILE};
use super::config::SovOmniConfig;
use crate::kernels::numeric_check::xorshift_values;

pub const HIDDEN: usize = 32;
/// Byte ids, then the control tokens.
pub const BYTES: u32 = 128;
pub const VOCAB: usize = 160;
pub const PAD: u32 = BYTES;
pub const EOS: u32 = BYTES + 1;
pub const BOS: u32 = BYTES + 2;
pub const TURN_START: u32 = BYTES + 5;
pub const TURN_END: u32 = BYTES + 6;
pub const AUDIO_TOKEN: u32 = BYTES + 10;
pub const TOOL_RESPONSE: u32 = BYTES + 12;
pub const SHARDS: usize = 2;
pub const WINDOW_SAMPLES: usize = 3_840;
pub const TOKENS_PER_WINDOW: usize = 2;
/// The first printable byte id; tests draw plain tokens from here up.
pub const FIRST_WORD: u32 = 32;
/// Encoder positions of the tiny window.
pub const POSITIONS: usize = 12;

pub fn config_json() -> serde_json::Value {
    json!({
        "architectures": ["UltravoxModel"],
        "model_type": "ultravox",
        "projector_act": "swiglu",
        "projector_ln_mid": true,
        "stack_factor": 8,
        "hidden_size": 24,
        "audio_token_index": AUDIO_TOKEN,
        "pad_token_id": PAD,
        "audio_config": {
            "model_type": "whisper",
            "activation_function": "gelu",
            "scale_embedding": false,
            "num_mel_bins": 8,
            "d_model": 16,
            "encoder_layers": 2,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 32,
            "max_source_positions": POSITIONS
        },
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "enable_moe_block": false,
            "attention_k_eq_v": true,
            "use_double_wide_mlp": false,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "attention_bias": false,
            "tie_word_embeddings": true,
            "use_bidirectional_attention": "vision",
            "bos_token_id": BOS,
            "hidden_size": HIDDEN,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 16,
            "sliding_window": 6,
            "layer_types": [
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "full_attention"
            ],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0
                }
            },
            "intermediate_size": 48,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "vocab_size": VOCAB
        }
    })
}

pub fn preprocessor_json() -> serde_json::Value {
    json!({
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 8,
        "sampling_rate": 16000,
        "n_fft": 400,
        "hop_length": 160,
        "n_samples": POSITIONS * 2 * 160,
        "nb_max_frames": POSITIONS * 2,
        "padding_value": 0.0,
        "dither": 0.0
    })
}

pub fn processor_json() -> serde_json::Value {
    json!({
        "audio_placeholder": "<|audio|>",
        "audio_token_index": AUDIO_TOKEN,
        "encoder_ds_factor": 2,
        "stack_factor": 8,
        "audio_context_size": POSITIONS * 2
    })
}

pub fn generation_json() -> serde_json::Value {
    json!({
        "eos_token_id": [EOS, TURN_END, TOOL_RESPONSE],
        "pad_token_id": PAD,
        "do_sample": true,
        "temperature": 1.0,
        "top_k": 64,
        "top_p": 0.95
    })
}

/// Control tokens in id order from [`BYTES`], in the published tokenizer's
/// spelling.
pub const SPECIALS: [&str; 20] = [
    "<pad>",
    "<eos>",
    "<bos>",
    "<unk>",
    "<mask>",
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
    "<|audio>",
    "<|audio|>",
    "<audio|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|tool>",
    "<tool|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "<|think|>",
];

/// The byte-level BPE alphabet (GPT-2's `bytes_to_unicode`).
fn byte_level_char(byte: u8) -> char {
    let printable = |b: u8| (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    if printable(byte) {
        char::from_u32(byte as u32).unwrap()
    } else {
        let shifted = (0u32..256)
            .filter(|b| !printable(*b as u8))
            .position(|b| b == byte as u32)
            .unwrap() as u32;
        char::from_u32(256 + shifted).unwrap()
    }
}

/// A byte-level tokenizer: ids `0..BYTES` are ASCII bytes, then the control
/// tokens. Text round-trips exactly, so replies and tool calls decode as
/// the published tokenizer would decode them.
pub fn tokenizer_json() -> serde_json::Value {
    let mut vocab = serde_json::Map::new();
    for byte in 0..BYTES {
        vocab.insert(byte_level_char(byte as u8).to_string(), json!(byte));
    }
    let mut added = Vec::new();
    for (index, content) in SPECIALS.iter().enumerate() {
        let id = BYTES + index as u32;
        vocab.insert(content.to_string(), json!(id));
        added.push(
            json!({"id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true}),
        );
    }
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "ignore_merges": false, "vocab": vocab, "merges": []}
    })
}

/// Writes the synthetic checkpoint into `dir`.
pub fn write_checkpoint(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let config = SovOmniConfig::parse(
        &config_json(),
        &preprocessor_json(),
        &processor_json(),
        &generation_json(),
    )
    .unwrap();
    let files = shard_files(SHARDS);
    let mut shards: Vec<Vec<(String, Vec<usize>, Vec<u8>)>> = vec![Vec::new(); SHARDS];
    let mut weight_map = BTreeMap::new();
    for (index, entry) in expected_census(&config).into_iter().enumerate() {
        let len = entry.shape.iter().product::<usize>();
        let name = entry.name.as_str();
        let seed = 100 + index as u64;
        let values = if name == EMBEDDING {
            xorshift_values(len, 99, 0.3)
        } else if name.ends_with("norm.weight")
            || name.ends_with("layernorm.weight")
            || name.ends_with("ln_pre.weight")
            || name.ends_with("ln_mid.weight")
        {
            xorshift_values(len, seed, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect()
        } else if name.ends_with("layer_scalar") {
            vec![0.875]
        } else if name.ends_with(".bias") {
            xorshift_values(len, seed, 0.05)
        } else if name.ends_with("embed_positions.weight") {
            xorshift_values(len, seed, 0.1)
        } else {
            let fan_in = *entry.shape.last().unwrap() as f32;
            xorshift_values(len, seed, 1.5 * fan_in.sqrt().recip())
        };
        let bytes = values
            .iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect();
        // The decoder's later layers go to the second shard.
        let shard = usize::from(
            ["layers.3.", "layers.4.", "layers.5."]
                .iter()
                .any(|layer| name.contains("language_model") && name.contains(layer)),
        );
        weight_map.insert(entry.name.clone(), files[shard].clone());
        shards[shard].push((entry.name, entry.shape, bytes));
    }
    for (file, tensors) in files.iter().zip(&shards) {
        let views = tensors
            .iter()
            .map(|(name, shape, bytes)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        safetensors::serialize_to_file(views, None, &dir.join(file)).unwrap();
    }
    let write = |file: &str, value: &serde_json::Value| {
        std::fs::write(dir.join(file), serde_json::to_vec_pretty(value).unwrap()).unwrap();
    };
    write(
        INDEX_FILE,
        &json!({"metadata": {}, "weight_map": weight_map}),
    );
    write("config.json", &config_json());
    write("preprocessor_config.json", &preprocessor_json());
    write("processor_config.json", &processor_json());
    write("generation_config.json", &generation_json());
    write("tokenizer.json", &tokenizer_json());
    write(
        "tokenizer_config.json",
        &json!({"audio_token": "<|audio|>", "eos_token": "<eos>", "bos_token": "<bos>"}),
    );
    std::fs::write(dir.join("chat_template.jinja"), b"{# synthetic #}").unwrap();
    std::fs::write(dir.join(super::precision::SYNTHETIC_MARKER), b"").unwrap();
}

/// A directory removed when dropped.
pub struct TempCheckpoint(std::path::PathBuf);

impl TempCheckpoint {
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempCheckpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A synthetic checkpoint in a fresh temporary directory.
pub fn temp_checkpoint() -> TempCheckpoint {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "izwi-sov-omni-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    write_checkpoint(&dir);
    TempCheckpoint(dir)
}

/// Speech-like test audio: a few harmonics with a slow envelope and noise.
pub fn test_audio(samples: usize, seed: u64) -> Vec<f32> {
    let noise = xorshift_values(samples, seed, 0.01);
    (0..samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let envelope = 0.5 + 0.5 * (2.0 * std::f32::consts::PI * 9.0 * t).sin();
            let f0 = 140.0 + 30.0 * (seed % 5) as f32;
            envelope
                * (0.3 * (2.0 * std::f32::consts::PI * f0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 2.0 * f0 * t).sin())
                + noise[i]
        })
        .collect()
}
