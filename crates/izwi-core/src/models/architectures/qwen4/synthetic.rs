//! A tiny Qwen4 checkpoint to serve in tests: the golden fixture's random
//! weights (`tests/fixtures/qwen4_golden`, vision tower included), a
//! byte-level tokenizer whose control tokens follow its 256 byte tokens (the
//! config's vision token ids rewritten to them), and a generation config
//! that stops on them.

use std::path::Path;

use serde_json::{json, Map, Value};

use super::prompt::{
    CONTROL_TOKENS, END_OF_TEXT, IMAGE_PAD, IM_END, VIDEO_PAD, VISION_END, VISION_START,
};
use super::tests::golden_dir;

/// Marks a synthetic checkpoint, which the downloader reads as complete at
/// its own sizes.
pub(crate) const SYNTHETIC_MARKER: &str = ".izwi-synthetic-checkpoint";

/// The checkpoint files copied from the golden fixture.
const WEIGHT_FILES: [&str; 4] = [
    "config.json",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
];

/// GPT-2's byte-to-character map, which byte-level tokenizers spell their
/// tokens with.
fn byte_char(byte: u8) -> char {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    if printable(byte) {
        return byte as char;
    }
    let offset = (0..byte).filter(|b| !printable(*b)).count() as u32;
    char::from_u32(256 + offset).expect("a code point below U+0200")
}

/// The id of control token `token`: they follow the byte tokens in
/// [`CONTROL_TOKENS`] order.
pub(crate) fn control_id(token: &str) -> u32 {
    256 + CONTROL_TOKENS
        .iter()
        .position(|control| *control == token)
        .expect("a Qwen4 control token") as u32
}

/// A byte-level BPE tokenizer with no merges (one token per byte) and the
/// protocol's control tokens, flagged special as the published one flags
/// them.
pub(crate) fn tokenizer_json() -> Value {
    let vocab = (0..=255u8)
        .map(|byte| (byte_char(byte).to_string(), json!(byte as u32)))
        .collect::<Map<_, _>>();
    let added = CONTROL_TOKENS
        .iter()
        .map(|token| {
            json!({
                "id": control_id(token), "content": token, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true,
            })
        })
        .collect::<Vec<_>>();
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true,
    });
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": [],
        },
    })
}

/// Writes the checkpoint into `dir`, laid out as the published one is.
pub(crate) fn write_checkpoint(dir: &Path) {
    let golden = golden_dir();
    for file in WEIGHT_FILES {
        std::fs::copy(golden.join(file), dir.join(file)).unwrap();
    }
    // The golden config names the reference tokenizer's vision tokens.
    let config_path = dir.join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    for (key, token) in [
        ("vision_start_token_id", VISION_START),
        ("vision_end_token_id", VISION_END),
        ("image_token_id", IMAGE_PAD),
        ("video_token_id", VIDEO_PAD),
    ] {
        config[key] = json!(control_id(token));
    }
    std::fs::write(&config_path, config.to_string()).unwrap();
    let tokenizer = dir.join(super::chat::TOKENIZER_DIR);
    std::fs::create_dir_all(&tokenizer).unwrap();
    std::fs::write(
        tokenizer.join("tokenizer.json"),
        tokenizer_json().to_string(),
    )
    .unwrap();
    std::fs::write(dir.join(SYNTHETIC_MARKER), b"").unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        json!({"eos_token_id": [control_id(IM_END), control_id(END_OF_TEXT)]}).to_string(),
    )
    .unwrap();
}

/// A directory removed when dropped.
pub(crate) struct TempDir(pub(crate) std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A new checkpoint in its own temporary directory.
pub(crate) fn checkpoint_dir() -> TempDir {
    let dir = std::env::temp_dir().join(format!("izwi-qwen4-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    write_checkpoint(&dir);
    TempDir(dir)
}
