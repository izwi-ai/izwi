//! Real-checkpoint parity against the reference JSON that
//! `scripts/fixtures/generate_sov_omni_reference.py` writes from the model's
//! own Transformers code. Ignored: it needs the 62.8 GB checkpoint and a CUDA
//! GPU of 80 GB.
//!
//! For each recorded conversation: the prompt ids exactly (audio slots
//! standing for the audio token), the audio embeddings and the logits after
//! the prompt's last token within BF16 tolerance, the first greedy tokens
//! inside the reference's top 5, and the greedy reply.

use std::path::PathBuf;

use candle_core::{DType, Device};

use super::chat::SovOmniChatModel;
use super::model_tests::caches_on;
use crate::models::shared::chat::{ChatGenerationConfig, ChatMessage, ChatRole};

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn reference_path() -> PathBuf {
    env_path("IZWI_SOV_OMNI_REFERENCE").unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sov_omni/reference.json")
    })
}

fn first_values(tensor: &candle_core::Tensor) -> Vec<f32> {
    tensor
        .flatten_all()
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .narrow(0, 0, 16)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn assert_close(ours: &[f32], theirs: &serde_json::Value, slack: f32, what: &str) {
    for (ours, theirs) in ours.iter().zip(theirs.as_array().unwrap()) {
        let theirs = theirs.as_f64().unwrap() as f32;
        assert!(
            (ours - theirs).abs() <= slack + 0.05 * theirs.abs(),
            "{what}: {ours} vs {theirs}"
        );
    }
}

#[test]
#[ignore = "needs the published checkpoint, its reference JSON and a CUDA GPU"]
fn the_published_checkpoint_matches_the_reference() {
    let model_dir =
        env_path("IZWI_SOV_OMNI_MODEL_DIR").expect("set IZWI_SOV_OMNI_MODEL_DIR to the checkpoint");
    let audio_dir = env_path("IZWI_SOV_OMNI_AUDIO_DIR")
        .expect("set IZWI_SOV_OMNI_AUDIO_DIR to the reference clips");
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(reference_path()).expect("reference JSON"))
            .expect("reference JSON parses");
    let device = Device::new_cuda(0).expect("a CUDA device");
    let model = SovOmniChatModel::load_on_for_test(&model_dir, &device).expect("load");
    eprintln!("{}", model.runtime_diagnostics());
    let audio_token = model.model().config().audio_token_id;
    let config = ChatGenerationConfig::default();
    for case in reference["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().unwrap();
        let messages = [
            ChatMessage {
                role: ChatRole::System,
                content: case["system"].as_str().unwrap().to_string(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: case["user"].as_str().unwrap().to_string(),
            },
        ];
        let clips = case["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|file| {
                let bytes = std::fs::read(audio_dir.join(file.as_str().unwrap())).unwrap();
                let (samples, rate) =
                    crate::audio::decode_audio_bytes_to_mono(&bytes).expect("a WAV file");
                let samples =
                    crate::audio::resample_mono_high_quality(&samples, rate, 16_000).unwrap();
                model.prepare_clip(&samples).unwrap()
            })
            .collect::<Vec<_>>();
        let expected_ids = case["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let context = expected_ids.len() + 160;
        let cache = caches_on(
            &model.model().config().decoder,
            &device,
            model.model().dtype(),
            1,
            context,
        )
        .remove(0);
        let mut state = if clips.is_empty() {
            let ids = model.prompt_token_ids(&messages, &config).unwrap();
            assert_eq!(ids, expected_ids, "{name}: prompt ids");
            model
                .start_decode_managed(&ids, 128, &config, cache)
                .unwrap()
        } else {
            let prepared = model
                .prepare_prompt_with_clips(&messages, &config, &clips)
                .unwrap();
            // A slot stands where the reference has the audio token.
            let ids = prepared
                .prompt_ids()
                .iter()
                .map(|id| {
                    if model.model().is_audio_slot(*id) {
                        audio_token
                    } else {
                        *id
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(ids, expected_ids, "{name}: prompt ids");
            let embeddings = model
                .model()
                .tower()
                .embed(&clips.iter().collect::<Vec<_>>())
                .unwrap();
            assert_close(
                &first_values(&embeddings[0]),
                &case["audio_embeddings"]["first"],
                0.05,
                &format!("{name}: audio embeddings"),
            );
            model
                .start_prepared_decode_managed(&prepared, 128, &config, cache)
                .unwrap()
        };
        // Sixty BF16 layers: the logits (capped at 30) agree to a few tenths.
        assert_close(
            &first_values(
                state
                    .unconsumed_logits_for_test()
                    .expect("the prefill's logits"),
            ),
            &case["last_logits"]["first"],
            0.5,
            &format!("{name}: logits after the prompt"),
        );
        let mut text = String::new();
        while !state.finished_for_test() {
            text.push_str(&model.decode_step(&mut state).unwrap().delta);
        }
        for (step, (token, top5)) in state
            .generated_ids_for_test()
            .iter()
            .zip(case["top5"].as_array().unwrap())
            .enumerate()
        {
            let top5 = top5
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap() as u32)
                .collect::<Vec<_>>();
            assert!(
                top5.contains(token),
                "{name}: step {step} token {token} not in {top5:?}"
            );
        }
        eprintln!("{name}: {text}");
        assert_eq!(text.trim(), case["text"].as_str().unwrap(), "{name}: reply");
    }
}
