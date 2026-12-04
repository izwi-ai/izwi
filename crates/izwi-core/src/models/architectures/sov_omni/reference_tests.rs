//! Real-checkpoint parity against the reference JSON that
//! `scripts/fixtures/generate_sov_omni_reference.py` writes from the model's
//! own Transformers code. Ignored: it needs the 62.8 GB checkpoint and a CUDA
//! GPU of 80 GB.
//!
//! For each recorded conversation: the prompt ids exactly (audio slots
//! standing for the audio token), the audio embeddings and the logits after
//! the prompt's last token within BF16 tolerance, then, teacher forced along
//! the reference's first greedy tokens, the logits at its top 5 and the best
//! token (unless the reference's lead is inside BF16 noise). The free-running
//! greedy reply is printed beside the reference's.

use std::path::PathBuf;

use candle_core::{DType, Device};

use super::chat::SovOmniChatModel;
use super::model::SpanAudio;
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
    // Every case runs; what differs is reported together at the end.
    let mut failures = Vec::<String>::new();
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
        let steps = case["top5"].as_array().unwrap().len();
        let mut rows = caches_on(
            &model.model().config().decoder,
            &device,
            model.model().dtype(),
            steps + 1,
            context,
        );
        let cache = rows.pop().unwrap();
        let (mut state, slots, features) = if clips.is_empty() {
            let ids = model.prompt_token_ids(&messages, &config).unwrap();
            assert_eq!(ids, expected_ids, "{name}: prompt ids");
            let state = model
                .start_decode_managed(&ids, 128, &config, cache)
                .unwrap();
            (state, ids, None)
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
            // Every embedding of every clip, by its norm.
            let norms = candle_core::Tensor::cat(&embeddings, 0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .sqr()
                .unwrap()
                .sum(1)
                .unwrap()
                .sqrt()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let expected = case["audio_embeddings"]["row_norms"].as_array().unwrap();
            assert_eq!(norms.len(), expected.len(), "{name}: audio embedding count");
            let (mut worst_norm, mut at) = (0f32, 0);
            for (index, (ours, theirs)) in norms.iter().zip(expected).enumerate() {
                let relative = (ours / theirs.as_f64().unwrap() as f32 - 1.0).abs();
                if relative > worst_norm {
                    (worst_norm, at) = (relative, index);
                }
            }
            eprintln!(
                "{name}: {} audio embeddings, worst norm difference {:.2}% at {at}",
                norms.len(),
                worst_norm * 100.0
            );
            failures
                .extend((worst_norm > 0.05).then(|| format!("{name}: audio embedding {at} norm")));
            let state = model
                .start_prepared_decode_managed(&prepared, 128, &config, cache)
                .unwrap();
            (
                state,
                prepared.prompt_ids().to_vec(),
                Some(prepared.audio_features_for_test().clone()),
            )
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
        // Teacher forced: after the prompt and the reference's first `step`
        // tokens, the logits at the reference's top 5 agree with its own,
        // and the best token is the reference's unless its lead is inside
        // the noise of two BF16 runs.
        let reference_tokens = case["tokens"].as_array().unwrap();
        let mut worst = 0f32;
        for (step, (top5, values)) in case["top5"]
            .as_array()
            .unwrap()
            .iter()
            .zip(case["top5_logits"].as_array().unwrap())
            .enumerate()
        {
            let mut ids = slots.clone();
            ids.extend(
                reference_tokens[..step]
                    .iter()
                    .map(|id| id.as_u64().unwrap() as u32),
            );
            let audio = features.as_ref().map(|features| SpanAudio {
                features,
                used: 0,
                prompt: slots.len(),
            });
            let embeds = model.model().embed_span(&ids, audio).unwrap();
            let mut cache = rows.pop().unwrap();
            let hidden = model.model().forward_span(embeds, &mut cache).unwrap();
            let logits = model
                .model()
                .decoder()
                .logits(&hidden)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let top5 = top5
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_u64().unwrap() as usize)
                .collect::<Vec<_>>();
            let values = values
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap() as f32)
                .collect::<Vec<_>>();
            for (id, value) in top5.iter().zip(&values) {
                let difference = (logits[*id] - value).abs();
                worst = worst.max(difference);
                if difference > 0.75 {
                    failures.push(format!(
                        "{name}: step {step} token {id}: {} vs {value}",
                        logits[*id]
                    ));
                }
            }
            let best = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let lead = values[0] - values[1];
            eprintln!(
                "{name}: step {step} best {best} (reference {} lead {lead:.3})",
                top5[0]
            );
            if best != top5[0] && lead >= 0.5 {
                failures.push(format!(
                    "{name}: step {step} best {best}, reference {} leads by {lead}",
                    top5[0]
                ));
            }
        }
        eprintln!("{name}: worst logit difference {worst:.3}");
        let mut text = String::new();
        while !state.finished_for_test() {
            text.push_str(&model.decode_step(&mut state).unwrap().delta);
        }
        // The free-running greedy reply can leave the reference's at a near
        // tie; it is printed beside it, not asserted.
        eprintln!("{name}: ours: {}", text.trim());
        eprintln!("{name}: reference: {}", case["text"].as_str().unwrap());
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
