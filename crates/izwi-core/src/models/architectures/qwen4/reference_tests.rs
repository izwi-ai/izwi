//! Real-checkpoint parity against the reference JSON that
//! `scripts/fixtures/generate_qwen4_reference.py` writes from Transformers.
//! Ignored: it needs the 60 GB checkpoint and 64 GB of memory.
//!
//! For each recorded conversation: the prompt ids exactly; the logits after
//! the prompt (the best token, unless the reference's lead is inside the
//! noise of a BF16 run against our Q8_0 one, and the top 5 as a set within
//! that noise); then along the greedy reply, step by step while ours follows
//! the reference, the same checks at each step. The greedy replies are
//! printed side by side.

use std::path::PathBuf;

use super::chat::Qwen4ChatModel;
use super::tests::test_caches;
use crate::backends::DeviceProfile;
use crate::model::ModelVariant;
use crate::models::shared::chat::{
    ChatGenerationConfig, ChatMessage, ChatReasoningEffort, ChatRole,
};

/// A lead of the reference's best token over its second smaller than this
/// (in logits) may flip between a BF16 run and a Q8_0 one.
const NOISE: f32 = 0.75;

fn reference_path() -> PathBuf {
    std::env::var_os("IZWI_QWEN4_REFERENCE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4/reference.json")
        })
}

fn ids(value: &serde_json::Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect()
}

fn floats(value: &serde_json::Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

/// Compares our logits with the reference's top 5 at one position.
/// Returns whether the reference's best token is ours (or the lead is noise).
fn check_step(
    ours: &[f32],
    top5: &[u32],
    top5_logits: &[f32],
    what: &str,
    failures: &mut Vec<String>,
) -> bool {
    let best = ours
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(id, _)| id as u32)
        .unwrap();
    let lead = top5_logits[0] - top5_logits[1];
    let agrees = best == top5[0] || lead < NOISE;
    if !agrees {
        failures.push(format!(
            "{what}: best token {best}, reference {} (lead {lead:.2})",
            top5[0]
        ));
    }
    for (id, theirs) in top5.iter().zip(top5_logits) {
        let value = ours[*id as usize];
        if (value - theirs).abs() > NOISE + 0.05 * theirs.abs() {
            failures.push(format!(
                "{what}: logit of {id} is {value:.3}, reference {theirs:.3}"
            ));
        }
    }
    agrees
}

#[test]
#[ignore = "needs the published checkpoint, its reference JSON and 64 GB of memory"]
fn the_published_checkpoint_matches_the_reference() {
    let model_dir = std::env::var_os("IZWI_QWEN4_MODEL_DIR")
        .map(PathBuf::from)
        .expect("set IZWI_QWEN4_MODEL_DIR to the checkpoint");
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(reference_path()).expect("reference JSON"))
            .expect("reference JSON parses");
    let model = Qwen4ChatModel::load(
        &model_dir,
        ModelVariant::Qwen4Moe35BA3BFp8,
        DeviceProfile::cpu(),
    )
    .expect("load");
    eprintln!("{}", model.runtime_diagnostics());
    let mut failures = Vec::<String>::new();
    for case in reference["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().unwrap();
        let messages = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| ChatMessage {
                role: match message["role"].as_str().unwrap() {
                    "system" => ChatRole::System,
                    "assistant" => ChatRole::Assistant,
                    _ => ChatRole::User,
                },
                content: message["content"].as_str().unwrap().to_string(),
            })
            .collect::<Vec<_>>();
        let mut config = ChatGenerationConfig::default();
        if let Some(effort) = case["options"].get("reasoning_effort") {
            config.request.reasoning_effort = Some(
                serde_json::from_value::<ChatReasoningEffort>(effort.clone()).expect("an effort"),
            );
        }
        let prompt = model.prompt_token_ids(&messages, &config).expect("prompt");
        if prompt != ids(&case["prompt_ids"]) {
            failures.push(format!("{name}: prompt ids differ"));
            continue;
        }
        let tokens = ids(&case["tokens"]);
        let steps = case["top5"].as_array().unwrap().len();
        let cache = test_caches(model.config(), prompt.len() + steps + 8, 1).remove(0);
        let mut state = model
            .start_decode_managed(&prompt, tokens.len().max(1), &config, cache)
            .expect("prefill");
        let logits = model.next_logits_for_test(&mut state).unwrap();
        let last = &case["last_logits"];
        check_step(
            &logits,
            &ids(&last["top5"]),
            &floats(&last["top5_logits"]),
            &format!("{name}: after the prompt"),
            &mut failures,
        );
        let mut followed = 0;
        for step in 0..tokens.len() {
            let logits = model.next_logits_for_test(&mut state).unwrap();
            if step < steps {
                let agrees = check_step(
                    &logits,
                    &ids(&case["top5"][step]),
                    &floats(&case["top5_logits"][step]),
                    &format!("{name}: step {step}"),
                    &mut failures,
                );
                if !agrees {
                    break;
                }
            }
            let decoded = model.decode_step(&mut state).expect("decode");
            let ours = *state.generated_ids_for_test().last().unwrap();
            if ours != tokens[step] {
                // Within the noise: the replies part here, which is fine.
                break;
            }
            followed += 1;
            if decoded.finished {
                break;
            }
        }
        eprintln!(
            "{name}: {} prompt tokens, followed the reference for {followed} of {} tokens\n  ours:      {:?}\n  reference: {:?}",
            prompt.len(),
            tokens.len(),
            model.decode_text_for_test(state.generated_ids_for_test()),
            case["text"].as_str().unwrap_or_default(),
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
