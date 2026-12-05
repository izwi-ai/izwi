use std::sync::Arc;

use candle_core::Device;

use super::super::cache::{tensor_state_domains, CONVOLUTION_STATE_DOMAIN, RECURRENT_STATE_DOMAIN};
use super::super::synthetic::{checkpoint_dir, control_id, TempDir};
use super::super::tests::test_caches;
use super::*;
use crate::backends::state::{negotiate_state_plan, StateBackendPlanRequest, TensorStateCapacity};
use crate::kv::v2::{
    InferenceStateContract, PrefixPolicy, StateGroupId, StateGroupSpec, CURRENT_INFERENCE_STATE_ABI,
};
use crate::models::shared::chat::{ChatReasoningEffort, ChatRole};

/// Stands in for the catalog entry until the family is registered.
const VARIANT: ModelVariant = ModelVariant::Qwen36Moe35BA3BFp8;

fn model() -> (Qwen4ChatModel, TempDir) {
    let dir = checkpoint_dir();
    let model = Qwen4ChatModel::load_with_precision(
        &dir.0,
        VARIANT,
        DeviceProfile::cpu(),
        Qwen4CpuPrecision::F32,
    )
    .unwrap();
    (model, dir)
}

/// A model whose replies never end on a token, so random weights generate
/// as many tokens as a test asks for.
fn endless(mut model: Qwen4ChatModel) -> Qwen4ChatModel {
    model.turn_ends = vec![u32::MAX];
    model
}

fn user(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: ChatRole::User,
        content: text.to_string(),
    }]
}

fn greedy() -> ChatGenerationConfig {
    ChatGenerationConfig::default()
}

/// A tensor-state arena for `sequences` sequences of the model.
fn tensor_arena(model: &Qwen4ChatModel, sequences: u32) -> TensorStateArena {
    let [recurrent, convolution] =
        tensor_state_domains(model.config(), PrefixPolicy::Disabled).unwrap();
    let contract = InferenceStateContract {
        abi: CURRENT_INFERENCE_STATE_ABI,
        domains: vec![recurrent, convolution],
        groups: vec![StateGroupSpec {
            id: StateGroupId::new(1),
            domains: vec![RECURRENT_STATE_DOMAIN, CONVOLUTION_STATE_DOMAIN],
            prefix_shareable: false,
        }],
    };
    let plan = negotiate_state_plan(
        &contract,
        &StateBackendPlanRequest {
            backend: BackendKind::Cpu,
            device_ordinal: None,
            page_tokens_hint: None,
            storage_dtype_hint: None,
        },
    )
    .unwrap();
    let capacity = TensorStateCapacity::for_plan(&plan, sequences, sequences).unwrap();
    TensorStateArena::new_with_contract(Arc::new(plan), &contract, capacity, Device::Cpu).unwrap()
}

/// The same view of a session's cache the engine hands back each quantum.
fn view(state: &ChatDecodeState) -> PhysicalPagedKvCache {
    let cache = &state.kv;
    PhysicalPagedKvCache::new(
        cache.arena().clone(),
        cache
            .arena()
            .config()
            .layers
            .iter()
            .map(|layer| layer.binding)
            .collect(),
        cache.blocks.clone(),
        cache.context_len(),
    )
    .unwrap()
}

/// Generates `steps` tokens of one session, decode step by decode step.
fn generate(model: &Qwen4ChatModel, state: &mut ChatDecodeState, steps: usize) -> String {
    let mut text = String::new();
    for _ in 0..steps {
        let step = model.decode_step(state).unwrap();
        text.push_str(&step.delta);
        if step.finished {
            break;
        }
    }
    text
}

#[test]
fn prompts_open_the_reply_as_the_protocol_does() {
    let (model, _dir) = model();
    let ids = model.prompt_token_ids(&user("Hi"), &greedy()).unwrap();
    let think = control_id(super::super::prompt::THINK_OPEN);
    let think_close = control_id(super::super::prompt::THINK_CLOSE);
    assert_eq!(ids.last(), Some(&think));
    // A JSON reply does not think first.
    let mut json = greedy();
    json.constrain_json_object = true;
    let ids = model.prompt_token_ids(&user("Hi"), &json).unwrap();
    assert_eq!(&ids[ids.len() - 2..], [think, think_close]);
    // A conflict the protocol refuses is an error, not a guess.
    let mut conflict = greedy();
    conflict.request.enable_thinking = Some(false);
    conflict.request.reasoning_effort = Some(ChatReasoningEffort::Low);
    assert!(model.prompt_token_ids(&user("Hi"), &conflict).is_err());
    // The history boundary is the reply's turn.
    let boundary = model.history_boundary(&ids).unwrap();
    assert_eq!(ids[boundary], control_id(IM_START));
}

#[test]
fn batched_rows_match_each_row_alone() {
    let (model, _dir) = model();
    let model = endless(model);
    let prompts = [
        "Hello there",
        "2+2?",
        "A longer prompt about the weather in Harare",
    ]
    .map(|text| model.prompt_token_ids(&user(text), &greedy()).unwrap());
    let alone = prompts
        .iter()
        .map(|prompt| {
            let cache = test_caches(model.config(), 256, 1).remove(0);
            let mut state = model
                .start_decode_managed(prompt, 6, &greedy(), cache)
                .unwrap();
            generate(&model, &mut state, 6);
            state.generated_ids.clone()
        })
        .collect::<Vec<_>>();

    let caches = test_caches(model.config(), 256, prompts.len());
    let mut states = prompts
        .iter()
        .zip(caches)
        .map(|(prompt, cache)| {
            let mut state = model
                .start_decode_managed(prompt, 6, &greedy(), cache)
                .unwrap();
            // The first token comes from the prefill's logits.
            model.decode_step(&mut state).unwrap();
            state
        })
        .collect::<Vec<_>>();
    for _ in 1..6 {
        let mut rows = states.iter_mut().collect::<Vec<_>>();
        let steps = model.decode_step_batch(&mut rows).unwrap();
        assert_eq!(steps.len(), prompts.len());
    }
    for (state, alone) in states.iter().zip(&alone) {
        assert_eq!(state.generated_ids_for_test(), alone.as_slice());
    }
}

#[test]
fn quanta_staged_into_the_arena_continue_exactly() {
    let (model, _dir) = model();
    let model = endless(model);
    let prompt = model.prompt_token_ids(&user("Tell me"), &greedy()).unwrap();
    let mut plain = model
        .start_decode_managed(
            &prompt,
            8,
            &greedy(),
            test_caches(model.config(), 256, 1).remove(0),
        )
        .unwrap();
    generate(&model, &mut plain, 8);

    let arena = tensor_arena(&model, 1);
    let sequence = 9u64;
    arena
        .register(PhysicalStateSequenceId::new(sequence).unwrap())
        .unwrap();
    let mut state = model
        .start_decode_managed(
            &prompt,
            8,
            &greedy(),
            test_caches(model.config(), 256, 1).remove(0),
        )
        .unwrap();
    state.bind_tensor_sequence(sequence).unwrap();
    let mut transaction = 0u64;
    let stage = |state: &mut ChatDecodeState, transaction: u64| {
        let id = PhysicalStateTransactionId::new(transaction).unwrap();
        arena
            .begin(id, PhysicalStateSequenceId::new(sequence).unwrap())
            .unwrap();
        state
            .stage_tensor_state(&arena, transaction, model.state_device())
            .unwrap();
        id
    };
    // The prefill's quantum.
    transaction += 1;
    let id = stage(&mut state, transaction);
    arena.commit(id, state.kv.context_len() as u64).unwrap();
    for step in 0..8 {
        state.restore_tensor_state(model.config(), &arena).unwrap();
        let checkpoint = state.begin_managed_quantum(view(&state), None).unwrap();
        model.decode_step(&mut state).unwrap();
        transaction += 1;
        let id = stage(&mut state, transaction);
        if step == 3 {
            // A failed quantum: the transaction aborts and the session
            // rolls back, then runs the same step again.
            arena.abort(id).unwrap();
            state.rollback_managed_quantum(checkpoint);
            assert!(
                model.decode_step(&mut state).is_err(),
                "runs on stale state"
            );
            state.restore_tensor_state(model.config(), &arena).unwrap();
            let _ = state.begin_managed_quantum(view(&state), None).unwrap();
            model.decode_step(&mut state).unwrap();
            transaction += 1;
            let id = stage(&mut state, transaction);
            arena.commit(id, state.kv.context_len() as u64).unwrap();
        } else {
            arena.commit(id, state.kv.context_len() as u64).unwrap();
        }
    }
    assert_eq!(
        state.generated_ids_for_test(),
        plain.generated_ids_for_test()
    );
}

#[test]
fn a_replayed_session_continues_where_it_was_released() {
    let (model, _dir) = model();
    let model = endless(model);
    let prompt = model.prompt_token_ids(&user("Count"), &greedy()).unwrap();
    let fresh = || test_caches(model.config(), 256, 1).remove(0);
    let mut whole = model
        .start_decode_managed(&prompt, 10, &greedy(), fresh())
        .unwrap();
    generate(&model, &mut whole, 10);

    let mut released = model
        .start_decode_managed(&prompt, 10, &greedy(), fresh())
        .unwrap();
    generate(&model, &mut released, 4);
    let saved = released.replay_checkpoint().unwrap();
    drop(released);
    let mut replay = model.begin_replay_managed(&saved, fresh()).unwrap();
    let end = saved.replay_tokens();
    let mut start = 0;
    while start < end {
        let stop = (start + 5).min(end);
        model
            .continue_replay(&mut replay, &prompt, start, stop)
            .unwrap();
        start = stop;
    }
    generate(&model, &mut replay, 6);
    assert_eq!(
        replay.generated_ids_for_test(),
        whole.generated_ids_for_test()
    );
}

#[test]
fn resumable_prefill_in_spans_matches_one_span() {
    let (model, _dir) = model();
    let model = endless(model);
    let prompt = model
        .prompt_token_ids(&user("Spans of a prompt split three ways"), &greedy())
        .unwrap();
    let fresh = || test_caches(model.config(), 256, 1).remove(0);
    let mut one = model
        .start_decode_managed(&prompt, 4, &greedy(), fresh())
        .unwrap();
    generate(&model, &mut one, 4);
    let mut spans = model
        .begin_resumable_prefill_managed(&prompt, 4, &greedy(), fresh())
        .unwrap();
    let cuts = [0, 7, 19, prompt.len()];
    for pair in cuts.windows(2) {
        let complete = model
            .continue_resumable_prefill(&mut spans, &prompt, pair[0], pair[1])
            .unwrap();
        assert_eq!(complete, pair[1] == prompt.len());
    }
    generate(&model, &mut spans, 4);
    assert_eq!(spans.generated_ids_for_test(), one.generated_ids_for_test());
}

#[test]
fn replies_keep_the_markup_the_server_parses() {
    let (model, _dir) = model();
    let mut reply = Qwen4Reply::new();
    let mut text = String::new();
    for id in [
        b'h' as u32,
        control_id(super::super::prompt::THINK_CLOSE),
        b'a' as u32,
        control_id(super::super::prompt::TOOL_CALL_OPEN),
    ] {
        text.push_str(&reply.push(&model.tokenizer, &model.turn_ends, id).unwrap());
    }
    assert_eq!(text, "h</think>a<tool_call>");
    assert!(reply
        .push(&model.tokenizer, &model.turn_ends, control_id(IM_END))
        .unwrap()
        .is_empty());
    assert!(reply.ended);
}
