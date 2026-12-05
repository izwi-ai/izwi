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

/// The catalog entry the tests load as.
const VARIANT: ModelVariant = ModelVariant::Qwen4Moe35BA3BFp8;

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
    tensor_arena_on(model, sequences, BackendKind::Cpu, &Device::Cpu)
}

/// The same arena on `device`, as the engine builds it on its worker.
fn tensor_arena_on(
    model: &Qwen4ChatModel,
    sequences: u32,
    backend: BackendKind,
    device: &Device,
) -> TensorStateArena {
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
            backend,
            device_ordinal: (backend != BackendKind::Cpu).then_some(0),
            page_tokens_hint: None,
            storage_dtype_hint: None,
        },
    )
    .unwrap();
    let capacity = TensorStateCapacity::for_plan(&plan, sequences, sequences).unwrap();
    TensorStateArena::new_with_contract(Arc::new(plan), &contract, capacity, device.clone())
        .unwrap()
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
    batched_rows_match_alone(endless(model), |model, rows| {
        test_caches(model.config(), 256, rows)
    });
}

/// Rows decoded in one batch generate what each generates alone.
fn batched_rows_match_alone(
    model: Qwen4ChatModel,
    caches: impl Fn(&Qwen4ChatModel, usize) -> Vec<PhysicalPagedKvCache>,
) {
    let prompts = [
        "Hello there",
        "2+2?",
        "A longer prompt about the weather in Harare",
    ]
    .map(|text| model.prompt_token_ids(&user(text), &greedy()).unwrap());
    let alone = prompts
        .iter()
        .map(|prompt| {
            let cache = caches(&model, 1).remove(0);
            let mut state = model
                .start_decode_managed(prompt, 6, &greedy(), cache)
                .unwrap();
            generate(&model, &mut state, 6);
            state.generated_ids.clone()
        })
        .collect::<Vec<_>>();

    let mut states = prompts
        .iter()
        .zip(caches(&model, prompts.len()))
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
    let arena = tensor_arena(&model, 1);
    staged_quanta_continue_exactly(&model, &arena, || {
        test_caches(model.config(), 256, 1).remove(0)
    });
}

/// A session staged into `arena` after every quantum, and restored from it
/// before the next, generates what a session never staged does.
fn staged_quanta_continue_exactly(
    model: &Qwen4ChatModel,
    arena: &TensorStateArena,
    cache: impl Fn() -> PhysicalPagedKvCache,
) {
    let prompt = model.prompt_token_ids(&user("Tell me"), &greedy()).unwrap();
    let mut plain = model
        .start_decode_managed(&prompt, 8, &greedy(), cache())
        .unwrap();
    generate(model, &mut plain, 8);

    let sequence = 9u64;
    arena
        .register(PhysicalStateSequenceId::new(sequence).unwrap())
        .unwrap();
    let mut state = model
        .start_decode_managed(&prompt, 8, &greedy(), cache())
        .unwrap();
    state.bind_tensor_sequence(sequence).unwrap();
    let mut transaction = 0u64;
    let stage = |state: &mut ChatDecodeState, transaction: u64| {
        let id = PhysicalStateTransactionId::new(transaction).unwrap();
        arena
            .begin(id, PhysicalStateSequenceId::new(sequence).unwrap())
            .unwrap();
        state.stage_tensor_state(arena, transaction).unwrap();
        id
    };
    // The prefill's quantum.
    transaction += 1;
    let id = stage(&mut state, transaction);
    arena.commit(id, state.kv.context_len() as u64).unwrap();
    for step in 0..8 {
        state.restore_tensor_state(arena).unwrap();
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
            state.restore_tensor_state(arena).unwrap();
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

/// A test picture whose pixels follow `seed`.
fn picture(width: u32, height: u32, seed: u32) -> image::DynamicImage {
    image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
        let value = |k: u32| ((x * 7 + y * 13 + seed * 31 + k * 17) % 251) as u8;
        image::Rgb([value(0), value(1), value(2)])
    }))
}

/// `image` as a PNG data URL, as a client sends it.
fn data_url(image: &image::DynamicImage) -> String {
    use base64::Engine;
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn with_image(text: &str) -> Vec<ChatMessage> {
    user(&format!(
        "{} {text}",
        crate::models::shared::chat::CHAT_IMAGE_PLACEHOLDER
    ))
}

/// A prompt with an image: the placeholder becomes the image's pads (counted
/// alike without running the tower), the image sits on its grid, spans that
/// split the image prefill as one span does, a replay after release resumes
/// exactly, and another image changes the logits.
#[test]
fn a_prompt_with_an_image_prefills_in_spans_and_replays_exactly() {
    let (model, _dir) = model();
    let model = endless(model);
    assert!(model.accepts_images());
    let messages = with_image("What is this?");
    let image = picture(300, 200, 1);
    let prepared = model
        .prepare_prompt_with_images(&messages, &greedy(), std::slice::from_ref(&image))
        .unwrap();
    let prompt = prepared.prompt_ids().to_vec();
    // 300x200 px is below the processor's 65,536 pixels: it grows to
    // 320x224, ten by seven 32-pixel tokens, which advance the text by ten.
    assert_eq!(prepared.image_tokens(), 70);
    let pad = control_id(super::super::prompt::IMAGE_PAD);
    let first = prompt.iter().position(|id| *id == pad).unwrap();
    assert!(prompt[first..first + 70].iter().all(|id| *id == pad));
    assert_eq!(prompt.iter().filter(|id| **id == pad).count(), 70);
    assert_eq!(
        prompt[first - 1],
        control_id(super::super::prompt::VISION_START)
    );
    assert_eq!(
        prompt[first + 70],
        control_id(super::super::prompt::VISION_END)
    );
    assert_eq!(prepared.media.positions.text_shift(), 10 - 70);

    let mut config = greedy();
    config.request.media_inputs = vec![ChatMediaInput {
        kind: crate::models::shared::chat::ChatMediaKind::Image,
        source: data_url(&image),
    }];
    assert_eq!(model.prompt_token_ids(&messages, &config).unwrap(), prompt);

    let fresh = || test_caches(model.config(), 256, 1).remove(0);
    let mut whole = model
        .start_prepared_decode_managed(&prepared, 8, &greedy(), fresh())
        .unwrap();
    generate(&model, &mut whole, 8);

    let mut spans = model
        .begin_prepared_prefill_managed(&prepared, 8, &greedy(), fresh())
        .unwrap();
    let cuts = [0, first + 9, first + 41, prompt.len()];
    for pair in cuts.windows(2) {
        model
            .continue_resumable_prefill(&mut spans, &prompt, pair[0], pair[1])
            .unwrap();
    }
    generate(&model, &mut spans, 8);
    assert_eq!(
        spans.generated_ids_for_test(),
        whole.generated_ids_for_test()
    );

    let mut released = model
        .start_prepared_decode_managed(&prepared, 8, &greedy(), fresh())
        .unwrap();
    generate(&model, &mut released, 3);
    let saved = released.replay_checkpoint().unwrap();
    drop(released);
    let mut replay = model.begin_replay_managed(&saved, fresh()).unwrap();
    let end = saved.replay_tokens();
    let mut start = 0;
    while start < end {
        let stop = (start + 23).min(end);
        model
            .continue_replay(&mut replay, &prompt, start, stop)
            .unwrap();
        start = stop;
    }
    generate(&model, &mut replay, 5);
    assert_eq!(
        replay.generated_ids_for_test(),
        whole.generated_ids_for_test()
    );

    let logits = |prepared: &Qwen4PreparedPrompt| {
        let mut state = model
            .start_prepared_decode_managed(prepared, 1, &greedy(), fresh())
            .unwrap();
        model.next_logits_for_test(&mut state).unwrap()
    };
    let other = model
        .prepare_prompt_with_images(&messages, &greedy(), &[picture(300, 200, 2)])
        .unwrap();
    assert_eq!(other.prompt_ids(), prompt.as_slice());
    assert_ne!(logits(&other), logits(&prepared));
}

/// Image pads need their image: a text prompt that places one, or a pad
/// count that is not the images', is refused.
#[test]
fn image_pads_without_their_images_are_refused() {
    let (model, _dir) = model();
    let messages = with_image("What is this?");
    assert!(model.prompt_token_ids(&messages, &greedy()).is_err());
    let prepared = model
        .prepare_prompt_with_images(&messages, &greedy(), &[picture(64, 64, 3)])
        .unwrap();
    let cache = test_caches(model.config(), 256, 1).remove(0);
    assert!(model
        .begin_resumable_prefill_managed(prepared.prompt_ids(), 4, &greedy(), cache)
        .is_err());
    let two = [picture(64, 64, 3), picture(64, 64, 4)];
    assert!(model
        .prepare_prompt_with_images(&messages, &greedy(), &two)
        .is_err());
    assert!(model
        .prepare_prompt_with_images(&user("No image here"), &greedy(), &two[..1])
        .is_err());
}

#[cfg(feature = "metal")]
mod metal {
    use super::super::super::tests::test_caches_on;
    use super::*;
    use crate::backends::{DeviceCapabilities, DeviceKind};

    fn metal_model(device: &Device) -> (Qwen4ChatModel, TempDir) {
        let dir = checkpoint_dir();
        let profile = DeviceProfile {
            device: device.clone(),
            kind: DeviceKind::Metal,
            capabilities: DeviceCapabilities::default(),
            memory_pool: None,
        };
        let model = Qwen4ChatModel::load(&dir.0, VARIANT, profile).unwrap();
        (model, dir)
    }

    fn caches(model: &Qwen4ChatModel, rows: usize) -> Vec<PhysicalPagedKvCache> {
        let device = model.state_device();
        test_caches_on(
            model.config(),
            256,
            rows,
            device,
            kv_dtype(BackendKind::Metal),
        )
    }

    /// The chat surface on the device trunk: its sequence state lives on the
    /// device, batched rows decode as each does alone, quanta staged into a
    /// Metal arena continue exactly, and the logits track the CPU's.
    #[test]
    fn metal_chat_serves_from_the_device_trunk() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_chat_serves_from_the_device_trunk")
        else {
            return;
        };
        let (model, _dir) = metal_model(&device);
        let model = endless(model);
        assert_eq!(model.runtime_diagnostics()["trunk"]["kind"], "device");
        assert!(matches!(model.state_home(), StateHome::Device(_)));

        let prompt = model.prompt_token_ids(&user("Hello"), &greedy()).unwrap();
        let (cpu, _cpu_dir) = super::model();
        let reference = {
            let cache = test_caches(cpu.config(), 256, 1).remove(0);
            let mut state = cpu
                .start_decode_managed(&prompt, 1, &greedy(), cache)
                .unwrap();
            cpu.next_logits_for_test(&mut state).unwrap()
        };
        let ours = {
            let cache = caches(&model, 1).remove(0);
            let mut state = model
                .start_decode_managed(&prompt, 1, &greedy(), cache)
                .unwrap();
            model.next_logits_for_test(&mut state).unwrap()
        };
        let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
        let error = ours
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale;
        // F16 on the golden checkpoint's random weights; the trunk's own
        // tests hold Metal to the host trunk exactly in F32.
        assert!(error < 0.1, "relative logit error {error}");

        let arena = tensor_arena_on(&model, 1, BackendKind::Metal, &device);
        staged_quanta_continue_exactly(&model, &arena, || caches(&model, 1).remove(0));
        batched_rows_match_alone(model, caches);
    }

    /// A prompt with an image on the device trunk: the tower runs on Metal
    /// in F16 and the logits track the CPU's.
    #[test]
    fn metal_chat_reads_images() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_chat_reads_images")
        else {
            return;
        };
        let (model, _dir) = metal_model(&device);
        let (cpu, _cpu_dir) = super::model();
        let messages = with_image("What is this?");
        let image = [picture(300, 200, 5)];
        let logits = |model: &Qwen4ChatModel, cache: PhysicalPagedKvCache| {
            let prepared = model
                .prepare_prompt_with_images(&messages, &greedy(), &image)
                .unwrap();
            let mut state = model
                .start_prepared_decode_managed(&prepared, 1, &greedy(), cache)
                .unwrap();
            (
                prepared.prompt_ids().to_vec(),
                model.next_logits_for_test(&mut state).unwrap(),
            )
        };
        let (prompt, reference) = logits(&cpu, test_caches(cpu.config(), 256, 1).remove(0));
        let (ours_prompt, ours) = logits(&model, caches(&model, 1).remove(0));
        assert_eq!(ours_prompt, prompt);
        let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
        let error = ours
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            / scale;
        assert!(error < 0.1, "relative logit error {error}");
    }
}
