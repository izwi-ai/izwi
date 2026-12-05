//! The served chat model on engine-owned state, on the synthetic checkpoint.

use serde_json::json;

use super::chat::{
    media_resource_estimate, slot_ids, ChatDecodeState, SovOmniChatModel, SovOmniPreparedPrompt,
};
use super::decoder::state::OmniCaches;
use super::model_tests::{caches, max_difference, values};
use super::prompt::{json_reply, render_prompt};
use super::synthetic::{temp_checkpoint, test_audio, TempCheckpoint, VOCAB, WINDOW_SAMPLES};
use super::{MAX_CLIPS, MAX_CONTEXT_TOKENS};
use crate::models::shared::chat::{
    ChatGenerationConfig, ChatMediaInput, ChatMediaKind, ChatMessage, ChatRole,
    CHAT_AUDIO_PLACEHOLDER,
};

/// Positions a test sequence may reach.
const CAPACITY: usize = 512;

fn load() -> (TempCheckpoint, SovOmniChatModel) {
    let dir = temp_checkpoint();
    let model = SovOmniChatModel::load_reference_for_test(dir.path()).unwrap();
    (dir, model)
}

fn cache(model: &SovOmniChatModel) -> OmniCaches {
    caches(&model.model().config().decoder, 1, CAPACITY).remove(0)
}

fn message(role: ChatRole, content: &str) -> ChatMessage {
    ChatMessage {
        role,
        content: content.to_string(),
    }
}

fn user(content: &str) -> Vec<ChatMessage> {
    vec![message(ChatRole::User, content)]
}

fn prompt(model: &SovOmniChatModel, messages: &[ChatMessage]) -> Vec<u32> {
    model
        .prompt_token_ids(messages, &ChatGenerationConfig::default())
        .unwrap()
}

fn logits(state: &ChatDecodeState) -> Vec<f32> {
    values(state.unconsumed_logits_for_test().unwrap())
}

/// Decodes until `tokens` are generated (greedy, on a model whose replies
/// never end) and returns them.
fn decode(model: &SovOmniChatModel, state: &mut ChatDecodeState, tokens: usize) -> Vec<u32> {
    while state.generated_ids_for_test().len() < tokens && !state.finished_for_test() {
        model.decode_step(state).unwrap();
    }
    state.generated_ids_for_test().to_vec()
}

fn clip_message(text: &str, clips: usize) -> Vec<ChatMessage> {
    user(&format!("{}{text}", CHAT_AUDIO_PLACEHOLDER.repeat(clips)))
}

fn prepared(
    model: &SovOmniChatModel,
    messages: &[ChatMessage],
    audio: &[Vec<f32>],
) -> SovOmniPreparedPrompt {
    let clips = audio
        .iter()
        .map(|samples| model.prepare_clip(samples).unwrap())
        .collect::<Vec<_>>();
    model
        .prepare_prompt_with_clips(messages, &ChatGenerationConfig::default(), &clips)
        .unwrap()
}

#[test]
fn a_prompt_prefilled_in_spans_gives_the_whole_prompts_logits() {
    let (_dir, model) = load();
    let config = ChatGenerationConfig::default();
    let ids = prompt(&model, &user("What is the tallest mountain on Earth?"));
    let whole = model
        .start_decode_managed(&ids, 4, &config, cache(&model))
        .unwrap();
    let mut spans = model
        .begin_resumable_prefill_managed(&ids, 4, &config, cache(&model))
        .unwrap();
    let cuts = [0, 7, 8, 21, ids.len()];
    for pair in cuts.windows(2) {
        let complete = model
            .continue_resumable_prefill(&mut spans, &ids, pair[0], pair[1])
            .unwrap();
        assert_eq!(complete, pair[1] == ids.len());
        assert_eq!(spans.prefill_progress(), pair[1]);
    }
    assert!(max_difference(&logits(&whole), &logits(&spans)) < 1e-4);
    // A span that does not continue the cursor is refused.
    assert!(model
        .continue_resumable_prefill(&mut spans, &ids, 3, 5)
        .is_err());
}

#[test]
fn rows_decode_in_a_batch_as_they_do_alone() {
    let (_dir, model) = load();
    let model = model.without_turn_end_for_test();
    let config = ChatGenerationConfig::default();
    let prompts = [
        prompt(&model, &user("Name three rivers.")),
        prompt(
            &model,
            &user("Why is the sky blue at noon and red at dusk?"),
        ),
        prompt(&model, &user("Hi")),
    ];
    let start = |ids: &[u32], cache: OmniCaches| {
        let mut state = model.start_decode_managed(ids, 16, &config, cache).unwrap();
        // The first token comes from the prompt's own logits.
        model.decode_step(&mut state).unwrap();
        state
    };
    let alone = prompts
        .iter()
        .map(|ids| decode(&model, &mut start(ids, cache(&model)), 9))
        .collect::<Vec<_>>();
    // The rows of a batch are sessions of one arena.
    let mut states = prompts
        .iter()
        .zip(caches(&model.model().config().decoder, 3, CAPACITY))
        .map(|(ids, cache)| start(ids, cache))
        .collect::<Vec<_>>();
    for _ in 0..8 {
        let mut rows = states.iter_mut().collect::<Vec<_>>();
        let steps = model.decode_step_batch(&mut rows).unwrap();
        assert!(steps
            .iter()
            .all(|step| step.input_tokens_committed == 1 && !step.finished));
    }
    for (state, alone) in states.iter().zip(&alone) {
        assert_eq!(state.generated_ids_for_test(), alone.as_slice());
    }
    // A row that has not sampled its prompt's logits yet is not decodable.
    let mut fresh = model
        .start_decode_managed(&prompts[0], 4, &config, cache(&model))
        .unwrap();
    assert!(model.decode_step_batch(&mut [&mut fresh]).is_err());
}

#[test]
fn a_reply_stops_at_its_token_cap_with_the_whole_text() {
    let (_dir, model) = load();
    let model = model.without_turn_end_for_test();
    let ids = prompt(&model, &user("Count."));
    let mut state = model
        .start_decode_managed(&ids, 5, &ChatGenerationConfig::default(), cache(&model))
        .unwrap();
    let mut text = String::new();
    let mut last = None;
    for _ in 0..5 {
        let step = model.decode_step(&mut state).unwrap();
        text.push_str(&step.delta);
        last = Some(step);
    }
    let last = last.unwrap();
    assert!(last.finished);
    assert_eq!(last.tokens_generated, 5);
    assert_eq!(last.text, text.trim());
    // A finished state stays finished.
    assert!(model.decode_step(&mut state).unwrap().finished);
}

#[test]
fn a_suspended_session_replays_to_the_same_reply() {
    let (_dir, model) = load();
    let model = model.without_turn_end_for_test();
    let config = ChatGenerationConfig::default();
    let audio = [test_audio(WINDOW_SAMPLES + 900, 3)];
    let prepared = prepared(&model, &clip_message("What was said?", 1), &audio);
    let ids = prepared.prompt_ids().to_vec();
    let start = || {
        model
            .start_prepared_decode_managed(&prepared, 12, &config, cache(&model))
            .unwrap()
    };
    let straight = decode(&model, &mut start(), 10);

    let mut state = start();
    decode(&model, &mut state, 4);
    let saved = state.replay_checkpoint().unwrap();
    assert_eq!(saved.replay_tokens(), ids.len() + 3);
    drop(state);
    let mut resumed = model.begin_replay_managed(&saved, cache(&model)).unwrap();
    assert_eq!(resumed.replay_tokens(), Some(ids.len() + 3));
    // Decoding waits for the replay.
    assert!(model.decode_step(&mut resumed).is_err());
    // The journal's second span crosses from the prompt (and its audio)
    // into the generated tokens.
    let cut = ids.len() - 5;
    assert!(!model.continue_replay(&mut resumed, &ids, 0, cut).unwrap());
    assert!(model
        .continue_replay(&mut resumed, &ids, cut, ids.len() + 3)
        .unwrap());
    assert_eq!(resumed.replay_tokens(), None);
    assert_eq!(decode(&model, &mut resumed, 10), straight);

    // A state that has not sampled yet has nothing to suspend on.
    assert!(start().replay_checkpoint().is_err());
}

#[test]
fn a_quantum_rolls_back_to_its_checkpoint() {
    let (_dir, model) = load();
    let model = model.without_turn_end_for_test();
    let ids = prompt(&model, &user("Tell me a story."));
    let mut state = model
        .start_decode_managed(&ids, 8, &ChatGenerationConfig::default(), cache(&model))
        .unwrap();
    decode(&model, &mut state, 2);
    let before = state.generated_ids_for_test().to_vec();
    let (full, windowed) = state.cache_views_for_test();
    let checkpoint = state.begin_managed_quantum(full, Some(windowed)).unwrap();
    model.decode_step(&mut state).unwrap();
    assert_eq!(state.generated_ids_for_test().len(), 3);
    state.rollback_managed_quantum(checkpoint);
    assert_eq!(state.generated_ids_for_test(), before.as_slice());
    // A reservation without the sliding-window cache is refused.
    let (full, _) = state.cache_views_for_test();
    assert!(state.begin_managed_quantum(full, None).is_err());
}

#[test]
fn audio_takes_its_slots_and_changes_the_answer() {
    let (_dir, model) = load();
    let config = ChatGenerationConfig::default();
    let first = test_audio(2 * WINDOW_SAMPLES + 700, 1);
    let second = test_audio(WINDOW_SAMPLES, 2);
    let messages = clip_message("Compare the two recordings.", 2);
    let prompt = prepared(&model, &messages, &[first.clone(), second.clone()]);
    let clips = [
        model.prepare_clip(&first).unwrap(),
        model.prepare_clip(&second).unwrap(),
    ];
    let tokens = clips.iter().map(|clip| clip.tokens()).sum::<usize>();
    assert_eq!(prompt.audio_tokens(), tokens);
    let slots = prompt
        .prompt_ids()
        .iter()
        .copied()
        .filter(|id| *id as usize >= VOCAB)
        .collect::<Vec<_>>();
    let expected = clips
        .iter()
        .flat_map(|clip| slot_ids(&clip.digest, clip.tokens(), VOCAB).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(slots, expected);
    assert!(slots.iter().all(|id| *id < 1 << 31));

    // Spans may cut anywhere, inside a clip too.
    let ids = prompt.prompt_ids();
    let whole = model
        .start_prepared_decode_managed(&prompt, 4, &config, cache(&model))
        .unwrap();
    let first_slot = ids.iter().position(|id| *id as usize >= VOCAB).unwrap();
    let mut spans = model
        .begin_prepared_prefill_managed(&prompt, 4, &config, cache(&model))
        .unwrap();
    let cuts = [
        0,
        first_slot + 1,
        first_slot + 2,
        first_slot + tokens - 1,
        ids.len(),
    ];
    for pair in cuts.windows(2) {
        model
            .continue_resumable_prefill(&mut spans, ids, pair[0], pair[1])
            .unwrap();
    }
    assert!(max_difference(&logits(&whole), &logits(&spans)) < 1e-4);

    // The same conversation over other audio has other slot ids, and the
    // model answers from other embeddings.
    let other = prepared(&model, &messages, &[second.clone(), first.clone()]);
    assert_eq!(other.prompt_ids().len(), ids.len());
    assert_ne!(other.prompt_ids()[first_slot], ids[first_slot]);
    let swapped = model
        .start_prepared_decode_managed(&other, 4, &config, cache(&model))
        .unwrap();
    assert!(max_difference(&logits(&whole), &logits(&swapped)) > 1e-4);
    // The same audio gives the same prompt.
    let again = prepared(&model, &messages, &[first, second]);
    assert_eq!(again.prompt_ids(), ids);
}

#[test]
fn audio_is_refused_where_it_does_not_fit() {
    let (_dir, model) = load();
    let config = ChatGenerationConfig::default();
    let audio = test_audio(WINDOW_SAMPLES, 5);
    let clip = model.prepare_clip(&audio).unwrap();
    // One clip for two places, and two clips for one.
    assert!(model
        .prepare_prompt_with_clips(
            &clip_message("Hm?", 2),
            &config,
            std::slice::from_ref(&clip)
        )
        .is_err());
    assert!(model
        .prepare_prompt_with_clips(
            &clip_message("Hm?", 1),
            &config,
            &[clip.clone(), clip.clone()]
        )
        .is_err());
    assert!(model
        .prepare_prompt_with_clips(&clip_message("Hm?", 1), &config, &[])
        .is_err());
    // A prompt with slots is not started without its audio.
    let prompt = prepared(&model, &clip_message("Hm?", 1), &[audio]);
    assert!(model
        .begin_resumable_prefill_managed(prompt.prompt_ids(), 4, &config, cache(&model))
        .is_err());
    // Requests with media are prepared with their media.
    let mut with_media = ChatGenerationConfig::default();
    with_media.request.media_inputs = vec![ChatMediaInput {
        kind: ChatMediaKind::Audio,
        source: "data:audio/wav;base64,AAAA".to_string(),
    }];
    assert!(model
        .prompt_token_ids(&clip_message("Hm?", 1), &with_media)
        .is_err());
    // Without media, the placeholder is text like any other.
    let text = model
        .prompt_token_ids(&clip_message("Hm?", 1), &config)
        .unwrap();
    assert!(text.iter().all(|id| (*id as usize) < VOCAB));
}

#[test]
fn media_limits_are_enforced_before_anything_is_fetched() {
    let audio = |source: &str| ChatMediaInput {
        kind: ChatMediaKind::Audio,
        source: source.to_string(),
    };
    assert_eq!(media_resource_estimate(&[]).unwrap().host_bytes, 0);
    assert_eq!(
        media_resource_estimate(&[]).unwrap().backend_tensor_bytes,
        0
    );
    let one = media_resource_estimate(&[audio("data:audio/wav;base64,AAAAAAAA")]).unwrap();
    assert!(one.host_bytes > 0 && one.backend_tensor_bytes > 0);
    let remote = media_resource_estimate(&[audio("https://example.com/a.wav")]).unwrap();
    assert!(remote.host_bytes > one.host_bytes);
    let many = vec![audio("https://example.com/a.wav"); MAX_CLIPS + 1];
    assert!(media_resource_estimate(&many).is_err());
    assert!(media_resource_estimate(&many[..MAX_CLIPS]).is_ok());
    assert!(media_resource_estimate(&[audio(" ")]).is_err());
    assert!(media_resource_estimate(&[ChatMediaInput {
        kind: ChatMediaKind::Image,
        source: "https://example.com/a.png".to_string(),
    }])
    .is_err());
}

#[test]
fn the_reply_starts_where_the_prompt_leaves_the_turn() {
    let (_dir, model) = load();
    let tool = json!({"type": "function", "function": {
        "name": "weather",
        "description": "Weather of a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }});
    let plain = ChatGenerationConfig::default();
    let mut thinking = ChatGenerationConfig::default();
    thinking.request.enable_thinking = Some(true);
    let mut tools = thinking.clone();
    tools.request.tools = vec![tool.clone()];
    let mut named = ChatGenerationConfig::default();
    named.request.tools = vec![tool.clone()];
    named.request.response_prefix =
        "<tool_call>\n{\"name\": \"weather\", \"arguments\": ".to_string();
    let mut any = named.clone();
    any.request.response_prefix = "<tool_call>\n{\"name\": \"".to_string();
    let json_object = ChatGenerationConfig {
        constrain_json_object: true,
        ..Default::default()
    };

    let asked = user("What is the weather in Harare?");
    let answered = vec![
        message(ChatRole::User, "What is the weather in Harare?"),
        message(
            ChatRole::Assistant,
            "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Harare\"}}\n</tool_call>",
        ),
        message(ChatRole::Tool, "{\"celsius\": 27}"),
    ];
    for (messages, config) in [
        (&asked, &plain),
        (&asked, &thinking),
        (&asked, &tools),
        (&answered, &tools),
        (&asked, &named),
        (&asked, &any),
        (&asked, &json_object),
    ] {
        let (prompt, opening) =
            render_prompt(messages, &config.request, json_reply(config), false).unwrap();
        let ids = prompt.encode(model.tokenizer_for_test(), &[]).unwrap();
        assert_eq!(
            model.reply_opening_for_test(&ids, config),
            opening,
            "{}",
            prompt.rendered()
        );
        // The prompt the model serves is that rendering.
        assert_eq!(model.prompt_token_ids(messages, config).unwrap(), ids);
    }
}

#[test]
fn a_json_reply_is_held_to_an_object() {
    let (_dir, model) = load();
    let config = ChatGenerationConfig {
        constrain_json_object: true,
        ..Default::default()
    };
    let ids = model
        .prompt_token_ids(&user("Give me a JSON object."), &config)
        .unwrap();
    let mut state = model
        .start_decode_managed(&ids, 24, &config, cache(&model))
        .unwrap();
    let mut text = String::new();
    while !state.finished_for_test() {
        text.push_str(&model.decode_step(&mut state).unwrap().delta);
    }
    // One JSON value and nothing else: no control token passes as text.
    // Random weights can write a value longer than the budget.
    let ids = state.generated_ids_for_test();
    let written = &ids[..ids.len() - 1];
    assert!(
        written
            .iter()
            .all(|id| !model.tokenizer_for_test().skips_special_token(*id)),
        "{text:?}"
    );
    // The value is an object, and the turn cannot end before it is whole.
    assert!(text.trim_start().starts_with('{'), "{text:?}");
    if let Err(error) = serde_json::from_str::<serde_json::Value>(&text) {
        assert!(error.is_eof(), "{text:?}: {error}");
        assert_eq!(state.generated_ids_for_test().len(), 24);
    }
}

#[test]
fn the_next_turn_shares_the_prompt_up_to_the_models_turn() {
    let (_dir, model) = load();
    let first = user("What is the capital of Zimbabwe?");
    let ids = prompt(&model, &first);
    let boundary = model.history_boundary(&ids).unwrap();
    let mut next = first.clone();
    next.push(message(ChatRole::Assistant, "Harare."));
    next.push(message(ChatRole::User, "And of Zambia?"));
    let next_ids = prompt(&model, &next);
    assert_eq!(&next_ids[..boundary], &ids[..boundary]);
    assert!(boundary > 0 && boundary < ids.len());
    assert!(model.history_boundary(&next_ids).unwrap() > boundary);
    assert_eq!(model.history_boundary(&[]), None);
}

#[test]
fn bad_requests_are_refused_at_the_start() {
    let (_dir, model) = load();
    let ids = prompt(&model, &user("Hi"));
    let config = ChatGenerationConfig::default();
    // An empty prompt.
    assert!(model
        .begin_resumable_prefill_managed(&[], 4, &config, cache(&model))
        .is_err());
    // Sampling settings outside their ranges.
    let bad = ChatGenerationConfig {
        repetition_penalty: 0.5,
        ..Default::default()
    };
    assert!(model
        .begin_resumable_prefill_managed(&ids, 4, &bad, cache(&model))
        .is_err());
    // A stop id outside the vocabulary.
    let bad = ChatGenerationConfig {
        stop_token_ids: vec![VOCAB as u32],
        ..Default::default()
    };
    assert!(model
        .begin_resumable_prefill_managed(&ids, 4, &bad, cache(&model))
        .is_err());
    // A prompt that leaves no room for a reply.
    let long = vec![ids[1]; MAX_CONTEXT_TOKENS];
    assert!(model
        .begin_resumable_prefill_managed(&long, 4, &config, cache(&model))
        .is_err());
    // A configured stop ends the reply without being shown.
    let model = model.without_turn_end_for_test();
    let mut probe = model
        .start_decode_managed(&ids, 4, &config, cache(&model))
        .unwrap();
    model.decode_step(&mut probe).unwrap();
    let first = probe.generated_ids_for_test()[0];
    let stopping = ChatGenerationConfig {
        stop_token_ids: vec![first],
        ..Default::default()
    };
    let mut state = model
        .start_decode_managed(&ids, 4, &stopping, cache(&model))
        .unwrap();
    let step = model.decode_step(&mut state).unwrap();
    assert!(step.finished && step.delta.is_empty() && step.tokens_generated == 0);
}

#[test]
fn the_contract_has_the_two_cache_domains() {
    use crate::kv::{InferenceStateCapability, InferenceStateContractProvider};
    let (_dir, mut model) = load();
    for sharing in [false, true] {
        model.set_prefix_caching(sharing);
        assert_eq!(model.prefix_caching(), sharing);
        let InferenceStateCapability::Managed(contract) = model.inference_state_contract().unwrap()
        else {
            panic!("the model serves on managed state");
        };
        assert_eq!(contract.domains.len(), 2);
    }
    let diagnostics = model.runtime_diagnostics();
    assert_eq!(diagnostics["family"], "sov_omni_chat");
    assert_eq!(diagnostics["max_context_tokens"], MAX_CONTEXT_TOKENS);
}
