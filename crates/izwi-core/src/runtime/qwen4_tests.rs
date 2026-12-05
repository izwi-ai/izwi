//! Qwen4 through the runtime on the synthetic checkpoint
//! (`qwen4::synthetic`): download check, load admission from the census,
//! state allocation (paged keys, values and index keys plus recurrent and
//! convolution tensors), chat requests alone and concurrently, prefills in
//! spans, and prefix sharing across a conversation's turns.

use super::*;
use crate::config::EngineConfig;
use crate::model::ModelVariant;
use crate::models::architectures::qwen4::synthetic::write_checkpoint;
use crate::models::shared::chat::{ChatMessage, ChatRole};

const VARIANT: ModelVariant = ModelVariant::Qwen4Moe35BA3BFp8;
/// The synthetic model writes random tokens until a turn-ending one or its
/// budget.
const MAX_TOKENS: usize = 12;

struct ModelsDir(std::path::PathBuf);

impl Drop for ModelsDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn models_dir(tag: &str) -> ModelsDir {
    let root =
        std::env::temp_dir().join(format!("izwi-qwen4-runtime-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let model = root.join(VARIANT.dir_name());
    std::fs::create_dir_all(&model).unwrap();
    write_checkpoint(&model);
    ModelsDir(root)
}

fn config(models: &ModelsDir, rows: usize, prefix_sharing: bool) -> EngineConfig {
    EngineConfig {
        models_dir: models.0.clone(),
        backend: crate::backends::BackendPreference::Cpu,
        max_batch_size: crate::config::BatchSizePreference::Fixed(
            std::num::NonZeroUsize::new(rows).unwrap(),
        ),
        enable_prefix_caching: prefix_sharing,
        managed_prefix_cache_salt: prefix_sharing.then(|| "qwen4-test".into()),
        ..Default::default()
    }
}

async fn runtime_with(models: &ModelsDir, rows: usize, prefix_sharing: bool) -> RuntimeService {
    let runtime = RuntimeService::new(config(models, rows, prefix_sharing)).expect("runtime");
    Box::pin(runtime.load_model(VARIANT))
        .await
        .expect("load the synthetic checkpoint");
    runtime
}

fn user(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: ChatRole::User,
        content: text.to_string(),
    }]
}

async fn conversation(
    runtime: &RuntimeService,
    messages: Vec<ChatMessage>,
) -> crate::error::Result<ChatGeneration> {
    // Greedy, so a reply can be compared with its repeat.
    let params = crate::engine::GenerationParams {
        temperature: 0.0,
        max_tokens: MAX_TOKENS,
        ..Default::default()
    };
    Box::pin(runtime.chat_generate_with_generation_params(VARIANT, messages, params)).await
}

async fn chat(runtime: &RuntimeService, text: &str) -> crate::error::Result<ChatGeneration> {
    conversation(runtime, user(text)).await
}

async fn synthetic_chats_run_alone_and_concurrently_alike_body() {
    let models = models_dir("rows");
    let runtime = runtime_with(&models, 3, false).await;
    let diagnostics = runtime
        .loaded_model_diagnostics()
        .await
        .into_iter()
        .find_map(|loaded| loaded.family_diagnostics)
        .expect("the model's diagnostics");
    assert_eq!(diagnostics["family"], "qwen4_chat");
    assert_eq!(diagnostics["layers"], 8);

    let prompts = [
        "Hello there",
        "What is two plus two?",
        "Name a colour, please.",
    ];
    let mut solo = Vec::new();
    for prompt in prompts {
        let generation = chat(&runtime, prompt).await.expect("chat");
        // The prompt is the effort turn and the user turn.
        assert!(generation.prompt_tokens > prompt.len());
        assert!(generation.tokens_generated <= MAX_TOKENS);
        solo.push((generation.text, generation.tokens_generated));
    }
    eprintln!("synthetic replies: {solo:?}");
    // The prompts lead to different replies, so the model reads its input.
    assert!(solo.iter().any(|reply| reply != &solo[0]));
    // Greedy decoding repeats exactly.
    let again = chat(&runtime, prompts[0]).await.expect("again");
    assert_eq!((again.text, again.tokens_generated), solo[0]);
    // Rows decoded together reply as they do alone.
    let concurrent =
        futures::future::join_all(prompts.iter().map(|prompt| chat(&runtime, prompt))).await;
    for (result, expected) in concurrent.into_iter().zip(&solo) {
        let generation = result.expect("concurrent chat");
        assert_eq!(&(generation.text, generation.tokens_generated), expected);
    }
    // A long prompt prefills in several spans, and replies as it does
    // beside other rows.
    let long = "word ".repeat(120);
    let alone = chat(&runtime, &long).await.expect("long prompt");
    assert!(alone.prompt_tokens > 600);
    let mixed =
        futures::future::join_all([chat(&runtime, &long), chat(&runtime, prompts[1])]).await;
    let [long_beside, short_beside] = <[_; 2]>::try_from(mixed).ok().unwrap();
    assert_eq!(long_beside.expect("long beside").text, alone.text);
    assert_eq!(short_beside.expect("short beside").text, solo[1].0);
    Box::pin(runtime.unload_model(VARIANT))
        .await
        .expect("unload");
    assert!(runtime.loaded_model_diagnostics().await.is_empty());
}

/// The counter of prompt tokens served from shared prefixes.
async fn prefix_hit_tokens(runtime: &RuntimeService) -> u64 {
    runtime
        .telemetry_prometheus()
        .await
        .lines()
        .find_map(|line| {
            line.strip_prefix("izwi_engine_kv_cache_prefix_hit_tokens_total ")
                .and_then(|value| value.trim().parse::<f64>().ok())
        })
        .unwrap_or(0.0) as u64
}

/// With prefix sharing, a conversation's next turn attaches the pages and
/// the state snapshot the previous turn committed, and replies exactly as
/// it does on a server that shares nothing.
async fn a_second_turn_attaches_the_first_turns_prefix_body() {
    // Long enough that the history spans several pages.
    let opening = "Tell me about rivers. ".repeat(40);
    let second = |reply: &str| {
        let mut messages = user(&opening);
        messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: reply.to_string(),
        });
        messages.extend(user("And lakes?"));
        messages
    };

    let plain_models = models_dir("prefix-off");
    let plain = runtime_with(&plain_models, 2, false).await;
    let plain_first = chat(&plain, &opening).await.expect("first turn");
    let plain_second = conversation(&plain, second(&plain_first.text))
        .await
        .expect("second turn");
    assert_eq!(prefix_hit_tokens(&plain).await, 0);

    let models = models_dir("prefix-on");
    let runtime = runtime_with(&models, 2, true).await;
    let shared_first = chat(&runtime, &opening).await.expect("first turn");
    assert_eq!(shared_first.text, plain_first.text);
    let before = prefix_hit_tokens(&runtime).await;
    let shared_second = conversation(&runtime, second(&shared_first.text))
        .await
        .expect("second turn");
    assert_eq!(shared_second.text, plain_second.text);
    assert_eq!(shared_second.prompt_tokens, plain_second.prompt_tokens);
    let attached = prefix_hit_tokens(&runtime).await - before;
    assert!(
        attached >= 256,
        "the second turn attached {attached} tokens of the first turn's prefix"
    );
    // The same first turn again attaches too, and replies the same.
    let again = chat(&runtime, &opening).await.expect("first turn again");
    assert_eq!(again.text, plain_first.text);
}

#[test]
fn a_second_turn_attaches_the_first_turns_prefix() {
    crate::block_on_large_stack(4, a_second_turn_attaches_the_first_turns_prefix_body);
}

#[test]
fn synthetic_chats_run_alone_and_concurrently_alike() {
    crate::block_on_large_stack(4, synthetic_chats_run_alone_and_concurrently_alike_body);
}
