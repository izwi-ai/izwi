//! SOV-Omni-1-Mini through the runtime on the synthetic checkpoint
//! (`sov_omni::synthetic`): the CUDA-only gate, load admission, the two
//! cache domains, chat requests alone and concurrently, and audio clips
//! from the request to the prompt's slots. The CPU runs the synthetic
//! checkpoint as the test reference; the published model loads on CUDA
//! only.

use super::*;
use crate::config::EngineConfig;
use crate::model::ModelVariant;
use crate::models::architectures::sov_omni::synthetic::{test_audio, write_checkpoint};
use crate::models::shared::chat::{
    ChatMediaInput, ChatMediaKind, ChatMessage, ChatRequestConfig, ChatRole, CHAT_AUDIO_PLACEHOLDER,
};

const VARIANT: ModelVariant = ModelVariant::SovOmni1Mini;
/// The synthetic model writes random tokens until a turn-ending one or its
/// budget.
const MAX_TOKENS: usize = 12;

struct ModelsDir(std::path::PathBuf);

impl Drop for ModelsDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn models_dir(tag: &str, with_checkpoint: bool) -> ModelsDir {
    let root = std::env::temp_dir().join(format!(
        "izwi-sov-omni-runtime-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    if with_checkpoint {
        write_checkpoint(&root.join(VARIANT.dir_name()));
    }
    ModelsDir(root)
}

fn runtime_without_model(models: &ModelsDir, rows: usize) -> RuntimeService {
    RuntimeService::new(EngineConfig {
        models_dir: models.0.clone(),
        backend: crate::backends::BackendPreference::Cpu,
        max_batch_size: crate::config::BatchSizePreference::Fixed(
            std::num::NonZeroUsize::new(rows).unwrap(),
        ),
        ..Default::default()
    })
    .expect("runtime")
}

async fn runtime_with(models: &ModelsDir, rows: usize) -> RuntimeService {
    let runtime = runtime_without_model(models, rows);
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

/// `seconds` of speech-like audio at 16 kHz as a WAV data URL.
fn clip(seconds: f32, seed: u64) -> String {
    use base64::Engine;
    let mut cursor = std::io::Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
    for sample in test_audio((seconds * 16_000.0) as usize, seed) {
        writer
            .write_sample((sample.clamp(-1.0, 1.0) * 32_767.0) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
    format!(
        "data:audio/wav;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(cursor.into_inner())
    )
}

fn audio(source: String) -> ChatMediaInput {
    ChatMediaInput {
        kind: ChatMediaKind::Audio,
        source,
    }
}

async fn chat_with(
    runtime: &RuntimeService,
    messages: Vec<ChatMessage>,
    media_inputs: Vec<ChatMediaInput>,
) -> crate::error::Result<ChatGeneration> {
    // Greedy, so a reply can be compared with its repeat.
    let params = crate::engine::GenerationParams {
        temperature: 0.0,
        max_tokens: MAX_TOKENS,
        ..Default::default()
    };
    Box::pin(
        runtime.chat_generate_with_generation_params_and_chat_config_and_correlation(
            VARIANT,
            messages,
            params,
            ChatRequestConfig {
                media_inputs,
                ..Default::default()
            },
            None,
        ),
    )
    .await
}

async fn chat(runtime: &RuntimeService, text: &str) -> crate::error::Result<ChatGeneration> {
    chat_with(runtime, user(text), Vec::new()).await
}

/// The published model on a CPU server: listed by the catalogue, and every
/// way to use it refused with the one message, before a download or a read.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_model_is_refused_on_a_backend_it_cannot_run_on() {
    let models = models_dir("gate", false);
    let runtime = runtime_without_model(&models, 1);
    assert!(ModelVariant::all().contains(&VARIANT));
    let expected = "SOV-Omni-1-Mini needs an NVIDIA GPU (CUDA); this server runs on the CPU";
    let error = runtime
        .ensure_model_runs_on_this_backend(VARIANT)
        .unwrap_err();
    assert_eq!(error.kind(), crate::error::ErrorKind::InvalidInput);
    assert!(error.to_string().contains(expected), "{error}");
    let error = runtime.load_model(VARIANT).await.unwrap_err();
    assert!(error.to_string().contains(expected), "{error}");
    let error = chat(&runtime, "Hello").await.unwrap_err();
    assert_eq!(error.kind(), crate::error::ErrorKind::InvalidInput);
    assert!(error.to_string().contains(expected), "{error}");
    assert!(runtime.loaded_model_diagnostics().await.is_empty());
}

async fn synthetic_chats_run_alone_and_concurrently_alike_body() {
    let models = models_dir("rows", true);
    let runtime = runtime_with(&models, 3).await;
    let diagnostics = runtime
        .loaded_model_diagnostics()
        .await
        .into_iter()
        .find_map(|loaded| loaded.family_diagnostics)
        .expect("the model's diagnostics");
    assert_eq!(diagnostics["family"], "sov_omni_chat");

    // Each prompt and its reply run past the synthetic decoder's 6-token
    // sliding window, so the windowed domain's pages turn over.
    let prompts = [
        "Hello there",
        "What is two plus two?",
        "Name a colour, please.",
    ];
    let mut solo = Vec::new();
    for prompt in prompts {
        let generation = chat(&runtime, prompt).await.expect("chat");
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
    let concurrent =
        futures::future::join_all(prompts.iter().map(|prompt| chat(&runtime, prompt))).await;
    for (result, expected) in concurrent.into_iter().zip(&solo) {
        let generation = result.expect("concurrent chat");
        assert_eq!(&(generation.text, generation.tokens_generated), expected);
    }
    // A long prompt prefills in several spans.
    let long = "word ".repeat(120);
    let generation = chat(&runtime, &long).await.expect("long prompt");
    assert!(generation.prompt_tokens > 600);
    // A conversation's next turn.
    let mut turns = user(prompts[0]);
    turns.push(ChatMessage {
        role: ChatRole::Assistant,
        content: "Hello.".to_string(),
    });
    turns.extend(user("And again?"));
    let first = chat_with(&runtime, turns.clone(), Vec::new())
        .await
        .expect("second turn");
    let repeat = chat_with(&runtime, turns, Vec::new())
        .await
        .expect("second turn again");
    assert_eq!(first.text, repeat.text);
    Box::pin(runtime.unload_model(VARIANT))
        .await
        .expect("unload");
    assert!(runtime.loaded_model_diagnostics().await.is_empty());
}

/// Clips reach the model through the runtime: fetched, decoded, cut into
/// windows, encoded, and prefilled in place of their slots.
async fn synthetic_chats_hear_their_clips_body() {
    let models = models_dir("audio", true);
    let runtime = runtime_with(&models, 3).await;
    let question = "What is said here?";
    let heard =
        |text: &str, clips: usize| user(&format!("{}{text}", CHAT_AUDIO_PLACEHOLDER.repeat(clips)));

    let plain = chat(&runtime, question).await.expect("text only");
    let one = chat_with(&runtime, heard(question, 1), vec![audio(clip(0.4, 1))])
        .await
        .expect("one clip");
    // The clip's embeddings are prompt tokens.
    assert!(one.prompt_tokens > plain.prompt_tokens);
    // The same clip again is the same prompt and the same reply.
    let again = chat_with(&runtime, heard(question, 1), vec![audio(clip(0.4, 1))])
        .await
        .expect("one clip again");
    assert_eq!(again.prompt_tokens, one.prompt_tokens);
    assert_eq!(again.text, one.text);
    // A longer clip is more windows, so more tokens.
    let long = chat_with(&runtime, heard(question, 1), vec![audio(clip(1.5, 2))])
        .await
        .expect("a longer clip");
    assert!(long.prompt_tokens > one.prompt_tokens);
    // Two clips in one turn, with text between them, alone and beside
    // other requests.
    let two = || {
        chat_with(
            &runtime,
            user(&format!(
                "{CHAT_AUDIO_PLACEHOLDER}And then:{CHAT_AUDIO_PLACEHOLDER}{question}"
            )),
            vec![audio(clip(0.4, 1)), audio(clip(0.6, 3))],
        )
    };
    let alone = two().await.expect("two clips");
    assert!(alone.prompt_tokens > one.prompt_tokens);
    let (beside, text, other) = futures::future::join3(
        two(),
        chat(&runtime, question),
        chat_with(&runtime, heard(question, 1), vec![audio(clip(0.4, 1))]),
    )
    .await;
    assert_eq!(beside.expect("two clips beside others").text, alone.text);
    assert_eq!(text.expect("text beside clips").text, plain.text);
    assert_eq!(other.expect("one clip beside others").text, one.text);

    // What does not fit is a bad request, and the server keeps serving.
    for (messages, media) in [
        // A clip the text does not place.
        (user(question), vec![audio(clip(0.4, 1))]),
        // A place without a clip.
        (heard(question, 2), vec![audio(clip(0.4, 1))]),
        // Not audio.
        (
            heard(question, 1),
            vec![ChatMediaInput {
                kind: ChatMediaKind::Image,
                source: "data:image/png;base64,AAAA".to_string(),
            }],
        ),
        // Not a sound file.
        (
            heard(question, 1),
            vec![audio("data:audio/wav;base64,AAAA".to_string())],
        ),
    ] {
        let error = chat_with(&runtime, messages, media).await.unwrap_err();
        assert_eq!(
            error.kind(),
            crate::error::ErrorKind::InvalidInput,
            "{error}"
        );
    }
    let after = chat(&runtime, question).await.expect("after bad requests");
    assert_eq!(after.text, plain.text);
    Box::pin(runtime.unload_model(VARIANT))
        .await
        .expect("unload");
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

/// With prefix sharing, a conversation's next turn attaches what the
/// previous turn committed (every page of the full domain, and of the
/// windowed one the window before the shared cursor) and replies exactly
/// as it does on a server that shares nothing.
async fn a_second_turn_attaches_the_first_turns_prefix_body() {
    // Long enough that the history spans many pages and many windows.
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

    let plain_models = models_dir("prefix-off", true);
    let plain = runtime_with(&plain_models, 2).await;
    let plain_first = chat(&plain, &opening).await.expect("first turn");
    let plain_second = chat_with(&plain, second(&plain_first.text), Vec::new())
        .await
        .expect("second turn");
    assert_eq!(prefix_hit_tokens(&plain).await, 0);

    let models = models_dir("prefix-on", true);
    let runtime = RuntimeService::new(EngineConfig {
        models_dir: models.0.clone(),
        backend: crate::backends::BackendPreference::Cpu,
        max_batch_size: crate::config::BatchSizePreference::Fixed(
            std::num::NonZeroUsize::new(2).unwrap(),
        ),
        enable_prefix_caching: true,
        managed_prefix_cache_salt: Some("sov-omni-test".into()),
        ..Default::default()
    })
    .expect("runtime");
    Box::pin(runtime.load_model(VARIANT))
        .await
        .expect("load with prefix sharing");
    let shared_first = chat(&runtime, &opening).await.expect("first turn");
    assert_eq!(shared_first.text, plain_first.text);
    let before = prefix_hit_tokens(&runtime).await;
    let shared_second = chat_with(&runtime, second(&shared_first.text), Vec::new())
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
    // A prompt that leaves the history part way attaches the shared start.
    let branch = format!("{}And seas?", "Tell me about rivers. ".repeat(20));
    let before = prefix_hit_tokens(&runtime).await;
    let shared_branch = chat(&runtime, &branch).await.expect("branch");
    let plain_branch = chat(&plain, &branch).await.expect("branch");
    assert_eq!(shared_branch.text, plain_branch.text);
    assert!(prefix_hit_tokens(&runtime).await > before);
}

/// A spoken turn shares like a written one: its audio slots' ids name the
/// clip, so the next turn attaches the turn with its audio, and another
/// clip in the same place attaches nothing past the text before it.
async fn a_spoken_turn_shares_its_prefix_body() {
    let lead = "Listen to this recording. ".repeat(12);
    let spoken = format!(
        "{lead}{CHAT_AUDIO_PLACEHOLDER}{}",
        "What was said? ".repeat(12)
    );
    let second = |reply: &str| {
        let mut messages = user(&spoken);
        messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: reply.to_string(),
        });
        messages.extend(user("And after that?"));
        messages
    };
    let heard = |seed: u64| vec![audio(clip(0.6, seed))];

    let plain_models = models_dir("spoken-off", true);
    let plain = runtime_with(&plain_models, 2).await;
    let plain_first = chat_with(&plain, user(&spoken), heard(1))
        .await
        .expect("first turn");
    let plain_second = chat_with(&plain, second(&plain_first.text), heard(1))
        .await
        .expect("second turn");
    let plain_other = chat_with(&plain, user(&spoken), heard(2))
        .await
        .expect("another clip");

    let models = models_dir("spoken-on", true);
    let runtime = RuntimeService::new(EngineConfig {
        models_dir: models.0.clone(),
        backend: crate::backends::BackendPreference::Cpu,
        max_batch_size: crate::config::BatchSizePreference::Fixed(
            std::num::NonZeroUsize::new(2).unwrap(),
        ),
        enable_prefix_caching: true,
        managed_prefix_cache_salt: Some("sov-omni-test".into()),
        ..Default::default()
    })
    .expect("runtime");
    Box::pin(runtime.load_model(VARIANT))
        .await
        .expect("load with prefix sharing");
    let first = chat_with(&runtime, user(&spoken), heard(1))
        .await
        .expect("first turn");
    assert_eq!(first.text, plain_first.text);
    let lead_tokens = chat(&runtime, &lead).await.expect("lead").prompt_tokens as u64;
    let before = prefix_hit_tokens(&runtime).await;
    let next = chat_with(&runtime, second(&first.text), heard(1))
        .await
        .expect("second turn");
    assert_eq!(next.text, plain_second.text);
    let attached = prefix_hit_tokens(&runtime).await - before;
    assert!(
        attached > lead_tokens,
        "the second turn attached {attached} tokens, past the clip that begins near {lead_tokens}"
    );
    // Another clip after the same words: only the words before it attach.
    let before = prefix_hit_tokens(&runtime).await;
    let other = chat_with(&runtime, user(&spoken), heard(2))
        .await
        .expect("another clip");
    assert_eq!(other.text, plain_other.text);
    let attached = prefix_hit_tokens(&runtime).await - before;
    assert!(
        attached <= lead_tokens,
        "another clip attached {attached} tokens of a prompt that shares about {lead_tokens}"
    );
}

#[test]
fn a_spoken_turn_shares_its_prefix() {
    crate::block_on_large_stack(4, a_spoken_turn_shares_its_prefix_body);
}

#[test]
fn a_second_turn_attaches_the_first_turns_prefix() {
    crate::block_on_large_stack(4, a_second_turn_attaches_the_first_turns_prefix_body);
}

#[test]
fn synthetic_chats_hear_their_clips() {
    crate::block_on_large_stack(4, synthetic_chats_hear_their_clips_body);
}

#[test]
fn synthetic_chats_run_alone_and_concurrently_alike() {
    crate::block_on_large_stack(4, synthetic_chats_run_alone_and_concurrently_alike_body);
}
