//! Qwen4 through the runtime on the synthetic checkpoint
//! (`qwen4::synthetic`): download check, load admission from the census,
//! state allocation (paged keys, values and index keys plus recurrent and
//! convolution tensors), chat requests alone and concurrently, prefills in
//! spans, prefix sharing across a conversation's turns, and images.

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

fn config(
    models: &ModelsDir,
    rows: usize,
    prefix_sharing: bool,
    backend: crate::backends::BackendPreference,
) -> EngineConfig {
    EngineConfig {
        models_dir: models.0.clone(),
        backend,
        max_batch_size: crate::config::BatchSizePreference::Fixed(
            std::num::NonZeroUsize::new(rows).unwrap(),
        ),
        enable_prefix_caching: prefix_sharing,
        managed_prefix_cache_salt: prefix_sharing.then(|| "qwen4-test".into()),
        ..Default::default()
    }
}

async fn runtime_with(models: &ModelsDir, rows: usize, prefix_sharing: bool) -> RuntimeService {
    runtime_on(
        models,
        rows,
        prefix_sharing,
        crate::backends::BackendPreference::Cpu,
    )
    .await
}

async fn runtime_on(
    models: &ModelsDir,
    rows: usize,
    prefix_sharing: bool,
    backend: crate::backends::BackendPreference,
) -> RuntimeService {
    let runtime =
        RuntimeService::new(config(models, rows, prefix_sharing, backend)).expect("runtime");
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
    second_turn_attaches_on(crate::backends::BackendPreference::Cpu, "cpu").await;
}

async fn second_turn_attaches_on(backend: crate::backends::BackendPreference, tag: &str) {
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

    let plain_models = models_dir(&format!("prefix-off-{tag}"));
    let plain = runtime_on(&plain_models, 2, false, backend).await;
    let plain_first = chat(&plain, &opening).await.expect("first turn");
    let plain_second = conversation(&plain, second(&plain_first.text))
        .await
        .expect("second turn");
    assert_eq!(prefix_hit_tokens(&plain).await, 0);

    let models = models_dir(&format!("prefix-on-{tag}"));
    let runtime = runtime_on(&models, 2, true, backend).await;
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

/// `width` x `height` pixels as a PNG data URL, as a client sends an image.
fn png_data_url(width: u32, height: u32, seed: u8) -> String {
    use base64::Engine;
    let image = image::RgbaImage::from_fn(width, height, |x, y| {
        let value = (x * 37 + y * 101) as u8 ^ seed;
        image::Rgba([
            value,
            value.wrapping_mul(3),
            value.wrapping_add(90),
            if (x + y) % 2 == 0 { 255 } else { 128 },
        ])
    });
    let mut bytes = Vec::new();
    image::DynamicImage::ImageRgba8(image)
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

async fn chat_with_images(
    runtime: &RuntimeService,
    text: &str,
    images: &[String],
) -> crate::error::Result<ChatGeneration> {
    let params = crate::engine::GenerationParams {
        temperature: 0.0,
        max_tokens: MAX_TOKENS,
        ..Default::default()
    };
    let chat_config = crate::models::shared::chat::ChatRequestConfig {
        media_inputs: images
            .iter()
            .map(|source| crate::models::shared::chat::ChatMediaInput {
                kind: crate::models::shared::chat::ChatMediaKind::Image,
                source: source.clone(),
            })
            .collect(),
        ..Default::default()
    };
    Box::pin(
        runtime.chat_generate_with_generation_params_and_chat_config_and_correlation(
            VARIANT,
            user(text),
            params,
            chat_config,
            None,
        ),
    )
    .await
}

/// Images reach the model through the runtime: fetched, decoded, encoded by
/// the tower (loaded on the first image) and prefilled in place of their
/// pads. A prompt with images shares no prefix, even with sharing on.
async fn synthetic_chats_see_their_images_body() {
    use crate::models::shared::chat::CHAT_IMAGE_PLACEHOLDER as IMAGE;
    let models = models_dir("images");
    let runtime = runtime_with(&models, 2, true).await;
    // 30 x 20 pixels grow to the processor's 65,536-pixel floor: 320 x 224,
    // ten by seven tokens.
    let first = png_data_url(30, 20, 0);
    let second = png_data_url(30, 20, 0x5a);
    let ask = format!("What is in {IMAGE}?");
    let plain = chat(&runtime, "What is in ?").await.expect("text chat");
    let hits = prefix_hit_tokens(&runtime).await;
    let seen = chat_with_images(&runtime, &ask, std::slice::from_ref(&first))
        .await
        .expect("image chat");
    // The vision start and end tokens and 70 pads.
    assert_eq!(seen.prompt_tokens, plain.prompt_tokens + 72);
    let again = chat_with_images(&runtime, &ask, std::slice::from_ref(&first))
        .await
        .expect("image chat again");
    assert_eq!(again.text, seen.text);
    assert_eq!(prefix_hit_tokens(&runtime).await, hits);
    // Another image under the same tokens is another reply: the pixels are
    // read, not only counted.
    let other = chat_with_images(&runtime, &ask, std::slice::from_ref(&second))
        .await
        .expect("second image");
    assert_eq!(other.prompt_tokens, seen.prompt_tokens);
    assert_ne!(other.text, seen.text);
    // Two requests with images at once reply as they do alone.
    let both = futures::future::join_all([
        chat_with_images(&runtime, &ask, std::slice::from_ref(&first)),
        chat_with_images(&runtime, &ask, std::slice::from_ref(&second)),
    ])
    .await;
    assert_eq!(both[0].as_ref().expect("concurrent").text, seen.text);
    assert_eq!(both[1].as_ref().expect("concurrent").text, other.text);
    // Two images in one message.
    let two = format!("Compare {IMAGE} and {IMAGE}.");
    let compared = chat_with_images(&runtime, &two, &[first.clone(), second.clone()])
        .await
        .expect("two images");
    assert!(compared.prompt_tokens > seen.prompt_tokens + 70);
    // Images and placeholders that do not pair off, and bytes that are not
    // an image, fail the request and leave the model serving.
    assert!(
        chat_with_images(&runtime, &two, std::slice::from_ref(&first))
            .await
            .is_err()
    );
    let broken = "data:image/png;base64,AAAA".to_string();
    assert!(chat_with_images(&runtime, &ask, &[broken]).await.is_err());
    let after = chat_with_images(&runtime, &ask, std::slice::from_ref(&first))
        .await
        .expect("after failures");
    assert_eq!(after.text, seen.text);
    assert_eq!(prefix_hit_tokens(&runtime).await, hits);
    Box::pin(runtime.unload_model(VARIANT))
        .await
        .expect("unload");
}

#[test]
fn synthetic_chats_see_their_images() {
    crate::block_on_large_stack(4, synthetic_chats_see_their_images_body);
}

#[test]
fn a_second_turn_attaches_the_first_turns_prefix() {
    crate::block_on_large_stack(4, a_second_turn_attaches_the_first_turns_prefix_body);
}

/// The device trunk's leg: the attached pages and state snapshot live on the
/// GPU (F16 keys and values on Metal).
#[cfg(feature = "metal")]
#[allow(clippy::await_holding_lock)]
async fn a_second_turn_attaches_on_metal_body() {
    // Held by the thread that builds the runtimes.
    let Some(_metal) = crate::backends::metal_test_device_or_skip(
        "a_second_turn_attaches_the_first_turns_prefix_on_metal",
    ) else {
        return;
    };
    second_turn_attaches_on(crate::backends::BackendPreference::Metal, "metal").await;
}

#[cfg(feature = "metal")]
#[test]
fn a_second_turn_attaches_the_first_turns_prefix_on_metal() {
    crate::block_on_large_stack(4, a_second_turn_attaches_on_metal_body);
}

#[cfg(feature = "cuda")]
#[test]
fn a_second_turn_attaches_the_first_turns_prefix_on_cuda() {
    if crate::kernels::cuda::cuda_test_device().is_none() {
        return;
    }
    crate::block_on_large_stack(4, || {
        second_turn_attaches_on(crate::backends::BackendPreference::Cuda, "cuda")
    });
}

#[test]
fn synthetic_chats_run_alone_and_concurrently_alike() {
    crate::block_on_large_stack(4, synthetic_chats_run_alone_and_concurrently_alike_body);
}
