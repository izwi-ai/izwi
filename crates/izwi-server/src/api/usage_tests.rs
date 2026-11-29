//! What inference routes report to the quota hook, end to end on the Fish
//! Audio Drama 3 synthetic checkpoint: each route commits exactly once, when
//! its work is done, for the caller that asked, with the usage keys; a slow
//! commit hook never holds a response up; a request a gateway relays is
//! committed here, for the principal the gateway signed.

use std::time::{Duration, Instant};

use axum::http::StatusCode;
use izwi_core::runtime_models::architectures::fish_drama3::test_support::write_lifecycle_synthetic_model;
use izwi_core::ModelVariant;
use izwi_hooks::recording::RecordingHooks;
use izwi_hooks::{QuotaUsage, ResourceKind};
use serde_json::{json, Value};

use crate::api::openai::files::tests::{bytes, TestServer};

const SPEECH: &str = "/v1/audio/speech";
const INPUT: &str = "hello world.";

fn body(seed: u64) -> Value {
    json!({
        "model": "FishAudio-Drama-3",
        "input": INPUT,
        "voice": "alloy",
        "temperature": 2.0,
        "max_tokens": 160,
        "seed": seed,
    })
}

fn fish_models(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let root = std::env::temp_dir().join(format!("izwi-usage-{tag}-{}", uuid::Uuid::new_v4()));
    let models_dir = root.join("models");
    write_lifecycle_synthetic_model(
        &models_dir.join(ModelVariant::FishAudioDrama3.dir_name()),
        5,
    );
    (root, models_dir)
}

/// A seed whose audio ends on its own (the synthetic model's random weights
/// run into the frame budget for some), spoken once for `tenant`; the
/// recorder holds only that request's calls.
async fn spoken_seed(server: &TestServer, recorder: &RecordingHooks, tenant: &str) -> u64 {
    for seed in 0..24 {
        recorder.clear();
        let response = server.post_json(SPEECH, tenant, body(seed)).await;
        let ok = response.status() == StatusCode::OK;
        let _ = bytes(response).await;
        if ok {
            return seed;
        }
    }
    panic!("no seed's audio ends on eos");
}

/// Every commit, once the first has arrived and a moment has passed for
/// any other.
async fn settled(recorder: &RecordingHooks) -> Vec<QuotaUsage> {
    recorder.quota_usage_where(|_| true).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    recorder.quota_usages()
}

fn seconds(usage: &QuotaUsage, key: &str) -> f64 {
    usage.metadata[key].parse().expect("seconds")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn speech_commits_once_when_its_body_ends_for_its_caller() {
    let _load = crate::api::fish_drama3_speech_tests::LOADS.lock().await;
    let recorder = RecordingHooks::new();
    let (root, models_dir) = fish_models("speech");
    let server = TestServer::recorded(root, models_dir, &recorder);
    spoken_seed(&server, &recorder, "a").await;

    let usages = settled(&recorder).await;
    assert_eq!(usages.len(), 1, "{usages:#?}");
    let usage = &usages[0];
    let principal = usage.principal.as_ref().expect("a principal");
    assert_eq!(principal.id, "a-user");
    assert_eq!(principal.tenant_id.as_deref(), Some("a"));
    assert_eq!(usage.resource.kind, ResourceKind::InferenceRequest);
    assert_eq!(
        usage.resource.model_id.as_deref(),
        Some("FishAudio-Drama-3")
    );
    assert_eq!(usage.resource.tenant_id.as_deref(), Some("a"));
    assert_eq!(usage.metadata["route_class"], "speech");
    assert_eq!(usage.metadata["model"], "FishAudio-Drama-3");
    assert_eq!(
        usage.metadata["characters"],
        INPUT.chars().count().to_string()
    );
    assert_eq!(usage.metadata["outcome"], "completed");
    assert_eq!(usage.metadata["units_kind"], "tokens");
    assert!(seconds(usage, "audio_output_seconds") > 0.0);
    assert!(usage.output_units > 0);
    assert!(!usage.metadata["correlation_id"].is_empty());

    let observed = recorder
        .observation_where(|event| event.name == "http_request")
        .await;
    assert_eq!(observed.attributes["route_class"], "speech");
    assert_eq!(
        observed.attributes["output_units"],
        usage.output_units.to_string()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_streamed_speech_commits_once_when_its_stream_ends() {
    let _load = crate::api::fish_drama3_speech_tests::LOADS.lock().await;
    let recorder = RecordingHooks::new();
    let (root, models_dir) = fish_models("speech-stream");
    let server = TestServer::recorded(root, models_dir, &recorder);
    let seed = spoken_seed(&server, &recorder, "a").await;

    recorder.clear();
    let mut streamed = body(seed);
    streamed["stream"] = json!(true);
    let response = server.post_json(SPEECH, "a", streamed).await;
    assert_eq!(response.status(), StatusCode::OK);
    let _ = bytes(response).await;
    let usages = settled(&recorder).await;
    assert_eq!(usages.len(), 1, "{usages:#?}");
    assert_eq!(usages[0].metadata["route_class"], "speech");
    assert_eq!(usages[0].metadata["outcome"], "completed");
    assert!(seconds(&usages[0], "audio_output_seconds") > 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_speech_batch_is_one_commit_of_its_items() {
    let _load = crate::api::fish_drama3_speech_tests::LOADS.lock().await;
    let recorder = RecordingHooks::new();
    let (root, models_dir) = fish_models("speech-batch");
    let server = TestServer::recorded(root, models_dir, &recorder);
    let seed = spoken_seed(&server, &recorder, "a").await;

    recorder.clear();
    let response = server
        .post_json(
            "/v1/audio/speech/batch",
            "a",
            json!({
                "model": "FishAudio-Drama-3",
                "voice": "alloy",
                "temperature": 2.0,
                "max_tokens": 160,
                "items": [
                    {"input": INPUT, "seed": seed},
                    {"input": INPUT, "seed": seed},
                ],
            }),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let answer: Value = serde_json::from_slice(&bytes(response).await).unwrap();
    assert_eq!(answer["succeeded"], 2, "{answer}");
    let usages = settled(&recorder).await;
    assert_eq!(usages.len(), 1, "{usages:#?}");
    let usage = &usages[0];
    assert_eq!(usage.metadata["route_class"], "speech_batch");
    assert_eq!(
        usage.metadata["characters"],
        (2 * INPUT.chars().count()).to_string()
    );
    let item_seconds: f64 = answer["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["audio_duration_secs"].as_f64().unwrap())
        .sum();
    assert!((seconds(usage, "audio_output_seconds") - item_seconds).abs() < 0.05);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slow_commit_hook_neither_delays_nor_fails_a_speech_response() {
    let _load = crate::api::fish_drama3_speech_tests::LOADS.lock().await;
    let recorder = RecordingHooks::new();
    let (root, models_dir) = fish_models("speech-slow-commit");
    let server = TestServer::recorded(root, models_dir, &recorder);
    let seed = spoken_seed(&server, &recorder, "a").await;
    let started = Instant::now();
    let response = server.post_json(SPEECH, "a", body(seed)).await;
    let _ = bytes(response).await;
    let baseline = started.elapsed();

    recorder.clear();
    recorder.delay_quota_commits(Duration::from_secs(5));
    let started = Instant::now();
    let response = server.post_json(SPEECH, "a", body(seed)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let audio = bytes(response).await;
    assert!(!audio.is_empty());
    let elapsed = started.elapsed();
    assert!(
        elapsed < baseline + Duration::from_secs(3),
        "a 5 s commit held the response: {elapsed:?} against {baseline:?}"
    );
    // The hook was still asked.
    recorder.quota_usage_where(|_| true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relayed_speech_is_committed_here_for_the_principal_the_gateway_signed() {
    let _load = crate::api::fish_drama3_speech_tests::LOADS.lock().await;
    let recorder = RecordingHooks::new();
    let (root, models_dir) = fish_models("speech-relayed");
    let server = TestServer::recorded_behind_gateway(root, models_dir, &recorder);
    spoken_seed(&server, &recorder, "globex").await;

    let usages = settled(&recorder).await;
    assert_eq!(usages.len(), 1, "{usages:#?}");
    let principal = usages[0].principal.as_ref().expect("a principal");
    assert_eq!(principal.id, "globex-user");
    assert_eq!(principal.tenant_id.as_deref(), Some("globex"));
    assert_eq!(
        principal
            .attributes
            .get("izwi.gateway_admitted")
            .map(String::as_str),
        Some("true")
    );
    assert_eq!(usages[0].resource.tenant_id.as_deref(), Some("globex"));
}
