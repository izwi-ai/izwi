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
/// recorder holds only that request's calls, its commit included. The
/// commit is made off the response path, so it is awaited here: a caller
/// that clears the recorder next cannot see it arrive late.
async fn spoken_seed(server: &TestServer, recorder: &RecordingHooks, tenant: &str) -> u64 {
    for seed in 0..24 {
        recorder.clear();
        let response = server.post_json(SPEECH, tenant, body(seed)).await;
        let ok = response.status() == StatusCode::OK;
        let _ = bytes(response).await;
        if ok {
            recorder
                .quota_usage_where(|usage| usage.metadata["outcome"] == "completed")
                .await;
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

    // It was asked about first, with what it was about to use.
    let asked = recorder.quota_requests();
    assert_eq!(asked.len(), 1, "{asked:#?}");
    assert_eq!(asked[0].resource.kind, ResourceKind::InferenceRequest);
    assert_eq!(
        asked[0].resource.model_id.as_deref(),
        Some("FishAudio-Drama-3")
    );
    assert_eq!(asked[0].metadata["route_class"], "speech");
    assert_eq!(
        asked[0].metadata["characters"],
        INPUT.chars().count().to_string()
    );
    assert_eq!(asked[0].estimated_units, Some(INPUT.chars().count() as u64));
    assert_eq!(
        asked[0]
            .principal
            .as_ref()
            .map(|principal| principal.id.as_str()),
        Some("a-user")
    );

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

/// A server for requests the quota hook answers before any model runs.
fn refusing_server(tag: &str, recorder: &RecordingHooks) -> TestServer {
    let root = std::env::temp_dir().join(format!("izwi-usage-{tag}-{}", uuid::Uuid::new_v4()));
    let models_dir = root.join("models");
    std::fs::create_dir_all(&models_dir).expect("models dir");
    TestServer::recorded(root, models_dir, recorder)
}

#[tokio::test]
async fn a_quota_refusal_is_429_insufficient_quota_without_retry_after() {
    let recorder = RecordingHooks::new();
    recorder.deny_quota("Monthly speech budget used up");
    let server = refusing_server("quota-denied", &recorder);
    for (path, body, route_class) in [
        (SPEECH, body(1), "speech"),
        (
            "/v1/chat/completions",
            json!({
                "model": "Qwen3.5-4B",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 16,
            }),
            "chat",
        ),
    ] {
        recorder.clear();
        let response = server.post_json(path, "a", body).await;
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS, "{path}");
        assert!(
            response.headers().get("retry-after").is_none(),
            "a quota does not reset in five seconds: {path}"
        );
        let answer: Value = serde_json::from_slice(&bytes(response).await).unwrap();
        assert_eq!(answer["error"]["code"], "insufficient_quota", "{path}");
        assert_eq!(answer["error"]["message"], "Monthly speech budget used up");
        let asked = recorder.quota_requests();
        assert_eq!(asked.len(), 1, "{path}");
        assert_eq!(asked[0].metadata["route_class"], route_class);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(recorder.quota_usages().is_empty(), "nothing ran: {path}");
    }
}

#[tokio::test]
async fn a_quota_hook_that_fails_answers_503() {
    let recorder = RecordingHooks::new();
    recorder.fail_quota();
    let server = refusing_server("quota-failed", &recorder);
    let response = server.post_json(SPEECH, "a", body(1)).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let _ = bytes(response).await;
    assert!(recorder.quota_usages().is_empty());
}

#[tokio::test]
async fn a_queued_job_is_asked_about_when_it_is_queued() {
    let recorder = RecordingHooks::new();
    recorder.deny_quota("No more batch work this month");
    let server = refusing_server("quota-batch", &recorder);
    let file = server
        .upload_ok(
            "a",
            "batch",
            "input.jsonl",
            br#"{"custom_id":"x","method":"POST","url":"/v1/audio/speech","body":{}}"#,
        )
        .await;
    let response = server
        .post_json(
            "/v1/batches",
            "a",
            json!({
                "input_file_id": file,
                "endpoint": "/v1/audio/speech",
                "completion_window": "24h",
            }),
        )
        .await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let answer: Value = serde_json::from_slice(&bytes(response).await).unwrap();
    assert_eq!(answer["error"]["code"], "insufficient_quota");
    let asked = recorder.quota_requests();
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].metadata["route_class"], "batch_line");
    assert_eq!(asked[0].resource.model_id, None);
}

/// The server's Prometheus exposition keeps its label names to a fixed
/// vocabulary: no tenant, principal or request ever becomes a label, so
/// metrics cannot leak who called or grow without bound.
#[tokio::test]
async fn prometheus_label_names_stay_on_their_allow_list() {
    // Every label name the engine and server expositions use: fixed
    // vocabularies of models, stages, devices and outcomes. A new label
    // must be added here deliberately, and must never name a caller.
    const ALLOWED_LABELS: &[&str] = &[
        "le",
        "model",
        "task",
        "phase",
        "device",
        "class",
        "backend",
        "workload_class",
        "outcome",
        "stage",
        "stream",
        "route",
        "status",
        "decode",
        "prefill",
        "state",
        "queue_class",
        "worker_id",
        "reason",
        "accounting",
        "domain",
        "kind",
        "mode",
        "origin",
        "pool",
        "width",
        "storage_format",
        // izwi_voice_metric_contract_info describes the voice metrics.
        "name",
        "prometheus_name",
        "metric_type",
        "description",
    ];
    let recorder = RecordingHooks::new();
    let server = refusing_server("prometheus-labels", &recorder);
    // A tenant's traffic first, so a label that named it would show.
    let _ = bytes(server.post_json(SPEECH, "acme-metrics", body(1)).await).await;
    let response = server
        .call(
            axum::http::Method::GET,
            "/v1/metrics/prometheus",
            "acme-metrics",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let text = String::from_utf8(bytes(response).await).expect("UTF-8");
    assert!(text.contains("izwi_quota_commit_dropped_total "));
    let samples = izwi_prometheus::parse_exposition(&text).expect("a valid exposition");
    assert!(!samples.is_empty());
    for sample in &samples {
        for label in sample.labels.keys() {
            assert!(
                ALLOWED_LABELS.contains(&label.as_str()),
                "label `{label}` of {} is not on the allow-list",
                sample.name
            );
        }
    }
    for private in ["acme-metrics", "acme-metrics-user"] {
        assert!(!text.contains(private), "{private} reached the exposition");
    }
}
