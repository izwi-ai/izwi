//! The model check (`InferenceModel`): every inference request asks the
//! policy hook once whether its caller may run the model it resolved (and,
//! for speech, the voice it speaks with), besides the request's own
//! admission, before the quota hook and before anything runs. A refusal is
//! `403` with the hook's reason and an audit record; a hook that fails is
//! `503`; the no-op hooks change nothing. No model weights are installed:
//! every check happens before a model would load.

use std::time::Duration;

use axum::http::StatusCode;
use izwi_hooks::recording::RecordingHooks;
use izwi_hooks::{AuditCategory, AuditOutcome, EnterpriseAction, ResourceDescriptor, ResourceKind};
use serde_json::{json, Value};

use crate::api::openai::files::tests::{bytes, TestServer};

const SPEECH: &str = "/v1/audio/speech";
const CHAT: &str = "/v1/chat/completions";
const TEXT_TO_SPEECH: &str = "/v1/text-to-speech";
const SPEECH_BATCH: &str = "/v1/audio/speech/batch";
const KOKORO: &str = "Kokoro-82M";

fn speech() -> Value {
    json!({"model": KOKORO, "input": "hello", "voice": "af_heart"})
}

fn chat() -> Value {
    json!({
        "model": "Qwen3.5-4B",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 16,
    })
}

fn text_to_speech() -> Value {
    json!({"model_id": KOKORO, "text": "hello", "speaker": "af_heart"})
}

/// A server with the recording hooks and no models installed.
fn server(tag: &str, recorder: &RecordingHooks) -> TestServer {
    let root = std::env::temp_dir().join(format!("izwi-{tag}-{}", uuid::Uuid::new_v4()));
    let models_dir = root.join("models");
    std::fs::create_dir_all(&models_dir).expect("models dir");
    TestServer::recorded(root, models_dir, recorder)
}

async fn answer(response: axum::response::Response) -> (StatusCode, Value) {
    let status = response.status();
    let body = bytes(response).await;
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

#[tokio::test]
async fn every_inference_request_passes_one_model_check_besides_its_admission() {
    let recorder = RecordingHooks::new();
    let server = server("model-check", &recorder);
    for (path, body, route_class, voice) in [
        (SPEECH, speech(), "speech", Some("af_heart")),
        (CHAT, chat(), "chat", None),
        (
            TEXT_TO_SPEECH,
            text_to_speech(),
            "tts_job",
            Some("af_heart"),
        ),
    ] {
        recorder.clear();
        let _ = answer(server.post_json(path, "a", body).await).await;

        let checks = recorder.authorizations_of(&EnterpriseAction::InferenceModel);
        assert_eq!(checks.len(), 1, "{path}: one model check: {checks:#?}");
        let check = &checks[0];
        assert_eq!(check.principal.id, "a-user", "{path}");
        assert_eq!(check.resource.kind, ResourceKind::InferenceRequest);
        assert_eq!(check.resource.tenant_id.as_deref(), Some("a"), "{path}");
        assert_eq!(check.request, None, "{path}");
        assert_eq!(check.metadata["route_class"], route_class, "{path}");
        assert_eq!(check.metadata["route"], path, "{path}");
        match voice {
            Some(voice) => {
                assert_eq!(
                    check.resource,
                    ResourceDescriptor::inference(KOKORO, Some("a".to_string()))
                );
                assert_eq!(check.metadata["voice_kind"], "built_in", "{path}");
                assert_eq!(check.metadata["voice_id"], voice, "{path}");
            }
            None => assert!(!check.metadata.contains_key("voice_kind"), "{path}"),
        }

        // The request's own admission is its one `HttpRequest` call; the
        // model check is not a second one.
        let admissions = recorder.authorizations_of(&EnterpriseAction::HttpRequest);
        assert_eq!(admissions.len(), 1, "{path}");
        assert!(recorder
            .authorizations_of(&EnterpriseAction::Inference)
            .is_empty());
        // The quota hook was asked after it, about the same model.
        let asked = recorder.quota_requests();
        assert_eq!(asked.len(), 1, "{path}");
        assert_eq!(asked[0].resource, check.resource, "{path}");
    }
}

#[tokio::test]
async fn a_refused_model_is_403_with_the_reason_audited_and_never_charged() {
    let recorder = RecordingHooks::new();
    recorder.deny_action(EnterpriseAction::InferenceModel);
    let server = server("model-check-denied", &recorder);
    for (path, body) in [
        (SPEECH, speech()),
        (CHAT, chat()),
        (TEXT_TO_SPEECH, text_to_speech()),
    ] {
        recorder.clear();
        let (status, answer) = answer(server.post_json(path, "a", body).await).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{path}: {answer}");
        assert_eq!(answer["error"]["type"], "permission_denied_error", "{path}");
        assert_eq!(
            answer["error"]["message"], "denied by the recording hooks",
            "{path}"
        );

        let check = recorder.authorizations_of(&EnterpriseAction::InferenceModel);
        assert_eq!(check.len(), 1, "{path}");
        let model = check[0].resource.model_id.clone();
        let denied = recorder
            .audit_where(|event| {
                event.action == EnterpriseAction::InferenceModel
                    && event.outcome == AuditOutcome::Denied
                    && event.resource.as_ref().and_then(|r| r.model_id.clone()) == model
                    && event.metadata.get("route").map(String::as_str) == Some(path)
            })
            .await;
        assert_eq!(denied.category, AuditCategory::Inference, "{path}");
        assert_eq!(denied.metadata["reason"], "denied by the recording hooks");
        assert_eq!(
            denied.principal.map(|principal| principal.id).as_deref(),
            Some("a-user")
        );
        assert!(denied.correlation_id.is_some(), "{path}");

        // Nothing was asked of the quota hook, and nothing ran.
        assert!(recorder.quota_requests().is_empty(), "{path}");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(recorder.quota_usages().is_empty(), "{path}");
    }
}

#[tokio::test]
async fn a_model_check_the_policy_cannot_answer_is_503() {
    let recorder = RecordingHooks::new();
    recorder.fail_action(EnterpriseAction::InferenceModel);
    let server = server("model-check-failed", &recorder);
    for (path, body) in [(SPEECH, speech()), (CHAT, chat())] {
        recorder.clear();
        let (status, answer) = answer(server.post_json(path, "a", body).await).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}: {answer}");
        assert_eq!(answer["error"]["code"], "policy_unavailable", "{path}");
        assert!(recorder.quota_requests().is_empty(), "{path}");
    }
}

/// A speech batch is one quota question, and one model check per item,
/// each with the item's own voice. An item the policy refuses fails on its
/// own.
#[tokio::test]
async fn a_speech_batch_checks_each_items_model_and_voice() {
    let recorder = RecordingHooks::new();
    let server = server("model-check-batch", &recorder);
    let batch = json!({
        "model": KOKORO,
        "items": [
            {"input": "one", "voice": "af_heart"},
            {"input": "two", "voice": "am_adam"},
        ],
    });
    let _ = answer(server.post_json(SPEECH_BATCH, "a", batch.clone()).await).await;
    let mut voices: Vec<String> = recorder
        .authorizations_of(&EnterpriseAction::InferenceModel)
        .into_iter()
        .map(|check| {
            assert_eq!(check.metadata["route_class"], "speech_batch");
            assert_eq!(check.metadata["route"], SPEECH_BATCH);
            assert_eq!(check.metadata["voice_kind"], "built_in");
            assert_eq!(
                check.resource,
                ResourceDescriptor::inference(KOKORO, Some("a".to_string()))
            );
            check.metadata["voice_id"].clone()
        })
        .collect();
    voices.sort();
    assert_eq!(voices, ["af_heart", "am_adam"]);
    assert_eq!(recorder.quota_requests().len(), 1, "one quota question");

    recorder.clear();
    recorder.deny_action(EnterpriseAction::InferenceModel);
    let (status, answer) = answer(server.post_json(SPEECH_BATCH, "a", batch).await).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(answer["failed"], 2, "{answer}");
    for result in answer["results"].as_array().expect("results") {
        assert_eq!(result["status"], "error");
        assert_eq!(result["error"]["message"], "denied by the recording hooks");
    }
}

/// With the no-op hooks the model check allows everything: a request gets
/// the answer it got before the check existed.
#[tokio::test]
async fn the_no_op_hooks_change_nothing() {
    let recorder = RecordingHooks::new();
    let recorded = server("model-check-allowed", &recorder);
    let community = TestServer::new("model-check-noop");
    for (path, body) in [(SPEECH, speech()), (CHAT, chat())] {
        let (expected, _) = answer(recorded.post_json(path, "a", body.clone()).await).await;
        let (status, answer) = answer(community.post_json(path, "a", body).await).await;
        assert_ne!(status, StatusCode::FORBIDDEN, "{path}: {answer}");
        assert_ne!(answer["error"]["code"], "policy_unavailable", "{path}");
        assert_eq!(status, expected, "{path}: {answer}");
    }
}

/// Audio a gateway relays is checked here, by the server that runs it, for
/// the principal the gateway signed: the gateway checks only the chat it
/// runs itself.
#[tokio::test]
async fn a_relayed_request_is_checked_here_for_the_principal_the_gateway_signed() {
    let recorder = RecordingHooks::new();
    let root =
        std::env::temp_dir().join(format!("izwi-model-check-relayed-{}", uuid::Uuid::new_v4()));
    let models_dir = root.join("models");
    std::fs::create_dir_all(&models_dir).expect("models dir");
    let server = TestServer::recorded_behind_gateway(root, models_dir, &recorder);
    let _ = answer(server.post_json(SPEECH, "globex", speech()).await).await;

    let checks = recorder.authorizations_of(&EnterpriseAction::InferenceModel);
    assert_eq!(checks.len(), 1, "{checks:#?}");
    let principal = &checks[0].principal;
    assert_eq!(principal.id, "globex-user");
    assert_eq!(principal.tenant_id.as_deref(), Some("globex"));
    assert_eq!(
        principal
            .attributes
            .get("izwi.gateway_admitted")
            .map(String::as_str),
        Some("true")
    );
    assert_eq!(
        checks[0].resource,
        ResourceDescriptor::inference(KOKORO, Some("globex".to_string()))
    );
}
