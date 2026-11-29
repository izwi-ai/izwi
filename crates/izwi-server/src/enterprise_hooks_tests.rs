//! Where the server calls its enterprise hooks, proved with a hook bundle
//! that records every call (`izwi_hooks::recording`). No model weights are
//! installed: these tests pin which hook fires, with which action and
//! resource, and what a denying hook does to the request.

use std::time::Duration;

use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use izwi_hooks::recording::RecordingHooks;
use izwi_hooks::{AuditCategory, AuditEvent, AuditOutcome, EnterpriseAction};
use serde_json::json;
use tokio_tungstenite::tungstenite::Message as WsMessage;

use crate::app::openai_realtime::socket_tests::{serve_with_hooks, Client, Server};

async fn open(server: &Server, path: &str) -> Client {
    let (client, _) = tokio_tungstenite::connect_async(format!("ws://{}{path}", server.addr))
        .await
        .unwrap_or_else(|err| panic!("connect {path}: {err}"));
    client
}

async fn text(client: &mut Client, event: serde_json::Value) {
    client
        .send(WsMessage::Text(event.to_string().into()))
        .await
        .expect("send");
}

/// Close the socket and wait for the server to finish with it.
async fn close(mut client: Client) {
    let _ = client.close(None).await;
    let _ = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(Ok(_)) = client.next().await {}
    })
    .await;
}

fn session_end_on(route: &'static str) -> impl Fn(&AuditEvent) -> bool {
    move |event| {
        event.metadata.get("event").map(String::as_str) == Some("session_end")
            && event.metadata.get("route").map(String::as_str) == Some(route)
    }
}

/// The session-end record of the socket on `route`, checked against the
/// request record it shares a correlation id with.
async fn session_end(recorder: &RecordingHooks, route: &'static str) -> AuditEvent {
    let ended = recorder.audit_where(session_end_on(route)).await;
    assert_eq!(ended.category, AuditCategory::Inference, "{route}");
    assert_eq!(ended.action, EnterpriseAction::Inference, "{route}");
    assert_eq!(ended.metadata["route_group"], "inference", "{route}");
    assert!(ended.metadata["duration_ms"].parse::<u64>().is_ok());
    assert!(ended.metadata.contains_key("audio_seconds_out"), "{route}");
    assert_eq!(
        ended.metadata["remote_addr"], "127.0.0.1",
        "{route}: the peer address reaches the hooks"
    );

    let correlation_id = ended.correlation_id.clone().expect("a correlation id");
    let request = recorder
        .audit_where(|event| {
            event.category == AuditCategory::Request
                && event.correlation_id.as_deref() == Some(correlation_id.as_str())
        })
        .await;
    assert_eq!(request.outcome, AuditOutcome::Success, "{route}: 101");
    assert_eq!(request.metadata["status"], "101", "{route}");
    assert_eq!(request.metadata["route"], route);
    let observed = recorder
        .observation_where(|event| {
            event.name == crate::api::request_context::WEBSOCKET_SESSION_EVENT
                && event.correlation_id.as_deref() == Some(correlation_id.as_str())
        })
        .await;
    assert_eq!(observed.attributes, ended.metadata, "{route}");
    ended
}

fn pcm16_silence_base64(samples: usize) -> String {
    base64::engine::general_purpose::STANDARD.encode(vec![0u8; samples * 2])
}

#[tokio::test]
async fn every_websocket_session_ends_with_an_audit_and_an_observability_event() {
    let recorder = RecordingHooks::new();
    let server = serve_with_hooks(recorder.hooks()).await;

    // `/v1/realtime`: one second of 24 kHz PCM, then the client closes.
    let mut client = open(&server, "/v1/realtime?model=gpt-realtime").await;
    text(
        &mut client,
        json!({"type": "input_audio_buffer.append", "audio": pcm16_silence_base64(24_000)}),
    )
    .await;
    close(client).await;
    let ended = session_end(&recorder, "/v1/realtime").await;
    assert_eq!(ended.outcome, AuditOutcome::Success);
    assert_eq!(ended.metadata["close_reason"], "client_closed");
    assert_eq!(ended.metadata["audio_seconds_in"], "1.000");
    assert_eq!(ended.metadata["audio_seconds_out"], "0.000");

    // `/v1/realtime/media-stream`: a call with one second of 8 kHz μ-law.
    let mut client = open(&server, "/v1/realtime/media-stream").await;
    text(
        &mut client,
        json!({"event": "connected", "protocol": "Call", "version": "1.0.0"}),
    )
    .await;
    text(
        &mut client,
        json!({"event": "start", "sequenceNumber": "1", "streamSid": "MZ1", "start": {
            "streamSid": "MZ1", "accountSid": "AC1", "callSid": "CA1", "tracks": ["inbound"],
            "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
            "customParameters": {}}}),
    )
    .await;
    let silence = base64::engine::general_purpose::STANDARD.encode([0xffu8; 160]);
    for frame in 0..50 {
        text(
            &mut client,
            json!({"event": "media", "streamSid": "MZ1", "media": {"track": "inbound",
                "chunk": frame.to_string(), "timestamp": (frame * 20).to_string(),
                "payload": silence}}),
        )
        .await;
    }
    text(&mut client, json!({"event": "stop", "streamSid": "MZ1"})).await;
    close(client).await;
    let ended = session_end(&recorder, "/v1/realtime/media-stream").await;
    assert_eq!(ended.outcome, AuditOutcome::Success);
    assert_eq!(ended.metadata["close_reason"], "client_closed");
    assert_eq!(ended.metadata["audio_seconds_in"], "1.000");

    // `/v1/audio/speech/stream`: a first message that is not a config
    // fails the session.
    let mut client = open(&server, "/v1/audio/speech/stream").await;
    text(&mut client, json!({"type": "input.text", "text": "hello"})).await;
    close(client).await;
    let ended = session_end(&recorder, "/v1/audio/speech/stream").await;
    assert_eq!(ended.outcome, AuditOutcome::Failure);
    assert_eq!(ended.metadata["close_reason"], "missing_session_config");

    // Live transcription: the client closes an idle session.
    let client = open(&server, "/v1/speech-to-text/realtime/ws").await;
    close(client).await;
    let ended = session_end(&recorder, "/v1/speech-to-text/realtime/ws").await;
    assert_eq!(ended.outcome, AuditOutcome::Success);
    assert_eq!(ended.metadata["close_reason"], "client_closed");

    // Voice realtime: one second of 16 kHz PCM in a binary frame.
    let mut client = open(&server, "/v1/voice/realtime/ws").await;
    let mut frame = Vec::from(*b"IVWS");
    frame.push(crate::app::realtime_transport::WS_BIN_VERSION);
    frame.push(1);
    frame.extend_from_slice(&[0, 0]);
    frame.extend_from_slice(&16_000u32.to_le_bytes());
    frame.extend_from_slice(&1u32.to_le_bytes());
    frame.extend_from_slice(&vec![0u8; 16_000 * 2]);
    client
        .send(WsMessage::Binary(frame.into()))
        .await
        .expect("send");
    close(client).await;
    let ended = session_end(&recorder, "/v1/voice/realtime/ws").await;
    assert_eq!(ended.outcome, AuditOutcome::Success);
    assert_eq!(ended.metadata["close_reason"], "client_closed");
    assert_eq!(ended.metadata["audio_seconds_in"], "1.000");

    assert_eq!(
        recorder
            .observations()
            .iter()
            .filter(|event| event.name == "http_request")
            .count(),
        5,
        "one request event per socket, recorded when it closed"
    );
}

// ---------------------------------------------------------------------
// Typed actions: models, voice clones and stored records.
// ---------------------------------------------------------------------

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use izwi_hooks::{
    DataGovernanceAction, ModelArtifactDecision, ModelArtifactOperation, ResourceKind,
};
use tower::Service;

/// The model the model tests act on, and its catalog id.
const MODEL: &str = "Kokoro-82M";

struct App {
    router: Router,
    state: crate::state::AppState,
    recorder: RecordingHooks,
    models_dir: std::path::PathBuf,
    _dir: tempfile::TempDir,
}

/// The whole router over the recording hooks, with no model installed.
fn app() -> App {
    let recorder = RecordingHooks::new();
    let dir = tempfile::tempdir().expect("temp dir");
    let models_dir = dir.path().join("models");
    std::fs::create_dir_all(&models_dir).expect("models dir");
    let serve_config = izwi_core::ServeRuntimeConfig {
        backend: izwi_core::backends::BackendPreference::Cpu,
        ui_enabled: false,
        models_dir: models_dir.clone(),
        ..izwi_core::ServeRuntimeConfig::default()
    };
    let state = {
        let _env = crate::test_support::env_lock();
        std::env::set_var("IZWI_DB_PATH", dir.path().join("izwi.sqlite3"));
        std::env::set_var("IZWI_MEDIA_DIR", dir.path().join("media"));
        let runtime =
            izwi_core::RuntimeService::new(serve_config.engine_config()).expect("runtime");
        let state =
            crate::state::AppState::with_enterprise_hooks(runtime, &serve_config, recorder.hooks())
                .expect("state");
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
        state
    };
    state.lifecycle.mark_ready();
    App {
        router: crate::api::create_router(state.clone(), &serve_config),
        state,
        recorder,
        models_dir,
        _dir: dir,
    }
}

impl App {
    async fn send(&self, request: Request<Body>) -> (StatusCode, serde_json::Value) {
        let response = self
            .router
            .clone()
            .as_service::<Body>()
            .call(request)
            .await
            .expect("the router answers");
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    async fn call(&self, method: Method, path: &str) -> (StatusCode, serde_json::Value) {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header("x-request-id", "req-1")
            .body(Body::empty())
            .unwrap();
        self.send(request).await
    }

    async fn post(&self, path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let request = Request::builder()
            .method(Method::POST)
            .uri(path)
            .header("x-request-id", "req-1")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        self.send(request).await
    }

    /// `call`, refused by the hooks: a `403` and a `Denied` audit record of
    /// `action`.
    async fn refused(&self, method: Method, path: &str, action: EnterpriseAction) {
        self.recorder.clear();
        let (status, body) = self.call(method.clone(), path).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path}: {body}");
        self.denied(action).await;
    }

    async fn denied(&self, action: EnterpriseAction) -> AuditEvent {
        self.recorder
            .audit_where(|event| event.action == action && event.outcome == AuditOutcome::Denied)
            .await
    }

    /// The one policy request for `action` recorded since the last clear.
    fn authorization(&self, action: EnterpriseAction) -> izwi_hooks::AuthorizationRequest {
        let mut requests = self.recorder.authorizations_of(&action);
        assert_eq!(requests.len(), 1, "one {action:?} policy request");
        requests.remove(0)
    }
}

fn assert_model_request(app: &App, action: EnterpriseAction, operation: ModelArtifactOperation) {
    let authorization = app.authorization(action);
    assert_eq!(authorization.principal.id, "local-anonymous");
    assert_eq!(authorization.resource.kind, ResourceKind::ModelArtifact);
    assert_eq!(authorization.resource.id.as_deref(), Some(MODEL));
    assert_eq!(authorization.resource.model_id.as_deref(), Some(MODEL));
    let requests: Vec<_> = app
        .recorder
        .model_requests()
        .into_iter()
        .filter(|request| request.operation == operation)
        .collect();
    assert_eq!(requests.len(), 1, "one {operation:?} model policy request");
    assert_eq!(requests[0].model_id, MODEL);
    assert_eq!(
        requests[0].principal.as_ref().map(|p| p.id.as_str()),
        Some("local-anonymous")
    );
}

/// A local HTTP server that answers `404` and logs the paths it is asked.
async fn not_found_server() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let paths = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = paths.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut head = Vec::new();
            let mut buf = [0u8; 1024];
            while !head.windows(4).any(|window| window == b"\r\n\r\n") {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(read) => head.extend_from_slice(&buf[..read]),
                }
            }
            let head = String::from_utf8_lossy(&head).to_string();
            log.lock().unwrap().push(
                head.split_whitespace()
                    .nth(1)
                    .unwrap_or_default()
                    .to_string(),
            );
            let _ = socket
                .write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await;
        }
    });
    (origin, paths)
}

#[tokio::test]
async fn a_model_download_passes_the_hooks_and_uses_the_source_they_name() {
    let app = app();
    let download = format!("/v1/admin/models/{MODEL}/download");

    // The policy hook, then the model artifact policy, can each refuse.
    app.recorder.deny_action(EnterpriseAction::ModelDownload);
    app.refused(Method::POST, &download, EnterpriseAction::ModelDownload)
        .await;
    assert!(app.recorder.model_requests().is_empty());
    app.recorder.allow_all();
    app.recorder.deny_model(ModelArtifactOperation::Download);
    app.refused(Method::POST, &download, EnterpriseAction::ModelDownload)
        .await;
    assert!(!app.state.runtime.is_download_active(parse(MODEL)).await);

    // A source the hooks name replaces the configured one.
    let (origin, paths) = not_found_server().await;
    app.recorder.decide_model(
        ModelArtifactOperation::Download,
        ModelArtifactDecision {
            source_override: Some(format!("{origin}/bundle")),
            ..ModelArtifactDecision::allow()
        },
    );
    app.recorder.clear();
    let (status, body) = app.call(Method::POST, &download).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_model_request(
        &app,
        EnterpriseAction::ModelDownload,
        ModelArtifactOperation::Download,
    );
    assert_eq!(
        app.recorder.model_requests()[0].source.as_deref(),
        Some("https://huggingface.co"),
        "the hook is told the configured source"
    );
    tokio::time::timeout(Duration::from_secs(20), async {
        while paths.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the download asks the overriding source");
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .all(|path| path.starts_with("/bundle/")),
        "{:?}",
        paths.lock().unwrap()
    );

    // The download is audited when it ends: here, cancelled.
    let _ = app
        .call(
            Method::POST,
            &format!("/v1/admin/models/{MODEL}/download/cancel"),
        )
        .await;
    let ended = app
        .recorder
        .audit_where(|event| {
            event.action == EnterpriseAction::ModelDownload
                && event.outcome == AuditOutcome::Failure
        })
        .await;
    assert_eq!(ended.category, AuditCategory::Model);
    assert_eq!(ended.correlation_id.as_deref(), Some("req-1"));
    assert_eq!(
        ended
            .resource
            .as_ref()
            .and_then(|resource| resource.id.as_deref()),
        Some(MODEL)
    );

    // A source that is not a URL fails the download at once.
    app.recorder.decide_model(
        ModelArtifactOperation::Download,
        ModelArtifactDecision {
            source_override: Some("not a url".to_string()),
            ..ModelArtifactDecision::allow()
        },
    );
    app.recorder.clear();
    let (status, _) = app.call(Method::POST, &download).await;
    assert!(status.is_server_error(), "{status}");
    app.recorder
        .audit_where(|event| {
            event.action == EnterpriseAction::ModelDownload
                && event.outcome == AuditOutcome::Failure
        })
        .await;
}

fn parse(model: &str) -> izwi_core::ModelVariant {
    izwi_core::parse_model_variant(model).expect("a catalog model")
}

#[tokio::test]
async fn every_model_load_passes_the_hooks_explicit_or_not() {
    let app = app();
    let load = format!("/v1/admin/models/{MODEL}/load");
    let speech = || json!({"model": MODEL, "input": "Hi.", "voice": "af_heart"});

    // An explicit load: allowed by the hooks, it fails for lack of weights.
    let (status, body) = app.call(Method::POST, &load).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_model_request(
        &app,
        EnterpriseAction::ModelLoad,
        ModelArtifactOperation::Load,
    );
    let failed = app
        .recorder
        .audit_where(|event| event.action == EnterpriseAction::ModelLoad)
        .await;
    assert_eq!(failed.outcome, AuditOutcome::Failure);
    assert_eq!(failed.category, AuditCategory::Model);
    assert_eq!(failed.correlation_id.as_deref(), Some("req-1"));
    assert!(failed.metadata["reason"].contains("not"), "{failed:?}");

    // A request that needs the model loads it the same way.
    app.recorder.clear();
    let (status, body) = app.post("/v1/audio/speech", speech()).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_model_request(
        &app,
        EnterpriseAction::ModelLoad,
        ModelArtifactOperation::Load,
    );

    // Refused by either hook, both answer 403.
    app.recorder.deny_model(ModelArtifactOperation::Load);
    app.refused(Method::POST, &load, EnterpriseAction::ModelLoad)
        .await;
    app.recorder.clear();
    let (status, body) = app.post("/v1/audio/speech", speech()).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    app.denied(EnterpriseAction::ModelLoad).await;
    app.recorder.allow_all();
    app.recorder.deny_action(EnterpriseAction::ModelLoad);
    app.refused(Method::POST, &load, EnterpriseAction::ModelLoad)
        .await;
    assert!(app.recorder.model_requests().is_empty());

    // Work with no request behind it loads as the background principal.
    app.recorder.allow_all();
    app.recorder.clear();
    let _ = app.state.runtime.load_model(parse(MODEL)).await;
    let background = app.authorization(EnterpriseAction::ModelLoad);
    assert_eq!(
        background.principal.id,
        crate::enterprise_actions::BACKGROUND_PRINCIPAL
    );
    assert_eq!(background.metadata["trigger"], "background");
}

#[tokio::test]
async fn a_model_the_policy_pins_loads_only_with_the_pinned_digest() {
    let app = app();
    let load = format!("/v1/admin/models/{MODEL}/load");
    let variant = parse(MODEL);
    // Something on disk for every file the catalog downloads: not a model
    // that can load, but one that has a digest.
    let dir = app.models_dir.join(variant.dir_name());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), b"{}").unwrap();
    let digest = match app.state.runtime.model_digest(variant).await {
        Ok(digest) => digest,
        Err(error) => panic!("the model has files to digest: {error}"),
    };

    let pin = |sha256: String| ModelArtifactDecision {
        required_sha256: Some(sha256),
        ..ModelArtifactDecision::allow()
    };
    app.recorder
        .decide_model(ModelArtifactOperation::Load, pin("0".repeat(64)));
    let (status, body) = app.call(Method::POST, &load).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("SHA-256"),
        "{body}"
    );
    let refused = app
        .recorder
        .audit_where(|event| event.action == EnterpriseAction::ModelLoad)
        .await;
    assert_eq!(refused.outcome, AuditOutcome::Failure);

    // The right digest lets the load go on (to fail on the fake weights).
    app.recorder
        .decide_model(ModelArtifactOperation::Load, pin(digest.to_uppercase()));
    let (status, body) = app.call(Method::POST, &load).await;
    assert_ne!(status, StatusCode::FORBIDDEN, "{body}");
}

#[tokio::test]
async fn model_unload_and_delete_pass_the_hooks() {
    let app = app();
    let unload = format!("/v1/admin/models/{MODEL}/unload");
    let delete = format!("/v1/admin/models/{MODEL}");

    let (status, body) = app.call(Method::POST, &unload).await;
    assert_ne!(status, StatusCode::FORBIDDEN, "{body}");
    assert_model_request(
        &app,
        EnterpriseAction::ModelUnload,
        ModelArtifactOperation::Unload,
    );
    let unloaded = app
        .recorder
        .audit_where(|event| event.action == EnterpriseAction::ModelUnload)
        .await;
    assert_eq!(unloaded.category, AuditCategory::Model);
    assert_eq!(
        unloaded.outcome == AuditOutcome::Success,
        status.is_success(),
        "the audit says how the unload ended"
    );

    app.recorder.clear();
    let (status, body) = app.call(Method::DELETE, &delete).await;
    assert_ne!(status, StatusCode::FORBIDDEN, "{body}");
    assert_model_request(
        &app,
        EnterpriseAction::ModelDelete,
        ModelArtifactOperation::Delete,
    );
    let deleted = app
        .recorder
        .audit_where(|event| event.action == EnterpriseAction::ModelDelete)
        .await;
    assert_eq!(
        deleted.outcome == AuditOutcome::Success,
        status.is_success()
    );

    for (method, path, action, operation) in [
        (
            Method::POST,
            &unload,
            EnterpriseAction::ModelUnload,
            ModelArtifactOperation::Unload,
        ),
        (
            Method::DELETE,
            &delete,
            EnterpriseAction::ModelDelete,
            ModelArtifactOperation::Delete,
        ),
    ] {
        app.recorder.allow_all();
        app.recorder.deny_action(action.clone());
        app.refused(method.clone(), path, action.clone()).await;
        app.recorder.allow_all();
        app.recorder.deny_model(operation);
        app.refused(method, path, action).await;
    }
}

fn tiny_wav_base64() -> String {
    let wav = izwi_core::audio::AudioEncoder::new(16_000, 1)
        .encode(&[0.0; 1600], izwi_core::audio::AudioFormat::Wav)
        .expect("wav");
    base64::engine::general_purpose::STANDARD.encode(wav)
}

fn multipart(fields: &[(&str, &str)], file: (&str, Vec<u8>)) -> Request<Body> {
    let boundary = "izwi-test-boundary";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"; \
             filename=\"voice.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
            file.0
        )
        .as_bytes(),
    );
    body.extend_from_slice(&file.1);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/voices")
        .header("x-request-id", "req-1")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap()
}

#[tokio::test]
async fn storing_a_voice_is_a_voice_clone_with_its_consent() {
    let app = app();
    let voice = |name: &str| {
        json!({"name": name, "reference_text": "Hello.", "audio_base64": tiny_wav_base64(),
               "consent": true})
    };

    // `POST /v1/voices`: an attested voice.
    let (status, created) = app.post("/v1/voices", voice("Sam")).await;
    assert_eq!(status, StatusCode::OK, "{created}");
    let authorization = app.authorization(EnterpriseAction::VoiceClone);
    assert_eq!(authorization.resource.kind, ResourceKind::VoiceProfile);
    assert_eq!(authorization.principal.id, "local-anonymous");
    assert_eq!(authorization.metadata["voice_source"], "saved_voice");
    assert_eq!(authorization.metadata["voice_clone_consent"], "true");
    assert_eq!(authorization.metadata["consent_mode"], "attestation");
    assert_eq!(authorization.metadata["voice_name"], "Sam");
    let stored = app
        .recorder
        .audit_where(|event| event.action == EnterpriseAction::VoiceClone)
        .await;
    assert_eq!(stored.outcome, AuditOutcome::Success);
    assert_eq!(stored.category, AuditCategory::Data);
    assert_eq!(
        stored
            .resource
            .as_ref()
            .and_then(|resource| resource.id.as_deref()),
        created["id"].as_str(),
        "the audit names the voice that was stored"
    );

    // `POST /v1/audio/voices`: the multipart upload.
    app.recorder.clear();
    let wav = base64::engine::general_purpose::STANDARD
        .decode(tiny_wav_base64())
        .unwrap();
    let upload = |name: &'static str| {
        multipart(
            &[("name", name), ("consent", "This is my own voice.")],
            ("audio_sample", wav.clone()),
        )
    };
    let (status, uploaded) = app.send(upload("Alex")).await;
    assert_eq!(status, StatusCode::OK, "{uploaded}");
    let authorization = app.authorization(EnterpriseAction::VoiceClone);
    assert_eq!(authorization.metadata["voice_source"], "saved_voice");
    assert_eq!(authorization.metadata["voice_clone_consent"], "true");
    assert_eq!(authorization.metadata["voice_name"], "Alex");
    assert!(["attestation", "recording", "verified"]
        .contains(&authorization.metadata["consent_mode"].as_str()));

    // A designed voice is synthetic: no clone to authorize.
    app.recorder.clear();
    let mut designed = voice("Narrator");
    designed["source_route_kind"] = json!("voice_design");
    designed["consent"] = json!(null);
    let (status, body) = app.post("/v1/voices", designed).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(app
        .recorder
        .authorizations_of(&EnterpriseAction::VoiceClone)
        .is_empty());

    // Refused, neither route stores the voice.
    app.recorder.deny_action(EnterpriseAction::VoiceClone);
    let (status, body) = app.post("/v1/voices", voice("Robin")).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let (status, body) = app.send(upload("Jo")).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    app.denied(EnterpriseAction::VoiceClone).await;
    app.recorder.allow_all();
    let (_, voices) = app.call(Method::GET, "/v1/voices").await;
    let names = voices.to_string();
    assert!(names.contains("Sam") && names.contains("Alex"), "{names}");
    assert!(!names.contains("Robin") && !names.contains("Jo"), "{names}");
}

#[tokio::test]
async fn reference_audio_sent_with_a_request_is_a_voice_clone_without_consent() {
    let app = app();
    let model = "Qwen3-TTS-12Hz-0.6B-Base";
    let openai = |reference: serde_json::Value| {
        let mut body = json!({"model": model, "input": "Hi."});
        for (key, value) in reference.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    let native = || {
        json!({"model_id": model, "text": "Hi.", "reference_audio": tiny_wav_base64(),
               "reference_text": "Hello."})
    };
    let clone = |app: &App, source: &str| {
        let authorization = app.authorization(EnterpriseAction::VoiceClone);
        assert_eq!(authorization.resource.kind, ResourceKind::VoiceProfile);
        assert_eq!(authorization.resource.id, None);
        assert_eq!(authorization.metadata["voice_source"], source);
        assert_eq!(authorization.metadata["voice_clone_consent"], "false");
        assert_eq!(authorization.metadata["consent_mode"], "none");
        assert_eq!(authorization.metadata["model"], model);
    };

    // Inline audio on the OpenAI route and on the native route.
    let inline = json!({"reference_audio": tiny_wav_base64(), "reference_text": "Hello."});
    let (status, body) = app.post("/v1/audio/speech", openai(inline.clone())).await;
    assert_ne!(status, StatusCode::FORBIDDEN, "{body}");
    clone(&app, "inline_reference");
    app.recorder.clear();
    let (status, body) = app.post("/v1/voice-clones", native()).await;
    assert_ne!(status, StatusCode::FORBIDDEN, "{body}");
    clone(&app, "inline_reference");

    // A request with no reference audio clones nothing.
    app.recorder.clear();
    let _ = app
        .post(
            "/v1/audio/speech",
            json!({"model": MODEL, "input": "Hi.", "voice": "af_heart"}),
        )
        .await;
    assert!(app
        .recorder
        .authorizations_of(&EnterpriseAction::VoiceClone)
        .is_empty());

    // Refused: 403 on both routes, and a URL is not fetched.
    app.recorder.deny_action(EnterpriseAction::VoiceClone);
    app.recorder.clear();
    let (status, body) = app.post("/v1/audio/speech", openai(inline)).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    app.denied(EnterpriseAction::VoiceClone).await;
    app.recorder.clear();
    let url = json!({"reference_audio": "https://voices.invalid/someone.wav",
                     "reference_text": "Hello."});
    let (status, body) = app.post("/v1/audio/speech", openai(url)).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    clone(&app, "url_reference");
    app.recorder.clear();
    let (status, body) = app.post("/v1/voice-clones", native()).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    app.denied(EnterpriseAction::VoiceClone).await;
}

#[tokio::test]
async fn reading_exporting_and_deleting_records_pass_data_governance() {
    let app = app();
    use DataGovernanceAction::{Delete, Export, Read};
    // One route of each kind per store; the route table itself is pinned by
    // `enterprise_actions::tests`.
    let routes: &[(Method, &str, DataGovernanceAction, &str, Option<&str>)] = &[
        (
            Method::GET,
            "/v1/speech-to-text/jobs",
            Read,
            "transcription",
            None,
        ),
        (
            Method::GET,
            "/v1/speech-to-text/jobs/r1",
            Read,
            "transcription",
            Some("r1"),
        ),
        (
            Method::GET,
            "/v1/speech-to-text/jobs/r1/audio",
            Export,
            "transcription",
            Some("r1"),
        ),
        (
            Method::DELETE,
            "/v1/speech-to-text/jobs/r1",
            Delete,
            "transcription",
            Some("r1"),
        ),
        (
            Method::GET,
            "/v1/diarizations/d1",
            Read,
            "diarization",
            Some("d1"),
        ),
        (
            Method::GET,
            "/v1/diarizations/d1/audio",
            Export,
            "diarization",
            Some("d1"),
        ),
        (
            Method::DELETE,
            "/v1/diarizations/d1",
            Delete,
            "diarization",
            Some("d1"),
        ),
        (
            Method::GET,
            "/v1/text-to-speech/s1",
            Read,
            "speech",
            Some("s1"),
        ),
        (
            Method::GET,
            "/v1/text-to-speech/s1/audio",
            Export,
            "speech",
            Some("s1"),
        ),
        (
            Method::DELETE,
            "/v1/text-to-speech/s1",
            Delete,
            "speech",
            Some("s1"),
        ),
        (
            Method::GET,
            "/v1/voice-clones/c1/audio",
            Export,
            "voice_clone",
            Some("c1"),
        ),
        (
            Method::DELETE,
            "/v1/voice-designs/g1",
            Delete,
            "voice_design",
            Some("g1"),
        ),
        (
            Method::GET,
            "/v1/chat/threads/t1",
            Read,
            "chat_thread",
            Some("t1"),
        ),
        (
            Method::DELETE,
            "/v1/chat/threads/t1",
            Delete,
            "chat_thread",
            Some("t1"),
        ),
        (
            Method::GET,
            "/v1/responses/resp_1",
            Read,
            "response",
            Some("resp_1"),
        ),
        (
            Method::DELETE,
            "/v1/responses/resp_1",
            Delete,
            "response",
            Some("resp_1"),
        ),
        (
            Method::GET,
            "/v1/voices/v1",
            Read,
            "saved_voice",
            Some("v1"),
        ),
        (
            Method::GET,
            "/v1/voices/v1/audio",
            Export,
            "saved_voice",
            Some("v1"),
        ),
        (
            Method::DELETE,
            "/v1/voices/v1",
            Delete,
            "saved_voice",
            Some("v1"),
        ),
        (
            Method::DELETE,
            "/v1/audio/voices/v1",
            Delete,
            "saved_voice",
            Some("v1"),
        ),
        (
            Method::GET,
            "/v1/audio/voice_consents/cons_1",
            Read,
            "voice_consent",
            Some("cons_1"),
        ),
        (
            Method::DELETE,
            "/v1/audio/voice_consents/cons_1",
            Delete,
            "voice_consent",
            Some("cons_1"),
        ),
        (
            Method::GET,
            "/v1/voice/sessions/vs1",
            Read,
            "voice_session",
            Some("vs1"),
        ),
        (
            Method::GET,
            "/v1/voice/sessions/vs1/export",
            Export,
            "voice_session",
            Some("vs1"),
        ),
        (
            Method::DELETE,
            "/v1/voice/sessions/vs1",
            Delete,
            "voice_session",
            Some("vs1"),
        ),
        (
            Method::DELETE,
            "/v1/voice/observations/o1",
            Delete,
            "voice_observation",
            Some("o1"),
        ),
        (
            Method::GET,
            "/v1/studio/projects/p1",
            Read,
            "studio_project",
            Some("p1"),
        ),
        (
            Method::GET,
            "/v1/studio/projects/p1/audio",
            Export,
            "studio_project",
            Some("p1"),
        ),
        (
            Method::DELETE,
            "/v1/studio/projects/p1",
            Delete,
            "studio_project",
            Some("p1"),
        ),
        (
            Method::GET,
            "/v1/files/file-1",
            Read,
            "file",
            Some("file-1"),
        ),
        (
            Method::GET,
            "/v1/files/file-1/content",
            Export,
            "file",
            Some("file-1"),
        ),
        (
            Method::DELETE,
            "/v1/files/file-1",
            Delete,
            "file",
            Some("file-1"),
        ),
        (
            Method::GET,
            "/v1/batches/batch_1",
            Read,
            "batch",
            Some("batch_1"),
        ),
        (Method::GET, "/v1/jobs/j1", Read, "job", Some("j1")),
    ];
    let action_of = |governed: &DataGovernanceAction| match governed {
        Read => EnterpriseAction::DataRead,
        Export => EnterpriseAction::DataExport,
        _ => EnterpriseAction::DataDelete,
    };

    for (method, path, governed, record_kind, record_id) in routes {
        let what = format!("{method} {path}");
        app.recorder.allow_all();
        app.recorder.clear();
        let (status, body) = app.call(method.clone(), path).await;
        assert_ne!(status, StatusCode::FORBIDDEN, "{what}: {body}");

        let requests = app.recorder.data_requests();
        assert_eq!(requests.len(), 1, "{what}: one data governance request");
        let request = &requests[0];
        assert_eq!(request.action, *governed, "{what}");
        assert_eq!(request.resource.kind, ResourceKind::DataRecord, "{what}");
        assert_eq!(
            request.resource.attributes["record_kind"], *record_kind,
            "{what}"
        );
        assert_eq!(request.resource.id.as_deref(), *record_id, "{what}");
        assert_eq!(
            request.principal.as_ref().map(|p| p.id.as_str()),
            Some("local-anonymous")
        );
        let authorization = app.authorization(action_of(governed));
        assert_eq!(authorization.resource, request.resource, "{what}");
        // The audit says how the access ended.
        let audited = app
            .recorder
            .audit_where(|event| event.category == AuditCategory::Data)
            .await;
        assert_eq!(audited.action, action_of(governed), "{what}");
        assert_eq!(audited.correlation_id.as_deref(), Some("req-1"), "{what}");
        assert_eq!(
            audited.outcome == AuditOutcome::Success,
            status.is_success(),
            "{what}: {status}"
        );

        // Refused by data governance, then by the policy hook.
        app.recorder.deny_data(governed.clone());
        app.refused(method.clone(), path, action_of(governed)).await;
        app.recorder.allow_all();
        app.recorder.deny_action(action_of(governed));
        app.refused(method.clone(), path, action_of(governed)).await;
        assert!(app.recorder.data_requests().is_empty(), "{what}");
    }

    // Creating work is not record access, and neither is an ungoverned route.
    app.recorder.allow_all();
    app.recorder.clear();
    for (method, path) in [(Method::GET, "/v1/models"), (Method::GET, "/v1/health")] {
        let _ = app.call(method, path).await;
    }
    assert!(app.recorder.data_requests().is_empty());
}

#[tokio::test]
async fn a_removed_models_leftover_download_is_deleted_through_the_hooks() {
    let app = app();
    let removed = "Qwen3-TTS-12Hz-0.6B-Base-4bit";
    let delete = format!("/v1/admin/models/{removed}");

    let (status, body) = app.call(Method::DELETE, &delete).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "nothing to delete: {body}");
    let authorization = app.authorization(EnterpriseAction::ModelDelete);
    assert_eq!(authorization.resource.kind, ResourceKind::ModelArtifact);
    assert_eq!(authorization.resource.model_id.as_deref(), Some(removed));
    assert_eq!(app.recorder.model_requests()[0].model_id, removed);
    assert_eq!(
        app.recorder.model_requests()[0].operation,
        ModelArtifactOperation::Delete
    );

    app.recorder.deny_model(ModelArtifactOperation::Delete);
    app.refused(Method::DELETE, &delete, EnterpriseAction::ModelDelete)
        .await;
}

/// A socket's work happens after its request returned: it still acts as the
/// caller that opened it, not as background work.
#[tokio::test]
async fn a_speech_socket_acts_as_the_caller_that_opened_it() {
    let recorder = RecordingHooks::new();
    let server = serve_with_hooks(recorder.hooks()).await;
    let mut client = open(&server, "/v1/audio/speech/stream").await;
    text(
        &mut client,
        json!({"type": "session.config", "model": MODEL, "voice": "af_heart"}),
    )
    .await;
    // Configuring the session loads its model.
    let _ = tokio::time::timeout(Duration::from_secs(10), client.next()).await;
    close(client).await;
    let loads = recorder.authorizations_of(&EnterpriseAction::ModelLoad);
    assert_eq!(loads.len(), 1, "the session's model load");
    assert_eq!(loads[0].principal.id, "local-anonymous");
    assert!(!loads[0].metadata.contains_key("trigger"));
}

/// A speech socket names its model and voice only in `session.config`: the
/// model check runs then, for the caller that opened the socket, and a
/// refusal is an error event and a close, before the model loads.
#[tokio::test]
async fn a_speech_socket_whose_model_is_refused_gets_an_error_event_and_a_close() {
    let recorder = RecordingHooks::new();
    recorder.deny_action(EnterpriseAction::InferenceModel);
    let server = serve_with_hooks(recorder.hooks()).await;
    let mut client = open(&server, "/v1/audio/speech/stream").await;
    text(
        &mut client,
        json!({"type": "session.config", "model": MODEL, "voice": "af_heart"}),
    )
    .await;
    let mut error = None;
    let mut closed = false;
    let _ = tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(Ok(message)) = client.next().await {
            match message {
                WsMessage::Text(text) => {
                    let event: serde_json::Value =
                        serde_json::from_str(text.as_str()).expect("json event");
                    if event["type"] == "error" {
                        error = Some(event);
                    }
                }
                WsMessage::Close(_) => {
                    closed = true;
                    break;
                }
                _ => {}
            }
        }
    })
    .await;
    let error = error.expect("an error event");
    assert_eq!(error["code"], "permission_denied");
    assert_eq!(error["message"], "denied by the recording hooks");
    assert_eq!(error["fatal"], true);
    assert!(closed, "the server closes the socket");

    let checks = recorder.authorizations_of(&EnterpriseAction::InferenceModel);
    assert_eq!(checks.len(), 1, "one model check");
    let check = &checks[0];
    assert_eq!(check.principal.id, "local-anonymous");
    assert_eq!(
        check.resource,
        izwi_hooks::ResourceDescriptor::inference(MODEL, None)
    );
    assert_eq!(check.metadata["route_class"], "speech_stream");
    assert_eq!(check.metadata["route"], "/v1/audio/speech/stream");
    assert_eq!(check.metadata["voice_kind"], "built_in");
    assert_eq!(check.metadata["voice_id"], "af_heart");
    assert!(
        recorder
            .authorizations_of(&EnterpriseAction::ModelLoad)
            .is_empty(),
        "the refused model never loads"
    );
    assert!(recorder.quota_requests().is_empty());
    let ended = session_end(&recorder, "/v1/audio/speech/stream").await;
    assert_eq!(ended.outcome, AuditOutcome::Failure);
    assert_eq!(ended.metadata["close_reason"], "permission_denied");
}

/// Both ways of building the server's state put model loads under the
/// hooks: the engine takes one gate, so a second cannot be installed.
#[tokio::test]
async fn every_app_state_installs_the_model_load_gate() {
    fn gate_is_installed(state: &crate::state::AppState) -> bool {
        !state.runtime.set_model_load_gate(std::sync::Arc::new(|_| {
            Box::pin(async {
                let ticket: izwi_core::ModelLoadTicket = Box::new(|_| {});
                Ok(ticket)
            })
        }))
    }
    assert!(gate_is_installed(&app().state));

    let dir = tempfile::tempdir().expect("temp dir");
    let serve_config = izwi_core::ServeRuntimeConfig {
        backend: izwi_core::backends::BackendPreference::Cpu,
        ui_enabled: false,
        models_dir: dir.path().join("models"),
        ..izwi_core::ServeRuntimeConfig::default()
    };
    let runtime = izwi_core::RuntimeService::new(serve_config.engine_config()).expect("runtime");
    let persistence = {
        let _env = crate::test_support::env_lock();
        std::env::set_var("IZWI_DB_PATH", dir.path().join("izwi.sqlite3"));
        std::env::set_var("IZWI_MEDIA_DIR", dir.path().join("media"));
        let persistence = crate::persistence::PersistenceContext::local_default().await;
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
        persistence.expect("persistence")
    };
    let state = crate::state::AppState::with_enterprise_hooks_and_persistence(
        runtime,
        &serve_config,
        izwi_hooks::EnterpriseHooks::noop(),
        persistence,
    )
    .expect("state");
    assert!(gate_is_installed(&state));
}
