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
    assert_eq!(ended.metadata["route_class"], "inference", "{route}");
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
