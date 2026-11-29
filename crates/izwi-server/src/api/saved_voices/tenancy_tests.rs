//! Saved voices and consents through the router: each tenant's are its own,
//! an admin's shared voices reach every tenant, and every place speech is
//! synthesized resolves only the voices its caller may use.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::response::Response;
use izwi_core::audio::{AudioEncoder, AudioFormat};
use izwi_hooks::TenantScope;
use serde_json::{json, Value};

use super::VoiceScope;
use crate::api::openai::audio::speech::{validate_speech, SpeechRequest};
use crate::api::openai::files::tests::{json as read_json, TestServer};
use crate::app::openai_realtime::profiles::{
    ProfileMode, RealtimeProfile, DEFAULT_ASR_MODEL, DEFAULT_TEXT_MODEL,
};
use crate::app::openai_realtime::voices::{resolve_custom_voice, resolve_named_voice};
use crate::saved_voice_store::{NewSavedVoice, NewVoiceConsent, SavedVoice};
use crate::tenancy::RecordScope;

/// A clone-only TTS model with no built-in voices: `voice: "<name>"` names
/// an uploaded voice for it.
pub(crate) const CLONING_MODEL: &str = "VibeVoice-1.5B";

/// The scope of the test tenant `tenant` (`anonymous` is the local
/// anonymous principal, the plain server's admin).
fn scope(tenant: &str) -> TenantScope {
    if tenant == "anonymous" {
        TenantScope::anonymous()
    } else {
        TenantScope::for_tenant(tenant)
    }
}

fn wav() -> Vec<u8> {
    let tone: Vec<f32> = (0..16_000)
        .map(|index| (index as f32 * 220.0 * std::f32::consts::TAU / 16_000.0).sin() * 0.3)
        .collect();
    AudioEncoder::new(16_000, 1)
        .encode(&tone, AudioFormat::Wav)
        .expect("wav")
}

fn wav_base64() -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(wav())
}

/// A `POST /v1/voices` body for a voice named `name`.
fn saved_voice_body(name: &str) -> Value {
    json!({
        "name": name,
        "reference_text": "Hello there.",
        "audio_base64": wav_base64(),
        "consent": true,
    })
}

/// A multipart `POST` from `tenant`: text fields and, optionally, one WAV.
async fn multipart(
    server: &TestServer,
    path: &str,
    tenant: &str,
    fields: &[(&str, &str)],
    file: Option<&str>,
) -> Response {
    let boundary = "izwi-voices-test";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    if let Some(name) = file {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    server
        .send(
            Request::builder()
                .method(Method::POST)
                .uri(path)
                .header("x-test-tenant", tenant)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
}

async fn status_and_json(response: Response) -> (StatusCode, Value) {
    let status = response.status();
    (status, read_json(response).await)
}

/// `tenant`'s answer to `method path`, with `id` replaced, so an
/// out-of-reach record's answer compares with a missing one's.
async fn answer(server: &TestServer, method: Method, path: &str, tenant: &str, id: &str) -> Value {
    let response = server.call(method, &path.replace("{id}", id), tenant).await;
    assert_eq!(
        response.status(),
        StatusCode::NOT_FOUND,
        "{path} for {tenant}"
    );
    let body = read_json(response).await.to_string();
    serde_json::from_str(&body.replace(id, "{id}")).unwrap()
}

/// `tenant` gets the same `404` for record `id` on `method path` as for a
/// record that does not exist.
async fn assert_out_of_reach(
    server: &TestServer,
    method: Method,
    path: &str,
    tenant: &str,
    id: &str,
    missing: &str,
) {
    assert_eq!(
        answer(server, method.clone(), path, tenant, id).await,
        answer(server, method, path, tenant, missing).await,
        "{path}: another tenant's record answers like a missing one"
    );
}

fn listed_ids(list: &Value, field: &str) -> Vec<String> {
    list[field]
        .as_array()
        .unwrap()
        .iter()
        .map(|voice| voice["id"].as_str().unwrap().to_string())
        .collect()
}

pub(crate) async fn seed_voice(
    server: &TestServer,
    tenant: &str,
    name: &str,
    shared: bool,
) -> SavedVoice {
    server
        .state
        .saved_voice_store
        .create_voice(
            NewSavedVoice {
                name: name.to_string(),
                consent_id: None,
                permission_provenance: None,
                reference_text: Some("Hello there.".to_string()),
                reference_language: None,
                audio_mime_type: "audio/wav".to_string(),
                audio_filename: None,
                audio_bytes: wav(),
                source_route_kind: None,
                source_record_id: None,
                shared,
            },
            &scope(tenant),
        )
        .await
        .expect("seeded voice")
}

/// `/v1/voices`: tenant b neither lists nor reaches tenant a's voice, the
/// same name is free in another tenant, and the admin reaches it by id
/// without listing it.
#[tokio::test]
async fn saved_voices_are_kept_per_tenant() {
    let server = TestServer::new("saved-voices-tenancy");
    let (status, created) = status_and_json(
        server
            .post_json("/v1/voices", "a", saved_voice_body("Narrator"))
            .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{created}");
    let id = created["id"].as_str().unwrap().to_string();
    assert!(created.get("shared").is_none(), "{created}");

    let (_, listed) = status_and_json(server.call(Method::GET, "/v1/voices", "b").await).await;
    assert!(listed["voices"].as_array().unwrap().is_empty(), "{listed}");
    let missing = "00000000-0000-0000-0000-000000000000";
    for (method, path) in [
        (Method::GET, "/v1/voices/{id}"),
        (Method::GET, "/v1/voices/{id}/audio"),
        (Method::DELETE, "/v1/voices/{id}"),
    ] {
        assert_out_of_reach(&server, method, path, "b", &id, missing).await;
    }

    // Names are unique within a tenant only.
    let response = server
        .post_json("/v1/voices", "b", saved_voice_body("narrator"))
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let b_id = read_json(response).await["id"]
        .as_str()
        .unwrap()
        .to_string();
    let (status, duplicate) = status_and_json(
        server
            .post_json("/v1/voices", "a", saved_voice_body("NARRATOR"))
            .await,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        duplicate.to_string().contains("already exists"),
        "{duplicate}"
    );

    // a's voice is intact, and a lists only its own.
    let response = server
        .call(Method::GET, &format!("/v1/voices/{id}"), "a")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let response = server
        .call(Method::GET, &format!("/v1/voices/{id}/audio"), "a")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let (_, listed) = status_and_json(server.call(Method::GET, "/v1/voices", "a").await).await;
    assert_eq!(listed_ids(&listed, "voices"), std::slice::from_ref(&id));

    // The admin reaches a's voice by id but lists only its own.
    for path in ["/v1/voices/{id}", "/v1/voices/{id}/audio"] {
        let response = server
            .call(Method::GET, &path.replace("{id}", &id), "anonymous")
            .await;
        assert_eq!(response.status(), StatusCode::OK, "{path}");
    }
    let (_, listed) =
        status_and_json(server.call(Method::GET, "/v1/voices", "anonymous").await).await;
    assert!(listed["voices"].as_array().unwrap().is_empty(), "{listed}");
    let response = server
        .call(Method::DELETE, &format!("/v1/voices/{b_id}"), "anonymous")
        .await;
    assert_eq!(response.status(), StatusCode::OK, "an admin deletes by id");
}

/// `/v1/audio/voices`: the same isolation by id and by name.
#[tokio::test]
async fn openai_voices_are_kept_per_tenant() {
    let server = TestServer::new("openai-voices-tenancy");
    let (status, created) = status_and_json(
        multipart(
            &server,
            "/v1/audio/voices",
            "a",
            &[("name", "Narrator"), ("consent", "This is my own voice.")],
            Some("audio_sample"),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{created}");
    let id = created["id"].as_str().unwrap().to_string();

    let (_, listed) =
        status_and_json(server.call(Method::GET, "/v1/audio/voices", "b").await).await;
    assert!(listed["data"].as_array().unwrap().is_empty(), "{listed}");
    assert!(listed["voices"].as_array().unwrap().is_empty(), "{listed}");
    let (_, names) = status_and_json(
        server
            .call(Method::GET, "/v1/audio/voices?names_only=true", "b")
            .await,
    )
    .await;
    assert_eq!(names["uploaded_voice_names"], json!([]));
    for target in [id.as_str(), "Narrator", "narrator"] {
        for method in [Method::GET, Method::DELETE] {
            assert_out_of_reach(
                &server,
                method,
                "/v1/audio/voices/{id}",
                "b",
                target,
                "Nobody",
            )
            .await;
        }
    }

    let (status, found) = status_and_json(
        server
            .call(Method::GET, "/v1/audio/voices/narrator", "a")
            .await,
    )
    .await;
    assert_eq!(
        (status, found["id"].as_str()),
        (StatusCode::OK, Some(id.as_str()))
    );
    let (status, found) = status_and_json(
        server
            .call(Method::GET, &format!("/v1/audio/voices/{id}"), "anonymous")
            .await,
    )
    .await;
    assert_eq!(
        (status, found["id"].as_str()),
        (StatusCode::OK, Some(id.as_str()))
    );
    let (_, listed) = status_and_json(
        server
            .call(Method::GET, "/v1/audio/voices", "anonymous")
            .await,
    )
    .await;
    assert!(listed["data"].as_array().unwrap().is_empty(), "{listed}");
    // The admin names only its own voices and the shared ones.
    let response = server
        .call(Method::GET, "/v1/audio/voices/Narrator", "anonymous")
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

/// `/v1/audio/voice_consents`: a consent is its tenant's; another tenant
/// can neither reach it nor make a voice with it, and deleting it revokes
/// only its own tenant's voices.
#[tokio::test]
async fn voice_consents_are_kept_per_tenant() {
    let server = TestServer::new("voice-consents-tenancy");
    let create_consent = |tenant: &'static str| {
        let server = &server;
        async move {
            let (status, consent) = status_and_json(
                multipart(
                    server,
                    "/v1/audio/voice_consents",
                    tenant,
                    &[("name", "Sam"), ("language", "en-US")],
                    Some("recording"),
                )
                .await,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{consent}");
            consent["id"].as_str().unwrap().to_string()
        }
    };
    let consent = create_consent("a").await;
    let missing = "cons_00000000000000000000000000000000";

    let (_, listed) = status_and_json(
        server
            .call(Method::GET, "/v1/audio/voice_consents", "b")
            .await,
    )
    .await;
    assert!(listed["data"].as_array().unwrap().is_empty(), "{listed}");
    for method in [Method::GET, Method::DELETE] {
        assert_out_of_reach(
            &server,
            method,
            "/v1/audio/voice_consents/{id}",
            "b",
            &consent,
            missing,
        )
        .await;
    }
    let rename = |tenant: &'static str, id: String| {
        let server = &server;
        async move {
            server
                .post_json(
                    &format!("/v1/audio/voice_consents/{id}"),
                    tenant,
                    json!({"name": "Renamed"}),
                )
                .await
                .status()
        }
    };
    assert_eq!(rename("b", consent.clone()).await, StatusCode::NOT_FOUND);
    // A voice is made only with a consent of its own tenant's: another
    // tenant's id is missing, never an attestation.
    let voice_with = |tenant: &'static str, consent: String| {
        let server = &server;
        async move {
            status_and_json(
                multipart(
                    server,
                    "/v1/audio/voices",
                    tenant,
                    &[("name", "Sam"), ("consent", &consent)],
                    Some("audio_sample"),
                )
                .await,
            )
            .await
        }
    };
    let (status, refused) = voice_with("b", consent.clone()).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{refused}");
    let (status, missing_answer) = voice_with("b", missing.to_string()).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        refused.to_string().replace(&consent, "{id}"),
        missing_answer.to_string().replace(missing, "{id}"),
    );

    // a's consent is intact and makes a's voice; b makes its own.
    let (status, kept) = status_and_json(
        server
            .call(
                Method::GET,
                &format!("/v1/audio/voice_consents/{consent}"),
                "a",
            )
            .await,
    )
    .await;
    assert_eq!(
        (status, kept["name"].as_str()),
        (StatusCode::OK, Some("Sam"))
    );
    let (status, a_voice) = voice_with("a", consent.clone()).await;
    assert_eq!(status, StatusCode::OK, "{a_voice}");
    assert_eq!(a_voice["consent"], consent.as_str());
    let b_consent = create_consent("b").await;
    let (status, b_voice) = voice_with("b", b_consent.clone()).await;
    assert_eq!(status, StatusCode::OK, "{b_voice}");
    // An older release let b's voice name a's consent; it is b's voice all
    // the same, and a's consent cannot revoke it.
    let legacy = server
        .state
        .saved_voice_store
        .create_voice(
            NewSavedVoice {
                name: "Legacy".to_string(),
                consent_id: Some(consent.clone()),
                permission_provenance: None,
                reference_text: Some("Hello there.".to_string()),
                reference_language: None,
                audio_mime_type: "audio/wav".to_string(),
                audio_filename: None,
                audio_bytes: wav(),
                source_route_kind: None,
                source_record_id: None,
                shared: false,
            },
            &scope("b"),
        )
        .await
        .unwrap();

    // The admin reaches a's consent by id but lists only its own.
    let response = server
        .call(
            Method::GET,
            &format!("/v1/audio/voice_consents/{consent}"),
            "anonymous",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let (_, listed) = status_and_json(
        server
            .call(Method::GET, "/v1/audio/voice_consents", "anonymous")
            .await,
    )
    .await;
    assert!(listed["data"].as_array().unwrap().is_empty(), "{listed}");

    let response = server
        .call(
            Method::DELETE,
            &format!("/v1/audio/voice_consents/{consent}"),
            "a",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let usable = |tenant: &'static str, id: String| {
        let server = &server;
        async move {
            let (status, voice) = status_and_json(
                server
                    .call(Method::GET, &format!("/v1/audio/voices/{id}"), tenant)
                    .await,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{voice}");
            voice["usable"].as_bool().unwrap()
        }
    };
    assert!(!usable("a", a_voice["id"].as_str().unwrap().to_string()).await);
    assert!(usable("b", b_voice["id"].as_str().unwrap().to_string()).await);
    assert!(usable("b", legacy.id).await);
}

/// Only an admin shares a voice. A shared voice is listed to and spoken by
/// every tenant, by id and by name, after the tenant's own names; only its
/// owner deletes it.
#[tokio::test]
async fn shared_voices_reach_every_tenant() {
    let server = TestServer::new("shared-voices");
    let mut shared_body = saved_voice_body("Host");
    shared_body["shared"] = json!(true);
    let (status, refused) = status_and_json(
        server
            .post_json("/v1/voices", "b", shared_body.clone())
            .await,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{refused}");
    let (status, refused) = status_and_json(
        multipart(
            &server,
            "/v1/audio/voices",
            "b",
            &[("name", "Host"), ("consent", "Mine."), ("shared", "true")],
            Some("audio_sample"),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{refused}");

    let (status, host) = status_and_json(
        server
            .post_json("/v1/voices", "anonymous", shared_body)
            .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{host}");
    assert_eq!(host["shared"], true);
    let host_id = host["id"].as_str().unwrap().to_string();
    let (status, private) = status_and_json(
        multipart(
            &server,
            "/v1/audio/voices",
            "anonymous",
            &[("name", "Private"), ("consent", "Mine.")],
            Some("audio_sample"),
        )
        .await,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{private}");
    assert!(private.get("shared").is_none(), "{private}");

    // Listed to another tenant, marked shared; the admin's own voice is not.
    let (_, listed) = status_and_json(server.call(Method::GET, "/v1/voices", "b").await).await;
    assert_eq!(
        listed_ids(&listed, "voices"),
        std::slice::from_ref(&host_id)
    );
    assert_eq!(listed["voices"][0]["shared"], true);
    let (_, listed) =
        status_and_json(server.call(Method::GET, "/v1/audio/voices", "b").await).await;
    assert_eq!(listed_ids(&listed, "data"), std::slice::from_ref(&host_id));
    assert_eq!(listed["data"][0]["shared"], true);
    for path in [
        format!("/v1/voices/{host_id}"),
        format!("/v1/voices/{host_id}/audio"),
        format!("/v1/audio/voices/{host_id}"),
        "/v1/audio/voices/host".to_string(),
    ] {
        let response = server.call(Method::GET, &path, "b").await;
        assert_eq!(response.status(), StatusCode::OK, "{path}");
    }

    // Only its owner deletes it.
    for path in [
        format!("/v1/voices/{host_id}"),
        format!("/v1/audio/voices/{host_id}"),
        "/v1/audio/voices/Host".to_string(),
    ] {
        let response = server.call(Method::DELETE, &path, "b").await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
    }
    let response = server
        .call(Method::GET, &format!("/v1/voices/{host_id}"), "b")
        .await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "the shared voice survives"
    );

    // Synthesis speaks it by id and by name; a tenant's own name wins.
    let by_id = speech_request(json!({"id": host_id}));
    let checked = validate_speech(&server.state, &VoiceScope::tenant(scope("c")), by_id)
        .await
        .expect("a shared voice by id");
    assert_eq!(
        checked.req.saved_voice_id.as_deref(),
        Some(host_id.as_str())
    );
    let checked = validate_speech(
        &server.state,
        &VoiceScope::tenant(scope("c")),
        speech_request(json!("host")),
    )
    .await
    .expect("a shared voice by name");
    assert_eq!(
        checked.req.saved_voice_id.as_deref(),
        Some(host_id.as_str())
    );
    let own = seed_voice(&server, "b", "HOST", false).await;
    let checked = validate_speech(
        &server.state,
        &VoiceScope::tenant(scope("b")),
        speech_request(json!("Host")),
    )
    .await
    .expect("b's own Host");
    assert_eq!(checked.req.saved_voice_id.as_deref(), Some(own.id.as_str()));
    let response = server.call(Method::GET, "/v1/audio/voices/host", "b").await;
    assert_eq!(read_json(response).await["id"], own.id.as_str());

    let response = server
        .call(
            Method::DELETE,
            &format!("/v1/voices/{host_id}"),
            "anonymous",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK, "its owner deletes it");
}

fn speech_request(voice: Value) -> SpeechRequest {
    serde_json::from_value(json!({
        "model": CLONING_MODEL,
        "input": "Hello.",
        "voice": voice,
        "response_format": "wav",
    }))
    .unwrap()
}

/// Tenant b cannot speak tenant a's voice through any route: by id it is
/// missing (`404`, before its permission is checked), and by name it is
/// a name b has no voice for. Checked where requests are validated, before
/// any model loads.
#[tokio::test]
async fn synthesis_resolves_only_the_callers_voices() {
    let server = TestServer::new("voice-synthesis-tenancy");
    let voice = seed_voice(&server, "a", "Narrator", false).await;
    let (a, b) = (
        VoiceScope::tenant(scope("a")),
        VoiceScope::tenant(scope("b")),
    );

    // `/v1/audio/speech`, by `voice.id` and by `saved_voice_id`, and the
    // first-party `/v1/text-to-speech`.
    for body in [
        json!({"model": CLONING_MODEL, "input": "Hello.", "voice": {"id": voice.id}}),
        json!({"model": CLONING_MODEL, "input": "Hello.", "saved_voice_id": voice.id}),
    ] {
        let (status, error) =
            status_and_json(server.post_json("/v1/audio/speech", "b", body).await).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{error}");
        assert_eq!(error["error"]["message"], "Saved voice not found");
    }
    let (status, error) = status_and_json(
        server
            .post_json(
                "/v1/text-to-speech",
                "b",
                json!({"model_id": CLONING_MODEL, "text": "Hello.", "saved_voice_id": voice.id}),
            )
            .await,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{error}");
    assert_eq!(error["error"]["message"], "Saved voice not found");
    let checked = validate_speech(&server.state, &a, speech_request(json!({"id": voice.id})))
        .await
        .expect("a speaks its own voice");
    assert_eq!(
        checked.req.saved_voice_id.as_deref(),
        Some(voice.id.as_str())
    );
    assert!(checked.req.reference_audio.is_some());

    // By name, a's voice is no voice of b's: b gets what any unknown name
    // gets.
    let Err(error) = validate_speech(&server.state, &b, speech_request(json!("Narrator"))).await
    else {
        panic!("b has no Narrator");
    };
    let Err(unknown) = validate_speech(&server.state, &b, speech_request(json!("Nobody"))).await
    else {
        panic!("nobody is unknown");
    };
    assert_eq!(
        (error.status, &error.message),
        (unknown.status, &unknown.message)
    );
    let checked = validate_speech(&server.state, &a, speech_request(json!("narrator")))
        .await
        .expect("a names its own voice");
    assert_eq!(
        checked.req.saved_voice_id.as_deref(),
        Some(voice.id.as_str())
    );

    // Out of reach is `404` before the permission check: a's revoked voice
    // is forbidden to a and missing to b.
    let consent = server
        .state
        .saved_voice_store
        .create_consent(
            NewVoiceConsent {
                name: "Sam".to_string(),
                language: "en".to_string(),
                recording_bytes: wav(),
                recording_mime_type: "audio/wav".to_string(),
                recording_filename: None,
            },
            &scope("a"),
        )
        .await
        .unwrap();
    let revoked = server
        .state
        .saved_voice_store
        .create_voice(
            NewSavedVoice {
                name: "Revoked".to_string(),
                consent_id: Some(consent.id.clone()),
                permission_provenance: None,
                reference_text: Some("Hello there.".to_string()),
                reference_language: None,
                audio_mime_type: "audio/wav".to_string(),
                audio_filename: None,
                audio_bytes: wav(),
                source_route_kind: None,
                source_record_id: None,
                shared: false,
            },
            &scope("a"),
        )
        .await
        .unwrap();
    assert!(server
        .state
        .saved_voice_store
        .delete_consent(&consent.id, &RecordScope::Tenant(scope("a")))
        .await
        .unwrap());
    let request = || speech_request(json!({"id": revoked.id}));
    let error = validate_speech(&server.state, &a, request())
        .await
        .err()
        .unwrap();
    assert_eq!(error.status, StatusCode::FORBIDDEN);
    let error = validate_speech(&server.state, &b, request())
        .await
        .err()
        .unwrap();
    assert_eq!(error.status, StatusCode::NOT_FOUND);
}

/// Realtime sessions speak the voices of the caller that opened them.
#[tokio::test]
async fn realtime_sessions_speak_only_the_callers_voices() {
    let server = TestServer::new("realtime-voice-tenancy");
    let voice = seed_voice(&server, "a", "Narrator", false).await;
    let shared = seed_voice(&server, "anonymous", "Host", true).await;
    let variant = |id: &str| izwi_core::parse_model_variant(id).expect("a model");
    let text = izwi_core::parse_chat_model_variant(Some(DEFAULT_TEXT_MODEL)).expect("a chat model");
    let profile = RealtimeProfile {
        id: "voices-test".to_string(),
        mode: ProfileMode::Modular {
            asr_model_id: DEFAULT_ASR_MODEL.to_string(),
            asr: variant(DEFAULT_ASR_MODEL),
            text_model_id: DEFAULT_TEXT_MODEL.to_string(),
            text,
            tts_model_id: CLONING_MODEL.to_string(),
            tts: variant(CLONING_MODEL),
        },
        default_voice: "marin".to_string(),
    };
    let (a, b) = (
        VoiceScope::tenant(scope("a")),
        VoiceScope::tenant(scope("b")),
    );
    let state = &server.state;

    let refused = resolve_custom_voice(state, &b.reach, &profile, &voice.id)
        .await
        .expect_err("b cannot speak a's voice");
    assert_eq!(refused, "Saved voice not found");
    let spoken = resolve_custom_voice(state, &a.reach, &profile, &voice.id)
        .await
        .expect("a speaks its own voice");
    assert!(spoken.reference_audio.is_some());
    assert!(resolve_named_voice(state, &b, &profile, "Narrator")
        .await
        .is_none());
    assert!(resolve_named_voice(state, &a, &profile, "Narrator")
        .await
        .is_some());
    assert!(resolve_custom_voice(state, &b.reach, &profile, &shared.id)
        .await
        .is_ok());
    assert!(resolve_named_voice(state, &b, &profile, "host")
        .await
        .is_some());
}

/// A single-user install's voices and consents (stored before records had
/// a tenant, so in scope `anonymous`) stay listed and usable by the local
/// anonymous principal.
#[tokio::test]
async fn an_existing_installs_voices_stay_visible_to_the_local_user() {
    let server = TestServer::new("voices-noop");
    let voice = seed_voice(&server, "anonymous", "Narrator", false).await;
    let consent = server
        .state
        .saved_voice_store
        .create_consent(
            NewVoiceConsent {
                name: "Sam".to_string(),
                language: "en".to_string(),
                recording_bytes: wav(),
                recording_mime_type: "audio/wav".to_string(),
                recording_filename: None,
            },
            &TenantScope::anonymous(),
        )
        .await
        .unwrap();

    let (_, listed) =
        status_and_json(server.call(Method::GET, "/v1/voices", "anonymous").await).await;
    assert_eq!(
        listed_ids(&listed, "voices"),
        std::slice::from_ref(&voice.id)
    );
    let (_, listed) = status_and_json(
        server
            .call(Method::GET, "/v1/audio/voices", "anonymous")
            .await,
    )
    .await;
    assert_eq!(listed_ids(&listed, "data"), std::slice::from_ref(&voice.id));
    let (_, listed) = status_and_json(
        server
            .call(Method::GET, "/v1/audio/voice_consents", "anonymous")
            .await,
    )
    .await;
    assert_eq!(
        listed_ids(&listed, "data"),
        std::slice::from_ref(&consent.id)
    );
    for path in [
        format!("/v1/voices/{}", voice.id),
        format!("/v1/voices/{}/audio", voice.id),
        "/v1/audio/voices/narrator".to_string(),
        format!("/v1/audio/voice_consents/{}", consent.id),
    ] {
        let response = server.call(Method::GET, &path, "anonymous").await;
        assert_eq!(response.status(), StatusCode::OK, "{path}");
    }
    let local = VoiceScope::tenant(TenantScope::anonymous());
    let checked = validate_speech(&server.state, &local, speech_request(json!("Narrator")))
        .await
        .expect("the local user speaks its voice by name");
    assert_eq!(
        checked.req.saved_voice_id.as_deref(),
        Some(voice.id.as_str())
    );
}
