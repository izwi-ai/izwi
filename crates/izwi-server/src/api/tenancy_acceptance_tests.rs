//! Cross-family acceptance for tenant-scoped records: tenant b walks every
//! first-party record route with tenant a's ids (one record or more per
//! family, seeded through the stores where a create needs a model) and gets
//! the same `404` as for an id that names nothing, and cannot speak a's
//! voice by id or by name. a's records are intact afterwards. It runs on a
//! server reached directly and on one behind a gateway that signs each
//! caller's identity.

use std::time::Duration;

use axum::http::{Method, StatusCode};
use izwi_core::audio::{AudioEncoder, AudioFormat};
use izwi_hooks::TenantScope;
use serde_json::{json, Value};

use crate::api::chat::tenancy_tests::{seed_exchange, MODEL as CHAT_MODEL};
use crate::api::media::tenancy_tests::upload as upload_media;
use crate::api::openai::files::tests::{bytes, TestServer};
use crate::api::saved_voices::tenancy_tests::{seed_voice, CLONING_MODEL};
use crate::api::speech_history::tenancy_tests::{seed_job, seed_record, DRAMA3};
use crate::api::transcription::tenancy_tests::{seed_diarization, seed_transcription};
use crate::api::voice::tenancy_tests::{seed_observation, seed_turn};
use crate::saved_voice_store::NewVoiceConsent;
use crate::speech_history_store::SpeechRouteKind;
use crate::voice_store::CreateVoiceSessionRequest;

/// An id no record has.
const MISSING_ID: &str = "00000000-0000-4000-8000-000000000000";
/// A Studio model whose built-in voice needs no saved voice.
const STUDIO_MODEL: &str = "Kokoro-82M";

fn wav() -> Vec<u8> {
    let tone: Vec<f32> = (0..1_600)
        .map(|index| (index as f32 * 220.0 * std::f32::consts::TAU / 16_000.0).sin() * 0.3)
        .collect();
    AudioEncoder::new(16_000, 1)
        .encode(&tone, AudioFormat::Wav)
        .expect("wav")
}

/// One request of tenant b's that names a record of a's: `method` on
/// `path`, where `{id}` stands for `id` in the path and in `body`.
struct Probe {
    method: Method,
    path: String,
    body: Option<Value>,
    id: String,
    /// An id of the same form that names nothing.
    missing: String,
    /// The answer must be `404`; otherwise it need only equal the answer
    /// for `missing`.
    not_found: bool,
}

impl Probe {
    fn new(method: Method, path: impl Into<String>, body: Option<Value>, id: &str) -> Self {
        Self {
            method,
            path: path.into(),
            body,
            id: id.to_string(),
            missing: MISSING_ID.to_string(),
            not_found: true,
        }
    }

    fn missing(mut self, missing: &str) -> Self {
        self.missing = missing.to_string();
        self
    }

    /// The answer a request gets for an unknown name, whatever it is.
    fn like_an_unknown_name(mut self) -> Self {
        self.not_found = false;
        self
    }
}

/// The status and body `tenant` gets for `probe` with `{id}` standing for
/// `id`; the id reads `{id}` in the answer. Never waits on the owner's work.
async fn answer(server: &TestServer, tenant: &str, probe: &Probe, id: &str) -> (StatusCode, Value) {
    let path = probe.path.replace("{id}", id);
    let body = probe
        .body
        .as_ref()
        .map(|body| serde_json::from_str::<Value>(&body.to_string().replace("{id}", id)).unwrap());
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        server.send_json(probe.method.clone(), &path, tenant, body.as_ref()),
    )
    .await
    .unwrap_or_else(|_| panic!("{} {path} for {tenant} waited", probe.method));
    let status = response.status();
    let text = String::from_utf8(bytes(response).await).unwrap();
    let text = text.replace(id, "{id}");
    (
        status,
        serde_json::from_str(&text).unwrap_or(Value::String(text)),
    )
}

/// b's request for a's record answers exactly as one for a missing record.
async fn assert_out_of_reach(server: &TestServer, probe: &Probe) {
    let reached = answer(server, "b", probe, &probe.id).await;
    let route = format!("{} {}", probe.method, probe.path);
    if probe.not_found {
        assert_eq!(reached.0, StatusCode::NOT_FOUND, "{route}: {}", reached.1);
    } else {
        assert!(reached.0.is_client_error(), "{route}: {reached:?}");
    }
    assert_eq!(
        reached,
        answer(server, "b", probe, &probe.missing).await,
        "{route}: a's record answers like a missing one"
    );
}

/// `tenant`'s JSON request that must succeed; its answer.
async fn ok(server: &TestServer, method: Method, path: &str, tenant: &str, body: Value) -> Value {
    let response = server
        .send_json(method.clone(), path, tenant, Some(&body))
        .await;
    let status = response.status();
    let body: Value = serde_json::from_slice(&bytes(response).await).unwrap_or(Value::Null);
    assert!(status.is_success(), "{method} {path} for {tenant}: {body}");
    body
}

fn id_of(value: &Value) -> String {
    value["id"].as_str().expect("an id").to_string()
}

/// Tenant a's records of every family, the probes b sends for them, and
/// the paths a reads them back at.
struct Seeded {
    probes: Vec<Probe>,
    owner_reads: Vec<String>,
    /// a's chat thread is busy with a turn while b walks.
    _turn: tokio::sync::OwnedMutexGuard<()>,
}

async fn seed(server: &TestServer) -> Seeded {
    let a = TenantScope::for_tenant("a");
    let state = &server.state;
    let mut probes = Vec::new();
    let mut owner_reads = Vec::new();
    let empty = json!({});

    // Saved voices and consents, and synthesis with a's voice.
    let voice = seed_voice(server, "a", "Narrator", false).await;
    let consent = state
        .saved_voice_store
        .create_consent(
            NewVoiceConsent {
                name: "Sam".to_string(),
                language: "en".to_string(),
                recording_bytes: wav(),
                recording_mime_type: "audio/wav".to_string(),
                recording_filename: None,
            },
            &a,
        )
        .await
        .expect("consent");
    let no_voice = "00000000-0000-0000-0000-000000000000";
    for (method, path) in [
        (Method::GET, "/v1/voices/{id}"),
        (Method::GET, "/v1/voices/{id}/audio"),
        (Method::DELETE, "/v1/voices/{id}"),
        (Method::GET, "/v1/audio/voices/{id}"),
        (Method::DELETE, "/v1/audio/voices/{id}"),
    ] {
        probes.push(Probe::new(method, path, None, &voice.id).missing(no_voice));
    }
    probes
        .push(Probe::new(Method::GET, "/v1/audio/voices/{id}", None, "Narrator").missing("Nobody"));
    let no_consent = "cons_00000000000000000000000000000000";
    for (method, body) in [
        (Method::GET, None),
        (Method::POST, Some(json!({"name": "Renamed"}))),
        (Method::DELETE, None),
    ] {
        probes.push(
            Probe::new(method, "/v1/audio/voice_consents/{id}", body, &consent.id)
                .missing(no_consent),
        );
    }
    for (path, body) in [
        (
            "/v1/audio/speech",
            json!({"model": CLONING_MODEL, "input": "Hello.", "voice": {"id": "{id}"}}),
        ),
        (
            "/v1/audio/speech",
            json!({"model": CLONING_MODEL, "input": "Hello.", "saved_voice_id": "{id}"}),
        ),
        (
            "/v1/text-to-speech",
            json!({"model_id": CLONING_MODEL, "text": "Hello.", "saved_voice_id": "{id}"}),
        ),
    ] {
        probes.push(Probe::new(Method::POST, path, Some(body), &voice.id).missing(no_voice));
    }
    // By name, a's voice is no voice of b's: b gets what any name it has no
    // voice for gets, so the name tells it nothing.
    probes.push(
        Probe::new(
            Method::POST,
            "/v1/audio/speech",
            Some(json!({"model": CLONING_MODEL, "input": "Hello.", "voice": "{id}"})),
            "Narrator",
        )
        .missing("Nobody")
        .like_an_unknown_name(),
    );
    owner_reads.push(format!("/v1/voices/{}", voice.id));
    owner_reads.push(format!("/v1/audio/voice_consents/{}", consent.id));

    // Media uploads and files.
    let media = upload_media(server, "a", &wav(), "audio/wav").await;
    let no_media = "generated/media/shared-name/missing.wav";
    for key in [&media["path"], &media["canonical_path"]] {
        let key = key.as_str().expect("a media key");
        for method in [Method::GET, Method::DELETE] {
            probes.push(Probe::new(method, "/v1/media/{id}", None, key).missing(no_media));
        }
    }
    owner_reads.push(format!("/v1/media/{}", media["path"].as_str().unwrap()));
    let file = server
        .upload_ok("a", "user_data", "notes.jsonl", b"{\"secret\":1}\n")
        .await;
    let no_file = "file-00000000000000000000000000000000";
    for (method, path) in [
        (Method::GET, "/v1/files/{id}"),
        (Method::GET, "/v1/files/{id}/content"),
        (Method::DELETE, "/v1/files/{id}"),
    ] {
        probes.push(Probe::new(method, path, None, &file).missing(no_file));
    }
    owner_reads.push(format!("/v1/files/{file}"));

    // Transcriptions and diarizations, on their own and the unified routes.
    let transcription = seed_transcription(server, &a, "a-secret").await;
    for suffix in ["", "?job_kind=transcription"] {
        let member = format!("/v1/speech-to-text/jobs/{{id}}{suffix}");
        probes.push(Probe::new(Method::GET, &member, None, &transcription.id));
        probes.push(Probe::new(
            Method::GET,
            format!("/v1/speech-to-text/jobs/{{id}}/audio{suffix}"),
            None,
            &transcription.id,
        ));
        for action in ["reruns", "cancel", "summary/regenerate"] {
            probes.push(Probe::new(
                Method::POST,
                format!("/v1/speech-to-text/jobs/{{id}}/{action}{suffix}"),
                Some(empty.clone()),
                &transcription.id,
            ));
        }
        probes.push(Probe::new(Method::DELETE, &member, None, &transcription.id));
    }
    probes.push(Probe::new(
        Method::PATCH,
        "/v1/speech-to-text/jobs/{id}",
        Some(json!({"speaker_name_overrides": {}})),
        &transcription.id,
    ));
    owner_reads.push(format!("/v1/speech-to-text/jobs/{}", transcription.id));
    let diarization = seed_diarization(server, &a).await;
    let rename = json!({"speaker_name_overrides": {"SPEAKER_00": "Mallory"}});
    for (member, audio, actions) in [
        (
            "/v1/diarizations/{id}",
            "/v1/diarizations/{id}/audio",
            "/v1/diarizations/{id}/",
        ),
        (
            "/v1/speech-to-text/jobs/{id}?job_kind=diarization",
            "/v1/speech-to-text/jobs/{id}/audio?job_kind=diarization",
            "/v1/speech-to-text/jobs/{id}/",
        ),
        (
            "/v1/speech-to-text/jobs/{id}",
            "/v1/speech-to-text/jobs/{id}/audio",
            "/v1/speech-to-text/jobs/{id}/",
        ),
    ] {
        let query = member.split_once('?').map(|(_, query)| format!("?{query}"));
        probes.push(Probe::new(Method::GET, member, None, &diarization.id));
        probes.push(Probe::new(Method::GET, audio, None, &diarization.id));
        for method in [Method::PATCH, Method::PUT] {
            probes.push(Probe::new(
                method,
                member,
                Some(rename.clone()),
                &diarization.id,
            ));
        }
        for action in ["reruns", "cancel", "summary/regenerate"] {
            let path = format!("{actions}{action}{}", query.as_deref().unwrap_or(""));
            probes.push(Probe::new(
                Method::POST,
                path,
                Some(empty.clone()),
                &diarization.id,
            ));
        }
        probes.push(Probe::new(Method::DELETE, member, None, &diarization.id));
    }
    owner_reads.push(format!("/v1/diarizations/{}", diarization.id));

    // Speech history (text-to-speech, voice designs, voice clones), its
    // journal, its takes and the durable job behind it.
    let mut speech = Vec::new();
    for (family, kind) in [
        ("text-to-speech", SpeechRouteKind::TextToSpeech),
        ("voice-designs", SpeechRouteKind::VoiceDesign),
        ("voice-clones", SpeechRouteKind::VoiceCloning),
    ] {
        let record = seed_record(server, &a, kind, STUDIO_MODEL, "a-secret speech", None).await;
        let member = format!("/v1/{family}/{{id}}");
        probes.push(Probe::new(Method::GET, &member, None, &record.id));
        for audio in ["audio", "audio?download=true", "audio?format=mp3"] {
            let path = format!("/v1/{family}/{{id}}/{audio}");
            probes.push(Probe::new(Method::GET, path, None, &record.id));
        }
        probes.push(Probe::new(Method::DELETE, &member, None, &record.id));
        owner_reads.push(format!("/v1/{family}/{}", record.id));
        speech.push(record);
    }
    let tts = &speech[0];
    probes.push(Probe::new(
        Method::POST,
        "/v1/text-to-speech/{id}/cancel",
        Some(empty.clone()),
        &tts.id,
    ));
    probes.push(Probe::new(
        Method::GET,
        "/v1/text-to-speech/{id}/events",
        None,
        &tts.id,
    ));
    let take = seed_record(
        server,
        &a,
        SpeechRouteKind::TextToSpeech,
        DRAMA3,
        "a take",
        None,
    )
    .await;
    probes.push(Probe::new(
        Method::POST,
        "/v1/text-to-speech",
        Some(json!({
            "model_id": DRAMA3,
            "text": "hello world.",
            "seed": 1,
            "previous_take_ids": ["{id}"],
        })),
        &take.id,
    ));
    let job = seed_job(server, &a, &tts.id).await;
    for (method, path) in [
        (Method::GET, "/v1/jobs/{id}"),
        (Method::GET, "/v1/jobs/{id}/artifacts"),
        (Method::POST, "/v1/jobs/{id}/cancel"),
        (Method::POST, "/v1/jobs/{id}/retry"),
    ] {
        probes.push(Probe::new(method, path, None, &job.id));
    }
    owner_reads.push(format!("/v1/jobs/{}", job.id));

    // Chat threads and their messages.
    let thread = state
        .chat_store
        .create_thread_with_system_prompt(
            Some("Secret plans".to_string()),
            None,
            Some("Secret prompt".to_string()),
            &a,
        )
        .await
        .expect("thread");
    let (question, reply) =
        seed_exchange(server, &a, &thread.id, "Secret question", "Secret answer").await;
    let send = json!({"model": CHAT_MODEL, "content": "Mine"});
    for (method, path, body) in [
        (Method::GET, "/v1/chat/threads/{id}".to_string(), None),
        (
            Method::PATCH,
            "/v1/chat/threads/{id}".to_string(),
            Some(json!({"title": "Mine", "system_prompt": "Mine"})),
        ),
        (Method::DELETE, "/v1/chat/threads/{id}".to_string(), None),
        (
            Method::GET,
            "/v1/chat/threads/{id}/messages".to_string(),
            None,
        ),
        (
            Method::POST,
            "/v1/chat/threads/{id}/messages".to_string(),
            Some(send.clone()),
        ),
        (
            Method::POST,
            "/v1/chat/threads/{id}/title".to_string(),
            Some(empty.clone()),
        ),
        (
            Method::PATCH,
            format!("/v1/chat/threads/{{id}}/messages/{}", question.id),
            Some(send),
        ),
        (
            Method::DELETE,
            format!("/v1/chat/threads/{{id}}/messages/{}", reply.id),
            None,
        ),
        (
            Method::POST,
            format!("/v1/chat/threads/{{id}}/messages/{}/regenerate", reply.id),
            Some(json!({"model": CHAT_MODEL})),
        ),
    ] {
        probes.push(Probe::new(method, path, body, &thread.id));
    }
    owner_reads.push(format!("/v1/chat/threads/{}", thread.id));

    // The voice agent: a's profile, session, turns and observations.
    let profile = state
        .voice_store
        .get_or_create_profile(&a)
        .await
        .expect("profile");
    let session = state
        .voice_store
        .create_session(
            CreateVoiceSessionRequest {
                profile_id: profile.id.clone(),
                mode: "modular".to_string(),
                system_prompt: "Secret prompt".to_string(),
            },
            &a,
        )
        .await
        .expect("voice session");
    seed_turn(server, &a, &session.id, "Secret words").await;
    let observation = seed_observation(server, &a, "User is called Ada").await;
    for (method, path, body) in [
        (Method::GET, "/v1/voice/sessions/{id}", None),
        (Method::GET, "/v1/voice/sessions/{id}/turns", None),
        (
            Method::PATCH,
            "/v1/voice/sessions/{id}",
            Some(json!({"system_prompt": "Mine now"})),
        ),
        (
            Method::PATCH,
            "/v1/voice/sessions/{id}",
            Some(json!({"ended": true})),
        ),
        (Method::POST, "/v1/voice/sessions/{id}/end", None),
        (Method::GET, "/v1/voice/sessions/{id}/export", None),
        (
            Method::GET,
            "/v1/voice/sessions/{id}/export?format=text",
            None,
        ),
        (Method::DELETE, "/v1/voice/sessions/{id}", None),
    ] {
        probes.push(Probe::new(method, path, body, &session.id));
    }
    probes.push(Probe::new(
        Method::DELETE,
        "/v1/voice/observations/{id}",
        None,
        &observation,
    ));
    probes.push(Probe::new(
        Method::POST,
        "/v1/voice/sessions",
        Some(json!({"profile_id": "{id}"})),
        &profile.id,
    ));
    owner_reads.push(format!("/v1/voice/sessions/{}", session.id));

    // Studio: a project with every kind of child, and a folder. A Studio
    // project needs no model to be made, so a makes it through its routes.
    let project = ok(
        server,
        Method::POST,
        "/v1/studio/projects",
        "a",
        json!({
            "model_id": STUDIO_MODEL,
            "speaker": "af_heart",
            "source_text": "a-secret opening.\n\nA closing line.",
        }),
    )
    .await;
    let project_id = id_of(&project);
    let project_path = format!("/v1/studio/projects/{project_id}");
    let first = id_of(&project["segments"][0]);
    let second = id_of(&project["segments"][1]);
    let folder = id_of(
        &ok(
            server,
            Method::POST,
            "/v1/studio/folders",
            "a",
            json!({"name": "a-secret folder"}),
        )
        .await,
    );
    ok(
        server,
        Method::PATCH,
        &format!("{project_path}/meta"),
        "a",
        json!({"folder_id": folder, "tags": ["a-tag"]}),
    )
    .await;
    let rule = id_of(
        &ok(
            server,
            Method::POST,
            &format!("{project_path}/pronunciations"),
            "a",
            json!({"source_text": "zzz", "replacement_text": "zed"}),
        )
        .await,
    );
    let snapshot = id_of(
        &ok(
            server,
            Method::POST,
            &format!("{project_path}/snapshots"),
            "a",
            json!({"label": "draft"}),
        )
        .await,
    );
    let render = id_of(
        &ok(
            server,
            Method::POST,
            &format!("{project_path}/render-jobs"),
            "a",
            json!({}),
        )
        .await,
    );
    let project_routes: Vec<(Method, String, Option<Value>)> = vec![
        (Method::GET, String::new(), None),
        (
            Method::PATCH,
            String::new(),
            Some(json!({"name": "b's now"})),
        ),
        (Method::DELETE, String::new(), None),
        (Method::GET, "/audio".into(), None),
        (
            Method::GET,
            format!("/audio?segment_ids={first}&download=true"),
            None,
        ),
        (Method::GET, "/meta".into(), None),
        (
            Method::PATCH,
            "/meta".into(),
            Some(json!({"tags": ["b-tag"]})),
        ),
        (Method::GET, "/pronunciations".into(), None),
        (
            Method::POST,
            "/pronunciations".into(),
            Some(json!({"source_text": "a", "replacement_text": "b"})),
        ),
        (Method::DELETE, format!("/pronunciations/{rule}"), None),
        (Method::GET, "/snapshots".into(), None),
        (Method::POST, "/snapshots".into(), Some(json!({}))),
        (
            Method::POST,
            format!("/snapshots/{snapshot}/restore"),
            Some(json!({})),
        ),
        (Method::GET, "/render-jobs".into(), None),
        (Method::POST, "/render-jobs".into(), Some(json!({}))),
        (
            Method::PATCH,
            format!("/render-jobs/{render}"),
            Some(json!({"status": "cancelled"})),
        ),
        (Method::GET, format!("/segments/{first}"), None),
        (
            Method::PATCH,
            format!("/segments/{first}"),
            Some(json!({"text": "b's words"})),
        ),
        (Method::DELETE, format!("/segments/{first}"), None),
        (
            Method::POST,
            "/segments".into(),
            Some(json!({"text": "b's words"})),
        ),
        (
            Method::POST,
            format!("/segments/{first}/split"),
            Some(json!({"before_text": "a", "after_text": "b"})),
        ),
        (
            Method::POST,
            format!("/segments/{first}/merge-next"),
            Some(json!({})),
        ),
        (
            Method::PATCH,
            "/segments/reorder".into(),
            Some(json!({"ordered_segment_ids": [second, first]})),
        ),
        (
            Method::POST,
            "/segments/bulk-delete".into(),
            Some(json!({"segment_ids": [first]})),
        ),
        (
            Method::POST,
            format!("/segments/{first}/render"),
            Some(json!({})),
        ),
        (Method::GET, format!("/segments/{first}/audio"), None),
    ];
    for (method, suffix, body) in project_routes {
        let path = format!("/v1/studio/projects/{{id}}{suffix}");
        probes.push(Probe::new(method, path, body, &project_id));
    }
    // a's folder is no folder of b's: b can neither file its own project
    // in it nor nest a folder under it.
    let b_project = id_of(
        &ok(
            server,
            Method::POST,
            "/v1/studio/projects",
            "b",
            json!({"model_id": STUDIO_MODEL, "speaker": "af_heart", "source_text": "b's."}),
        )
        .await,
    );
    probes.push(Probe::new(
        Method::PATCH,
        format!("/v1/studio/projects/{b_project}/meta"),
        Some(json!({"folder_id": "{id}"})),
        &folder,
    ));
    probes.push(Probe::new(
        Method::POST,
        "/v1/studio/folders",
        Some(json!({"name": "nested", "parent_id": "{id}"})),
        &folder,
    ));
    owner_reads.push(project_path);
    owner_reads.push(format!("/v1/chat/threads/{}/messages", thread.id));

    Seeded {
        probes,
        owner_reads,
        // No request of b's may wait on a's running turn.
        _turn: state.chat_store.lock_turn(&thread.id).await,
    }
}

/// What a reads at each of `paths`: every one must answer `200`.
async fn owner_reads(server: &TestServer, paths: &[String]) -> Vec<(String, Vec<u8>)> {
    let mut answers = Vec::new();
    for path in paths {
        let response = server.call(Method::GET, path, "a").await;
        assert_eq!(response.status(), StatusCode::OK, "a reads {path}");
        answers.push((path.clone(), bytes(response).await));
    }
    answers
}

/// b reaches none of a's records, and a reads every one of them exactly as
/// before b's walk: nothing was changed, cancelled or deleted for b.
async fn walk(server: TestServer) {
    let seeded = seed(&server).await;
    assert!(seeded.probes.len() > 100, "{} probes", seeded.probes.len());
    let before = owner_reads(&server, &seeded.owner_reads).await;
    for probe in &seeded.probes {
        assert_out_of_reach(&server, probe).await;
    }
    assert_eq!(owner_reads(&server, &seeded.owner_reads).await, before);
}

/// Tenants reaching the server directly.
#[tokio::test]
async fn no_tenant_reaches_another_tenants_records() {
    walk(TestServer::new("tenancy-acceptance")).await;
}

/// Tenants whose requests a gateway relays with a signed identity.
#[tokio::test]
async fn no_tenant_reaches_another_tenants_records_through_a_gateway() {
    walk(TestServer::behind_gateway(
        "tenancy-acceptance-gateway",
        true,
    ))
    .await;
}
