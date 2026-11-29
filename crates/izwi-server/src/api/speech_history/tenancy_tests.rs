//! Speech history records (text-to-speech, voice designs, voice clones)
//! through the router: a tenant lists, searches and reaches only its own
//! records, their audio, journals, jobs and takes; another tenant's answer
//! the same `404` as an id that names nothing, and nothing is cancelled or
//! deleted for it; an admin reaches every tenant's record by id but lists
//! only its own. A durable job's record, input and job are its tenant's,
//! and its stage acts for that tenant.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use izwi_core::audio::{AudioEncoder, AudioFormat};
use izwi_core::{SpeechChunkTurn, SpeechFrameCodes};
use izwi_hooks::TenantScope;
use sea_orm::ConnectionTrait;
use serde_json::{json, Value};

use crate::api::openai::files::tests::{bytes, TestServer};
use crate::batch_runtime::store::NewRuntimeJob;
use crate::batch_runtime::types::{RuntimeJob, RuntimeJobKind, RuntimeJobStatus};
use crate::db::{raw, StoreDatabase};
use crate::saved_voice_store::{NewSavedVoice, SavedVoice};
use crate::speech_history_store::{
    NewSpeechHistoryRecord, SpeechHistoryProcessingStatus, SpeechHistoryRecord, SpeechRouteKind,
};
use crate::tenancy::RecordScope;

/// An id no record has.
const MISSING_ID: &str = "00000000-0000-4000-8000-000000000000";
pub(crate) const DRAMA3: &str = "FishAudio-Drama-3";

fn wav() -> Vec<u8> {
    let tone: Vec<f32> = (0..2_400)
        .map(|index| (index as f32 * 220.0 * std::f32::consts::TAU / 24_000.0).sin() * 0.3)
        .collect();
    AudioEncoder::new(24_000, 1)
        .encode(&tone, AudioFormat::Wav)
        .expect("wav")
}

/// A finished record of `route_kind` saying `input` with `model`.
pub(crate) async fn seed_record(
    server: &TestServer,
    owner: &TenantScope,
    route_kind: SpeechRouteKind,
    model: &str,
    input: &str,
    saved_voice_id: Option<&str>,
) -> SpeechHistoryRecord {
    server
        .state
        .speech_history_store
        .create_record(
            NewSpeechHistoryRecord {
                stop_reason: None,
                route_kind,
                processing_status: SpeechHistoryProcessingStatus::Ready,
                processing_error: None,
                model_id: Some(model.to_string()),
                speaker: None,
                language: None,
                saved_voice_id: saved_voice_id.map(str::to_string),
                speed: None,
                input_text: input.to_string(),
                voice_description: None,
                reference_text: None,
                generation_time_ms: 10.0,
                audio_duration_secs: Some(0.1),
                rtf: Some(0.1),
                tokens_generated: Some(3),
                audio_mime_type: "audio/wav".to_string(),
                audio_filename: Some("speech.wav".to_string()),
                audio_bytes: wav(),
                take: Default::default(),
            },
            owner,
        )
        .await
        .expect("speech record")
}

async fn seed_voice(server: &TestServer, owner: &TenantScope, name: &str) -> SavedVoice {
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
                shared: false,
            },
            owner,
        )
        .await
        .expect("saved voice")
}

/// A queued speech job of `owner`'s for record `record_id`, as durable
/// acceptance leaves one.
pub(crate) async fn seed_job(
    server: &TestServer,
    owner: &TenantScope,
    record_id: &str,
) -> RuntimeJob {
    server
        .state
        .batch_runtime_store
        .create_job(NewRuntimeJob {
            job_kind: RuntimeJobKind::TtsSpeech,
            status: RuntimeJobStatus::Queued,
            priority: 0,
            model_id: Some("Kokoro-82M".to_string()),
            capability: Some("tts".to_string()),
            route_record_kind: Some("text_to_speech".to_string()),
            route_record_id: Some(record_id.to_string()),
            input_media_asset_id: None,
            input_text_asset_id: None,
            request_json: json!({
                "tenant_key": owner.key(),
                "route_kind": "text_to_speech",
                "model_id": "Kokoro-82M",
                "input_text": "hello",
                "request": {},
            }),
            model_snapshot_json: json!({"version": 1}),
            retry_policy_json: json!({}),
            max_attempts: 1,
            idempotency_key: None,
            correlation_id: None,
        })
        .await
        .expect("speech job")
}

/// `tenant`'s `method` on `path`, with a JSON `body` when given.
async fn request(
    server: &TestServer,
    method: Method,
    path: &str,
    tenant: &str,
    body: Option<&Value>,
) -> axum::response::Response {
    let builder = Request::builder()
        .method(method)
        .uri(path)
        .header("x-test-tenant", tenant);
    let request = match body {
        Some(body) => builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string())),
        None => builder.body(Body::empty()),
    };
    server.send(request.unwrap()).await
}

async fn status(server: &TestServer, method: Method, path: &str, tenant: &str) -> StatusCode {
    request(server, method, path, tenant, None).await.status()
}

/// The status and body `tenant` gets for `method` on `route` with `{id}`
/// standing for `id`, in the path and in `body`; the id reads `{id}` in
/// the answer.
async fn answer(
    server: &TestServer,
    method: Method,
    route: &str,
    body: Option<&Value>,
    tenant: &str,
    id: &str,
) -> (StatusCode, Value) {
    let path = route.replace("{id}", id);
    let body = body
        .map(|body| serde_json::from_str::<Value>(&body.to_string().replace("{id}", id)).unwrap());
    let response = request(server, method, &path, tenant, body.as_ref()).await;
    let status = response.status();
    let text = String::from_utf8(bytes(response).await).unwrap();
    (
        status,
        serde_json::from_str(&text.replace(id, "{id}")).unwrap(),
    )
}

/// `tenant`'s `method` on `route` (`{id}` standing for `id`) answers the
/// same `404` as it does for an id that names nothing.
async fn assert_out_of_reach(
    server: &TestServer,
    method: Method,
    route: &str,
    body: Option<&Value>,
    tenant: &str,
    id: &str,
) {
    let out_of_reach = answer(server, method.clone(), route, body, tenant, id).await;
    assert_eq!(
        out_of_reach.0,
        StatusCode::NOT_FOUND,
        "{method} {route} for {tenant}: {}",
        out_of_reach.1
    );
    assert_eq!(
        out_of_reach,
        answer(server, method.clone(), route, body, tenant, MISSING_ID).await,
        "{method} {route} for {tenant}: out of reach answers like a missing id"
    );
}

/// The ids and total `tenant`'s list at `path` answers.
async fn listed(server: &TestServer, tenant: &str, path: &str) -> (Vec<String>, u64) {
    let response = request(server, Method::GET, path, tenant, None).await;
    assert_eq!(response.status(), StatusCode::OK, "{tenant} lists {path}");
    let body: Value = serde_json::from_slice(&bytes(response).await).unwrap();
    let ids = body["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| record["id"].as_str().unwrap().to_string())
        .collect();
    (ids, body["total"].as_u64().unwrap())
}

/// The value of `column` on the row `id` of `table`.
async fn column(server: &TestServer, table: &str, column: &str, id: &str) -> Option<String> {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    let row = db
        .query_one_raw(
            raw::statement(
                db,
                format!("SELECT {column} FROM {table} WHERE id = ?1"),
                vec![id.into()],
            )
            .unwrap(),
        )
        .await
        .unwrap()
        .expect("row");
    row.try_get_by_index(0).unwrap()
}

/// Tenant b neither lists, counts, searches nor reaches tenant a's speech
/// records by any route: member, audio (as stored and transcoded), delete,
/// cancel, the durable journal (`/events`, which answered `403`), the job
/// behind it, and `previous_take_ids`. Nothing is cancelled or deleted for
/// b; a's records are intact and a reaches every route; the admin reaches
/// them by id without listing them, and continues only its own takes. A
/// search never matches another tenant's voice name through a record that
/// names its id.
#[tokio::test]
async fn speech_records_stay_with_their_tenant() {
    let server = TestServer::new("tts-tenancy");
    let a = TenantScope::for_tenant("a");
    let b = TenantScope::for_tenant("b");
    let voice = seed_voice(&server, &a, "Zelda").await;
    let tts = seed_record(
        &server,
        &a,
        SpeechRouteKind::TextToSpeech,
        "Kokoro-82M",
        "a-secret speech",
        Some(&voice.id),
    )
    .await;
    assert_eq!(tts.tenant_scope, a.as_str());
    let design = seed_record(
        &server,
        &a,
        SpeechRouteKind::VoiceDesign,
        "Kokoro-82M",
        "a-secret design",
        None,
    )
    .await;
    let clone = seed_record(
        &server,
        &a,
        SpeechRouteKind::VoiceCloning,
        "Kokoro-82M",
        "a-secret clone",
        None,
    )
    .await;
    let take = seed_record(
        &server,
        &a,
        SpeechRouteKind::TextToSpeech,
        DRAMA3,
        "a-secret take",
        None,
    )
    .await;
    let job = seed_job(&server, &a, &tts.id).await;
    // b's own record names a's voice by id (as a voice later made private
    // leaves it); b's search must not match that voice's name.
    let b_record = seed_record(
        &server,
        &b,
        SpeechRouteKind::TextToSpeech,
        "Kokoro-82M",
        "b words",
        Some(&voice.id),
    )
    .await;

    assert_eq!(
        listed(&server, "b", "/v1/text-to-speech").await,
        (vec![b_record.id.clone()], 1)
    );
    for list in ["/v1/voice-designs", "/v1/voice-clones"] {
        assert_eq!(listed(&server, "b", list).await, (Vec::new(), 0), "{list}");
    }
    for query in ["q=a-secret", "q=Zelda", "voice_kind=saved&q=zelda"] {
        assert_eq!(
            listed(&server, "b", &format!("/v1/text-to-speech?{query}")).await,
            (Vec::new(), 0),
            "no search hit or count leaks a's text or voice name ({query})"
        );
    }

    for (family, id) in [
        ("text-to-speech", &tts.id),
        ("voice-designs", &design.id),
        ("voice-clones", &clone.id),
    ] {
        let member = format!("/v1/{family}/{{id}}");
        assert_out_of_reach(&server, Method::GET, &member, None, "b", id).await;
        for audio in ["audio", "audio?download=true", "audio?format=mp3"] {
            let route = format!("/v1/{family}/{{id}}/{audio}");
            assert_out_of_reach(&server, Method::GET, &route, None, "b", id).await;
        }
        assert_out_of_reach(&server, Method::DELETE, &member, None, "b", id).await;
    }
    assert_out_of_reach(
        &server,
        Method::POST,
        "/v1/text-to-speech/{id}/cancel",
        Some(&json!({})),
        "b",
        &tts.id,
    )
    .await;
    assert_out_of_reach(
        &server,
        Method::GET,
        "/v1/text-to-speech/{id}/events",
        None,
        "b",
        &tts.id,
    )
    .await;
    let continue_take = json!({
        "model_id": DRAMA3,
        "text": "hello world.",
        "seed": 1,
        "previous_take_ids": ["{id}"],
    });
    assert_out_of_reach(
        &server,
        Method::POST,
        "/v1/text-to-speech",
        Some(&continue_take),
        "b",
        &take.id,
    )
    .await;
    let job_path = format!("/v1/jobs/{}", job.id);
    assert_eq!(
        status(&server, Method::GET, &job_path, "b").await,
        StatusCode::NOT_FOUND
    );

    // Nothing was cancelled or deleted for b: a's job still waits and its
    // records are intact.
    let stored_job = server
        .state
        .batch_runtime_store
        .get_job(&job.id)
        .await
        .unwrap()
        .expect("a's job");
    assert_eq!(stored_job.status, RuntimeJobStatus::Queued);
    for (route_kind, id) in [
        (SpeechRouteKind::TextToSpeech, &tts.id),
        (SpeechRouteKind::VoiceDesign, &design.id),
        (SpeechRouteKind::VoiceCloning, &clone.id),
    ] {
        let stored = server
            .state
            .speech_history_store
            .get_record(route_kind, id.clone(), &RecordScope::All)
            .await
            .unwrap()
            .expect("a's record survives");
        assert_eq!(
            stored.processing_status,
            SpeechHistoryProcessingStatus::Ready
        );
    }

    // a lists, searches and reaches its own.
    let (ids, total) = listed(&server, "a", "/v1/text-to-speech").await;
    assert_eq!(total, 2);
    assert!(ids.contains(&tts.id) && ids.contains(&take.id));
    assert_eq!(
        listed(&server, "a", "/v1/text-to-speech?q=Zelda").await,
        (vec![tts.id.clone()], 1)
    );
    assert_eq!(
        listed(&server, "a", "/v1/voice-designs").await,
        (vec![design.id.clone()], 1)
    );
    let audio = format!("/v1/text-to-speech/{}/audio", tts.id);
    let response = request(&server, Method::GET, &audio, "a", None).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(bytes(response).await, wav());
    let events = format!("/v1/text-to-speech/{}/events", tts.id);
    assert_eq!(
        status(&server, Method::GET, &events, "a").await,
        StatusCode::OK
    );
    assert_eq!(
        status(&server, Method::GET, &job_path, "a").await,
        StatusCode::OK
    );
    // a's own take is found (it kept no codes, so it is refused with 400).
    let body = serde_json::from_str::<Value>(&continue_take.to_string().replace("{id}", &take.id))
        .unwrap();
    let response = request(
        &server,
        Method::POST,
        "/v1/text-to-speech",
        "a",
        Some(&body),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let message = String::from_utf8(bytes(response).await).unwrap();
    assert!(message.contains("kept no codes"), "{message}");

    // The admin reaches a's records, audio and journal by id, lists only
    // its own, and continues only its own takes.
    for path in [
        format!("/v1/text-to-speech/{}", tts.id),
        format!("/v1/voice-designs/{}", design.id),
        format!("/v1/voice-clones/{}/audio", clone.id),
        events.clone(),
    ] {
        assert_eq!(
            status(&server, Method::GET, &path, "anonymous").await,
            StatusCode::OK,
            "{path}"
        );
    }
    assert_eq!(
        listed(&server, "anonymous", "/v1/text-to-speech").await,
        (Vec::new(), 0)
    );
    let response = request(
        &server,
        Method::POST,
        "/v1/text-to-speech",
        "anonymous",
        Some(&body),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // a cancels its own job and deletes its own record.
    let cancel = format!("/v1/text-to-speech/{}/cancel", tts.id);
    let response = request(&server, Method::POST, &cancel, "a", Some(&json!({}))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let cancelled = server
        .state
        .batch_runtime_store
        .get_job(&job.id)
        .await
        .unwrap()
        .expect("a's job");
    assert_eq!(cancelled.status, RuntimeJobStatus::Cancelled);
    let member = format!("/v1/voice-designs/{}", design.id);
    assert_eq!(
        status(&server, Method::DELETE, &member, "a").await,
        StatusCode::OK
    );
    assert_eq!(
        status(&server, Method::GET, &member, "anonymous").await,
        StatusCode::NOT_FOUND
    );
}

/// A durable text-to-speech request's record, its text input and its job
/// are the tenant's that made it: `/v1/jobs` shows the job to that tenant
/// only, and another tenant can neither read nor cancel the record.
#[tokio::test]
async fn a_durable_speech_job_belongs_to_its_tenant() {
    let server = TestServer::new("tts-durable-tenancy");
    let a = TenantScope::for_tenant("a");
    let response = request(
        &server,
        Method::POST,
        "/v1/text-to-speech",
        "a",
        Some(&json!({
            "model_id": "Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "text": "a durable secret",
        })),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let created: Value = serde_json::from_slice(&bytes(response).await).unwrap();
    let id = created["id"].as_str().unwrap().to_string();
    let record = server
        .state
        .speech_history_store
        .get_record(SpeechRouteKind::TextToSpeech, id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .expect("a's record");
    assert_eq!(record.tenant_scope, a.as_str());
    let job = server
        .state
        .batch_runtime_store
        .get_latest_job_for_route_record(
            RuntimeJobKind::TtsSpeech,
            SpeechRouteKind::TextToSpeech.as_db_value(),
            &id,
        )
        .await
        .unwrap()
        .expect("a's job");
    for name in ["tenant_scope", "admission_tenant"] {
        assert_eq!(
            column(&server, "runtime_jobs", name, &job.id)
                .await
                .as_deref(),
            Some(a.as_str()),
            "runtime_jobs.{name}"
        );
    }
    let text_asset = job.input_text_asset_id.clone().expect("the text input");
    assert_eq!(
        column(&server, "text_assets", "tenant_scope", &text_asset)
            .await
            .as_deref(),
        Some(a.as_str())
    );

    let member = format!("/v1/text-to-speech/{id}");
    let job_path = format!("/v1/jobs/{}", job.id);
    for (method, path) in [
        (Method::GET, member.clone()),
        (Method::POST, format!("{member}/cancel")),
        (Method::GET, format!("{member}/events")),
        (Method::GET, job_path.clone()),
        (Method::POST, format!("{job_path}/cancel")),
    ] {
        assert_eq!(
            status(&server, method.clone(), &path, "b").await,
            StatusCode::NOT_FOUND,
            "{method} {path} for b"
        );
    }
    assert_eq!(
        server
            .state
            .batch_runtime_store
            .get_job(&job.id)
            .await
            .unwrap()
            .expect("a's job")
            .status,
        RuntimeJobStatus::Queued,
        "b cancelled nothing"
    );
    assert_eq!(
        listed(&server, "b", "/v1/text-to-speech").await,
        (Vec::new(), 0)
    );
    assert_eq!(
        listed(&server, "a", "/v1/text-to-speech").await,
        (vec![id.clone()], 1)
    );
    assert_eq!(
        status(&server, Method::GET, &member, "a").await,
        StatusCode::OK
    );
    assert_eq!(
        status(&server, Method::GET, &job_path, "a").await,
        StatusCode::OK
    );
}

/// The stage of a durable take acts for its job's tenant (H5): it reads the
/// takes it continues in that tenant's scope, where the request found them,
/// instead of as the local anonymous user, which would not find them. No
/// model is on disk, so the stage fails at the load that comes after.
///
/// The worker's stage future nests the whole durable speech path, which an
/// unoptimized test build polls deeper than tokio's default 2 MiB worker
/// stack, so this test's runtime gives its workers more.
#[test]
fn a_durable_stage_reads_takes_as_its_tenant() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(32 << 20)
        .enable_all()
        .build()
        .expect("a runtime");
    runtime
        .block_on(runtime.spawn(durable_stage_reads_takes_as_its_tenant()))
        .expect("the test task");
}

async fn durable_stage_reads_takes_as_its_tenant() {
    use crate::batch_runtime::worker::{BatchWorkerConfig, BatchWorkerRunner};

    let server = TestServer::new("tts-stage-tenancy");
    let a = TenantScope::for_tenant("a");
    let take = seed_record(
        &server,
        &a,
        SpeechRouteKind::TextToSpeech,
        DRAMA3,
        "hello there.",
        None,
    )
    .await;
    let mut kept = crate::api::speech_takes::SpeechTake::default();
    kept.push(SpeechChunkTurn {
        text: "hello there.".into(),
        codes: SpeechFrameCodes::new(
            (0..10)
                .map(|codebook| (0..3).map(|frame| codebook * 100 + frame).collect())
                .collect(),
        ),
    });
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    db.execute_raw(
        raw::statement(
            db,
            "UPDATE speech_history_records SET generated_codes_json = ?1 WHERE id = ?2",
            vec![kept.to_json().unwrap().into(), take.id.clone().into()],
        )
        .unwrap(),
    )
    .await
    .unwrap();

    let body = json!({
        "model_id": DRAMA3,
        "text": "hello world.",
        "seed": 1,
        "previous_take_ids": [take.id],
    });
    let response = request(
        &server,
        Method::POST,
        "/v1/text-to-speech",
        "b",
        Some(&body),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::NOT_FOUND,
        "b cannot continue a's take"
    );
    let response = request(
        &server,
        Method::POST,
        "/v1/text-to-speech",
        "a",
        Some(&body),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let created: Value = serde_json::from_slice(&bytes(response).await).unwrap();
    let id = created["id"].as_str().unwrap().to_string();

    let state = &server.state;
    let mut config = BatchWorkerConfig::local("tts-tenancy-test");
    config.queue_names = crate::roles::local::local_batch_worker_queue_names();
    config.capabilities = vec!["tts".to_string()];
    config.stage_kinds = vec![crate::api::speech_history::BATCH_TTS_STAGE_KIND.to_string()];
    let backend = state.runtime.backend_context();
    config.resources = crate::roles::local::local_batch_worker_resources(
        backend.backend_kind,
        backend.device.capabilities.available_memory_bytes,
    );
    config.resources.concurrency_slots = 1;
    let worker = BatchWorkerRunner::new(
        state.batch_runtime_store.clone(),
        vec![crate::api::speech_history::batch_tts_stage_executor(
            state.clone(),
        )],
        config,
        state.batch_worker_health.clone(),
    )
    .with_runtime_observer(state.runtime.clone())
    .with_artifact_store(state.artifact_store.clone());
    assert!(worker.run_once().await.expect("a worker pass"));

    let record = state
        .speech_history_store
        .get_record(SpeechRouteKind::TextToSpeech, id, &RecordScope::All)
        .await
        .unwrap()
        .expect("a's record");
    assert_eq!(record.tenant_scope, a.as_str());
    assert_eq!(
        record.processing_status,
        SpeechHistoryProcessingStatus::Failed
    );
    let error = record.processing_error.unwrap_or_default();
    assert!(
        !error.is_empty() && !error.contains("Previous take"),
        "the stage found a's take and failed only at the model load: {error}"
    );
}

/// A single-user install keeps working: records stored before records had
/// a tenant are `anonymous`, and the local anonymous principal lists,
/// searches, reads, downloads and replays them as before; no other tenant
/// sees them.
#[tokio::test]
async fn existing_anonymous_speech_records_stay_readable_by_the_local_user() {
    let server = TestServer::new("tts-noop");
    let anonymous = TenantScope::anonymous();
    let tts = seed_record(
        &server,
        &anonymous,
        SpeechRouteKind::TextToSpeech,
        "Kokoro-82M",
        "local speech",
        None,
    )
    .await;
    let clone = seed_record(
        &server,
        &anonymous,
        SpeechRouteKind::VoiceCloning,
        "Kokoro-82M",
        "local clone",
        None,
    )
    .await;
    seed_job(&server, &anonymous, &tts.id).await;

    assert_eq!(
        listed(&server, "anonymous", "/v1/text-to-speech").await,
        (vec![tts.id.clone()], 1)
    );
    assert_eq!(
        listed(&server, "anonymous", "/v1/text-to-speech?q=local").await,
        (vec![tts.id.clone()], 1)
    );
    assert_eq!(
        listed(&server, "anonymous", "/v1/voice-clones").await,
        (vec![clone.id.clone()], 1)
    );
    for path in [
        format!("/v1/text-to-speech/{}", tts.id),
        format!("/v1/text-to-speech/{}/audio", tts.id),
        format!("/v1/text-to-speech/{}/events", tts.id),
        format!("/v1/voice-clones/{}", clone.id),
        format!("/v1/voice-clones/{}/audio", clone.id),
    ] {
        assert_eq!(
            status(&server, Method::GET, &path, "anonymous").await,
            StatusCode::OK,
            "{path}"
        );
        assert_eq!(
            status(&server, Method::GET, &path, "a").await,
            StatusCode::NOT_FOUND,
            "{path} for a"
        );
    }
    assert_eq!(
        listed(&server, "a", "/v1/text-to-speech").await,
        (Vec::new(), 0)
    );
    let member = format!("/v1/voice-clones/{}", clone.id);
    assert_eq!(
        status(&server, Method::DELETE, &member, "anonymous").await,
        StatusCode::OK
    );
}
