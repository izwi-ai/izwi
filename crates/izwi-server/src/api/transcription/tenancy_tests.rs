//! Transcription, speech-to-text job and diarization records through the
//! router: a tenant lists and reaches only its own records and the ASR jobs
//! behind them; another tenant's answer the same `404` as an id that names
//! nothing; an admin reaches every tenant's by id, and its reruns stay the
//! record owner's.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use izwi_core::audio::{AudioEncoder, AudioFormat};
use izwi_hooks::TenantScope;
use sea_orm::ConnectionTrait;
use serde_json::{json, Value};

use crate::api::openai::files::tests::{bytes, json as read_json, TestServer};
use crate::batch_runtime::types::RuntimeJobKind;
use crate::db::{raw, StoreDatabase};
use crate::diarization_store::{DiarizationRecord, DiarizationSummaryStatus};
use crate::tenancy::RecordScope;
use crate::transcription_store::{
    NewTranscriptionRecord, SpeakerAttributedAsrStatus, TranscriptionProcessingStatus,
    TranscriptionRecord, TranscriptionRecordMode, TranscriptionSummaryStatus,
};

/// An id no record has.
const MISSING_ID: &str = "00000000-0000-4000-8000-000000000000";

fn wav() -> Vec<u8> {
    let tone: Vec<f32> = (0..1_600)
        .map(|index| (index as f32 * 220.0 * std::f32::consts::TAU / 16_000.0).sin() * 0.3)
        .collect();
    AudioEncoder::new(16_000, 1)
        .encode(&tone, AudioFormat::Wav)
        .expect("wav")
}

/// A finished transcription of `wav()` whose transcript, summary and
/// filename are `secret`.
fn transcription(secret: &str) -> NewTranscriptionRecord {
    NewTranscriptionRecord {
        transcription_mode: TranscriptionRecordMode::Transcription,
        model_id: None,
        aligner_model_id: None,
        language: None,
        target_language: None,
        keywords: Vec::new(),
        transcript_style: Default::default(),
        processing_status: TranscriptionProcessingStatus::Ready,
        processing_error: None,
        processing_progress: None,
        duration_secs: Some(0.1),
        processing_time_ms: 10.0,
        rtf: Some(0.1),
        audio_mime_type: "audio/wav".to_string(),
        audio_filename: Some(format!("{secret}.wav")),
        audio_bytes: wav(),
        transcription: format!("{secret} words"),
        segments: Vec::new(),
        words: Vec::new(),
        speaker_attributed_text: None,
        speaker_turns: Vec::new(),
        saa_status: SpeakerAttributedAsrStatus::NotRequested,
        saa_warnings: Vec::new(),
        summary_status: TranscriptionSummaryStatus::Ready,
        summary_model_id: Some("Qwen3.5-4B".to_string()),
        summary_text: Some(format!("{secret} summary")),
        summary_error: None,
        summary_updated_at: Some(1),
    }
}

pub(crate) async fn seed_transcription(
    server: &TestServer,
    owner: &TenantScope,
    secret: &str,
) -> TranscriptionRecord {
    server
        .state
        .transcription_store
        .create_record(transcription(secret), owner)
        .await
        .expect("transcription record")
}

pub(crate) async fn seed_diarization(
    server: &TestServer,
    owner: &TenantScope,
) -> DiarizationRecord {
    let mut record = crate::diarization_store::tests::sample_record();
    record.audio_bytes = wav();
    record.audio_filename = Some("diarized-secret.wav".to_string());
    server
        .state
        .diarization_store
        .create_record(record, owner)
        .await
        .expect("diarization record")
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
    let answer = |id: &str| {
        let method = method.clone();
        let path = route.replace("{id}", id);
        async move {
            let response = request(server, method.clone(), &path, tenant, body).await;
            assert_eq!(
                response.status(),
                StatusCode::NOT_FOUND,
                "{method} {path} for {tenant}"
            );
            read_json(response).await
        }
    };
    assert_eq!(
        answer(id).await,
        answer(MISSING_ID).await,
        "{method} {route} for {tenant}: out of reach answers like a missing id"
    );
}

/// The ids and total `tenant`'s list at `path` answers.
async fn listed(server: &TestServer, tenant: &str, path: &str) -> (Vec<String>, Option<u64>) {
    let response = request(server, Method::GET, path, tenant, None).await;
    assert_eq!(response.status(), StatusCode::OK, "{tenant} lists {path}");
    let body = read_json(response).await;
    let ids = body["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| record["id"].as_str().unwrap().to_string())
        .collect();
    (ids, body["total"].as_u64())
}

async fn status(server: &TestServer, method: Method, path: &str, tenant: &str) -> StatusCode {
    request(server, method, path, tenant, None).await.status()
}

/// The scope the database stores on runtime job `job_id`.
async fn job_tenant_scope(server: &TestServer, job_id: &str) -> String {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    let row = db
        .query_one_raw(
            raw::statement(
                db,
                "SELECT tenant_scope FROM runtime_jobs WHERE id = ?1",
                vec![job_id.into()],
            )
            .unwrap(),
        )
        .await
        .unwrap()
        .expect("job row");
    row.try_get_by_index(0).unwrap()
}

/// Tenant b neither lists, counts, searches nor reaches tenant a's
/// transcription by any route (read, audio, update, delete, rerun, cancel,
/// summary regenerate), whichever `job_kind` it names; a's record is
/// untouched; the admin reaches it by id without listing it, and the
/// admin's rerun is a's record and job.
#[tokio::test]
async fn transcription_records_stay_with_their_tenant() {
    let server = TestServer::new("stt-tenancy");
    let a = TenantScope::for_tenant("a");
    let record = seed_transcription(&server, &a, "a-secret").await;
    let id = record.id.clone();
    assert_eq!(record.tenant_scope, a.as_str());

    let list = "/v1/speech-to-text/jobs";
    assert_eq!(listed(&server, "b", list).await, (Vec::new(), Some(0)));
    assert_eq!(
        listed(&server, "b", "/v1/speech-to-text/jobs?q=a-secret").await,
        (Vec::new(), Some(0)),
        "no search hit or count leaks a's transcript"
    );
    assert_eq!(
        listed(
            &server,
            "b",
            "/v1/speech-to-text/jobs?job_kind=transcription"
        )
        .await,
        (Vec::new(), Some(0))
    );

    for suffix in ["", "?job_kind=transcription"] {
        let member = format!("/v1/speech-to-text/jobs/{{id}}{suffix}");
        assert_out_of_reach(&server, Method::GET, &member, None, "b", &id).await;
        let audio = format!("/v1/speech-to-text/jobs/{{id}}/audio{suffix}");
        assert_out_of_reach(&server, Method::GET, &audio, None, "b", &id).await;
        for action in ["reruns", "cancel", "summary/regenerate"] {
            let route = format!("/v1/speech-to-text/jobs/{{id}}/{action}{suffix}");
            assert_out_of_reach(&server, Method::POST, &route, Some(&json!({})), "b", &id).await;
        }
        assert_out_of_reach(&server, Method::DELETE, &member, None, "b", &id).await;
    }
    assert_out_of_reach(
        &server,
        Method::PATCH,
        "/v1/speech-to-text/jobs/{id}",
        Some(&json!({"speaker_name_overrides": {}})),
        "b",
        &id,
    )
    .await;

    // a's record is intact, its summary untouched; a lists, searches and
    // reads it.
    let stored = server
        .state
        .transcription_store
        .get_record(id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .expect("a's record survives");
    assert_eq!(stored.summary_status, TranscriptionSummaryStatus::Ready);
    assert_eq!(stored.summary_text.as_deref(), Some("a-secret summary"));
    assert_eq!(
        listed(&server, "a", list).await,
        (vec![id.clone()], Some(1))
    );
    assert_eq!(
        listed(&server, "a", "/v1/speech-to-text/jobs?q=a-secret").await,
        (vec![id.clone()], Some(1))
    );
    let audio_path = format!("/v1/speech-to-text/jobs/{id}/audio");
    let response = request(&server, Method::GET, &audio_path, "a", None).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(bytes(response).await, wav());

    // The admin reaches it by id but lists only its own records.
    let member = format!("/v1/speech-to-text/jobs/{id}");
    assert_eq!(
        status(&server, Method::GET, &member, "anonymous").await,
        StatusCode::OK
    );
    assert_eq!(
        status(&server, Method::GET, &audio_path, "anonymous").await,
        StatusCode::OK
    );
    assert_eq!(
        listed(&server, "anonymous", list).await,
        (Vec::new(), Some(0))
    );

    // The admin's rerun is a's record, and its job a's job.
    let response = request(
        &server,
        Method::POST,
        &format!("/v1/speech-to-text/jobs/{id}/reruns"),
        "anonymous",
        Some(&json!({})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let rerun_id = read_json(response).await["id"]
        .as_str()
        .unwrap()
        .to_string();
    let rerun = server
        .state
        .transcription_store
        .get_record(rerun_id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .expect("rerun record");
    assert_eq!(rerun.tenant_scope, a.as_str());
    assert!(listed(&server, "a", list).await.0.contains(&rerun_id));
    assert!(!listed(&server, "anonymous", list)
        .await
        .0
        .contains(&rerun_id));
    let job = server
        .state
        .batch_runtime_store
        .get_latest_job_for_route_record(
            RuntimeJobKind::AsrTranscription,
            TranscriptionRecordMode::Transcription.as_db_value(),
            &rerun_id,
        )
        .await
        .unwrap()
        .expect("the rerun's job");
    assert_eq!(job_tenant_scope(&server, &job.id).await, a.as_str());
    let job_path = format!("/v1/jobs/{}", job.id);
    assert_eq!(
        status(&server, Method::GET, &job_path, "a").await,
        StatusCode::OK
    );
    assert_eq!(
        status(&server, Method::GET, &job_path, "b").await,
        StatusCode::NOT_FOUND
    );

    // a deletes its own record for good.
    assert_eq!(
        status(&server, Method::DELETE, &member, "a").await,
        StatusCode::OK
    );
    assert_eq!(
        status(&server, Method::GET, &member, "anonymous").await,
        StatusCode::NOT_FOUND
    );
}

/// A tenant's own speech-to-text job (H3): the record and its durable ASR
/// job are the tenant's, `/v1/jobs` shows the job to it and answers `404`
/// to another tenant, whose job list and job routes never see it.
#[tokio::test]
async fn an_asr_job_belongs_to_the_tenant_that_created_it() {
    use base64::Engine as _;
    let server = TestServer::new("stt-job-tenancy");
    let a = TenantScope::for_tenant("a");
    let response = server
        .post_json(
            "/v1/speech-to-text/jobs?job_kind=transcription",
            "a",
            json!({
                "audio_base64": base64::engine::general_purpose::STANDARD.encode(wav()),
            }),
        )
        .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let record_id = read_json(response).await["id"]
        .as_str()
        .unwrap()
        .to_string();
    let record = server
        .state
        .transcription_store
        .get_record(record_id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .expect("a's record");
    assert_eq!(record.tenant_scope, a.as_str());

    let job = server
        .state
        .batch_runtime_store
        .get_latest_job_for_route_record(
            RuntimeJobKind::AsrTranscription,
            TranscriptionRecordMode::Transcription.as_db_value(),
            &record_id,
        )
        .await
        .unwrap()
        .expect("a's job");
    assert_eq!(
        TenantScope::from_key(
            serde_json::from_value(job.request_json["tenant_key"].clone()).unwrap()
        ),
        a
    );
    assert_eq!(job_tenant_scope(&server, &job.id).await, a.as_str());

    let job_path = format!("/v1/jobs/{}", job.id);
    assert_eq!(
        status(&server, Method::GET, &job_path, "a").await,
        StatusCode::OK
    );
    for (method, path) in [
        (Method::GET, job_path.clone()),
        (Method::GET, format!("{job_path}/artifacts")),
        (Method::POST, format!("{job_path}/cancel")),
        (Method::POST, format!("{job_path}/retry")),
    ] {
        assert_eq!(
            status(&server, method.clone(), &path, "b").await,
            StatusCode::NOT_FOUND,
            "{method} {path} for b"
        );
    }
    assert_eq!(
        listed(&server, "b", "/v1/speech-to-text/jobs").await,
        (Vec::new(), Some(0))
    );
    assert_eq!(
        listed(&server, "a", "/v1/speech-to-text/jobs").await,
        (vec![record_id], Some(1))
    );
}

/// The same for diarization records, through `/v1/diarizations` and the
/// unified speech-to-text routes: b reaches none of a's record's routes,
/// a's record (names, summary) is untouched, the admin reaches it by id,
/// and the admin's rerun is a's record.
#[tokio::test]
async fn diarization_records_stay_with_their_tenant() {
    let server = TestServer::new("diarization-tenancy");
    let a = TenantScope::for_tenant("a");
    let record = seed_diarization(&server, &a).await;
    let id = record.id.clone();
    assert_eq!(record.tenant_scope, a.as_str());

    assert_eq!(
        listed(&server, "b", "/v1/diarizations").await.0,
        Vec::<String>::new()
    );
    assert_eq!(
        listed(&server, "b", "/v1/speech-to-text/jobs?job_kind=diarization").await,
        (Vec::new(), Some(0))
    );
    assert_eq!(
        listed(&server, "b", "/v1/speech-to-text/jobs?q=Hello").await,
        (Vec::new(), Some(0))
    );

    let rename = json!({"speaker_name_overrides": {"SPEAKER_00": "Mallory"}});
    for (member, audio) in [
        ("/v1/diarizations/{id}", "/v1/diarizations/{id}/audio"),
        (
            "/v1/speech-to-text/jobs/{id}?job_kind=diarization",
            "/v1/speech-to-text/jobs/{id}/audio?job_kind=diarization",
        ),
        (
            "/v1/speech-to-text/jobs/{id}",
            "/v1/speech-to-text/jobs/{id}/audio",
        ),
    ] {
        assert_out_of_reach(&server, Method::GET, member, None, "b", &id).await;
        assert_out_of_reach(&server, Method::GET, audio, None, "b", &id).await;
        assert_out_of_reach(&server, Method::PATCH, member, Some(&rename), "b", &id).await;
        assert_out_of_reach(&server, Method::PUT, member, Some(&rename), "b", &id).await;
        for action in ["reruns", "cancel", "summary/regenerate"] {
            let route = match member.split_once('?') {
                Some((path, query)) => format!("{path}/{action}?{query}"),
                None => format!("{member}/{action}"),
            };
            assert_out_of_reach(&server, Method::POST, &route, Some(&json!({})), "b", &id).await;
        }
        assert_out_of_reach(&server, Method::DELETE, member, None, "b", &id).await;
    }

    // a's record is intact; a lists and reads it.
    let stored = server
        .state
        .diarization_store
        .get_record(id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .expect("a's record survives");
    assert!(stored.speaker_name_overrides.is_empty());
    assert_eq!(stored.summary_status, DiarizationSummaryStatus::Ready);
    assert_eq!(
        stored.summary_text.as_deref(),
        Some("Alice greets, then Bob responds.")
    );
    assert_eq!(
        listed(&server, "a", "/v1/diarizations").await.0,
        vec![id.clone()]
    );
    let member = format!("/v1/diarizations/{id}");
    let response = request(&server, Method::GET, &format!("{member}/audio"), "a", None).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(bytes(response).await, wav());

    // The admin reaches it by id but lists only its own records.
    assert_eq!(
        status(&server, Method::GET, &member, "anonymous").await,
        StatusCode::OK
    );
    assert!(listed(&server, "anonymous", "/v1/diarizations")
        .await
        .0
        .is_empty());

    // The admin's rerun is a's record.
    let response = request(
        &server,
        Method::POST,
        &format!("{member}/reruns"),
        "anonymous",
        Some(&json!({})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let rerun = read_json(response).await;
    let rerun_id = rerun["id"].as_str().unwrap().to_string();
    let stored = server
        .state
        .diarization_store
        .get_record(rerun_id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .expect("rerun record");
    assert_eq!(stored.tenant_scope, a.as_str());
    assert!(listed(&server, "a", "/v1/diarizations")
        .await
        .0
        .contains(&rerun_id));
    assert!(listed(&server, "anonymous", "/v1/diarizations")
        .await
        .0
        .is_empty());

    // a renames and deletes its own record.
    let response = request(&server, Method::PATCH, &member, "a", Some(&rename)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        read_json(response).await["speaker_name_overrides"]["SPEAKER_00"],
        "Mallory"
    );
    assert_eq!(
        status(&server, Method::DELETE, &member, "a").await,
        StatusCode::OK
    );
    assert_eq!(
        status(&server, Method::GET, &member, "anonymous").await,
        StatusCode::NOT_FOUND
    );
}

/// A single-user install keeps working: records stored before records had
/// a tenant are `anonymous`, and the local anonymous principal lists,
/// counts, reads and downloads them as before. No other tenant sees them.
#[tokio::test]
async fn existing_anonymous_records_stay_readable_by_the_local_user() {
    let server = TestServer::new("stt-noop");
    let anonymous = TenantScope::anonymous();
    let transcription = seed_transcription(&server, &anonymous, "local").await;
    let diarization = seed_diarization(&server, &anonymous).await;

    let (ids, total) = listed(&server, "anonymous", "/v1/speech-to-text/jobs").await;
    assert_eq!(total, Some(2));
    assert!(ids.contains(&transcription.id) && ids.contains(&diarization.id));
    assert_eq!(
        listed(&server, "anonymous", "/v1/diarizations").await.0,
        vec![diarization.id.clone()]
    );
    for path in [
        format!("/v1/speech-to-text/jobs/{}", transcription.id),
        format!("/v1/speech-to-text/jobs/{}/audio", transcription.id),
        format!("/v1/speech-to-text/jobs/{}", diarization.id),
        format!("/v1/diarizations/{}", diarization.id),
        format!("/v1/diarizations/{}/audio", diarization.id),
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
        listed(&server, "a", "/v1/speech-to-text/jobs").await,
        (Vec::new(), Some(0))
    );
}
