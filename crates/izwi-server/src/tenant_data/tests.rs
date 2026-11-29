//! Purge, export, reassignment and retention of a tenant's data, through
//! the admin routes and the worker.

use std::io::Read as _;
use std::time::Duration;

use axum::http::{Method, StatusCode};
use izwi_hooks::recording::RecordingHooks;
use izwi_hooks::{
    DataGovernanceAction, DataGovernanceDecision, HookError, MediaNamespace, MediaObjectKey,
    MediaReadRequest, MediaWriteRequest, TenantScope,
};
use sea_orm::ConnectionTrait;
use serde_json::{json, Value};

use super::worker::{run_once, WorkerConfig};
use crate::api::openai::files::tests::{bytes, json as read_json, TestServer};
use crate::db::{raw, StoreDatabase};

const TABLES: &[&str] = &[
    "saved_voices",
    "voice_consents",
    "transcription_records",
    "diarization_records",
    "speech_history_records",
    "chat_threads",
    "chat_messages",
    "voice_profiles",
    "voice_sessions",
    "voice_turns",
    "voice_observations",
    "onboarding_state",
    "studio_projects",
    "studio_project_segments",
    "studio_project_meta",
    "studio_project_render_jobs",
    "studio_project_folders",
    "text_assets",
    "media_assets",
    "api_files",
    "api_batches",
    "runtime_jobs",
    "durable_idempotency_keys_v2",
];

pub(crate) fn config() -> WorkerConfig {
    WorkerConfig {
        settle: Duration::ZERO,
        ..WorkerConfig::default()
    }
}

pub(crate) async fn exec(server: &TestServer, sql: &str, values: Vec<sea_orm::Value>) {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    db.execute_raw(raw::statement(db, sql, values).unwrap())
        .await
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
}

pub(crate) async fn count(server: &TestServer, sql: &str, values: Vec<sea_orm::Value>) -> i64 {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    db.query_one_raw(raw::statement(db, sql, values).unwrap())
        .await
        .unwrap()
        .unwrap()
        .try_get_by_index(0)
        .unwrap()
}

/// Rows each table holds for `scope`.
async fn rows_of(server: &TestServer, scope: &str) -> Vec<(String, i64)> {
    let mut rows = Vec::new();
    for table in TABLES {
        rows.push((
            table.to_string(),
            count(
                server,
                &format!("SELECT COUNT(*) FROM {table} WHERE tenant_scope = ?1"),
                vec![scope.into()],
            )
            .await,
        ));
    }
    rows
}

fn bump(rows: &mut [(String, i64)], table: &str, by: i64) {
    rows.iter_mut()
        .find(|(name, _)| name == table)
        .expect("a counted table")
        .1 += by;
}

async fn put_object(server: &TestServer, scope: &str, name: &str) -> String {
    server
        .state
        .media_storage
        .put(
            MediaWriteRequest {
                namespace: MediaNamespace::Other("tenant-data-test".to_string()),
                record_id: name.to_string(),
                preferred_filename: Some(format!("{name}.wav")),
                content_type: "audio/wav".to_string(),
                metadata: crate::persistence::tenant_media_metadata(scope),
            },
            format!("audio of {name}").into_bytes(),
        )
        .await
        .expect("object stored")
        .key
        .key
}

async fn object_exists(server: &TestServer, key: &str) -> bool {
    match server
        .state
        .media_storage
        .get(MediaReadRequest {
            key: MediaObjectKey::new(key),
            metadata: Default::default(),
        })
        .await
    {
        Ok(_) => true,
        Err(HookError::NotFound(_)) => false,
        Err(error) => panic!("{error}"),
    }
}

/// One row (and object) of every family for `scope`; the object keys.
async fn seed(server: &TestServer, scope: &str, tag: &str) -> Vec<String> {
    let mut objects = Vec::new();
    for name in [
        "voice",
        "consent",
        "transcription",
        "diarization",
        "speech",
        "studio-speech",
        "source",
        "derived",
        "file",
    ] {
        objects.push(put_object(server, scope, &format!("{name}-{tag}")).await);
    }
    let [voice, consent, transcription, diarization, speech, studio_speech, source, derived, file] =
        <[String; 9]>::try_from(objects.clone()).unwrap();
    let file_uuid = uuid::Uuid::new_v4();
    let s = |value: &str| sea_orm::Value::from(value.to_string());
    let statements: Vec<(String, Vec<sea_orm::Value>)> = vec![
        (format!("INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('voice-{tag}', 1, 1, 'Narrator {tag}', 'words', 'audio/wav', ?1, ?2)"), vec![s(&voice), s(scope)]),
        (format!("INSERT INTO voice_consents (id, created_at, updated_at, name, language, recording_storage_path, recording_mime_type, status, tenant_scope) VALUES ('cons_{tag}', 1, 1, 'Consent', 'en', ?1, 'audio/wav', 'recorded', ?2)"), vec![s(&consent), s(scope)]),
        (format!("INSERT INTO transcription_records (id, created_at, processing_time_ms, audio_mime_type, audio_storage_path, transcription, tenant_scope) VALUES ('transcription-{tag}', 1, 1.0, 'audio/wav', ?1, 'hello', ?2)"), vec![s(&transcription), s(scope)]),
        (format!("INSERT INTO diarization_records (id, created_at, enable_llm_refinement, processing_time_ms, speaker_count, unattributed_words, llm_refined, asr_text, raw_transcript, transcript, segments_json, words_json, utterances_json, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('diarization-{tag}', 1, 0, 1.0, 1, 0, 0, 'a', 'a', 'a', '[]', '[]', '[]', 'audio/wav', ?1, ?2)"), vec![s(&diarization), s(scope)]),
        (format!("INSERT INTO speech_history_records (id, created_at, route_kind, input_text, generation_time_ms, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('speech-{tag}', 1, 'text_to_speech', 'hello', 1.0, 'audio/wav', ?1, ?2)"), vec![s(&speech), s(scope)]),
        (format!("INSERT INTO chat_threads (id, title, created_at, updated_at, tenant_scope) VALUES ('thread-{tag}', 'Chat', 1, 1, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO chat_messages (id, thread_id, role, content, created_at, tenant_scope) VALUES ('message-{tag}-1', 'thread-{tag}', 'user', 'hi', 1, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO chat_messages (id, thread_id, role, content, created_at, tenant_scope) VALUES ('message-{tag}-2', 'thread-{tag}', 'assistant', 'hello', 2, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO voice_profiles (id, name, system_prompt, created_at, updated_at, tenant_scope) VALUES ('profile-{tag}', 'Me', 'prompt', 1, 1, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO voice_sessions (id, profile_id, mode, system_prompt, created_at, updated_at, tenant_scope) VALUES ('session-{tag}', 'profile-{tag}', 'modular', 'prompt', 1, 1, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO voice_turns (id, session_id, utterance_id, utterance_seq, mode, status, created_at, updated_at, tenant_scope) VALUES ('turn-{tag}', 'session-{tag}', 'u1', 1, 'modular', 'ok', 1, 1, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO voice_observations (id, profile_id, category, summary, canonical_summary, confidence, created_at, updated_at, tenant_scope) VALUES ('observation-{tag}', 'profile-{tag}', 'fact', 'likes tea', 'likes tea', 0.9, 1, 1, ?1)"), vec![s(scope)]),
        ("INSERT INTO onboarding_state (id, completed_at, tenant_scope) VALUES (?1, 1, ?1)".to_string(), vec![s(scope)]),
        (format!("INSERT INTO studio_projects (id, created_at, updated_at, name, source_text, voice_mode, tenant_scope) VALUES ('project-{tag}', 1, 1, 'Book', 'text', 'built_in', ?1)"), vec![s(scope)]),
        (format!("INSERT INTO studio_project_segments (id, project_id, position, text, speech_record_id, updated_at, tenant_scope) VALUES ('segment-{tag}', 'project-{tag}', 0, 'text', 'studio-speech-{tag}', 1, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO studio_project_folders (id, created_at, updated_at, name, tenant_scope) VALUES ('folder-{tag}', 1, 1, 'Folder', ?1)"), vec![s(scope)]),
        (format!("INSERT INTO studio_project_meta (project_id, folder_id, tenant_scope) VALUES ('project-{tag}', 'folder-{tag}', ?1)"), vec![s(scope)]),
        (format!("INSERT INTO studio_project_render_jobs (id, project_id, created_at, updated_at, status, tenant_scope) VALUES ('render-{tag}', 'project-{tag}', 1, 1, 'completed', ?1)"), vec![s(scope)]),
        (format!("INSERT INTO speech_history_records (id, created_at, route_kind, input_text, generation_time_ms, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('studio-speech-{tag}', 1, 'studio', 'text', 1.0, 'audio/wav', ?1, ?2)"), vec![s(&studio_speech), s(scope)]),
        (format!("INSERT INTO text_assets (id, created_at, updated_at, raw_text, normalized_text, character_count, tenant_scope) VALUES ('text-{tag}', 1, 1, 'hello', 'hello', 5, ?1)"), vec![s(scope)]),
        (format!("INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, tenant_scope) VALUES ('source-{tag}', 1, 1, 'audio_original', 'media_upload', ?1, 'audio/wav', 1, ?2)"), vec![s(&source), s(scope)]),
        (format!("INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, source_asset_id, tenant_scope) VALUES ('derived-{tag}', 1, 1, 'audio_canonical', 'media_upload', ?1, 'audio/wav', 1, 'source-{tag}', ?2)"), vec![s(&derived), s(scope)]),
        ("INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, tenant_scope) VALUES (?1, 1, 1, 'opaque_artifact', 'artifact_store_v1', ?2, 'application/octet-stream', 1, ?3)".to_string(), vec![s(&file_uuid.hyphenated().to_string()), s(&file), s(scope)]),
        ("INSERT INTO api_files (id, tenant_scope, purpose, filename, size_bytes, created_at) VALUES (?1, ?2, 'batch', 'input.jsonl', 1, 1)".to_string(), vec![s(&format!("file-{}", file_uuid.simple())), s(scope)]),
        (format!("INSERT INTO runtime_jobs (id, created_at, updated_at, job_kind, status, tenant_scope) VALUES ('job-{tag}', 1, 1, 'tts_speech', 'completed', ?1)"), vec![s(scope)]),
        (format!("INSERT INTO job_stages (id, job_id, created_at, updated_at, sequence, stage_kind, status) VALUES ('stage-{tag}', 'job-{tag}', 1, 1, 0, 'tts', 'completed')"), vec![]),
        (format!("INSERT INTO runtime_artifacts (id, job_id, created_at, artifact_kind, artifact_role) VALUES ('artifact-{tag}', 'job-{tag}', 1, 'text', 'output_primary')"), vec![]),
        (format!("INSERT INTO api_batches (id, tenant_scope, endpoint, input_file_id, status, created_at, expires_at) VALUES ('batch_{tag}', ?1, '/v1/audio/speech', 'file-x', 'completed', 1, 2)"), vec![s(scope)]),
        (format!("INSERT INTO api_batch_requests (batch_id, line_index, custom_id, request_id, status_code, body_json) VALUES ('batch_{tag}', 0, 'line', 'request', 200, '{{}}')"), vec![]),
        ("INSERT INTO durable_idempotency_keys_v2 (tenant_scope, operation, idempotency_key, created_at, updated_at, expires_at, digest_version, request_digest, state, reservation_token) VALUES (?1, 'tts', 'key-1', 1, 1, 99999999999999, 1, 'digest', 'committed', 'token')".to_string(), vec![s(scope)]),
        ("INSERT INTO runtime_quota_usage (quota_kind, scope, used) VALUES ('durable_idempotency', ?1, 1)".to_string(), vec![s(scope)]),
    ];
    for (sql, values) in statements {
        exec(server, &sql, values).await;
    }
    objects
}

fn progress(operation: &Value, family: &str) -> (u64, u64) {
    let counts = &operation["counts"][family];
    (
        counts["rows"]
            .as_u64()
            .unwrap_or_else(|| panic!("{family}: {operation}")),
        counts["media"].as_u64().unwrap_or_default(),
    )
}

async fn operation(server: &TestServer, id: &str) -> Value {
    let response = server
        .call(
            Method::GET,
            &format!("/v1/admin/tenant-operations/{id}"),
            "anonymous",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    read_json(response).await
}

async fn queue(server: &TestServer, path: &str, body: Value) -> String {
    let response = server.post_json(path, "anonymous", body).await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let operation = read_json(response).await;
    assert_eq!(operation["status"], "queued", "{operation}");
    operation["id"].as_str().unwrap().to_string()
}

async fn rows_in(server: &TestServer, table: &str, scope: &str) -> i64 {
    count(
        server,
        &format!("SELECT COUNT(*) FROM {table} WHERE tenant_scope = ?1"),
        vec![scope.into()],
    )
    .await
}

fn recorded_server(tag: &str, recorder: &RecordingHooks) -> TestServer {
    let root = std::env::temp_dir().join(format!("izwi-{tag}-{}", uuid::Uuid::new_v4()));
    let models = root.join("models");
    std::fs::create_dir_all(&models).unwrap();
    TestServer::recorded(root, models, recorder)
}

/// Purging tenant a deletes every row and object of a in every family,
/// derived media before its source, with exact counts; b keeps all of its
/// own. While the purge is queued a's writes get 409, b's do not.
#[tokio::test]
async fn a_purge_deletes_one_tenants_data_and_leaves_every_other_tenants() {
    let server = TestServer::new("tenant-purge");
    let a = TenantScope::for_tenant("a");
    let b = TenantScope::for_tenant("b");
    let a_objects = seed(&server, a.as_str(), "a").await;
    let b_objects = seed(&server, b.as_str(), "b").await;
    let mut b_rows = rows_of(&server, b.as_str()).await;

    let id = queue(
        &server,
        &format!("/v1/admin/tenants/{}/purge", a.as_str()),
        json!({"tenant_id": "a"}),
    )
    .await;
    let thread = json!({"title": "late"});
    let fenced = server
        .post_json("/v1/chat/threads", "a", thread.clone())
        .await;
    assert_eq!(fenced.status(), StatusCode::CONFLICT);
    assert_eq!(
        read_json(fenced).await["error"]["message"],
        super::fence::FENCED
    );
    assert_eq!(
        server
            .post_json("/v1/chat/threads", "b", thread.clone())
            .await
            .status(),
        StatusCode::OK,
        "only the purged tenant is fenced"
    );
    bump(&mut b_rows, "chat_threads", 1);

    assert!(run_once(&server.state, "test-worker", config())
        .await
        .unwrap());
    let done = operation(&server, &id).await;
    assert_eq!(done["status"], "completed", "{done}");
    for (family, expected) in [
        ("voices", (1, 1)),
        ("consents", (1, 1)),
        ("transcriptions", (1, 1)),
        ("diarizations", (1, 1)),
        ("speech_history", (1, 1)),
        ("chat", (3, 0)),
        ("voice", (4, 0)),
        ("onboarding", (1, 0)),
        ("studio", (6, 1)),
        ("text_assets", (1, 0)),
        ("media", (2, 2)),
        ("files", (1, 1)),
        ("jobs", (3, 0)),
        ("batches", (2, 0)),
        ("idempotency", (1, 0)),
        ("quota_usage", (1, 0)),
        ("responses", (0, 0)),
    ] {
        assert_eq!(progress(&done, family), expected, "{family}: {done}");
    }
    for (table, rows) in rows_of(&server, a.as_str()).await {
        assert_eq!(rows, 0, "{table} keeps none of a's rows");
    }
    assert_eq!(
        count(
            &server,
            "SELECT COUNT(*) FROM runtime_quota_usage WHERE scope = ?1",
            vec![a.as_str().into()]
        )
        .await,
        0
    );
    for key in &a_objects {
        assert!(!object_exists(&server, key).await, "{key} is gone");
    }
    assert_eq!(
        rows_of(&server, b.as_str()).await,
        b_rows,
        "b keeps everything"
    );
    for key in &b_objects {
        assert!(object_exists(&server, key).await, "{key} stays");
    }
    assert_eq!(
        count(
            &server,
            "SELECT COUNT(*) FROM api_batch_requests WHERE batch_id = 'batch_b'",
            vec![]
        )
        .await,
        1
    );

    assert_eq!(
        server
            .post_json("/v1/chat/threads", "a", thread)
            .await
            .status(),
        StatusCode::OK,
        "the fence lifts when the purge ends"
    );
}

/// A dry run counts what the named families hold and deletes nothing.
#[tokio::test]
async fn a_dry_run_counts_the_named_families_and_deletes_nothing() {
    let server = TestServer::new("tenant-purge-dry-run");
    let a = TenantScope::for_tenant("a");
    seed(&server, a.as_str(), "a").await;
    let id = queue(
        &server,
        &format!("/v1/admin/tenants/{}/purge", a.as_str()),
        json!({"dry_run": true, "families": ["chat", "voices"]}),
    )
    .await;
    assert_eq!(
        server
            .post_json("/v1/chat/threads", "a", json!({}))
            .await
            .status(),
        StatusCode::OK,
        "a dry run fences nothing"
    );
    let before = rows_of(&server, a.as_str()).await;
    run_once(&server.state, "test-worker", config())
        .await
        .unwrap();
    let done = operation(&server, &id).await;
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(progress(&done, "chat"), (4, 0), "two threads, two messages");
    assert_eq!(progress(&done, "voices"), (1, 1));
    assert_eq!(done["counts"].as_object().unwrap().len(), 2, "{done}");
    assert_eq!(rows_of(&server, a.as_str()).await, before, "nothing went");
}

/// A worker that stops after one batch (as a crash would) leaves the
/// operation running; once its lease lapses another run finishes it, and
/// the counts add up.
#[tokio::test]
async fn a_purge_resumes_after_a_crash_and_its_counts_add_up() {
    let server = TestServer::new("tenant-purge-resume");
    let a = TenantScope::for_tenant("a");
    for index in 0..3 {
        exec(
            &server,
            &format!("INSERT INTO chat_threads (id, title, created_at, updated_at, tenant_scope) VALUES ('thread-{index}', 'Chat', 1, 1, ?1)"),
            vec![a.as_str().into()],
        )
        .await;
    }
    let id = queue(
        &server,
        &format!("/v1/admin/tenants/{}/purge", a.as_str()),
        json!({"families": ["chat"]}),
    )
    .await;
    let crashing = WorkerConfig {
        batch: 1,
        max_batches: Some(1),
        ..config()
    };
    run_once(&server.state, "first-worker", crashing)
        .await
        .unwrap();
    let stopped = operation(&server, &id).await;
    assert_eq!(stopped["status"], "running");
    assert_eq!(progress(&stopped, "chat"), (1, 0));
    assert!(
        !run_once(&server.state, "second-worker", config())
            .await
            .unwrap(),
        "the first worker's lease still holds"
    );

    exec(
        &server,
        "UPDATE tenant_operations SET lease_expires_at = 0 WHERE id = ?1",
        vec![id.clone().into()],
    )
    .await;
    let resuming = WorkerConfig {
        batch: 1,
        ..config()
    };
    run_once(&server.state, "second-worker", resuming)
        .await
        .unwrap();
    let done = operation(&server, &id).await;
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(progress(&done, "chat"), (3, 0));
    assert_eq!(rows_in(&server, "chat_threads", a.as_str()).await, 0);
}

/// A row written after its family was purged (before the fence took
/// effect) goes in the final pass.
#[tokio::test]
async fn the_final_pass_deletes_rows_written_during_the_purge() {
    let server = TestServer::new("tenant-purge-final-pass");
    let a = TenantScope::for_tenant("a");
    seed(&server, a.as_str(), "a").await;
    let id = queue(
        &server,
        &format!("/v1/admin/tenants/{}/purge", a.as_str()),
        json!({"families": ["voices", "chat"]}),
    )
    .await;
    // One batch of voices, then the family's own checkpoint: stop.
    let stopping = WorkerConfig {
        max_batches: Some(2),
        ..config()
    };
    run_once(&server.state, "worker", stopping).await.unwrap();
    assert_eq!(
        operation(&server, &id).await["counts"]["voices"]["done"],
        true
    );
    exec(
        &server,
        "INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('late-voice', 1, 1, 'Late', 'words', 'audio/wav', '', ?1)",
        vec![a.as_str().into()],
    )
    .await;
    exec(
        &server,
        "UPDATE tenant_operations SET lease_expires_at = 0 WHERE id = ?1",
        vec![id.clone().into()],
    )
    .await;
    run_once(&server.state, "worker", config()).await.unwrap();
    let done = operation(&server, &id).await;
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(progress(&done, "voices").0, 2, "{done}");
    assert_eq!(rows_in(&server, "saved_voices", a.as_str()).await, 0);
}

/// A governance denial of `Delete` for one family (a legal hold) skips
/// it: its rows stay, the others go, and the purge ends
/// `completed_with_skips` with the reason. The worker asks once per family
/// and audits the start and the end.
#[tokio::test]
async fn a_governance_denial_skips_its_family() {
    let recorder = RecordingHooks::new();
    let server = recorded_server("tenant-purge-hold", &recorder);
    let a = TenantScope::for_tenant("a");
    seed(&server, a.as_str(), "a").await;
    recorder.decide_data(
        DataGovernanceAction::Delete,
        Some("chat_thread"),
        DataGovernanceDecision {
            allowed: false,
            retain_for_days: None,
            reason: Some("legal hold".to_string()),
        },
    );
    let id = queue(
        &server,
        &format!("/v1/admin/tenants/{}/purge", a.as_str()),
        json!({"families": ["chat", "voices"], "tenant_id": "a"}),
    )
    .await;
    recorder.clear();
    run_once(&server.state, "worker", config()).await.unwrap();
    let done = operation(&server, &id).await;
    assert_eq!(done["status"], "completed_with_skips", "{done}");
    assert_eq!(done["counts"]["chat"]["skipped"], "legal hold");
    assert_eq!(progress(&done, "voices"), (1, 1));
    assert_eq!(rows_in(&server, "chat_threads", a.as_str()).await, 1);
    let asked = recorder
        .data_requests()
        .into_iter()
        .filter(|request| request.action == DataGovernanceAction::Delete)
        .collect::<Vec<_>>();
    assert_eq!(asked.len(), 2, "once per family: {asked:#?}");
    assert!(asked.iter().all(|request| {
        request.resource.tenant_id.as_deref() == Some("a")
            && request
                .resource
                .attributes
                .get("tenant_scope")
                .map(String::as_str)
                == Some(a.as_str())
    }));
    for phase in ["started", "finished"] {
        recorder
            .audit_where(|event| {
                event.action == izwi_hooks::EnterpriseAction::AdminOperation
                    && event.metadata.get("phase").map(String::as_str) == Some(phase)
            })
            .await;
    }
}

/// Only an admin reaches the tenant data routes; a tenant gets 403 on
/// each, and a bad scope or a tenant id that names another scope is 400.
#[tokio::test]
async fn only_an_admin_manages_tenant_data() {
    let server = TestServer::new("tenant-data-admin");
    let a = TenantScope::for_tenant("a");
    let id = queue(
        &server,
        &format!("/v1/admin/tenants/{}/export", a.as_str()),
        json!({}),
    )
    .await;
    for (method, path) in [
        (
            Method::POST,
            format!("/v1/admin/tenants/{}/purge", a.as_str()),
        ),
        (
            Method::POST,
            format!("/v1/admin/tenants/{}/export", a.as_str()),
        ),
        (
            Method::POST,
            format!("/v1/admin/tenants/{}/reassign", a.as_str()),
        ),
        (Method::GET, format!("/v1/admin/tenant-operations/{id}")),
        (
            Method::GET,
            format!("/v1/admin/tenant-operations/{id}/archive"),
        ),
        (
            Method::POST,
            format!("/v1/admin/tenant-operations/{id}/cancel"),
        ),
    ] {
        assert_eq!(
            server.call(method.clone(), &path, "a").await.status(),
            StatusCode::FORBIDDEN,
            "{method} {path}"
        );
    }
    for (path, body) in [
        ("/v1/admin/tenants/acme/purge".to_string(), json!({})),
        (
            format!("/v1/admin/tenants/{}/purge", a.as_str()),
            json!({"tenant_id": "b"}),
        ),
        (
            format!("/v1/admin/tenants/{}/purge", a.as_str()),
            json!({"families": ["nope"]}),
        ),
        (
            format!("/v1/admin/tenants/{}/reassign", a.as_str()),
            json!({"to_tenant_scope": a.as_str()}),
        ),
    ] {
        assert_eq!(
            server
                .post_json(&path, "anonymous", body.clone())
                .await
                .status(),
            StatusCode::BAD_REQUEST,
            "{path} {body}"
        );
    }
    // A queued export is not ready, and cancelling it ends it.
    let archive = format!("/v1/admin/tenant-operations/{id}/archive");
    assert_eq!(
        server
            .call(Method::GET, &archive, "anonymous")
            .await
            .status(),
        StatusCode::CONFLICT
    );
    let cancel = format!("/v1/admin/tenant-operations/{id}/cancel");
    let cancelled = server.call(Method::POST, &cancel, "anonymous").await;
    assert_eq!(read_json(cancelled).await["status"], "cancelled");
    assert!(!run_once(&server.state, "worker", config()).await.unwrap());
    assert_eq!(
        server
            .call(
                Method::GET,
                "/v1/admin/tenant-operations/tenantop_none",
                "anonymous"
            )
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

/// An export holds a manifest, a JSON line per record in each family and
/// the media the records name, all of tenant a and none of tenant b's.
/// Once the operation expires, the sweep deletes its archive and it.
#[tokio::test]
async fn an_export_holds_one_tenants_records_and_media() {
    let server = TestServer::new("tenant-export");
    let a = TenantScope::for_tenant("a");
    let b = TenantScope::for_tenant("b");
    let a_objects = seed(&server, a.as_str(), "a").await;
    seed(&server, b.as_str(), "b").await;
    let id = queue(
        &server,
        &format!("/v1/admin/tenants/{}/export", a.as_str()),
        json!({}),
    )
    .await;
    run_once(&server.state, "worker", config()).await.unwrap();
    let done = operation(&server, &id).await;
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["archive_available"], true);
    assert!(done["expires_at"].as_i64().unwrap() > done["finished_at"].as_i64().unwrap());

    let response = server
        .call(
            Method::GET,
            &format!("/v1/admin/tenant-operations/{id}/archive"),
            "anonymous",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "application/gzip");
    let archive = bytes(response).await;
    let mut entries = std::collections::BTreeMap::new();
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(archive.as_slice()));
    for entry in tar.entries().unwrap() {
        let mut entry = entry.unwrap();
        let name = entry.path().unwrap().to_string_lossy().to_string();
        let mut body = Vec::new();
        entry.read_to_end(&mut body).unwrap();
        entries.insert(name, body);
    }
    let manifest: Value = serde_json::from_slice(&entries["manifest.json"]).unwrap();
    assert_eq!(manifest["tenant_scope"], a.as_str());
    let lines = |name: &str| -> Vec<Value> {
        String::from_utf8(entries[name].clone())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    let chat = lines("chat.jsonl");
    assert_eq!(chat.len(), 1);
    assert_eq!(chat[0]["thread"]["id"], "thread-a");
    assert_eq!(chat[0]["messages"].as_array().unwrap().len(), 2);
    assert_eq!(lines("transcriptions.jsonl")[0]["id"], "transcription-a");
    assert_eq!(lines("voices.jsonl")[0]["id"], "voice-a");
    assert_eq!(lines("studio.jsonl").len(), 3, "project, its audio, folder");
    assert_eq!(lines("jobs.jsonl")[0]["job"]["id"], "job-a");
    assert_eq!(
        lines("media.jsonl").len(),
        3,
        "two uploads and the file's bytes"
    );
    for key in &a_objects {
        let path = format!("media/{key}");
        assert!(
            entries.contains_key(&path),
            "{path} in {:?}",
            entries.keys()
        );
    }
    for (name, body) in &entries {
        let text = String::from_utf8_lossy(body);
        assert!(
            !name.contains("-b.") && !text.contains(b.as_str()) && !text.contains("thread-b"),
            "{name} holds b's data"
        );
    }

    let key = server
        .state
        .batch_runtime_store
        .get_tenant_operation(&id)
        .await
        .unwrap()
        .unwrap()
        .archive_key
        .unwrap();
    assert!(object_exists(&server, &key).await);
    super::retention::sweep(&server.state, i64::MAX / 2, 500)
        .await
        .unwrap();
    assert!(!object_exists(&server, &key).await);
    assert_eq!(
        server
            .call(
                Method::GET,
                &format!("/v1/admin/tenant-operations/{id}"),
                "anonymous"
            )
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
}

/// A reassignment moves records stored before tenants to the tenant they
/// belong to, with their children; a voice whose name the target already
/// uses stays, counted as a conflict. The tenant then reaches its records.
#[tokio::test]
async fn a_reassignment_moves_older_records_to_their_tenant() {
    let server = TestServer::new("tenant-reassign");
    let a = TenantScope::for_tenant("a");
    for statement in [
        "INSERT INTO chat_threads (id, title, created_at, updated_at) VALUES ('old-thread', 'Old', 1, 1)",
        "INSERT INTO chat_messages (id, thread_id, role, content, created_at) VALUES ('old-message', 'old-thread', 'user', 'hi', 1)",
        "INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, audio_mime_type, audio_storage_path) VALUES ('old-narrator', 1, 1, 'Narrator', 'w', 'audio/wav', '')",
        "INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, audio_mime_type, audio_storage_path) VALUES ('old-other', 1, 1, 'Other', 'w', 'audio/wav', '')",
    ] {
        exec(&server, statement, vec![]).await;
    }
    exec(
        &server,
        "INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('a-narrator', 1, 1, 'narrator', 'w', 'audio/wav', '', ?1)",
        vec![a.as_str().into()],
    )
    .await;
    let thread = "/v1/chat/threads/old-thread";
    assert_eq!(
        server.call(Method::GET, thread, "a").await.status(),
        StatusCode::NOT_FOUND
    );
    let id = queue(
        &server,
        "/v1/admin/tenants/anonymous/reassign",
        json!({"to_tenant_scope": a.as_str(), "families": ["chat", "voices", "onboarding"]}),
    )
    .await;
    run_once(&server.state, "worker", config()).await.unwrap();
    let done = operation(&server, &id).await;
    assert_eq!(done["status"], "completed_with_skips", "{done}");
    assert_eq!(progress(&done, "chat"), (2, 0));
    assert_eq!(progress(&done, "voices"), (1, 0));
    assert_eq!(done["counts"]["voices"]["conflicts"], 1);
    assert!(done["counts"]["onboarding"]["skipped"].is_string());
    assert_eq!(
        server.call(Method::GET, thread, "a").await.status(),
        StatusCode::OK
    );
    assert_eq!(
        count(
            &server,
            "SELECT COUNT(*) FROM chat_messages WHERE id = 'old-message' AND tenant_scope = ?1",
            vec![a.as_str().into()]
        )
        .await,
        1,
        "the message moved with its thread"
    );
    assert_eq!(
        count(
            &server,
            "SELECT COUNT(*) FROM saved_voices WHERE id = 'old-narrator' AND tenant_scope = 'anonymous'",
            vec![]
        )
        .await,
        1
    );
}

async fn thread_expiry(server: &TestServer, thread: &Value) -> i64 {
    count(
        server,
        "SELECT COALESCE(expires_at, 0) FROM chat_threads WHERE id = ?1",
        vec![thread["id"].as_str().unwrap().into()],
    )
    .await
}

/// Retention days the hook returns for `Write` give a new record an
/// expiry, and the sweep deletes it once the clock passes it; a record the
/// hook gives no days never expires. A `Write` denial refuses the create.
#[tokio::test]
async fn write_retention_days_expire_a_record_and_the_sweep_deletes_it() {
    let recorder = RecordingHooks::new();
    let server = recorded_server("tenant-retention", &recorder);
    let kept = read_json(server.post_json("/v1/chat/threads", "a", json!({})).await).await;
    recorder.decide_data(
        DataGovernanceAction::Write,
        Some("chat_thread"),
        DataGovernanceDecision {
            allowed: true,
            retain_for_days: Some(1),
            reason: None,
        },
    );
    let expiring = read_json(server.post_json("/v1/chat/threads", "a", json!({})).await).await;
    let write = recorder
        .data_requests()
        .into_iter()
        .rfind(|request| request.action == DataGovernanceAction::Write)
        .expect("a Write check");
    assert_eq!(write.resource.attributes["record_kind"], "chat_thread");
    assert_eq!(
        write.resource.attributes["tenant_scope"],
        TenantScope::for_tenant("a").as_str()
    );
    assert_eq!(thread_expiry(&server, &kept).await, 0, "no days, no expiry");
    let expires_at = thread_expiry(&server, &expiring).await;
    let now = server.state.batch_runtime_store.now_millis();
    assert!(
        expires_at > now + 86_000_000 && expires_at <= now + 86_400_000,
        "{expires_at}"
    );

    super::retention::sweep(&server.state, expires_at - 1, 500)
        .await
        .unwrap();
    assert!(thread_expiry(&server, &expiring).await > 0, "not yet");
    super::retention::sweep(&server.state, expires_at, 500)
        .await
        .unwrap();
    for (thread, status) in [(&expiring, StatusCode::NOT_FOUND), (&kept, StatusCode::OK)] {
        let path = format!("/v1/chat/threads/{}", thread["id"].as_str().unwrap());
        assert_eq!(server.call(Method::GET, &path, "a").await.status(), status);
    }

    recorder.decide_data(
        DataGovernanceAction::Write,
        Some("chat_thread"),
        DataGovernanceDecision {
            allowed: false,
            retain_for_days: None,
            reason: Some("no new chats".to_string()),
        },
    );
    let refused = server.post_json("/v1/chat/threads", "a", json!({})).await;
    assert_eq!(refused.status(), StatusCode::FORBIDDEN);
    assert_eq!(read_json(refused).await["error"]["message"], "no new chats");
}

/// With the no-op hooks a new record has no expiry, and the sweep deletes
/// nothing however late it runs.
#[tokio::test]
async fn with_no_op_hooks_nothing_expires() {
    let server = TestServer::new("tenant-retention-noop");
    let thread = read_json(
        server
            .post_json("/v1/chat/threads", "anonymous", json!({}))
            .await,
    )
    .await;
    assert_eq!(thread_expiry(&server, &thread).await, 0);
    let deleted = super::retention::sweep(&server.state, i64::MAX / 2, 500)
        .await
        .unwrap();
    assert_eq!(deleted, 0);
    let path = format!("/v1/chat/threads/{}", thread["id"].as_str().unwrap());
    assert_eq!(
        server.call(Method::GET, &path, "anonymous").await.status(),
        StatusCode::OK
    );
}

/// An admin lists another tenant's records with `tenant_scope=<scope>`, or
/// every tenant's with `*`, and then each item names its scope; without
/// the filter an admin lists its own and items carry no scope. A tenant
/// naming any scope but its own gets 403.
#[tokio::test]
async fn admins_filter_first_party_lists_by_tenant() {
    let server = TestServer::new("tenant-list-filter");
    let a = TenantScope::for_tenant("a");
    let b = TenantScope::for_tenant("b");
    seed(&server, a.as_str(), "a").await;
    seed(&server, b.as_str(), "b").await;
    for (path, field, a_id) in [
        ("/v1/chat/threads", "threads", "thread-a"),
        ("/v1/diarizations", "records", "diarization-a"),
        ("/v1/speech-to-text/jobs", "records", "transcription-a"),
        ("/v1/text-to-speech", "records", "speech-a"),
        ("/v1/voices", "voices", "voice-a"),
        ("/v1/voice/sessions", "", "session-a"),
        ("/v1/studio/projects", "projects", "project-a"),
    ] {
        let items = |body: &Value| -> Vec<Value> {
            let list = if field.is_empty() { body } else { &body[field] };
            list.as_array()
                .unwrap_or_else(|| panic!("{path}: {body}"))
                .clone()
        };
        let own = read_json(server.call(Method::GET, path, "anonymous").await).await;
        assert!(
            items(&own)
                .iter()
                .all(|item| item.get("tenant_scope").is_none() && item["id"] != a_id),
            "{path}: {own}"
        );
        let of_a = server
            .call(
                Method::GET,
                &format!("{path}?tenant_scope={}", a.as_str()),
                "anonymous",
            )
            .await;
        assert_eq!(of_a.status(), StatusCode::OK, "{path}");
        let of_a = items(&read_json(of_a).await);
        assert!(!of_a.is_empty(), "{path}");
        assert!(
            of_a.iter().all(|item| item["tenant_scope"] == a.as_str()),
            "{path}: {of_a:?}"
        );
        assert!(
            of_a.iter().any(|item| item["id"] == a_id),
            "{path}: {of_a:?}"
        );
        let every = items(
            &read_json(
                server
                    .call(Method::GET, &format!("{path}?tenant_scope=*"), "anonymous")
                    .await,
            )
            .await,
        );
        for scope in [&a, &b] {
            assert!(
                every
                    .iter()
                    .any(|item| item["tenant_scope"] == scope.as_str()),
                "{path}: {every:?}"
            );
        }
        for (query, status) in [
            (
                format!("tenant_scope={}", a.as_str()),
                StatusCode::FORBIDDEN,
            ),
            ("tenant_scope=*".to_string(), StatusCode::FORBIDDEN),
            (format!("tenant_scope={}", b.as_str()), StatusCode::OK),
        ] {
            let response = server
                .call(Method::GET, &format!("{path}?{query}"), "b")
                .await;
            assert_eq!(response.status(), status, "{path}?{query}");
            if status == StatusCode::OK {
                let body = read_json(response).await;
                assert!(items(&body)
                    .iter()
                    .all(|item| item.get("tenant_scope").is_none()));
            }
        }
        assert_eq!(
            server
                .call(
                    Method::GET,
                    &format!("{path}?tenant_scope=acme"),
                    "anonymous"
                )
                .await
                .status(),
            StatusCode::BAD_REQUEST,
            "{path}"
        );
    }
}

/// A policy hook that refuses with an error (`HookError::Denied`) rather
/// than a decision answers 403 and is audited as a refusal, as a decision
/// that denies is.
#[tokio::test]
async fn a_policy_hook_error_refusal_is_audited() {
    let recorder = RecordingHooks::new();
    let server = recorded_server("tenant-refusal-audit", &recorder);
    let thread = read_json(server.post_json("/v1/chat/threads", "a", json!({})).await).await;
    recorder.refuse_action(izwi_hooks::EnterpriseAction::DataRead);
    let path = format!("/v1/chat/threads/{}", thread["id"].as_str().unwrap());
    assert_eq!(
        server.call(Method::GET, &path, "a").await.status(),
        StatusCode::FORBIDDEN
    );
    let audit = recorder
        .audit_where(|event| {
            event.action == izwi_hooks::EnterpriseAction::DataRead
                && event.outcome == izwi_hooks::AuditOutcome::Denied
        })
        .await;
    assert_eq!(audit.metadata["reason"], "refused by the recording hooks");
}

/// An admin cancelling another tenant's job audits the job's tenant, not
/// its own.
#[tokio::test]
async fn a_job_audit_names_the_jobs_tenant() {
    let recorder = RecordingHooks::new();
    let server = recorded_server("tenant-job-audit", &recorder);
    let a = TenantScope::for_tenant("a");
    let job = server
        .state
        .batch_runtime_store
        .create_job(crate::batch_runtime::store::NewRuntimeJob {
            job_kind: crate::batch_runtime::types::RuntimeJobKind::AsrTranscription,
            status: crate::batch_runtime::types::RuntimeJobStatus::Queued,
            priority: 0,
            model_id: None,
            capability: None,
            route_record_kind: None,
            route_record_id: None,
            input_media_asset_id: None,
            input_text_asset_id: None,
            request_json: json!({
                "tenant_key": a.key(),
                "principal": {"id": "a-user", "tenant_id": "a", "roles": ["inference"]},
            }),
            model_snapshot_json: json!({}),
            retry_policy_json: json!({}),
            max_attempts: 1,
            idempotency_key: None,
            correlation_id: None,
        })
        .await
        .unwrap();
    let cancel = server
        .call(
            Method::POST,
            &format!("/v1/jobs/{}/cancel", job.id),
            "anonymous",
        )
        .await;
    assert_eq!(cancel.status(), StatusCode::OK);
    let audit = recorder
        .audit_where(|event| {
            event.action == izwi_hooks::EnterpriseAction::Other("runtime_job.cancel".to_string())
        })
        .await;
    assert_eq!(
        audit
            .resource
            .and_then(|resource| resource.tenant_id)
            .as_deref(),
        Some("a")
    );
}
