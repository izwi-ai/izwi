//! Studio through the router: a tenant lists and reaches only its own
//! projects and folders, and every child of a project (segments, metadata,
//! pronunciations, snapshots, render jobs, audio and exports) only through
//! it; another tenant's answer the same `404` as an id that names nothing,
//! and nothing changes for it. A project's children, its folder, the saved
//! voices it speaks and the speech records of its audio are its tenant's,
//! and the render worker renders a project as its tenant. An admin reaches
//! every tenant's project by id but lists only its own.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::response::Response;
use izwi_core::audio::{AudioEncoder, AudioFormat};
use izwi_hooks::TenantScope;
use sea_orm::ConnectionTrait;
use serde_json::{json, Value};

use super::render::{render_claim, render_context};
use crate::api::openai::files::tests::{bytes, TestServer};
use crate::db::{raw, StoreDatabase};
use crate::saved_voice_store::{NewSavedVoice, SavedVoice};
use crate::speech_history_store::{
    NewSpeechHistoryRecord, SpeechHistoryProcessingStatus, SpeechHistoryRecord, SpeechRouteKind,
};
use crate::studio_project_store::{segment_render_input, StudioRenderClaim};
use crate::tenancy::RecordScope;

/// An id no record has.
const MISSING_ID: &str = "00000000-0000-4000-8000-000000000000";
/// A model with built-in speakers. None is downloaded: projects need no
/// weights, and a render fails before it synthesizes.
const MODEL: &str = "Kokoro-82M";
/// A model that speaks saved voices.
const CLONING_MODEL: &str = "VibeVoice-1.5B";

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
    let tone: Vec<f32> = (0..2_400)
        .map(|index| (index as f32 * 220.0 * std::f32::consts::TAU / 24_000.0).sin() * 0.3)
        .collect();
    AudioEncoder::new(24_000, 1)
        .encode(&tone, AudioFormat::Wav)
        .expect("wav")
}

/// `tenant`'s `method` on `path`, with a JSON `body` when given.
async fn request(
    server: &TestServer,
    method: Method,
    path: &str,
    tenant: &str,
    body: Option<&Value>,
) -> Response {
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

/// The status and JSON body `tenant` gets for `method` on `path`.
async fn call(
    server: &TestServer,
    method: Method,
    path: &str,
    tenant: &str,
    body: Option<&Value>,
) -> (StatusCode, Value) {
    let response = request(server, method, path, tenant, body).await;
    let status = response.status();
    let body = bytes(response).await;
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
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

/// A two-paragraph project of `tenant`'s, made through the router.
async fn create_project(server: &TestServer, tenant: &str, text: &str) -> Value {
    let body = json!({"model_id": MODEL, "speaker": "af_heart", "source_text": text});
    let (status, project) = call(
        server,
        Method::POST,
        "/v1/studio/projects",
        tenant,
        Some(&body),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{project}");
    project
}

/// The ids of the entries under `key` that `tenant` lists at `path`.
async fn listed(server: &TestServer, tenant: &str, path: &str, key: &str) -> Vec<String> {
    let (status, body) = call(server, Method::GET, path, tenant, None).await;
    assert_eq!(status, StatusCode::OK, "{tenant} lists {path}: {body}");
    body[key]
        .as_array()
        .unwrap_or_else(|| panic!("{path} lists {key}: {body}"))
        .iter()
        .map(|entry| entry["id"].as_str().unwrap().to_string())
        .collect()
}

/// The `tenant_scope` of every row of `table` whose `column` is `value`.
async fn row_scopes(server: &TestServer, table: &str, column: &str, value: &str) -> Vec<String> {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    db.query_all_raw(
        raw::statement(
            db,
            format!("SELECT tenant_scope FROM {table} WHERE {column} = ?1"),
            vec![value.into()],
        )
        .unwrap(),
    )
    .await
    .unwrap()
    .iter()
    .map(|row| row.try_get_by_index::<String>(0).unwrap())
    .collect()
}

/// Run `sql` on the server's database, binding `values`.
async fn execute(server: &TestServer, sql: &str, values: Vec<sea_orm::Value>) {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    db.execute_raw(raw::statement(db, sql, values).unwrap())
        .await
        .unwrap();
}

/// A finished speech record of `owner`'s, of `route_kind`.
async fn seed_speech(
    server: &TestServer,
    owner: &TenantScope,
    route_kind: SpeechRouteKind,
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
                model_id: Some(MODEL.to_string()),
                speaker: Some("af_heart".to_string()),
                language: None,
                saved_voice_id: None,
                speed: None,
                input_text: "A paragraph.".to_string(),
                voice_description: None,
                reference_text: None,
                generation_time_ms: 10.0,
                audio_duration_secs: Some(0.1),
                rtf: Some(0.1),
                tokens_generated: Some(3),
                audio_mime_type: "audio/wav".to_string(),
                audio_filename: Some("take.wav".to_string()),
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

/// Render the next queued paragraph the way the worker does, with `take`
/// as its audio, without a model.
async fn render_next(server: &TestServer, take: &str) -> StudioRenderClaim {
    let store = &server.state.studio_store;
    let claim = store
        .claim_next_render()
        .await
        .unwrap()
        .expect("a paragraph is queued");
    let project = store
        .get_project(
            claim.project_id.clone(),
            &RecordScope::Tenant(claim.scope.clone()),
        )
        .await
        .unwrap()
        .expect("the claim's project is its tenant's");
    let rules = store
        .list_project_pronunciations(claim.project_id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .unwrap();
    let segment = project
        .segments
        .iter()
        .find(|segment| segment.id == claim.segment_id)
        .unwrap();
    let fingerprint = segment_render_input(&project, segment, &rules).2;
    store
        .complete_render(&claim, take.to_string(), fingerprint)
        .await
        .unwrap();
    claim
}

/// Tenant b neither lists nor reaches tenant a's project, folder or any
/// child of the project by any route: the project, its metadata,
/// pronunciations, snapshots, render jobs, segments, segment audio and
/// export, and every edit, render, cancel and delete. Nothing changes for
/// b: a's project, its children, its queued render and its audio are
/// intact. The admin reaches a's project by id without listing it, and
/// what it adds to the project is a's.
#[tokio::test]
async fn studio_projects_stay_with_their_tenant() {
    let server = TestServer::new("studio-tenancy");
    let a = scope("a");

    let project = create_project(&server, "a", "a-secret opening.\n\nA closing line.").await;
    let project_id = project["id"].as_str().unwrap().to_string();
    let first = project["segments"][0]["id"].as_str().unwrap().to_string();
    let second = project["segments"][1]["id"].as_str().unwrap().to_string();
    let path = format!("/v1/studio/projects/{project_id}");
    let (status, folder) = call(
        &server,
        Method::POST,
        "/v1/studio/folders",
        "a",
        Some(&json!({"name": "a-secret folder"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{folder}");
    let folder_id = folder["id"].as_str().unwrap().to_string();
    let (status, meta) = call(
        &server,
        Method::PATCH,
        &format!("{path}/meta"),
        "a",
        Some(&json!({"folder_id": folder_id, "tags": ["a-tag"]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{meta}");
    let (status, rule) = call(
        &server,
        Method::POST,
        &format!("{path}/pronunciations"),
        "a",
        Some(&json!({"source_text": "zzz", "replacement_text": "zed"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{rule}");
    let rule_id = rule["id"].as_str().unwrap().to_string();
    let (status, snapshot) = call(
        &server,
        Method::POST,
        &format!("{path}/snapshots"),
        "a",
        Some(&json!({"label": "draft"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{snapshot}");
    let snapshot_id = snapshot["id"].as_str().unwrap().to_string();
    let (status, job) = call(
        &server,
        Method::POST,
        &format!("{path}/render-jobs"),
        "a",
        Some(&json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{job}");
    let job_id = job["id"].as_str().unwrap().to_string();
    // The first paragraph renders (as the worker would, for a); the second
    // stays queued.
    let take = seed_speech(&server, &a, SpeechRouteKind::Studio).await;
    let claim = render_next(&server, &take.id).await;
    assert_eq!(claim.segment_id, first);
    assert_eq!(claim.scope, a, "the claim names the project's tenant");
    let segment_audio = format!("{path}/segments/{first}/audio");
    let response = request(&server, Method::GET, &segment_audio, "a", None).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(bytes(response).await, wav());
    let export = format!("{path}/audio?segment_ids={first}&download=true");
    assert_eq!(
        request(&server, Method::GET, &export, "a", None)
            .await
            .status(),
        StatusCode::OK
    );

    // Every row a's project has is a's.
    assert_eq!(
        row_scopes(&server, "studio_projects", "id", &project_id).await,
        [a.as_str()]
    );
    for table in [
        "studio_project_segments",
        "studio_project_meta",
        "studio_project_pronunciations",
        "studio_project_snapshots",
        "studio_project_render_jobs",
    ] {
        let scopes = row_scopes(&server, table, "project_id", &project_id).await;
        assert!(!scopes.is_empty(), "{table}");
        assert!(scopes.iter().all(|scope| scope == a.as_str()), "{table}");
    }
    assert_eq!(
        row_scopes(&server, "studio_project_folders", "id", &folder_id).await,
        [a.as_str()]
    );

    // b lists none of it.
    assert!(listed(&server, "b", "/v1/studio/projects", "projects")
        .await
        .is_empty());
    assert!(listed(&server, "b", "/v1/studio/folders", "folders")
        .await
        .is_empty());

    // b reaches none of it.
    let routes: Vec<(Method, String, Option<Value>)> = vec![
        (Method::GET, "/v1/studio/projects/{id}".into(), None),
        (
            Method::PATCH,
            "/v1/studio/projects/{id}".into(),
            Some(json!({"name": "b's now"})),
        ),
        (Method::GET, "/v1/studio/projects/{id}/audio".into(), None),
        (
            Method::GET,
            format!("/v1/studio/projects/{{id}}/audio?segment_ids={first}&download=true"),
            None,
        ),
        (Method::GET, "/v1/studio/projects/{id}/meta".into(), None),
        (
            Method::PATCH,
            "/v1/studio/projects/{id}/meta".into(),
            Some(json!({"tags": ["b-tag"]})),
        ),
        (
            Method::GET,
            "/v1/studio/projects/{id}/pronunciations".into(),
            None,
        ),
        (
            Method::POST,
            "/v1/studio/projects/{id}/pronunciations".into(),
            Some(json!({"source_text": "a", "replacement_text": "b"})),
        ),
        (
            Method::DELETE,
            format!("/v1/studio/projects/{{id}}/pronunciations/{rule_id}"),
            None,
        ),
        (
            Method::GET,
            "/v1/studio/projects/{id}/snapshots".into(),
            None,
        ),
        (
            Method::POST,
            "/v1/studio/projects/{id}/snapshots".into(),
            Some(json!({})),
        ),
        (
            Method::POST,
            format!("/v1/studio/projects/{{id}}/snapshots/{snapshot_id}/restore"),
            Some(json!({})),
        ),
        (
            Method::GET,
            "/v1/studio/projects/{id}/render-jobs".into(),
            None,
        ),
        (
            Method::POST,
            "/v1/studio/projects/{id}/render-jobs".into(),
            Some(json!({})),
        ),
        (
            Method::PATCH,
            format!("/v1/studio/projects/{{id}}/render-jobs/{job_id}"),
            Some(json!({"status": "cancelled"})),
        ),
        (
            Method::GET,
            format!("/v1/studio/projects/{{id}}/segments/{first}"),
            None,
        ),
        (
            Method::PATCH,
            format!("/v1/studio/projects/{{id}}/segments/{first}"),
            Some(json!({"text": "b's words"})),
        ),
        (
            Method::DELETE,
            format!("/v1/studio/projects/{{id}}/segments/{first}"),
            None,
        ),
        (
            Method::POST,
            "/v1/studio/projects/{id}/segments".into(),
            Some(json!({"text": "b's words"})),
        ),
        (
            Method::POST,
            format!("/v1/studio/projects/{{id}}/segments/{first}/split"),
            Some(json!({"before_text": "a", "after_text": "b"})),
        ),
        (
            Method::POST,
            format!("/v1/studio/projects/{{id}}/segments/{first}/merge-next"),
            Some(json!({})),
        ),
        (
            Method::PATCH,
            "/v1/studio/projects/{id}/segments/reorder".into(),
            Some(json!({"ordered_segment_ids": [second, first]})),
        ),
        (
            Method::POST,
            "/v1/studio/projects/{id}/segments/bulk-delete".into(),
            Some(json!({"segment_ids": [first]})),
        ),
        (
            Method::POST,
            format!("/v1/studio/projects/{{id}}/segments/{first}/render"),
            Some(json!({})),
        ),
        (
            Method::GET,
            format!("/v1/studio/projects/{{id}}/segments/{first}/audio"),
            None,
        ),
        (Method::DELETE, "/v1/studio/projects/{id}".into(), None),
    ];
    for (method, route, body) in &routes {
        assert_out_of_reach(
            &server,
            method.clone(),
            route,
            body.as_ref(),
            "b",
            &project_id,
        )
        .await;
    }

    // Nothing changed for b: a's project, its children, its queued render
    // and its audio are intact.
    let (status, current) = call(&server, Method::GET, &path, "a", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(current["name"], project["name"]);
    assert_eq!(current["segments"].as_array().unwrap().len(), 2);
    assert_eq!(current["segments"][0]["id"], first.as_str());
    assert_eq!(current["segments"][0]["render_state"], "rendered");
    assert_eq!(current["segments"][1]["render_state"], "queued");
    assert_eq!(current["active_render_job"]["id"], job_id.as_str());
    assert_eq!(current["active_render_job"]["status"], "running");
    let (_, meta) = call(&server, Method::GET, &format!("{path}/meta"), "a", None).await;
    assert_eq!(meta["folder_id"], folder_id.as_str());
    assert_eq!(meta["tags"], json!(["a-tag"]));
    for (list, key, count) in [
        ("pronunciations", "entries", 1),
        ("snapshots", "snapshots", 1),
        ("render-jobs", "jobs", 1),
    ] {
        let ids = listed(&server, "a", &format!("{path}/{list}"), key).await;
        assert_eq!(ids.len(), count, "{list}");
    }
    assert_eq!(
        listed(&server, "a", "/v1/studio/projects", "projects").await,
        std::slice::from_ref(&project_id)
    );
    assert_eq!(
        listed(&server, "a", "/v1/studio/folders", "folders").await,
        std::slice::from_ref(&folder_id)
    );
    let response = request(&server, Method::GET, &segment_audio, "a", None).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(server
        .state
        .speech_history_store
        .get_record(SpeechRouteKind::Studio, take.id.clone(), &RecordScope::All)
        .await
        .unwrap()
        .is_some());

    // The admin lists only its own, reaches a's project by id, and what it
    // adds to a's project is a's.
    assert!(
        listed(&server, "anonymous", "/v1/studio/projects", "projects")
            .await
            .is_empty()
    );
    assert!(
        listed(&server, "anonymous", "/v1/studio/folders", "folders")
            .await
            .is_empty()
    );
    let (status, _) = call(&server, Method::GET, &path, "anonymous", None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(&server, Method::GET, &segment_audio, "anonymous", None).await;
    assert_eq!(status, StatusCode::OK);
    let (status, edited) = call(
        &server,
        Method::POST,
        &format!("{path}/segments"),
        "anonymous",
        Some(&json!({"text": "An admin's line."})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{edited}");
    let added = edited["segments"][2]["id"].as_str().unwrap();
    assert_eq!(
        row_scopes(&server, "studio_project_segments", "id", added).await,
        [a.as_str()]
    );
    // a deletes its project, and its audio with it.
    let (status, _) = call(&server, Method::DELETE, &path, "a", None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(server
        .state
        .speech_history_store
        .get_record(SpeechRouteKind::Studio, take.id, &RecordScope::All)
        .await
        .unwrap()
        .is_none());
}

/// A tenant files projects only in its own folders and nests folders only
/// under its own: another tenant's folder answers like one that does not
/// exist.
#[tokio::test]
async fn studio_folders_stay_with_their_tenant() {
    let server = TestServer::new("studio-folder-tenancy");
    let folder = |tenant: &'static str, body: Value| {
        let server = &server;
        async move {
            let (status, folder) = call(
                server,
                Method::POST,
                "/v1/studio/folders",
                tenant,
                Some(&body),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{folder}");
            folder["id"].as_str().unwrap().to_string()
        }
    };
    let a_folder = folder("a", json!({"name": "a's"})).await;
    let b_folder = folder("b", json!({"name": "b's"})).await;
    let project = create_project(&server, "a", "One line.\n\nAnother line.").await;
    let meta = format!(
        "/v1/studio/projects/{}/meta",
        project["id"].as_str().unwrap()
    );

    assert_out_of_reach(
        &server,
        Method::PATCH,
        &meta,
        Some(&json!({"folder_id": "{id}"})),
        "a",
        &b_folder,
    )
    .await;
    assert_out_of_reach(
        &server,
        Method::POST,
        "/v1/studio/folders",
        Some(&json!({"name": "nested", "parent_id": "{id}"})),
        "a",
        &b_folder,
    )
    .await;
    let (_, filed) = call(&server, Method::GET, &meta, "a", None).await;
    assert!(filed["folder_id"].is_null(), "{filed}");

    // Its own folders take it.
    let (status, filed) = call(
        &server,
        Method::PATCH,
        &meta,
        "a",
        Some(&json!({"folder_id": a_folder})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{filed}");
    assert_eq!(filed["folder_id"], a_folder.as_str());
    let nested = folder("a", json!({"name": "nested", "parent_id": a_folder})).await;
    assert_eq!(
        listed(&server, "a", "/v1/studio/folders", "folders").await,
        [a_folder.clone(), nested]
    );
    assert_eq!(
        listed(&server, "b", "/v1/studio/folders", "folders").await,
        [b_folder]
    );
}

/// A project speaks only saved voices its tenant can use: creating,
/// revoicing, giving a paragraph another tenant's voice, or restoring a
/// snapshot that names one, answers like a voice that does not exist; an
/// admin editing the project is held to the project's tenant's voices.
#[tokio::test]
async fn studio_speaks_only_its_tenants_voices() {
    let server = TestServer::new("studio-voice-tenancy");
    let a_voice = seed_voice(&server, &scope("a"), "Ada").await;
    let b_voice = seed_voice(&server, &scope("b"), "Bea").await;
    let admin_voice = seed_voice(&server, &scope("anonymous"), "Admin").await;
    let saved = |voice: &str| {
        json!({
            "model_id": CLONING_MODEL,
            "voice_mode": "saved",
            "saved_voice_id": voice,
            "source_text": "Hello there.\n\nGoodbye now.",
        })
    };

    assert_out_of_reach(
        &server,
        Method::POST,
        "/v1/studio/projects",
        Some(&saved("{id}")),
        "a",
        &b_voice.id,
    )
    .await;
    let (status, project) = call(
        &server,
        Method::POST,
        "/v1/studio/projects",
        "a",
        Some(&saved(&a_voice.id)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{project}");
    let project_id = project["id"].as_str().unwrap().to_string();
    let segment_id = project["segments"][0]["id"].as_str().unwrap().to_string();
    let path = format!("/v1/studio/projects/{project_id}");

    let revoice = json!({"voice_mode": "saved", "saved_voice_id": "{id}"});
    let paragraph = format!("{path}/segments/{segment_id}");
    for (route, voice) in [(&path, &b_voice), (&paragraph, &b_voice)] {
        assert_out_of_reach(
            &server,
            Method::PATCH,
            route,
            Some(&revoice),
            "a",
            &voice.id,
        )
        .await;
    }
    // The admin edits a's project with a's voices, not its own.
    assert_out_of_reach(
        &server,
        Method::PATCH,
        &path,
        Some(&revoice),
        "anonymous",
        &admin_voice.id,
    )
    .await;

    // A snapshot that names a voice a can't use (here written in by hand)
    // does not restore; one naming a's own does.
    let snapshot = |label: &'static str| {
        let server = &server;
        let path = &path;
        async move {
            let (status, snapshot) = call(
                server,
                Method::POST,
                &format!("{path}/snapshots"),
                "a",
                Some(&json!({"label": label})),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{snapshot}");
            snapshot["id"].as_str().unwrap().to_string()
        }
    };
    let foreign = snapshot("foreign").await;
    let missing = snapshot("missing").await;
    let own = snapshot("own").await;
    for (snapshot_id, voice) in [(&foreign, b_voice.id.as_str()), (&missing, MISSING_ID)] {
        execute(
            &server,
            "UPDATE studio_project_snapshots SET project_json = REPLACE(project_json, ?1, ?2) WHERE id = ?3",
            vec![
                a_voice.id.as_str().into(),
                voice.into(),
                snapshot_id.as_str().into(),
            ],
        )
        .await;
    }
    let restore = |snapshot_id: &str| format!("{path}/snapshots/{snapshot_id}/restore");
    let refused = call(
        &server,
        Method::POST,
        &restore(&foreign),
        "a",
        Some(&json!({})),
    )
    .await;
    assert_eq!(refused.0, StatusCode::NOT_FOUND, "{}", refused.1);
    assert_eq!(
        refused,
        call(
            &server,
            Method::POST,
            &restore(&missing),
            "a",
            Some(&json!({}))
        )
        .await,
        "another tenant's voice answers like a missing one"
    );
    let (_, current) = call(&server, Method::GET, &path, "a", None).await;
    assert_eq!(current["saved_voice_id"], a_voice.id.as_str());
    let (status, restored) =
        call(&server, Method::POST, &restore(&own), "a", Some(&json!({}))).await;
    assert_eq!(status, StatusCode::OK, "{restored}");
    assert_eq!(restored["saved_voice_id"], a_voice.id.as_str());
    let restored_ids = restored["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|segment| segment["id"].as_str().unwrap().to_string())
        .collect::<Vec<_>>();
    for id in &restored_ids {
        assert_eq!(
            row_scopes(&server, "studio_project_segments", "id", id).await,
            [scope("a").as_str()],
            "restored paragraphs are the project's tenant's"
        );
    }
}

/// The worker claims a render of any tenant's, and the claim names the
/// project's tenant; the render then acts in that tenant's scope (H5): it
/// finds the project only there, and the context it would synthesize with,
/// for the voices it speaks and the record and audio it writes, is that
/// tenant's, not an admin's.
#[tokio::test]
async fn a_render_runs_as_its_projects_tenant() {
    let server = TestServer::new("studio-render-tenancy");
    let a = scope("a");
    let project = create_project(&server, "a", "One line.\n\nAnother line.").await;
    let project_id = project["id"].as_str().unwrap().to_string();
    let path = format!("/v1/studio/projects/{project_id}");
    let (status, job) = call(
        &server,
        Method::POST,
        &format!("{path}/render-jobs"),
        "a",
        Some(&json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{job}");

    let claim = server
        .state
        .studio_store
        .claim_next_render()
        .await
        .unwrap()
        .expect("a's paragraph is queued");
    assert_eq!(claim.project_id, project_id);
    assert_eq!(claim.scope, a);
    let ctx = render_context(&claim);
    assert_eq!(ctx.tenant_scope(), a);
    assert_eq!(ctx.tenant_key(), a.key());
    assert!(!ctx.is_admin());
    assert_eq!(RecordScope::own(&ctx), RecordScope::Tenant(a.clone()));
    assert_eq!(RecordScope::reachable(&ctx), RecordScope::Tenant(a.clone()));

    // No model is downloaded, so the render fails the job before it
    // synthesizes; it got that far only by finding a's project in a's
    // scope (a project it can't find is left alone, still rendering).
    render_claim(&server.state, &claim).await;
    let (_, current) = call(&server, Method::GET, &path, "a", None).await;
    for segment in current["segments"].as_array().unwrap() {
        assert_eq!(segment["render_state"], "failed", "{segment}");
        assert!(
            segment["render_error"]
                .as_str()
                .unwrap()
                .contains("isn't downloaded"),
            "{segment}"
        );
    }
    assert!(server
        .state
        .studio_store
        .claim_next_render()
        .await
        .unwrap()
        .is_none());
    let (_, jobs) = call(
        &server,
        Method::GET,
        &format!("{path}/render-jobs"),
        "a",
        None,
    )
    .await;
    assert_eq!(jobs["jobs"][0]["status"], "failed");
    // The metadata the finished job wrote is a's.
    assert_eq!(
        row_scopes(&server, "studio_project_meta", "project_id", &project_id).await,
        [a.as_str()]
    );
}

/// A single-user install keeps its Studio: projects, folders and the
/// text-to-speech audio of projects rendered before Studio had its own,
/// all stored before records had a scope, are the local user's. It lists
/// and reads them as before; any other tenant reaches none of them.
#[tokio::test]
async fn a_single_user_installs_studio_stays_reachable() {
    let server = TestServer::new("studio-tenancy-noop");
    // Rows as an existing install has them: no scope written.
    execute(
        &server,
        "INSERT INTO studio_projects (id, created_at, updated_at, name, source_text, model_id, voice_mode, speaker) VALUES ('legacy-project', 1, 1, 'Legacy', 'An old line.', ?1, 'built_in', 'af_heart')",
        vec![MODEL.into()],
    )
    .await;
    let legacy_take = seed_speech(
        &server,
        &TenantScope::anonymous(),
        SpeechRouteKind::TextToSpeech,
    )
    .await;
    execute(
        &server,
        "INSERT INTO studio_project_segments (id, project_id, position, text, speech_record_id, updated_at) VALUES ('legacy-segment', 'legacy-project', 0, 'An old line.', ?1, 1)",
        vec![legacy_take.id.as_str().into()],
    )
    .await;
    execute(
        &server,
        "INSERT INTO studio_project_folders (id, created_at, updated_at, name) VALUES ('legacy-folder', 1, 1, 'Old folder')",
        Vec::new(),
    )
    .await;

    assert_eq!(
        listed(&server, "anonymous", "/v1/studio/projects", "projects").await,
        ["legacy-project"]
    );
    assert_eq!(
        listed(&server, "anonymous", "/v1/studio/folders", "folders").await,
        ["legacy-folder"]
    );
    let (status, project) = call(
        &server,
        Method::GET,
        "/v1/studio/projects/legacy-project",
        "anonymous",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{project}");
    assert_eq!(project["segments"][0]["render_state"], "rendered");
    assert_eq!(
        project["segments"][0]["speech_record_id"],
        legacy_take.id.as_str()
    );
    let audio = "/v1/studio/projects/legacy-project/segments/legacy-segment/audio";
    let response = request(&server, Method::GET, audio, "anonymous", None).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(bytes(response).await, wav());
    let export = "/v1/studio/projects/legacy-project/audio";
    assert_eq!(
        request(&server, Method::GET, export, "anonymous", None)
            .await
            .status(),
        StatusCode::OK
    );
    let (status, filed) = call(
        &server,
        Method::PATCH,
        "/v1/studio/projects/legacy-project/meta",
        "anonymous",
        Some(&json!({"folder_id": "legacy-folder"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{filed}");

    assert!(listed(&server, "b", "/v1/studio/projects", "projects")
        .await
        .is_empty());
    for route in [
        "/v1/studio/projects/{id}",
        "/v1/studio/projects/{id}/segments/legacy-segment/audio",
    ] {
        assert_out_of_reach(&server, Method::GET, route, None, "b", "legacy-project").await;
    }
}
