//! The voice agent's records through the router: each tenant has its own
//! voice profile, observations, sessions and first-run state; another
//! tenant's session answers the same `404` as an id that names nothing; an
//! admin reaches every tenant's session by id without listing it. The
//! analytics preference is the install's: everyone reads it, only an admin
//! changes it.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::response::Response;
use izwi_hooks::TenantScope;
use sea_orm::ConnectionTrait;
use serde_json::{json, Value};

use crate::api::openai::files::tests::{bytes, json as read_json, TestServer};
use crate::db::{raw, StoreDatabase};
use crate::tenancy::RecordScope;
use crate::voice_defaults::DEFAULT_VOICE_PROFILE_ID;
use crate::voice_observation_store::CandidateObservation;
use crate::voice_store::CreateVoiceTurnRequest;

/// An id no session has.
const MISSING_ID: &str = "00000000-0000-4000-8000-000000000000";

/// The scope of the test tenant `tenant` (`anonymous` is the local
/// anonymous principal, the plain server's admin).
fn scope(tenant: &str) -> TenantScope {
    if tenant == "anonymous" {
        TenantScope::anonymous()
    } else {
        TenantScope::for_tenant(tenant)
    }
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

/// `tenant`'s `method` on `path` answers `200`; its JSON body.
async fn ok(
    server: &TestServer,
    method: Method,
    path: &str,
    tenant: &str,
    body: Option<&Value>,
) -> Value {
    let response = request(server, method.clone(), path, tenant, body).await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "{method} {path} for {tenant}"
    );
    read_json(response).await
}

/// `tenant`'s `method` on `route` (`{id}` standing for `id`) answers the
/// same `404` as it does for a session that does not exist.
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
            bytes(response).await
        }
    };
    assert_eq!(
        answer(id).await,
        answer(MISSING_ID).await,
        "{method} {route}: another tenant's session answers like a missing one"
    );
}

/// The ids of `tenant`'s voice sessions.
async fn listed_sessions(server: &TestServer, tenant: &str) -> Vec<String> {
    ok(server, Method::GET, "/v1/voice/sessions", tenant, None)
        .await
        .as_array()
        .unwrap()
        .iter()
        .map(|session| session["id"].as_str().unwrap().to_string())
        .collect()
}

/// The summaries of `tenant`'s remembered observations.
async fn listed_observations(server: &TestServer, tenant: &str) -> Vec<String> {
    ok(server, Method::GET, "/v1/voice/observations", tenant, None)
        .await
        .as_array()
        .unwrap()
        .iter()
        .map(|observation| observation["summary"].as_str().unwrap().to_string())
        .collect()
}

/// The value of `column` on the row `id` of `table`.
async fn column(server: &TestServer, table: &str, column: &str, id: &str) -> String {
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

/// A finished turn in `owner`'s session `session_id`.
pub(crate) async fn seed_turn(
    server: &TestServer,
    owner: &TenantScope,
    session_id: &str,
    said: &str,
) {
    let store = &server.state.voice_store;
    let in_scope = RecordScope::Tenant(owner.clone());
    let turn = store
        .create_turn(
            CreateVoiceTurnRequest {
                turn_id: None,
                session_id: session_id.to_string(),
                utterance_id: "utt-1".to_string(),
                utterance_seq: 1,
                mode: "modular".to_string(),
                vad_end_reason: None,
                asr_model_id: None,
                text_model_id: None,
                tts_model_id: None,
                s2s_model_id: None,
                speaker: None,
            },
            &in_scope,
        )
        .await
        .expect("turn");
    store
        .update_turn_transcript(turn.id.clone(), said.to_string(), None, None, &in_scope)
        .await
        .expect("transcript");
    store
        .complete_turn(turn.id, "ok", None, &in_scope)
        .await
        .expect("complete");
}

/// Remember `summary` on `owner`'s profile; the observation's id.
pub(crate) async fn seed_observation(
    server: &TestServer,
    owner: &TenantScope,
    summary: &str,
) -> String {
    let profile = server
        .state
        .voice_store
        .get_or_create_profile(owner)
        .await
        .expect("profile");
    server
        .state
        .voice_observation_store
        .upsert_candidates(
            profile.id,
            owner,
            None,
            Some(summary.to_string()),
            None,
            vec![CandidateObservation {
                category: "preference".to_string(),
                summary: summary.to_string(),
                confidence: 0.9,
            }],
        )
        .await
        .expect("observation")
        .remove(0)
        .id
}

/// Tenant b has its own voice profile and memory, neither lists nor
/// reaches tenant a's voice session by any route (read, turns, update, end,
/// export, delete), and cannot start a session on a's profile or forget
/// a's observations. a's records are intact; the admin reaches a's session
/// by id without listing it.
#[tokio::test]
async fn voice_records_stay_with_their_tenant() {
    let server = TestServer::new("voice-tenancy");
    let (a, b) = (scope("a"), scope("b"));

    // Each tenant gets a profile of its own on first use.
    let a_profile = ok(&server, Method::GET, "/v1/voice/profile", "a", None).await;
    let a_profile_id = a_profile["id"].as_str().unwrap().to_string();
    assert_ne!(a_profile_id, DEFAULT_VOICE_PROFILE_ID);
    assert_eq!(
        column(&server, "voice_profiles", "tenant_scope", &a_profile_id).await,
        a.as_str()
    );
    let patched = ok(
        &server,
        Method::PATCH,
        "/v1/voice/profile",
        "a",
        Some(&json!({"name": "Secret agent", "system_prompt": "Secret prompt"})),
    )
    .await;
    assert_eq!(patched["id"], a_profile_id.as_str());
    assert_eq!(patched["system_prompt"], "Secret prompt");
    let b_profile = ok(&server, Method::GET, "/v1/voice/profile", "b", None).await;
    assert_ne!(b_profile["id"], a_profile_id.as_str());
    assert_eq!(
        b_profile["system_prompt"],
        b_profile["default_system_prompt"]
    );
    let local = ok(&server, Method::GET, "/v1/voice/profile", "anonymous", None).await;
    assert_eq!(local["id"], DEFAULT_VOICE_PROFILE_ID);
    assert_eq!(local["system_prompt"], local["default_system_prompt"]);

    // a's session takes a's scope and profile; its turn takes the session's.
    let created = ok(
        &server,
        Method::POST,
        "/v1/voice/sessions",
        "a",
        Some(&json!({})),
    )
    .await;
    let id = created["session"]["id"].as_str().unwrap().to_string();
    assert_eq!(created["session"]["profile_id"], a_profile_id.as_str());
    assert_eq!(created["session"]["system_prompt"], "Secret prompt");
    assert_eq!(
        column(&server, "voice_sessions", "tenant_scope", &id).await,
        a.as_str()
    );
    seed_turn(&server, &a, &id, "Secret words").await;
    let turn_id = ok(
        &server,
        Method::GET,
        &format!("/v1/voice/sessions/{id}/turns"),
        "a",
        None,
    )
    .await[0]["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        column(&server, "voice_turns", "tenant_scope", &turn_id).await,
        a.as_str()
    );
    // The agent's memory of a's session, as a's socket keeps it.
    let thread = server
        .state
        .chat_store
        .create_voice_thread(id.clone(), None, &a)
        .await
        .expect("voice thread");

    assert_eq!(listed_sessions(&server, "b").await, Vec::<String>::new());
    assert_eq!(
        listed_sessions(&server, "a").await,
        std::slice::from_ref(&id)
    );

    let prompt = json!({"system_prompt": "Mine now"});
    let ended = json!({"ended": true});
    let session = "/v1/voice/sessions/{id}";
    for (method, route, body) in [
        (Method::GET, session, None),
        (Method::GET, "/v1/voice/sessions/{id}/turns", None),
        (Method::PATCH, session, Some(&prompt)),
        (Method::PATCH, session, Some(&ended)),
        (Method::POST, "/v1/voice/sessions/{id}/end", None),
        (Method::GET, "/v1/voice/sessions/{id}/export", None),
        (
            Method::GET,
            "/v1/voice/sessions/{id}/export?format=text",
            None,
        ),
        (Method::DELETE, session, None),
    ] {
        assert_out_of_reach(&server, method, route, body, "b", &id).await;
    }

    // b cannot start a session on a's profile.
    let response = request(
        &server,
        Method::POST,
        "/v1/voice/sessions",
        "b",
        Some(&json!({"profile_id": a_profile_id})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // Observations follow the profile: b neither reads, forgets nor clears
    // a's.
    let a_observation = seed_observation(&server, &a, "User is called Ada").await;
    assert_eq!(
        column(
            &server,
            "voice_observations",
            "tenant_scope",
            &a_observation
        )
        .await,
        a.as_str()
    );
    seed_observation(&server, &b, "User is called Bo").await;
    assert_eq!(
        listed_observations(&server, "b").await,
        ["User is called Bo"]
    );
    let response = request(
        &server,
        Method::DELETE,
        &format!("/v1/voice/observations/{a_observation}"),
        "b",
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let cleared = ok(&server, Method::DELETE, "/v1/voice/observations", "b", None).await;
    assert_eq!(cleared["cleared"], 1);
    assert_eq!(
        listed_observations(&server, "a").await,
        ["User is called Ada"]
    );
    assert_eq!(
        listed_observations(&server, "anonymous").await,
        Vec::<String>::new()
    );

    // a's session is intact: its prompt, its turn, still open, its memory.
    let detail = ok(
        &server,
        Method::GET,
        &format!("/v1/voice/sessions/{id}"),
        "a",
        None,
    )
    .await;
    assert_eq!(detail["session"]["system_prompt"], "Secret prompt");
    assert!(detail["session"]["ended_at"].is_null());
    assert_eq!(detail["turns"][0]["user_text"], "Secret words");
    assert!(server
        .state
        .chat_store
        .get_thread(thread.id.clone(), &RecordScope::Tenant(a.clone()))
        .await
        .expect("thread")
        .is_some());
    let local = ok(&server, Method::GET, "/v1/voice/profile", "anonymous", None).await;
    assert_eq!(local["system_prompt"], local["default_system_prompt"]);

    // The admin reaches a's session by id, but lists only its own.
    for path in [
        format!("/v1/voice/sessions/{id}"),
        format!("/v1/voice/sessions/{id}/turns"),
        format!("/v1/voice/sessions/{id}/export"),
    ] {
        ok(&server, Method::GET, &path, "anonymous", None).await;
    }
    assert_eq!(
        listed_sessions(&server, "anonymous").await,
        Vec::<String>::new()
    );

    // a deletes its session, and the agent's memory of it goes too.
    ok(
        &server,
        Method::DELETE,
        &format!("/v1/voice/sessions/{id}"),
        "a",
        None,
    )
    .await;
    assert!(server
        .state
        .chat_store
        .get_thread(thread.id, &RecordScope::All)
        .await
        .expect("thread")
        .is_none());
}

/// First-run setup is each tenant's own; the analytics choice is the
/// install's: every tenant reads it, only the admin changes it.
#[tokio::test]
async fn onboarding_is_per_tenant_and_analytics_is_the_admins() {
    let server = TestServer::new("onboarding-tenancy");

    let done = ok(
        &server,
        Method::POST,
        "/v1/onboarding/complete",
        "a",
        Some(&json!({})),
    )
    .await;
    assert_eq!(done["completed"], true);
    assert_eq!(
        column(
            &server,
            "onboarding_state",
            "tenant_scope",
            scope("a").as_str()
        )
        .await,
        scope("a").as_str()
    );
    for tenant in ["b", "anonymous"] {
        let state = ok(&server, Method::GET, "/v1/onboarding", tenant, None).await;
        assert_eq!(state["completed"], false, "{tenant}");
    }
    ok(
        &server,
        Method::POST,
        "/v1/onboarding/complete",
        "anonymous",
        Some(&json!({})),
    )
    .await;
    let reset = ok(
        &server,
        Method::POST,
        "/v1/onboarding/reset",
        "a",
        Some(&json!({})),
    )
    .await;
    assert_eq!(reset["completed"], false);
    let local = ok(&server, Method::GET, "/v1/onboarding", "anonymous", None).await;
    assert_eq!(
        local["completed"], true,
        "a's reset leaves the local user's"
    );

    // A tenant's write is refused and changes nothing.
    let opt_in = json!({"opt_in": true});
    let response = request(
        &server,
        Method::PUT,
        "/v1/preferences/analytics",
        "b",
        Some(&opt_in),
    )
    .await;
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let preferences = ok(&server, Method::GET, "/v1/preferences", "b", None).await;
    assert_eq!(preferences["analytics_opt_in"], false);

    // The admin's is the install's, which every tenant reads.
    let changed = ok(
        &server,
        Method::PUT,
        "/v1/preferences/analytics",
        "anonymous",
        Some(&opt_in),
    )
    .await;
    assert_eq!(changed["analytics_opt_in"], true);
    for tenant in ["a", "b", "anonymous"] {
        let preferences = ok(&server, Method::GET, "/v1/preferences", tenant, None).await;
        assert_eq!(preferences["analytics_opt_in"], true, "{tenant}");
        let onboarding = ok(&server, Method::GET, "/v1/onboarding", tenant, None).await;
        assert_eq!(onboarding["analytics_opt_in"], true, "{tenant}");
    }
}

/// A single-user install keeps working: its profile is still
/// `voice_profile_default`, its first-run state the `default` row, and the
/// sessions, turns and observations stored before records had a scope are
/// `anonymous`, so the local anonymous principal lists, reads, exports and
/// deletes them as before. No other tenant sees them.
#[tokio::test]
async fn existing_anonymous_voice_records_stay_readable_by_the_local_user() {
    let server = TestServer::new("voice-noop");
    // Rows as an install wrote them before voice records had a scope.
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    for sql in [
        "UPDATE voice_profiles SET system_prompt = 'Local prompt' \
         WHERE id = 'voice_profile_default'",
        "INSERT INTO voice_sessions (id, profile_id, mode, system_prompt, created_at, updated_at) \
         VALUES ('legacy-session', 'voice_profile_default', 'modular', 'Local prompt', 1, 2)",
        "INSERT INTO voice_turns (id, session_id, utterance_id, utterance_seq, mode, status, \
         user_text, assistant_text, created_at, updated_at) \
         VALUES ('legacy-turn', 'legacy-session', 'utt-1', 1, 'modular', 'ok', \
         'Name a planet', 'Mars.', 2, 2)",
        "INSERT INTO voice_observations (id, profile_id, category, summary, canonical_summary, \
         confidence, times_seen, created_at, updated_at) \
         VALUES ('legacy-observation', 'voice_profile_default', 'preference', \
         'User likes planets', 'preference:user likes planets', 0.9, 1, 1, 1)",
        "INSERT INTO onboarding_state (id, completed_at, analytics_opt_in) \
         VALUES ('default', 5, 1)",
    ] {
        db.execute_raw(raw::statement(db, sql, Vec::new()).unwrap())
            .await
            .expect("legacy row");
    }
    for (table, id) in [
        ("voice_profiles", DEFAULT_VOICE_PROFILE_ID),
        ("voice_sessions", "legacy-session"),
        ("voice_turns", "legacy-turn"),
        ("voice_observations", "legacy-observation"),
        ("onboarding_state", "default"),
    ] {
        assert_eq!(
            column(&server, table, "tenant_scope", id).await,
            "anonymous",
            "{table}"
        );
    }

    let profile = ok(&server, Method::GET, "/v1/voice/profile", "anonymous", None).await;
    assert_eq!(profile["id"], DEFAULT_VOICE_PROFILE_ID);
    assert_eq!(profile["system_prompt"], "Local prompt");
    assert_eq!(
        listed_sessions(&server, "anonymous").await,
        ["legacy-session"]
    );
    assert_eq!(
        listed_observations(&server, "anonymous").await,
        ["User likes planets"]
    );
    let onboarding = ok(&server, Method::GET, "/v1/onboarding", "anonymous", None).await;
    assert_eq!(onboarding["completed"], true);
    assert_eq!(onboarding["completed_at"], 5);
    assert_eq!(onboarding["analytics_opt_in"], true);

    let detail = ok(
        &server,
        Method::GET,
        "/v1/voice/sessions/legacy-session",
        "anonymous",
        None,
    )
    .await;
    assert_eq!(detail["turns"][0]["assistant_text"], "Mars.");
    let export = request(
        &server,
        Method::GET,
        "/v1/voice/sessions/legacy-session/export?format=text",
        "anonymous",
        None,
    )
    .await;
    assert_eq!(export.status(), StatusCode::OK);
    assert!(String::from_utf8(bytes(export).await)
        .unwrap()
        .contains("User: Name a planet"));

    // Another tenant sees none of it.
    assert_eq!(listed_sessions(&server, "a").await, Vec::<String>::new());
    assert_eq!(
        listed_observations(&server, "a").await,
        Vec::<String>::new()
    );
    let a_onboarding = ok(&server, Method::GET, "/v1/onboarding", "a", None).await;
    assert_eq!(a_onboarding["completed"], false);
    assert_out_of_reach(
        &server,
        Method::GET,
        "/v1/voice/sessions/{id}",
        None,
        "a",
        "legacy-session",
    )
    .await;

    // The local user still changes and deletes its records.
    let session = ok(
        &server,
        Method::POST,
        "/v1/voice/sessions",
        "anonymous",
        Some(&json!({"profile_id": DEFAULT_VOICE_PROFILE_ID})),
    )
    .await;
    assert_eq!(session["session"]["profile_id"], DEFAULT_VOICE_PROFILE_ID);
    ok(
        &server,
        Method::POST,
        "/v1/voice/sessions/legacy-session/end",
        "anonymous",
        None,
    )
    .await;
    ok(
        &server,
        Method::DELETE,
        "/v1/voice/observations/legacy-observation",
        "anonymous",
        None,
    )
    .await;
    ok(
        &server,
        Method::DELETE,
        "/v1/voice/sessions/legacy-session",
        "anonymous",
        None,
    )
    .await;
    assert_eq!(
        listed_observations(&server, "anonymous").await,
        Vec::<String>::new()
    );
}
