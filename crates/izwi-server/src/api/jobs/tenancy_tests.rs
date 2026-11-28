//! `/v1/jobs` through the router: a job is the tenant's its
//! `runtime_jobs.tenant_scope` names; another tenant's job answers the same
//! `404` as a missing one on every route, and an admin reaches every
//! tenant's. A row an older node wrote keeps the column's `anonymous`
//! default while its request names its tenant, and is that tenant's.

use axum::http::{Method, StatusCode};
use izwi_hooks::TenantScope;
use sea_orm::ConnectionTrait;
use serde_json::{json, Value};

use crate::api::openai::files::tests::{json as read_json, TestServer};
use crate::batch_runtime::store::NewRuntimeJob;
use crate::batch_runtime::types::{RuntimeJob, RuntimeJobKind, RuntimeJobStatus};
use crate::db::{raw, StoreDatabase};

/// An id no job has.
const MISSING_ID: &str = "00000000-0000-4000-8000-000000000000";

/// A queued speech job of `owner`'s, its request naming `owner` as every
/// durable job's does.
async fn seed_job(server: &TestServer, owner: &TenantScope) -> RuntimeJob {
    server
        .state
        .batch_runtime_store
        .create_job(NewRuntimeJob {
            job_kind: RuntimeJobKind::TtsSpeech,
            status: RuntimeJobStatus::Queued,
            priority: 0,
            model_id: Some("Kokoro-82M".to_string()),
            capability: Some("tts".to_string()),
            route_record_kind: None,
            route_record_id: None,
            input_media_asset_id: None,
            input_text_asset_id: None,
            request_json: json!({"tenant_key": owner.key(), "input_text": "secret"}),
            model_snapshot_json: json!({}),
            retry_policy_json: json!({}),
            max_attempts: 1,
            idempotency_key: None,
            correlation_id: None,
        })
        .await
        .expect("runtime job")
}

/// Run `sql` on the server's database, binding `values`.
pub(crate) async fn execute(server: &TestServer, sql: &str, values: Vec<sea_orm::Value>) {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    db.execute_raw(raw::statement(db, sql, values).unwrap())
        .await
        .unwrap();
}

/// The scope the database stores on job `id`.
pub(crate) async fn stored_scope(server: &TestServer, id: &str) -> String {
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    db.query_one_raw(
        raw::statement(
            db,
            "SELECT tenant_scope FROM runtime_jobs WHERE id = ?1",
            vec![id.into()],
        )
        .unwrap(),
    )
    .await
    .unwrap()
    .expect("job row")
    .try_get_by_index(0)
    .unwrap()
}

/// Store job `id` as a node from before this release wrote it: under the
/// column's default, whatever its request names.
pub(crate) async fn as_an_older_node_wrote_it(server: &TestServer, id: &str) {
    execute(
        server,
        "UPDATE runtime_jobs SET tenant_scope = 'anonymous' WHERE id = ?1",
        vec![id.into()],
    )
    .await;
}

async fn status(server: &TestServer, method: Method, path: &str, tenant: &str) -> StatusCode {
    server.call(method, path, tenant).await.status()
}

/// The job routes, `{id}` standing for the job.
const ROUTES: [(Method, &str); 4] = [
    (Method::GET, "/v1/jobs/{id}"),
    (Method::GET, "/v1/jobs/{id}/artifacts"),
    (Method::POST, "/v1/jobs/{id}/cancel"),
    (Method::POST, "/v1/jobs/{id}/retry"),
];

/// `tenant` reaches job `id` by none of its routes: each answers the same
/// `404` as a missing job.
async fn assert_out_of_reach(server: &TestServer, tenant: &str, id: &str) {
    for (method, route) in ROUTES {
        let answer = |id: &str| {
            let method = method.clone();
            let path = route.replace("{id}", id);
            async move {
                let response = server.call(method.clone(), &path, tenant).await;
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
            "{method} {route} for {tenant}: out of reach answers like a missing job"
        );
    }
}

async fn job_status(server: &TestServer, id: &str) -> RuntimeJobStatus {
    server
        .state
        .batch_runtime_store
        .get_job(id)
        .await
        .unwrap()
        .expect("the job survives")
        .status
}

/// Tenant b reaches tenant a's job by no route and cancels nothing; a
/// reads it; the admin reaches it by id.
#[tokio::test]
async fn runtime_jobs_stay_with_their_tenant() {
    let server = TestServer::new("jobs-tenancy");
    let a = TenantScope::for_tenant("a");
    let job = seed_job(&server, &a).await;
    assert_eq!(stored_scope(&server, &job.id).await, a.as_str());

    assert_out_of_reach(&server, "b", &job.id).await;
    assert_eq!(job_status(&server, &job.id).await, RuntimeJobStatus::Queued);

    let path = format!("/v1/jobs/{}", job.id);
    let response = server.call(Method::GET, &path, "a").await;
    assert_eq!(response.status(), StatusCode::OK);
    let trace: Value = read_json(response).await;
    assert_eq!(trace["job"]["request_json"]["input_text"], "secret");
    assert_eq!(
        status(&server, Method::GET, &path, "anonymous").await,
        StatusCode::OK,
        "the admin reaches every tenant's job"
    );
    let cancel = format!("/v1/jobs/{}/cancel", job.id);
    assert_eq!(
        status(&server, Method::POST, &cancel, "anonymous").await,
        StatusCode::OK,
        "the admin cancels another tenant's job"
    );
    assert_eq!(
        job_status(&server, &job.id).await,
        RuntimeJobStatus::Cancelled
    );
}

/// A row an older node wrote (column `anonymous`, request naming tenant a)
/// is a's, not the local principal's: behind a trusted gateway, where the
/// local principal is no admin, a reaches it and the local principal and b
/// do not. The local principal still reaches its own `anonymous` jobs.
#[tokio::test]
async fn a_job_an_older_node_wrote_is_its_requests_tenants() {
    let server = TestServer::behind_gateway("jobs-legacy", true);
    let a = TenantScope::for_tenant("a");
    let legacy = seed_job(&server, &a).await;
    as_an_older_node_wrote_it(&server, &legacy.id).await;
    let local = seed_job(&server, &TenantScope::anonymous()).await;
    assert_eq!(stored_scope(&server, &local.id).await, "anonymous");

    let legacy_path = format!("/v1/jobs/{}", legacy.id);
    assert_eq!(
        status(&server, Method::GET, &legacy_path, "a").await,
        StatusCode::OK
    );
    assert_out_of_reach(&server, "b", &legacy.id).await;
    assert_out_of_reach(&server, "", &legacy.id).await;
    assert_out_of_reach(&server, "a", &local.id).await;
    assert_eq!(
        status(&server, Method::GET, &format!("/v1/jobs/{}", local.id), "").await,
        StatusCode::OK
    );
    assert_eq!(
        job_status(&server, &legacy.id).await,
        RuntimeJobStatus::Queued
    );
}

/// A single-user install's jobs (scope `anonymous`, requests naming no
/// tenant) stay readable by the local user.
#[tokio::test]
async fn an_existing_installs_jobs_stay_readable_by_the_local_user() {
    let server = TestServer::new("jobs-noop");
    let job = seed_job(&server, &TenantScope::anonymous()).await;
    for (method, route) in &ROUTES[..2] {
        let path = route.replace("{id}", &job.id);
        assert_eq!(
            status(&server, method.clone(), &path, "anonymous").await,
            StatusCode::OK,
            "{method} {path}"
        );
    }
}
