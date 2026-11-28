//! Chat threads through the router: a tenant lists, counts, searches and
//! reaches only its own threads and their messages; another tenant's answer
//! the same `404` as an id that names nothing, without waiting on (or
//! holding up) the thread's turn; an admin reaches every tenant's by id
//! without listing them.

use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::response::Response;
use izwi_hooks::TenantScope;
use sea_orm::ConnectionTrait;
use serde_json::{json, Value};

use crate::api::openai::files::tests::{json as read_json, TestServer};
use crate::chat_store::{ChatThreadMessage, ChatTurn, TurnPlacement};
use crate::db::{raw, StoreDatabase};
use crate::tenancy::RecordScope;

/// An id no thread has.
const MISSING_ID: &str = "00000000-0000-4000-8000-000000000000";
/// A chat model the catalog knows. None is loaded: no request below that
/// another tenant makes gets as far as generating.
pub(crate) const MODEL: &str = "Qwen3.5-0.8B";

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

async fn status(server: &TestServer, method: Method, path: &str, tenant: &str) -> StatusCode {
    request(server, method, path, tenant, None).await.status()
}

/// `tenant`'s `method` on `route` (`{id}` standing for `id`, `{message}`
/// for `message`) answers the same `404` as it does for a thread that does
/// not exist, and answers at once: it does not wait for the thread's turn.
async fn assert_out_of_reach(
    server: &TestServer,
    method: Method,
    route: &str,
    body: Option<&Value>,
    tenant: &str,
    id: &str,
    message: &str,
) {
    let answer = |id: &str| {
        let method = method.clone();
        let path = route.replace("{id}", id).replace("{message}", message);
        async move {
            let response = tokio::time::timeout(
                Duration::from_secs(10),
                request(server, method.clone(), &path, tenant, body),
            )
            .await
            .unwrap_or_else(|_| panic!("{method} {path} for {tenant} waited on the thread"));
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
        "{method} {route}: another tenant's thread answers like a missing one"
    );
}

/// The ids and `total_count` of `tenant`'s `GET path`.
async fn listed(server: &TestServer, tenant: &str, path: &str) -> (Vec<String>, u64) {
    let response = request(server, Method::GET, path, tenant, None).await;
    assert_eq!(response.status(), StatusCode::OK, "{path} for {tenant}");
    let body = read_json(response).await;
    let ids = body["threads"]
        .as_array()
        .unwrap()
        .iter()
        .map(|thread| thread["id"].as_str().unwrap().to_string())
        .collect();
    (ids, body["total_count"].as_u64().unwrap())
}

/// One exchange in `owner`'s thread `thread_id`, stored as a finished turn.
pub(crate) async fn seed_exchange(
    server: &TestServer,
    owner: &TenantScope,
    thread_id: &str,
    question: &str,
    answer: &str,
) -> (ChatThreadMessage, ChatThreadMessage) {
    let store = &server.state.chat_store;
    let in_scope = RecordScope::Tenant(owner.clone());
    let pending = store
        .prepare_user_message(thread_id.to_string(), question.to_string(), None, &in_scope)
        .await
        .expect("pending message");
    store
        .commit_turn(ChatTurn {
            user_message: pending,
            assistant_content: answer.to_string(),
            model_id: MODEL.to_string(),
            tokens_generated: Some(2),
            generation_time_ms: Some(1.0),
            reasoning_ms: None,
            finish_reason: Some("stop".to_string()),
            system_prompt_update: None,
            placement: TurnPlacement::Append,
            scope: in_scope,
        })
        .await
        .expect("turn")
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

/// Tenant b neither lists, counts nor searches tenant a's thread, and
/// reaches it by no route: the thread, its messages, rename, delete, title,
/// a new message, an edit, a message delete or a regenerate. None of those
/// waits on a's running turn. a's thread is intact and a's; the admin
/// reaches it by id without listing it.
#[tokio::test]
async fn chat_threads_stay_with_their_tenant() {
    let server = TestServer::new("chat-tenancy");
    let response = request(
        &server,
        Method::POST,
        "/v1/chat/threads",
        "a",
        Some(&json!({"title": "Secret plans", "system_prompt": "Secret prompt"})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let id = read_json(response).await["id"]
        .as_str()
        .unwrap()
        .to_string();
    let a = scope("a");
    assert_eq!(
        column(&server, "chat_threads", "tenant_scope", &id).await,
        a.as_str()
    );
    let (user, reply) = seed_exchange(&server, &a, &id, "Secret question", "Secret answer").await;
    assert_eq!(
        column(&server, "chat_messages", "tenant_scope", &reply.id).await,
        a.as_str(),
        "a message carries its thread's scope"
    );

    for path in [
        "/v1/chat/threads",
        "/v1/chat/threads?q=Secret",
        "/v1/chat/threads?limit=10",
    ] {
        assert_eq!(listed(&server, "b", path).await, (Vec::new(), 0), "{path}");
        assert_eq!(
            listed(&server, "a", path).await,
            (vec![id.clone()], 1),
            "{path}"
        );
    }

    // a's turn is running: b's requests must not wait for it.
    let turn = server.state.chat_store.lock_turn(&id).await;
    let rename = json!({"title": "Mine", "system_prompt": "Mine"});
    let send = json!({"model": MODEL, "content": "Mine"});
    let regenerate = json!({"model": MODEL});
    let empty = json!({});
    let thread = "/v1/chat/threads/{id}";
    let messages = "/v1/chat/threads/{id}/messages";
    let message = "/v1/chat/threads/{id}/messages/{message}";
    for (method, route, body, message_id) in [
        (Method::GET, thread, None, &reply.id),
        (Method::PATCH, thread, Some(&rename), &reply.id),
        (Method::DELETE, thread, None, &reply.id),
        (Method::GET, messages, None, &reply.id),
        (Method::POST, messages, Some(&send), &reply.id),
        (
            Method::POST,
            "/v1/chat/threads/{id}/title",
            Some(&empty),
            &reply.id,
        ),
        (Method::PATCH, message, Some(&send), &user.id),
        (Method::DELETE, message, None, &reply.id),
        (
            Method::POST,
            "/v1/chat/threads/{id}/messages/{message}/regenerate",
            Some(&regenerate),
            &reply.id,
        ),
    ] {
        assert_out_of_reach(&server, method, route, body, "b", &id, message_id).await;
    }
    drop(turn);

    let response = request(
        &server,
        Method::GET,
        &format!("/v1/chat/threads/{id}"),
        "a",
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let detail = read_json(response).await;
    assert_eq!(detail["thread"]["title"], "Secret plans");
    assert_eq!(detail["thread"]["system_prompt"], "Secret prompt");
    let contents: Vec<_> = detail["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["content"].as_str().unwrap())
        .collect();
    assert_eq!(contents, ["Secret question", "Secret answer"]);

    // The admin reaches a's thread by id, but lists only its own.
    for path in [
        format!("/v1/chat/threads/{id}"),
        format!("/v1/chat/threads/{id}/messages"),
    ] {
        assert_eq!(
            status(&server, Method::GET, &path, "anonymous").await,
            StatusCode::OK,
            "{path}"
        );
    }
    assert_eq!(
        listed(&server, "anonymous", "/v1/chat/threads").await,
        (Vec::new(), 0)
    );

    // b's own thread is b's alone.
    let response = request(
        &server,
        Method::POST,
        "/v1/chat/threads",
        "b",
        Some(&json!({"title": "Other plans"})),
    )
    .await;
    let b_id = read_json(response).await["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        listed(&server, "b", "/v1/chat/threads").await,
        (vec![b_id.clone()], 1)
    );
    assert_eq!(
        listed(&server, "a", "/v1/chat/threads").await,
        (vec![id.clone()], 1)
    );
    assert_eq!(
        status(
            &server,
            Method::DELETE,
            &format!("/v1/chat/threads/{id}"),
            "a"
        )
        .await,
        StatusCode::OK
    );
}

/// A single-user install keeps working: threads and messages stored before
/// records had a tenant are `anonymous`, and the local anonymous principal
/// lists, searches, reads, renames, titles and deletes them as before. No
/// other tenant sees them.
#[tokio::test]
async fn existing_anonymous_threads_stay_readable_by_the_local_user() {
    let server = TestServer::new("chat-noop");
    // Rows as an install wrote them before threads had a scope.
    let database = StoreDatabase::new(server.root.join("izwi.sqlite3"));
    let db = database.connection().await.expect("database");
    for (sql, values) in [
        (
            "INSERT INTO chat_threads (id, title, model_id, system_prompt, created_at, updated_at) \
             VALUES ('legacy-thread', 'New chat', NULL, NULL, 1, 3)",
            Vec::new(),
        ),
        (
            "INSERT INTO chat_messages (id, thread_id, role, content, created_at) \
             VALUES (?1, 'legacy-thread', 'user', 'Name one local planet', 2)",
            vec!["legacy-user".into()],
        ),
        (
            "INSERT INTO chat_messages (id, thread_id, role, content, created_at) \
             VALUES (?1, 'legacy-thread', 'assistant', 'Mars.', 3)",
            vec!["legacy-reply".into()],
        ),
    ] {
        db.execute_raw(raw::statement(db, sql, values).unwrap())
            .await
            .expect("legacy row");
    }
    assert_eq!(
        column(&server, "chat_threads", "tenant_scope", "legacy-thread").await,
        "anonymous"
    );

    for path in ["/v1/chat/threads", "/v1/chat/threads?q=local"] {
        assert_eq!(
            listed(&server, "anonymous", path).await,
            (vec!["legacy-thread".to_string()], 1),
            "{path}"
        );
        assert_eq!(listed(&server, "a", path).await, (Vec::new(), 0), "{path}");
    }
    for path in [
        "/v1/chat/threads/legacy-thread",
        "/v1/chat/threads/legacy-thread/messages",
    ] {
        assert_eq!(
            status(&server, Method::GET, path, "anonymous").await,
            StatusCode::OK,
            "{path}"
        );
        assert_eq!(
            status(&server, Method::GET, path, "a").await,
            StatusCode::NOT_FOUND,
            "{path} for a"
        );
    }

    // No model is loaded: the title is the first message's opening words.
    let response = request(
        &server,
        Method::POST,
        "/v1/chat/threads/legacy-thread/title",
        "anonymous",
        Some(&json!({})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(read_json(response).await["title"], "Name one local planet");
    let response = request(
        &server,
        Method::PATCH,
        "/v1/chat/threads/legacy-thread",
        "anonymous",
        Some(&json!({"title": "Planets"})),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(read_json(response).await["title"], "Planets");
    assert_eq!(
        status(
            &server,
            Method::DELETE,
            "/v1/chat/threads/legacy-thread/messages/legacy-reply",
            "anonymous"
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(
        status(
            &server,
            Method::DELETE,
            "/v1/chat/threads/legacy-thread",
            "anonymous"
        )
        .await,
        StatusCode::OK
    );
}
