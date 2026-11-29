//! Tenant operations and family batches on SQLite, and on PostgreSQL when
//! `IZWI_TEST_STORE_PG_URL` is set.

use super::*;
use crate::tenant_data::{FamilyProgress, NewTenantOperation, TenantFamily, TenantOperationKind};
use std::collections::BTreeMap;

async fn exec(store: &BatchRuntimeStore, sql: &str, values: Vec<Value>) {
    let db = store.db.connection().await.unwrap();
    db.execute_raw(raw::statement(db, sql, values).unwrap())
        .await
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
}

async fn count(store: &BatchRuntimeStore, sql: &str, values: Vec<Value>) -> i64 {
    let db = store.db.connection().await.unwrap();
    db.query_one_raw(raw::statement(db, sql, values).unwrap())
        .await
        .unwrap()
        .unwrap()
        .try_get_by_index(0)
        .unwrap()
}

fn purge(scope: &str, families: Vec<TenantFamily>) -> NewTenantOperation {
    NewTenantOperation {
        kind: TenantOperationKind::Purge,
        tenant_scope: scope.to_string(),
        target_scope: None,
        tenant_id: None,
        families,
        dry_run: false,
        requested_by: None,
    }
}

/// An operation is claimed by one worker at a time; its lease lapses to
/// another; progress is saved only by the worker holding it; a cancel
/// stops a running one; and a queued purge fences its scope.
#[tokio::test]
async fn tenant_operations_are_leased_saved_and_cancelled() {
    let (store, _database) = build_store().await;
    let created = store
        .create_tenant_operation(purge("anonymous", vec![TenantFamily::Chat]))
        .await
        .unwrap();
    assert_eq!(
        created.status,
        crate::tenant_data::TenantOperationStatus::Queued
    );
    assert_eq!(
        store.purging_tenant_scopes().await.unwrap(),
        vec!["anonymous"]
    );

    let claimed = store
        .claim_tenant_operation("one", 60_000)
        .await
        .unwrap()
        .expect("claimed");
    assert_eq!(claimed.id, created.id);
    assert!(store
        .claim_tenant_operation("two", 60_000)
        .await
        .unwrap()
        .is_none());

    let mut counts = BTreeMap::new();
    counts.insert(
        TenantFamily::Chat,
        FamilyProgress {
            rows: 3,
            ..FamilyProgress::default()
        },
    );
    let saved = store
        .save_tenant_operation_progress(&created.id, "one", 60_000, &counts)
        .await
        .unwrap();
    assert!(saved.owned && !saved.cancel_requested);
    assert!(
        !store
            .save_tenant_operation_progress(&created.id, "two", 60_000, &counts)
            .await
            .unwrap()
            .owned
    );

    exec(
        &store,
        "UPDATE tenant_operations SET lease_expires_at = 0 WHERE id = ?1",
        vec![created.id.clone().into()],
    )
    .await;
    let taken = store
        .claim_tenant_operation("two", 60_000)
        .await
        .unwrap()
        .expect("the lapsed lease goes to another worker");
    assert_eq!(taken.counts[&TenantFamily::Chat].rows, 3);
    assert!(
        !store
            .save_tenant_operation_progress(&created.id, "one", 60_000, &counts)
            .await
            .unwrap()
            .owned
    );

    let cancelling = store
        .cancel_tenant_operation(&created.id)
        .await
        .unwrap()
        .unwrap();
    assert!(cancelling.cancel_requested);
    assert!(
        store
            .save_tenant_operation_progress(&created.id, "two", 60_000, &counts)
            .await
            .unwrap()
            .cancel_requested
    );
    assert!(store
        .finish_tenant_operation(
            &created.id,
            "two",
            &counts,
            TenantOperationEnd {
                status: crate::tenant_data::TenantOperationStatus::Cancelled,
                error: None,
                archive_key: None,
                expires_at: Some(5),
            },
        )
        .await
        .unwrap());
    assert!(store.purging_tenant_scopes().await.unwrap().is_empty());
    let expired = store.expired_tenant_operations(10, 8).await.unwrap();
    assert_eq!(expired.len(), 1);
    assert!(store.delete_tenant_operation(&created.id).await.unwrap());
}

/// A purge batch takes one tenant's parent rows with their children, and
/// derived media before its source; idempotency keys go with their quota
/// recounted; a reassignment moves rows with their children and leaves a
/// voice whose name the target already uses.
#[tokio::test]
async fn family_batches_touch_one_tenant() {
    let (store, _database) = build_store().await;
    let a = "a".repeat(64);
    let b = "b".repeat(64);
    for scope in [&a, &b] {
        let tag = &scope[..1];
        for sql in [
            format!("INSERT INTO chat_threads (id, title, created_at, updated_at, tenant_scope) VALUES ('thread-{tag}', 'Chat', 1, 1, ?1)"),
            format!("INSERT INTO chat_messages (id, thread_id, role, content, created_at, tenant_scope) VALUES ('message-{tag}', 'thread-{tag}', 'user', 'hi', 1, ?1)"),
            format!("INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, tenant_scope) VALUES ('source-{tag}', 1, 1, 'audio_original', 'media_upload', 'key/source-{tag}', 'audio/wav', 1, ?1)"),
            format!("INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, source_asset_id, tenant_scope) VALUES ('derived-{tag}', 1, 1, 'audio_canonical', 'media_upload', 'key/derived-{tag}', 'audio/wav', 1, 'source-{tag}', ?1)"),
            format!("INSERT INTO durable_idempotency_keys_v2 (tenant_scope, operation, idempotency_key, created_at, updated_at, expires_at, digest_version, request_digest, state, reservation_token) VALUES (?1, 'tts', 'key-{tag}', 1, 1, 99999999999999, 1, 'digest', 'committed', 'token')"),
            format!("INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('voice-{tag}', 1, 1, 'Narrator', 'w', 'audio/wav', 'key/voice-{tag}', ?1)"),
        ] {
            exec(&store, &sql, vec![scope.as_str().into()]).await;
        }
    }

    let counted = store
        .count_tenant_family(TenantFamily::Chat, TenantRows::Scope(&a))
        .await
        .unwrap();
    assert_eq!(counted.rows, 2);
    let batch = store
        .next_tenant_purge_batch(TenantFamily::Chat, TenantRows::Scope(&a), 500)
        .await
        .unwrap();
    assert_eq!(
        store
            .delete_tenant_purge_batch(TenantFamily::Chat, &batch)
            .await
            .unwrap(),
        2
    );
    assert!(store
        .next_tenant_purge_batch(TenantFamily::Chat, TenantRows::Scope(&a), 500)
        .await
        .unwrap()
        .is_empty());

    // Derived media first: the source is held back until it goes.
    let first = store
        .next_tenant_purge_batch(TenantFamily::Media, TenantRows::Scope(&a), 500)
        .await
        .unwrap();
    assert_eq!(first.objects.len(), 1);
    assert_eq!(first.objects[0].key, "key/derived-a");
    assert_eq!(
        store
            .delete_tenant_purge_batch(TenantFamily::Media, &first)
            .await
            .unwrap(),
        1
    );
    let second = store
        .next_tenant_purge_batch(TenantFamily::Media, TenantRows::Scope(&a), 500)
        .await
        .unwrap();
    assert_eq!(second.objects[0].key, "key/source-a");
    assert_eq!(
        store
            .delete_tenant_purge_batch(TenantFamily::Media, &second)
            .await
            .unwrap(),
        1
    );

    assert_eq!(store.purge_tenant_idempotency(&a, 500).await.unwrap(), 1);
    assert_eq!(
        count(&store, "SELECT used FROM runtime_quota_usage WHERE quota_kind = 'durable_idempotency' AND scope = ''", vec![]).await,
        1,
        "the global count is b's key"
    );

    for table in [
        "chat_threads",
        "chat_messages",
        "media_assets",
        "durable_idempotency_keys_v2",
    ] {
        assert_eq!(
            count(
                &store,
                &format!("SELECT COUNT(*) FROM {table} WHERE tenant_scope = ?1"),
                vec![a.clone().into()]
            )
            .await,
            0,
            "{table}"
        );
        assert!(
            count(
                &store,
                &format!("SELECT COUNT(*) FROM {table} WHERE tenant_scope = ?1"),
                vec![b.clone().into()]
            )
            .await
                > 0,
            "{table} keeps b's"
        );
    }

    // b's chat moves to a; b's voice stays (a has a Narrator).
    assert_eq!(
        store
            .reassign_tenant_batch(TenantFamily::Chat, &b, &a, None, 500)
            .await
            .unwrap(),
        2
    );
    assert_eq!(
        count(
            &store,
            "SELECT COUNT(*) FROM chat_messages WHERE id = 'message-b' AND tenant_scope = ?1",
            vec![a.clone().into()]
        )
        .await,
        1
    );
    assert_eq!(
        store
            .reassign_tenant_batch(TenantFamily::Voices, &b, &a, None, 500)
            .await
            .unwrap(),
        0
    );
    assert_eq!(
        store
            .tenant_reassign_conflicts(TenantFamily::Voices, &b)
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        store
            .reassign_tenant_batch(TenantFamily::Idempotency, &b, &a, None, 500)
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        count(&store, "SELECT used FROM runtime_quota_usage WHERE quota_kind = 'durable_idempotency' AND scope = ?1", vec![a.clone().into()]).await,
        1
    );
}
