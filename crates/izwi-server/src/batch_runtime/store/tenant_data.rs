//! One tenant's rows, family by family (`crate::tenant_data`): the batches
//! a purge or the retention sweep deletes, a reassignment moves and an
//! export reads, and the `tenant_operations` rows that track an operation.
//!
//! A batch is up to [`TENANT_DATA_BATCH`](crate::tenant_data::TENANT_DATA_BATCH)
//! parent rows. Its child rows go with it in the same transaction. Media is
//! deleted before the rows that name it ([`TenantPurgeBatch::objects`]),
//! so a crash between the two leaves rows whose objects are already gone,
//! which the next batch deletes again (a missing object counts as deleted):
//! the operation is the intent that no object outlives its row.

use super::*;
use crate::tenant_data::{
    FamilyProgress, NewTenantOperation, TenantFamily, TenantOperation, TenantOperationKind,
    TenantOperationStatus,
};
use crate::usage::PrincipalSnapshot;
use std::collections::BTreeMap;

/// Which rows of a family a batch takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TenantRows<'a> {
    /// Every row of one tenant scope.
    Scope(&'a str),
    /// Every row whose `expires_at` is at or before this time (epoch ms):
    /// the retention sweep's.
    ExpiredBy(i64),
}

impl TenantRows<'_> {
    fn condition(self) -> (&'static str, Value) {
        match self {
            Self::Scope(scope) => ("tenant_scope = {scope}", scope.into()),
            Self::ExpiredBy(now) => (
                "expires_at IS NOT NULL AND expires_at <= {scope}",
                now.into(),
            ),
        }
    }
}

/// A media object to delete or export: its key and the tenant it was
/// written for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantMediaObject {
    pub key: String,
    pub tenant_scope: String,
}

/// One batch of a purge: the parent rows, and the media to delete before
/// them.
#[derive(Debug, Clone, Default)]
pub struct TenantPurgeBatch {
    step: usize,
    ids: Vec<String>,
    assets: Vec<String>,
    pub objects: Vec<TenantMediaObject>,
}

impl TenantPurgeBatch {
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// One row of an export page: its id and the media objects it names.
#[derive(Debug, Clone)]
pub struct TenantExportRow {
    pub id: String,
    pub objects: Vec<TenantMediaObject>,
}

/// A family's parent table, and what goes with each of its rows.
struct Step {
    table: &'static str,
    /// The part of the table that is this family's (`route_kind`), or "".
    part: &'static str,
    /// Rows a purge must leave for now (running work, media other media is
    /// derived from), or "".
    guard: &'static str,
    /// Columns holding a media object key that has no `media_assets` row.
    objects: &'static [&'static str],
    /// Columns holding the id of a `media_assets` row that goes with the
    /// parent row.
    assets: &'static [&'static str],
    /// The `media_assets` id of a parent row, computed from its id.
    asset_of_id: Option<fn(&str) -> Option<String>>,
    /// More `media_assets` ids that go with the batch (`{ids}`).
    child_assets: &'static str,
    /// Statements run before the parent rows go (`{ids}`, `{now}`), and
    /// whether the rows they touch count as deleted.
    children: &'static [(&'static str, bool)],
    /// Rows of each child table, for a dry run (`{parents}` is the
    /// subquery of the parent ids).
    child_counts: &'static [&'static str],
}

impl Step {
    const fn table(table: &'static str) -> Self {
        Self {
            table,
            part: "",
            guard: "",
            objects: &[],
            assets: &[],
            asset_of_id: None,
            child_assets: "",
            children: &[],
            child_counts: &[],
        }
    }
}

/// A media row may go when no other media is derived from it (the
/// `source_asset_id` foreign key restricts) and no cleanup intent of the
/// artifact store is pending for its object (that delete is already
/// under way; its own cleanup finishes it).
const MEDIA_ROW_FREE: &str = "NOT EXISTS (SELECT 1 FROM media_assets AS derived WHERE derived.source_asset_id = media_assets.id) AND NOT EXISTS (SELECT 1 FROM artifact_cleanup_intents AS intent WHERE intent.storage_key = media_assets.storage_key)";

const TERMINAL_JOB: &str = "status IN ('completed', 'failed', 'cancelled', 'expired')";
const SETTLED_BATCH: &str =
    "status NOT IN ('validating', 'in_progress', 'finalizing', 'cancelling')";

/// The artifact id of a `/v1/files` id (`file-<uuid>`).
fn file_asset_id(id: &str) -> Option<String> {
    let hex = id.strip_prefix("file-")?;
    Some(uuid::Uuid::parse_str(hex).ok()?.hyphenated().to_string())
}

const SPEECH_STEP: Step = Step {
    part: "route_kind <> 'studio'",
    objects: &["audio_storage_path"],
    assets: &["audio_media_asset_id"],
    ..Step::table("speech_history_records")
};

const STUDIO_SPEECH_STEP: Step = Step {
    part: "route_kind = 'studio'",
    ..SPEECH_STEP
};

/// The parent tables of a family, in the order a purge empties them.
fn steps(family: TenantFamily) -> &'static [Step] {
    match family {
        TenantFamily::Batches => {
            const STEPS: &[Step] = &[Step {
                guard: SETTLED_BATCH,
                children: &[(
                    "DELETE FROM api_batch_requests WHERE batch_id IN ({ids})",
                    true,
                )],
                child_counts: &[
                    "SELECT COUNT(*) FROM api_batch_requests WHERE batch_id IN ({parents})",
                ],
                ..Step::table("api_batches")
            }];
            STEPS
        }
        TenantFamily::Files => {
            const STEPS: &[Step] = &[Step {
                asset_of_id: Some(file_asset_id),
                ..Step::table("api_files")
            }];
            STEPS
        }
        TenantFamily::Jobs => {
            const STEPS: &[Step] = &[Step {
            guard: TERMINAL_JOB,
            child_assets: "SELECT media_asset_id FROM runtime_artifacts WHERE job_id IN ({ids}) AND media_asset_id IS NOT NULL",
            children: &[
                ("DELETE FROM runtime_artifacts WHERE job_id IN ({ids})", true),
                ("DELETE FROM job_stages WHERE job_id IN ({ids})", true),
            ],
            child_counts: &[
                "SELECT COUNT(*) FROM runtime_artifacts WHERE job_id IN ({parents})",
                "SELECT COUNT(*) FROM job_stages WHERE job_id IN ({parents})",
            ],
            ..Step::table("runtime_jobs")
        }];
            STEPS
        }
        TenantFamily::SpeechHistory => {
            const STEPS: &[Step] = &[SPEECH_STEP];
            STEPS
        }
        TenantFamily::Transcriptions => {
            const STEPS: &[Step] = &[Step {
                objects: &["audio_storage_path"],
                ..Step::table("transcription_records")
            }];
            STEPS
        }
        TenantFamily::Diarizations => {
            const STEPS: &[Step] = &[Step {
                objects: &["audio_storage_path"],
                ..Step::table("diarization_records")
            }];
            STEPS
        }
        TenantFamily::Voices => {
            const STEPS: &[Step] = &[Step {
                objects: &["audio_storage_path"],
                ..Step::table("saved_voices")
            }];
            STEPS
        }
        TenantFamily::Consents => {
            const STEPS: &[Step] = &[Step {
            objects: &["recording_storage_path"],
            // As deleting a consent does: the voices made with it lose it.
            children: &[(
                "UPDATE saved_voices SET permission_revoked_at = {now}, consent_status = 'revoked', updated_at = {now} WHERE consent_id IN ({ids}) AND permission_revoked_at IS NULL",
                false,
            )],
            ..Step::table("voice_consents")
        }];
            STEPS
        }
        TenantFamily::Chat => {
            const STEPS: &[Step] = &[Step {
                children: &[("DELETE FROM chat_messages WHERE thread_id IN ({ids})", true)],
                child_counts: &[
                    "SELECT COUNT(*) FROM chat_messages WHERE thread_id IN ({parents})",
                ],
                ..Step::table("chat_threads")
            }];
            STEPS
        }
        TenantFamily::Voice => {
            const STEPS: &[Step] = &[
            Step {
                children: &[
                    ("DELETE FROM voice_turns WHERE session_id IN ({ids})", true),
                    (
                        "DELETE FROM chat_messages WHERE thread_id IN (SELECT id FROM chat_threads WHERE voice_session_id IN ({ids}))",
                        true,
                    ),
                    ("DELETE FROM chat_threads WHERE voice_session_id IN ({ids})", true),
                ],
                child_counts: &["SELECT COUNT(*) FROM voice_turns WHERE session_id IN ({parents})"],
                ..Step::table("voice_sessions")
            },
            Step::table("voice_observations"),
            Step {
                children: &[
                    (
                        "DELETE FROM voice_turns WHERE session_id IN (SELECT id FROM voice_sessions WHERE profile_id IN ({ids}))",
                        true,
                    ),
                    ("DELETE FROM voice_sessions WHERE profile_id IN ({ids})", true),
                    ("DELETE FROM voice_observations WHERE profile_id IN ({ids})", true),
                ],
                ..Step::table("voice_profiles")
            },
        ];
            STEPS
        }
        TenantFamily::Onboarding => {
            const STEPS: &[Step] = &[Step::table("onboarding_state")];
            STEPS
        }
        TenantFamily::Studio => {
            const STEPS: &[Step] = &[
            Step {
                children: &[
                    ("DELETE FROM studio_project_segments WHERE project_id IN ({ids})", true),
                    ("DELETE FROM studio_project_meta WHERE project_id IN ({ids})", true),
                    ("DELETE FROM studio_project_pronunciations WHERE project_id IN ({ids})", true),
                    ("DELETE FROM studio_project_snapshots WHERE project_id IN ({ids})", true),
                    ("DELETE FROM studio_project_render_jobs WHERE project_id IN ({ids})", true),
                ],
                child_counts: &[
                    "SELECT COUNT(*) FROM studio_project_segments WHERE project_id IN ({parents})",
                    "SELECT COUNT(*) FROM studio_project_meta WHERE project_id IN ({parents})",
                    "SELECT COUNT(*) FROM studio_project_pronunciations WHERE project_id IN ({parents})",
                    "SELECT COUNT(*) FROM studio_project_snapshots WHERE project_id IN ({parents})",
                    "SELECT COUNT(*) FROM studio_project_render_jobs WHERE project_id IN ({parents})",
                ],
                ..Step::table("studio_projects")
            },
            STUDIO_SPEECH_STEP,
            Step {
                children: &[(
                    "UPDATE studio_project_meta SET folder_id = NULL WHERE folder_id IN ({ids})",
                    false,
                )],
                ..Step::table("studio_project_folders")
            },
        ];
            STEPS
        }
        TenantFamily::TextAssets => {
            const STEPS: &[Step] = &[Step::table("text_assets")];
            STEPS
        }
        TenantFamily::Media => {
            const STEPS: &[Step] = &[Step {
                guard: MEDIA_ROW_FREE,
                objects: &["storage_key"],
                ..Step::table("media_assets")
            }];
            STEPS
        }
        // Not row by row: see the dedicated methods.
        TenantFamily::Idempotency | TenantFamily::Responses | TenantFamily::QuotaUsage => {
            const STEPS: &[Step] = &[];
            STEPS
        }
    }
}

/// `sql` with each named value bound once, at the first placeholder number
/// free, and `{ids}` as a list of placeholders; values in binding order.
fn render(sql: &str, named: &[(&str, Value)], ids: &[String]) -> (String, Vec<Value>) {
    let mut sql = sql.to_string();
    let mut values = Vec::new();
    for (token, value) in named {
        if sql.contains(token) {
            values.push(value.clone());
            sql = sql.replace(token, &format!("?{}", values.len()));
        }
    }
    if sql.contains("{ids}") {
        let list = ids
            .iter()
            .map(|id| {
                values.push(id.clone().into());
                format!("?{}", values.len())
            })
            .collect::<Vec<_>>()
            .join(", ");
        sql = sql.replace("{ids}", &list);
    }
    (sql, values)
}

fn and(conditions: &[&str]) -> String {
    conditions
        .iter()
        .filter(|condition| !condition.is_empty())
        .map(|condition| format!("({condition})"))
        .collect::<Vec<_>>()
        .join(" AND ")
}

async fn count_with<C: ConnectionTrait>(
    db: &C,
    sql: &str,
    values: Vec<Value>,
) -> anyhow::Result<u64> {
    let row = db
        .query_one_raw(raw::statement(db, sql, values)?)
        .await?
        .context("COUNT returned no row")?;
    Ok(u64::try_from(row.try_get_by_index::<i64>(0)?)?)
}

fn optional_text(row: &QueryResult, column: &str) -> Option<String> {
    row.try_get::<Option<String>>("", column)
        .ok()
        .flatten()
        .filter(|value| !value.trim().is_empty())
}

/// Columns an export leaves out: secrets of the server's own bookkeeping.
const UNEXPORTED_COLUMNS: &[&str] = &["reservation_token"];

/// A row, column by column, as JSON: numbers, text or null.
fn row_json(row: &QueryResult) -> serde_json::Value {
    let mut value = serde_json::Map::new();
    for column in row.column_names() {
        if UNEXPORTED_COLUMNS.contains(&column.as_str()) {
            continue;
        }
        let cell = if let Ok(number) = row.try_get::<Option<i64>>("", &column) {
            number.map_or(serde_json::Value::Null, Into::into)
        } else if let Ok(number) = row.try_get::<Option<f64>>("", &column) {
            number.map_or(serde_json::Value::Null, Into::into)
        } else if let Ok(text) = row.try_get::<Option<String>>("", &column) {
            text.map_or(serde_json::Value::Null, Into::into)
        } else {
            serde_json::Value::Null
        };
        value.insert(column, cell);
    }
    serde_json::Value::Object(value)
}

/// Media rows among `candidates` that may go now, as objects to delete.
async fn free_media_rows<C: ConnectionTrait>(
    db: &C,
    candidates: &[String],
) -> anyhow::Result<(Vec<String>, Vec<TenantMediaObject>)> {
    if candidates.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let (sql, values) = render(
        &format!(
            "SELECT id, storage_key, tenant_scope FROM media_assets WHERE id IN ({{ids}}) AND {MEDIA_ROW_FREE}"
        ),
        &[],
        candidates,
    );
    let rows = db.query_all_raw(raw::statement(db, sql, values)?).await?;
    let mut ids = Vec::new();
    let mut objects = Vec::new();
    for row in rows {
        ids.push(row.try_get::<String>("", "id")?);
        objects.push(TenantMediaObject {
            key: row.try_get("", "storage_key")?,
            tenant_scope: row.try_get("", "tenant_scope")?,
        });
    }
    Ok((ids, objects))
}

/// Move media rows to `to`, with the artifact store's tenant in their
/// metadata, which reads check.
async fn move_media_rows<C: ConnectionTrait>(
    db: &C,
    ids: &[String],
    from: &str,
    to: &str,
) -> anyhow::Result<u64> {
    if ids.is_empty() {
        return Ok(0);
    }
    let (sql, values) = render(
        "SELECT id, metadata_json FROM media_assets WHERE id IN ({ids}) AND tenant_scope = {from}",
        &[("{from}", from.into())],
        ids,
    );
    let rows = db.query_all_raw(raw::statement(db, sql, values)?).await?;
    let mut moved = 0;
    for row in rows {
        let id: String = row.try_get("", "id")?;
        let metadata: Option<String> = row.try_get("", "metadata_json").ok();
        let metadata = metadata.map(
            |raw| match serde_json::from_str::<serde_json::Value>(&raw) {
                Ok(mut value) => {
                    if let Some(tenant) = value.pointer_mut("/artifact_store/tenant_id") {
                        if tenant.as_str() == Some(from) {
                            *tenant = to.into();
                        }
                    }
                    value.to_string()
                }
                Err(_) => raw,
            },
        );
        moved += db
            .execute_raw(raw::statement(
                db,
                "UPDATE media_assets SET tenant_scope = ?1, metadata_json = COALESCE(?2, metadata_json) WHERE id = ?3 AND tenant_scope = ?4",
                vec![to.into(), metadata.into(), id.into(), from.into()],
            )?)
            .await?
            .rows_affected();
    }
    Ok(moved)
}

const OPERATION_COLUMNS: &str = "id, kind, tenant_scope, target_scope, tenant_id, families_json, dry_run, status, counts_json, archive_key, error, requested_by_json, owner_node_id, cancel_requested_at, created_at, updated_at, finished_at, expires_at";

fn map_operation(row: &QueryResult) -> anyhow::Result<TenantOperation> {
    let kind: String = row.try_get("", "kind")?;
    let status: String = row.try_get("", "status")?;
    let families: String = row.try_get("", "families_json")?;
    let counts: String = row.try_get("", "counts_json")?;
    let requested_by: Option<String> = row.try_get("", "requested_by_json")?;
    Ok(TenantOperation {
        id: row.try_get("", "id")?,
        kind: TenantOperationKind::parse(&kind)
            .ok_or_else(|| anyhow!("Unknown tenant operation kind {kind}"))?,
        tenant_scope: row.try_get("", "tenant_scope")?,
        target_scope: row.try_get("", "target_scope")?,
        tenant_id: row.try_get("", "tenant_id")?,
        families: serde_json::from_str(&families).context("Invalid tenant operation families")?,
        dry_run: row.try_get::<i64>("", "dry_run")? != 0,
        status: TenantOperationStatus::parse(&status)
            .ok_or_else(|| anyhow!("Unknown tenant operation status {status}"))?,
        counts: serde_json::from_str(&counts).unwrap_or_default(),
        archive_key: row.try_get("", "archive_key")?,
        error: row.try_get("", "error")?,
        requested_by: PrincipalSnapshot::from_json(requested_by.as_deref()),
        owner_node_id: row.try_get("", "owner_node_id")?,
        cancel_requested: row
            .try_get::<Option<i64>>("", "cancel_requested_at")?
            .is_some(),
        created_at: row.try_get("", "created_at")?,
        updated_at: row.try_get("", "updated_at")?,
        finished_at: row.try_get("", "finished_at")?,
        expires_at: row.try_get("", "expires_at")?,
    })
}

/// What saving progress found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TenantProgressSaved {
    /// The lease is still this worker's.
    pub owned: bool,
    /// An admin asked to cancel the operation.
    pub cancel_requested: bool,
}

/// How an operation ended.
#[derive(Debug, Clone)]
pub struct TenantOperationEnd {
    pub status: TenantOperationStatus,
    pub error: Option<String>,
    pub archive_key: Option<String>,
    pub expires_at: Option<i64>,
}

impl BatchRuntimeStore {
    // --- Operations -----------------------------------------------------

    pub async fn create_tenant_operation(
        &self,
        input: NewTenantOperation,
    ) -> anyhow::Result<TenantOperation> {
        let db = self.db.connection().await?;
        let id = format!("tenantop_{}", uuid::Uuid::new_v4().simple());
        let now = self.now_millis();
        db.execute_raw(raw::statement(
            db,
            "INSERT INTO tenant_operations (id, kind, tenant_scope, target_scope, tenant_id, families_json, dry_run, status, counts_json, requested_by_json, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'queued', '{}', ?8, ?9, ?9)",
            vec![
                id.clone().into(),
                input.kind.as_str().into(),
                input.tenant_scope.into(),
                input.target_scope.into(),
                input.tenant_id.into(),
                serde_json::to_string(&input.families)?.into(),
                i64::from(input.dry_run).into(),
                input.requested_by.as_ref().map(PrincipalSnapshot::to_json).into(),
                now.into(),
            ],
        )?)
        .await
        .context("Failed to store the tenant operation")?;
        self.get_tenant_operation(&id)
            .await?
            .ok_or_else(|| anyhow!("The tenant operation disappeared"))
    }

    pub async fn get_tenant_operation(&self, id: &str) -> anyhow::Result<Option<TenantOperation>> {
        let db = self.db.connection().await?;
        db.query_one_raw(raw::statement(
            db,
            format!("SELECT {OPERATION_COLUMNS} FROM tenant_operations WHERE id = ?1"),
            vec![id.into()],
        )?)
        .await?
        .as_ref()
        .map(map_operation)
        .transpose()
    }

    /// Take the oldest queued operation, or a running one whose lease
    /// lapsed (its worker died), for `owner` until `lease_ms` from now.
    pub async fn claim_tenant_operation(
        &self,
        owner: &str,
        lease_ms: i64,
    ) -> anyhow::Result<Option<TenantOperation>> {
        let db = self.db.connection().await?;
        let now = self.now_millis();
        let candidates = db
            .query_all_raw(raw::statement(
                db,
                "SELECT id FROM tenant_operations WHERE status = 'queued' OR (status = 'running' AND (lease_expires_at IS NULL OR lease_expires_at <= ?1)) ORDER BY created_at, id LIMIT 8",
                vec![now.into()],
            )?)
            .await?;
        for candidate in candidates {
            let id: String = candidate.try_get("", "id")?;
            let claimed = db
                .execute_raw(raw::statement(
                    db,
                    "UPDATE tenant_operations SET status = 'running', owner_node_id = ?1, lease_expires_at = ?2, updated_at = ?3 \
                     WHERE id = ?4 AND (status = 'queued' OR (status = 'running' AND (lease_expires_at IS NULL OR lease_expires_at <= ?3)))",
                    vec![
                        owner.into(),
                        now.saturating_add(lease_ms).into(),
                        now.into(),
                        id.clone().into(),
                    ],
                )?)
                .await?
                .rows_affected()
                == 1;
            if claimed {
                return self.get_tenant_operation(&id).await;
            }
        }
        Ok(None)
    }

    /// Save an operation's progress and renew its lease.
    pub async fn save_tenant_operation_progress(
        &self,
        id: &str,
        owner: &str,
        lease_ms: i64,
        counts: &BTreeMap<TenantFamily, FamilyProgress>,
    ) -> anyhow::Result<TenantProgressSaved> {
        let db = self.db.connection().await?;
        let now = self.now_millis();
        let owned = db
            .execute_raw(raw::statement(
                db,
                "UPDATE tenant_operations SET counts_json = ?1, lease_expires_at = ?2, updated_at = ?3 WHERE id = ?4 AND owner_node_id = ?5 AND status = 'running'",
                vec![
                    serde_json::to_string(counts)?.into(),
                    now.saturating_add(lease_ms).into(),
                    now.into(),
                    id.into(),
                    owner.into(),
                ],
            )?)
            .await?
            .rows_affected()
            == 1;
        let cancel_requested = self
            .get_tenant_operation(id)
            .await?
            .is_some_and(|operation| operation.cancel_requested);
        Ok(TenantProgressSaved {
            owned,
            cancel_requested,
        })
    }

    pub async fn finish_tenant_operation(
        &self,
        id: &str,
        owner: &str,
        counts: &BTreeMap<TenantFamily, FamilyProgress>,
        end: TenantOperationEnd,
    ) -> anyhow::Result<bool> {
        let db = self.db.connection().await?;
        let now = self.now_millis();
        Ok(db
            .execute_raw(raw::statement(
                db,
                "UPDATE tenant_operations SET status = ?1, counts_json = ?2, error = ?3, archive_key = ?4, expires_at = ?5, \
                 finished_at = ?6, updated_at = ?6, lease_expires_at = NULL WHERE id = ?7 AND owner_node_id = ?8 AND status = 'running'",
                vec![
                    end.status.as_str().into(),
                    serde_json::to_string(counts)?.into(),
                    end.error.into(),
                    end.archive_key.into(),
                    end.expires_at.into(),
                    now.into(),
                    id.into(),
                    owner.into(),
                ],
            )?)
            .await?
            .rows_affected()
            == 1)
    }

    /// Cancel an operation: a queued one ends at once, a running one stops
    /// after its current batch. A finished one stays as it is.
    pub async fn cancel_tenant_operation(
        &self,
        id: &str,
    ) -> anyhow::Result<Option<TenantOperation>> {
        let db = self.db.connection().await?;
        let now = self.now_millis();
        db.execute_raw(raw::statement(
            db,
            "UPDATE tenant_operations SET status = 'cancelled', finished_at = ?1, updated_at = ?1 WHERE id = ?2 AND status = 'queued'",
            vec![now.into(), id.into()],
        )?)
        .await?;
        db.execute_raw(raw::statement(
            db,
            "UPDATE tenant_operations SET cancel_requested_at = ?1, updated_at = ?1 WHERE id = ?2 AND status = 'running' AND cancel_requested_at IS NULL",
            vec![now.into(), id.into()],
        )?)
        .await?;
        self.get_tenant_operation(id).await
    }

    /// The scopes a purge (not a dry run) is queued or running for.
    pub async fn purging_tenant_scopes(&self) -> anyhow::Result<Vec<String>> {
        let db = self.db.connection().await?;
        db.query_all_raw(raw::statement(
            db,
            "SELECT DISTINCT tenant_scope FROM tenant_operations WHERE kind = 'purge' AND dry_run = 0 AND status IN ('queued', 'running')",
            Vec::new(),
        )?)
        .await?
        .iter()
        .map(|row| Ok(row.try_get_by_index::<String>(0)?))
        .collect()
    }

    /// Finished operations past their expiry, oldest first.
    pub async fn expired_tenant_operations(
        &self,
        now: i64,
        limit: usize,
    ) -> anyhow::Result<Vec<TenantOperation>> {
        let db = self.db.connection().await?;
        db.query_all_raw(raw::statement(
            db,
            format!(
                "SELECT {OPERATION_COLUMNS} FROM tenant_operations WHERE expires_at IS NOT NULL AND expires_at <= ?1 AND status NOT IN ('queued', 'running') ORDER BY expires_at LIMIT ?2"
            ),
            vec![now.into(), i64::try_from(limit)?.into()],
        )?)
        .await?
        .iter()
        .map(map_operation)
        .collect()
    }

    pub async fn delete_tenant_operation(&self, id: &str) -> anyhow::Result<bool> {
        let db = self.db.connection().await?;
        Ok(db
            .execute_raw(raw::statement(
                db,
                "DELETE FROM tenant_operations WHERE id = ?1",
                vec![id.into()],
            )?)
            .await?
            .rows_affected()
            == 1)
    }

    // --- Families -------------------------------------------------------

    /// How many rows and media objects of `family` `rows` holds: what a dry
    /// run reports, and what an export finds.
    pub async fn count_tenant_family(
        &self,
        family: TenantFamily,
        rows: TenantRows<'_>,
    ) -> anyhow::Result<FamilyProgress> {
        let db = self.db.connection().await?;
        let (condition, value) = rows.condition();
        let named = [("{scope}", value)];
        let mut progress = FamilyProgress::default();
        match family {
            TenantFamily::Idempotency => {
                let (sql, values) = render(
                    &format!("SELECT COUNT(*) FROM durable_idempotency_keys_v2 WHERE {condition}"),
                    &named,
                    &[],
                );
                progress.rows = count_with(db, &sql, values).await?;
            }
            TenantFamily::QuotaUsage => {
                if let TenantRows::Scope(scope) = rows {
                    progress.rows = count_with(
                        db,
                        "SELECT COUNT(*) FROM runtime_quota_usage WHERE scope = ?1",
                        vec![scope.into()],
                    )
                    .await?;
                }
            }
            _ => {}
        }
        for step in steps(family) {
            let parents = format!(
                "SELECT id FROM {} WHERE {}",
                step.table,
                and(&[condition, step.part])
            );
            let mut statements = vec![format!("SELECT COUNT(*) FROM ({parents}) AS parents")];
            statements.extend(
                step.child_counts
                    .iter()
                    .map(|sql| sql.replace("{parents}", &parents)),
            );
            for statement in statements {
                let (sql, values) = render(&statement, &named, &[]);
                progress.rows += count_with(db, &sql, values).await?;
            }
            for column in step.objects.iter().chain(step.assets) {
                let (sql, values) = render(
                    &format!(
                        "SELECT COUNT(*) FROM {} WHERE {} AND {column} IS NOT NULL AND {column} <> ''",
                        step.table,
                        and(&[condition, step.part])
                    ),
                    &named,
                    &[],
                );
                progress.media += count_with(db, &sql, values).await?;
            }
            if step.asset_of_id.is_some() {
                let (sql, values) = render(
                    &format!("SELECT COUNT(*) FROM ({parents}) AS parents"),
                    &named,
                    &[],
                );
                progress.media += count_with(db, &sql, values).await?;
            }
            if !step.child_assets.is_empty() {
                let (sql, values) = render(
                    &format!(
                        "SELECT COUNT(*) FROM ({}) AS assets",
                        step.child_assets.replace("{ids}", &parents)
                    ),
                    &named,
                    &[],
                );
                progress.media += count_with(db, &sql, values).await?;
            }
        }
        Ok(progress)
    }

    /// The next batch of `family` a purge deletes from step `from_step` on:
    /// up to `limit` parent rows of the first step that has any, with the
    /// media to delete before them. Empty when the family is empty.
    pub async fn next_tenant_purge_batch(
        &self,
        family: TenantFamily,
        rows: TenantRows<'_>,
        limit: usize,
    ) -> anyhow::Result<TenantPurgeBatch> {
        let db = self.db.connection().await?;
        let (condition, value) = rows.condition();
        for (index, step) in steps(family).iter().enumerate() {
            let columns = std::iter::once("id")
                .chain(std::iter::once("tenant_scope"))
                .chain(step.objects.iter().copied())
                .chain(step.assets.iter().copied())
                .collect::<Vec<_>>()
                .join(", ");
            let (sql, mut values) = render(
                &format!(
                    "SELECT {columns} FROM {} WHERE {} ORDER BY id",
                    step.table,
                    and(&[condition, step.part, step.guard])
                ),
                &[("{scope}", value.clone())],
                &[],
            );
            values.push(i64::try_from(limit)?.into());
            let found = db
                .query_all_raw(raw::statement(
                    db,
                    format!("{sql} LIMIT ?{}", values.len()),
                    values,
                )?)
                .await?;
            if found.is_empty() {
                continue;
            }
            let mut batch = TenantPurgeBatch {
                step: index,
                ..TenantPurgeBatch::default()
            };
            let mut candidates = Vec::new();
            for row in &found {
                let id: String = row.try_get("", "id")?;
                let scope: String = row.try_get("", "tenant_scope")?;
                for column in step.objects {
                    if let Some(key) = optional_text(row, column) {
                        batch.objects.push(TenantMediaObject {
                            key,
                            tenant_scope: scope.clone(),
                        });
                    }
                }
                for column in step.assets {
                    candidates.extend(optional_text(row, column));
                }
                if let Some(asset_of_id) = step.asset_of_id {
                    candidates.extend(asset_of_id(&id));
                }
                batch.ids.push(id);
            }
            if !step.child_assets.is_empty() {
                let (sql, values) = render(step.child_assets, &[], &batch.ids);
                for row in db.query_all_raw(raw::statement(db, sql, values)?).await? {
                    candidates.push(row.try_get_by_index::<String>(0)?);
                }
            }
            let (assets, objects) = free_media_rows(db, &candidates).await?;
            batch.assets = assets;
            batch.objects.extend(objects);
            return Ok(batch);
        }
        Ok(TenantPurgeBatch::default())
    }

    /// Delete a batch's rows, children first, in one transaction, once its
    /// media is gone; how many rows went.
    pub async fn delete_tenant_purge_batch(
        &self,
        family: TenantFamily,
        batch: &TenantPurgeBatch,
    ) -> anyhow::Result<u64> {
        let Some(step) = steps(family).get(batch.step) else {
            return Ok(0);
        };
        if batch.ids.is_empty() {
            return Ok(0);
        }
        let db = self.db.connection().await?;
        let now = self.now_millis();
        let tx = db.begin_with_options(write_transaction_options()).await?;
        let mut deleted = 0;
        for (statement, counted) in step.children {
            let (sql, values) = render(statement, &[("{now}", now.into())], &batch.ids);
            let touched = tx
                .execute_raw(raw::statement(&tx, sql, values)?)
                .await
                .with_context(|| format!("Failed to delete what goes with {}", step.table))?
                .rows_affected();
            if *counted {
                deleted += touched;
            }
        }
        let (sql, values) = render(
            &format!(
                "DELETE FROM {} WHERE id IN ({{ids}}){}",
                step.table,
                if step.guard.is_empty() {
                    String::new()
                } else {
                    format!(" AND ({})", step.guard)
                }
            ),
            &[],
            &batch.ids,
        );
        deleted += tx
            .execute_raw(raw::statement(&tx, sql, values)?)
            .await
            .with_context(|| format!("Failed to delete {}", step.table))?
            .rows_affected();
        if !batch.assets.is_empty() {
            let (sql, values) = render(
                &format!("DELETE FROM media_assets WHERE id IN ({{ids}}) AND {MEDIA_ROW_FREE}"),
                &[],
                &batch.assets,
            );
            tx.execute_raw(raw::statement(&tx, sql, values)?)
                .await
                .context("Failed to delete the media that went with the rows")?;
        }
        tx.commit().await?;
        Ok(deleted)
    }

    /// Delete up to `limit` of `scope`'s durable idempotency keys, then
    /// recount its key quota; how many went.
    pub async fn purge_tenant_idempotency(&self, scope: &str, limit: usize) -> anyhow::Result<u64> {
        let db = self.db.connection().await?;
        let tx = db.begin_with_options(write_transaction_options()).await?;
        let deleted = tx
            .execute_raw(raw::statement(
                &tx,
                "DELETE FROM durable_idempotency_keys_v2 WHERE tenant_scope = ?1 AND (operation, idempotency_key) IN \
                 (SELECT operation, idempotency_key FROM durable_idempotency_keys_v2 WHERE tenant_scope = ?1 ORDER BY operation, idempotency_key LIMIT ?2)",
                vec![scope.into(), i64::try_from(limit)?.into()],
            )?)
            .await
            .context("Failed to delete idempotency keys")?
            .rows_affected();
        recount_idempotency_quota_with(&tx, &[scope]).await?;
        tx.commit().await?;
        Ok(deleted)
    }

    /// Recount `scope`'s rows of the record counters from the records they
    /// count, and drop the ones that count nothing; how many rows went.
    pub async fn purge_tenant_quota_usage(&self, scope: &str) -> anyhow::Result<u64> {
        let db = self.db.connection().await?;
        let tx = db.begin_with_options(write_transaction_options()).await?;
        recount_quota_with(&tx, &[scope]).await?;
        let deleted = tx
            .execute_raw(raw::statement(
                &tx,
                "DELETE FROM runtime_quota_usage WHERE scope = ?1 AND used = 0",
                vec![scope.into()],
            )?)
            .await?
            .rows_affected();
        tx.commit().await?;
        Ok(deleted)
    }

    /// A page of `family`'s rows of `scope` after `after` (step, id), for an
    /// export: each parent row's id and the media it names.
    pub async fn tenant_export_page(
        &self,
        family: TenantFamily,
        scope: &str,
        after: Option<(usize, &str)>,
        limit: usize,
    ) -> anyhow::Result<Option<(usize, Vec<TenantExportRow>)>> {
        let db = self.db.connection().await?;
        let start = after.map_or(0, |(step, _)| step);
        for (index, step) in steps(family).iter().enumerate().skip(start) {
            let after_id = after
                .filter(|(step, _)| *step == index)
                .map(|(_, id)| id.to_string());
            let columns = std::iter::once("id")
                .chain(step.objects.iter().copied())
                .chain(step.assets.iter().copied())
                .collect::<Vec<_>>()
                .join(", ");
            let mut named = vec![("{scope}", Value::from(scope))];
            let mut condition = and(&["tenant_scope = {scope}", step.part]);
            if let Some(after_id) = after_id {
                named.push(("{after}", after_id.into()));
                condition = format!("{condition} AND id > {{after}}");
            }
            let (sql, mut values) = render(
                &format!(
                    "SELECT {columns} FROM {} WHERE {condition} ORDER BY id",
                    step.table
                ),
                &named,
                &[],
            );
            values.push(i64::try_from(limit)?.into());
            let found = db
                .query_all_raw(raw::statement(
                    db,
                    format!("{sql} LIMIT ?{}", values.len()),
                    values,
                )?)
                .await?;
            if found.is_empty() {
                continue;
            }
            let mut page = Vec::with_capacity(found.len());
            for row in &found {
                let id: String = row.try_get("", "id")?;
                let mut objects = step
                    .objects
                    .iter()
                    .filter_map(|column| optional_text(row, column))
                    .map(|key| TenantMediaObject {
                        key,
                        tenant_scope: scope.to_string(),
                    })
                    .collect::<Vec<_>>();
                let mut assets = step
                    .assets
                    .iter()
                    .filter_map(|column| optional_text(row, column))
                    .collect::<Vec<_>>();
                if let Some(asset_of_id) = step.asset_of_id {
                    assets.extend(asset_of_id(&id));
                }
                if !assets.is_empty() {
                    let (sql, values) = render(
                        "SELECT storage_key, tenant_scope FROM media_assets WHERE id IN ({ids}) AND deleted_at IS NULL",
                        &[],
                        &assets,
                    );
                    for asset in db.query_all_raw(raw::statement(db, sql, values)?).await? {
                        objects.push(TenantMediaObject {
                            key: asset.try_get("", "storage_key")?,
                            tenant_scope: asset.try_get("", "tenant_scope")?,
                        });
                    }
                }
                page.push(TenantExportRow { id, objects });
            }
            return Ok(Some((index, page)));
        }
        Ok(None)
    }

    /// The table of `family`'s step `step`, for an export to name rows by.
    pub fn tenant_family_table(family: TenantFamily, step: usize) -> Option<&'static str> {
        steps(family).get(step).map(|step| step.table)
    }

    /// `scope`'s durable idempotency keys or record counters, as rows.
    pub async fn tenant_counter_rows(
        &self,
        family: TenantFamily,
        scope: &str,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        let sql = match family {
            TenantFamily::Idempotency => {
                "SELECT * FROM durable_idempotency_keys_v2 WHERE tenant_scope = ?1 ORDER BY operation, idempotency_key"
            }
            TenantFamily::QuotaUsage => {
                "SELECT * FROM runtime_quota_usage WHERE scope = ?1 ORDER BY quota_kind"
            }
            _ => return Ok(Vec::new()),
        };
        let db = self.db.connection().await?;
        let rows = db
            .query_all_raw(raw::statement(db, sql, vec![scope.into()])?)
            .await?;
        Ok(rows.iter().map(row_json).collect())
    }

    /// Rows `ids` of `table` (a table of a family), column by column.
    pub async fn tenant_rows_json(
        &self,
        table: &str,
        ids: &[String],
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        anyhow::ensure!(
            TenantFamily::ALL
                .iter()
                .any(|family| steps(*family).iter().any(|step| step.table == table)),
            "{table} is not a tenant data table"
        );
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let db = self.db.connection().await?;
        let (sql, values) = render(
            &format!("SELECT * FROM {table} WHERE id IN ({{ids}}) ORDER BY id"),
            &[],
            ids,
        );
        let rows = db.query_all_raw(raw::statement(db, sql, values)?).await?;
        Ok(rows.iter().map(row_json).collect())
    }

    /// Move up to `limit` parent rows of `family` (with their children and
    /// the media that goes with them) from `from` to `to`; how many rows
    /// moved, 0 once the family is done. Voice sessions and observations
    /// move to the target's voice profile `profile`.
    pub async fn reassign_tenant_batch(
        &self,
        family: TenantFamily,
        from: &str,
        to: &str,
        profile: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<u64> {
        if family == TenantFamily::Idempotency {
            return self.reassign_tenant_idempotency(from, to, limit).await;
        }
        if family == TenantFamily::QuotaUsage {
            let db = self.db.connection().await?;
            let tx = db.begin_with_options(write_transaction_options()).await?;
            recount_quota_with(&tx, &[from, to]).await?;
            tx.commit().await?;
            return Ok(0);
        }
        let db = self.db.connection().await?;
        let named = [
            ("{from}", Value::from(from)),
            ("{to}", Value::from(to)),
            ("{profile}", Value::from(profile.map(str::to_string))),
        ];
        for step in steps(family) {
            let (set, guard, children) = move_plan(step.table);
            let (sql, mut values) = render(
                &format!(
                    "SELECT id FROM {} WHERE {} ORDER BY id",
                    step.table,
                    and(&["tenant_scope = {from}", step.part, guard])
                ),
                &named,
                &[],
            );
            values.push(i64::try_from(limit)?.into());
            let ids = db
                .query_all_raw(raw::statement(
                    db,
                    format!("{sql} LIMIT ?{}", values.len()),
                    values,
                )?)
                .await?
                .iter()
                .map(|row| row.try_get_by_index::<String>(0))
                .collect::<Result<Vec<_>, _>>()?;
            if ids.is_empty() {
                continue;
            }
            let tx = db.begin_with_options(write_transaction_options()).await?;
            let mut moved = 0;
            // Media first, while the rows still name it.
            let mut assets = Vec::new();
            for column in step.assets {
                let (sql, values) = render(
                    &format!(
                        "SELECT {column} FROM {} WHERE id IN ({{ids}}) AND {column} IS NOT NULL",
                        step.table
                    ),
                    &[],
                    &ids,
                );
                for row in tx.query_all_raw(raw::statement(&tx, sql, values)?).await? {
                    assets.push(row.try_get_by_index::<String>(0)?);
                }
            }
            if let Some(asset_of_id) = step.asset_of_id {
                assets.extend(ids.iter().filter_map(|id| asset_of_id(id)));
            }
            move_media_rows(&tx, &assets, from, to).await?;
            for statement in children {
                let (sql, values) = render(statement, &named, &ids);
                moved += tx
                    .execute_raw(raw::statement(&tx, sql, values)?)
                    .await?
                    .rows_affected();
            }
            if step.table == "media_assets" {
                moved += move_media_rows(&tx, &ids, from, to).await?;
            } else {
                let (sql, values) = render(
                    &format!(
                        "UPDATE {} SET tenant_scope = {{to}}{set} WHERE id IN ({{ids}}) AND tenant_scope = {{from}}",
                        step.table
                    ),
                    &named,
                    &ids,
                );
                moved += tx
                    .execute_raw(raw::statement(&tx, sql, values)?)
                    .await?
                    .rows_affected();
            }
            tx.commit().await?;
            return Ok(moved);
        }
        Ok(0)
    }

    /// Rows of `family` a reassignment left in `from` (they would collide
    /// with the target's).
    pub async fn tenant_reassign_conflicts(
        &self,
        family: TenantFamily,
        from: &str,
    ) -> anyhow::Result<u64> {
        let db = self.db.connection().await?;
        if family == TenantFamily::Idempotency {
            return count_with(
                db,
                "SELECT COUNT(*) FROM durable_idempotency_keys_v2 WHERE tenant_scope = ?1",
                vec![from.into()],
            )
            .await;
        }
        let mut left = 0;
        for step in steps(family) {
            if step.table == "voice_profiles" {
                continue;
            }
            let (sql, values) = render(
                &format!(
                    "SELECT COUNT(*) FROM {} WHERE {}",
                    step.table,
                    and(&["tenant_scope = {from}", step.part])
                ),
                &[("{from}", from.into())],
                &[],
            );
            left += count_with(db, &sql, values).await?;
        }
        Ok(left)
    }

    async fn reassign_tenant_idempotency(
        &self,
        from: &str,
        to: &str,
        limit: usize,
    ) -> anyhow::Result<u64> {
        let db = self.db.connection().await?;
        let tx = db.begin_with_options(write_transaction_options()).await?;
        let moved = tx
            .execute_raw(raw::statement(
                &tx,
                "UPDATE durable_idempotency_keys_v2 SET tenant_scope = ?2 WHERE tenant_scope = ?1 AND (operation, idempotency_key) IN \
                 (SELECT operation, idempotency_key FROM durable_idempotency_keys_v2 AS old WHERE old.tenant_scope = ?1 AND NOT EXISTS \
                 (SELECT 1 FROM durable_idempotency_keys_v2 AS kept WHERE kept.tenant_scope = ?2 AND kept.operation = old.operation AND kept.idempotency_key = old.idempotency_key) \
                 ORDER BY operation, idempotency_key LIMIT ?3)",
                vec![from.into(), to.into(), i64::try_from(limit)?.into()],
            )?)
            .await?
            .rows_affected();
        recount_idempotency_quota_with(&tx, &[from, to]).await?;
        tx.commit().await?;
        Ok(moved)
    }

    /// The ids of `scope`'s durable jobs that are not finished yet.
    pub async fn active_tenant_job_ids(&self, scope: &str) -> anyhow::Result<Vec<String>> {
        let db = self.db.connection().await?;
        db.query_all_raw(raw::statement(
            db,
            format!("SELECT id FROM runtime_jobs WHERE tenant_scope = ?1 AND NOT ({TERMINAL_JOB}) ORDER BY id"),
            vec![scope.into()],
        )?)
        .await?
        .iter()
        .map(|row| Ok(row.try_get_by_index::<String>(0)?))
        .collect()
    }

    /// `scope`'s Studio render jobs still queued or running, as
    /// (project, job) ids.
    pub async fn active_tenant_render_jobs(
        &self,
        scope: &str,
    ) -> anyhow::Result<Vec<(String, String)>> {
        let db = self.db.connection().await?;
        db.query_all_raw(raw::statement(
            db,
            "SELECT project_id, id FROM studio_project_render_jobs WHERE tenant_scope = ?1 AND status IN ('queued', 'running') ORDER BY id",
            vec![scope.into()],
        )?)
        .await?
        .iter()
        .map(|row| Ok((row.try_get_by_index(0)?, row.try_get_by_index(1)?)))
        .collect()
    }

    /// `scope`'s `/v1/batches` still running, by id.
    pub async fn active_tenant_batch_ids(&self, scope: &str) -> anyhow::Result<Vec<String>> {
        let db = self.db.connection().await?;
        db.query_all_raw(raw::statement(
            db,
            format!("SELECT id FROM api_batches WHERE tenant_scope = ?1 AND NOT ({SETTLED_BATCH}) ORDER BY id"),
            vec![scope.into()],
        )?)
        .await?
        .iter()
        .map(|row| Ok(row.try_get_by_index::<String>(0)?))
        .collect()
    }

    /// The scope of each row of `ids` found in one of `tables` (record
    /// tables).
    pub async fn tenant_scopes_of(
        &self,
        tables: &[&str],
        ids: &[String],
    ) -> anyhow::Result<std::collections::HashMap<String, String>> {
        let mut scopes = std::collections::HashMap::new();
        if ids.is_empty() {
            return Ok(scopes);
        }
        let db = self.db.connection().await?;
        for table in tables {
            anyhow::ensure!(
                crate::db::migrator::RECORD_TENANT_SCOPE_TABLES.contains(table),
                "{table} is not a record table"
            );
            let (sql, values) = render(
                &format!("SELECT id, tenant_scope FROM {table} WHERE id IN ({{ids}})"),
                &[],
                ids,
            );
            for row in db.query_all_raw(raw::statement(db, sql, values)?).await? {
                scopes.insert(row.try_get("", "id")?, row.try_get("", "tenant_scope")?);
            }
        }
        Ok(scopes)
    }

    /// Give `id` of `table` (a record table) an expiry.
    pub async fn set_record_expiry(
        &self,
        table: &str,
        id: &str,
        expires_at: i64,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            crate::db::migrator::RECORD_TENANT_SCOPE_TABLES.contains(&table),
            "{table} is not a record table"
        );
        let db = self.db.connection().await?;
        db.execute_raw(raw::statement(
            db,
            format!("UPDATE {table} SET expires_at = ?1 WHERE id = ?2"),
            vec![expires_at.into(), id.into()],
        )?)
        .await?;
        Ok(())
    }
}

/// How a reassignment moves a parent table: extra `SET` clauses, rows it
/// must leave (they would collide with the target's), and the children it
/// moves first (`{from}`, `{to}`, `{profile}`, `{ids}`).
fn move_plan(table: &str) -> (&'static str, &'static str, &'static [&'static str]) {
    match table {
        "saved_voices" => (
            "",
            "NOT EXISTS (SELECT 1 FROM saved_voices AS kept WHERE kept.tenant_scope = {to} AND LOWER(kept.name) = LOWER(saved_voices.name))",
            &[],
        ),
        "speech_history_records" => (
            ", audio_artifact_tenant = CASE WHEN audio_artifact_tenant = {from} THEN {to} ELSE audio_artifact_tenant END",
            "",
            &[],
        ),
        "chat_threads" => (
            "",
            "",
            &["UPDATE chat_messages SET tenant_scope = {to} WHERE thread_id IN ({ids}) AND tenant_scope = {from}"],
        ),
        "voice_sessions" => (
            ", profile_id = {profile}",
            "",
            &[
                "UPDATE voice_turns SET tenant_scope = {to} WHERE session_id IN ({ids}) AND tenant_scope = {from}",
                "UPDATE chat_messages SET tenant_scope = {to} WHERE thread_id IN (SELECT id FROM chat_threads WHERE voice_session_id IN ({ids})) AND tenant_scope = {from}",
                "UPDATE chat_threads SET tenant_scope = {to} WHERE voice_session_id IN ({ids}) AND tenant_scope = {from}",
            ],
        ),
        "voice_observations" => (", profile_id = {profile}", "", &[]),
        // The target keeps its own profile; sessions and observations
        // moved onto it.
        "voice_profiles" => ("", "1 = 0", &[]),
        "studio_projects" => (
            "",
            "",
            &[
                "UPDATE studio_project_segments SET tenant_scope = {to} WHERE project_id IN ({ids}) AND tenant_scope = {from}",
                "UPDATE studio_project_meta SET tenant_scope = {to} WHERE project_id IN ({ids}) AND tenant_scope = {from}",
                "UPDATE studio_project_pronunciations SET tenant_scope = {to} WHERE project_id IN ({ids}) AND tenant_scope = {from}",
                "UPDATE studio_project_snapshots SET tenant_scope = {to} WHERE project_id IN ({ids}) AND tenant_scope = {from}",
                "UPDATE studio_project_render_jobs SET tenant_scope = {to} WHERE project_id IN ({ids}) AND tenant_scope = {from}",
            ],
        ),
        _ => ("", "", &[]),
    }
}

/// Recount the durable idempotency key quota of `scopes` and the global
/// row from the keys. A scope with keys gets a row; one without keeps only
/// a row it already had, at zero.
async fn recount_idempotency_quota_with<C: ConnectionTrait>(
    db: &C,
    scopes: &[&str],
) -> anyhow::Result<()> {
    let kind = QuotaKind::DurableIdempotency;
    for scope in scopes
        .iter()
        .copied()
        .chain(std::iter::once(GLOBAL_QUOTA_SCOPE))
    {
        let (filter, values): (&str, Vec<Value>) = if scope == GLOBAL_QUOTA_SCOPE {
            ("", Vec::new())
        } else {
            (" WHERE tenant_scope = ?1", vec![scope.into()])
        };
        let keys = count_with(
            db,
            &format!("SELECT COUNT(*) FROM durable_idempotency_keys_v2{filter}"),
            values,
        )
        .await?;
        if keys > 0 || scope == GLOBAL_QUOTA_SCOPE {
            ensure_quota_row_with(db, kind, scope).await?;
        }
        db.execute_raw(raw::statement(
            db,
            "UPDATE runtime_quota_usage SET used = ?1 WHERE quota_kind = ?2 AND scope = ?3",
            vec![
                i64::try_from(keys)?.into(),
                kind.as_db_value().into(),
                scope.into(),
            ],
        )?)
        .await?;
    }
    Ok(())
}

/// Recount every record counter of `scopes` (and the global rows) from the
/// records each counts.
async fn recount_quota_with<C: ConnectionTrait>(db: &C, scopes: &[&str]) -> anyhow::Result<()> {
    recount_idempotency_quota_with(db, scopes).await?;
    for (kind, table) in [
        (QuotaKind::ProviderWrite, "provider_write_reservations"),
        (QuotaKind::ArtifactCleanup, "artifact_cleanup_intents"),
    ] {
        for scope in scopes
            .iter()
            .copied()
            .chain(std::iter::once(GLOBAL_QUOTA_SCOPE))
        {
            let filter = if scope == GLOBAL_QUOTA_SCOPE {
                ""
            } else {
                " WHERE tenant_scope = ?2"
            };
            let mut values: Vec<Value> = vec![kind.as_db_value().into()];
            values.push(scope.into());
            db.execute_raw(raw::statement(
                db,
                format!(
                    "UPDATE runtime_quota_usage SET used = (SELECT COUNT(*) FROM {table}{filter}) WHERE quota_kind = ?1 AND scope = ?2"
                ),
                values,
            )?)
            .await?;
        }
    }
    Ok(())
}
