//! Per-record retention (D5). When a record is created the data governance
//! hook is asked `Write` for it (one second at most, with the attributes
//! `record_kind` and `tenant_scope`). A denial refuses the create with
//! `403`. Retention days in the answer give the record an `expires_at` that
//! many days later; no days (the no-op hook, and Enterprise's answer to
//! `Write` today) give it none, so it never expires. A hook that fails or
//! does not answer in time keeps the record without an expiry (data is
//! kept), and is logged and counted. The days are fixed when the record is
//! created: a later policy change does not reach older records.
//!
//! The sweep deletes expired records family by family through the purge's
//! deletion code (media first), one batch per family per pass, after asking
//! `Delete` governance once per family per pass, so a legal hold can stop
//! it. It also deletes export archives whose operation expired.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use izwi_hooks::{
    AuditCategory, AuditEvent, AuditOutcome, DataGovernanceAction, DataGovernanceRequest,
    EnterpriseAction, HookError, HookMetadata, ResourceDescriptor, ResourceKind, TenantScope,
};

use super::{family_resource, worker::GOVERNANCE_TIME, TenantFamily};
use crate::batch_runtime::store::TenantRows;
use crate::enterprise_actions::Actor;
use crate::error::ApiError;
use crate::state::AppState;

/// How long the data governance hook has to answer `Write` for a new
/// record.
pub(crate) const WRITE_GOVERNANCE_TIME: Duration = Duration::from_secs(1);

const DAY_MS: i64 = 86_400_000;

/// The Prometheus counter of `Write` checks that failed or timed out (the
/// record was kept without an expiry). It has no labels.
pub const RETENTION_HOOK_FAILURE_METRIC: &str = "izwi_record_retention_hook_failures_total";

static HOOK_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Append the retention hook failure counter to a Prometheus exposition.
pub fn render_retention_metrics(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP {RETENTION_HOOK_FAILURE_METRIC} Data governance Write checks that failed or timed out; the record was kept without an expiry."
    );
    let _ = writeln!(out, "# TYPE {RETENTION_HOOK_FAILURE_METRIC} counter");
    let _ = writeln!(
        out,
        "{RETENTION_HOOK_FAILURE_METRIC} {}",
        HOOK_FAILURES.load(Ordering::Relaxed)
    );
}

/// A kind of record that may expire: what the hook is told, and the table
/// its expiry is stored in.
#[derive(Debug, Clone)]
pub(crate) struct RecordRetention {
    pub record_kind: &'static str,
    pub table: &'static str,
    pub resource: ResourceKind,
}

pub(crate) const TRANSCRIPTION: RecordRetention = RecordRetention {
    record_kind: "transcription",
    table: "transcription_records",
    resource: ResourceKind::DataRecord,
};
pub(crate) const DIARIZATION: RecordRetention = RecordRetention {
    record_kind: "diarization",
    table: "diarization_records",
    resource: ResourceKind::DataRecord,
};
pub(crate) const SPEECH: RecordRetention = RecordRetention {
    record_kind: "speech",
    table: "speech_history_records",
    resource: ResourceKind::MediaObject,
};
pub(crate) const SAVED_VOICE: RecordRetention = RecordRetention {
    record_kind: "saved_voice",
    table: "saved_voices",
    resource: ResourceKind::VoiceProfile,
};
pub(crate) const VOICE_CONSENT: RecordRetention = RecordRetention {
    record_kind: "voice_consent",
    table: "voice_consents",
    resource: ResourceKind::VoiceProfile,
};
pub(crate) const CHAT_THREAD: RecordRetention = RecordRetention {
    record_kind: "chat_thread",
    table: "chat_threads",
    resource: ResourceKind::DataRecord,
};
pub(crate) const VOICE_SESSION: RecordRetention = RecordRetention {
    record_kind: "voice_session",
    table: "voice_sessions",
    resource: ResourceKind::DataRecord,
};
pub(crate) const STUDIO_PROJECT: RecordRetention = RecordRetention {
    record_kind: "studio_project",
    table: "studio_projects",
    resource: ResourceKind::DataRecord,
};
pub(crate) const MEDIA: RecordRetention = RecordRetention {
    record_kind: "media",
    table: "media_assets",
    resource: ResourceKind::MediaObject,
};

/// Ask `Write` for a record of `owner` about to be created, for the
/// caller of the request this task serves; the expiry to give it, if the
/// hook returned retention days. A denial is `403`.
pub(crate) async fn expiry_on_create(
    state: &AppState,
    owner: &TenantScope,
    record: &RecordRetention,
) -> Result<Option<i64>, ApiError> {
    let actor = Actor::current();
    let resource = ResourceDescriptor {
        kind: record.resource.clone(),
        id: None,
        model_id: None,
        tenant_id: actor.principal.tenant_id.clone(),
        attributes: HookMetadata::from([
            ("record_kind".to_string(), record.record_kind.to_string()),
            ("tenant_scope".to_string(), owner.as_str().to_string()),
        ]),
    };
    let request = DataGovernanceRequest {
        principal: Some(actor.principal.clone()),
        action: DataGovernanceAction::Write,
        resource: resource.clone(),
        metadata: HookMetadata::new(),
    };
    let denied = |reason: String| {
        crate::enterprise_actions::record_audit(
            &state.enterprise_hooks,
            AuditEvent {
                category: AuditCategory::Data,
                action: EnterpriseAction::DataWrite,
                outcome: AuditOutcome::Denied,
                principal: Some(actor.principal.clone()),
                resource: Some(resource.clone()),
                correlation_id: actor.correlation_id.clone(),
                metadata: HookMetadata::from([("reason".to_string(), reason.clone())]),
            },
        );
        ApiError::forbidden(reason)
    };
    match tokio::time::timeout(
        WRITE_GOVERNANCE_TIME,
        state.enterprise_hooks.data_governance.evaluate(&request),
    )
    .await
    {
        Ok(Ok(decision)) if !decision.allowed => Err(denied(
            decision
                .reason
                .unwrap_or_else(|| "denied by data governance".to_string()),
        )),
        Ok(Ok(decision)) => Ok(decision.retain_for_days.map(|days| {
            state
                .batch_runtime_store
                .now_millis()
                .saturating_add(i64::from(days).saturating_mul(DAY_MS))
        })),
        Ok(Err(HookError::Denied(reason))) => Err(denied(reason)),
        Ok(Err(error)) => {
            HOOK_FAILURES.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                record_kind = record.record_kind,
                "The data governance hook failed for a new record, which is kept without an expiry: {error}"
            );
            Ok(None)
        }
        Err(_) => {
            HOOK_FAILURES.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                record_kind = record.record_kind,
                "The data governance hook did not answer in time for a new record, which is kept without an expiry"
            );
            Ok(None)
        }
    }
}

/// Give a record just created its expiry (none: nothing to do). A failure
/// keeps the record without one, as a hook failure does.
pub(crate) async fn apply(
    state: &AppState,
    record: &RecordRetention,
    id: &str,
    expires_at: Option<i64>,
) {
    let Some(expires_at) = expires_at else {
        return;
    };
    if let Err(error) = state
        .batch_runtime_store
        .set_record_expiry(record.table, id, expires_at)
        .await
    {
        tracing::warn!(
            record_kind = record.record_kind,
            "A new record kept no expiry: {error:#}"
        );
    }
}

/// The families whose records may expire.
const SWEPT: [TenantFamily; 9] = [
    TenantFamily::SpeechHistory,
    TenantFamily::Transcriptions,
    TenantFamily::Diarizations,
    TenantFamily::Voices,
    TenantFamily::Consents,
    TenantFamily::Chat,
    TenantFamily::Voice,
    TenantFamily::Studio,
    TenantFamily::Media,
];

/// One pass of the sweep at `now`: up to `limit` expired parent rows per
/// family (with their children and media), then the expired export
/// archives. How many rows went.
pub(crate) async fn sweep(state: &AppState, now: i64, limit: usize) -> anyhow::Result<u64> {
    let store = &state.batch_runtime_store;
    let mut deleted = 0;
    for family in SWEPT {
        let batch = store
            .next_tenant_purge_batch(family, TenantRows::ExpiredBy(now), limit)
            .await?;
        if batch.is_empty() {
            continue;
        }
        let request = DataGovernanceRequest {
            principal: Some(Actor::background().principal),
            action: DataGovernanceAction::Delete,
            resource: family_resource(family, "*", None, "retention"),
            metadata: HookMetadata::new(),
        };
        match tokio::time::timeout(
            GOVERNANCE_TIME,
            state.enterprise_hooks.data_governance.evaluate(&request),
        )
        .await
        {
            Ok(Ok(decision)) if decision.allowed => {}
            Ok(Ok(decision)) => {
                tracing::info!(
                    family = family.as_str(),
                    reason = decision.reason.as_deref().unwrap_or("denied"),
                    "Data governance kept expired records"
                );
                continue;
            }
            Ok(Err(error)) => {
                tracing::warn!(
                    family = family.as_str(),
                    "Expired records kept: the data governance hook failed: {error}"
                );
                continue;
            }
            Err(_) => {
                tracing::warn!(
                    family = family.as_str(),
                    "Expired records kept: the data governance hook did not answer in time"
                );
                continue;
            }
        }
        super::worker::delete_objects(state, &batch.objects).await?;
        deleted += store.delete_tenant_purge_batch(family, &batch).await?;
    }
    for operation in store.expired_tenant_operations(now, 64).await? {
        if let Some(key) = &operation.archive_key {
            if let Err(error) = crate::persistence::delete_media_object(
                &state.media_storage,
                Some(key),
                crate::persistence::tenant_media_metadata(&operation.tenant_scope),
            )
            .await
            {
                tracing::warn!(operation = %operation.id, "An expired export archive was not deleted; retrying next pass: {error:#}");
                continue;
            }
        }
        store.delete_tenant_operation(&operation.id).await?;
    }
    Ok(deleted)
}
