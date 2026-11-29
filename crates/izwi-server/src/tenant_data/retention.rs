//! The retention sweep: it deletes expired records family by family through
//! the purge's deletion code (media first), one batch per family per pass,
//! after asking `Delete` governance once per family per pass, so a legal
//! hold can stop it. It also deletes export archives whose operation
//! expired.

use izwi_hooks::{DataGovernanceAction, DataGovernanceRequest, HookMetadata};

use super::{family_resource, worker::GOVERNANCE_TIME, TenantFamily};
use crate::batch_runtime::store::TenantRows;
use crate::enterprise_actions::Actor;
use crate::state::AppState;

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
