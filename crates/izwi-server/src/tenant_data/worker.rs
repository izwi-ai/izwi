//! The worker that runs tenant operations: its own task in the local role
//! (a long purge must not hold up the batch runtime's lease recovery), one
//! operation at a time per process, under a lease. It works family by
//! family, a batch at a time, and saves each family's progress after every
//! batch, so a crash resumes where it stopped; a purge is idempotent, and
//! an export starts its archive again.
//!
//! Before it touches a family it asks the data governance hook (`Delete`
//! for a purge, `Export` for an export, `Write` for a reassignment); a
//! denial skips the family and the operation ends `completed_with_skips`.
//! It audits an `AdminOperation` when an operation starts and when it ends.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use anyhow::Context;
use izwi_hooks::{
    AuditCategory, AuditEvent, AuditOutcome, DataGovernanceRequest, EnterpriseAction, HookMetadata,
    Principal, ResourceDescriptor, ResourceKind, TenantScope,
};
use tokio::task::JoinHandle;

use super::{
    family_resource, retention, FamilyProgress, TenantFamily, TenantOperation, TenantOperationKind,
    TenantOperationStatus, TENANT_DATA_BATCH,
};
use crate::artifact_store::ArtifactTenant;
use crate::batch_runtime::store::{TenantMediaObject, TenantOperationEnd, TenantRows};
use crate::state::AppState;
use crate::tenancy::RecordScope;

/// How long a worker holds an operation without saving progress.
pub(crate) const LEASE_MS: i64 = 60_000;
/// How long the data governance hook has to answer for a family.
pub(crate) const GOVERNANCE_TIME: Duration = Duration::from_secs(2);
const IDLE_POLL: Duration = Duration::from_secs(5);
const SWEEP_INTERVAL: Duration = Duration::from_secs(30);

/// How a worker runs operations.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WorkerConfig {
    /// Parent rows per batch.
    pub batch: usize,
    /// Stop (as a crash would) after this many batches; tests only.
    pub max_batches: Option<usize>,
    /// How long a purge's final pass waits for the work it cancelled to
    /// stop.
    pub settle: Duration,
    /// How often the final pass looks again.
    pub poll: Duration,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            batch: TENANT_DATA_BATCH,
            max_batches: None,
            settle: Duration::from_secs(30),
            poll: Duration::from_secs(2),
        }
    }
}

/// Start the worker: it runs queued operations, and the record retention
/// sweep every 30 s, until shutdown.
pub fn spawn(state: AppState) -> JoinHandle<()> {
    tokio::spawn(async move {
        let owner = format!(
            "{}:tenant-data:{}",
            crate::node_identity::NodeIdentity::from_env().id(),
            uuid::Uuid::new_v4().simple()
        );
        let mut shutdown = state.stream_shutdown.subscribe();
        let mut last_sweep: Option<std::time::Instant> = None;
        while !*shutdown.borrow() {
            let ran = match run_once(&state, &owner, WorkerConfig::default()).await {
                Ok(ran) => ran,
                Err(error) => {
                    tracing::warn!("Tenant data worker pass failed: {error:#}");
                    false
                }
            };
            if last_sweep.is_none_or(|at| at.elapsed() >= SWEEP_INTERVAL) {
                let now = state.batch_runtime_store.now_millis();
                if let Err(error) = retention::sweep(&state, now, TENANT_DATA_BATCH).await {
                    tracing::warn!("Record retention sweep failed: {error:#}");
                }
                last_sweep = Some(std::time::Instant::now());
            }
            if ran {
                continue;
            }
            tokio::select! {
                _ = shutdown.changed() => {}
                _ = state.tenant_data_wake.notified() => {}
                _ = tokio::time::sleep(IDLE_POLL) => {}
            }
        }
    })
}

/// Claim one operation and run it; whether there was one.
pub(crate) async fn run_once(
    state: &AppState,
    owner: &str,
    config: WorkerConfig,
) -> anyhow::Result<bool> {
    let Some(operation) = state
        .batch_runtime_store
        .claim_tenant_operation(owner, LEASE_MS)
        .await?
    else {
        return Ok(false);
    };
    let mut run = Run {
        state,
        owner,
        counts: operation.counts.clone(),
        operation,
        config,
        batches: 0,
    };
    run.audit(
        if run.counts.is_empty() {
            "started"
        } else {
            "resumed"
        },
        AuditOutcome::Success,
        None,
    );
    let result = match run.operation.kind {
        TenantOperationKind::Purge => run.purge().await,
        TenantOperationKind::Reassign => run.reassign().await,
        TenantOperationKind::Export => super::export::run(&mut run).await,
    };
    let end = match result {
        Ok(Outcome::Stopped) => return Ok(true),
        Ok(Outcome::Finished(end)) => end,
        Ok(Outcome::Cancelled) => TenantOperationEnd {
            status: TenantOperationStatus::Cancelled,
            error: None,
            archive_key: None,
            expires_at: None,
        },
        Err(error) => TenantOperationEnd {
            status: TenantOperationStatus::Failed,
            error: Some(format!("{error:#}")),
            archive_key: None,
            expires_at: None,
        },
    };
    let status = end.status;
    let error = end.error.clone();
    state
        .batch_runtime_store
        .finish_tenant_operation(&run.operation.id, owner, &run.counts, end)
        .await?;
    if run.operation.kind == TenantOperationKind::Purge {
        state.tenant_write_fence.invalidate();
    }
    run.audit(
        "finished",
        if status == TenantOperationStatus::Failed {
            AuditOutcome::Failure
        } else {
            AuditOutcome::Success
        },
        Some((status, error)),
    );
    Ok(true)
}

/// How a run of an operation ended.
pub(crate) enum Outcome {
    Finished(TenantOperationEnd),
    Cancelled,
    /// The lease is gone (another worker took over) or the batch budget is
    /// spent; the operation stays as it is.
    Stopped,
}

/// One operation being run.
pub(crate) struct Run<'a> {
    pub state: &'a AppState,
    pub owner: &'a str,
    pub operation: TenantOperation,
    pub counts: BTreeMap<TenantFamily, FamilyProgress>,
    pub config: WorkerConfig,
    batches: usize,
}

impl Run<'_> {
    pub fn scope(&self) -> &str {
        &self.operation.tenant_scope
    }

    /// The families asked for, in purge order.
    pub fn families(&self) -> Vec<TenantFamily> {
        self.operation
            .families
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub fn progress(&mut self, family: TenantFamily) -> &mut FamilyProgress {
        self.counts.entry(family).or_default()
    }

    fn principal(&self) -> Principal {
        crate::usage::work_principal(self.operation.requested_by.as_ref())
    }

    /// Save progress after a batch; `Some` when the run must stop.
    pub async fn checkpoint(&mut self) -> anyhow::Result<Option<Outcome>> {
        self.batches += 1;
        let saved = self
            .state
            .batch_runtime_store
            .save_tenant_operation_progress(&self.operation.id, self.owner, LEASE_MS, &self.counts)
            .await?;
        if !saved.owned {
            return Ok(Some(Outcome::Stopped));
        }
        if saved.cancel_requested {
            return Ok(Some(Outcome::Cancelled));
        }
        if self
            .config
            .max_batches
            .is_some_and(|max| self.batches >= max)
        {
            return Ok(Some(Outcome::Stopped));
        }
        Ok(None)
    }

    /// Ask the data governance hook whether the operation may touch
    /// `family`; the reason it may not.
    pub async fn govern(&self, family: TenantFamily) -> Result<(), String> {
        let request = DataGovernanceRequest {
            principal: Some(self.principal()),
            action: self.operation.kind.governance_action(),
            resource: family_resource(
                family,
                self.scope(),
                self.operation.tenant_id.as_deref(),
                self.operation.kind.as_str(),
            ),
            metadata: HookMetadata::from([("operation_id".to_string(), self.operation.id.clone())]),
        };
        match tokio::time::timeout(
            GOVERNANCE_TIME,
            self.state
                .enterprise_hooks
                .data_governance
                .evaluate(&request),
        )
        .await
        {
            Ok(Ok(decision)) if decision.allowed => Ok(()),
            Ok(Ok(decision)) => Err(decision
                .reason
                .unwrap_or_else(|| "denied by data governance".to_string())),
            Ok(Err(error)) => Err(format!("the data governance hook failed: {error}")),
            Err(_) => Err("the data governance hook did not answer in time".to_string()),
        }
    }

    /// Skip `family` for `reason`.
    pub async fn skip(
        &mut self,
        family: TenantFamily,
        reason: String,
    ) -> anyhow::Result<Option<Outcome>> {
        let progress = self.progress(family);
        progress.skipped = Some(reason);
        progress.done = true;
        self.checkpoint().await
    }

    /// `Completed`, or `CompletedWithSkips` when a family was skipped or
    /// left rows behind.
    pub fn finished(&self) -> Outcome {
        let skipped = self
            .counts
            .values()
            .any(|progress| progress.skipped.is_some() || progress.conflicts > 0);
        Outcome::Finished(TenantOperationEnd {
            status: if skipped {
                TenantOperationStatus::CompletedWithSkips
            } else {
                TenantOperationStatus::Completed
            },
            error: None,
            archive_key: None,
            expires_at: None,
        })
    }

    fn audit(
        &self,
        phase: &str,
        outcome: AuditOutcome,
        end: Option<(TenantOperationStatus, Option<String>)>,
    ) {
        let operation = &self.operation;
        let mut attributes = HookMetadata::from([
            ("operation".to_string(), operation.kind.as_str().to_string()),
            ("tenant_scope".to_string(), operation.tenant_scope.clone()),
            ("dry_run".to_string(), operation.dry_run.to_string()),
        ]);
        if let Some(target) = &operation.target_scope {
            attributes.insert("target_scope".to_string(), target.clone());
        }
        let mut metadata = HookMetadata::from([
            ("phase".to_string(), phase.to_string()),
            (
                "families".to_string(),
                self.families()
                    .iter()
                    .map(|family| family.as_str())
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        ]);
        if let Some((status, error)) = end {
            metadata.insert("status".to_string(), status.as_str().to_string());
            metadata.insert(
                "counts".to_string(),
                serde_json::to_string(&self.counts).unwrap_or_default(),
            );
            if let Some(error) = error {
                metadata.insert("reason".to_string(), error);
            }
        }
        crate::enterprise_actions::record_audit(
            &self.state.enterprise_hooks,
            AuditEvent {
                category: AuditCategory::Admin,
                action: EnterpriseAction::AdminOperation,
                outcome,
                principal: Some(self.principal()),
                resource: Some(ResourceDescriptor {
                    kind: ResourceKind::AdminWorkflow,
                    id: Some(operation.id.clone()),
                    model_id: None,
                    tenant_id: operation.tenant_id.clone(),
                    attributes,
                }),
                correlation_id: Some(operation.id.clone()),
                metadata,
            },
        );
    }

    // --- Purge ----------------------------------------------------------

    async fn purge(&mut self) -> anyhow::Result<Outcome> {
        let families = self.families();
        if self.operation.dry_run {
            return self.count_families(&families).await;
        }
        self.stop_work(&families).await?;
        for family in families.iter().copied() {
            if self.progress(family).done {
                continue;
            }
            if let Err(reason) = self.govern(family).await {
                if let Some(outcome) = self.skip(family, reason).await? {
                    return Ok(outcome);
                }
                continue;
            }
            if let Some(outcome) = self.purge_family(family).await? {
                return Ok(outcome);
            }
            self.progress(family).done = true;
            if let Some(outcome) = self.checkpoint().await? {
                return Ok(outcome);
            }
        }
        // The final pass: rows written before the fence took effect, and
        // the rows of work that was still stopping.
        let deadline = tokio::time::Instant::now() + self.config.settle;
        loop {
            for family in families.iter().copied() {
                if self.progress(family).skipped.is_some() {
                    continue;
                }
                if let Some(outcome) = self.purge_family(family).await? {
                    return Ok(outcome);
                }
            }
            let running = self.running_work(&families).await?;
            if running.is_empty() {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                for (family, count) in running {
                    self.progress(family).skipped =
                        Some(format!("{count} still running when the purge ended"));
                }
                break;
            }
            tokio::time::sleep(self.config.poll).await;
        }
        Ok(self.finished())
    }

    /// A dry run: what each family holds, nothing changed.
    async fn count_families(&mut self, families: &[TenantFamily]) -> anyhow::Result<Outcome> {
        for family in families.iter().copied() {
            if self.progress(family).done {
                continue;
            }
            if let Err(reason) = self.govern(family).await {
                if let Some(outcome) = self.skip(family, reason).await? {
                    return Ok(outcome);
                }
                continue;
            }
            let mut counted = if family == TenantFamily::Responses {
                FamilyProgress {
                    rows: self.responses_of(self.scope()).await,
                    ..FamilyProgress::default()
                }
            } else {
                self.state
                    .batch_runtime_store
                    .count_tenant_family(family, TenantRows::Scope(self.scope()))
                    .await?
            };
            counted.done = true;
            *self.progress(family) = counted;
            if let Some(outcome) = self.checkpoint().await? {
                return Ok(outcome);
            }
        }
        Ok(self.finished())
    }

    async fn responses_of(&self, scope: &str) -> u64 {
        self.state
            .response_store
            .read()
            .await
            .values()
            .filter(|response| response.tenant_scope == scope)
            .count() as u64
    }

    /// Cancel the scope's queued and running work: durable jobs, Studio
    /// renders and `/v1/batches`.
    async fn stop_work(&self, families: &[TenantFamily]) -> anyhow::Result<()> {
        let store = &self.state.batch_runtime_store;
        let scope = self.scope().to_string();
        if families.contains(&TenantFamily::Jobs) {
            for id in store.active_tenant_job_ids(&scope).await? {
                store
                    .cancel_job(&id, Some("The tenant's data is being purged.".to_string()))
                    .await?;
            }
        }
        if families.contains(&TenantFamily::Studio) {
            if let Some(tenant) = TenantScope::parse(&scope) {
                for (project, job) in store.active_tenant_render_jobs(&scope).await? {
                    self.state
                        .studio_store
                        .cancel_render_job(project, job, &RecordScope::Tenant(tenant.clone()))
                        .await?;
                }
            }
        }
        if families.contains(&TenantFamily::Batches) {
            let tenant =
                ArtifactTenant::parse(scope.clone()).map_err(|error| anyhow::anyhow!("{error}"))?;
            for id in store.active_tenant_batch_ids(&scope).await? {
                self.state
                    .batch_api_store
                    .request_cancel(&tenant, &id)
                    .await?;
            }
            self.state.batch_api_wake.notify_waiters();
        }
        Ok(())
    }

    /// Work of the scope that is still running, by family.
    async fn running_work(
        &self,
        families: &[TenantFamily],
    ) -> anyhow::Result<Vec<(TenantFamily, usize)>> {
        let store = &self.state.batch_runtime_store;
        let mut running = Vec::new();
        for (family, count) in [
            (
                TenantFamily::Jobs,
                store.active_tenant_job_ids(self.scope()).await?.len(),
            ),
            (
                TenantFamily::Batches,
                store.active_tenant_batch_ids(self.scope()).await?.len(),
            ),
        ] {
            if count > 0
                && families.contains(&family)
                && self
                    .counts
                    .get(&family)
                    .is_some_and(|p| p.skipped.is_none())
            {
                running.push((family, count));
            }
        }
        Ok(running)
    }

    /// Delete every row of `family` there is now, batch by batch, media
    /// first.
    async fn purge_family(&mut self, family: TenantFamily) -> anyhow::Result<Option<Outcome>> {
        let scope = self.scope().to_string();
        let store = self.state.batch_runtime_store.clone();
        match family {
            TenantFamily::Responses => {
                let mut responses = self.state.response_store.write().await;
                let before = responses.len();
                responses.retain(|_, response| response.tenant_scope != scope);
                let removed = (before - responses.len()) as u64;
                drop(responses);
                self.progress(family).rows += removed;
                Ok(None)
            }
            TenantFamily::QuotaUsage => {
                self.progress(family).rows += store.purge_tenant_quota_usage(&scope).await?;
                Ok(None)
            }
            TenantFamily::Idempotency => loop {
                let deleted = store
                    .purge_tenant_idempotency(&scope, self.config.batch)
                    .await?;
                if deleted == 0 {
                    return Ok(None);
                }
                self.progress(family).rows += deleted;
                if let Some(outcome) = self.checkpoint().await? {
                    return Ok(Some(outcome));
                }
            },
            _ => loop {
                let batch = store
                    .next_tenant_purge_batch(family, TenantRows::Scope(&scope), self.config.batch)
                    .await?;
                if batch.is_empty() {
                    return Ok(None);
                }
                let media = delete_objects(self.state, &batch.objects).await?;
                let deleted = store.delete_tenant_purge_batch(family, &batch).await?;
                let progress = self.progress(family);
                progress.media += media;
                progress.rows += deleted;
                if deleted == 0 {
                    // Nothing could go (the rows changed under the batch):
                    // the final pass looks again.
                    return Ok(None);
                }
                if let Some(outcome) = self.checkpoint().await? {
                    return Ok(Some(outcome));
                }
            },
        }
    }

    // --- Reassign -------------------------------------------------------

    async fn reassign(&mut self) -> anyhow::Result<Outcome> {
        let from = self.scope().to_string();
        let to = self
            .operation
            .target_scope
            .clone()
            .context("A reassignment names its target scope")?;
        let target = TenantScope::parse(&to).context("Invalid target scope")?;
        let families = self.families();
        if self.operation.dry_run {
            return self.count_families(&families).await;
        }
        let store = self.state.batch_runtime_store.clone();
        for family in families.iter().copied() {
            if self.progress(family).done {
                continue;
            }
            if !family.moves() {
                let reason = "first-run state stays with its tenant".to_string();
                if let Some(outcome) = self.skip(family, reason).await? {
                    return Ok(outcome);
                }
                continue;
            }
            if let Err(reason) = self.govern(family).await {
                if let Some(outcome) = self.skip(family, reason).await? {
                    return Ok(outcome);
                }
                continue;
            }
            if family == TenantFamily::Responses {
                let mut responses = self.state.response_store.write().await;
                let mut moved = 0;
                for response in responses.values_mut() {
                    if response.tenant_scope == from {
                        response.tenant_scope = to.clone();
                        moved += 1;
                    }
                }
                drop(responses);
                self.progress(family).rows += moved;
            } else {
                let profile = if family == TenantFamily::Voice {
                    Some(
                        self.state
                            .voice_store
                            .get_or_create_profile(&target)
                            .await?
                            .id,
                    )
                } else {
                    None
                };
                loop {
                    let moved = store
                        .reassign_tenant_batch(
                            family,
                            &from,
                            &to,
                            profile.as_deref(),
                            self.config.batch,
                        )
                        .await?;
                    if moved == 0 {
                        break;
                    }
                    self.progress(family).rows += moved;
                    if let Some(outcome) = self.checkpoint().await? {
                        return Ok(outcome);
                    }
                }
                self.progress(family).conflicts =
                    store.tenant_reassign_conflicts(family, &from).await?;
            }
            self.progress(family).done = true;
            if let Some(outcome) = self.checkpoint().await? {
                return Ok(outcome);
            }
        }
        Ok(self.finished())
    }
}

/// Delete media objects; a missing one counts as deleted. How many went.
pub(crate) async fn delete_objects(
    state: &AppState,
    objects: &[TenantMediaObject],
) -> anyhow::Result<u64> {
    for object in objects {
        crate::persistence::delete_media_object(
            &state.media_storage,
            Some(&object.key),
            crate::persistence::tenant_media_metadata(&object.tenant_scope),
        )
        .await
        .with_context(|| format!("Failed to delete media object {}", object.key))?;
    }
    Ok(objects.len() as u64)
}
