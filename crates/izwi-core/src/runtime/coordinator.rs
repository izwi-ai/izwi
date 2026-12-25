//! Global inference admission and device-execution coordination.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use candle_core::DeviceLocation;
use tokio::sync::Notify;
use tokio::sync::{OwnedMutexGuard, OwnedSemaphorePermit, Semaphore};

use serde::Serialize;

use crate::backends::{BackendKind, DeviceJobTag, DeviceKind, DeviceProfile, DeviceThread};
use crate::engine::{
    AdapterBindingKey, BatchId, BatchWorkspaceLease, CapacitySource, ExecutionDomain,
    ExecutionGroupId, MetalLoadAdmission, ModelInstanceId, NativeBatchMode,
    PhysicalCapacityProvider, PhysicalCapacitySnapshot, PhysicalLaunchPolicy, Priority,
    ReservationClass, ReservationOwner, ResourceAmount, ResourceAuthority, ResourceEstimate,
    ResourceLease, ResourceVector, StageShapePolicy, WorkCost, WorkUnit, WorkloadClass,
};
use crate::error::{Error, Result};
use crate::runtime::adapters::{LoadedCapabilityBinding, LoadedExecutionContract};
use crate::runtime::health::{fatal_device_fault, RuntimeHealth};

mod fair_permits;
use fair_permits::{FairAcquireError, FairPermit, FairPermits};

static NEXT_EXECUTION_GROUP_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_DIRECT_BATCH_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoordinatorLane {
    Realtime,
    Resumable,
    Atomic,
    Pipeline,
}

#[derive(Debug, Clone)]
pub struct JobSpec {
    pub request_id: String,
    pub lane: CoordinatorLane,
    pub priority: Priority,
    pub workload_class: WorkloadClass,
    pub deadline: Option<Instant>,
    pub resources: ResourceEstimate,
}

/// A caller's request to stop an admitted job. Once cancelled, the job's next
/// stage fails with [`Error::Cancelled`] before it runs, so a long pipeline
/// stops at its next stage boundary (between ASR chunks and aligner windows)
/// and releases its leases instead of finishing work nobody will read.
#[derive(Debug, Clone, Default)]
pub struct JobCancellation(Arc<AtomicBool>);

impl JobCancellation {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Retry `attempt` while it is refused memory that admitted work holds
/// (P1V-2, ADM-8): back off from 250 ms to 5 s between attempts until `wait`
/// has passed, then fail with the last refusal and how long it waited. Any
/// other outcome returns at once, so a cancel or a request too large for the
/// machine is not delayed.
/// Longest a request without a deadline waits at admission for memory that
/// admitted work holds ([`InferenceCoordinator::admit_observed_waiting`]).
pub(crate) const ADMISSION_CAPACITY_WAIT: Duration = Duration::from_secs(30);

pub(crate) async fn wait_for_held_capacity<T, F, Fut>(wait: Duration, mut attempt: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    const FIRST_BACKOFF: Duration = Duration::from_millis(250);
    const MAX_BACKOFF: Duration = Duration::from_secs(5);
    let deadline = Instant::now() + wait;
    let mut backoff = FIRST_BACKOFF;
    loop {
        let error = match attempt().await {
            Err(error) if crate::engine::resources::is_held_capacity_refusal(&error) => error,
            result => return result,
        };
        let now = Instant::now();
        if now >= deadline {
            let Error::Overloaded(message) = error else {
                return Err(error);
            };
            return Err(Error::Overloaded(format!(
                "{message}; still refused after waiting {:.0} s for memory to free",
                wait.as_secs_f64()
            )));
        }
        tokio::time::sleep(backoff.min(deadline - now)).await;
        backoff = (backoff * 2).min(MAX_BACKOFF);
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PreparationCancellation {
    state: Arc<AtomicU8>,
}

impl PreparationCancellation {
    pub(crate) fn cancel(&self) -> bool {
        self.state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.state.load(Ordering::Acquire) == 1
    }

    fn begin_commit(&self) -> bool {
        self.state
            .compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn finish_commit(&self) {
        self.state.store(3, Ordering::Release);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PreparationBatchRow {
    job: JobLease,
    seal: PreparationRowSeal,
    cost: WorkCost,
    materialized_tensor_elements: u64,
    cancellation: PreparationCancellation,
}

#[derive(Debug, Clone)]
struct PreparationRowSeal {
    job: Weak<JobLeaseInner>,
    binding: AdapterBindingKey,
}

#[derive(Debug)]
pub(crate) struct PreparationArtifact<T> {
    pub(crate) value: T,
    pub(crate) retained: JobResourceObservation,
}

/// What one device job of a preparation batch produced.
pub(crate) enum PreparationStep<T> {
    /// The operation stopped at a boundary of its own so that other work
    /// can take the device; it continues in a later device job.
    Yielded,
    /// The batch's artifacts, one per live row.
    Complete(Vec<Result<PreparationArtifact<T>>>),
}

#[derive(Debug)]
pub(crate) enum PreparationRowOutcome<T> {
    Committed {
        artifact: PreparationArtifact<T>,
        bridge: PreparationAdmissionBridge,
    },
    Cancelled,
    TimedOut,
    Failed(Error),
}

#[derive(Debug)]
enum PreparationPhysicalOutcome<T> {
    Committed {
        artifact: PreparationArtifact<T>,
        job: JobLease,
    },
    Cancelled,
    TimedOut,
    Failed(Error),
}

/// Physical memory currently owned by an admitted direct job. Host and
/// accelerator bytes are mapped to the backend's actual memory domains before
/// reconciliation, while the original reservation remains immutable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JobResourceObservation {
    pub host_bytes: u64,
    pub accelerator_bytes: u64,
}

impl JobResourceObservation {
    pub const fn new(host_bytes: u64, accelerator_bytes: u64) -> Self {
        Self {
            host_bytes,
            accelerator_bytes,
        }
    }

    pub const fn host(host_bytes: u64) -> Self {
        Self::new(host_bytes, 0)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct CoordinatorSnapshot {
    pub capacity: usize,
    pub active_jobs: usize,
    /// Jobs the general queue admits at once, and how many it holds.
    pub queue_capacity: usize,
    pub queued_jobs: usize,
    /// The same for the real-time queue, which Realtime-class jobs and
    /// real-time sessions draw from.
    pub realtime_queue_capacity: usize,
    pub realtime_queued_jobs: usize,
    pub active_preparation_bridges: usize,
    pub active_model_loads: usize,
    pub active_executions: usize,
    /// Total physical memory reserved across every backend memory domain.
    pub reserved_memory_bytes: u64,
    pub reserved_host_memory_bytes: u64,
    pub reserved_device_memory_bytes: u64,
    pub reserved_unified_memory_bytes: u64,
    /// Reserved device bytes their owners report as allocated.
    pub materialized_device_memory_bytes: u64,
    /// Reserved device bytes not allocated yet. Guarded admission charges
    /// them against live free device memory.
    pub pending_device_memory_bytes: u64,
    /// Device memory in use (capacity minus driver-free) that no reservation
    /// reports as allocated: the backend context, kernel modules and library
    /// workspaces loaded on first use, graph pools, transients, and other
    /// processes. Growth after a model load comes out of its safety reserve.
    pub untracked_device_memory_bytes: u64,
    pub admitted_total: u64,
    pub rejected_total: u64,
    pub expired_total: u64,
    /// Stages of host-resident models an accelerator coordinator ran on its
    /// host-model lane instead of the device permit (D4: Sortformer on Metal).
    pub host_model_stages_total: u64,
    pub draining: bool,
    pub poisoned: bool,
}

/// Cloneable handle to the one fair physical-launch semaphore shared by the
/// scheduler executor and direct runtime jobs.
#[derive(Debug, Clone)]
pub(crate) struct PhysicalExecutionAdmission {
    inner: Arc<PhysicalExecutionAdmissionInner>,
}

#[derive(Debug)]
struct PhysicalExecutionAdmissionInner {
    execution_group: Option<ExecutionGroupId>,
    capacity: usize,
    permits: Arc<Semaphore>,
    groups: Mutex<HashMap<ExecutionGroupId, Weak<GroupPhysicalAdmission>>>,
    models: Mutex<HashMap<(ExecutionGroupId, ModelInstanceId), Weak<ModelPhysicalAdmission>>>,
    active: AtomicUsize,
    idle: Arc<Notify>,
    poison_reason: Mutex<Option<String>>,
}

/// One execution group's units, granted to the loaded models that share it
/// in weighted-fair order rather than arrival order.
#[derive(Debug)]
struct GroupPhysicalAdmission {
    permits: Arc<FairPermits>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelAdmissionPolicy {
    Exclusive,
    Concurrent { max_in_flight: usize },
}

#[derive(Debug)]
struct ModelPhysicalAdmission {
    policy: ModelAdmissionPolicy,
    permits: Arc<Semaphore>,
}

struct PhysicalPermitWaitMetric {
    started: Instant,
}

impl Drop for PhysicalPermitWaitMetric {
    fn drop(&mut self) {
        crate::engine::metrics::record_engine_physical_permit_wait(self.started.elapsed());
    }
}

impl PhysicalExecutionAdmission {
    pub(crate) fn standalone(capacity: usize) -> Self {
        Self::with_idle(None, capacity, Arc::new(Notify::new()))
    }

    fn with_idle(
        execution_group: Option<ExecutionGroupId>,
        capacity: usize,
        idle: Arc<Notify>,
    ) -> Self {
        let capacity = capacity.max(1);
        Self {
            inner: Arc::new(PhysicalExecutionAdmissionInner {
                execution_group,
                capacity,
                permits: Arc::new(Semaphore::new(capacity)),
                groups: Mutex::new(HashMap::new()),
                models: Mutex::new(HashMap::new()),
                active: AtomicUsize::new(0),
                idle,
                poison_reason: Mutex::new(None),
            }),
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.inner.capacity
    }

    pub(crate) fn active(&self) -> usize {
        self.inner.active.load(Ordering::Acquire)
    }

    pub(crate) fn poison_reason(&self) -> Option<String> {
        self.inner
            .poison_reason
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    pub(crate) fn ensure_healthy(&self) -> Result<()> {
        if let Some(reason) = self.poison_reason() {
            return Err(Error::Overloaded(format!(
                "physical inference runtime is poisoned and must be recreated: {reason}"
            )));
        }
        Ok(())
    }

    pub(crate) fn poison(&self, reason: impl Into<String>) {
        let inserted = {
            let mut poison_reason = self
                .inner
                .poison_reason
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if poison_reason.is_some() {
                false
            } else {
                *poison_reason = Some(reason.into());
                true
            }
        };
        if !inserted {
            return;
        }

        self.inner.permits.close();
        for admission in self
            .inner
            .groups
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .values()
            .filter_map(Weak::upgrade)
        {
            admission.permits.close();
        }
        for admission in self
            .inner
            .models
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .values()
            .filter_map(Weak::upgrade)
        {
            admission.permits.close();
        }
        self.inner.idle.notify_waiters();
    }

    fn required_units(
        &self,
        launch_policy: PhysicalLaunchPolicy,
        batch_mode: NativeBatchMode,
        row_width: usize,
    ) -> Result<usize> {
        if row_width == 0 {
            return Err(Error::InvalidInput(
                "physical dispatch row width must be greater than zero".to_string(),
            ));
        }
        if matches!(launch_policy, PhysicalLaunchPolicy::Concurrent { .. })
            && batch_mode == NativeBatchMode::None
            && row_width > self.inner.capacity
        {
            return Err(Error::InvalidInput(format!(
                "request-parallel width {row_width} exceeds coordinator capacity {}",
                self.inner.capacity
            )));
        }
        Ok(match launch_policy {
            PhysicalLaunchPolicy::ExecutionGroupExclusive
            | PhysicalLaunchPolicy::ModelExclusive => 1,
            PhysicalLaunchPolicy::Concurrent { .. } if batch_mode == NativeBatchMode::None => {
                row_width
            }
            PhysicalLaunchPolicy::Concurrent { .. } => 1,
        })
    }

    #[cfg(test)]
    pub(crate) async fn acquire_dispatch(
        &self,
        execution_group: ExecutionGroupId,
        model_instance: ModelInstanceId,
        launch_policy: PhysicalLaunchPolicy,
        batch_mode: NativeBatchMode,
        row_width: usize,
        deadline: Option<Instant>,
    ) -> Result<PhysicalExecutionLease> {
        self.acquire_weighted_dispatch(
            execution_group,
            model_instance,
            launch_policy,
            batch_mode,
            row_width,
            deadline,
            1,
        )
        .await
    }

    /// Admits one dispatch of `model_instance`. Models that share the
    /// execution group take turns in weighted-fair order: each model is a
    /// flow charged for its hold time divided by `weight`, the service
    /// weight of the dispatch's most latency-sensitive workload class.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn acquire_weighted_dispatch(
        &self,
        execution_group: ExecutionGroupId,
        model_instance: ModelInstanceId,
        launch_policy: PhysicalLaunchPolicy,
        batch_mode: NativeBatchMode,
        row_width: usize,
        deadline: Option<Instant>,
        weight: u64,
    ) -> Result<PhysicalExecutionLease> {
        self.ensure_healthy()?;
        if self
            .inner
            .execution_group
            .is_some_and(|expected| expected != execution_group)
        {
            return Err(Error::InvalidInput(
                "physical dispatch belongs to a different execution group".to_string(),
            ));
        }
        let units = self.required_units(launch_policy, batch_mode, row_width)?;
        let _permit_wait_metric = PhysicalPermitWaitMetric {
            started: Instant::now(),
        };
        let model = self.model_admission(execution_group, model_instance, launch_policy)?;
        let model_permit = match model.as_ref() {
            Some(model) => {
                let model_units = match model.policy {
                    ModelAdmissionPolicy::Exclusive => 1,
                    ModelAdmissionPolicy::Concurrent { .. } => units,
                };
                Some(
                    Self::acquire_from(model.permits.clone(), model_units, deadline, "model")
                        .await?,
                )
            }
            None => None,
        };
        let group = self.group_admission(execution_group);
        let group_units = if launch_policy == PhysicalLaunchPolicy::ExecutionGroupExclusive {
            self.inner.capacity
        } else {
            units
        };
        let group_permit = Self::acquire_fair(
            &group.permits,
            group_units,
            model_instance.get(),
            weight,
            deadline,
            "execution-group",
        )
        .await?;
        self.acquire_units(
            units,
            deadline,
            Some(group),
            Some(group_permit),
            model,
            model_permit,
        )
        .await
    }

    async fn acquire_units(
        &self,
        units: usize,
        deadline: Option<Instant>,
        group: Option<Arc<GroupPhysicalAdmission>>,
        group_permit: Option<FairPermit>,
        model: Option<Arc<ModelPhysicalAdmission>>,
        model_permit: Option<OwnedSemaphorePermit>,
    ) -> Result<PhysicalExecutionLease> {
        self.ensure_healthy()?;
        if units == 0 {
            return Err(Error::InvalidInput(
                "execution units must be greater than zero".to_string(),
            ));
        }
        if units > self.inner.capacity {
            return Err(Error::InvalidInput(format!(
                "requested {units} execution units exceeds coordinator capacity {}",
                self.inner.capacity
            )));
        }
        let permit =
            Self::acquire_from(self.inner.permits.clone(), units, deadline, "device").await?;
        self.ensure_healthy()?;
        self.inner.active.fetch_add(1, Ordering::AcqRel);
        Ok(PhysicalExecutionLease {
            admission: self.clone(),
            _group: group,
            _group_permit: group_permit,
            _model: model,
            _model_permit: model_permit,
            _permit: permit,
        })
    }

    fn group_admission(&self, execution_group: ExecutionGroupId) -> Arc<GroupPhysicalAdmission> {
        let mut groups = self
            .inner
            .groups
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(active) = groups.get(&execution_group).and_then(Weak::upgrade) {
            return active;
        }
        groups.retain(|_, admission| admission.strong_count() > 0);
        let admission = Arc::new(GroupPhysicalAdmission {
            permits: FairPermits::new(self.inner.capacity),
        });
        groups.insert(execution_group, Arc::downgrade(&admission));
        admission
    }

    async fn acquire_from(
        permits: Arc<Semaphore>,
        units: usize,
        deadline: Option<Instant>,
        scope: &'static str,
    ) -> Result<OwnedSemaphorePermit> {
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            crate::engine::metrics::record_engine_physical_defer(
                crate::engine::metrics::EnginePhysicalDeferReason::ExecutionCapacity,
            );
            return Err(Error::Timeout(format!("{scope} execution capacity")));
        }
        let units = u32::try_from(units).map_err(|_| {
            Error::InvalidInput("execution unit request exceeds supported range".to_string())
        })?;
        let acquire = permits.acquire_many_owned(units);
        let permit = match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline.into(), acquire).await {
                Ok(acquired) => {
                    acquired.map_err(|_| Error::Overloaded("coordinator closed".to_string()))
                }
                Err(_) => Err(Error::Timeout(format!("{scope} execution capacity"))),
            },
            None => acquire
                .await
                .map_err(|_| Error::Overloaded("coordinator closed".to_string())),
        };
        let permit = match permit {
            Ok(permit) => permit,
            Err(error) => {
                crate::engine::metrics::record_engine_physical_defer(
                    crate::engine::metrics::EnginePhysicalDeferReason::ExecutionCapacity,
                );
                return Err(error);
            }
        };
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            drop(permit);
            crate::engine::metrics::record_engine_physical_defer(
                crate::engine::metrics::EnginePhysicalDeferReason::ExecutionCapacity,
            );
            return Err(Error::Timeout(format!("{scope} execution capacity")));
        }
        Ok(permit)
    }

    /// [`Self::acquire_from`] for a group's weighted-fair units.
    async fn acquire_fair(
        permits: &Arc<FairPermits>,
        units: usize,
        flow: u64,
        weight: u64,
        deadline: Option<Instant>,
        scope: &'static str,
    ) -> Result<FairPermit> {
        let expired = || {
            crate::engine::metrics::record_engine_physical_defer(
                crate::engine::metrics::EnginePhysicalDeferReason::ExecutionCapacity,
            );
            Error::Timeout(format!("{scope} execution capacity"))
        };
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            return Err(expired());
        }
        let permit = match permits.acquire(units, flow, weight, deadline).await {
            Ok(permit) => permit,
            Err(FairAcquireError::Timeout) => return Err(expired()),
            Err(FairAcquireError::Closed) => {
                crate::engine::metrics::record_engine_physical_defer(
                    crate::engine::metrics::EnginePhysicalDeferReason::ExecutionCapacity,
                );
                return Err(Error::Overloaded("coordinator closed".to_string()));
            }
        };
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            drop(permit);
            return Err(expired());
        }
        Ok(permit)
    }

    fn model_admission(
        &self,
        execution_group: ExecutionGroupId,
        model_instance: ModelInstanceId,
        launch_policy: PhysicalLaunchPolicy,
    ) -> Result<Option<Arc<ModelPhysicalAdmission>>> {
        let policy = match launch_policy {
            PhysicalLaunchPolicy::ExecutionGroupExclusive => return Ok(None),
            PhysicalLaunchPolicy::ModelExclusive => ModelAdmissionPolicy::Exclusive,
            PhysicalLaunchPolicy::Concurrent {
                max_in_flight_per_model,
            } => ModelAdmissionPolicy::Concurrent {
                max_in_flight: max_in_flight_per_model.get().min(self.inner.capacity),
            },
        };
        let key = (execution_group, model_instance);
        let mut models = self
            .inner
            .models
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(active) = models.get(&key).and_then(Weak::upgrade) {
            if active.policy != policy {
                return Err(Error::InvalidInput(
                    "physical launch policy changed for an active model instance".to_string(),
                ));
            }
            return Ok(Some(active));
        }
        models.retain(|_, admission| admission.strong_count() > 0);
        let capacity = match policy {
            ModelAdmissionPolicy::Exclusive => 1,
            ModelAdmissionPolicy::Concurrent { max_in_flight } => max_in_flight,
        };
        let admission = Arc::new(ModelPhysicalAdmission {
            policy,
            permits: Arc::new(Semaphore::new(capacity)),
        });
        models.insert(key, Arc::downgrade(&admission));
        Ok(Some(admission))
    }
}

#[derive(Debug)]
pub(crate) struct PhysicalExecutionLease {
    admission: PhysicalExecutionAdmission,
    _group_permit: Option<FairPermit>,
    _group: Option<Arc<GroupPhysicalAdmission>>,
    _model_permit: Option<OwnedSemaphorePermit>,
    _model: Option<Arc<ModelPhysicalAdmission>>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for PhysicalExecutionLease {
    fn drop(&mut self) {
        if self.admission.inner.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.admission.inner.idle.notify_waiters();
        }
    }
}

/// Waits for device work that a failed loaded stage may still have queued.
#[derive(Clone)]
struct StageDeviceFence(Arc<dyn Fn() -> Result<()> + Send + Sync>);

impl std::fmt::Debug for StageDeviceFence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StageDeviceFence")
    }
}

/// Request preparations (chat templates, tokenization, context compaction,
/// audio decoding) that may run at once: half the host's cores, between two
/// and eight, and never fewer than the device's own capacity. They used to
/// share the device capacity of one, so one request's audio decode queued
/// every other request's tokenization. Each preparation still reserves its
/// own memory.
/// The workspace one native preparation batch of `rows` rows reserves: the
/// rows' own priced workspace (`aggregate`) plus the stage's fixed per-row,
/// per-work-unit and base terms, refused when it exceeds the stage maximum
/// sealed at load.
pub(crate) fn native_preparation_workspace(
    stage: &crate::engine::StageDescriptor,
    aggregate: WorkCost,
    rows: usize,
) -> Result<ResourceVector> {
    let rows = u64::try_from(rows).map_err(|_| {
        Error::Overloaded("native preparation width exceeds work accounting".to_string())
    })?;
    let fixed_workspace = stage
        .workspace_per_row_bytes
        .checked_mul(rows)
        .and_then(|bytes| {
            stage
                .workspace_per_work_unit_bytes
                .checked_mul(aggregate.logical_units)
                .and_then(|units| bytes.checked_add(units))
        })
        .and_then(|bytes| bytes.checked_add(stage.workspace_base_bytes))
        .ok_or_else(|| {
            Error::Overloaded("native preparation workspace accounting overflow".to_string())
        })?;
    let workspace = aggregate
        .workspace
        .checked_add(ResourceVector::temporary_workspace(fixed_workspace))?;
    let workspace_bytes = workspace.workspace_bytes()?;
    if workspace_bytes > stage.max_workspace_bytes {
        return Err(Error::Overloaded(format!(
            "native preparation workspace {workspace_bytes} exceeds loaded stage maximum {}",
            stage.max_workspace_bytes
        )));
    }
    Ok(workspace)
}

fn host_preparation_capacity(device_capacity: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    (cores / 2).clamp(2, 8).max(device_capacity)
}

#[derive(Debug)]
pub struct InferenceCoordinator {
    execution_group_id: ExecutionGroupId,
    capacity: usize,
    backend: BackendKind,
    /// Queue permits of every class but Realtime.
    jobs: Arc<Semaphore>,
    queue_capacity: usize,
    /// Queue permits of Realtime-class jobs, which include each real-time
    /// session's lease for its whole life. Kept apart so a full general
    /// queue cannot refuse a call, and an open session takes nothing from
    /// the general queue.
    realtime_jobs: Arc<Semaphore>,
    realtime_queue_capacity: usize,
    host_work: Arc<Semaphore>,
    /// One stage at a time of a model whose weights and compute live in host
    /// memory while this coordinator owns an accelerator. Separate from
    /// `host_work`, so a long model stage does not queue request preparation.
    host_models: Arc<Semaphore>,
    host_model_stages_total: AtomicU64,
    execution: PhysicalExecutionAdmission,
    resources: Arc<ResourceAuthority>,
    /// Runs direct inference stages; `None` only for device-less test
    /// coordinators, whose stages run on the blocking pool.
    device_thread: Option<Arc<DeviceThread>>,
    admission_gate: Mutex<()>,
    idle: Arc<Notify>,
    active_jobs: AtomicUsize,
    live_jobs: Arc<LiveJobs>,
    active_preparation_bridges: AtomicUsize,
    active_model_loads: AtomicUsize,
    admitted_total: AtomicU64,
    rejected_total: AtomicU64,
    expired_total: AtomicU64,
    draining: AtomicBool,
    /// Present for a Metal or CUDA device; CPU work is complete on return.
    failed_stage_fence: Option<StageDeviceFence>,
}

impl InferenceCoordinator {
    #[cfg(test)]
    pub fn new(backend: BackendKind, execution_parallelism: usize, max_queued_jobs: usize) -> Self {
        let provider = Arc::new(DeviceCapacityProvider::for_tests(backend));
        let authority = match backend {
            BackendKind::Cpu | BackendKind::Metal => ResourceAuthority::new_advisory(provider),
            BackendKind::Cuda => ResourceAuthority::new(provider),
        };
        Self::with_resource_authority(
            backend,
            execution_parallelism,
            max_queued_jobs,
            Arc::new(authority),
        )
    }

    pub fn new_with_device(
        backend: BackendKind,
        device: DeviceProfile,
        execution_parallelism: usize,
        max_queued_jobs: usize,
    ) -> Result<Self> {
        let location = validate_device_identity(backend, &device)?;
        let device_thread = DeviceThread::for_device(&device.device)?;
        let failed_stage_fence =
            matches!(backend, BackendKind::Metal | BackendKind::Cuda).then(|| {
                let device = device.device.clone();
                StageDeviceFence(Arc::new(move || device.synchronize().map_err(Error::from)))
            });
        let provider = Arc::new(DeviceCapacityProvider::new(backend, device)?);
        let resources = shared_resource_authority(location, provider)?;
        let mut coordinator = Self::with_resource_authority(
            backend,
            execution_parallelism,
            max_queued_jobs,
            resources,
        );
        coordinator.device_thread = Some(device_thread);
        coordinator.failed_stage_fence = failed_stage_fence;
        Ok(coordinator)
    }

    fn with_resource_authority(
        backend: BackendKind,
        execution_parallelism: usize,
        max_queued_jobs: usize,
        resources: Arc<ResourceAuthority>,
    ) -> Self {
        let capacity = match backend {
            // Accelerator overlap needs backend/device-stream certification;
            // current certificates cover CPU scalar execution only.
            BackendKind::Metal | BackendKind::Cuda => 1,
            BackendKind::Cpu => execution_parallelism.max(1),
        };
        let execution_group_id =
            ExecutionGroupId::new(NEXT_EXECUTION_GROUP_ID.fetch_add(1, Ordering::Relaxed));
        let idle = Arc::new(Notify::new());
        let queue_capacity = max_queued_jobs.max(capacity).max(1);
        Self {
            execution_group_id,
            capacity,
            backend,
            jobs: Arc::new(Semaphore::new(queue_capacity)),
            queue_capacity,
            realtime_jobs: Arc::new(Semaphore::new(queue_capacity)),
            realtime_queue_capacity: queue_capacity,
            host_work: Arc::new(Semaphore::new(host_preparation_capacity(capacity))),
            host_models: Arc::new(Semaphore::new(1)),
            host_model_stages_total: AtomicU64::new(0),
            execution: PhysicalExecutionAdmission::with_idle(
                Some(execution_group_id),
                capacity,
                idle.clone(),
            ),
            resources,
            device_thread: None,
            admission_gate: Mutex::new(()),
            idle,
            active_jobs: AtomicUsize::new(0),
            live_jobs: Arc::default(),
            active_preparation_bridges: AtomicUsize::new(0),
            active_model_loads: AtomicUsize::new(0),
            admitted_total: AtomicU64::new(0),
            rejected_total: AtomicU64::new(0),
            expired_total: AtomicU64::new(0),
            draining: AtomicBool::new(false),
            failed_stage_fence: None,
        }
    }

    /// Size the real-time queue for `sessions` concurrent real-time
    /// sessions. It is never smaller than the general queue, so real-time
    /// work keeps at least the queue depth it had when the classes shared
    /// one queue.
    pub(crate) fn with_realtime_session_capacity(mut self, sessions: usize) -> Self {
        self.realtime_queue_capacity = sessions
            .max(self.queue_capacity)
            .min(Semaphore::MAX_PERMITS);
        self.realtime_jobs = Arc::new(Semaphore::new(self.realtime_queue_capacity));
        self
    }

    /// The queue a job of `workload_class` takes its permit from.
    fn job_queue(&self, workload_class: WorkloadClass) -> &Arc<Semaphore> {
        if workload_class == WorkloadClass::Realtime {
            &self.realtime_jobs
        } else {
            &self.jobs
        }
    }

    /// Take a queue permit for a job of `workload_class`, or refuse it
    /// because its queue is full.
    fn try_queue_permit(&self, workload_class: WorkloadClass) -> Result<OwnedSemaphorePermit> {
        self.job_queue(workload_class)
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                self.rejected_total.fetch_add(1, Ordering::Relaxed);
                Error::Overloaded(if workload_class == WorkloadClass::Realtime {
                    "real-time inference queue is full".to_string()
                } else {
                    "global inference queue is full".to_string()
                })
            })
    }

    #[cfg(test)]
    fn with_device_thread_for_test(mut self, device: Arc<DeviceThread>) -> Self {
        self.device_thread = Some(device);
        self
    }

    pub fn resource_authority(&self) -> Arc<ResourceAuthority> {
        self.resources.clone()
    }

    pub(crate) fn execution_group_id(&self) -> ExecutionGroupId {
        self.execution_group_id
    }

    pub(crate) fn physical_execution_admission(&self) -> PhysicalExecutionAdmission {
        self.execution.clone()
    }

    /// The jobs a caller is waiting on.
    pub(crate) fn live_jobs(&self) -> Arc<LiveJobs> {
        self.live_jobs.clone()
    }

    pub fn snapshot(&self) -> CoordinatorSnapshot {
        let authority = self.resources.snapshot();
        let reserved = authority.reserved;
        let shared_host_unified = known_memory_bytes(reserved.host_bytes)
            .saturating_add(known_memory_bytes(reserved.unified_bytes));
        let reserved_host_memory_bytes = match self.backend {
            BackendKind::Cpu => shared_host_unified,
            BackendKind::Metal => 0,
            BackendKind::Cuda => known_memory_bytes(reserved.host_bytes),
        };
        let reserved_device_memory_bytes = known_memory_bytes(reserved.device_bytes);
        let reserved_unified_memory_bytes = match self.backend {
            BackendKind::Metal => shared_host_unified,
            BackendKind::Cpu => 0,
            BackendKind::Cuda => known_memory_bytes(reserved.unified_bytes),
        };
        let reserved_memory_bytes = reserved_host_memory_bytes
            .saturating_add(reserved_device_memory_bytes)
            .saturating_add(reserved_unified_memory_bytes);
        let materialized_device_memory_bytes =
            known_memory_bytes(authority.materialized.device_bytes);
        // With a device observer (Metal's allocated size, CUDA's used device
        // memory) this is what the process holds beyond every lease's
        // materialized usage, in the backend's own domain; Metal has no
        // device-domain capacity, so the capacity difference read zero there.
        let untracked_device_memory_bytes = self
            .resources
            .untracked_device_bytes(self.backend)
            .unwrap_or_else(|| {
                match (
                    authority.physical.capacity.device_bytes,
                    authority.physical.available.device_bytes,
                ) {
                    (ResourceAmount::Known(capacity), ResourceAmount::Known(available)) => capacity
                        .saturating_sub(available)
                        .saturating_sub(materialized_device_memory_bytes),
                    _ => 0,
                }
            });
        CoordinatorSnapshot {
            capacity: self.capacity,
            active_jobs: self.active_jobs.load(Ordering::Relaxed),
            queue_capacity: self.queue_capacity,
            queued_jobs: self
                .queue_capacity
                .saturating_sub(self.jobs.available_permits()),
            realtime_queue_capacity: self.realtime_queue_capacity,
            realtime_queued_jobs: self
                .realtime_queue_capacity
                .saturating_sub(self.realtime_jobs.available_permits()),
            active_preparation_bridges: self.active_preparation_bridges.load(Ordering::Relaxed),
            active_model_loads: self.active_model_loads.load(Ordering::Relaxed),
            active_executions: self.execution.active(),
            reserved_memory_bytes,
            reserved_host_memory_bytes,
            reserved_device_memory_bytes,
            reserved_unified_memory_bytes,
            materialized_device_memory_bytes,
            pending_device_memory_bytes: known_memory_bytes(authority.pending.device_bytes),
            untracked_device_memory_bytes,
            admitted_total: self.admitted_total.load(Ordering::Relaxed),
            rejected_total: self.rejected_total.load(Ordering::Relaxed),
            expired_total: self.expired_total.load(Ordering::Relaxed),
            host_model_stages_total: self.host_model_stages_total.load(Ordering::Relaxed),
            draining: self.draining.load(Ordering::Acquire),
            // The shared resource authority poisons alongside the execution
            // guard on backend-fatal errors (Metal command-buffer OOM at a
            // load fence); probes and the desktop must see both.
            poisoned: self.execution.poison_reason().is_some()
                || self.resources.poison_reason().is_some(),
        }
    }

    /// Latch `error` as a fatal device fault when it is one, with the
    /// classification device execution uses, on this runtime's execution
    /// admission only: the resource authority is shared by every runtime in
    /// the process, and an injected fault must not fail the others. Returns
    /// whether the runtime is now poisoned.
    pub(crate) fn latch_fatal_device_fault_for_test(&self, error: &Error) -> bool {
        let Some(fault) = fatal_device_fault(error) else {
            return false;
        };
        self.execution
            .poison(format!("fatal device fault ({fault}) during inference"));
        true
    }

    /// Execution admission poison is permanent for this process; a resource
    /// authority poison alone clears once the backend fully drains.
    pub fn health(&self) -> RuntimeHealth {
        if let Some(reason) = self.execution.poison_reason() {
            RuntimeHealth::Failed { reason }
        } else if let Some(reason) = self.resources.poison_reason() {
            RuntimeHealth::Degraded { reason }
        } else {
            RuntimeHealth::Healthy
        }
    }

    pub fn begin_drain(&self) {
        let _gate = self
            .admission_gate
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        self.draining.store(true, Ordering::Release);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub async fn wait_for_idle(&self, deadline: Instant) -> Result<()> {
        loop {
            let notified = self.idle.notified();
            if self.active_jobs.load(Ordering::Acquire) == 0
                && self.active_preparation_bridges.load(Ordering::Acquire) == 0
                && self.active_model_loads.load(Ordering::Acquire) == 0
                && self.execution.active() == 0
            {
                return Ok(());
            }
            tokio::time::timeout_at(deadline.into(), notified)
                .await
                .map_err(|_| Error::Timeout("inference coordinator drain".to_string()))?;
        }
    }

    pub async fn admit(self: &Arc<Self>, spec: JobSpec) -> Result<JobLease> {
        self.admit_with_initial_observation(spec, None)
    }

    /// Admit a job whose retained input allocation already exists and is
    /// reflected in the physical provider. Reservation and observation are
    /// committed atomically so existing memory is not charged as pending.
    pub async fn admit_observed(
        self: &Arc<Self>,
        spec: JobSpec,
        observation: JobResourceObservation,
    ) -> Result<JobLease> {
        self.admit_with_initial_observation(spec, Some(observation))
    }

    /// [`Self::admit_observed`] for a request that should queue, not fail,
    /// while memory that admitted work holds is the only reason it cannot
    /// start: it retries as in [`wait_for_held_capacity`] until the request's
    /// deadline, or [`ADMISSION_CAPACITY_WAIT`] without one. A full queue, a
    /// draining or unhealthy runtime and a request too large for the machine
    /// still fail at once.
    pub async fn admit_observed_waiting(
        self: &Arc<Self>,
        spec: JobSpec,
        observation: JobResourceObservation,
    ) -> Result<JobLease> {
        let wait = spec.deadline.map_or(ADMISSION_CAPACITY_WAIT, |deadline| {
            deadline.saturating_duration_since(Instant::now())
        });
        let request_id = spec.request_id.clone();
        wait_for_held_capacity(wait, || {
            let spec = spec.clone();
            async move { self.admit_observed(spec, observation).await }
        })
        .await
        .inspect_err(|error| {
            if crate::engine::resources::is_held_capacity_refusal(error) {
                crate::engine::metrics::record_engine_request_failure(
                    &request_id,
                    "admission",
                    "overloaded",
                    &error.to_string(),
                );
            }
        })
    }

    /// Remove preparation lane eligibility while retaining its resource
    /// authorization. The returned bridge owns no queue permit and cannot run
    /// work; its reservation remains live until a fresh admission adopts it or
    /// the bridge is dropped.
    pub(crate) fn bridge_preparation_admission(
        self: &Arc<Self>,
        preparation: JobLease,
    ) -> Result<PreparationAdmissionBridge> {
        if Arc::strong_count(&preparation._inner) != 1 {
            return Err(Error::InferenceError(
                "preparation handoff cannot proceed while cloned admission leases remain"
                    .to_string(),
            ));
        }
        let JobLease { _inner, spec, .. } = preparation;
        let inner = Arc::try_unwrap(_inner).map_err(|_| {
            Error::InferenceError("preparation admission became shared during handoff".to_string())
        })?;
        let JobLeaseInner {
            coordinator,
            admitted_at,
            _permit,
            reservation,
            active,
        } = inner;
        if !Arc::ptr_eq(self, &coordinator) {
            return Err(Error::InferenceError(
                "preparation admission belongs to a different coordinator".to_string(),
            ));
        }
        drop(_permit);
        self.active_preparation_bridges
            .fetch_add(1, Ordering::AcqRel);
        drop(active);
        Ok(PreparationAdmissionBridge {
            coordinator,
            admitted_at,
            preparation_spec: spec,
            reservation: Some(
                reservation
                    .into_inner()
                    .unwrap_or_else(|poison| poison.into_inner()),
            ),
        })
    }

    /// Compete fairly for a fresh job permit, then atomically exchange the
    /// bridge's retained resource authorization into the resolved admission.
    // Failure returns the bridge so its retained authorization remains recoverable.
    #[allow(clippy::result_large_err)]
    pub(crate) async fn admit_observed_from_preparation(
        self: &Arc<Self>,
        mut bridge: PreparationAdmissionBridge,
        execution: JobSpec,
        observation: JobResourceObservation,
    ) -> std::result::Result<JobLease, PreparationAdmissionFailure> {
        macro_rules! fail {
            ($error:expr) => {
                return Err(PreparationAdmissionFailure {
                    error: $error,
                    bridge,
                })
            };
        }
        if !Arc::ptr_eq(self, &bridge.coordinator) {
            fail!(Error::InvalidInput(
                "preparation bridge belongs to a different coordinator".to_string(),
            ));
        }
        if bridge.preparation_spec.request_id != execution.request_id
            || bridge.preparation_spec.priority != execution.priority
            || bridge.preparation_spec.workload_class != execution.workload_class
            || bridge.preparation_spec.deadline != execution.deadline
        {
            fail!(Error::InvalidInput(
                "preparation handoff changed immutable request admission identity".to_string(),
            ));
        }
        let _gate = self
            .admission_gate
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if self.draining.load(Ordering::Acquire) {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            fail!(Error::Overloaded("runtime is draining".to_string()));
        }
        if let Err(error) = self.execution.ensure_healthy() {
            fail!(error);
        }
        if execution
            .deadline
            .is_some_and(|deadline| deadline <= Instant::now())
        {
            self.expired_total.fetch_add(1, Ordering::Relaxed);
            fail!(Error::Timeout(execution.request_id));
        }
        let permit = match self.try_queue_permit(execution.workload_class) {
            Ok(permit) => permit,
            Err(error) => fail!(error),
        };
        let resources = match effective_resources(execution.resources, self.backend) {
            Ok(resources) => resources,
            Err(error) => fail!(error),
        };
        let materialized = match observed_resources(observation, self.backend) {
            Ok(materialized) => materialized,
            Err(error) => fail!(error),
        };
        let mut reservation = match bridge.reservation.take() {
            Some(reservation) => reservation,
            None => fail!(Error::InferenceError(
                "preparation bridge reservation was already consumed".to_string(),
            )),
        };
        if let Err(error) = reservation.resize(resources) {
            bridge.reservation = Some(reservation);
            fail!(error);
        }
        if let Err(error) = reservation.record_materialized_usage(materialized) {
            bridge.reservation = Some(reservation);
            fail!(error);
        }
        self.active_jobs.fetch_add(1, Ordering::Relaxed);
        self.admitted_total.fetch_add(1, Ordering::Relaxed);
        Ok(JobLease {
            _inner: Arc::new(JobLeaseInner {
                coordinator: self.clone(),
                admitted_at: bridge.admitted_at,
                _permit: permit,
                reservation: Mutex::new(reservation),
                active: ActiveJobGuard::new(self, execution.workload_class),
            }),
            spec: execution,
            cancellation: None,
        })
    }

    fn admit_with_initial_observation(
        self: &Arc<Self>,
        spec: JobSpec,
        observation: Option<JobResourceObservation>,
    ) -> Result<JobLease> {
        let request_id = spec.request_id.clone();
        self.admit_observed_inner(spec, observation)
            .inspect_err(|error| {
                // A held-capacity refusal is retried by waiting callers, which
                // record it if it outlasts the wait; the resource authority
                // records every one with its margin.
                if crate::engine::resources::is_held_capacity_refusal(error) {
                    return;
                }
                let kind = match error {
                    Error::Overloaded(_) => "overloaded",
                    Error::Timeout(_) => "timeout",
                    _ => "refused",
                };
                crate::engine::metrics::record_engine_request_failure(
                    &request_id,
                    "admission",
                    kind,
                    &error.to_string(),
                );
            })
    }

    fn admit_observed_inner(
        self: &Arc<Self>,
        spec: JobSpec,
        observation: Option<JobResourceObservation>,
    ) -> Result<JobLease> {
        let _gate = self
            .admission_gate
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if self.draining.load(Ordering::Acquire) {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            return Err(Error::Overloaded("runtime is draining".to_string()));
        }
        if let Err(error) = self.execution.ensure_healthy() {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
        if spec
            .deadline
            .is_some_and(|deadline| deadline <= Instant::now())
        {
            self.expired_total.fetch_add(1, Ordering::Relaxed);
            return Err(Error::Timeout(spec.request_id));
        }
        let permit = self.try_queue_permit(spec.workload_class)?;
        let effective_resources = effective_resources(spec.resources, self.backend)?;
        let owner = ReservationOwner::new(ReservationClass::Request, spec.request_id.clone());
        let reservation = observation
            .map(|observation| observed_resources(observation, self.backend))
            .transpose()
            .and_then(|materialized| match materialized {
                Some(materialized) => self.resources.reserve_with_initial_materialized(
                    owner,
                    effective_resources,
                    materialized,
                ),
                None => self.resources.reserve(owner, effective_resources),
            })
            .inspect_err(|_err| {
                self.rejected_total.fetch_add(1, Ordering::Relaxed);
            })?;
        self.active_jobs.fetch_add(1, Ordering::Relaxed);
        self.admitted_total.fetch_add(1, Ordering::Relaxed);
        Ok(JobLease {
            _inner: Arc::new(JobLeaseInner {
                coordinator: self.clone(),
                admitted_at: Instant::now(),
                _permit: permit,
                reservation: Mutex::new(reservation),
                active: ActiveJobGuard::new(self, spec.workload_class),
            }),
            spec,
            cancellation: None,
        })
    }

    /// Admit one cold model-load lifecycle operation. Model loads do not take
    /// an execution permit, but drain must wait for artifact acquisition,
    /// instantiation, and publication to finish before unloading residency.
    pub fn begin_model_load(
        self: &Arc<Self>,
        model_key: impl Into<String>,
    ) -> Result<ModelLoadLease> {
        let _gate = self
            .admission_gate
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if self.draining.load(Ordering::Acquire) {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            return Err(Error::Overloaded("runtime is draining".to_string()));
        }
        if let Err(error) = self.execution.ensure_healthy() {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            return Err(error);
        }
        self.active_model_loads.fetch_add(1, Ordering::AcqRel);
        Ok(ModelLoadLease {
            coordinator: self.clone(),
            _model_key: model_key.into(),
        })
    }

    #[cfg(test)]
    async fn acquire_execution(
        self: &Arc<Self>,
        deadline: Option<Instant>,
    ) -> Result<PhysicalExecutionLease> {
        self.acquire_execution_units(1, deadline).await
    }

    /// Reserve one pipeline stage's working set beside its job, priced by the
    /// model the stage runs (not by the job's worst case). The claim is a
    /// request claim, so the live-memory check applies, and it is released
    /// when the returned lease drops at the end of the stage.
    pub(crate) fn reserve_stage_workspace(
        &self,
        job: &JobLease,
        stage: &str,
        workspace: JobResourceObservation,
    ) -> Result<StageWorkspaceLease> {
        let owner = ReservationOwner::new(
            ReservationClass::Request,
            format!("{}:{stage}", job.spec.request_id),
        );
        let lease = self
            .resources
            .reserve(owner, observed_resources(workspace, self.backend)?)?;
        Ok(StageWorkspaceLease {
            backend: self.backend,
            lease,
        })
    }

    /// Reserve scratch memory for one physical tensor dispatch. This does not
    /// acquire execution capacity; the coordinator-owned engine or direct
    /// runner retains execution capacity independently for the device work.
    pub(crate) fn reserve_batch_workspace(
        &self,
        execution_group: ExecutionGroupId,
        batch_id: BatchId,
        resources: ResourceVector,
    ) -> Result<BatchWorkspaceLease> {
        if !matches!(resources.kv_bytes, ResourceAmount::Known(0)) {
            return Err(Error::InvalidInput(
                "batch workspace estimate contains persistent KV resources".to_string(),
            ));
        }
        let resources = effective_resources(resources, self.backend)?;
        self.resources
            .reserve_batch_workspace(execution_group, batch_id, resources)
    }

    #[cfg(test)]
    async fn acquire_execution_units(
        self: &Arc<Self>,
        units: usize,
        deadline: Option<Instant>,
    ) -> Result<PhysicalExecutionLease> {
        self.count_execution_timeout(
            self.execution
                .acquire_units(units, deadline, None, None, None, None)
                .await,
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn acquire_physical_dispatch(
        self: &Arc<Self>,
        execution_group: ExecutionGroupId,
        model_instance: ModelInstanceId,
        launch_policy: PhysicalLaunchPolicy,
        batch_mode: NativeBatchMode,
        row_width: usize,
        deadline: Option<Instant>,
        weight: u64,
    ) -> Result<PhysicalExecutionLease> {
        self.count_execution_timeout(
            self.execution
                .acquire_weighted_dispatch(
                    execution_group,
                    model_instance,
                    launch_policy,
                    batch_mode,
                    row_width,
                    deadline,
                    weight,
                )
                .await,
        )
    }

    fn count_execution_timeout<T>(&self, result: Result<T>) -> Result<T> {
        if matches!(result, Err(Error::Timeout(_))) {
            self.expired_total.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    /// Admit a request before invoking its potentially expensive preparation
    /// closure. The caller deadline covers model loading and preprocessing as
    /// well as later execution, and a rejected request performs no preparation.
    pub async fn admit_then_prepare<T, P, F>(
        self: &Arc<Self>,
        spec: JobSpec,
        prepare: P,
    ) -> Result<(JobLease, T)>
    where
        P: FnOnce() -> F,
        F: Future<Output = Result<T>>,
    {
        let job = self.admit(spec).await?;
        self.prepare_admitted_job(job, prepare).await
    }

    /// Admit an input that is already physically allocated, then perform
    /// asynchronous preparation under the same end-to-end deadline.
    pub async fn admit_then_prepare_observed<T, P, F>(
        self: &Arc<Self>,
        spec: JobSpec,
        observation: JobResourceObservation,
        prepare: P,
    ) -> Result<(JobLease, T)>
    where
        P: FnOnce() -> F,
        F: Future<Output = Result<T>>,
    {
        let job = self.admit_observed(spec, observation).await?;
        self.prepare_admitted_job(job, prepare).await
    }

    async fn prepare_admitted_job<T, P, F>(
        self: &Arc<Self>,
        job: JobLease,
        prepare: P,
    ) -> Result<(JobLease, T)>
    where
        P: FnOnce() -> F,
        F: Future<Output = Result<T>>,
    {
        let request_id = job.spec.request_id.clone();
        let prepared = match job.spec.deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), prepare())
                .await
                .map_err(|_| {
                    self.expired_total.fetch_add(1, Ordering::Relaxed);
                    Error::Timeout(request_id.clone())
                })??,
            None => prepare().await?,
        };
        if job
            .spec
            .deadline
            .is_some_and(|deadline| deadline <= Instant::now())
        {
            self.expired_total.fetch_add(1, Ordering::Relaxed);
            return Err(Error::Timeout(request_id));
        }
        Ok((job, prepared))
    }

    #[cfg(test)]
    pub(crate) async fn run_stage<T, F>(self: &Arc<Self>, job: &JobLease, future: F) -> Result<T>
    where
        F: Future<Output = Result<T>>,
    {
        let deadline = job.spec.deadline;
        let _execution = self
            .acquire_physical_dispatch(
                self.execution_group_id,
                ModelInstanceId::new(0),
                PhysicalLaunchPolicy::ExecutionGroupExclusive,
                NativeBatchMode::None,
                1,
                deadline,
                job.spec.workload_class.service_weight(),
            )
            .await?;
        let result = future.await;
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            self.expired_total.fetch_add(1, Ordering::Relaxed);
            return Err(Error::Timeout("direct inference job".to_string()));
        }
        result
    }

    /// Acquire an operation-ordering guard under the job's deadline. This is
    /// used before allocating owned inputs for serialized blocking stages, so
    /// cancelled or timed-out callers cannot queue unbounded input copies.
    pub(crate) async fn acquire_job_ordering(
        &self,
        job: &JobLease,
        ordering: Arc<tokio::sync::Mutex<()>>,
    ) -> Result<OwnedMutexGuard<()>> {
        let acquire = ordering.lock_owned();
        match job.spec.deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire)
                .await
                .map_err(|_| {
                    self.expired_total.fetch_add(1, Ordering::Relaxed);
                    Error::Timeout(job.spec.request_id.clone())
                }),
            None => Ok(acquire.await),
        }
    }

    /// Execute synchronous model work off Tokio workers while retaining the
    /// execution permit and job reservation until physical work really ends.
    /// Deadline expiry detaches the blocking task instead of cancelling it.
    #[cfg(test)]
    pub(crate) async fn run_blocking_stage<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.run_blocking_stage_inner(job, operation).await
    }

    /// Execute admitted CPU-side preparation without spending backend device
    /// capacity. Host work has its own bounded lane and retains the job lease
    /// until a detached blocking task physically exits.
    pub(crate) async fn run_host_blocking_stage<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        let acquire = self.host_work.clone().acquire_owned();
        let permit = match job.spec.deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire)
                .await
                .map_err(|_| {
                    self.expired_total.fetch_add(1, Ordering::Relaxed);
                    Error::Timeout(job.spec.request_id.clone())
                })?
                .map_err(|_| Error::Overloaded("coordinator closed".to_string()))?,
            None => acquire
                .await
                .map_err(|_| Error::Overloaded("coordinator closed".to_string()))?,
        };
        self.run_blocking_task(job, permit, "host preparation", None, operation)
            .await
    }

    /// Execute one scalar stage of a loaded model whose weights and compute
    /// live in host memory (D4: Sortformer runs on CPU on Metal). On an
    /// accelerator coordinator the stage issues no device work, so it takes
    /// the host-model lane instead of the device execution permit, and
    /// interactive device work is not queued behind it. On a CPU coordinator
    /// the host is the device: the stage takes the execution permit as any
    /// loaded stage does. Cancellation, the deadline and the job lease apply
    /// either way.
    pub(crate) async fn run_loaded_host_model_stage<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        contract: LoadedExecutionContract,
        work: WorkUnit,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        if self.backend == BackendKind::Cpu {
            return self
                .run_loaded_blocking_stage(job, contract, work, operation)
                .await;
        }
        let binding = self.validate_loaded_execution_contract(&contract)?;
        let stage = binding.stage_for_work(&work)?;
        if stage.domain != ExecutionDomain::ExecutionGroup
            || stage.batch_mode != NativeBatchMode::None
        {
            return Err(Error::InvalidInput(
                "a host-model stage must be a scalar execution-group stage".to_string(),
            ));
        }
        let acquire = self.host_models.clone().acquire_owned();
        let permit = match job.spec.deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire)
                .await
                .map_err(|_| {
                    self.expired_total.fetch_add(1, Ordering::Relaxed);
                    Error::Timeout(job.spec.request_id.clone())
                })?
                .map_err(|_| Error::Overloaded("coordinator closed".to_string()))?,
            None => acquire
                .await
                .map_err(|_| Error::Overloaded("coordinator closed".to_string()))?,
        };
        self.host_model_stages_total.fetch_add(1, Ordering::Relaxed);
        self.run_blocking_task(job, permit, "host model", None, move || {
            let _contract = contract;
            let _work = work;
            operation()
        })
        .await
    }

    /// Execute one independently scheduled scalar row through an exact loaded
    /// adapter. `max_batch_size` bounds concurrent rows for scalar adapters; it
    /// does not imply that this call receives a native tensor batch.
    /// Direct, realtime, and pipeline runners use this compatibility boundary
    /// until their model stage gains a proven native tensor adapter.
    pub(crate) async fn run_loaded_blocking_stage<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        contract: LoadedExecutionContract,
        work: WorkUnit,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        let binding = self.validate_loaded_execution_contract(&contract)?;
        let stage = binding.stage_for_work(&work)?;
        if stage.domain != ExecutionDomain::ExecutionGroup {
            return Err(Error::InvalidInput(
                "host-only adapter stage cannot enter device execution".to_string(),
            ));
        }
        if stage.batch_mode != NativeBatchMode::None {
            return Err(Error::InvalidInput(
                "runtime scalar runner cannot execute a native tensor stage".to_string(),
            ));
        }
        let launch_policy = stage.physical_launch_policy;
        let failed_stage_fence = self.failed_stage_fence.clone();

        self.run_blocking_stage_inner_with_policy(
            job,
            binding.execution_group_id,
            binding.model_instance_id,
            launch_policy,
            move || {
                let _contract = contract;
                let _work = work;
                let result = operation();
                if let (Err(error), Some(fence)) = (&result, &failed_stage_fence) {
                    // A failed stage may have queued device work; wait for it
                    // while this task still holds the execution permit and job.
                    if let Err(fence_error) = (fence.0)() {
                        tracing::warn!(
                            error = %fence_error,
                            operation_error = %error,
                            "failed to fence the device after a failed loaded stage"
                        );
                    }
                }
                result
            },
        )
        .await
    }

    /// Seal one admitted request to the exact loaded preparation stage. The
    /// returned row cannot be constructed by sibling runtime modules and its
    /// seal is bound to this precise `JobLeaseInner` allocation.
    pub(crate) fn seal_preparation_row(
        self: &Arc<Self>,
        job: JobLease,
        contract: &LoadedExecutionContract,
        work: &WorkUnit,
        cost: WorkCost,
        materialized_tensor_elements: u64,
        cancellation: PreparationCancellation,
    ) -> Result<PreparationBatchRow> {
        if !Arc::ptr_eq(&job._inner.coordinator, self) {
            return Err(Error::InvalidInput(
                "preparation job belongs to a different coordinator".to_string(),
            ));
        }
        let binding = self.validate_loaded_execution_contract(contract)?;
        let stage = binding.stage_for_work(work)?;
        if stage.selector != crate::engine::StageWorkSelector::PreSequencePreparation {
            return Err(Error::InvalidInput(
                "preparation row requires an exact pre-sequence stage".to_string(),
            ));
        }
        Ok(PreparationBatchRow {
            seal: PreparationRowSeal {
                job: Arc::downgrade(&job._inner),
                binding: binding.key_for_stage(stage.id)?,
            },
            job,
            cost,
            materialized_tensor_elements,
            cancellation,
        })
    }

    /// Execute one model-native, pre-sequence preparation batch against an
    /// exact loaded adapter generation. Batch formation remains the caller's
    /// responsibility; this boundary authenticates the stage, holds every row
    /// admission, reserves its exact transient workspace, and enters the
    /// physical model once at the declared native width.
    pub(crate) async fn run_loaded_native_preparation_batch<T, F>(
        self: &Arc<Self>,
        rows: Vec<PreparationBatchRow>,
        contract: LoadedExecutionContract,
        work: WorkUnit,
        operation: F,
    ) -> Result<Vec<PreparationRowOutcome<T>>>
    where
        T: Send + 'static,
        F: FnOnce(&[usize]) -> Result<Vec<Result<PreparationArtifact<T>>>> + Send + 'static,
    {
        let mut operation = Some(operation);
        self.run_loaded_native_preparation_batch_in_parts(rows, contract, work, move |live| {
            let operation = operation.take().ok_or_else(|| {
                Error::InferenceError("native preparation ran after it completed".to_string())
            })?;
            operation(live).map(PreparationStep::Complete)
        })
        .await
    }

    /// Take the device turn of a native preparation stage before its batch
    /// is formed, so the batch can hold every row that arrived while the
    /// turn was awaited. `weight` and `deadline` are those of the rows
    /// waiting now. `None` when the stage's dispatch is sized by its rows
    /// (request-parallel work) or the turn cannot be had by `deadline`; the
    /// batch then takes its own turn in
    /// [`Self::run_loaded_native_preparation_batch`], which also settles its
    /// expired rows.
    pub(crate) async fn acquire_preparation_dispatch(
        self: &Arc<Self>,
        contract: &LoadedExecutionContract,
        work: &WorkUnit,
        deadline: Option<Instant>,
        weight: u64,
    ) -> Option<PreparationDispatch> {
        let binding = self.validate_loaded_execution_contract(contract).ok()?;
        let stage = binding.stage_for_work(work).ok()?;
        if stage.selector != crate::engine::StageWorkSelector::PreSequencePreparation
            || stage.batch_mode == NativeBatchMode::None
        {
            return None;
        }
        let execution = self
            .acquire_physical_dispatch(
                binding.execution_group_id,
                binding.model_instance_id,
                stage.physical_launch_policy,
                stage.batch_mode,
                1,
                deadline,
                weight,
            )
            .await
            .ok()?;
        Some(PreparationDispatch {
            binding: binding.key_for_stage(stage.id).ok()?,
            execution,
        })
    }

    /// [`Self::run_loaded_native_preparation_batch`] on a device turn taken
    /// with [`Self::acquire_preparation_dispatch`] for the same stage.
    pub(crate) async fn run_loaded_native_preparation_batch_dispatched<T, F>(
        self: &Arc<Self>,
        rows: Vec<PreparationBatchRow>,
        contract: LoadedExecutionContract,
        work: WorkUnit,
        dispatch: Option<PreparationDispatch>,
        operation: F,
    ) -> Result<Vec<PreparationRowOutcome<T>>>
    where
        T: Send + 'static,
        F: FnOnce(&[usize]) -> Result<Vec<Result<PreparationArtifact<T>>>> + Send + 'static,
    {
        let mut operation = Some(operation);
        self.run_native_preparation_batch_jobs(rows, contract, work, dispatch, move |live| {
            let operation = operation.take().ok_or_else(|| {
                Error::InferenceError("native preparation ran after it completed".to_string())
            })?;
            operation(live).map(PreparationStep::Complete)
        })
        .await
    }

    /// [`Self::run_loaded_native_preparation_batch`] for an operation that
    /// may stop between its own units of work: each `Yielded` ends the
    /// device job and releases the physical dispatch, so waiting work of
    /// the same or another model runs before the operation is called again
    /// in a new job. The rows' leases are held from the first job to the
    /// last; each job reserves the batch workspace for itself, under its
    /// dispatch, so a yielded batch holds none while other work runs. An
    /// operation that never yields runs as the single job of
    /// `run_loaded_native_preparation_batch`.
    pub(crate) async fn run_loaded_native_preparation_batch_in_parts<T, F>(
        self: &Arc<Self>,
        rows: Vec<PreparationBatchRow>,
        contract: LoadedExecutionContract,
        work: WorkUnit,
        operation: F,
    ) -> Result<Vec<PreparationRowOutcome<T>>>
    where
        T: Send + 'static,
        F: FnMut(&[usize]) -> Result<PreparationStep<T>> + Send + 'static,
    {
        self.run_native_preparation_batch_jobs(rows, contract, work, None, operation)
            .await
    }

    /// The device jobs of one native preparation batch. `dispatch` is the
    /// first job's device turn when the caller took it before forming the
    /// batch; every later job, and the first without one, takes its own.
    async fn run_native_preparation_batch_jobs<T, F>(
        self: &Arc<Self>,
        rows: Vec<PreparationBatchRow>,
        contract: LoadedExecutionContract,
        work: WorkUnit,
        mut dispatch: Option<PreparationDispatch>,
        operation: F,
    ) -> Result<Vec<PreparationRowOutcome<T>>>
    where
        T: Send + 'static,
        F: FnMut(&[usize]) -> Result<PreparationStep<T>> + Send + 'static,
    {
        if rows.is_empty() {
            return Err(Error::InvalidInput(
                "native preparation batch has no admitted rows".to_string(),
            ));
        }
        if !matches!(work, WorkUnit::PreSequencePreparation { .. }) {
            return Err(Error::InvalidInput(
                "native preparation runner requires pre-sequence preparation work".to_string(),
            ));
        }
        let binding = self.validate_loaded_execution_contract(&contract)?;
        let stage = binding.stage_for_work(&work)?;
        let native_batch = stage.batch_mode != NativeBatchMode::None
            && stage.concurrency == crate::engine::ConcurrencyClass::Batchable;
        let authenticated_scalar = stage.batch_mode == NativeBatchMode::None
            && stage.concurrency == crate::engine::ConcurrencyClass::Exclusive
            && stage.max_batch_size == 1
            && rows.len() == 1;
        if stage.selector != crate::engine::StageWorkSelector::PreSequencePreparation
            || stage.domain != ExecutionDomain::ExecutionGroup
            || (!native_batch && !authenticated_scalar)
        {
            return Err(Error::InvalidInput(
                "loaded adapter has no exact native or width-one pre-sequence preparation stage"
                    .to_string(),
            ));
        }
        let expected_binding = binding.key_for_stage(stage.id)?;
        if dispatch
            .as_ref()
            .is_some_and(|dispatch| dispatch.binding != expected_binding)
        {
            return Err(Error::InvalidInput(
                "native preparation device turn belongs to a different loaded stage".to_string(),
            ));
        }
        let mut request_ids = std::collections::HashSet::with_capacity(rows.len());
        for row in &rows {
            if !Arc::ptr_eq(self, &row.job._inner.coordinator)
                || row.seal.binding != expected_binding
                || !row
                    .seal
                    .job
                    .upgrade()
                    .is_some_and(|sealed| Arc::ptr_eq(&sealed, &row.job._inner))
                || !request_ids.insert(row.job.spec.request_id.clone())
            {
                return Err(Error::InvalidInput(
                    "native preparation row crossed coordinator or loaded adapter identity"
                        .to_string(),
                ));
            }
        }
        let mut outcomes: Vec<Option<PreparationPhysicalOutcome<T>>> =
            (0..rows.len()).map(|_| None).collect();
        let now = Instant::now();
        let mut live = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            if row.cancellation.is_cancelled() {
                outcomes[index] = Some(PreparationPhysicalOutcome::Cancelled);
            } else if row
                .job
                .spec
                .deadline
                .is_some_and(|deadline| deadline <= now)
            {
                outcomes[index] = Some(PreparationPhysicalOutcome::TimedOut);
            } else {
                live.push(index);
            }
        }
        if live.is_empty() {
            return Ok(outcomes
                .into_iter()
                .map(
                    |outcome| match outcome.expect("non-live row has a terminal outcome") {
                        PreparationPhysicalOutcome::Cancelled => PreparationRowOutcome::Cancelled,
                        PreparationPhysicalOutcome::TimedOut => PreparationRowOutcome::TimedOut,
                        PreparationPhysicalOutcome::Failed(error) => {
                            PreparationRowOutcome::Failed(error)
                        }
                        PreparationPhysicalOutcome::Committed { .. } => {
                            unreachable!("no model call can commit an empty live batch")
                        }
                    },
                )
                .collect());
        }
        if live.len() > stage.max_batch_size {
            return Err(Error::Overloaded(format!(
                "native preparation width {} exceeds loaded stage maximum {}",
                live.len(),
                stage.max_batch_size
            )));
        }
        let mut aggregate = WorkCost::default();
        let mut materialized_tensor_elements = 0u64;
        for index in &live {
            aggregate = aggregate.checked_add(rows[*index].cost).ok_or_else(|| {
                Error::Overloaded("native preparation work accounting overflow".to_string())
            })?;
            materialized_tensor_elements = materialized_tensor_elements
                .checked_add(rows[*index].materialized_tensor_elements)
                .ok_or_else(|| {
                    Error::Overloaded(
                        "native preparation materialized work accounting overflow".to_string(),
                    )
                })?;
        }
        if aggregate.logical_units == 0 || aggregate.logical_units > stage.max_work_units {
            return Err(Error::Overloaded(format!(
                "native preparation work {} exceeds loaded stage maximum {}",
                aggregate.logical_units, stage.max_work_units
            )));
        }
        let useful = aggregate.tensor_elements;
        if materialized_tensor_elements < useful {
            return Err(Error::InvalidInput(
                "native preparation materialized tensor work is below useful work".to_string(),
            ));
        }
        match stage.shape_policy {
            StageShapePolicy::Independent => {
                return Err(Error::InvalidInput(
                    "native preparation stage cannot declare independent scalar shapes".to_string(),
                ));
            }
            StageShapePolicy::Exact => {
                let first = rows[live[0]].cost.tensor_elements;
                if live
                    .iter()
                    .any(|index| rows[*index].cost.tensor_elements != first)
                    || materialized_tensor_elements != useful
                {
                    return Err(Error::InvalidInput(
                        "exact native preparation batch contains unequal or padded rows"
                            .to_string(),
                    ));
                }
            }
            StageShapePolicy::Ragged => {
                if materialized_tensor_elements != useful {
                    return Err(Error::InvalidInput(
                        "ragged native preparation batch cannot claim padding".to_string(),
                    ));
                }
            }
            StageShapePolicy::Padded | StageShapePolicy::Bucketed => {
                let padding = materialized_tensor_elements.saturating_sub(useful);
                if useful == 0
                    || padding.saturating_mul(10_000)
                        > useful.saturating_mul(u64::from(stage.max_padding_basis_points))
                {
                    return Err(Error::Overloaded(
                        "native preparation padding exceeds loaded stage budget".to_string(),
                    ));
                }
            }
        }
        let workspace = native_preparation_workspace(stage, aggregate, live.len())?;
        let deadline = live
            .iter()
            .all(|index| rows[*index].job.spec.deadline.is_some())
            .then(|| {
                live.iter()
                    .filter_map(|index| rows[*index].job.spec.deadline)
                    .max()
                    .expect("nonempty live rows have finite deadlines")
            });
        let tag = DeviceJobTag {
            flow: binding.model_instance_id.get(),
            weight: live
                .iter()
                .map(|index| rows[*index].job.spec.workload_class.service_weight())
                .max()
                .unwrap_or(1),
        };
        let first = rows[live[0]].job.clone();
        // What a device job hands back when its operation yielded: all the
        // next job needs.
        let mut parts = (operation, live, outcomes, rows, contract, work);
        let physical = loop {
            let execution = match dispatch.take() {
                Some(dispatch) => dispatch.execution,
                None => {
                    self.acquire_physical_dispatch(
                        binding.execution_group_id,
                        binding.model_instance_id,
                        stage.physical_launch_policy,
                        stage.batch_mode,
                        parts.1.len(),
                        deadline,
                        tag.weight,
                    )
                    .await?
                }
            };
            let batch_id = BatchId::new(NEXT_DIRECT_BATCH_ID.fetch_add(1, Ordering::Relaxed));
            let workspace_lease =
                self.reserve_batch_workspace(binding.execution_group_id, batch_id, workspace)?;
            let job = self
                .run_blocking_task_with_deadline(
                    &first,
                    deadline,
                    (execution, workspace_lease),
                    "inference",
                    Some(tag),
                    move || {
                        let (mut operation, live, mut outcomes, rows, contract, work) = parts;
                        let physical = match operation(&live) {
                            Ok(PreparationStep::Yielded) => {
                                return Ok(Err((operation, live, outcomes, rows, contract, work)));
                            }
                            Ok(PreparationStep::Complete(outputs))
                                if outputs.len() == live.len() =>
                            {
                                outputs
                            }
                            Ok(PreparationStep::Complete(_)) => {
                                return Err(Error::InferenceError(
                                    "native preparation output width does not match live row width"
                                        .to_string(),
                                ));
                            }
                            Err(error) => {
                                // Every live row fails with the operation's own
                                // error kind: an input error stays a 400 rather
                                // than becoming an internal error.
                                for index in &live {
                                    outcomes[*index] =
                                        Some(PreparationPhysicalOutcome::Failed(error.replicate()));
                                }
                                return Ok(Ok(outcomes
                                    .into_iter()
                                    .map(Option::unwrap)
                                    .collect::<Vec<_>>()));
                            }
                        };
                        let mut rows: Vec<Option<PreparationBatchRow>> =
                            rows.into_iter().map(Some).collect();
                        for (index, output) in live.into_iter().zip(physical) {
                            let row = rows[index]
                                .take()
                                .expect("live preparation row is consumed exactly once");
                            let outcome = match output {
                                Err(error) => PreparationPhysicalOutcome::Failed(error),
                                Ok(_artifact)
                                    if row
                                        .job
                                        .spec
                                        .deadline
                                        .is_some_and(|deadline| deadline <= Instant::now()) =>
                                {
                                    PreparationPhysicalOutcome::TimedOut
                                }
                                Ok(artifact) => {
                                    if !row.cancellation.begin_commit() {
                                        PreparationPhysicalOutcome::Cancelled
                                    } else {
                                        let committed = row
                                            .job
                                            .record_materialized_usage(artifact.retained)
                                            .map_err(|error| match error {
                                                Error::InferenceError(message) => {
                                                    Error::InferenceError(format!(
                                                        "{message}, stage=preparation_commit"
                                                    ))
                                                }
                                                error => error,
                                            })
                                            .map(|()| PreparationPhysicalOutcome::Committed {
                                                artifact,
                                                job: row.job,
                                            })
                                            .unwrap_or_else(PreparationPhysicalOutcome::Failed);
                                        row.cancellation.finish_commit();
                                        committed
                                    }
                                }
                            };
                            outcomes[index] = Some(outcome);
                        }
                        Ok(Ok(outcomes.into_iter().map(Option::unwrap).collect()))
                    },
                )
                .await?;
            match job {
                Ok(physical) => break physical,
                Err(yielded) => parts = yielded,
            }
        };
        // The blocking helper and its retained task clone are gone after the
        // await; drop our deadline-anchor clone before requiring unique row
        // ownership for the admission bridge.
        drop(first);
        physical
            .into_iter()
            .map(|outcome| {
                Ok(match outcome {
                    PreparationPhysicalOutcome::Committed { artifact, job } => {
                        match self.bridge_preparation_admission(job) {
                            Ok(bridge) => PreparationRowOutcome::Committed { artifact, bridge },
                            Err(error) => PreparationRowOutcome::Failed(error),
                        }
                    }
                    PreparationPhysicalOutcome::Cancelled => PreparationRowOutcome::Cancelled,
                    PreparationPhysicalOutcome::TimedOut => PreparationRowOutcome::TimedOut,
                    PreparationPhysicalOutcome::Failed(error) => {
                        PreparationRowOutcome::Failed(error)
                    }
                })
            })
            .collect()
    }

    fn validate_loaded_execution_contract(
        &self,
        contract: &LoadedExecutionContract,
    ) -> Result<crate::engine::ExecutionAdapterBinding> {
        if !contract.execution_profile.resolved_from_loaded_model {
            return Err(Error::InferenceError(
                "runtime execution contract was not resolved from a loaded model".to_string(),
            ));
        }
        if contract.execution_group_id != self.execution_group_id {
            return Err(Error::InferenceError(
                "runtime execution contract belongs to a different execution group".to_string(),
            ));
        }
        if contract.execution_profile.backend != self.backend {
            return Err(Error::InferenceError(
                "runtime execution contract belongs to a different backend".to_string(),
            ));
        }
        contract.adapter_binding()
    }

    /// Execute a scalar stage with the complete typed invocation workspace
    /// sealed into its loaded capability binding. Paged attention, recurrent,
    /// append, ring, and static state are acquired and completed atomically.
    pub(crate) async fn run_loaded_blocking_stage_with_invocation_workspace<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        contract: LoadedExecutionContract,
        capability: LoadedCapabilityBinding,
        work: WorkUnit,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut crate::kv::v2::InvocationWorkspaceLeaseSetV2) -> Result<T> + Send + 'static,
    {
        let binding = self.validate_loaded_execution_contract(&contract)?;
        if capability.execution != binding {
            return Err(Error::InferenceError(
                "direct invocation state belongs to a different loaded execution adapter"
                    .to_string(),
            ));
        }
        capability
            .state
            .validate_against(self.backend, &capability.execution)?;
        let stage = binding.stage_for_work(&work)?;
        if stage.domain != ExecutionDomain::ExecutionGroup
            || stage.batch_mode != NativeBatchMode::None
        {
            return Err(Error::InvalidInput(
                "direct invocation state requires a scalar execution-group stage".to_string(),
            ));
        }
        let stage_id = stage.id;
        let launch_policy = stage.physical_launch_policy;
        self.run_blocking_stage_inner_with_policy(
            job,
            binding.execution_group_id,
            binding.model_instance_id,
            launch_policy,
            move || {
                let _contract = contract;
                let _work = work;
                let mut leases = capability
                    .state
                    .lease_complete_invocation_workspace_set(stage_id)?;
                // A failed operation may have queued device work; fence it
                // while this task still holds the execution permit and the job.
                let result = operation(&mut leases);
                let output = leases.fence_on_error(result)?;
                let _completions = leases.release()?;
                Ok(output)
            },
        )
        .await
    }

    /// Execute a scalar stage with the complete invocation-paged domain set
    /// sealed into its loaded capability binding.
    pub(crate) async fn run_loaded_blocking_stage_with_invocation_paged<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        contract: LoadedExecutionContract,
        capability: LoadedCapabilityBinding,
        work: WorkUnit,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut crate::kv::v2::InvocationPagedLeaseSetV2) -> Result<T> + Send + 'static,
    {
        let binding = self.validate_loaded_execution_contract(&contract)?;
        if capability.execution != binding {
            return Err(Error::InferenceError(
                "direct invocation state belongs to a different loaded execution adapter"
                    .to_string(),
            ));
        }
        capability
            .state
            .validate_against(self.backend, &capability.execution)?;
        let stage = binding.stage_for_work(&work)?;
        if stage.domain != ExecutionDomain::ExecutionGroup
            || stage.batch_mode != NativeBatchMode::None
        {
            return Err(Error::InvalidInput(
                "direct invocation paging requires a scalar execution-group stage".to_string(),
            ));
        }
        let stage_id = stage.id;
        let launch_policy = stage.physical_launch_policy;
        self.run_blocking_stage_inner_with_policy(
            job,
            binding.execution_group_id,
            binding.model_instance_id,
            launch_policy,
            move || {
                let _contract = contract;
                let _work = work;
                let mut leases = capability
                    .state
                    .lease_complete_invocation_paged_set(stage_id)?;
                // A failed operation may have queued device work; fence it
                // while this task still holds the execution permit and the job.
                let result = operation(&mut leases);
                let output = leases.fence_on_error(result)?;
                let _completions = leases.release()?;
                Ok(output)
            },
        )
        .await
    }

    #[cfg(test)]
    async fn run_blocking_stage_inner<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        self.run_blocking_stage_inner_with_policy(
            job,
            self.execution_group_id,
            ModelInstanceId::new(0),
            PhysicalLaunchPolicy::ExecutionGroupExclusive,
            operation,
        )
        .await
    }

    async fn run_blocking_stage_inner_with_policy<T, F>(
        self: &Arc<Self>,
        job: &JobLease,
        execution_group: ExecutionGroupId,
        model_instance: ModelInstanceId,
        launch_policy: PhysicalLaunchPolicy,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
    {
        let deadline = job.spec.deadline;
        // A direct stage is weighed against engine dispatches as its model's
        // flow, both for admission and on the device thread.
        let tag = DeviceJobTag {
            flow: model_instance.get(),
            weight: job.spec.workload_class.service_weight(),
        };
        let execution = self
            .acquire_physical_dispatch(
                execution_group,
                model_instance,
                launch_policy,
                NativeBatchMode::None,
                1,
                deadline,
                tag.weight,
            )
            .await?;
        self.execution.ensure_healthy()?;
        self.run_blocking_task(job, execution, "inference", Some(tag), operation)
            .await
    }

    async fn run_blocking_task<T, F, G>(
        self: &Arc<Self>,
        job: &JobLease,
        guard: G,
        task_kind: &'static str,
        tag: Option<DeviceJobTag>,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
        G: Send + 'static,
    {
        // A cancelled job runs no further stage: check before waiting on the
        // blocking pool and again once the stage holds its permits.
        job.ensure_not_cancelled()?;
        let stage_job = job.clone();
        let operation = move || {
            stage_job.ensure_not_cancelled()?;
            drop(stage_job);
            operation()
        };
        self.run_blocking_task_with_deadline(
            job,
            job.spec.deadline,
            guard,
            task_kind,
            tag,
            operation,
        )
        .await
    }

    /// Runs `operation` off the async workers. Inference runs on the device
    /// thread, as the flow `tag` names when given, else as a control job.
    #[allow(clippy::too_many_arguments)]
    async fn run_blocking_task_with_deadline<T, F, G>(
        self: &Arc<Self>,
        job: &JobLease,
        deadline: Option<Instant>,
        guard: G,
        task_kind: &'static str,
        tag: Option<DeviceJobTag>,
        operation: F,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T> + Send + 'static,
        G: Send + 'static,
    {
        let request_id = job.spec.request_id.clone();
        let retained_job = job.clone();
        let blocking_request_id = request_id.clone();
        let poison_admission = self.execution.clone();
        let poison_resources = self.resources.clone();
        let job = move || {
            let _guard = guard;
            let _job = retained_job;
            if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
                return Err(Error::Timeout(blocking_request_id));
            }
            let _physical_dispatch = (task_kind == "inference")
                .then(crate::engine::metrics::begin_engine_physical_dispatch);
            if task_kind == "inference" {
                crate::backends::probe_device_op("model.blocking_stage");
                return match std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation)) {
                    Ok(result) => {
                        if let Err(error) = &result {
                            latch_fatal_device_fault(error, &poison_admission, &poison_resources);
                        }
                        result
                    }
                    Err(payload) => {
                        let reason = "blocking inference task panicked after entry";
                        poison_admission.poison(reason);
                        poison_resources.poison(reason);
                        std::panic::resume_unwind(payload)
                    }
                };
            }
            operation()
        };
        // Device work runs on the device's own thread; host preparation and
        // device-less test coordinators use the blocking pool. Either way a
        // deadline detaches the job instead of cancelling it.
        let handle: Pin<Box<dyn Future<Output = Result<Result<T>>> + Send>> =
            match (&self.device_thread, task_kind) {
                (Some(device), "inference") => match tag {
                    Some(tag) => Box::pin(device.submit_tagged(tag, job)),
                    None => Box::pin(device.submit(job)),
                },
                _ => {
                    let handle = tokio::task::spawn_blocking(job);
                    Box::pin(async move {
                        handle
                            .await
                            .map_err(|error| Error::InferenceError(error.to_string()))
                    })
                }
            };
        let joined = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), handle)
                .await
                .map_err(|_| {
                    self.expired_total.fetch_add(1, Ordering::Relaxed);
                    Error::Timeout(request_id.clone())
                })?,
            None => handle.await,
        };
        let result = match joined {
            Ok(result) => result,
            Err(err) => {
                return Err(Error::InferenceError(format!(
                    "blocking {task_kind} task failed: {err}"
                )));
            }
        };
        if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
            self.expired_total.fetch_add(1, Ordering::Relaxed);
            return Err(Error::Timeout(request_id));
        }
        result
    }
}

/// A sticky device error poisons physical admission for the life of the
/// process, like a panic after native entry: the device cannot run later work.
fn latch_fatal_device_fault(
    error: &Error,
    execution: &PhysicalExecutionAdmission,
    resources: &ResourceAuthority,
) -> bool {
    let Some(fault) = fatal_device_fault(error) else {
        return false;
    };
    let reason = format!("fatal device fault ({fault}) during inference");
    tracing::error!(
        fault,
        error = %error,
        "{reason}; physical admission fails closed until the process is recreated"
    );
    execution.poison(reason.clone());
    resources.poison(reason);
    true
}

fn validate_device_identity(
    backend: BackendKind,
    device: &DeviceProfile,
) -> Result<DeviceLocation> {
    let location = device.device.location();
    validate_device_identity_parts(backend, device.kind, location)?;
    Ok(location)
}

fn validate_device_identity_parts(
    backend: BackendKind,
    kind: DeviceKind,
    location: DeviceLocation,
) -> Result<()> {
    let kind_backend = BackendKind::from(kind);
    let location_backend = match location {
        DeviceLocation::Cpu => BackendKind::Cpu,
        DeviceLocation::Metal { .. } => BackendKind::Metal,
        DeviceLocation::Cuda { .. } => BackendKind::Cuda,
    };
    if backend != kind_backend || kind_backend != location_backend {
        return Err(Error::ConfigError(format!(
            "inconsistent inference device identity: backend={backend:?}, kind={kind:?}, location={location:?}"
        )));
    }
    Ok(())
}

#[derive(Debug, Default)]
struct ResourceAuthorityRegistry {
    state: Mutex<ResourceAuthorityRegistryState>,
}

#[derive(Debug, Default)]
struct ResourceAuthorityRegistryState {
    host_unified: Option<SharedAuthorityRegistration>,
    exclusive_devices: HashMap<DeviceLocation, Weak<ResourceAuthority>>,
}

#[derive(Debug)]
struct SharedAuthorityRegistration {
    authority: Weak<ResourceAuthority>,
    provider: Arc<SharedHostUnifiedCapacityProvider>,
}

#[derive(Debug, Default)]
struct SharedHostUnifiedCapacityProvider {
    providers: Mutex<HashMap<DeviceLocation, Arc<dyn PhysicalCapacityProvider>>>,
}

impl SharedHostUnifiedCapacityProvider {
    fn register(&self, location: DeviceLocation, provider: Arc<dyn PhysicalCapacityProvider>) {
        self.providers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .entry(location)
            .or_insert(provider);
    }
}

impl PhysicalCapacityProvider for SharedHostUnifiedCapacityProvider {
    fn snapshot(&self) -> PhysicalCapacitySnapshot {
        self.combined_snapshot(false)
    }

    fn configured_budget(&self) -> Option<ResourceVector> {
        let providers = self
            .providers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let budget = providers
            .values()
            .filter_map(|provider| provider.configured_budget())
            .map(shared_host_unified_amount)
            .try_fold(None, |minimum, amount| match amount {
                ResourceAmount::Known(amount) => Ok(Some(
                    minimum.map_or(amount, |current: u64| current.min(amount)),
                )),
                ResourceAmount::Unknown => Err(()),
            })
            .ok()
            .flatten()?;
        Some(shared_host_unified_vector(ResourceAmount::Known(budget)))
    }

    fn refresh_after_release(&self) -> PhysicalCapacitySnapshot {
        self.combined_snapshot(true)
    }

    fn observed_device_usage_bytes(&self) -> Option<u64> {
        let providers = self
            .providers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        providers
            .values()
            .filter_map(|provider| provider.observed_device_usage_bytes())
            .reduce(u64::saturating_add)
    }

    fn metal_load_admission(&self) -> Option<MetalLoadAdmission> {
        let providers = self
            .providers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        providers
            .values()
            .find_map(|provider| provider.metal_load_admission())
    }

    fn advisory_host_available_bytes(&self) -> Option<u64> {
        let providers = self
            .providers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        providers
            .values()
            .find_map(|provider| provider.advisory_host_available_bytes())
    }
}

impl SharedHostUnifiedCapacityProvider {
    fn combined_snapshot(&self, refresh_after_release: bool) -> PhysicalCapacitySnapshot {
        let providers = self
            .providers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mut snapshots = providers.values().map(|provider| {
            if refresh_after_release {
                provider.refresh_after_release()
            } else {
                provider.snapshot()
            }
        });
        let Some(first) = snapshots.next() else {
            return PhysicalCapacitySnapshot {
                capacity: shared_host_unified_vector(ResourceAmount::Unknown),
                available: shared_host_unified_vector(ResourceAmount::Unknown),
                source: CapacitySource::Unavailable,
            };
        };
        let mut capacity = shared_host_unified_amount(first.capacity);
        let mut available = shared_host_unified_amount(first.available);
        for snapshot in snapshots {
            capacity =
                minimum_known_amount(capacity, shared_host_unified_amount(snapshot.capacity));
            available =
                minimum_known_amount(available, shared_host_unified_amount(snapshot.available));
        }
        PhysicalCapacitySnapshot {
            capacity: shared_host_unified_vector(capacity),
            available: shared_host_unified_vector(available),
            source: first.source,
        }
    }
}

fn shared_host_unified_amount(resources: ResourceVector) -> ResourceAmount {
    match (resources.host_bytes, resources.unified_bytes) {
        (ResourceAmount::Known(host), ResourceAmount::Known(unified)) => host
            .checked_add(unified)
            .map(ResourceAmount::Known)
            .unwrap_or(ResourceAmount::Unknown),
        _ => ResourceAmount::Unknown,
    }
}

fn shared_host_unified_vector(amount: ResourceAmount) -> ResourceVector {
    ResourceVector {
        unified_bytes: amount,
        ..ResourceVector::zero()
    }
}

fn minimum_known_amount(left: ResourceAmount, right: ResourceAmount) -> ResourceAmount {
    match (left, right) {
        (ResourceAmount::Known(left), ResourceAmount::Known(right)) => {
            ResourceAmount::Known(left.min(right))
        }
        _ => ResourceAmount::Unknown,
    }
}

impl ResourceAuthorityRegistry {
    fn authority_for(
        &self,
        location: DeviceLocation,
        provider: Arc<dyn PhysicalCapacityProvider>,
    ) -> Result<Arc<ResourceAuthority>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state
            .exclusive_devices
            .retain(|_, authority| authority.strong_count() > 0);
        if state
            .host_unified
            .as_ref()
            .is_some_and(|registration| registration.authority.strong_count() == 0)
        {
            state.host_unified = None;
        }

        match location {
            DeviceLocation::Cpu | DeviceLocation::Metal { .. } => {
                if let Some(conflicting_location) = state.exclusive_devices.keys().next().copied() {
                    return Err(resource_authority_conflict(conflicting_location, location));
                }
                if let Some(registration) = state.host_unified.as_ref() {
                    if let Some(authority) = registration.authority.upgrade() {
                        registration.provider.register(location, provider);
                        return Ok(authority);
                    }
                }
                let shared_provider = Arc::new(SharedHostUnifiedCapacityProvider::default());
                shared_provider.register(location, provider);
                let authority = Arc::new(ResourceAuthority::new_advisory_shared_host_unified(
                    shared_provider.clone(),
                ));
                state.host_unified = Some(SharedAuthorityRegistration {
                    authority: Arc::downgrade(&authority),
                    provider: shared_provider,
                });
                Ok(authority)
            }
            DeviceLocation::Cuda { .. } => {
                if state
                    .host_unified
                    .as_ref()
                    .and_then(|registration| registration.authority.upgrade())
                    .is_some()
                {
                    return Err(resource_authority_conflict(DeviceLocation::Cpu, location));
                }
                if let Some(authority) = state
                    .exclusive_devices
                    .get(&location)
                    .and_then(Weak::upgrade)
                {
                    return Ok(authority);
                }
                if let Some(conflicting_location) = state.exclusive_devices.keys().next().copied() {
                    return Err(resource_authority_conflict(conflicting_location, location));
                }
                let authority = Arc::new(ResourceAuthority::new(provider));
                state
                    .exclusive_devices
                    .insert(location, Arc::downgrade(&authority));
                Ok(authority)
            }
        }
    }
}

fn resource_authority_conflict(active: DeviceLocation, requested: DeviceLocation) -> Error {
    Error::ConfigError(format!(
        "simultaneous physical device locations are unsupported: {active:?} is already active and {requested:?} cannot be registered because the shared host-memory domain for CUDA is not yet split from per-device accounting"
    ))
}

fn shared_resource_authority(
    location: DeviceLocation,
    provider: Arc<dyn PhysicalCapacityProvider>,
) -> Result<Arc<ResourceAuthority>> {
    // CPU host allocations and Metal unified allocations spend one physical
    // pool on Apple Silicon, so they share a canonical authority even when
    // workers use distinct DeviceLocation identities. CUDA remains exclusive
    // until its shared host claim and per-device claim become composite.
    static AUTHORITIES: OnceLock<ResourceAuthorityRegistry> = OnceLock::new();
    AUTHORITIES
        .get_or_init(ResourceAuthorityRegistry::default)
        .authority_for(location, provider)
}

#[derive(Debug, Clone)]
pub struct JobLease {
    _inner: Arc<JobLeaseInner>,
    pub spec: JobSpec,
    cancellation: Option<JobCancellation>,
}

impl JobLease {
    /// When the coordinator admitted this request.
    pub fn admitted_at(&self) -> Instant {
        self._inner.admitted_at
    }

    /// Stop this job's stages once `cancellation` fires.
    pub(crate) fn with_cancellation(mut self, cancellation: JobCancellation) -> Self {
        self.cancellation = Some(cancellation);
        self
    }

    /// Fails with [`Error::Cancelled`] once the job's caller has cancelled it.
    pub(crate) fn ensure_not_cancelled(&self) -> Result<()> {
        if self
            .cancellation
            .as_ref()
            .is_some_and(JobCancellation::is_cancelled)
        {
            let request_id: String = self.spec.request_id.chars().take(128).collect();
            return Err(Error::Cancelled(format!(
                "job {request_id:?} was cancelled"
            )));
        }
        Ok(())
    }

    /// Reconcile observed physical usage against this job's authorization,
    /// which is fixed at admission and can only shrink. Future authorized
    /// growth remains pending. Observations are monotonic; the runtime
    /// restores pending claims before dropping or replacing temporary
    /// physical allocations.
    pub fn record_materialized_usage(&self, observation: JobResourceObservation) -> Result<()> {
        let resources = observed_resources(observation, self._inner.coordinator.backend)?;
        self.reservation()
            .record_materialized_usage(resources)
            .map_err(|error| match error {
                Error::InferenceError(message) => {
                    // Bound and escape caller-supplied correlation identifiers;
                    // never include request text, reference audio, or the spec.
                    let request_id: String = self.spec.request_id.chars().take(128).collect();
                    Error::InferenceError(format!(
                        "{message}, request_id={request_id:?}, backend={:?}",
                        self._inner.coordinator.backend,
                    ))
                }
                error => error,
            })
    }

    /// Restore a pending claim before releasing or replacing temporary
    /// physical storage. Delaying the physical release is conservative; doing
    /// it before this transition is not allowed.
    pub(crate) fn prepare_materialized_release(
        &self,
        observation: JobResourceObservation,
    ) -> Result<()> {
        let resources = observed_resources(observation, self._inner.coordinator.backend)?;
        self.reservation().prepare_materialized_release(resources)
    }

    /// Give back the part of this job's authorization it can no longer use
    /// (a decode allowance after decode). It never grows the job and never
    /// drops below its materialized usage.
    pub(crate) fn shrink_authorization(&self, resources: ResourceVector) -> Result<()> {
        let resources = effective_resources(resources, self._inner.coordinator.backend)?;
        self.reservation().shrink(resources)
    }

    fn reservation(&self) -> std::sync::MutexGuard<'_, ResourceLease> {
        self._inner
            .reservation
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

/// One pipeline stage's working-set reservation. Dropping it releases the
/// claim, so nothing stage-sized outlives the stage.
#[derive(Debug)]
pub(crate) struct StageWorkspaceLease {
    backend: BackendKind,
    lease: ResourceLease,
}

impl StageWorkspaceLease {
    /// Record the stage's allocation once it exists (see
    /// [`JobLease::record_materialized_usage`]).
    pub(crate) fn record_materialized_usage(
        &self,
        observation: JobResourceObservation,
    ) -> Result<()> {
        self.lease
            .record_materialized_usage(observed_resources(observation, self.backend)?)
    }

    /// Restore the pending claim before the stage frees its allocation.
    pub(crate) fn prepare_materialized_release(
        &self,
        observation: JobResourceObservation,
    ) -> Result<()> {
        self.lease
            .prepare_materialized_release(observed_resources(observation, self.backend)?)
    }
}

#[derive(Debug)]
pub struct ModelLoadLease {
    coordinator: Arc<InferenceCoordinator>,
    _model_key: String,
}

impl Drop for ModelLoadLease {
    fn drop(&mut self) {
        if self
            .coordinator
            .active_model_loads
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            self.coordinator.idle.notify_waiters();
        }
    }
}

/// The admitted jobs a caller is waiting on (the latency-sensitive classes),
/// for work that takes more of the device while there are none.
#[derive(Debug, Default)]
pub(crate) struct LiveJobs {
    state: Mutex<LiveJobsState>,
}

#[derive(Debug, Default)]
struct LiveJobsState {
    jobs: usize,
    /// When the last one left.
    last_left: Option<Instant>,
}

impl LiveJobs {
    /// Count a live job in until the returned guard drops.
    pub(crate) fn enter(self: &Arc<Self>) -> LiveJob {
        self.state().jobs += 1;
        LiveJob(self.clone())
    }

    /// Whether a live job is held now, or was within `hold`.
    pub(crate) fn present(&self, hold: Duration) -> bool {
        let state = self.state();
        state.jobs > 0 || state.last_left.is_some_and(|left| left.elapsed() < hold)
    }

    fn state(&self) -> std::sync::MutexGuard<'_, LiveJobsState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Forget the last departure, as if a hold had passed.
    #[cfg(test)]
    pub(crate) fn lapse(&self) {
        self.state().last_left = None;
    }
}

#[derive(Debug)]
pub(crate) struct LiveJob(Arc<LiveJobs>);

impl Drop for LiveJob {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.jobs = state.jobs.saturating_sub(1);
        state.last_left = Some(Instant::now());
    }
}

#[derive(Debug)]
struct JobLeaseInner {
    coordinator: Arc<InferenceCoordinator>,
    /// When the coordinator first admitted this request; a preparation
    /// handoff keeps the original admission.
    admitted_at: Instant,
    _permit: OwnedSemaphorePermit,
    // Locked only to shrink the authorization; observations take it briefly.
    reservation: Mutex<ResourceLease>,
    active: ActiveJobGuard,
}

#[derive(Debug)]
struct ActiveJobGuard {
    coordinator: Arc<InferenceCoordinator>,
    _live: Option<LiveJob>,
}

impl ActiveJobGuard {
    /// Counts out the job the caller has just counted in.
    fn new(coordinator: &Arc<InferenceCoordinator>, workload_class: WorkloadClass) -> Self {
        Self {
            coordinator: coordinator.clone(),
            _live: workload_class
                .is_latency_sensitive()
                .then(|| coordinator.live_jobs.enter()),
        }
    }
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        if self.coordinator.active_jobs.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.coordinator.idle.notify_waiters();
        }
    }
}

/// A native preparation stage's device turn, taken before its batch is
/// formed ([`InferenceCoordinator::acquire_preparation_dispatch`]).
#[derive(Debug)]
pub(crate) struct PreparationDispatch {
    binding: AdapterBindingKey,
    execution: PhysicalExecutionLease,
}

#[derive(Debug)]
pub(crate) struct PreparationAdmissionBridge {
    coordinator: Arc<InferenceCoordinator>,
    admitted_at: Instant,
    preparation_spec: JobSpec,
    reservation: Option<ResourceLease>,
}

impl Drop for PreparationAdmissionBridge {
    fn drop(&mut self) {
        if self
            .coordinator
            .active_preparation_bridges
            .fetch_sub(1, Ordering::AcqRel)
            == 1
        {
            self.coordinator.idle.notify_waiters();
        }
    }
}

#[derive(Debug)]
pub(crate) struct PreparationAdmissionFailure {
    pub(crate) error: Error,
    pub(crate) bridge: PreparationAdmissionBridge,
}

fn effective_resources(requested: ResourceVector, backend: BackendKind) -> Result<ResourceVector> {
    let reject_off_domain = |amount: ResourceAmount, domain: &str| {
        match amount {
        ResourceAmount::Known(0) => Ok(()),
        ResourceAmount::Known(_) => Err(Error::InvalidInput(format!(
            "{backend:?} request resource estimate contains nonzero {domain} memory outside its physical backend domain"
        ))),
        ResourceAmount::Unknown => Err(Error::InvalidInput(format!(
            "{backend:?} request resource estimate contains unresolved {domain} memory outside its physical backend domain"
        ))),
    }
    };
    match requested.compute_slots {
        ResourceAmount::Known(0) => {}
        ResourceAmount::Known(_) => {
            return Err(Error::InvalidInput(
                "request resource estimate contains nonzero compute_slots, but runtime concurrency is governed by coordinator permits"
                    .to_string(),
            ));
        }
        ResourceAmount::Unknown => {
            return Err(Error::InvalidInput(
                "request resource estimate contains unresolved compute_slots, but runtime concurrency is governed by coordinator permits"
                    .to_string(),
            ));
        }
    }
    match backend {
        BackendKind::Cpu => {
            reject_off_domain(requested.unified_bytes, "unified")?;
            reject_off_domain(requested.device_bytes, "device")?;
        }
        BackendKind::Metal => {
            reject_off_domain(requested.host_bytes, "host")?;
            reject_off_domain(requested.device_bytes, "device")?;
        }
        BackendKind::Cuda => {
            reject_off_domain(requested.unified_bytes, "unified")?;
        }
    }
    let requested_memory = match backend {
        BackendKind::Cpu => requested.host_bytes,
        BackendKind::Metal => requested.unified_bytes,
        BackendKind::Cuda => requested.device_bytes,
    };
    let ResourceAmount::Known(memory) = requested_memory else {
        return Err(Error::InvalidInput(
            "request memory estimate is unresolved".to_string(),
        ));
    };
    let kv = known_or_zero(requested.kv_bytes)?;
    let temporary = known_or_zero(requested.temporary_bytes)?;
    let effective_memory = ResourceAmount::Known(
        memory
            .checked_add(kv)
            .and_then(|value| value.checked_add(temporary))
            .ok_or_else(|| Error::Overloaded("request memory estimate overflow".to_string()))?,
    );
    let mut effective = ResourceVector::zero();
    match backend {
        BackendKind::Cpu => effective.host_bytes = effective_memory,
        BackendKind::Metal => effective.unified_bytes = effective_memory,
        BackendKind::Cuda => {
            effective.host_bytes = ResourceAmount::Known(known_or_zero(requested.host_bytes)?);
            effective.device_bytes = effective_memory;
        }
    }
    Ok(effective)
}

fn observed_resources(
    observation: JobResourceObservation,
    backend: BackendKind,
) -> Result<ResourceVector> {
    let mut resources = ResourceVector::zero();
    match backend {
        BackendKind::Cpu => {
            resources.host_bytes = ResourceAmount::Known(
                observation
                    .host_bytes
                    .checked_add(observation.accelerator_bytes)
                    .ok_or_else(|| {
                        Error::InferenceError("observed job memory overflowed".to_string())
                    })?,
            );
        }
        BackendKind::Metal => {
            resources.unified_bytes = ResourceAmount::Known(
                observation
                    .host_bytes
                    .checked_add(observation.accelerator_bytes)
                    .ok_or_else(|| {
                        Error::InferenceError("observed job memory overflowed".to_string())
                    })?,
            );
        }
        BackendKind::Cuda => {
            resources.host_bytes = ResourceAmount::Known(observation.host_bytes);
            resources.device_bytes = ResourceAmount::Known(observation.accelerator_bytes);
        }
    }
    Ok(resources)
}

fn known_or_zero(amount: ResourceAmount) -> Result<u64> {
    match amount {
        ResourceAmount::Known(value) => Ok(value),
        ResourceAmount::Unknown => Err(Error::InvalidInput(
            "request resource estimate contains an unresolved quantity".to_string(),
        )),
    }
}

fn known_memory_bytes(amount: ResourceAmount) -> u64 {
    match amount {
        ResourceAmount::Known(value) => value,
        ResourceAmount::Unknown => 0,
    }
}

// Admission calls the provider while the shared resource-authority ledger is
// locked. Keep fresh and bounded-stale reads to a cache lookup; slow or wedged
// OS/device probes are isolated to the single sampler worker. After hard-stale
// expiry, admission waits once for that worker under a strict bound and fails
// closed if no successful refresh arrives.
const CAPACITY_SAMPLE_FRESH_FOR: Duration = Duration::from_millis(250);
const CAPACITY_SAMPLE_MAX_STALE: Duration = Duration::from_secs(1);
const CAPACITY_SAMPLE_RETRY_AFTER: Duration = Duration::from_millis(250);
// macOS capacity sampling runs two commands with individual 250 ms deadlines.
// Keep admission bounded beyond their combined worst case while CUDA/CPU probes
// remain isolated on the same sampler thread.
const CAPACITY_REFRESH_WAIT: Duration = Duration::from_millis(550);

#[cfg(target_os = "macos")]
const CAPACITY_COMMAND_TIMEOUT: Duration = Duration::from_millis(250);

#[derive(Debug, Clone, Copy)]
struct CachedCapacitySample {
    snapshot: PhysicalCapacitySnapshot,
    sampled_at: Instant,
}

#[derive(Debug)]
struct CapacitySampleState {
    sample: Option<CachedCapacitySample>,
    last_attempt: Option<Instant>,
    refresh_in_flight: bool,
}

#[derive(Debug)]
struct CapacitySampleCache {
    state: Mutex<CapacitySampleState>,
    refreshed: Condvar,
}

#[derive(Debug, Clone, Copy)]
struct CapacityCacheDecision {
    snapshot: Option<PhysicalCapacitySnapshot>,
    request_refresh: bool,
}

impl CapacitySampleCache {
    fn new(initial: Option<PhysicalCapacitySnapshot>, now: Instant) -> Self {
        Self {
            state: Mutex::new(CapacitySampleState {
                sample: initial.map(|snapshot| CachedCapacitySample {
                    snapshot,
                    sampled_at: now,
                }),
                last_attempt: Some(now),
                refresh_in_flight: false,
            }),
            refreshed: Condvar::new(),
        }
    }

    fn decision(&self, now: Instant) -> CapacityCacheDecision {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let sample_age = state
            .sample
            .and_then(|sample| now.checked_duration_since(sample.sampled_at));
        let fresh = sample_age.is_some_and(|age| age <= CAPACITY_SAMPLE_FRESH_FOR);
        let retry_ready = state
            .last_attempt
            .and_then(|last_attempt| now.checked_duration_since(last_attempt))
            .is_none_or(|elapsed| elapsed >= CAPACITY_SAMPLE_RETRY_AFTER);
        let request_refresh = !fresh && !state.refresh_in_flight && retry_ready;
        if request_refresh {
            state.refresh_in_flight = true;
            state.last_attempt = Some(now);
        }
        let snapshot = sample_age
            .filter(|age| *age <= CAPACITY_SAMPLE_MAX_STALE)
            .and_then(|_| state.sample.map(|sample| sample.snapshot));
        CapacityCacheDecision {
            snapshot,
            request_refresh,
        }
    }

    fn finish_refresh(&self, snapshot: Option<PhysicalCapacitySnapshot>, now: Instant) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(snapshot) =
            snapshot.filter(|_| state.sample.is_none_or(|current| now >= current.sampled_at))
        {
            state.sample = Some(CachedCapacitySample {
                snapshot,
                sampled_at: now,
            });
        }
        state.refresh_in_flight = false;
        drop(state);
        self.refreshed.notify_all();
    }

    fn publish_sample(&self, snapshot: PhysicalCapacitySnapshot, sampled_at: Instant) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let should_publish = state
            .sample
            .is_none_or(|current| sampled_at >= current.sampled_at);
        if should_publish {
            state.sample = Some(CachedCapacitySample {
                snapshot,
                sampled_at,
            });
        }
        drop(state);
        self.refreshed.notify_all();
    }

    /// Wait for an already-isolated refresh only when hard-stale expiry left no
    /// usable snapshot. The caller remains fail-closed if the probe fails,
    /// disconnects, or does not finish within the bounded wait.
    fn wait_for_refresh(&self, timeout: Duration) -> Option<PhysicalCapacitySnapshot> {
        let deadline = Instant::now().checked_add(timeout)?;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        loop {
            let now = Instant::now();
            let snapshot = state
                .sample
                .filter(|sample| {
                    now.checked_duration_since(sample.sampled_at)
                        .is_some_and(|age| age <= CAPACITY_SAMPLE_MAX_STALE)
                })
                .map(|sample| sample.snapshot);
            if snapshot.is_some() || !state.refresh_in_flight {
                return snapshot;
            }

            let remaining = deadline.saturating_duration_since(now);
            if remaining.is_zero() {
                return None;
            }
            let (next_state, _wait) = self
                .refreshed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|poison| poison.into_inner());
            state = next_state;
        }
    }
}

fn guarded_capacity_sample<F>(sample: F) -> Option<PhysicalCapacitySnapshot>
where
    F: FnOnce() -> Option<PhysicalCapacitySnapshot>,
{
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(sample))
        .ok()
        .flatten()
}

#[derive(Debug, Clone)]
struct DeviceCapacityProbe {
    backend: BackendKind,
    device: Option<DeviceProfile>,
    configured_cap: Option<u64>,
    configured_host_cap: Option<u64>,
    test_capacity: Option<u64>,
    /// How host memory gates Metal loads and requests (`IZWI_METAL_LOAD_ADMISSION`).
    metal_load_admission: MetalLoadAdmission,
    /// A fixed host-available sample for tests (Metal advisory warnings).
    test_host_available: Option<u64>,
}

impl DeviceCapacityProbe {
    /// Without an explicit budget the CPU advisory ledger admitted against
    /// u64::MAX, so no reservation could ever fail and an oversized load or
    /// request surfaced as swap or the OOM killer. Bound it by physical memory
    /// (MemTotal or the cgroup limit on Linux, hw.memsize on macOS,
    /// GlobalMemoryStatusEx on Windows) with the Metal default's fraction; an
    /// operator budget wins unchanged.
    ///
    /// A Metal probe on a fixed test capacity takes its default the same
    /// way. Its real default comes from the GPU's working set, and the CPU
    /// and Metal share one ledger bounded by the smaller budget: read from
    /// the machine, that budget made every CPU runtime test in the process
    /// depend on the GPU of the host running it once a Metal test started
    /// (two 2 GiB audio workspaces no longer fit on a 7 GB CI Mac).
    fn derive_default_budget_from_observed_capacity(&mut self) {
        let derives = match self.backend {
            BackendKind::Cpu => true,
            BackendKind::Metal => self.test_capacity.is_some(),
            BackendKind::Cuda => false,
        };
        if derives && self.configured_cap.is_none() {
            self.configured_cap = self
                .observed_capacity()
                .map(|(total, _, _)| metal_default_budget_from_working_set(total));
        }
    }

    fn apply_cap(&self, total: u64, available: u64) -> (u64, u64) {
        match self.backend {
            BackendKind::Cpu => Self::apply_host_budget(self.configured_cap, total, available),
            BackendKind::Metal | BackendKind::Cuda => {
                Self::apply_optional_cap(self.configured_cap, total, available)
            }
        }
    }

    fn apply_host_cap(&self, total: u64, available: u64) -> (u64, u64) {
        Self::apply_host_budget(self.configured_host_cap, total, available)
    }

    /// A device budget shrinks by what is already in use on the device.
    fn apply_optional_cap(cap: Option<u64>, total: u64, available: u64) -> (u64, u64) {
        match cap {
            Some(cap) => {
                let effective_total = total.min(cap);
                let used = total.saturating_sub(available.min(total));
                (effective_total, effective_total.saturating_sub(used))
            }
            None => (total, available),
        }
    }

    /// Host memory samples are system-wide: memory other processes use is not
    /// charged to this process's budget, or any busy host would leave a small
    /// budget with nothing (a 2 GiB budget on a 16 GiB host with 12 GiB in use
    /// elsewhere reported 0 bytes available). The budget bounds this process
    /// through the ledger, which charges every reservation against it; the
    /// live figure is the memory the OS has available, at most the budget.
    fn apply_host_budget(cap: Option<u64>, total: u64, available: u64) -> (u64, u64) {
        match cap {
            Some(cap) => {
                let effective_total = total.min(cap);
                (effective_total, available.min(effective_total))
            }
            None => (total, available),
        }
    }

    fn vector(&self, amount: ResourceAmount) -> ResourceVector {
        let mut vector = ResourceVector::zero();
        match self.backend {
            BackendKind::Cpu => vector.host_bytes = amount,
            BackendKind::Metal => vector.unified_bytes = amount,
            BackendKind::Cuda => vector.device_bytes = amount,
        }
        vector
    }

    fn unavailable_snapshot(&self) -> PhysicalCapacitySnapshot {
        let mut snapshot = PhysicalCapacitySnapshot {
            capacity: self.vector(ResourceAmount::Unknown),
            available: self.vector(ResourceAmount::Unknown),
            source: CapacitySource::Unavailable,
        };
        if self.backend == BackendKind::Cuda {
            snapshot.capacity.host_bytes = ResourceAmount::Unknown;
            snapshot.available.host_bytes = ResourceAmount::Unknown;
        }
        snapshot
    }

    fn observed_capacity(&self) -> Option<(u64, u64, CapacitySource)> {
        if let Some(capacity) = self.test_capacity {
            return Some((capacity, capacity, CapacitySource::Test));
        }
        let device = self.device.as_ref()?;
        match self.backend {
            BackendKind::Cpu => host_memory_snapshot()
                .map(|(total, available)| (total, available, CapacitySource::OperatingSystem)),
            BackendKind::Metal => metal_memory_snapshot(
                device,
                self.metal_load_admission == MetalLoadAdmission::Strict,
            ),
            BackendKind::Cuda => cuda_memory_snapshot(device),
        }
    }

    fn sample(&self) -> Option<PhysicalCapacitySnapshot> {
        let (total, available, source) = self.observed_capacity()?;
        let (capacity, available) = self.apply_cap(total, available);
        let mut capacity_vector = self.vector(ResourceAmount::Known(capacity));
        let mut available_vector = self.vector(ResourceAmount::Known(available));
        if self.backend == BackendKind::Cuda {
            let (host_total, host_available) = match self.test_capacity {
                Some(capacity) => (capacity, capacity),
                None => host_memory_snapshot()?,
            };
            let (host_total, host_available) = self.apply_host_cap(host_total, host_available);
            capacity_vector.host_bytes = ResourceAmount::Known(host_total);
            available_vector.host_bytes = ResourceAmount::Known(host_available);
        }
        Some(PhysicalCapacitySnapshot {
            capacity: capacity_vector,
            available: available_vector,
            source,
        })
    }
}

#[derive(Debug)]
struct DeviceCapacityProvider {
    probe: DeviceCapacityProbe,
    cache: Arc<CapacitySampleCache>,
    refresh: Option<std::sync::mpsc::SyncSender<()>>,
}

impl DeviceCapacityProvider {
    fn new(backend: BackendKind, device: DeviceProfile) -> Result<Self> {
        let env_name = match backend {
            BackendKind::Cpu => "IZWI_CPU_MEMORY_BUDGET_BYTES",
            BackendKind::Metal => "IZWI_METAL_MEMORY_BUDGET_BYTES",
            BackendKind::Cuda => "IZWI_CUDA_MEMORY_BUDGET_BYTES",
        };
        let configured_cap = match std::env::var(env_name) {
            Ok(raw) => Some(
                raw.parse::<u64>()
                    .ok()
                    .filter(|value| *value > 0)
                    .ok_or_else(|| {
                        Error::ConfigError(format!("{env_name} must be a positive integer"))
                    })?,
            ),
            Err(std::env::VarError::NotPresent) => None,
            Err(err) => {
                return Err(Error::ConfigError(format!(
                    "failed to read {env_name}: {err}"
                )))
            }
        };
        // Without an explicit budget the Metal advisory ledger used to admit
        // against u64::MAX, so a model too large for the device surfaced only
        // as a command-buffer OOM at the load fence (which poisons the
        // resource authority). Fall back to a hardware-aware budget derived
        // from the probed working set; an explicit operator budget always
        // wins unchanged.
        // A test build samples a fixed capacity, not the machine; its Metal
        // default is derived from that capacity once the probe exists.
        let test_capacity = cfg!(test).then_some(1024 * 1024 * 1024 * 1024);
        let configured_cap = configured_cap.or_else(|| {
            (backend == BackendKind::Metal && test_capacity.is_none())
                .then(|| derive_default_metal_budget(&device))
                .flatten()
        });
        let configured_host_cap = if backend == BackendKind::Cuda {
            match std::env::var("IZWI_CUDA_HOST_MEMORY_BUDGET_BYTES") {
                Ok(raw) => Some(
                    raw.parse::<u64>()
                        .ok()
                        .filter(|value| *value > 0)
                        .ok_or_else(|| {
                            Error::ConfigError(
                                "IZWI_CUDA_HOST_MEMORY_BUDGET_BYTES must be a positive integer"
                                    .into(),
                            )
                        })?,
                ),
                Err(std::env::VarError::NotPresent) => None,
                Err(err) => {
                    return Err(Error::ConfigError(format!(
                        "failed to read IZWI_CUDA_HOST_MEMORY_BUDGET_BYTES: {err}"
                    )))
                }
            }
        } else {
            None
        };
        let metal_load_admission = if backend == BackendKind::Metal {
            MetalLoadAdmission::from_env()?
        } else {
            MetalLoadAdmission::default()
        };
        let mut probe = DeviceCapacityProbe {
            backend,
            device: Some(device),
            configured_cap,
            configured_host_cap,
            test_capacity,
            metal_load_admission,
            test_host_available: None,
        };
        probe.derive_default_budget_from_observed_capacity();
        Self::from_probe(probe)
    }

    #[cfg(test)]
    fn for_tests(backend: BackendKind) -> Self {
        let probe = DeviceCapacityProbe {
            backend,
            device: None,
            configured_cap: None,
            configured_host_cap: None,
            test_capacity: Some(64 * 1024 * 1024 * 1024),
            metal_load_admission: MetalLoadAdmission::default(),
            test_host_available: None,
        };
        Self::from_probe(probe).expect("fixed test capacity must initialize")
    }

    fn from_probe(probe: DeviceCapacityProbe) -> Result<Self> {
        let now = Instant::now();
        let initial = probe.sample().ok_or_else(|| {
            Error::ConfigError(format!(
                "failed to query physical capacity for {:?} inference device",
                probe.backend
            ))
        })?;
        let cache = Arc::new(CapacitySampleCache::new(Some(initial), now));
        if probe.test_capacity.is_some() {
            return Ok(Self {
                probe,
                cache,
                refresh: None,
            });
        }
        let (refresh, requests) = std::sync::mpsc::sync_channel(1);
        let refresh_probe = probe.clone();
        let refresh_cache = cache.clone();
        std::thread::Builder::new()
            .name(format!("izwi-capacity-{:?}", probe.backend).to_lowercase())
            .spawn(move || {
                while requests.recv().is_ok() {
                    let sampled_at = Instant::now();
                    let sample = guarded_capacity_sample(|| refresh_probe.sample());
                    refresh_cache.finish_refresh(sample, sampled_at);
                }
            })
            .map_err(|err| {
                Error::ConfigError(format!(
                    "failed to start physical-capacity sampler for {:?}: {err}",
                    probe.backend
                ))
            })?;
        Ok(Self {
            probe,
            cache,
            refresh: Some(refresh),
        })
    }
}

impl PhysicalCapacityProvider for DeviceCapacityProvider {
    fn snapshot(&self) -> PhysicalCapacitySnapshot {
        if self.probe.test_capacity.is_some() {
            return self
                .probe
                .sample()
                .unwrap_or_else(|| self.probe.unavailable_snapshot());
        }
        let decision = self.cache.decision(Instant::now());
        if decision.request_refresh {
            match self.refresh.as_ref().map(|refresh| refresh.try_send(())) {
                Some(Ok(())) => {}
                Some(Err(std::sync::mpsc::TrySendError::Full(()))) => {}
                Some(Err(std::sync::mpsc::TrySendError::Disconnected(()))) | None => {
                    self.cache.finish_refresh(None, Instant::now());
                }
            }
        }
        decision
            .snapshot
            .or_else(|| self.cache.wait_for_refresh(CAPACITY_REFRESH_WAIT))
            .unwrap_or_else(|| self.probe.unavailable_snapshot())
    }

    fn configured_budget(&self) -> Option<ResourceVector> {
        self.probe
            .configured_cap
            .map(|capacity| self.probe.vector(ResourceAmount::Known(capacity)))
    }

    fn refresh_after_release(&self) -> PhysicalCapacitySnapshot {
        let sampled_at = Instant::now();
        let snapshot = guarded_capacity_sample(|| self.probe.sample())
            .unwrap_or_else(|| self.probe.unavailable_snapshot());
        self.cache.publish_sample(snapshot, sampled_at);
        snapshot
    }

    fn observed_device_usage_bytes(&self) -> Option<u64> {
        if self.probe.test_capacity.is_some() {
            return None;
        }
        let device = self.probe.device.as_ref()?;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match self.probe.backend {
            BackendKind::Cpu => None,
            BackendKind::Metal => metal_allocated_bytes(device),
            BackendKind::Cuda => cuda_memory_snapshot(device)
                .map(|(total, available, _)| total.saturating_sub(available)),
        }))
        .ok()
        .flatten()
    }

    fn metal_load_admission(&self) -> Option<MetalLoadAdmission> {
        (self.probe.backend == BackendKind::Metal).then_some(self.probe.metal_load_admission)
    }

    fn advisory_host_available_bytes(&self) -> Option<u64> {
        if self.probe.backend != BackendKind::Metal
            || self.probe.metal_load_admission == MetalLoadAdmission::Strict
        {
            return None;
        }
        if let Some(available) = self.probe.test_host_available {
            return Some(available);
        }
        if self.probe.test_capacity.is_some() {
            return None;
        }
        std::panic::catch_unwind(host_memory_snapshot)
            .ok()
            .flatten()
            .map(|(_, available)| available)
    }
}

/// Total and available system memory in bytes, as the operating system
/// reports it (cgroup-limited on Linux; the kernel's memory-pressure level on
/// macOS; GlobalMemoryStatusEx on Windows). On macOS this runs `sysctl`, so
/// call it off async threads and not on hot paths.
pub fn system_memory_snapshot() -> Option<(u64, u64)> {
    host_memory_snapshot()
}

fn host_memory_snapshot() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
        let value = |name: &str| {
            contents.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key == name).then(|| {
                    value
                        .split_whitespace()
                        .next()
                        .and_then(|raw| raw.parse::<u64>().ok())
                        .map(|kb| kb.saturating_mul(1024))
                })?
            })
        };
        let mut total = value("MemTotal")?;
        let mut available = value("MemAvailable")?;
        if let (Ok(max), Ok(current)) = (
            std::fs::read_to_string("/sys/fs/cgroup/memory.max"),
            std::fs::read_to_string("/sys/fs/cgroup/memory.current"),
        ) {
            if let (Ok(max), Ok(current)) =
                (max.trim().parse::<u64>(), current.trim().parse::<u64>())
            {
                total = total.min(max);
                available = available.min(max.saturating_sub(current));
            }
        }
        return Some((total, available));
    }
    #[cfg(target_os = "macos")]
    {
        let output = command_stdout_with_timeout(
            "/usr/sbin/sysctl",
            &["-n", "hw.memsize", "kern.memorystatus_level"],
            CAPACITY_COMMAND_TIMEOUT,
        )?;
        return parse_macos_sysctl_memory(std::str::from_utf8(&output).ok()?);
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: `status` is a writable MEMORYSTATUSEX whose dwLength is set,
        // as the call requires.
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return None;
        }
        // ullAvailPhys counts free and standby pages, like MemAvailable.
        return Some((status.ullTotalPhys, status.ullAvailPhys));
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(target_os = "macos")]
fn command_stdout_with_timeout(program: &str, args: &[&str], timeout: Duration) -> Option<Vec<u8>> {
    let mut child = std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now().checked_add(timeout)?;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut output = Vec::new();
                let mut stdout = child.stdout.take()?;
                std::io::Read::read_to_end(&mut stdout, &mut output).ok()?;
                return Some(output);
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(None) | Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Total memory and what the kernel reports available, from
/// `sysctl -n hw.memsize kern.memorystatus_level`. The memory-status level is
/// the percentage of memory the kernel counts available before it comes under
/// pressure (what `memory_pressure` prints as the free percentage): free,
/// reclaimable and compressible pages alike. The free, inactive and
/// speculative page counts `vm_stat` prints leave out compressible memory and
/// read low on any busy Mac, which refused loads the kernel would have made
/// room for.
#[cfg(any(target_os = "macos", test))]
fn parse_macos_sysctl_memory(contents: &str) -> Option<(u64, u64)> {
    let mut lines = contents.lines().map(str::trim);
    let total = lines.next()?.parse::<u64>().ok()?;
    let level = lines.next()?.parse::<u64>().ok()?.min(100);
    Some((total, total / 100 * level))
}

/// Physical memory (`hw.memsize`), read once: it does not change while the
/// process runs.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn host_total_memory() -> Option<u64> {
    static TOTAL: OnceLock<Option<u64>> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        let output = command_stdout_with_timeout(
            "/usr/sbin/sysctl",
            &["-n", "hw.memsize"],
            CAPACITY_COMMAND_TIMEOUT,
        )?;
        std::str::from_utf8(&output)
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    })
}

#[cfg(all(feature = "metal", not(target_os = "macos")))]
fn host_total_memory() -> Option<u64> {
    host_memory_snapshot().map(|(total, _)| total)
}

/// The Metal working set (`recommendedMaxWorkingSetSize`, at most physical
/// memory) and what this process can still allocate in it. With
/// `bound_by_host` (`IZWI_METAL_LOAD_ADMISSION=strict`) the host's available
/// memory bounds that too; otherwise host memory is advisory
/// ([`MetalLoadAdmission`]).
#[cfg(feature = "metal")]
fn metal_memory_snapshot(
    device: &DeviceProfile,
    bound_by_host: bool,
) -> Option<(u64, u64, CapacitySource)> {
    let metal = device.device.as_metal_device().ok()?.metal_device();
    let metal_total = u64::try_from(metal.recommended_max_working_set_size()).ok()?;
    let metal_allocated = u64::try_from(metal.current_allocated_size()).ok()?;
    let (host_total, host_available) = if bound_by_host {
        let (total, available) = host_memory_snapshot()?;
        (total, Some(available))
    } else {
        (host_total_memory()?, None)
    };
    let (total, available) =
        combine_metal_memory_snapshot(metal_total, metal_allocated, host_total, host_available);
    Some((total, available, CapacitySource::MetalWorkingSet))
}

#[cfg(not(feature = "metal"))]
fn metal_memory_snapshot(
    _device: &DeviceProfile,
    _bound_by_host: bool,
) -> Option<(u64, u64, CapacitySource)> {
    None
}

/// Metal buffers this process holds (`currentAllocatedSize`), Candle's pooled
/// released buffers included until the device next synchronizes.
#[cfg(feature = "metal")]
fn metal_allocated_bytes(device: &DeviceProfile) -> Option<u64> {
    let metal = device.device.as_metal_device().ok()?.metal_device();
    u64::try_from(metal.current_allocated_size()).ok()
}

#[cfg(not(feature = "metal"))]
fn metal_allocated_bytes(_device: &DeviceProfile) -> Option<u64> {
    None
}

/// Default Metal advisory-ledger budget as a fraction of the probed working
/// set when `IZWI_METAL_MEMORY_BUDGET_BYTES` is unset, and the CPU budget as
/// the same fraction of physical memory when `IZWI_CPU_MEMORY_BUDGET_BYTES` is
/// unset. The remaining fraction absorbs command buffers, staging copies, and
/// allocator metadata that no per-model static estimate tracks.
const METAL_DEFAULT_BUDGET_NUMERATOR: u64 = 9;
const METAL_DEFAULT_BUDGET_DENOMINATOR: u64 = 10;

fn metal_default_budget_from_working_set(recommended_max_working_set: u64) -> u64 {
    recommended_max_working_set
        .checked_div(METAL_DEFAULT_BUDGET_DENOMINATOR)
        .unwrap_or(0)
        .saturating_mul(METAL_DEFAULT_BUDGET_NUMERATOR)
}

#[cfg(feature = "metal")]
fn derive_default_metal_budget(device: &DeviceProfile) -> Option<u64> {
    let metal = device.device.as_metal_device().ok()?.metal_device();
    let working_set = u64::try_from(metal.recommended_max_working_set_size()).ok()?;
    Some(metal_default_budget_from_working_set(working_set))
}

#[cfg(not(feature = "metal"))]
fn derive_default_metal_budget(_device: &DeviceProfile) -> Option<u64> {
    None
}

// Pure arithmetic, tested on every backend; only the Metal probe calls it.
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
fn combine_metal_memory_snapshot(
    metal_total: u64,
    metal_allocated: u64,
    host_total: u64,
    host_available: Option<u64>,
) -> (u64, u64) {
    let total = metal_total.min(host_total);
    let metal_available = metal_total.saturating_sub(metal_allocated);
    let available = metal_available
        .min(host_available.unwrap_or(u64::MAX))
        .min(total);
    (total, available)
}

#[cfg(feature = "cuda")]
fn cuda_memory_snapshot(device: &DeviceProfile) -> Option<(u64, u64, CapacitySource)> {
    use candle_core::cuda_backend::cudarc::driver::result;

    let stream = device.device.as_cuda_device().ok()?.cuda_stream();
    let context = stream.context();
    // Query the driver directly. cudarc's `CudaContext::mem_get_info` binds
    // through `bind_to_thread`, which first returns (and clears) any error a
    // `Drop` elsewhere latched on the context: the sample failed, admission
    // saw Unknown capacity, and the work that caused the error never saw it.
    // SAFETY: `context` keeps the CUDA context alive across both calls, and
    // making it current only changes this sampler thread's binding.
    let sample =
        unsafe { result::ctx::set_current(context.cu_ctx()) }.and_then(|()| result::mem_get_info());
    match sample {
        // The memory pool keeps freed memory across synchronizations; what it
        // holds unused is free for the next allocation.
        Ok((available, total)) => Some((
            u64::try_from(total).ok()?,
            u64::try_from(available).ok()?.saturating_add(
                crate::backends::device::cuda_pool_idle_bytes(context.cu_device()).unwrap_or(0),
            ),
            CapacitySource::CudaDriver,
        )),
        Err(error) => {
            tracing::warn!(%error, "CUDA physical-capacity probe failed");
            None
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn cuda_memory_snapshot(_device: &DeviceProfile) -> Option<(u64, u64, CapacitySource)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::ResourceVector;
    use crate::model::ModelVariant;
    use crate::runtime::adapters::{CapabilityKind, LoadedModelBundle, RuntimeAdapterRegistry};

    /// A `Drop` elsewhere (a cross-thread free, a wait on a destroyed graph's
    /// event) can latch an error on the shared CUDA context. The capacity
    /// probe must still sample, and leave the error for the work that owns
    /// it, instead of failing admission with Unknown capacity.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_capacity_probe_ignores_errors_latched_by_other_work() {
        use candle_core::cuda_backend::cudarc::driver::{sys, DriverError};

        if crate::kernels::cuda::cuda_test_device().is_none() {
            return;
        }
        let profile = crate::backends::DeviceSelector::detect_for_preference(
            crate::backends::BackendPreference::Cuda,
        )
        .expect("cuda profile");
        let context = profile
            .device
            .as_cuda_device()
            .unwrap()
            .cuda_stream()
            .context()
            .clone();
        context.record_err::<()>(Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE)));
        let (total, available, source) =
            cuda_memory_snapshot(&profile).expect("a latched error must not fail the probe");
        assert!(total > 0 && available <= total, "{available} of {total}");
        assert_eq!(source, CapacitySource::CudaDriver);
        assert!(
            context.check_err().is_err(),
            "the probe must leave the latched error for the work that owns it"
        );
    }

    #[derive(Debug)]
    struct MutableCapacityProvider {
        capacity: ResourceVector,
        available: Mutex<ResourceVector>,
        configured_budget: Option<ResourceVector>,
    }

    impl MutableCapacityProvider {
        fn new(capacity: ResourceVector) -> Self {
            Self {
                capacity,
                available: Mutex::new(capacity),
                configured_budget: None,
            }
        }

        fn with_configured_budget(mut self, configured_budget: ResourceVector) -> Self {
            self.configured_budget = Some(configured_budget);
            self
        }

        fn set_available(&self, available: ResourceVector) {
            *self
                .available
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = available;
        }
    }

    impl PhysicalCapacityProvider for MutableCapacityProvider {
        fn snapshot(&self) -> PhysicalCapacitySnapshot {
            PhysicalCapacitySnapshot {
                capacity: self.capacity,
                available: *self
                    .available
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner()),
                source: CapacitySource::Test,
            }
        }

        fn configured_budget(&self) -> Option<ResourceVector> {
            self.configured_budget
        }
    }

    fn resources_for_location(location: DeviceLocation, bytes: u64) -> ResourceVector {
        let mut resources = ResourceVector::zero();
        match location {
            DeviceLocation::Cpu => resources.host_bytes = ResourceAmount::Known(bytes),
            DeviceLocation::Metal { .. } => resources.unified_bytes = ResourceAmount::Known(bytes),
            DeviceLocation::Cuda { .. } => resources.device_bytes = ResourceAmount::Known(bytes),
        }
        resources
    }

    fn provider_for_location(location: DeviceLocation, bytes: u64) -> Arc<MutableCapacityProvider> {
        Arc::new(MutableCapacityProvider::new(resources_for_location(
            location, bytes,
        )))
    }

    fn authority_resources_for_location(location: DeviceLocation, bytes: u64) -> ResourceVector {
        match location {
            DeviceLocation::Cpu | DeviceLocation::Metal { .. } => {
                shared_host_unified_vector(ResourceAmount::Known(bytes))
            }
            DeviceLocation::Cuda { .. } => resources_for_location(location, bytes),
        }
    }

    fn cuda_resources(host_bytes: u64, device_bytes: u64) -> ResourceVector {
        ResourceVector {
            host_bytes: ResourceAmount::Known(host_bytes),
            device_bytes: ResourceAmount::Known(device_bytes),
            ..ResourceVector::zero()
        }
    }

    fn cuda_provider(host_bytes: u64, device_bytes: u64) -> Arc<MutableCapacityProvider> {
        Arc::new(MutableCapacityProvider::new(cuda_resources(
            host_bytes,
            device_bytes,
        )))
    }

    #[test]
    fn fixed_cuda_capacity_populates_both_physical_memory_domains() {
        let provider = DeviceCapacityProvider::for_tests(BackendKind::Cuda);
        let snapshot = provider.snapshot();
        let fixed = ResourceAmount::Known(64 * 1024 * 1024 * 1024);

        assert_eq!(snapshot.source, CapacitySource::Test);
        assert_eq!(snapshot.capacity.host_bytes, fixed);
        assert_eq!(snapshot.capacity.device_bytes, fixed);
        assert_eq!(snapshot.available.host_bytes, fixed);
        assert_eq!(snapshot.available.device_bytes, fixed);
        assert_eq!(snapshot.capacity.unified_bytes, ResourceAmount::Known(0));
        assert_eq!(snapshot.available.unified_bytes, ResourceAmount::Known(0));
    }

    fn host_capacity_snapshot(bytes: u64) -> PhysicalCapacitySnapshot {
        PhysicalCapacitySnapshot {
            capacity: resources_for_location(DeviceLocation::Cpu, bytes),
            available: resources_for_location(DeviceLocation::Cpu, bytes),
            source: CapacitySource::Test,
        }
    }

    #[test]
    fn device_identity_validation_rejects_backend_kind_or_location_mismatch() {
        for (backend, kind, location) in [
            (BackendKind::Cpu, DeviceKind::Cpu, DeviceLocation::Cpu),
            (
                BackendKind::Metal,
                DeviceKind::Metal,
                DeviceLocation::Metal { gpu_id: 3 },
            ),
            (
                BackendKind::Cuda,
                DeviceKind::Cuda,
                DeviceLocation::Cuda { gpu_id: 5 },
            ),
        ] {
            validate_device_identity_parts(backend, kind, location)
                .expect("consistent device identity must be accepted");
        }

        for (backend, kind, location) in [
            (
                BackendKind::Cpu,
                DeviceKind::Metal,
                DeviceLocation::Metal { gpu_id: 0 },
            ),
            (
                BackendKind::Metal,
                DeviceKind::Cpu,
                DeviceLocation::Metal { gpu_id: 0 },
            ),
            (
                BackendKind::Cuda,
                DeviceKind::Cuda,
                DeviceLocation::Metal { gpu_id: 0 },
            ),
        ] {
            assert!(matches!(
                validate_device_identity_parts(backend, kind, location),
                Err(Error::ConfigError(message))
                    if message.contains("inconsistent inference device identity")
            ));
        }
    }

    #[test]
    fn cpu_resource_estimates_reject_accelerator_memory_domains() {
        let mut resources = ResourceVector::zero();
        resources.host_bytes = ResourceAmount::Known(1);
        resources.device_bytes = ResourceAmount::Known(1);
        assert!(matches!(
            effective_resources(resources, BackendKind::Cpu),
            Err(Error::InvalidInput(message)) if message.contains("nonzero device")
        ));
    }

    #[test]
    fn metal_resource_estimates_reject_separate_host_memory_domains() {
        let mut resources = ResourceVector::zero();
        resources.unified_bytes = ResourceAmount::Known(1);
        resources.host_bytes = ResourceAmount::Known(1);
        assert!(matches!(
            effective_resources(resources, BackendKind::Metal),
            Err(Error::InvalidInput(message)) if message.contains("nonzero host")
        ));
    }

    #[test]
    fn cuda_resource_estimates_reject_unified_memory_domains() {
        let mut resources = ResourceVector::zero();
        resources.device_bytes = ResourceAmount::Known(1);
        resources.unified_bytes = ResourceAmount::Known(1);
        assert!(matches!(
            effective_resources(resources, BackendKind::Cuda),
            Err(Error::InvalidInput(message)) if message.contains("nonzero unified")
        ));
    }

    #[test]
    fn resource_estimates_reject_unaccounted_compute_slots() {
        for compute_slots in [ResourceAmount::Known(1), ResourceAmount::Unknown] {
            let mut resources = ResourceVector::zero();
            resources.host_bytes = ResourceAmount::Known(1);
            resources.compute_slots = compute_slots;
            assert!(matches!(
                effective_resources(resources, BackendKind::Cpu),
                Err(Error::InvalidInput(message)) if message.contains("compute_slots")
            ));
        }
    }

    #[test]
    fn shared_authority_applies_backend_capacity_policy() {
        for (index, location) in [
            DeviceLocation::Cpu,
            DeviceLocation::Metal { gpu_id: 7 },
            DeviceLocation::Cuda { gpu_id: 7 },
        ]
        .into_iter()
        .enumerate()
        {
            let registry = ResourceAuthorityRegistry::default();
            let first = registry
                .authority_for(location, provider_for_location(location, 100))
                .unwrap();
            let second = registry
                .authority_for(location, provider_for_location(location, 200))
                .unwrap();

            assert!(Arc::ptr_eq(&first, &second));
            let _held = first
                .reserve(
                    ReservationOwner::new(
                        ReservationClass::Request,
                        format!("shared-device-first-{index}"),
                    ),
                    resources_for_location(location, 60),
                )
                .unwrap();
            let second_reservation = second.reserve(
                ReservationOwner::new(
                    ReservationClass::Request,
                    format!("shared-device-second-{index}"),
                ),
                resources_for_location(location, 50),
            );
            match location {
                DeviceLocation::Cpu | DeviceLocation::Metal { .. } => {
                    let _second = second_reservation
                        .expect("shared host/unified physical capacity is advisory");
                    assert_eq!(
                        second.snapshot().reserved,
                        authority_resources_for_location(location, 110)
                    );
                }
                DeviceLocation::Cuda { .. } => {
                    assert!(matches!(second_reservation, Err(Error::Overloaded(_))));
                    assert_eq!(
                        second.snapshot().reserved,
                        authority_resources_for_location(location, 60)
                    );
                }
            }
            assert_eq!(
                second.snapshot().physical.capacity,
                authority_resources_for_location(location, 100),
                "the first provider remains authoritative for a shared identity"
            );
        }
    }

    #[test]
    fn cpu_and_metal_locations_share_one_host_unified_authority() {
        let registry = ResourceAuthorityRegistry::default();
        let cpu = registry
            .authority_for(
                DeviceLocation::Cpu,
                provider_for_location(DeviceLocation::Cpu, 100),
            )
            .unwrap();
        let metal = registry
            .authority_for(
                DeviceLocation::Metal { gpu_id: 0 },
                provider_for_location(DeviceLocation::Metal { gpu_id: 0 }, 80),
            )
            .unwrap();
        let other_metal = registry
            .authority_for(
                DeviceLocation::Metal { gpu_id: 1 },
                provider_for_location(DeviceLocation::Metal { gpu_id: 1 }, 90),
            )
            .unwrap();

        assert!(Arc::ptr_eq(&cpu, &metal));
        assert!(Arc::ptr_eq(&cpu, &other_metal));
        assert_eq!(
            cpu.snapshot().physical.capacity,
            shared_host_unified_vector(ResourceAmount::Known(80)),
            "the most conservative live provider controls the shared pool"
        );
        let _cpu_lease = cpu
            .reserve(
                ReservationOwner::new(ReservationClass::Request, "shared-cpu"),
                resources_for_location(DeviceLocation::Cpu, 60),
            )
            .unwrap();
        let _metal_lease = metal
            .reserve(
                ReservationOwner::new(ReservationClass::Request, "shared-metal"),
                resources_for_location(DeviceLocation::Metal { gpu_id: 0 }, 30),
            )
            .expect("shared host/unified physical capacity is advisory");
        assert_eq!(
            metal.snapshot().reserved,
            shared_host_unified_vector(ResourceAmount::Known(90))
        );
    }

    #[test]
    fn shared_cpu_and_metal_claims_jointly_observe_the_smallest_explicit_budget() {
        let registry = ResourceAuthorityRegistry::default();
        let cpu_provider = Arc::new(
            MutableCapacityProvider::new(resources_for_location(DeviceLocation::Cpu, 1_000))
                .with_configured_budget(resources_for_location(DeviceLocation::Cpu, 100)),
        );
        let metal_location = DeviceLocation::Metal { gpu_id: 0 };
        let metal_provider = Arc::new(
            MutableCapacityProvider::new(resources_for_location(metal_location, 1_000))
                .with_configured_budget(resources_for_location(metal_location, 80)),
        );
        let cpu = registry
            .authority_for(DeviceLocation::Cpu, cpu_provider)
            .unwrap();
        let metal = registry
            .authority_for(metal_location, metal_provider)
            .unwrap();
        assert!(Arc::ptr_eq(&cpu, &metal));

        let _cpu = cpu
            .reserve(
                ReservationOwner::new(ReservationClass::Model, "budgeted-cpu"),
                resources_for_location(DeviceLocation::Cpu, 60),
            )
            .unwrap();
        assert!(matches!(
            metal.reserve(
                ReservationOwner::new(ReservationClass::Request, "over-shared-budget"),
                resources_for_location(metal_location, 21),
            ),
            Err(Error::Overloaded(_))
        ));
        let _metal = metal
            .reserve(
                ReservationOwner::new(ReservationClass::Request, "within-shared-budget"),
                resources_for_location(metal_location, 20),
            )
            .unwrap();
        assert_eq!(
            metal.snapshot().reserved,
            shared_host_unified_vector(ResourceAmount::Known(80))
        );
    }

    #[test]
    fn shared_authority_telemetry_projects_usage_into_each_backend_domain() {
        let registry = ResourceAuthorityRegistry::default();
        let authority = registry
            .authority_for(
                DeviceLocation::Cpu,
                provider_for_location(DeviceLocation::Cpu, 100),
            )
            .unwrap();
        registry
            .authority_for(
                DeviceLocation::Metal { gpu_id: 0 },
                provider_for_location(DeviceLocation::Metal { gpu_id: 0 }, 100),
            )
            .unwrap();
        let cpu = InferenceCoordinator::with_resource_authority(
            BackendKind::Cpu,
            1,
            1,
            authority.clone(),
        );
        let metal = InferenceCoordinator::with_resource_authority(
            BackendKind::Metal,
            1,
            1,
            authority.clone(),
        );
        let _lease = authority
            .reserve(
                ReservationOwner::new(ReservationClass::Request, "telemetry-alias"),
                resources_for_location(DeviceLocation::Cpu, 40),
            )
            .unwrap();

        let cpu_snapshot = cpu.snapshot();
        assert_eq!(cpu_snapshot.reserved_host_memory_bytes, 40);
        assert_eq!(cpu_snapshot.reserved_unified_memory_bytes, 0);
        let metal_snapshot = metal.snapshot();
        assert_eq!(metal_snapshot.reserved_host_memory_bytes, 0);
        assert_eq!(metal_snapshot.reserved_unified_memory_bytes, 40);
    }

    #[test]
    fn cuda_and_shared_host_unified_locations_remain_exclusive() {
        for shared_location in [DeviceLocation::Cpu, DeviceLocation::Metal { gpu_id: 0 }] {
            for (first_location, second_location) in [
                (shared_location, DeviceLocation::Cuda { gpu_id: 0 }),
                (DeviceLocation::Cuda { gpu_id: 0 }, shared_location),
            ] {
                let registry = ResourceAuthorityRegistry::default();
                let first = registry
                    .authority_for(first_location, provider_for_location(first_location, 100))
                    .unwrap();
                assert!(matches!(
                    registry.authority_for(
                        second_location,
                        provider_for_location(second_location, 100),
                    ),
                    Err(Error::ConfigError(message))
                        if message.contains("shared host-memory domain")
                ));
                drop(first);
                registry
                    .authority_for(second_location, provider_for_location(second_location, 100))
                    .expect("a new domain may register after the active authority expires");
            }
        }
    }

    #[test]
    fn cross_backend_coordinators_cannot_duplicate_host_headroom() {
        let registry = ResourceAuthorityRegistry::default();
        let cpu = registry
            .authority_for(
                DeviceLocation::Cpu,
                provider_for_location(DeviceLocation::Cpu, 100),
            )
            .unwrap();
        let _cpu_lease = cpu
            .reserve(
                ReservationOwner::new(ReservationClass::Request, "cpu-host-claim"),
                resources_for_location(DeviceLocation::Cpu, 60),
            )
            .unwrap();

        assert!(matches!(
            registry.authority_for(
                DeviceLocation::Cuda { gpu_id: 0 },
                cuda_provider(100, 100),
            ),
            Err(Error::ConfigError(message))
                if message.contains("shared host-memory domain")
        ));
        assert_eq!(
            cpu.snapshot().reserved,
            shared_host_unified_vector(ResourceAmount::Known(60))
        );
    }

    #[test]
    fn second_cuda_ordinal_cannot_spend_the_same_host_headroom() {
        let registry = ResourceAuthorityRegistry::default();
        let first_location = DeviceLocation::Cuda { gpu_id: 0 };
        let second_location = DeviceLocation::Cuda { gpu_id: 1 };
        let first = registry
            .authority_for(first_location, cuda_provider(100, 100))
            .unwrap();
        let _first_lease = first
            .reserve(
                ReservationOwner::new(ReservationClass::Request, "cuda-zero-host-claim"),
                cuda_resources(60, 10),
            )
            .unwrap();

        assert!(matches!(
            registry.authority_for(second_location, cuda_provider(100, 100)),
            Err(Error::ConfigError(message))
                if message.contains("shared host-memory domain")
        ));
        assert_eq!(first.snapshot().reserved, cuda_resources(60, 10));
    }

    #[test]
    fn expired_device_authority_is_recreated_with_its_new_provider() {
        for location in [
            DeviceLocation::Cpu,
            DeviceLocation::Metal { gpu_id: 11 },
            DeviceLocation::Cuda { gpu_id: 11 },
        ] {
            let registry = ResourceAuthorityRegistry::default();
            let first = registry
                .authority_for(location, provider_for_location(location, 100))
                .unwrap();
            let weak = Arc::downgrade(&first);
            drop(first);
            assert!(weak.upgrade().is_none());

            let recreated = registry
                .authority_for(location, provider_for_location(location, 200))
                .unwrap();
            assert_eq!(
                recreated.snapshot().physical.capacity,
                authority_resources_for_location(location, 200)
            );
        }
    }

    fn job(id: &str) -> JobSpec {
        let mut resources = ResourceVector::zero();
        resources.host_bytes = ResourceAmount::Known(64 * 1024 * 1024);
        JobSpec {
            request_id: id.to_string(),
            lane: CoordinatorLane::Atomic,
            priority: Priority::Normal,
            workload_class: WorkloadClass::Online,
            deadline: None,
            resources,
        }
    }

    #[tokio::test]
    async fn cuda_snapshot_reports_host_and_device_reservations() {
        let coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
            BackendKind::Cuda,
            1,
            1,
            Arc::new(ResourceAuthority::new(cuda_provider(100, 100))),
        ));
        let spec = JobSpec {
            resources: cuda_resources(7, 11),
            ..job("cuda-domain-telemetry")
        };

        let lease = coordinator.admit(spec).await.expect("CUDA admission");
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.reserved_host_memory_bytes, 7);
        assert_eq!(snapshot.reserved_device_memory_bytes, 11);
        assert_eq!(snapshot.reserved_unified_memory_bytes, 0);
        assert_eq!(snapshot.reserved_memory_bytes, 18);

        drop(lease);
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.reserved_host_memory_bytes, 0);
        assert_eq!(snapshot.reserved_device_memory_bytes, 0);
        assert_eq!(snapshot.reserved_memory_bytes, 0);
    }

    #[test]
    fn cuda_snapshot_splits_device_reservations_and_reports_untracked_use() {
        let provider = cuda_provider(100, 1_000);
        let authority = Arc::new(ResourceAuthority::new(provider.clone()));
        let coordinator = InferenceCoordinator::with_resource_authority(
            BackendKind::Cuda,
            1,
            1,
            authority.clone(),
        );
        // Weights resident, a lazily allocated claim still pending.
        let lease = authority
            .reserve_with_initial_materialized(
                crate::engine::ReservationOwner::new(
                    crate::engine::ReservationClass::Model,
                    "weights",
                ),
                cuda_resources(0, 600),
                cuda_resources(0, 400),
            )
            .unwrap();
        // The driver reports 450 bytes in use: 400 resident, 50 unreserved.
        provider.set_available(cuda_resources(100, 550));
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.reserved_device_memory_bytes, 600);
        assert_eq!(snapshot.materialized_device_memory_bytes, 400);
        assert_eq!(snapshot.pending_device_memory_bytes, 200);
        assert_eq!(snapshot.untracked_device_memory_bytes, 50);

        // A model that allocates its claim reports it: pending shrinks and
        // the allocation does not read as untracked.
        lease
            .record_materialized_usage(cuda_resources(0, 500))
            .unwrap();
        provider.set_available(cuda_resources(100, 450));
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.pending_device_memory_bytes, 100);
        assert_eq!(snapshot.untracked_device_memory_bytes, 50);

        drop(lease);
        provider.set_available(cuda_resources(100, 950));
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.materialized_device_memory_bytes, 0);
        assert_eq!(snapshot.pending_device_memory_bytes, 0);
        assert_eq!(snapshot.untracked_device_memory_bytes, 50);
    }

    #[test]
    fn macos_sysctl_parser_reads_the_kernel_available_level() {
        // 16 GiB at a 45% memory-status level.
        assert_eq!(
            parse_macos_sysctl_memory("17179869184\n45\n"),
            Some((17_179_869_184, 17_179_869_184 / 100 * 45))
        );
        assert_eq!(parse_macos_sysctl_memory("1000\n140\n"), Some((1000, 1000)));
    }

    #[test]
    fn macos_sysctl_parser_fails_closed_without_both_values() {
        assert_eq!(parse_macos_sysctl_memory("17179869184\n"), None);
        assert_eq!(parse_macos_sysctl_memory("17179869184\nlow\n"), None);
    }

    /// The CPU provider izwi-server builds at startup samples the operating
    /// system (tests elsewhere use a fixed capacity). On a release OS with no
    /// host-memory query that sample fails and the server exits before it
    /// binds its port, as it did on Windows (izwi-ai/izwi#252).
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    #[test]
    fn cpu_capacity_provider_starts_from_operating_system_memory() {
        let (total, available) =
            host_memory_snapshot().expect("every release OS reports host memory");
        assert!(total > 0 && available <= total, "{available} of {total}");

        let mut probe = DeviceCapacityProbe {
            backend: BackendKind::Cpu,
            device: Some(DeviceProfile::cpu()),
            configured_cap: None,
            configured_host_cap: None,
            test_capacity: None,
            metal_load_admission: MetalLoadAdmission::default(),
            test_host_available: None,
        };
        probe.derive_default_budget_from_observed_capacity();
        assert!(
            probe
                .configured_cap
                .is_some_and(|cap| cap > 0 && cap <= total),
            "the default CPU budget comes from physical memory"
        );
        DeviceCapacityProvider::from_probe(probe).expect("the CPU capacity probe must sample");
    }

    #[test]
    fn capacity_cache_coalesces_refreshes_while_serving_bounded_stale_data() {
        let started = Instant::now();
        let expected = host_capacity_snapshot(100);
        let cache = CapacitySampleCache::new(Some(expected), started);
        let stale_at = started + CAPACITY_SAMPLE_FRESH_FOR + Duration::from_millis(1);

        let first = cache.decision(stale_at);
        assert_eq!(first.snapshot, Some(expected));
        assert!(first.request_refresh);

        let concurrent = cache.decision(stale_at + Duration::from_millis(1));
        assert_eq!(concurrent.snapshot, Some(expected));
        assert!(!concurrent.request_refresh);
    }

    #[test]
    fn capacity_cache_fails_closed_after_stale_expiry_and_retries_later() {
        let started = Instant::now();
        let expected = host_capacity_snapshot(100);
        let cache = CapacitySampleCache::new(Some(expected), started);
        let first_attempt = started + CAPACITY_SAMPLE_FRESH_FOR + Duration::from_millis(1);
        assert!(cache.decision(first_attempt).request_refresh);
        cache.finish_refresh(None, first_attempt + Duration::from_millis(1));

        let expired_at = started + CAPACITY_SAMPLE_MAX_STALE + Duration::from_millis(1);
        let expired = cache.decision(expired_at);
        assert_eq!(expired.snapshot, None);
        assert!(expired.request_refresh);

        let concurrent = cache.decision(expired_at + Duration::from_millis(1));
        assert_eq!(concurrent.snapshot, None);
        assert!(!concurrent.request_refresh);
    }

    #[test]
    fn older_async_refresh_cannot_overwrite_post_release_sample() {
        let started = Instant::now();
        let initial = host_capacity_snapshot(10);
        let stale_worker_sample = host_capacity_snapshot(20);
        let released = host_capacity_snapshot(100);
        let cache = CapacitySampleCache::new(Some(initial), started);
        let stale_worker_started = started + Duration::from_millis(1);
        let release_sampled_at = started + Duration::from_millis(2);

        cache.publish_sample(released, release_sampled_at);
        cache.finish_refresh(Some(stale_worker_sample), stale_worker_started);

        assert_eq!(
            cache
                .decision(release_sampled_at + Duration::from_millis(1))
                .snapshot,
            Some(released)
        );
    }

    #[test]
    fn capacity_cache_waits_for_successful_refresh_after_hard_stale_expiry() {
        let now = Instant::now();
        let started = now
            .checked_sub(CAPACITY_SAMPLE_MAX_STALE + Duration::from_millis(1))
            .unwrap();
        let initial = host_capacity_snapshot(100);
        let refreshed = host_capacity_snapshot(40);
        let cache = Arc::new(CapacitySampleCache::new(Some(initial), started));
        let decision = cache.decision(now);
        assert_eq!(decision.snapshot, None);
        assert!(decision.request_refresh);

        let worker_cache = cache.clone();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            worker_cache.finish_refresh(Some(refreshed), Instant::now());
        });
        let snapshot = cache.wait_for_refresh(Duration::from_secs(1));
        worker.join().unwrap();

        assert_eq!(snapshot, Some(refreshed));
    }

    #[test]
    fn capacity_cache_failed_refresh_wakes_waiters_and_remains_fail_closed() {
        let now = Instant::now();
        let started = now
            .checked_sub(CAPACITY_SAMPLE_MAX_STALE + Duration::from_millis(1))
            .unwrap();
        let initial = host_capacity_snapshot(100);
        let cache = Arc::new(CapacitySampleCache::new(Some(initial), started));
        let decision = cache.decision(now);
        assert_eq!(decision.snapshot, None);
        assert!(decision.request_refresh);

        let worker_cache = cache.clone();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            worker_cache.finish_refresh(None, Instant::now());
        });
        let snapshot = cache.wait_for_refresh(Duration::from_secs(1));
        worker.join().unwrap();

        assert_eq!(snapshot, None);
    }

    #[test]
    fn capacity_provider_waits_for_queued_refresh_instead_of_false_unavailable() {
        let now = Instant::now();
        let started = now
            .checked_sub(CAPACITY_SAMPLE_MAX_STALE + Duration::from_millis(1))
            .unwrap();
        let initial = host_capacity_snapshot(100);
        let refreshed = host_capacity_snapshot(40);
        let cache = Arc::new(CapacitySampleCache::new(Some(initial), started));
        let (refresh, requests) = std::sync::mpsc::sync_channel(1);
        let worker_cache = cache.clone();
        let worker = std::thread::spawn(move || {
            requests.recv().unwrap();
            std::thread::sleep(Duration::from_millis(10));
            worker_cache.finish_refresh(Some(refreshed), Instant::now());
        });
        let provider = DeviceCapacityProvider {
            probe: DeviceCapacityProbe {
                backend: BackendKind::Cpu,
                device: None,
                configured_cap: None,
                configured_host_cap: None,
                test_capacity: None,
                metal_load_admission: MetalLoadAdmission::default(),
                test_host_available: None,
            },
            cache,
            refresh: Some(refresh),
        };

        let snapshot = provider.snapshot();
        worker.join().unwrap();

        assert_eq!(snapshot, refreshed);
    }

    #[test]
    fn successful_capacity_refresh_replaces_the_cached_sample() {
        let started = Instant::now();
        let initial = host_capacity_snapshot(100);
        let refreshed = host_capacity_snapshot(40);
        let cache = CapacitySampleCache::new(Some(initial), started);
        let refresh_at = started + CAPACITY_SAMPLE_FRESH_FOR + Duration::from_millis(1);
        assert!(cache.decision(refresh_at).request_refresh);
        cache.finish_refresh(Some(refreshed), refresh_at + Duration::from_millis(1));

        let decision = cache.decision(refresh_at + Duration::from_millis(2));
        assert_eq!(decision.snapshot, Some(refreshed));
        assert!(!decision.request_refresh);
    }

    #[test]
    fn configured_device_cap_subtracts_memory_already_in_use() {
        let probe = DeviceCapacityProbe {
            backend: BackendKind::Cuda,
            device: None,
            configured_cap: Some(80),
            configured_host_cap: Some(60),
            test_capacity: None,
            metal_load_admission: MetalLoadAdmission::default(),
            test_host_available: None,
        };

        assert_eq!(probe.apply_cap(100, 70), (80, 50));
        assert_eq!(probe.apply_cap(100, 10), (80, 0));
        assert_eq!(probe.apply_cap(64, 40), (64, 40));
        // Host memory is system-wide: the budget bounds what is available,
        // and memory other processes use is not charged against it.
        assert_eq!(probe.apply_host_cap(100, 70), (60, 60));
        assert_eq!(probe.apply_host_cap(100, 10), (60, 10));
    }

    #[test]
    fn configured_cpu_budget_is_not_charged_for_other_processes() {
        let gib = 1024 * 1024 * 1024;
        let probe = DeviceCapacityProbe {
            backend: BackendKind::Cpu,
            device: None,
            configured_cap: Some(2 * gib),
            configured_host_cap: None,
            test_capacity: None,
            metal_load_admission: MetalLoadAdmission::default(),
            test_host_available: None,
        };
        // 16 GiB host with 4 GiB available: the 2 GiB budget is all available
        // (it was 2 - 12 = 0 when other processes' 12 GiB counted against it).
        assert_eq!(probe.apply_cap(16 * gib, 4 * gib), (2 * gib, 2 * gib));
        // Less available than the budget: the OS figure wins.
        assert_eq!(probe.apply_cap(16 * gib, gib), (2 * gib, gib));
        assert_eq!(probe.apply_cap(gib, gib / 2), (gib, gib / 2));
    }

    #[test]
    fn panicking_capacity_probe_fails_closed_without_escaping_sampler() {
        let sample = guarded_capacity_sample(|| -> Option<PhysicalCapacitySnapshot> {
            panic!("simulated backend probe failure")
        });
        assert_eq!(sample, None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn capacity_probe_command_timeout_kills_slow_child() {
        let output = command_stdout_with_timeout("/bin/sleep", &["1"], Duration::from_millis(10));
        assert_eq!(output, None);
    }

    #[test]
    fn strict_metal_capacity_is_bounded_by_host_memory_pressure() {
        assert_eq!(
            combine_metal_memory_snapshot(100, 20, 200, Some(30)),
            (100, 30)
        );
        assert_eq!(
            combine_metal_memory_snapshot(200, 10, 80, Some(70)),
            (80, 70)
        );
    }

    #[test]
    fn advisory_metal_capacity_ignores_host_memory_pressure() {
        // Host memory is advisory: only the working set and physical memory
        // bound what a load or request may allocate.
        assert_eq!(combine_metal_memory_snapshot(100, 20, 200, None), (100, 80));
        assert_eq!(combine_metal_memory_snapshot(200, 10, 80, None), (80, 80));
    }

    #[test]
    fn metal_capacity_is_bounded_by_working_set_pressure() {
        assert_eq!(
            combine_metal_memory_snapshot(100, 90, 200, Some(150)),
            (100, 10)
        );
        assert_eq!(
            combine_metal_memory_snapshot(100, 120, 200, Some(150)),
            (100, 0)
        );
        assert_eq!(combine_metal_memory_snapshot(100, 90, 200, None), (100, 10));
    }

    #[test]
    fn metal_default_budget_is_a_fraction_of_the_working_set() {
        assert_eq!(metal_default_budget_from_working_set(1000), 900);
        assert_eq!(metal_default_budget_from_working_set(7), 0);
        assert_eq!(
            metal_default_budget_from_working_set(u64::MAX),
            u64::MAX / 10 * 9
        );
    }

    /// CPU's advisory ledger is bounded by physical memory (the probe's total,
    /// here a fixed test capacity) unless the operator sets a budget.
    #[test]
    fn cpu_ledger_budget_is_finite_and_respects_the_operator_budget() {
        let probe = |configured_cap| DeviceCapacityProbe {
            backend: BackendKind::Cpu,
            device: None,
            configured_cap,
            configured_host_cap: None,
            test_capacity: Some(1000),
            metal_load_admission: MetalLoadAdmission::default(),
            test_host_available: None,
        };
        let mut derived = probe(None);
        derived.derive_default_budget_from_observed_capacity();
        assert_eq!(derived.configured_cap, Some(900));
        let mut configured = probe(Some(4096));
        configured.derive_default_budget_from_observed_capacity();
        assert_eq!(configured.configured_cap, Some(4096));
    }

    /// A Metal probe on a fixed test capacity derives its default budget
    /// from that capacity; one that samples the device is left to the
    /// working-set default, and CUDA has no default.
    #[test]
    fn metal_default_budget_follows_a_fixed_test_capacity() {
        let probe = |backend, test_capacity| DeviceCapacityProbe {
            backend,
            device: None,
            configured_cap: None,
            configured_host_cap: None,
            test_capacity,
            metal_load_admission: MetalLoadAdmission::default(),
            test_host_available: None,
        };
        let mut fixed = probe(BackendKind::Metal, Some(1000));
        fixed.derive_default_budget_from_observed_capacity();
        assert_eq!(fixed.configured_cap, Some(900));
        let mut sampled = probe(BackendKind::Metal, None);
        sampled.derive_default_budget_from_observed_capacity();
        assert_eq!(sampled.configured_cap, None);
        let mut cuda = probe(BackendKind::Cuda, Some(1000));
        cuda.derive_default_budget_from_observed_capacity();
        assert_eq!(cuda.configured_cap, None);
    }

    /// A runtime built in a test prices against the fixed test capacity on
    /// the CPU and on Metal alike, whatever machine runs the test: the two
    /// share one ledger, bounded by the smaller budget.
    #[test]
    fn test_runtimes_budget_from_the_fixed_capacity_not_the_machine() {
        let budget = metal_default_budget_from_working_set(1024 * 1024 * 1024 * 1024);
        #[cfg_attr(not(feature = "metal"), allow(unused_mut))]
        let mut devices = vec![(BackendKind::Cpu, crate::backends::DeviceProfile::cpu())];
        // Held while the Metal device is detected; skipped without one.
        #[cfg(feature = "metal")]
        let metal = crate::backends::metal_test_device_or_skip(
            "test_runtimes_budget_from_the_fixed_capacity_not_the_machine",
        );
        #[cfg(feature = "metal")]
        if metal.is_some() {
            let profile = crate::backends::DeviceSelector::detect_for_preference(
                crate::backends::BackendPreference::Metal,
            )
            .expect("metal device");
            devices.push((BackendKind::Metal, profile));
        }
        for (backend, profile) in devices {
            let provider = DeviceCapacityProvider::new(backend, profile).expect("provider");
            assert_eq!(provider.probe.configured_cap, Some(budget), "{backend:?}");
        }
    }

    #[test]
    fn metal_default_budget_caps_the_admitted_capacity_snapshot() {
        let probe = DeviceCapacityProbe {
            backend: BackendKind::Metal,
            device: None,
            configured_cap: Some(metal_default_budget_from_working_set(1000)),
            configured_host_cap: None,
            test_capacity: Some(10_000),
            metal_load_admission: MetalLoadAdmission::default(),
            test_host_available: None,
        };

        let snapshot = probe.sample().expect("metal sample");
        assert_eq!(snapshot.capacity.unified_bytes, ResourceAmount::Known(900));
        assert_eq!(
            snapshot.available.unified_bytes,
            ResourceAmount::Known(900)
        );
    }

    #[test]
    fn coordinator_snapshot_poisoned_includes_the_resource_authority() {
        let coordinator = InferenceCoordinator::new(BackendKind::Cpu, 2, 2);
        assert!(!coordinator.snapshot().poisoned);
        coordinator.resources.poison("simulated authority poison");
        assert!(coordinator.snapshot().poisoned);
        coordinator.resources.clear_poison();
        assert!(!coordinator.snapshot().poisoned);
    }

    #[tokio::test]
    async fn fatal_device_error_in_blocking_inference_latches_failed_health() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 2));
        assert_eq!(coordinator.health(), RuntimeHealth::Healthy);
        coordinator.resources.poison("simulated authority poison");
        assert!(matches!(
            coordinator.health(),
            RuntimeHealth::Degraded { .. }
        ));
        coordinator.resources.clear_poison();

        let ordinary = coordinator.admit(job("ordinary-error")).await.unwrap();
        let result = coordinator
            .run_blocking_stage(&ordinary, || {
                Err::<(), _>(Error::InferenceError("shape mismatch in matmul".into()))
            })
            .await;
        assert!(matches!(result, Err(Error::InferenceError(_))));
        drop(ordinary);
        assert_eq!(coordinator.health(), RuntimeHealth::Healthy);

        let faulting = coordinator.admit(job("device-fault")).await.unwrap();
        let result = coordinator
            .run_blocking_stage(&faulting, || {
                Err::<(), _>(Error::InferenceError(
                    "DriverError(CUDA_ERROR_LAUNCH_FAILED, \"unspecified launch failure\")".into(),
                ))
            })
            .await;
        assert!(matches!(result, Err(Error::InferenceError(_))));
        drop(faulting);
        assert!(matches!(
            coordinator.health(),
            RuntimeHealth::Failed { reason } if reason.contains("CUDA_ERROR_LAUNCH_FAILED")
        ));
        assert!(coordinator.snapshot().poisoned);
        assert!(matches!(
            coordinator.admit(job("after-fault")).await,
            Err(Error::Overloaded(message)) if message.contains("poisoned")
        ));
    }

    #[test]
    fn batch_workspace_is_transient_and_does_not_own_execution_capacity() {
        let coordinator = InferenceCoordinator::new(BackendKind::Cpu, 8, 8);
        let mut resources = ResourceVector::zero();
        resources.temporary_bytes = ResourceAmount::Known(8);

        let workspace = coordinator
            .reserve_batch_workspace(ExecutionGroupId::new(4), BatchId::new(12), resources)
            .expect("batch workspace");

        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.reserved_host_memory_bytes, 8);
        assert_eq!(snapshot.active_jobs, 0);
        assert_eq!(snapshot.active_executions, 0);
        drop(workspace);
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
    }

    #[test]
    fn batch_workspace_rejects_persistent_cache_accounting() {
        let coordinator = InferenceCoordinator::new(BackendKind::Cpu, 1, 1);
        let mut resources = ResourceVector::zero();
        resources.kv_bytes = ResourceAmount::Known(1);

        assert!(matches!(
            coordinator.reserve_batch_workspace(
                ExecutionGroupId::new(1),
                BatchId::new(1),
                resources,
            ),
            Err(Error::InvalidInput(_))
        ));
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
    }

    #[tokio::test]
    async fn queue_is_bounded_and_raii_reconciles_counts() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 1));
        let lease = coordinator.admit(job("first")).await.unwrap();
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            64 * 1024 * 1024
        );
        assert!(matches!(
            coordinator.admit(job("second")).await,
            Err(Error::Overloaded(_))
        ));
        drop(lease);
        let second = coordinator.admit(job("second")).await.unwrap();
        assert_eq!(coordinator.snapshot().active_jobs, 1);
        drop(second);
        assert_eq!(coordinator.snapshot().active_jobs, 0);
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);

        let parallel = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 1));
        let first = parallel.admit(job("parallel-first")).await.unwrap();
        let second = parallel.admit(job("parallel-second")).await.unwrap();
        assert!(matches!(
            parallel.admit(job("parallel-third")).await,
            Err(Error::Overloaded(_))
        ));
        drop((first, second));
        assert_eq!(parallel.snapshot().active_jobs, 0);
    }

    fn realtime_job(id: &str) -> JobSpec {
        JobSpec {
            lane: CoordinatorLane::Realtime,
            workload_class: WorkloadClass::Realtime,
            ..job(id)
        }
    }

    /// P2.4: a full general queue refuses more general work but still
    /// admits a real-time job, which draws from its own queue.
    #[tokio::test]
    async fn a_full_general_queue_still_admits_real_time_jobs() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 2));
        let general = [
            coordinator.admit(job("batch-0")).await.unwrap(),
            coordinator.admit(job("batch-1")).await.unwrap(),
        ];
        assert!(matches!(
            coordinator.admit(job("batch-2")).await,
            Err(Error::Overloaded(message)) if message == "global inference queue is full"
        ));
        let call = coordinator.admit(realtime_job("call")).await.unwrap();
        let snapshot = coordinator.snapshot();
        assert_eq!((snapshot.queue_capacity, snapshot.queued_jobs), (2, 2));
        assert_eq!(snapshot.realtime_queued_jobs, 1);
        assert_eq!(snapshot.active_jobs, 3);
        drop((general, call));
        let snapshot = coordinator.snapshot();
        assert_eq!(
            (snapshot.queued_jobs, snapshot.realtime_queued_jobs),
            (0, 0)
        );
    }

    /// P2.4: the real-time queue is bounded by the session cap, and filling
    /// it takes nothing from the general queue.
    #[tokio::test]
    async fn a_full_real_time_queue_refuses_only_real_time_jobs() {
        let coordinator = Arc::new(
            InferenceCoordinator::new(BackendKind::Cpu, 1, 2).with_realtime_session_capacity(3),
        );
        assert_eq!(coordinator.snapshot().realtime_queue_capacity, 3);
        let calls = [
            coordinator.admit(realtime_job("call-0")).await.unwrap(),
            coordinator.admit(realtime_job("call-1")).await.unwrap(),
            coordinator.admit(realtime_job("call-2")).await.unwrap(),
        ];
        assert!(matches!(
            coordinator.admit(realtime_job("call-3")).await,
            Err(Error::Overloaded(message)) if message == "real-time inference queue is full"
        ));
        assert_eq!(coordinator.snapshot().rejected_total, 1);
        let general = [
            coordinator.admit(job("batch-0")).await.unwrap(),
            coordinator.admit(job("batch-1")).await.unwrap(),
        ];
        assert_eq!(coordinator.snapshot().queued_jobs, 2);
        drop((calls, general));
        assert_eq!(coordinator.snapshot().active_jobs, 0);

        // The real-time queue is never smaller than the general one.
        let small = InferenceCoordinator::new(BackendKind::Cpu, 1, 8)
            .with_realtime_session_capacity(4)
            .snapshot();
        assert_eq!(small.realtime_queue_capacity, 8);
    }

    /// P2.4: a real-time session's lease, held for the session's life,
    /// leaves the general queue its whole capacity; the preparation handoff
    /// of a real-time job stays in the real-time queue too.
    #[tokio::test]
    async fn a_real_time_session_holds_no_general_queue_permit() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 1));
        let session = coordinator.admit(realtime_job("session")).await.unwrap();
        // Operations of the session share its one lease.
        let operation = session.clone();
        assert_eq!(coordinator.snapshot().realtime_queued_jobs, 1);
        let general = coordinator.admit(job("batch")).await.unwrap();
        assert_eq!(coordinator.snapshot().queued_jobs, 1);
        drop((session, operation));
        assert_eq!(coordinator.snapshot().realtime_queued_jobs, 0);

        let preparation = coordinator.admit(realtime_job("turn")).await.unwrap();
        let bridge = coordinator
            .bridge_preparation_admission(preparation)
            .expect("unique preparation bridge");
        assert_eq!(coordinator.snapshot().realtime_queued_jobs, 0);
        // The general queue is full, and the real-time turn is still admitted.
        let turn = coordinator
            .admit_observed_from_preparation(
                bridge,
                realtime_job("turn"),
                JobResourceObservation::host(1),
            )
            .await
            .expect("real-time execution admission");
        assert_eq!(coordinator.snapshot().realtime_queued_jobs, 1);
        drop((turn, general));
        assert_eq!(coordinator.snapshot().active_jobs, 0);
    }

    #[tokio::test]
    async fn rejected_admission_never_starts_expensive_preparation() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 1));
        let active = coordinator.admit(job("active")).await.unwrap();
        let preparation_calls = Arc::new(AtomicUsize::new(0));
        let calls = preparation_calls.clone();

        let result = coordinator
            .admit_then_prepare(job("rejected"), move || async move {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .await;

        assert!(matches!(result, Err(Error::Overloaded(_))));
        assert_eq!(preparation_calls.load(Ordering::Relaxed), 0);
        assert_eq!(coordinator.snapshot().admitted_total, 1);
        drop(active);
    }

    #[tokio::test]
    async fn caller_deadline_covers_preparation_after_admission() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 1));
        let preparation_calls = Arc::new(AtomicUsize::new(0));
        let calls = preparation_calls.clone();
        let mut spec = job("deadline-preparation");
        spec.deadline = Some(Instant::now() + std::time::Duration::from_millis(5));

        let result = coordinator
            .admit_then_prepare(spec, move || async move {
                calls.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                Ok(())
            })
            .await;

        assert!(matches!(result, Err(Error::Timeout(_))));
        assert_eq!(preparation_calls.load(Ordering::Relaxed), 1);
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.active_jobs, 0);
        assert_eq!(snapshot.expired_total, 1);
    }

    #[tokio::test]
    async fn cpu_uses_configured_capacity_while_accelerators_serialize() {
        assert_eq!(
            InferenceCoordinator::new(BackendKind::Cpu, 8, 8).capacity,
            8
        );
        assert_eq!(
            InferenceCoordinator::new(BackendKind::Metal, 8, 8).capacity,
            1
        );
        assert_eq!(
            InferenceCoordinator::new(BackendKind::Cuda, 4, 8).capacity,
            1
        );
    }

    #[tokio::test]
    async fn drain_rejects_new_jobs() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        coordinator.begin_drain();
        assert!(matches!(
            coordinator.admit(job("late")).await,
            Err(Error::Overloaded(_))
        ));
        // The refusal is kept with its reason for /v1/metrics.
        let _ring = crate::engine::metrics::RECENT_FAILURES_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        assert!(coordinator
            .admit_with_initial_observation(job("late-while-draining"), None)
            .is_err());
        let failures = crate::engine::engine_batch_metrics_snapshot().recent_failures;
        assert!(failures.iter().any(|failure| {
            failure.request_id == "late-while-draining"
                && failure.origin == "admission"
                && failure.kind == "overloaded"
                && failure.message.contains("draining")
        }));
    }

    #[tokio::test]
    async fn waiting_admission_fails_at_once_when_memory_is_not_the_reason() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        coordinator.begin_drain();
        let started = Instant::now();
        let result = coordinator
            .admit_observed_waiting(job("drained"), JobResourceObservation::default())
            .await;
        assert!(matches!(result, Err(Error::Overloaded(_))));
        assert!(started.elapsed() < std::time::Duration::from_millis(200));
    }

    /// Jobs a caller waits on count as live while they are held, and for the
    /// hold after; a file's rows and batch work never do.
    #[tokio::test]
    async fn live_jobs_are_the_ones_a_caller_waits_on() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let live = coordinator.live_jobs();
        let hold = Duration::from_secs(60);
        let of_class = |workload_class| JobSpec {
            workload_class,
            ..job("live")
        };
        for class in [WorkloadClass::Online, WorkloadClass::Batch] {
            let _lease = coordinator.admit(of_class(class)).await.unwrap();
            assert!(!live.present(hold), "{class:?}");
        }
        for class in [
            WorkloadClass::Realtime,
            WorkloadClass::Interactive,
            WorkloadClass::Streaming,
        ] {
            let lease = coordinator.admit(of_class(class)).await.unwrap();
            assert!(live.present(Duration::ZERO), "{class:?}");
            drop(lease);
            assert!(!live.present(Duration::ZERO), "{class:?}");
            assert!(live.present(hold), "{class:?}");
            live.lapse();
            assert!(!live.present(hold), "{class:?}");
        }
    }

    #[tokio::test]
    async fn drain_waits_for_active_jobs_to_release() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let lease = coordinator.admit(job("active")).await.unwrap();
        coordinator.begin_drain();
        let waiting = {
            let coordinator = coordinator.clone();
            tokio::spawn(async move {
                coordinator
                    .wait_for_idle(Instant::now() + std::time::Duration::from_secs(1))
                    .await
            })
        };
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());

        drop(lease);

        waiting.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn drain_waits_for_cold_model_load_and_rejects_new_loads() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let load = coordinator
            .begin_model_load("model-load:test")
            .expect("model load admitted before drain");
        assert_eq!(coordinator.snapshot().active_model_loads, 1);

        coordinator.begin_drain();
        let short_deadline = Instant::now() + std::time::Duration::from_millis(5);
        assert!(matches!(
            coordinator.wait_for_idle(short_deadline).await,
            Err(Error::Timeout(_))
        ));
        assert!(matches!(
            coordinator.begin_model_load("model-load:late"),
            Err(Error::Overloaded(_))
        ));

        drop(load);
        coordinator
            .wait_for_idle(Instant::now() + std::time::Duration::from_secs(1))
            .await
            .expect("load release must unblock drain");
        assert_eq!(coordinator.snapshot().active_model_loads, 0);
    }

    #[tokio::test]
    async fn execution_deadline_is_counted() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let _held = coordinator.acquire_execution(None).await.unwrap();

        let result = coordinator
            .acquire_execution(Some(Instant::now() + std::time::Duration::from_millis(5)))
            .await;

        assert!(matches!(result, Err(Error::Timeout(_))));
        assert_eq!(coordinator.snapshot().expired_total, 1);
    }

    #[tokio::test]
    async fn cuda_execution_remains_serial_without_a_backend_certificate() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cuda, 3, 4));
        let first = coordinator.acquire_execution(None).await.unwrap();

        assert_eq!(coordinator.snapshot().active_executions, 1);
        let blocked = coordinator
            .acquire_execution(Some(Instant::now() + std::time::Duration::from_millis(5)))
            .await;
        assert!(matches!(blocked, Err(Error::Timeout(_))));

        drop(first);
        assert_eq!(coordinator.snapshot().active_executions, 0);
    }

    #[tokio::test]
    async fn execution_unit_requests_are_bounded_by_backend_capacity() {
        let cpu = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 8, 8));
        assert!(matches!(
            cpu.acquire_execution_units(0, None).await,
            Err(Error::InvalidInput(_))
        ));
        let cpu_lease = cpu.acquire_execution_units(2, None).await.unwrap();
        assert_eq!(cpu.snapshot().active_executions, 1);
        drop(cpu_lease);
        assert!(matches!(
            cpu.acquire_execution_units(9, None).await,
            Err(Error::InvalidInput(_))
        ));

        let metal = Arc::new(InferenceCoordinator::new(BackendKind::Metal, 8, 8));
        assert!(matches!(
            metal.acquire_execution_units(2, None).await,
            Err(Error::InvalidInput(_))
        ));

        let cuda = Arc::new(InferenceCoordinator::new(BackendKind::Cuda, 4, 8));
        assert!(matches!(
            cuda.acquire_execution_units(2, None).await,
            Err(Error::InvalidInput(_))
        ));
    }

    #[tokio::test]
    async fn physical_dispatch_admission_is_weighted_and_fifo_fair() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 4, 8));
        let admission = coordinator.physical_execution_admission();
        let execution_group = coordinator.execution_group_id();
        let model_instance = ModelInstanceId::new(7);
        let concurrent = PhysicalLaunchPolicy::concurrent(4).unwrap();
        assert_eq!(
            admission
                .required_units(concurrent, NativeBatchMode::Static, 4)
                .unwrap(),
            1
        );
        assert_eq!(
            admission
                .required_units(concurrent, NativeBatchMode::None, 3)
                .unwrap(),
            3
        );
        assert!(matches!(
            admission.required_units(concurrent, NativeBatchMode::None, 8),
            Err(Error::InvalidInput(_))
        ));
        assert_eq!(
            admission
                .required_units(
                    PhysicalLaunchPolicy::ExecutionGroupExclusive,
                    NativeBatchMode::None,
                    1,
                )
                .unwrap(),
            1
        );

        let held = admission
            .acquire_dispatch(
                execution_group,
                model_instance,
                concurrent,
                NativeBatchMode::None,
                3,
                None,
            )
            .await
            .unwrap();
        let exclusive_admission = admission.clone();
        let exclusive = tokio::spawn(async move {
            exclusive_admission
                .acquire_dispatch(
                    execution_group,
                    ModelInstanceId::new(8),
                    PhysicalLaunchPolicy::ExecutionGroupExclusive,
                    NativeBatchMode::None,
                    1,
                    None,
                )
                .await
        });
        tokio::task::yield_now().await;
        let scalar_admission = admission.clone();
        let scalar = tokio::spawn(async move {
            scalar_admission
                .acquire_dispatch(
                    execution_group,
                    model_instance,
                    concurrent,
                    NativeBatchMode::None,
                    1,
                    None,
                )
                .await
        });
        tokio::task::yield_now().await;
        assert!(
            !scalar.is_finished(),
            "a small request must not bypass the queued exclusive waiter"
        );

        drop(held);
        let exclusive = tokio::time::timeout(Duration::from_secs(1), exclusive)
            .await
            .expect("exclusive waiter")
            .unwrap()
            .unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 1);
        assert!(!scalar.is_finished());
        drop(exclusive);
        let scalar = tokio::time::timeout(Duration::from_secs(1), scalar).await;
        scalar.expect("scalar waiter").unwrap().unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 0);
    }

    #[tokio::test]
    async fn physical_dispatch_admission_enforces_exact_same_model_limit() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 4, 8));
        let admission = coordinator.physical_execution_admission();
        let group = coordinator.execution_group_id();
        let model = ModelInstanceId::new(31);
        let concurrent = PhysicalLaunchPolicy::concurrent(2).unwrap();

        let first = admission
            .acquire_dispatch(group, model, concurrent, NativeBatchMode::Static, 1, None)
            .await
            .unwrap();
        let second = admission
            .acquire_dispatch(group, model, concurrent, NativeBatchMode::Static, 1, None)
            .await
            .unwrap();
        let blocked = admission
            .acquire_dispatch(
                group,
                model,
                concurrent,
                NativeBatchMode::Static,
                1,
                Some(Instant::now() + Duration::from_millis(5)),
            )
            .await;
        assert!(matches!(blocked, Err(Error::Timeout(_))));

        let other_model = admission
            .acquire_dispatch(
                group,
                ModelInstanceId::new(32),
                concurrent,
                NativeBatchMode::Static,
                1,
                None,
            )
            .await
            .unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 3);
        drop((first, second, other_model));
    }

    #[tokio::test]
    async fn physical_broker_records_wait_observations_and_capacity_defers() {
        let before = crate::engine::engine_physical_execution_metrics_snapshot();
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 8));
        let admission = coordinator.physical_execution_admission();
        let group = coordinator.execution_group_id();
        let model = ModelInstanceId::new(35);
        let held = admission
            .acquire_dispatch(
                group,
                model,
                PhysicalLaunchPolicy::ModelExclusive,
                NativeBatchMode::None,
                1,
                None,
            )
            .await
            .unwrap();
        let rejected = admission
            .acquire_dispatch(
                group,
                model,
                PhysicalLaunchPolicy::ModelExclusive,
                NativeBatchMode::None,
                1,
                Some(Instant::now() + Duration::from_millis(5)),
            )
            .await;
        assert!(matches!(rejected, Err(Error::Timeout(_))));
        drop(held);

        let after = crate::engine::engine_physical_execution_metrics_snapshot();
        assert!(
            after.permit_wait.observations_total
                >= before.permit_wait.observations_total.saturating_add(2)
        );
        assert!(
            after.defers.execution_capacity >= before.defers.execution_capacity.saturating_add(1)
        );
    }

    #[tokio::test]
    async fn model_exclusive_is_model_scoped_and_group_exclusive_blocks_every_model() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 8));
        let admission = coordinator.physical_execution_admission();
        let group = coordinator.execution_group_id();
        let first_model = ModelInstanceId::new(41);
        let second_model = ModelInstanceId::new(42);

        let first = admission
            .acquire_dispatch(
                group,
                first_model,
                PhysicalLaunchPolicy::ModelExclusive,
                NativeBatchMode::None,
                1,
                None,
            )
            .await
            .unwrap();
        let same_model = admission
            .acquire_dispatch(
                group,
                first_model,
                PhysicalLaunchPolicy::ModelExclusive,
                NativeBatchMode::None,
                1,
                Some(Instant::now() + Duration::from_millis(5)),
            )
            .await;
        assert!(matches!(same_model, Err(Error::Timeout(_))));
        let second = admission
            .acquire_dispatch(
                group,
                second_model,
                PhysicalLaunchPolicy::ModelExclusive,
                NativeBatchMode::None,
                1,
                None,
            )
            .await
            .unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 2);

        drop((first, second));
        let group_exclusive = admission
            .acquire_dispatch(
                group,
                first_model,
                PhysicalLaunchPolicy::ExecutionGroupExclusive,
                NativeBatchMode::None,
                1,
                None,
            )
            .await
            .unwrap();
        let blocked_other = admission
            .acquire_dispatch(
                group,
                second_model,
                PhysicalLaunchPolicy::ModelExclusive,
                NativeBatchMode::None,
                1,
                Some(Instant::now() + Duration::from_millis(5)),
            )
            .await;
        assert!(matches!(blocked_other, Err(Error::Timeout(_))));
        drop(group_exclusive);
    }

    #[tokio::test]
    async fn group_exclusive_allows_a_distinct_execution_group_to_overlap() {
        let admission = PhysicalExecutionAdmission::standalone(2);
        let first_group = ExecutionGroupId::new(71);
        let second_group = ExecutionGroupId::new(72);
        let first = admission
            .acquire_dispatch(
                first_group,
                ModelInstanceId::new(1),
                PhysicalLaunchPolicy::ExecutionGroupExclusive,
                NativeBatchMode::None,
                1,
                None,
            )
            .await
            .unwrap();
        let second = admission
            .acquire_dispatch(
                second_group,
                ModelInstanceId::new(1),
                PhysicalLaunchPolicy::ExecutionGroupExclusive,
                NativeBatchMode::None,
                1,
                Some(Instant::now() + Duration::from_millis(50)),
            )
            .await
            .expect("distinct execution groups retain independent exclusive scopes");
        drop((first, second));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_and_engine_admission_share_the_exact_model_limit() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 4, 8));
        let job = coordinator.admit(job("mixed-model-limit")).await.unwrap();
        let group = coordinator.execution_group_id();
        let model = ModelInstanceId::new(51);
        let policy = PhysicalLaunchPolicy::concurrent(2).unwrap();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let task_release = release.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let task_coordinator = coordinator.clone();
        let direct = tokio::spawn(async move {
            task_coordinator
                .run_blocking_stage_inner_with_policy(&job, group, model, policy, move || {
                    let _ = started_tx.send(());
                    let (lock, wake) = &*task_release;
                    let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                    while !*released {
                        released = wake
                            .wait(released)
                            .unwrap_or_else(|poison| poison.into_inner());
                    }
                    Ok(())
                })
                .await
        });
        started_rx.await.unwrap();

        let engine = coordinator
            .physical_execution_admission()
            .acquire_dispatch(group, model, policy, NativeBatchMode::None, 1, None)
            .await
            .unwrap();
        let third = coordinator
            .physical_execution_admission()
            .acquire_dispatch(
                group,
                model,
                policy,
                NativeBatchMode::None,
                1,
                Some(Instant::now() + Duration::from_millis(5)),
            )
            .await;
        assert!(matches!(third, Err(Error::Timeout(_))));

        drop(engine);
        let (lock, wake) = &*release;
        *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
        direct.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn direct_inference_records_physical_dispatch_lifetime() {
        let before = crate::engine::engine_physical_execution_metrics_snapshot();
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let job = coordinator
            .admit(job("direct-physical-metrics"))
            .await
            .unwrap();

        coordinator
            .run_blocking_stage_inner(&job, || Ok(()))
            .await
            .unwrap();

        let after = crate::engine::engine_physical_execution_metrics_snapshot();
        assert!(
            after.dispatches_started_total >= before.dispatches_started_total.saturating_add(1)
        );
        assert!(
            after.dispatches_completed_total >= before.dispatches_completed_total.saturating_add(1)
        );
    }

    #[tokio::test]
    async fn loaded_scalar_stage_uses_certified_width_and_rejects_cross_group_work() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let job = coordinator.admit(job("loaded-scalar")).await.unwrap();
        let adapters = RuntimeAdapterRegistry::built_in_with_execution_limits(1, 4).unwrap();
        let bundle = LoadedModelBundle::bind(
            &adapters,
            coordinator.execution_group_id(),
            crate::engine::ModelInstanceId::new(1),
            ModelVariant::Kokoro82M,
            BackendKind::Cpu,
        )
        .unwrap();
        let contract = bundle
            .contract(CapabilityKind::StreamingTts, false)
            .unwrap();
        assert_eq!(contract.stages[0].batch_mode, NativeBatchMode::None);
        assert_eq!(contract.stages[0].max_batch_size, 1);
        let calls = Arc::new(AtomicUsize::new(0));
        let task_calls = calls.clone();

        let output = coordinator
            .run_loaded_blocking_stage(
                &job,
                contract,
                WorkUnit::AtomicJob {
                    kind: "tts".to_string(),
                },
                move || {
                    task_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(7usize)
                },
            )
            .await
            .unwrap();
        assert_eq!(output, 7);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let wrong_group = LoadedModelBundle::bind(
            &adapters,
            ExecutionGroupId::new(coordinator.execution_group_id().get() + 1),
            crate::engine::ModelInstanceId::new(1),
            ModelVariant::Kokoro82M,
            BackendKind::Cpu,
        )
        .unwrap();
        let contract = wrong_group
            .contract(CapabilityKind::StreamingTts, false)
            .unwrap();
        let task_calls = calls.clone();
        let error = coordinator
            .run_loaded_blocking_stage(
                &job,
                contract,
                WorkUnit::AtomicJob {
                    kind: "tts".to_string(),
                },
                move || {
                    task_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .await
            .expect_err("cross-group contract must fail closed");

        assert!(error.to_string().contains("different execution group"));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(coordinator.snapshot().active_executions, 0);
    }

    fn native_preparation_contract(
        coordinator: &InferenceCoordinator,
        max_batch_size: usize,
        max_workspace_bytes: u64,
    ) -> LoadedExecutionContract {
        let adapters =
            RuntimeAdapterRegistry::built_in_with_execution_limits(1, max_batch_size).unwrap();
        let bundle = LoadedModelBundle::bind(
            &adapters,
            coordinator.execution_group_id(),
            ModelInstanceId::new(41),
            ModelVariant::Kokoro82M,
            BackendKind::Cpu,
        )
        .unwrap();
        let mut contract = bundle.contract(CapabilityKind::Tts, false).unwrap();
        let mut stage = crate::engine::StageDescriptor::from_execution_profile(
            crate::engine::StageId::new(9),
            "asr.encoder.audio",
            &contract.execution_profile,
            NativeBatchMode::Static,
        );
        stage.selector = crate::engine::StageWorkSelector::PreSequencePreparation;
        stage.progress = crate::engine::StageProgressKind::Atomic;
        stage.concurrency = crate::engine::ConcurrencyClass::Batchable;
        stage.max_batch_size = max_batch_size;
        stage.max_work_units = u64::try_from(max_batch_size).unwrap();
        stage.max_workspace_bytes = max_workspace_bytes;
        stage.shape_policy = crate::engine::StageShapePolicy::Ragged;
        stage.max_padding_basis_points = 0;
        stage.membership_safe_point = crate::engine::MembershipSafePoint::OperationBoundary;
        stage.validate().unwrap();
        contract.stages = Arc::from([stage]);
        contract
    }

    fn sealed_preparation_row(
        coordinator: &Arc<InferenceCoordinator>,
        contract: &LoadedExecutionContract,
        job: JobLease,
        cost: WorkCost,
        materialized_tensor_elements: u64,
        cancellation: PreparationCancellation,
    ) -> PreparationBatchRow {
        coordinator
            .seal_preparation_row(
                job,
                contract,
                &WorkUnit::PreSequencePreparation {
                    kind: "asr.encoder.audio".to_string(),
                },
                cost,
                materialized_tensor_elements,
                cancellation,
            )
            .unwrap()
    }

    #[tokio::test]
    async fn native_preparation_dispatch_authenticates_width_and_releases_workspace() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 4, 4));
        let first = coordinator.admit(job("native-prep-first")).await.unwrap();
        let second = coordinator.admit(job("native-prep-second")).await.unwrap();
        let contract = native_preparation_contract(&coordinator, 2, 64);
        let calls = Arc::new(AtomicUsize::new(0));
        let task_calls = calls.clone();
        let task_coordinator = coordinator.clone();
        let row = |job| {
            sealed_preparation_row(
                &coordinator,
                &contract,
                job,
                WorkCost::new(1, 4, 16),
                4,
                PreparationCancellation::default(),
            )
        };

        let output = coordinator
            .run_loaded_native_preparation_batch(
                vec![row(first), row(second)],
                contract,
                WorkUnit::PreSequencePreparation {
                    kind: "asr.encoder.audio".to_string(),
                },
                move |live| {
                    assert_eq!(live, &[0, 1]);
                    task_calls.fetch_add(1, Ordering::Relaxed);
                    let snapshot = task_coordinator.snapshot();
                    assert_eq!(snapshot.active_jobs, 2);
                    assert_eq!(snapshot.reserved_memory_bytes, 2 * 64 * 1024 * 1024 + 32);
                    Ok(vec![
                        Ok(PreparationArtifact {
                            value: 11usize,
                            retained: JobResourceObservation::host(1),
                        }),
                        Ok(PreparationArtifact {
                            value: 12usize,
                            retained: JobResourceObservation::host(1),
                        }),
                    ])
                },
            )
            .await
            .unwrap();

        assert!(matches!(
            &output[0],
            PreparationRowOutcome::Committed {
                artifact: PreparationArtifact { value: 11, .. },
                ..
            }
        ));
        assert!(matches!(
            &output[1],
            PreparationRowOutcome::Committed {
                artifact: PreparationArtifact { value: 12, .. },
                ..
            }
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(coordinator.snapshot().active_executions, 0);
        assert_eq!(coordinator.snapshot().active_preparation_bridges, 2);
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            2 * 64 * 1024 * 1024
        );
        drop(output);
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
    }

    /// A preparation that yields runs one device job per call, giving the
    /// physical dispatch and its workspace up between them, and keeps its
    /// rows' admissions until the call that completes it.
    #[tokio::test]
    async fn native_preparation_in_parts_runs_one_dispatch_per_part() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 4, 4));
        let job = coordinator.admit(job("native-prep-parts")).await.unwrap();
        let contract = native_preparation_contract(&coordinator, 2, 64);
        let row = sealed_preparation_row(
            &coordinator,
            &contract,
            job,
            WorkCost::new(1, 4, 16),
            4,
            PreparationCancellation::default(),
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let task_calls = calls.clone();
        let task_coordinator = coordinator.clone();
        let reserved = Arc::new(Mutex::new(Vec::new()));
        let task_reserved = reserved.clone();

        let output = coordinator
            .run_loaded_native_preparation_batch_in_parts(
                vec![row],
                contract,
                WorkUnit::PreSequencePreparation {
                    kind: "asr.encoder.audio".to_string(),
                },
                move |live| {
                    assert_eq!(live, &[0]);
                    let snapshot = task_coordinator.snapshot();
                    assert_eq!(snapshot.active_executions, 1);
                    task_reserved
                        .lock()
                        .unwrap()
                        .push(snapshot.reserved_memory_bytes);
                    if task_calls.fetch_add(1, Ordering::Relaxed) < 2 {
                        return Ok(PreparationStep::Yielded);
                    }
                    Ok(PreparationStep::Complete(vec![Ok(PreparationArtifact {
                        value: 7usize,
                        retained: JobResourceObservation::host(1),
                    })]))
                },
            )
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::Relaxed), 3);
        // Every part ran under the same reservation: the row and its own
        // job's batch workspace.
        let reserved = reserved.lock().unwrap().clone();
        assert_eq!(reserved.len(), 3);
        assert!(reserved.iter().all(|bytes| *bytes == reserved[0]));
        assert!(matches!(
            &output[0],
            PreparationRowOutcome::Committed {
                artifact: PreparationArtifact { value: 7, .. },
                ..
            }
        ));
        assert_eq!(coordinator.snapshot().active_executions, 0);
        assert_eq!(coordinator.snapshot().active_preparation_bridges, 1);
        drop(output);
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
    }

    /// A preparation that fails as a whole reports its own error kind on
    /// every live row: Kokoro's over-long input surfaced as a 500
    /// "Inference error: Invalid input: ..." instead of a 400.
    #[tokio::test]
    async fn native_preparation_failure_keeps_the_error_kind_on_every_row() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 4, 4));
        let first = coordinator.admit(job("native-prep-fail-a")).await.unwrap();
        let second = coordinator.admit(job("native-prep-fail-b")).await.unwrap();
        let contract = native_preparation_contract(&coordinator, 2, 64);
        let row = |job| {
            sealed_preparation_row(
                &coordinator,
                &contract,
                job,
                WorkCost::new(1, 4, 16),
                4,
                PreparationCancellation::default(),
            )
        };
        let outcomes = coordinator
            .run_loaded_native_preparation_batch::<usize, _>(
                vec![row(first), row(second)],
                contract,
                WorkUnit::PreSequencePreparation {
                    kind: "tts.prepare.kokoro".to_string(),
                },
                |_| Err(Error::InvalidInput("text too long".into())),
            )
            .await
            .unwrap();
        assert_eq!(outcomes.len(), 2);
        for outcome in &outcomes {
            assert!(
                matches!(
                    outcome,
                    PreparationRowOutcome::Failed(Error::InvalidInput(message))
                        if message == "text too long"
                ),
                "{outcome:?}"
            );
        }
    }

    #[tokio::test]
    async fn scalar_preparation_dispatch_uses_the_authenticated_bridge_path_at_width_one() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 2));
        let job = coordinator.admit(job("scalar-prep")).await.unwrap();
        let mut contract = native_preparation_contract(&coordinator, 1, 64);
        let mut stage = contract.stages[0].clone();
        stage.batch_mode = NativeBatchMode::None;
        stage.concurrency = crate::engine::ConcurrencyClass::Exclusive;
        stage.shape_policy = StageShapePolicy::Exact;
        stage.max_batch_size = 1;
        stage.validate().unwrap();
        contract.stages = Arc::from([stage]);
        let row = sealed_preparation_row(
            &coordinator,
            &contract,
            job,
            WorkCost::new(1, 4, 16),
            4,
            PreparationCancellation::default(),
        );

        let outcomes = coordinator
            .run_loaded_native_preparation_batch(
                vec![row],
                contract,
                WorkUnit::PreSequencePreparation {
                    kind: "asr.encoder.audio".into(),
                },
                |live| {
                    assert_eq!(live, &[0]);
                    Ok(vec![Ok(PreparationArtifact {
                        value: 7usize,
                        retained: JobResourceObservation::host(8),
                    })])
                },
            )
            .await
            .unwrap();
        assert!(matches!(
            &outcomes[0],
            PreparationRowOutcome::Committed {
                artifact: PreparationArtifact { value: 7, .. },
                ..
            }
        ));
        assert_eq!(coordinator.snapshot().active_preparation_bridges, 1);
        drop(outcomes);
        assert_eq!(coordinator.snapshot().active_preparation_bridges, 0);
    }

    #[tokio::test]
    async fn preparation_bridge_retains_resources_then_readmits_a_fresh_resolved_lane() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 1));
        let preparation = coordinator.admit(job("handoff")).await.unwrap();
        let mut execution = job("handoff");
        execution.lane = CoordinatorLane::Resumable;
        let admitted_before = coordinator.snapshot().admitted_total;

        let bridge = coordinator
            .bridge_preparation_admission(preparation)
            .expect("unique preparation admission becomes a bridge");
        let bridged = coordinator.snapshot();
        assert_eq!(bridged.active_jobs, 0);
        assert_eq!(bridged.reserved_memory_bytes, 64 * 1024 * 1024);

        let execution = coordinator
            .admit_observed_from_preparation(bridge, execution, JobResourceObservation::host(32))
            .await
            .expect("fresh execution admission must reuse capacity released by preparation");

        assert_eq!(execution.spec.lane, CoordinatorLane::Resumable);
        let snapshot = coordinator.snapshot();
        assert_eq!(snapshot.active_jobs, 1);
        assert_eq!(snapshot.admitted_total, admitted_before + 1);
        drop(execution);
        assert_eq!(coordinator.snapshot().active_jobs, 0);
    }

    #[tokio::test]
    async fn preparation_handoff_fails_closed_while_a_cloned_lease_exists() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 2));
        let preparation = coordinator.admit(job("cloned-handoff")).await.unwrap();
        let retained = preparation.clone();
        let error = coordinator
            .bridge_preparation_admission(preparation)
            .expect_err("a live preparation clone must prevent double admission");

        assert!(error.to_string().contains("cloned admission leases"));
        assert_eq!(coordinator.snapshot().active_jobs, 1);
        drop(retained);
        assert_eq!(coordinator.snapshot().active_jobs, 0);
    }

    #[tokio::test]
    async fn preparation_bridge_keeps_resources_reserved_when_final_queue_is_full() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 1));
        let preparation = coordinator.admit(job("bridge-pressure")).await.unwrap();
        let bridge = coordinator
            .bridge_preparation_admission(preparation)
            .expect("unique preparation bridge");
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            64 * 1024 * 1024
        );
        let blocker = coordinator.admit(job("bridge-blocker")).await.unwrap();
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            128 * 1024 * 1024
        );
        let mut execution = job("bridge-pressure");
        execution.lane = CoordinatorLane::Resumable;

        let failure = coordinator
            .admit_observed_from_preparation(bridge, execution, JobResourceObservation::host(1))
            .await
            .expect_err("fresh execution admission must compete for the queue permit");

        assert!(matches!(failure.error, Error::Overloaded(_)));
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            128 * 1024 * 1024
        );
        assert_eq!(coordinator.snapshot().active_preparation_bridges, 1);
        drop(failure.bridge);
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            64 * 1024 * 1024
        );
        drop(blocker);
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
    }

    #[tokio::test]
    async fn draining_keeps_bridge_live_until_explicit_drop_and_blocks_idle() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 1));
        let preparation = coordinator.admit(job("bridge-drain")).await.unwrap();
        let bridge = coordinator
            .bridge_preparation_admission(preparation)
            .expect("unique preparation bridge");
        coordinator.begin_drain();
        let mut execution = job("bridge-drain");
        execution.lane = CoordinatorLane::Resumable;

        let failure = coordinator
            .admit_observed_from_preparation(bridge, execution, JobResourceObservation::host(1))
            .await
            .expect_err("draining must reject the fresh admission without dropping its bridge");

        assert!(matches!(failure.error, Error::Overloaded(_)));
        assert_eq!(coordinator.snapshot().active_preparation_bridges, 1);
        assert!(matches!(
            coordinator
                .wait_for_idle(Instant::now() + Duration::from_millis(5))
                .await,
            Err(Error::Timeout(_))
        ));
        drop(failure.bridge);
        coordinator
            .wait_for_idle(Instant::now() + Duration::from_millis(50))
            .await
            .expect("dropping the bridge completes coordinator drain");
    }

    #[tokio::test]
    async fn resize_failure_returns_live_bridge_until_explicit_drop() {
        let capacity = 80 * 1024 * 1024;
        let authority = Arc::new(ResourceAuthority::new(provider_for_location(
            DeviceLocation::Cpu,
            capacity,
        )));
        let coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
            BackendKind::Cpu,
            1,
            1,
            authority,
        ));
        let preparation = coordinator.admit(job("bridge-resize")).await.unwrap();
        let bridge = coordinator
            .bridge_preparation_admission(preparation)
            .expect("unique preparation bridge");
        let mut execution = job("bridge-resize");
        execution.lane = CoordinatorLane::Resumable;
        execution.resources.host_bytes = ResourceAmount::Known(96 * 1024 * 1024);

        let failure = coordinator
            .admit_observed_from_preparation(bridge, execution, JobResourceObservation::host(1))
            .await
            .expect_err("bridge growth beyond physical capacity must fail");

        assert!(matches!(failure.error, Error::Overloaded(_)));
        assert_eq!(coordinator.snapshot().active_preparation_bridges, 1);
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            64 * 1024 * 1024
        );
        drop(failure.bridge);
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
    }

    #[tokio::test]
    async fn native_preparation_commit_fence_isolates_late_cancel_and_deadline_rows() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 4, 4));
        let first = coordinator.admit(job("mixed-live")).await.unwrap();
        let second = coordinator.admit(job("mixed-cancel")).await.unwrap();
        let mut timed_spec = job("mixed-timeout");
        timed_spec.deadline = Some(Instant::now() + Duration::from_millis(50));
        let third = coordinator.admit(timed_spec).await.unwrap();
        let contract = native_preparation_contract(&coordinator, 3, 64);
        let cancellation = PreparationCancellation::default();
        let late_cancel = cancellation.clone();
        let row = |job, cancellation| {
            sealed_preparation_row(
                &coordinator,
                &contract,
                job,
                WorkCost::new(1, 2, 8),
                2,
                cancellation,
            )
        };

        let output = coordinator
            .run_loaded_native_preparation_batch(
                vec![
                    row(first, PreparationCancellation::default()),
                    row(second, cancellation),
                    row(third, PreparationCancellation::default()),
                ],
                contract,
                WorkUnit::PreSequencePreparation {
                    kind: "asr.encoder.audio".to_string(),
                },
                move |live| {
                    assert_eq!(live, &[0, 1, 2]);
                    std::thread::sleep(Duration::from_millis(100));
                    assert!(late_cancel.cancel());
                    Ok((0..3)
                        .map(|value| {
                            Ok(PreparationArtifact {
                                value,
                                retained: JobResourceObservation::host(1),
                            })
                        })
                        .collect())
                },
            )
            .await
            .unwrap();

        assert!(matches!(
            &output[0],
            PreparationRowOutcome::Committed { .. }
        ));
        assert!(matches!(&output[1], PreparationRowOutcome::Cancelled));
        assert!(matches!(&output[2], PreparationRowOutcome::TimedOut));
    }

    #[tokio::test]
    async fn native_preparation_rejects_foreign_identity_and_work_before_model_entry() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 4));
        let contract = native_preparation_contract(&coordinator, 2, 64);
        let calls = Arc::new(AtomicUsize::new(0));
        let task_calls = calls.clone();
        let sealed = sealed_preparation_row(
            &coordinator,
            &contract,
            coordinator.admit(job("sealed-owner")).await.unwrap(),
            WorkCost::new(1, 1, 0),
            1,
            PreparationCancellation::default(),
        );
        let PreparationBatchRow {
            seal,
            cost,
            materialized_tensor_elements,
            cancellation,
            ..
        } = sealed;
        let row = PreparationBatchRow {
            job: coordinator.admit(job("foreign-prep-row")).await.unwrap(),
            seal,
            cost,
            materialized_tensor_elements,
            cancellation,
        };

        let error = coordinator
            .run_loaded_native_preparation_batch(
                vec![row],
                contract.clone(),
                WorkUnit::PreSequencePreparation {
                    kind: "asr.encoder.audio".to_string(),
                },
                move |_| {
                    task_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(Vec::<Result<PreparationArtifact<usize>>>::new())
                },
            )
            .await
            .expect_err("foreign row identity must fail before model entry");

        assert!(error.to_string().contains("adapter identity"));
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let overflow = sealed_preparation_row(
            &coordinator,
            &contract,
            coordinator.admit(job("overflow-prep-row")).await.unwrap(),
            WorkCost::new(3, 1, 0),
            1,
            PreparationCancellation::default(),
        );
        let error = coordinator
            .run_loaded_native_preparation_batch(
                vec![overflow],
                contract,
                WorkUnit::PreSequencePreparation {
                    kind: "asr.encoder.audio".to_string(),
                },
                move |_| Ok(Vec::<Result<PreparationArtifact<usize>>>::new()),
            )
            .await
            .expect_err("work beyond the stage maximum must fail before model entry");
        assert!(error.to_string().contains("work 3 exceeds"));
    }

    #[tokio::test]
    async fn invocation_runners_reject_a_foreign_execution_group_before_dispatch() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 4));
        let job = coordinator.admit(job("foreign-invocation")).await.unwrap();
        let adapters = RuntimeAdapterRegistry::built_in_with_execution_limits(1, 2).unwrap();
        let foreign_group = ExecutionGroupId::new(coordinator.execution_group_id().get() + 1);
        let bundle = LoadedModelBundle::bind(
            &adapters,
            foreign_group,
            ModelInstanceId::new(61),
            ModelVariant::Kokoro82M,
            BackendKind::Cpu,
        )
        .unwrap();
        let contract = bundle.contract(CapabilityKind::Tts, false).unwrap();
        let capability = bundle
            .capability_binding_for_streaming(
                CapabilityKind::Tts,
                crate::runtime::adapters::StreamingRequirements::NONE,
            )
            .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let task_calls = calls.clone();
        let error = coordinator
            .run_loaded_blocking_stage_with_invocation_workspace(
                &job,
                contract,
                capability,
                WorkUnit::AtomicJob {
                    kind: "tts".to_string(),
                },
                move |_workspace| {
                    task_calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .await
            .expect_err("foreign invocation contract must fail closed");

        assert!(error.to_string().contains("different execution group"));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(coordinator.snapshot().active_executions, 0);
    }

    /// A Kokoro TTS contract bound to `coordinator`'s execution group, with
    /// one typed invocation tensor domain published through a fence probe
    /// that samples the coordinator's active executions at each fence.
    fn fence_probe_invocation_binding(
        coordinator: &Arc<InferenceCoordinator>,
    ) -> (
        LoadedExecutionContract,
        crate::runtime::adapters::LoadedCapabilityBinding,
        Arc<crate::kv::v2::fence_probe::FenceProbe>,
    ) {
        let adapters = RuntimeAdapterRegistry::built_in_with_execution_limits(1, 2).unwrap();
        let bundle = LoadedModelBundle::bind(
            &adapters,
            coordinator.execution_group_id(),
            ModelInstanceId::new(71),
            ModelVariant::Kokoro82M,
            BackendKind::Cpu,
        )
        .unwrap();
        // Keep only Kokoro's scalar atomic stage: typed invocation state needs
        // an all-atomic, unbatched graph.
        let mut contract = bundle.contract(CapabilityKind::Tts, false).unwrap();
        let mut scalar = contract
            .stages
            .iter()
            .find(|stage| stage.batch_mode == NativeBatchMode::None)
            .cloned()
            .expect("Kokoro scalar stage");
        scalar.selector = crate::engine::StageWorkSelector::Atomic;
        contract.stages = Arc::from([scalar]);
        let execution = contract.adapter_binding().unwrap();
        let (state, probe) = crate::kv::v2::fence_probe::fence_probe_state_runtime(&execution, 1);
        let observed = Arc::downgrade(coordinator);
        *probe.observer.lock().unwrap() = Some(Box::new(move || {
            observed
                .upgrade()
                .map_or(0, |coordinator| coordinator.snapshot().active_executions)
        }));
        let capability = crate::runtime::adapters::LoadedCapabilityBinding { execution, state };
        (contract, capability, probe)
    }

    #[tokio::test]
    async fn failed_invocation_stage_fences_the_device_before_releasing_its_permit() {
        for fail_fence in [false, true] {
            let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 4));
            let job = coordinator.admit(job("fenced-invocation")).await.unwrap();
            let (contract, capability, probe) = fence_probe_invocation_binding(&coordinator);
            probe.fail_fence.store(fail_fence, Ordering::Release);

            let error = coordinator
                .run_loaded_blocking_stage_with_invocation_workspace(
                    &job,
                    contract,
                    capability,
                    WorkUnit::AtomicJob {
                        kind: "tts".to_string(),
                    },
                    move |_leases| -> Result<()> {
                        Err(Error::InvalidInput("enqueued work then failed".to_string()))
                    },
                )
                .await
                .expect_err("the operation error must propagate");

            assert!(
                matches!(&error, Error::InvalidInput(message) if message == "enqueued work then failed"),
                "the original operation error must win over the fence: {error:?}"
            );
            assert_eq!(probe.fences.load(Ordering::Acquire), 1);
            assert_eq!(
                probe.observed_during_fence.load(Ordering::Acquire),
                1,
                "the fence must run while the stage still holds its execution permit"
            );
            assert_eq!(probe.aborts.load(Ordering::Acquire), 1);
            assert_eq!(coordinator.snapshot().active_executions, 0);
        }
    }

    #[tokio::test]
    async fn failed_loaded_stage_fences_the_device_before_releasing_its_permit() {
        // CPU work is complete on return, so a CPU coordinator has no fence.
        let cpu = InferenceCoordinator::new_with_device(
            BackendKind::Cpu,
            crate::backends::DeviceProfile::cpu(),
            1,
            4,
        )
        .unwrap();
        assert!(cpu.failed_stage_fence.is_none());

        for (fail_operation, fail_fence) in [(false, false), (true, false), (true, true)] {
            let observed = Arc::new(OnceLock::<Weak<InferenceCoordinator>>::new());
            let fences = Arc::new(AtomicUsize::new(0));
            let active_during_fence = Arc::new(AtomicUsize::new(usize::MAX));
            let mut coordinator = InferenceCoordinator::new(BackendKind::Cpu, 2, 4);
            coordinator.failed_stage_fence = Some(StageDeviceFence(Arc::new({
                let observed = observed.clone();
                let fences = fences.clone();
                let active_during_fence = active_during_fence.clone();
                move || {
                    let active = observed
                        .get()
                        .and_then(Weak::upgrade)
                        .map_or(0, |coordinator| coordinator.snapshot().active_executions);
                    active_during_fence.store(active, Ordering::Release);
                    fences.fetch_add(1, Ordering::AcqRel);
                    if fail_fence {
                        return Err(Error::InferenceError("injected fence failure".into()));
                    }
                    Ok(())
                }
            })));
            let coordinator = Arc::new(coordinator);
            observed.set(Arc::downgrade(&coordinator)).unwrap();
            let job = coordinator.admit(job("fenced-loaded-stage")).await.unwrap();
            let adapters = RuntimeAdapterRegistry::built_in_with_execution_limits(1, 4).unwrap();
            let contract = LoadedModelBundle::bind(
                &adapters,
                coordinator.execution_group_id(),
                crate::engine::ModelInstanceId::new(1),
                ModelVariant::Kokoro82M,
                BackendKind::Cpu,
            )
            .unwrap()
            .contract(CapabilityKind::StreamingTts, false)
            .unwrap();

            let result = coordinator
                .run_loaded_blocking_stage(
                    &job,
                    contract,
                    WorkUnit::AtomicJob {
                        kind: "tts".to_string(),
                    },
                    move || -> Result<()> {
                        if fail_operation {
                            return Err(Error::InvalidInput("enqueued work then failed".into()));
                        }
                        Ok(())
                    },
                )
                .await;

            if fail_operation {
                let error = result.expect_err("the operation error must propagate");
                assert!(
                    matches!(&error, Error::InvalidInput(message)
                        if message == "enqueued work then failed"),
                    "the original operation error must win over the fence: {error:?}"
                );
                assert_eq!(fences.load(Ordering::Acquire), 1);
                assert_eq!(
                    active_during_fence.load(Ordering::Acquire),
                    1,
                    "the fence must run while the stage still holds its execution permit"
                );
            } else {
                result.expect("a successful stage needs no fence");
                assert_eq!(fences.load(Ordering::Acquire), 0);
            }
            assert_eq!(coordinator.snapshot().active_executions, 0);
        }
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_coordinator_fences_its_own_device_after_a_failed_loaded_stage() {
        let Some((_device, _lease)) = crate::backends::metal_test_device_or_skip(
            "metal_coordinator_fences_its_own_device_after_a_failed_loaded_stage",
        ) else {
            return;
        };
        let profile = crate::backends::DeviceSelector::detect_for_preference(
            crate::backends::BackendPreference::Metal,
        )
        .expect("device profile");
        if profile.kind != DeviceKind::Metal {
            return;
        }
        let coordinator =
            InferenceCoordinator::new_with_device(BackendKind::Metal, profile, 1, 4).unwrap();
        let fence = coordinator
            .failed_stage_fence
            .as_ref()
            .expect("a Metal coordinator must fence failed stages");
        (fence.0)().expect("synchronizing an idle Metal device succeeds");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_loaded_stage_and_engine_dispatch_share_physical_capacity() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 2, 4));
        let job = coordinator
            .admit(job("shared-physical-capacity"))
            .await
            .unwrap();
        let adapters = RuntimeAdapterRegistry::built_in_with_execution_limits(1, 2).unwrap();
        let bundle = LoadedModelBundle::bind(
            &adapters,
            coordinator.execution_group_id(),
            crate::engine::ModelInstanceId::new(11),
            ModelVariant::Kokoro82M,
            BackendKind::Cpu,
        )
        .unwrap();
        let contract = bundle
            .contract(CapabilityKind::StreamingTts, false)
            .unwrap();
        assert_eq!(
            contract.execution_profile.physical_launch_policy,
            PhysicalLaunchPolicy::ExecutionGroupExclusive
        );

        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let task_release = release.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let task_coordinator = coordinator.clone();
        let direct = tokio::spawn(async move {
            task_coordinator
                .run_loaded_blocking_stage(
                    &job,
                    contract,
                    WorkUnit::AtomicJob {
                        kind: "tts".to_string(),
                    },
                    move || {
                        let _ = started_tx.send(());
                        let (lock, wake) = &*task_release;
                        let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                        while !*released {
                            released = wake
                                .wait(released)
                                .unwrap_or_else(|poison| poison.into_inner());
                        }
                        Ok(())
                    },
                )
                .await
        });
        started_rx.await.unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 1);

        let engine_concurrent = coordinator
            .acquire_physical_dispatch(
                coordinator.execution_group_id(),
                ModelInstanceId::new(12),
                PhysicalLaunchPolicy::concurrent(2).unwrap(),
                NativeBatchMode::Static,
                2,
                Some(Instant::now() + Duration::from_millis(5)),
                1,
            )
            .await;
        assert!(matches!(engine_concurrent, Err(Error::Timeout(_))));

        let (lock, wake) = &*release;
        *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
        direct.await.unwrap().unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 0);

        let engine_concurrent = coordinator
            .physical_execution_admission()
            .acquire_dispatch(
                coordinator.execution_group_id(),
                ModelInstanceId::new(12),
                PhysicalLaunchPolicy::concurrent(2).unwrap(),
                NativeBatchMode::Static,
                2,
                None,
            )
            .await
            .unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 1);
        drop(engine_concurrent);
    }

    #[tokio::test]
    async fn cloned_job_scope_keeps_one_admission_until_the_last_stage_releases() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let parent = coordinator.admit(job("pipeline")).await.unwrap();
        let stage = parent.clone();
        assert_eq!(coordinator.snapshot().active_jobs, 1);
        assert_eq!(
            coordinator.snapshot().reserved_memory_bytes,
            64 * 1024 * 1024
        );

        drop(parent);
        assert_eq!(coordinator.snapshot().active_jobs, 1);
        drop(stage);
        assert_eq!(coordinator.snapshot().active_jobs, 0);
        assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
    }

    #[tokio::test]
    async fn materialized_job_usage_is_backend_aware_and_not_counted_twice() {
        for backend in [BackendKind::Cpu, BackendKind::Metal, BackendKind::Cuda] {
            let mut capacity = ResourceVector::zero();
            let mut available = ResourceVector::zero();
            let mut first_resources = ResourceVector::zero();
            let mut second_resources = ResourceVector::zero();
            let observation = match backend {
                BackendKind::Cpu => {
                    capacity.host_bytes = ResourceAmount::Known(100);
                    available.host_bytes = ResourceAmount::Known(85);
                    first_resources.host_bytes = ResourceAmount::Known(10);
                    second_resources.host_bytes = ResourceAmount::Known(85);
                    JobResourceObservation::new(10, 5)
                }
                BackendKind::Metal => {
                    capacity.unified_bytes = ResourceAmount::Known(100);
                    available.unified_bytes = ResourceAmount::Known(85);
                    first_resources.unified_bytes = ResourceAmount::Known(10);
                    second_resources.unified_bytes = ResourceAmount::Known(85);
                    JobResourceObservation::new(10, 5)
                }
                BackendKind::Cuda => {
                    capacity.host_bytes = ResourceAmount::Known(100);
                    capacity.device_bytes = ResourceAmount::Known(100);
                    available.host_bytes = ResourceAmount::Known(96);
                    available.device_bytes = ResourceAmount::Known(85);
                    first_resources.host_bytes = ResourceAmount::Known(4);
                    first_resources.device_bytes = ResourceAmount::Known(10);
                    second_resources.host_bytes = ResourceAmount::Known(96);
                    second_resources.device_bytes = ResourceAmount::Known(85);
                    JobResourceObservation::new(4, 15)
                }
            };
            first_resources.kv_bytes = ResourceAmount::Known(2);
            first_resources.temporary_bytes = ResourceAmount::Known(3);
            let first_spec = JobSpec {
                resources: first_resources,
                ..job("materialized")
            };
            let second_spec = JobSpec {
                resources: second_resources,
                ..job("fitting")
            };

            let pending_provider = Arc::new(MutableCapacityProvider::new(capacity));
            pending_provider.set_available(available);
            let pending_coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
                backend,
                2,
                4,
                Arc::new(ResourceAuthority::new(pending_provider)),
            ));
            let pending = pending_coordinator.admit(first_spec.clone()).await.unwrap();
            assert!(matches!(
                pending_coordinator.admit(second_spec.clone()).await,
                Err(Error::Overloaded(_))
            ));
            drop(pending);

            let provider = Arc::new(MutableCapacityProvider::new(capacity));
            provider.set_available(available);
            let coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
                backend,
                2,
                4,
                Arc::new(ResourceAuthority::new(provider)),
            ));
            let first = coordinator
                .admit_observed(first_spec, observation)
                .await
                .unwrap();
            let second = coordinator.admit(second_spec).await.unwrap();
            drop((second, first));
        }
    }

    #[tokio::test]
    async fn initial_materialization_is_atomic_with_live_headroom_admission() {
        for backend in [BackendKind::Cpu, BackendKind::Metal, BackendKind::Cuda] {
            let mut capacity = ResourceVector::zero();
            let mut available = ResourceVector::zero();
            let mut resources = ResourceVector::zero();
            let observation = match backend {
                BackendKind::Cpu => {
                    capacity.host_bytes = ResourceAmount::Known(100);
                    available.host_bytes = ResourceAmount::Known(85);
                    resources.host_bytes = ResourceAmount::Known(100);
                    JobResourceObservation::new(10, 5)
                }
                BackendKind::Metal => {
                    capacity.unified_bytes = ResourceAmount::Known(100);
                    available.unified_bytes = ResourceAmount::Known(85);
                    resources.unified_bytes = ResourceAmount::Known(100);
                    JobResourceObservation::new(10, 5)
                }
                BackendKind::Cuda => {
                    capacity.host_bytes = ResourceAmount::Known(100);
                    capacity.device_bytes = ResourceAmount::Known(100);
                    available.host_bytes = ResourceAmount::Known(96);
                    available.device_bytes = ResourceAmount::Known(85);
                    resources.host_bytes = ResourceAmount::Known(100);
                    resources.device_bytes = ResourceAmount::Known(100);
                    JobResourceObservation::new(4, 15)
                }
            };
            let spec = JobSpec {
                resources,
                ..job("preexisting-input")
            };

            let pending_provider = Arc::new(MutableCapacityProvider::new(capacity));
            pending_provider.set_available(available);
            let pending_coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
                backend,
                2,
                4,
                Arc::new(ResourceAuthority::new(pending_provider)),
            ));
            assert!(matches!(
                pending_coordinator.admit(spec.clone()).await,
                Err(Error::Overloaded(_))
            ));

            let observed_provider = Arc::new(MutableCapacityProvider::new(capacity));
            observed_provider.set_available(available);
            let observed_coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
                backend,
                2,
                4,
                Arc::new(ResourceAuthority::new(observed_provider)),
            ));
            let lease = observed_coordinator
                .admit_observed(spec, observation)
                .await
                .unwrap();
            drop(lease);
        }
    }

    #[tokio::test]
    async fn job_observation_cannot_expand_immutable_authorization() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let invalid = coordinator
            .admit_observed(
                job("invalid-initial"),
                JobResourceObservation::host(65 * 1024 * 1024),
            )
            .await;
        assert!(matches!(invalid, Err(Error::InvalidInput(_))));
        assert_eq!(coordinator.snapshot().active_jobs, 0);
        assert_eq!(coordinator.resource_authority().snapshot().reservations, 0);

        let job = coordinator.admit(job("immutable-update")).await.unwrap();

        let error = job
            .record_materialized_usage(JobResourceObservation::host(65 * 1024 * 1024))
            .unwrap_err();
        let Error::InferenceError(message) = error else {
            panic!("materialization overflow must remain an inference error");
        };
        assert!(message.contains("request_id=\"immutable-update\""));
        assert!(message.contains("backend=Cpu"));
        assert!(message.contains("exceeded_domains=[\"host_bytes\"]"));
        assert_eq!(
            job.spec.resources.host_bytes,
            ResourceAmount::Known(64 * 1024 * 1024)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn blocking_stage_deadline_keeps_tokio_responsive_and_retains_leases() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let mut spec = job("blocking-deadline");
        spec.deadline = Some(Instant::now() + std::time::Duration::from_millis(250));
        let job = coordinator.admit(spec).await.unwrap();
        let runner_job = job.clone();
        drop(job);
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let task_release = release.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let task_coordinator = coordinator.clone();
        let runner = tokio::spawn(async move {
            task_coordinator
                .run_blocking_stage(&runner_job, move || {
                    let _ = started_tx.send(());
                    let (lock, wake) = &*task_release;
                    let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                    while !*released {
                        released = wake
                            .wait(released)
                            .unwrap_or_else(|poison| poison.into_inner());
                    }
                    Ok(())
                })
                .await
        });

        started_rx.await.unwrap();
        let heartbeat = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            tokio::time::sleep(std::time::Duration::from_millis(5)),
        )
        .await;
        let result = tokio::time::timeout(std::time::Duration::from_secs(1), runner).await;
        let while_blocked = coordinator.snapshot();

        {
            let (lock, wake) = &*release;
            *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
            wake.notify_all();
        }
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while coordinator.snapshot().active_executions != 0
                || coordinator.snapshot().active_jobs != 0
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        assert!(heartbeat.is_ok());
        assert!(matches!(result, Ok(Ok(Err(Error::Timeout(_))))));
        assert_eq!(while_blocked.active_executions, 1);
        assert_eq!(while_blocked.active_jobs, 1);
        assert_eq!(coordinator.snapshot().expired_total, 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn host_blocking_work_does_not_consume_device_execution_capacity() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let host_job = coordinator.admit(job("host-work")).await.unwrap();
        let device_job = coordinator.admit(job("device-work")).await.unwrap();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let task_release = release.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let task_coordinator = coordinator.clone();
        let task_job = host_job.clone();
        let host = tokio::spawn(async move {
            task_coordinator
                .run_host_blocking_stage(&task_job, move || {
                    let _ = started_tx.send(());
                    let (lock, wake) = &*task_release;
                    let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                    while !*released {
                        released = wake
                            .wait(released)
                            .unwrap_or_else(|poison| poison.into_inner());
                    }
                    Ok(())
                })
                .await
        });

        started_rx.await.unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 0);
        tokio::time::timeout(
            Duration::from_millis(100),
            coordinator.run_blocking_stage(&device_job, || Ok(())),
        )
        .await
        .expect("device work should not wait for host preparation")
        .unwrap();
        assert_eq!(coordinator.snapshot().active_executions, 0);

        let (lock, wake) = &*release;
        *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
        host.await.unwrap().unwrap();
        drop((host_job, device_job));
        assert_eq!(coordinator.snapshot().active_jobs, 0);
    }

    /// Two requests prepare at once beside a device capacity of one (every
    /// Metal and CUDA coordinator, and a serial CPU one): preparation is host
    /// work with its own lane.
    #[tokio::test]
    async fn requests_prepare_concurrently_beside_one_device_slot() {
        assert!(host_preparation_capacity(1) >= 2);
        assert!(host_preparation_capacity(1) <= 8);
        assert_eq!(host_preparation_capacity(16), 16);
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let first = coordinator.admit(job("prepare-1")).await.unwrap();
        let second = coordinator.admit(job("prepare-2")).await.unwrap();
        // Each stage waits (bounded) until both are inside at once.
        let inside = Arc::new((Mutex::new(0usize), Condvar::new()));
        let run = |job: JobLease| {
            let coordinator = coordinator.clone();
            let inside = inside.clone();
            tokio::spawn(async move {
                coordinator
                    .run_host_blocking_stage(&job, move || {
                        let (count, changed) = &*inside;
                        let mut count = count.lock().unwrap_or_else(|poison| poison.into_inner());
                        *count += 1;
                        changed.notify_all();
                        let (count, _) = changed
                            .wait_timeout_while(count, Duration::from_secs(2), |count| *count < 2)
                            .unwrap_or_else(|poison| poison.into_inner());
                        Ok(*count >= 2)
                    })
                    .await
            })
        };
        let (first, second) = (run(first), run(second));
        assert!(first.await.unwrap().unwrap(), "first preparation ran alone");
        assert!(
            second.await.unwrap().unwrap(),
            "second preparation ran alone"
        );
    }

    /// P1V-2: a stage reservation refused memory another job holds waits and
    /// succeeds once that job gives it back. It fails, saying how long it
    /// waited, only when the wait runs out, and other errors are not retried.
    #[tokio::test]
    async fn held_capacity_refusals_wait_for_memory_to_free() {
        let provider = cuda_provider(1_000, 1_000);
        let authority = Arc::new(ResourceAuthority::new(provider));
        let coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
            BackendKind::Cuda,
            1,
            4,
            authority.clone(),
        ));
        let mut spec = job("waits-for-capacity");
        spec.resources = cuda_resources(100, 0);
        let job = coordinator.admit(spec).await.unwrap();
        let held = authority
            .reserve(
                ReservationOwner::new(ReservationClass::Request, "other-job"),
                cuda_resources(800, 0),
            )
            .unwrap();
        let workspace = JobResourceObservation::host(500);
        let reserve = || coordinator.reserve_stage_workspace(&job, "stage", workspace);
        let refusal = reserve().unwrap_err();
        assert!(
            crate::engine::resources::is_held_capacity_refusal(&refusal),
            "{refusal}"
        );

        let exhausted = wait_for_held_capacity(Duration::ZERO, || async { reserve() }).await;
        assert!(
            matches!(&exhausted, Err(Error::Overloaded(message))
                if message.contains("still refused after waiting")),
            "{exhausted:?}"
        );
        let attempts = AtomicUsize::new(0);
        let cancelled = wait_for_held_capacity(Duration::from_secs(60), || {
            attempts.fetch_add(1, Ordering::SeqCst);
            async { Err::<(), _>(Error::Cancelled("cancelled".to_string())) }
        })
        .await;
        assert!(matches!(cancelled, Err(Error::Cancelled(_))));
        assert_eq!(attempts.load(Ordering::SeqCst), 1);

        let attempts = Arc::new(AtomicUsize::new(0));
        let waiter = tokio::spawn({
            let coordinator = coordinator.clone();
            let job = job.clone();
            let attempts = attempts.clone();
            async move {
                wait_for_held_capacity(Duration::from_secs(60), || {
                    attempts.fetch_add(1, Ordering::SeqCst);
                    let lease = coordinator.reserve_stage_workspace(&job, "stage", workspace);
                    async move { lease }
                })
                .await
                .map(drop)
            }
        });
        // Free the memory only once the waiter has been refused.
        tokio::time::timeout(Duration::from_secs(10), async {
            while attempts.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        drop(held);
        tokio::time::timeout(Duration::from_secs(30), waiter)
            .await
            .expect("the waiter succeeds once memory frees")
            .unwrap()
            .unwrap();
        assert!(attempts.load(Ordering::SeqCst) >= 2);
    }

    /// PIPE-7: a cancelled job runs no further stage. The stage after the
    /// cancel never runs, neither does one that was waiting for the device
    /// when the cancel arrived, and the job's leases are released.
    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_job_runs_no_further_stage() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let cancellation = JobCancellation::new();
        let pipeline = coordinator
            .admit(job("cancelled-pipeline"))
            .await
            .unwrap()
            .with_cancellation(cancellation.clone());
        let stages = Arc::new(AtomicUsize::new(0));
        let stage = |stages: &Arc<AtomicUsize>| {
            let stages = stages.clone();
            move || {
                stages.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        };
        coordinator
            .run_host_blocking_stage(&pipeline, stage(&stages))
            .await
            .unwrap();
        coordinator
            .run_blocking_stage(&pipeline, stage(&stages))
            .await
            .unwrap();
        assert_eq!(stages.load(Ordering::SeqCst), 2);

        // Another job holds the only device permit, so the pipeline's next
        // chunk waits for it while the cancel arrives.
        let holder = coordinator.admit(job("device-holder")).await.unwrap();
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let task_release = release.clone();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let held = tokio::spawn({
            let coordinator = coordinator.clone();
            let holder = holder.clone();
            async move {
                coordinator
                    .run_blocking_stage(&holder, move || {
                        let _ = started_tx.send(());
                        let (lock, wake) = &*task_release;
                        let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                        while !*released {
                            released = wake
                                .wait(released)
                                .unwrap_or_else(|poison| poison.into_inner());
                        }
                        Ok(())
                    })
                    .await
            }
        });
        started_rx.await.unwrap();
        let waiting = tokio::spawn({
            let coordinator = coordinator.clone();
            let pipeline = pipeline.clone();
            let next_chunk = stage(&stages);
            async move { coordinator.run_blocking_stage(&pipeline, next_chunk).await }
        });
        tokio::task::yield_now().await;
        cancellation.cancel();
        {
            let (lock, wake) = &*release;
            *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
            wake.notify_all();
        }
        held.await.unwrap().unwrap();
        assert!(matches!(waiting.await.unwrap(), Err(Error::Cancelled(_))));
        let later = coordinator
            .run_host_blocking_stage(&pipeline, stage(&stages))
            .await;
        assert!(matches!(later, Err(Error::Cancelled(_))), "{later:?}");
        assert_eq!(stages.load(Ordering::SeqCst), 2);

        drop((pipeline, holder));
        assert_eq!(coordinator.snapshot().active_jobs, 0);
        assert_eq!(coordinator.snapshot().active_executions, 0);
    }

    #[test]
    fn queued_blocking_stage_rechecks_deadline_before_calling_model_work() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            let blocker_release = Arc::new((Mutex::new(false), Condvar::new()));
            let task_release = blocker_release.clone();
            let (blocker_started_tx, blocker_started_rx) = tokio::sync::oneshot::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                let _ = blocker_started_tx.send(());
                let (lock, wake) = &*task_release;
                let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                while !*released {
                    released = wake
                        .wait(released)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
            });
            blocker_started_rx.await.unwrap();

            let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
            let mut spec = job("queued-blocking-deadline");
            spec.deadline = Some(Instant::now() + std::time::Duration::from_millis(50));
            let job = coordinator.admit(spec).await.unwrap();
            let runner_job = job.clone();
            drop(job);
            let called = Arc::new(AtomicUsize::new(0));
            let task_called = called.clone();
            let task_coordinator = coordinator.clone();
            let runner = tokio::spawn(async move {
                task_coordinator
                    .run_blocking_stage(&runner_job, move || {
                        task_called.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    })
                    .await
            });

            let result = tokio::time::timeout(std::time::Duration::from_secs(1), runner)
                .await
                .unwrap()
                .unwrap();
            let while_queued = coordinator.snapshot();
            {
                let (lock, wake) = &*blocker_release;
                *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
                wake.notify_all();
            }
            blocker.await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(1), async {
                while coordinator.snapshot().active_executions != 0
                    || coordinator.snapshot().active_jobs != 0
                {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();

            assert!(matches!(result, Err(Error::Timeout(id)) if id == "queued-blocking-deadline"));
            assert_eq!(while_queued.active_executions, 1);
            assert_eq!(while_queued.active_jobs, 1);
            assert_eq!(called.load(Ordering::Relaxed), 0);
            assert_eq!(coordinator.snapshot().expired_total, 1);
        });
    }

    /// B2: direct inference stages run on the device thread, and a panic
    /// there still poisons the runtime.
    #[tokio::test]
    async fn blocking_inference_runs_on_the_device_thread() {
        let device = DeviceThread::for_location(DeviceLocation::Cpu).expect("device thread");
        let coordinator = Arc::new(
            InferenceCoordinator::new(BackendKind::Cpu, 1, 4).with_device_thread_for_test(device),
        );
        let admitted = coordinator.admit(job("device-thread-stage")).await.unwrap();
        let thread = coordinator
            .run_blocking_stage(&admitted, || {
                Ok(std::thread::current().name().map(str::to_string))
            })
            .await
            .expect("stage");
        assert_eq!(thread.as_deref(), Some("izwi-device-cpu-0"));
        drop(admitted);

        let panicking = coordinator.admit(job("device-thread-panic")).await.unwrap();
        let result = coordinator
            .run_blocking_stage::<(), _>(&panicking, || panic!("device stage panic"))
            .await;
        assert!(matches!(
            result,
            Err(Error::InferenceError(message))
                if message.contains("blocking inference task failed")
        ));
        assert!(coordinator.snapshot().poisoned);
    }

    #[tokio::test]
    async fn blocking_stage_maps_worker_panics_and_releases_execution() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let admitted = coordinator.admit(job("blocking-panic")).await.unwrap();

        let result = coordinator
            .run_blocking_stage::<(), _>(&admitted, || panic!("test blocking panic"))
            .await;

        assert!(matches!(
            result,
            Err(Error::InferenceError(message))
                if message.contains("blocking inference task failed")
        ));
        assert_eq!(coordinator.snapshot().active_executions, 0);
        assert!(coordinator.snapshot().poisoned);
        drop(admitted);
        assert_eq!(coordinator.snapshot().active_jobs, 0);
        assert!(matches!(
            coordinator.admit(job("after-blocking-panic")).await,
            Err(Error::Overloaded(message)) if message.contains("poisoned")
        ));
    }

    #[tokio::test]
    async fn timed_out_blocking_panic_still_poisons_the_detached_runtime() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let mut spec = job("detached-blocking-panic");
        spec.deadline = Some(Instant::now() + Duration::from_millis(5));
        let admitted = coordinator.admit(spec).await.unwrap();

        let result = coordinator
            .run_blocking_stage::<(), _>(&admitted, || {
                std::thread::sleep(Duration::from_millis(25));
                panic!("detached blocking panic")
            })
            .await;
        assert!(matches!(result, Err(Error::Timeout(_))));

        tokio::time::timeout(Duration::from_secs(1), async {
            while !coordinator.snapshot().poisoned {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("detached post-entry panic did not poison the runtime");
        assert!(matches!(
            coordinator.admit(job("after-detached-panic")).await,
            Err(Error::Overloaded(message)) if message.contains("poisoned")
        ));
    }

    #[tokio::test]
    async fn ordering_wait_timeout_is_counted_once_with_request_identity() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let held = gate.clone().lock_owned().await;
        let mut spec = job("ordering-deadline");
        spec.deadline = Some(Instant::now() + std::time::Duration::from_millis(20));
        let job = coordinator.admit(spec).await.unwrap();

        let result = coordinator.acquire_job_ordering(&job, gate).await;

        assert!(matches!(result, Err(Error::Timeout(id)) if id == "ordering-deadline"));
        assert_eq!(coordinator.snapshot().expired_total, 1);
        drop(held);
    }

    #[tokio::test]
    async fn expired_atomic_stage_retains_execution_until_physical_work_finishes() {
        let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
        let mut spec = job("atomic");
        spec.deadline = Some(Instant::now() + std::time::Duration::from_millis(5));
        let job = coordinator.admit(spec).await.unwrap();
        let running = {
            let coordinator = coordinator.clone();
            tokio::spawn(async move {
                coordinator
                    .run_stage(&job, async {
                        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                        Ok(())
                    })
                    .await
            })
        };
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert_eq!(coordinator.snapshot().active_executions, 1);
        assert!(matches!(running.await.unwrap(), Err(Error::Timeout(_))));
        assert_eq!(coordinator.snapshot().active_executions, 0);
    }

    #[tokio::test]
    async fn observed_request_capacity_policy_is_backend_aware() {
        const PHYSICAL_CAPACITY: u64 = 12_713_115_648;
        const AUTHORIZATION: u64 = 67_112_288;
        const INPUT_BYTES: u64 = 428;
        const EXPECTED_PENDING: u64 = 67_111_860;

        let guarded_metal_provider =
            provider_for_location(DeviceLocation::Metal { gpu_id: 99 }, PHYSICAL_CAPACITY);
        guarded_metal_provider.set_available(resources_for_location(
            DeviceLocation::Metal { gpu_id: 99 },
            EXPECTED_PENDING - 1,
        ));
        let guarded_metal = Arc::new(InferenceCoordinator::with_resource_authority(
            BackendKind::Metal,
            1,
            4,
            Arc::new(ResourceAuthority::new(guarded_metal_provider.clone())),
        ));
        let guarded_spec = || JobSpec {
            resources: resources_for_location(DeviceLocation::Metal { gpu_id: 99 }, AUTHORIZATION),
            ..job("reported-arithmetic-control")
        };
        // The pending claim is the authorization less the observed input:
        // one byte short of it is refused, exactly it is admitted.
        let guarded_error = guarded_metal
            .admit_observed(guarded_spec(), JobResourceObservation::host(INPUT_BYTES))
            .await
            .unwrap_err()
            .to_string();
        assert!(guarded_error.contains("insufficient live memory"));
        guarded_metal_provider.set_available(resources_for_location(
            DeviceLocation::Metal { gpu_id: 99 },
            EXPECTED_PENDING,
        ));
        drop(
            guarded_metal
                .admit_observed(guarded_spec(), JobResourceObservation::host(INPUT_BYTES))
                .await
                .unwrap(),
        );

        for (backend, location) in [
            (BackendKind::Cpu, DeviceLocation::Cpu),
            (BackendKind::Metal, DeviceLocation::Metal { gpu_id: 0 }),
            (BackendKind::Cuda, DeviceLocation::Cuda { gpu_id: 0 }),
        ] {
            let provider = provider_for_location(location, PHYSICAL_CAPACITY);
            provider.set_available(resources_for_location(location, 0));
            let registry = ResourceAuthorityRegistry::default();
            let authority = registry.authority_for(location, provider).unwrap();
            let coordinator = Arc::new(InferenceCoordinator::with_resource_authority(
                backend, 1, 4, authority,
            ));
            let mut resources = resources_for_location(location, AUTHORIZATION);
            if backend == BackendKind::Cuda {
                resources.host_bytes = ResourceAmount::Known(INPUT_BYTES);
            }
            let spec = JobSpec {
                resources,
                ..job("reported-capacity-regression")
            };
            let result = coordinator
                .admit_observed(spec, JobResourceObservation::host(INPUT_BYTES))
                .await;

            match backend {
                BackendKind::Cpu | BackendKind::Metal => {
                    let lease = result.expect("shared-memory live capacity is advisory");
                    assert_eq!(coordinator.snapshot().reserved_memory_bytes, AUTHORIZATION);
                    assert_eq!(coordinator.snapshot().rejected_total, 0);
                    drop(lease);
                    assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
                }
                BackendKind::Cuda => {
                    let error = result.unwrap_err().to_string();
                    // The whole device authorization is pending (the
                    // observed input is host memory).
                    assert!(
                        error.contains("insufficient live GPU memory: needs 0.07 GB"),
                        "unexpected CUDA rejection: {error}"
                    );
                    assert_eq!(coordinator.snapshot().rejected_total, 1);
                    assert_eq!(coordinator.snapshot().reserved_memory_bytes, 0);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "fish_s2_preparation_tests.rs"]
mod fish_s2_preparation_tests;
#[cfg(test)]
#[path = "audio8_preparation_tests.rs"]
mod audio8_preparation_tests;

#[cfg(test)]
#[path = "tts_prepared_artifact_admission_tests.rs"]
mod tts_prepared_artifact_admission_tests;
