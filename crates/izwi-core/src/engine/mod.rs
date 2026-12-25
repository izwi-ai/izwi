//! Production-ready inference engine following vLLM architecture patterns.
//!
//! This module implements a high-throughput audio inference engine with:
//! - Request scheduling with FCFS/priority policies
//! - Continuous batching for improved throughput
//! - Paged KV-cache memory management
//! - Streaming output support
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────┐
//! │                         Engine                                   │
//! │  ┌──────────────┐  ┌───────────┐  ┌──────────────────────────┐ │
//! │  │   Request    │  │           │  │      Engine Core          │ │
//! │  │  Processor   │──│ Scheduler │──│  ┌────────────────────┐  │ │
//! │  │              │  │           │  │  │  Model Executor    │  │ │
//! │  └──────────────┘  └───────────┘  │  │  (Native Rust)     │  │ │
//! │                                    │  └────────────────────┘  │ │
//! │  ┌──────────────┐                 │  ┌────────────────────┐  │ │
//! │  │   Output     │◄────────────────│  │  KV Cache Manager  │  │ │
//! │  │  Processor   │                 │  └────────────────────┘  │ │
//! │  └──────────────┘                 └──────────────────────────┘ │
//! └─────────────────────────────────────────────────────────────────┘
//! ```

mod cache;
#[cfg(test)]
pub(crate) use cache::managed::{plan_managed_state_capacity, ManagedStateCapacityRequest};
pub(crate) use cache::managed::{CUDA_AUTOMATIC_ROWS_GUIDANCE, CUDA_EXPLICIT_ROWS_GUIDANCE};
mod config;
mod core;
pub(crate) use core::CudaResidentPool;
pub mod execution;
mod execution_group;
mod executor;
pub(crate) use executor::CUDA_DISPATCH_SCRATCH_BYTES_PER_ROW;
#[cfg(test)]
pub(crate) use executor::qwen3_asr_requires_long_form;
#[cfg(test)]
pub(crate) use executor::AsrChunkPlannerKind;
pub(crate) use executor::{
    asr_route_plan, asr_route_plan_scored, decode_request_audio_with_rate, timestamp_words_json,
    AsrChunkTranscription, AsrRouteCapabilities, ChunkedAsrRun, ChunkedAsrTranscription,
    NativeExecutor, PlannedAsrChunks,
};
pub mod metrics;
mod output;
mod request;
pub mod resources;
mod scheduler;
mod types;

pub(crate) use cache::invocation::{
    InvocationPagedKvCompletion, InvocationPagedKvLease, InvocationPagedKvPoolHandle,
    InvocationPagedKvPoolId,
};
pub(crate) use cache::invocation_tensor::{InvocationStaticAttentionLease, InvocationTensorLease};
#[cfg(test)]
pub(crate) use cache::{
    invocation::InvocationPagedKvPoolOwner, invocation_tensor::InvocationTensorPoolOwner,
    tensor_snapshots::tensor_snapshot_prefix_policy,
};

pub(crate) use cache::composite::{
    CompositeRetainedStateRuntimeIdV2, CompositeRetainedStateRuntimeV2,
};
#[cfg(test)]
pub(crate) use cache::managed::ManagedKvCacheManager;
pub(crate) use cache::managed::ManagedKvModelRuntime;
pub(crate) use cache::managed::StateFitReserve;
pub use cache::managed::{
    ManagedKvArenaRuntimeSnapshot, ManagedKvCoordinatorSnapshot, ManagedKvModelRuntimeSnapshot,
    ManagedKvOperationSnapshot, ManagedKvRuntimeSnapshot, ManagedKvRuntimeTotalsSnapshot,
};
#[cfg(test)]
pub(crate) use cache::physical::PhysicalStateManager;
pub(crate) use cache::physical::{RetainedTensorStateRuntimeIdV2, RetainedTensorStateRuntimeV2};
#[cfg(test)]
pub(crate) use cache::retained_static_attention::test_retained_static_runtime;
pub(crate) use cache::retained_static_attention::{
    RetainedStaticAttentionBatch, RetainedStaticAttentionRuntimeV2,
    RetainedStaticAttentionSequenceId,
};
pub use cache::telemetry::ManagedKvTelemetrySnapshot;
pub(crate) use config::backend_step_sizes;
pub(crate) use config::DEFAULT_KV_PAGE_TOKENS;
pub(crate) use config::resolve_backend_model_context;
pub(crate) use config::tts_explicit_output_limit;
pub use config::EngineCoreConfig;
pub use core::EngineCore;
pub(crate) use execution::{
    continuous_asr_host_workspace_per_row_bytes, continuous_asr_workspace_per_row_bytes,
    continuous_chat_workspace_per_row, ClockedStateProjection,
};
pub use execution::{
    AdapterAbiRevision, AdapterBindingKey, AdapterInstanceId, BatchBudget, BatchDispatch,
    BatchDispatchKind, BatchId, BatchKey, BatchLaneKey, CacheMode, CancellationGranularity,
    ClockedStateSelection, ClockedStateSpan, ConcurrencyClass, DeadlinePhase, DispatchState,
    ExecutionAdapterBinding, ExecutionCapabilities, ExecutionDisposition, ExecutionDomain,
    ExecutionFailure, ExecutionGroupId, ExecutionMode, ExecutionPlan, ExecutionProfile,
    ExecutionReport, ExecutionState, ExecutionTracker, FailureKind, FailureOrigin, FailureScope,
    FinishReason, HealthImpact, InputRange, ManagedCacheDomainReceipt,
    ManagedCacheDomainReservation, ManagedCacheReceipt, ManagedCacheReservation,
    ManagedClockedStateReceipt, ManagedClockedStateReservation, ManagedSessionGeneration,
    ManagedTensorStateReservation, MembershipSafePoint, ModelInstanceId, NativeBatchMode,
    OutcomeProvenance, OutputVisibility, PhysicalBatch, PhysicalBatchReport,
    PhysicalBatchRowReport, PhysicalLaunchPolicy, PlanId, PrefillMode, ReadyQuantum,
    RealtimeOperationId, RealtimePreparationMode, RealtimeStageOutcome, RealtimeSubphase,
    ReplayCapability, RetryDisposition, SequencePhase, SequenceRestartReason, SessionEpoch,
    SessionKey, StageDescriptor, StageId, StageProgressKind, StageShapePolicy, StageWorkSelector,
    StateDisposition, TerminalOutcome, WorkCost, WorkUnit, YieldReason,
};
pub use executor::{
    CacheReleaseOutcome, CacheReleaseReport, ExecutorOutput, ExecutorStepResult, ModelExecutor,
    ModelSessionResult, PhysicalBatchExecution, PhysicalDispatchError, PhysicalDispatchResult,
    WorkerConfig, REQUEST_DEADLINE_EXCEEDED,
};
pub use metrics::{
    engine_batch_metrics_snapshot, engine_metric_catalog,
    engine_physical_execution_metrics_snapshot, engine_request_parallel_batches_total,
    engine_stream_backpressure_total, engine_stream_metrics_snapshot,
    engine_tensor_batch_max_width, engine_tensor_batches_total, prometheus_engine_metric_name,
    prometheus_engine_metric_type, push_engine_histograms, EngineBatchMetricsSnapshot,
    EngineCapacityRefusal, EngineCapacityRefusalMetricsSnapshot, EngineRecentFailure,
    EngineDeadlinePhaseMetricsSnapshot, EngineDispatchPhase, EngineDispatchStateMetricsSnapshot,
    EngineDispatchWidthTime,
    EngineDurationMetricsSnapshot, EngineFailureOriginMetricsSnapshot, EngineMetricDescriptor,
    EnginePhysicalDeferMetricsSnapshot, EnginePhysicalDeferReason,
    EnginePhysicalExecutionMetricsSnapshot, EnginePhysicalExecutionMode,
    EnginePhysicalFallbackMetricsSnapshot, EnginePhysicalFallbackReason,
    EngineStreamMetricsSnapshot, EngineWorkspaceDomainMetricsSnapshot,
    EngineWorkspaceWaitMetricsSnapshot, EngineWorkspaceWaitOutcome, MetricsCollector,
    MetricsSnapshot, ENGINE_EXECUTOR_BATCH_WORKSPACE_BYTES_TOTAL,
    ENGINE_EXECUTOR_BATCH_WORKSPACE_DOMAIN_BYTES_TOTAL,
    ENGINE_EXECUTOR_CONTINUOUS_ENVELOPE_SCALAR_FALLBACKS_TOTAL,
    ENGINE_EXECUTOR_DEADLINE_PHASE_ROWS_TOTAL, ENGINE_EXECUTOR_DISPATCH_STATE_ROWS_TOTAL,
    ENGINE_EXECUTOR_FAILURE_ORIGIN_ROWS_TOTAL, ENGINE_EXECUTOR_MODEL_DECODE_CALLS_TOTAL,
    ENGINE_EXECUTOR_MODEL_SCALAR_ROW_DISPATCHES_TOTAL, ENGINE_EXECUTOR_MODEL_TENSOR_BATCHES_TOTAL,
    ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_MAX_WIDTH, ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_ROWS_TOTAL,
    ENGINE_EXECUTOR_MODEL_TENSOR_MULTIROW_CALLS_TOTAL, ENGINE_EXECUTOR_PHYSICAL_BATCHES_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_BATCH_CAPACITY_ROWS_TOTAL, ENGINE_EXECUTOR_PHYSICAL_BATCH_FILL_RATIO,
    ENGINE_EXECUTOR_PHYSICAL_BATCH_MATERIALIZED_ELEMENTS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_BATCH_MAX_WIDTH, ENGINE_EXECUTOR_PHYSICAL_BATCH_PADDING_RATIO,
    ENGINE_EXECUTOR_PHYSICAL_BATCH_REJECTIONS_TOTAL, ENGINE_EXECUTOR_PHYSICAL_BATCH_ROWS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_BATCH_USEFUL_ELEMENTS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_OBSERVATIONS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_MAX,
    ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_TOTAL, ENGINE_EXECUTOR_PHYSICAL_DEFERS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_COMPLETED_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_IN_FLIGHT,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_MAX_IN_FLIGHT,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_STARTED_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCH_OBSERVATIONS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_MAX, ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCH_WIDTH_DISPATCHES_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_DISPATCH_WIDTH_MICROS_TOTAL, ENGINE_EXECUTOR_PHYSICAL_EXECUTION_CAP,
    ENGINE_RESOURCES_LIVE_CAPACITY_REFUSALS_TOTAL, ENGINE_SCHEDULER_WORKSPACE_CAPPED_SESSIONS, ENGINE_EXECUTOR_PHYSICAL_EXECUTION_MODE,
    ENGINE_EXECUTOR_PHYSICAL_FALLBACKS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_OBSERVATIONS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_MAX,
    ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_TOTAL,
    ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_CURRENT_BYTES,
    ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES,
    ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_WAITS_TOTAL, ENGINE_EXECUTOR_REQUEST_PARALLEL_BATCHES_TOTAL,
    ENGINE_EXECUTOR_TENSOR_BATCHES_TOTAL, ENGINE_EXECUTOR_TENSOR_BATCH_CAPACITY_ROWS_TOTAL,
    ENGINE_EXECUTOR_TENSOR_BATCH_FILL_RATIO,
    ENGINE_EXECUTOR_TENSOR_BATCH_MATERIALIZED_ELEMENTS_TOTAL,
    ENGINE_EXECUTOR_TENSOR_BATCH_MAX_WIDTH, ENGINE_EXECUTOR_TENSOR_BATCH_PADDING_RATIO,
    ENGINE_EXECUTOR_TENSOR_BATCH_ROWS_TOTAL, ENGINE_EXECUTOR_TENSOR_BATCH_USEFUL_ELEMENTS_TOTAL,
    ENGINE_EXECUTOR_TENSOR_CONTINUOUS_BATCHES_TOTAL,
    ENGINE_EXECUTOR_TENSOR_CONTINUOUS_MULTIROW_BATCHES_TOTAL,
    ENGINE_EXECUTOR_TENSOR_STATIC_BATCHES_TOTAL, ENGINE_KV_CACHE_ALLOCATED_BLOCKS,
    ENGINE_KV_CACHE_EVICTIONS_TOTAL, ENGINE_KV_CACHE_FREE_BLOCKS,
    ENGINE_KV_CACHE_GPU_RESIDENT_BLOCKS, ENGINE_KV_CACHE_HITS_TOTAL,
    ENGINE_KV_CACHE_MEMORY_CAPACITY_BYTES, ENGINE_KV_CACHE_MEMORY_USED_BYTES,
    ENGINE_KV_CACHE_MISSES_TOTAL, ENGINE_KV_CACHE_UTILIZATION_RATIO, ENGINE_KV_DEMOTIONS_TOTAL,
    ENGINE_KV_HOST_PAGES, ENGINE_KV_PROMOTIONS_TOTAL, ENGINE_KV_PROMOTION_LATENCY_AVG_SECONDS,
    ENGINE_METRIC_CATALOG, ENGINE_SCHEDULER_INCREMENTAL_PREFILL_QUANTA_COMMITTED_TOTAL,
    ENGINE_SCHEDULER_INCREMENTAL_PREFILL_TOKENS_COMMITTED_TOTAL,
    ENGINE_SCHEDULER_MULTISPAN_PREFILL_REQUESTS_TOTAL, ENGINE_SCHEDULER_QUEUE_DEPTH,
    ENGINE_SCHEDULER_RUNNING_REQUESTS, ENGINE_SCHEDULER_STEP_TOKENS_TOTAL,
    ENGINE_STREAM_BACKPRESSURE_TOTAL, ENGINE_STREAM_CHECKPOINTS_COMMITTED_TOTAL,
    ENGINE_STREAM_CHECKPOINT_REJECTIONS_TOTAL, ENGINE_STREAM_DELIVERY_FAILURES_TOTAL,
};
pub use output::{AsrProgress, AsrProgressPhase, OutputProcessor, StreamingOutput};
pub use request::{
    AsrEngineInput, AsrTaskOptions, AsrTranscriptStyle, AudioChatEngineInput, ChatEngineInput, EngineAudioInput,
    EngineCoreRequest, EngineStreamPolicy, EngineTask, RealtimeAsrOperationAck,
    RealtimeAsrOperationKind, RequestProcessor, RequestStatus, TtsEngineInput, WorkloadClass,
};
pub(crate) use request::{
    KokoroPreparedText, Lfm3AudioReplySettings, StreamPacing, TtsGeneratedCodesSink,
};
pub use resources::{
    BatchWorkspaceLease, CapacitySource, MetalLoadAdmission, PhysicalCapacityProvider,
    PhysicalCapacitySnapshot, ReservationClass, ReservationId, ReservationOwner, ResourceAmount, ResourceAuthority,
    ResourceAuthoritySnapshot, ResourceEstimate, ResourceLease, ResourceLedger,
    ResourceReservation, ResourceVector,
};
pub(crate) use scheduler::LiveDemandBoard;
pub use scheduler::{ScheduleResult, Scheduler, SchedulerConfig, SchedulingPolicy};
pub use types::FinishReason as OutputFinishReason;
pub use types::{
    AudioOutput, EngineMetrics, EngineOutput, GenerationParams, LatencyBreakdown, Priority,
    RequestId, SequenceId, SpeechSamplingOptions, TaskType, TokenId, TokenLogprob, TopTokenLogprob,
};

use crate::error::{Error, Result};
use crate::model::ModelVariant;
use crate::models::architectures::lfm25_audio::model::Lfm25AudioPreparedAsrArtifact;
use crate::models::architectures::qwen3::asr::{Qwen3AsrAudioBatchRow, Qwen3AsrPreparedAudio};
use crate::models::architectures::vibevoice::asr::{
    VibeVoiceAsrPreparationDecision, VibeVoiceAsrPreparedArtifact,
};
use crate::models::architectures::whisper::asr::WhisperAudioBatchRow;
use crate::models::registry::{
    ChatModelLease, Lfm25AudioModelLease, ModelRegistry, NativeChatPreparedPrompt,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot, Mutex, Notify, RwLock, Semaphore};
use tracing::{debug, info, warn};

/// Main inference engine - the primary interface for audio generation.
///
/// The engine orchestrates all components and provides both synchronous
/// and asynchronous interfaces for inference.
struct RequestControl {
    session_epoch: SequenceId,
    cancellation: Arc<std::sync::atomic::AtomicBool>,
    model_variant: Option<ModelVariant>,
}

/// Opaque ownership fence for one exact Engine-managed realtime ASR session.
#[derive(Debug, Clone)]
pub(crate) struct RealtimeAsrSessionHandle {
    session: SessionKey,
    committed_outputs: Arc<Mutex<mpsc::Receiver<StreamingOutput>>>,
    operation_gate: Arc<Mutex<()>>,
}

impl RealtimeAsrSessionHandle {
    pub(crate) fn request_id(&self) -> &str {
        &self.session.request_id
    }
}

/// Awaitable proof that the exact realtime session has left both executor and
/// managed-cache ownership. Dropping a receipt does not cancel Core cleanup.
pub(crate) struct RealtimeAsrCleanupReceipt {
    confirmation: oneshot::Receiver<Result<()>>,
}

impl RealtimeAsrCleanupReceipt {
    pub(crate) async fn confirmed(self) -> Result<()> {
        self.confirmation.await.map_err(|_| {
            Error::InferenceError("Engine stopped before realtime ASR cleanup was confirmed".into())
        })?
    }
}

impl PartialEq for RealtimeAsrSessionHandle {
    fn eq(&self, other: &Self) -> bool {
        self.session == other.session
    }
}

impl Eq for RealtimeAsrSessionHandle {}

impl std::hash::Hash for RealtimeAsrSessionHandle {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.session.hash(state);
    }
}

struct CompletionMailbox {
    registration_id: u64,
    session_epoch: Option<SequenceId>,
    sender: oneshot::Sender<EngineOutput>,
}

struct CompletionRegistration<'a> {
    engine: &'a Engine,
    request_id: RequestId,
    registration_id: u64,
}

impl Drop for CompletionRegistration<'_> {
    fn drop(&mut self) {
        let session_epoch = {
            let mut mailboxes = self
                .engine
                .completion_mailboxes
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if mailboxes
                .get(&self.request_id)
                .is_some_and(|mailbox| mailbox.registration_id == self.registration_id)
            {
                mailboxes
                    .remove(&self.request_id)
                    .and_then(|mailbox| mailbox.session_epoch)
            } else {
                None
            }
        };
        let Some(session_epoch) = session_epoch else {
            return;
        };

        let session = SessionKey::new(self.request_id.clone(), session_epoch);
        if let Some(control) = self
            .engine
            .request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&self.request_id)
        {
            if control.session_epoch == session_epoch {
                control
                    .cancellation
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
        self.engine.wake_notify.notify_one();

        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let core = Arc::downgrade(&self.engine.core);
        let gates = self.engine.gates.clone();
        let controls = self.engine.request_controls.clone();
        let wake_notify = self.engine.wake_notify.clone();
        handle.spawn(async move {
            let initial_delay = {
                let _step = gates.engine().await;
                let Some(core) = core.upgrade() else {
                    return;
                };
                let mut core = core.write().await;
                if !core.abandon_request_session(&session).await {
                    return;
                }
                core.abandoned_session_cleanup_delay(&session)
            };

            {
                let mut controls = controls.lock().unwrap_or_else(|poison| poison.into_inner());
                if controls
                    .get(&session.request_id)
                    .is_some_and(|control| control.session_epoch == session.epoch)
                {
                    controls.remove(&session.request_id);
                }
            }
            wake_notify.notify_one();

            let mut retry_delay = initial_delay;
            while let Some(delay) = retry_delay {
                tokio::time::sleep(delay).await;
                let _step = gates.engine().await;
                retry_delay = {
                    let Some(core) = core.upgrade() else {
                        return;
                    };
                    let mut core = core.write().await;
                    core.retry_abandoned_session_cleanup(&session).await
                };
            }
        });
    }
}

/// Exact-session aborts waiting for the step gate's holder (SCH-F12). A
/// running step applies them as soon as their session has no in-flight
/// work, instead of the caller waiting for the whole step (an atomic job can
/// run for many seconds); whoever holds the gate next applies the rest.
#[derive(Default)]
struct PendingAborts {
    queue: std::sync::Mutex<Vec<(SessionKey, oneshot::Sender<bool>)>>,
    notify: Notify,
}

impl PendingAborts {
    /// Apply the queued aborts. The caller holds the step gate; `during_step`
    /// says its step is still executing, so a session with in-flight work
    /// keeps its abort queued for after the step.
    async fn apply(&self, core: &RwLock<EngineCore>, during_step: bool) {
        let queued = std::mem::take(&mut *self.queue.lock().unwrap_or_else(|p| p.into_inner()));
        if queued.is_empty() {
            return;
        }
        let mut deferred = Vec::new();
        {
            let mut core = core.write().await;
            for (session, reply) in queued {
                if during_step && core.has_in_flight_work(&session) {
                    deferred.push((session, reply));
                    continue;
                }
                let _ = reply.send(core.abort_request_session(&session).await);
            }
        }
        if !deferred.is_empty() {
            self.queue
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .extend(deferred);
        }
    }
}

/// Serializes prepare/execute/commit transactions against operations that
/// mutate engine state between steps (SCH-F12).
///
/// Without lane step drivers every step and every such operation holds the
/// engine gate exclusively: one global step gate. With lane step drivers a
/// lane's step holds the engine gate shared plus its lane's gate, so lanes
/// step concurrently and an operation scoped to one lane (an abort, a model
/// load or purge, a realtime operation) waits only for that lane's step.
/// Whole-engine operations still take the engine gate exclusively. A lane
/// gate is always taken after the shared engine gate and never alongside
/// another lane's gate.
#[derive(Clone)]
struct StepGates {
    engine: Arc<RwLock<()>>,
    lanes: Arc<std::sync::Mutex<HashMap<scheduler::ExecutionLane, Arc<Mutex<()>>>>>,
    per_lane: bool,
}

enum StepGuard {
    Exclusive {
        _engine: tokio::sync::OwnedRwLockWriteGuard<()>,
    },
    Shared {
        _engine: tokio::sync::OwnedRwLockReadGuard<()>,
        _lane: Option<tokio::sync::OwnedMutexGuard<()>>,
    },
}

impl StepGuard {
    /// Whether lanes may be mid-step while this guard is held.
    fn shared(&self) -> bool {
        matches!(self, Self::Shared { .. })
    }
}

impl StepGates {
    fn new(per_lane: bool) -> Self {
        Self {
            engine: Arc::new(RwLock::new(())),
            lanes: Arc::default(),
            per_lane,
        }
    }

    /// Hold the engine exclusively: no step of any lane runs meanwhile.
    async fn engine(&self) -> StepGuard {
        StepGuard::Exclusive {
            _engine: self.engine.clone().write_owned().await,
        }
    }

    /// Hold `scope`: one lane's gate with lane step drivers, else the
    /// engine exclusively.
    async fn scope(&self, scope: scheduler::LaneScope) -> StepGuard {
        let Some(lane) = scope.filter(|_| self.per_lane) else {
            return self.engine().await;
        };
        let gate = self
            .lanes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .entry(lane)
            .or_default()
            .clone();
        let shared = self.engine.clone().read_owned().await;
        StepGuard::Shared {
            _engine: shared,
            _lane: Some(gate.lock_owned().await),
        }
    }

    /// Hold every lane that serves `variant`: none (only excluding
    /// whole-engine operations) when no tracked request uses it, its lane
    /// when one does, and the engine exclusively when several do or
    /// without lane step drivers.
    async fn variant(&self, core: &RwLock<EngineCore>, variant: ModelVariant) -> StepGuard {
        if !self.per_lane {
            return self.engine().await;
        }
        let lanes = core.read().await.variant_lanes(variant);
        match lanes.as_slice() {
            [] => StepGuard::Shared {
                _engine: self.engine.clone().read_owned().await,
                _lane: None,
            },
            [lane] => self.scope(Some(*lane)).await,
            _ => self.engine().await,
        }
    }

    /// Hold the lane of `request_id`'s current session (the engine
    /// exclusively for an unknown request or without lane step drivers).
    async fn request(&self, core: &RwLock<EngineCore>, request_id: &RequestId) -> StepGuard {
        if !self.per_lane {
            return self.engine().await;
        }
        let lane = core.read().await.request_lane_scope(request_id);
        self.scope(lane).await
    }
}

#[derive(Default)]
struct DeliveryLaneState {
    lanes: HashMap<SessionKey, mpsc::UnboundedSender<LaneMessage>>,
    completed: std::collections::VecDeque<EngineOutput>,
}

#[derive(Default)]
struct LaneMessage {
    /// An incremental delivery task the lane waits for before anything
    /// queued after it.
    predecessor: Option<executor::IncrementalDeliveryTask>,
    delivery: Option<executor::CommittedStreamDelivery>,
    terminal: Option<EngineOutput>,
}

/// One session's ordered delivery task (see `enqueue_lane_delivery`).
struct DeliveryLane {
    session: SessionKey,
    deliveries: std::sync::Weak<std::sync::Mutex<DeliveryLaneState>>,
    core: std::sync::Weak<RwLock<EngineCore>>,
    controls: Arc<std::sync::Mutex<HashMap<RequestId, RequestControl>>>,
    gates: StepGates,
    wake_notify: Arc<Notify>,
    failure: Option<executor::StreamDeliveryFailure>,
}

impl DeliveryLane {
    async fn run(mut self, mut rx: mpsc::UnboundedReceiver<LaneMessage>) {
        let cancellation = self
            .controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&self.session.request_id)
            .filter(|control| control.session_epoch == self.session.epoch)
            .map(|control| control.cancellation.clone());
        let cancellation = cancellation.as_ref();
        let cancelled = || async move {
            match cancellation {
                Some(signal) => loop {
                    if signal.load(std::sync::atomic::Ordering::Acquire) {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                },
                None => std::future::pending::<()>().await,
            }
        };
        let text_timeout = crate::runtime::stream_slow_consumer_timeout();
        let mut merged = 0usize;
        let mut lookahead: Option<LaneMessage> = None;
        loop {
            let message = match lookahead.take() {
                Some(message) => message,
                None => tokio::select! {
                    message = rx.recv() => match message { Some(message) => message, None => break },
                    _ = tokio::time::sleep(std::time::Duration::from_millis(100)) => {
                        if !self.owns_session() {
                            if let Some(deliveries) = self.deliveries.upgrade() {
                                deliveries.lock().unwrap_or_else(|poison| poison.into_inner())
                                    .lanes.remove(&self.session);
                            }
                            break;
                        }
                        continue;
                    }
                },
            };
            if let Some(mut predecessor) = message.predecessor {
                let result = tokio::select! {
                    biased;
                    _ = cancelled() => {
                        predecessor.abort();
                        Err(executor::StreamDeliveryFailureKind::Cancelled)
                    }
                    joined = &mut predecessor => match joined {
                        Ok(result) => result,
                        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
                        Err(_) => Err(executor::StreamDeliveryFailureKind::Cancelled),
                    },
                };
                if let Err(kind) = result {
                    self.fail(kind).await;
                }
            }
            if let Some(mut delivery) = message.delivery {
                // Everything already queued behind this delivery goes out
                // with it, so a lagging reader receives merged text.
                while let Ok(next) = rx.try_recv() {
                    match next {
                        LaneMessage {
                            predecessor: None,
                            delivery: Some(later),
                            terminal: None,
                        } => {
                            if let Err(later) = delivery.absorb(later) {
                                lookahead = Some(LaneMessage {
                                    delivery: Some(later),
                                    ..LaneMessage::default()
                                });
                                break;
                            }
                        }
                        next => {
                            lookahead = Some(next);
                            break;
                        }
                    }
                }
                if self.failure.is_none() {
                    let result = tokio::select! {
                        biased;
                        _ = cancelled() => Err(executor::StreamDeliveryFailureKind::Cancelled),
                        result = delivery.deliver_coalesced(&mut merged, text_timeout) => result,
                    };
                    if let Err(kind) = result {
                        self.fail(kind).await;
                    }
                }
            }
            if let Some(terminal) = message.terminal {
                let mut outputs = vec![terminal];
                if let Some(failed) = self.failure.take() {
                    if let Some(core) = self.core.upgrade() {
                        let _step = self.gates.engine().await;
                        core.write()
                            .await
                            .reconcile_stream_delivery_failures(&mut outputs, vec![failed])
                            .await;
                    }
                }
                if let Some(deliveries) = self.deliveries.upgrade() {
                    let mut state = deliveries
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner());
                    state.lanes.remove(&self.session);
                    state.completed.extend(outputs);
                }
                // The terminal waits for the next step to route it.
                self.wake_notify.notify_one();
                break;
            }
        }
    }

    fn owns_session(&self) -> bool {
        self.controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&self.session.request_id)
            .is_some_and(|control| control.session_epoch == self.session.epoch)
    }

    /// Record the session's first delivery failure: cancel the request and
    /// reconcile its state now; the terminal output reports it later.
    async fn fail(&mut self, kind: executor::StreamDeliveryFailureKind) {
        if self.failure.is_some() {
            return;
        }
        let failed = executor::StreamDeliveryFailure {
            session: self.session.clone(),
            kind,
        };
        {
            let controls = self
                .controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if let Some(control) = controls
                .get(&self.session.request_id)
                .filter(|control| control.session_epoch == self.session.epoch)
            {
                control
                    .cancellation
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
        if let Some(core) = self.core.upgrade() {
            let _step = self.gates.engine().await;
            core.write()
                .await
                .reconcile_stream_delivery_failures(&mut Vec::new(), vec![failed.clone()])
                .await;
        }
        self.failure = Some(failed);
    }
}

pub struct Engine {
    /// Engine core handles the actual inference loop
    core: Arc<RwLock<EngineCore>>,
    /// Serializes one complete prepare/execute/commit transaction without
    /// keeping the mutable engine state locked during device execution.
    gates: StepGates,
    /// Request processor validates and preprocesses inputs
    request_processor: RequestProcessor,
    /// Configuration
    config: EngineCoreConfig,
    /// Loaded models used to prepare exact public chat prompts before admission.
    model_registry: Option<Arc<ModelRegistry>>,
    /// Bounds direct request preprocessing that runs outside Runtime admission.
    direct_request_preparation_permits: Arc<Semaphore>,
    /// Metrics collector
    metrics: Arc<RwLock<EngineMetrics>>,
    /// Event-driven wakeup for run-loop when new requests arrive.
    wake_notify: Arc<Notify>,
    /// Session-fenced cooperative cancellation signals available without the core lock.
    request_controls: Arc<std::sync::Mutex<HashMap<RequestId, RequestControl>>>,
    /// Exact-session terminal outputs for synchronous public callers.
    completion_mailboxes: Arc<std::sync::Mutex<HashMap<RequestId, CompletionMailbox>>>,
    delivery_lanes: Arc<std::sync::Mutex<DeliveryLaneState>>,
    pending_aborts: Arc<PendingAborts>,
    /// Distinguishes a cancelled registration from a later reuse of the public ID.
    next_completion_registration: std::sync::atomic::AtomicU64,
    /// The scheduler counts and KV snapshot telemetry last read, served while
    /// a step holds the core for writing so metrics never wait behind it.
    telemetry_cache: std::sync::Mutex<Option<EngineCoreTelemetry>>,
    /// The scheduler's live demand per lane, readable without the core lock.
    live_demand: Arc<scheduler::LiveDemandBoard>,
}

/// Scheduler counts and the managed-KV snapshot for telemetry.
#[derive(Debug, Clone)]
pub(crate) struct EngineCoreTelemetry {
    pub pending_requests: usize,
    pub running_requests: usize,
    pub kv_cache: ManagedKvRuntimeSnapshot,
    /// Read earlier, because a step held the core when telemetry asked.
    pub stale: bool,
}

/// Cloneable state for one owned engine transaction. The task holding this
/// context is intentionally detached from the caller's future so cancellation
/// cannot interrupt the prepare/execute/commit sequence.
struct OwnedStepContext {
    core: Arc<RwLock<EngineCore>>,
    gates: StepGates,
    metrics: Arc<RwLock<EngineMetrics>>,
    request_controls: Arc<std::sync::Mutex<HashMap<RequestId, RequestControl>>>,
    completion_mailboxes: Arc<std::sync::Mutex<HashMap<RequestId, CompletionMailbox>>>,
    delivery_lanes: Arc<std::sync::Mutex<DeliveryLaneState>>,
    wake_notify: Arc<Notify>,
    pending_aborts: Arc<PendingAborts>,
}

struct OwnedRunnerRecoveryGuard {
    core: Arc<RwLock<EngineCore>>,
    gates: StepGates,
    recovery: Option<execution_group::PreparedStepRecovery>,
    abort: tokio::task::AbortHandle,
}

impl OwnedRunnerRecoveryGuard {
    async fn recover_now(&mut self) {
        self.abort.abort();
        let Some(recovery) = self.recovery.take() else {
            return;
        };
        recovery.wait_for_task_drain().await;
        self.core
            .write()
            .await
            .rollback_in_flight_dispatches(recovery.batch_ids());
    }

    fn disarm(&mut self) {
        self.recovery = None;
    }
}

impl Drop for OwnedRunnerRecoveryGuard {
    fn drop(&mut self) {
        let Some(recovery) = self.recovery.take() else {
            return;
        };
        self.abort.abort();
        let core = self.core.clone();
        let gates = self.gates.clone();
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                recovery.wait_for_task_drain().await;
                // Every other cache mutation happens under the step gate; the
                // dropping step still holds it, so this waits for that step to
                // release it and then rolls back between steps instead of
                // racing the next step's prepare or commit.
                let _step = gates.engine().await;
                core.write()
                    .await
                    .rollback_in_flight_dispatches(recovery.batch_ids());
            });
        }
    }
}

impl OwnedStepContext {
    fn take_completion_sender(
        &self,
        session: &SessionKey,
    ) -> Option<oneshot::Sender<EngineOutput>> {
        let mut mailboxes = self
            .completion_mailboxes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let owns_session = mailboxes
            .get(&session.request_id)
            .is_some_and(|mailbox| mailbox.session_epoch == Some(session.epoch));
        owns_session
            .then(|| mailboxes.remove(&session.request_id))
            .flatten()
            .map(|mailbox| mailbox.sender)
    }

    fn cancel_failed_stream(&self, failure: &executor::StreamDeliveryFailure) {
        let controls = self
            .request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(control) = controls.get(&failure.session.request_id) {
            if control.session_epoch == failure.session.epoch {
                control
                    .cancellation
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    async fn commit_incremental_progress(
        &self,
        progress: request::FencedStreamProgress,
    ) -> std::result::Result<executor::CommittedStreamDelivery, executor::StreamDeliveryFailure>
    {
        let session = progress.session.clone();
        let res = {
            let mut core = self.core.write().await;
            core.commit_incremental_stream_progress(progress)
        };
        match res {
            Ok(delivery) => Ok(delivery),
            Err(error) => {
                warn!(
                    request_id = %session.request_id,
                    session_epoch = session.epoch,
                    error = %error,
                    "Rejecting invalid incremental stream progress"
                );
                Err(executor::StreamDeliveryFailure {
                    session,
                    kind: error.kind,
                })
            }
        }
    }

    fn record_stream_failure(
        &self,
        failure: executor::StreamDeliveryFailure,
        failures: &mut HashMap<SessionKey, executor::StreamDeliveryFailure>,
        deliveries: &mut executor::IncrementalStreamDeliveryWorkers,
    ) {
        self.cancel_failed_stream(&failure);
        deliveries.abandon_session(&failure.session);
        failures.entry(failure.session.clone()).or_insert(failure);
    }

    async fn enqueue_incremental_progress(
        &self,
        progress: request::FencedStreamProgress,
        failures: &mut HashMap<SessionKey, executor::StreamDeliveryFailure>,
        deliveries: &mut executor::IncrementalStreamDeliveryWorkers,
    ) {
        if failures.contains_key(&progress.session) {
            return;
        }
        let result = match self.commit_incremental_progress(progress).await {
            Ok(delivery) => deliveries.enqueue(delivery),
            Err(failure) => Err(failure),
        };
        if let Err(failure) = result {
            self.record_stream_failure(failure, failures, deliveries);
        }
    }

    async fn execute_prepared(
        &self,
        prepared: execution_group::PreparedEngineStep,
        defer_unregistered_terminal_ack: bool,
    ) -> Result<Vec<EngineOutput>> {
        let (progress_tx, mut progress_rx) = mpsc::channel(request::STREAM_PROGRESS_QUEUE_CAPACITY);
        let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
        let progress_budget =
            request::StreamProgressBudget::new(request::STREAM_PROGRESS_MAX_BUFFERED_BYTES);
        let recovery = prepared.recovery();
        let runner_registration = recovery.register_runner();
        let mut runner = tokio::spawn(async move {
            execution_group::ExecutionGroupRunner::execute(
                prepared,
                runner_registration,
                progress_tx,
                progress_budget,
                Some(completion_tx),
            )
            .await
        });
        let mut recovery_guard = OwnedRunnerRecoveryGuard {
            core: self.core.clone(),
            gates: self.gates.clone(),
            recovery: Some(recovery.clone()),
            abort: runner.abort_handle(),
        };
        let (mut deliveries, mut delivery_failures) =
            executor::IncrementalStreamDeliveryWorkers::new();
        let mut failures = HashMap::new();
        let mut progress_closed = false;
        let mut completion_closed = false;
        let mut delivery_failures_closed = false;
        let mut runner_finished = false;
        let mut fallback_batches = Vec::new();
        let mut completed_outputs = HashMap::<BatchId, Vec<EngineOutput>>::new();

        while !runner_finished || !completion_closed {
            tokio::select! {
                result = &mut runner, if !runner_finished => {
                    match result {
                        Ok(executed) => fallback_batches.extend(executed.batches),
                        Err(error) if error.is_panic() => {
                            recovery_guard.recover_now().await;
                            std::panic::resume_unwind(error.into_panic())
                        }
                        Err(error) => {
                            recovery_guard.recover_now().await;
                            return Err(Error::InferenceError(format!(
                                "execution group task was cancelled: {error}"
                            )));
                        }
                    }
                    runner_finished = true;
                }
                progress = progress_rx.recv(), if !progress_closed => {
                    match progress {
                        Some(progress) => {
                            self.enqueue_incremental_progress(
                                progress,
                                &mut failures,
                                &mut deliveries,
                            ).await;
                        }
                        None => progress_closed = true,
                    }
                }
                completion = completion_rx.recv(), if !completion_closed => {
                    match completion {
                        Some(batch) => {
                            let batch_id = batch.physical_batch.batch_id;
                            let outputs = self.commit_completed_dispatch(
                                batch,
                                &mut progress_rx,
                                &mut delivery_failures,
                                &mut failures,
                                &mut deliveries,
                                defer_unregistered_terminal_ack,
                            ).await?;
                            completed_outputs.insert(batch_id, outputs);
                        }
                        None => completion_closed = true,
                    }
                }
                failure = delivery_failures.recv(), if !delivery_failures_closed => {
                    match failure {
                        Some(failure) => self.record_stream_failure(
                            failure,
                            &mut failures,
                            &mut deliveries,
                        ),
                        None => delivery_failures_closed = true,
                    }
                }
                _ = self.pending_aborts.notify.notified() => {
                    self.pending_aborts.apply(&self.core, true).await;
                }
            }
        }

        for batch in fallback_batches {
            let batch_id = batch.physical_batch.batch_id;
            let outputs = self
                .commit_completed_dispatch(
                    batch,
                    &mut progress_rx,
                    &mut delivery_failures,
                    &mut failures,
                    &mut deliveries,
                    defer_unregistered_terminal_ack,
                )
                .await?;
            completed_outputs.insert(batch_id, outputs);
        }

        while let Some(progress) = progress_rx.recv().await {
            self.enqueue_incremental_progress(progress, &mut failures, &mut deliveries)
                .await;
        }
        self.adopt_incremental_deliveries(deliveries.detach().await);
        while let Ok(failure) = delivery_failures.try_recv() {
            self.cancel_failed_stream(&failure);
            failures.entry(failure.session.clone()).or_insert(failure);
        }

        // An empty prepared step can still own durable terminal outbox rows.
        let tail = {
            let mut core = self.core.write().await;
            core.commit_step(execution_group::ExecutedEngineStep {
                batches: Vec::new(),
            })
            .await?
        };
        let mut tail_outputs = self
            .deliver_and_route_committed(tail, defer_unregistered_terminal_ack)
            .await?;

        let mut outputs = Vec::new();
        for batch_id in recovery.batch_ids() {
            if let Some(mut batch_outputs) = completed_outputs.remove(batch_id) {
                outputs.append(&mut batch_outputs);
            }
        }
        for mut unordered in completed_outputs.into_values() {
            outputs.append(&mut unordered);
        }
        outputs.append(&mut tail_outputs);
        recovery_guard.disarm();
        Ok(outputs)
    }

    async fn commit_completed_dispatch(
        &self,
        batch: execution_group::ExecutedPhysicalBatch,
        progress_rx: &mut mpsc::Receiver<request::FencedStreamProgress>,
        delivery_failures: &mut mpsc::UnboundedReceiver<executor::StreamDeliveryFailure>,
        failures: &mut HashMap<SessionKey, executor::StreamDeliveryFailure>,
        deliveries: &mut executor::IncrementalStreamDeliveryWorkers,
        defer_unregistered_terminal_ack: bool,
    ) -> Result<Vec<EngineOutput>> {
        while let Ok(progress) = progress_rx.try_recv() {
            self.enqueue_incremental_progress(progress, failures, deliveries)
                .await;
        }
        let sessions = batch
            .results
            .iter()
            .map(|result| result.session.clone())
            .collect::<HashSet<_>>();
        self.adopt_incremental_deliveries(deliveries.detach_sessions(&sessions).await);
        while let Ok(failure) = delivery_failures.try_recv() {
            self.record_stream_failure(failure, failures, deliveries);
        }
        let dispatch_failures = failures
            .values()
            .filter(|failure| sessions.contains(&failure.session))
            .cloned()
            .collect::<Vec<_>>();
        let mut executed = execution_group::ExecutedEngineStep {
            batches: vec![batch],
        };
        executed.apply_stream_delivery_failures(&dispatch_failures);
        let (committed, deferred, executor) = {
            let mut core = self.core.write().await;
            let started = Instant::now();
            core.begin_deferring_release_cleanups();
            let committed = core.commit_step(executed).await;
            let (deferred, executor) = core.take_deferred_release_cleanups();
            metrics::record_engine_step_phase(metrics::EngineStepPhase::Commit, started.elapsed());
            (committed, deferred, executor)
        };
        let delivered = match committed {
            Ok(committed) => {
                self.deliver_and_route_committed(committed, defer_unregistered_terminal_ack)
                    .await
            }
            Err(error) => Err(error),
        };
        // Finished sessions' device cleanups run after delivery and outside
        // the core lock: each waits behind the dispatch the device is
        // running, and holding the core meanwhile stalled every stream's
        // delivery, new requests and metrics. The step gate stays held, so
        // this lane's next step still starts after them.
        if !deferred.is_empty() {
            let mut reports = Vec::with_capacity(deferred.len());
            for session in deferred {
                let report = executor.cleanup_session(&session).await;
                reports.push((session, report));
            }
            let mut core = self.core.write().await;
            for (session, report) in reports {
                core.finish_deferred_release_cleanup(&session, report);
            }
        }
        delivered
    }

    /// Keep incremental deliveries still waiting on a reader when their
    /// dispatch commits running ahead of everything else the session
    /// delivers, instead of failing them after a short barrier grace; their
    /// own backpressure deadline bounds them (EXE-F13).
    fn adopt_incremental_deliveries(
        &self,
        running: Vec<(SessionKey, executor::IncrementalDeliveryTask)>,
    ) {
        for (session, task) in running {
            self.enqueue_lane_delivery(
                session,
                LaneMessage {
                    predecessor: Some(task),
                    ..LaneMessage::default()
                },
            );
        }
    }

    /// Queue `message` on the session's delivery lane, starting the lane if
    /// needed. A lane delivers the session's committed outputs in order off
    /// the step gate: credited audio, outputs whose consumer was full when
    /// the step offered them, and incremental deliveries still waiting on a
    /// reader when their dispatch committed. Once a session has a lane, its
    /// later outputs and its terminal output follow through the same lane.
    fn enqueue_lane_delivery(&self, session: SessionKey, message: LaneMessage) {
        let mut state = self
            .delivery_lanes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !state.lanes.contains_key(&session) {
            let (tx, rx) = mpsc::unbounded_channel::<LaneMessage>();
            state.lanes.insert(session.clone(), tx);
            tokio::spawn(
                DeliveryLane {
                    session: session.clone(),
                    deliveries: Arc::downgrade(&self.delivery_lanes),
                    core: Arc::downgrade(&self.core),
                    controls: self.request_controls.clone(),
                    gates: self.gates.clone(),
                    wake_notify: self.wake_notify.clone(),
                    failure: None,
                }
                .run(rx),
            );
        }
        // Exact session identities prevent reuse from crossing epochs.
        if let Some(sender) = state.lanes.get(&session) {
            if let Err(error) = sender.send(message) {
                state.lanes.remove(&session);
                if let Some(mut terminal) = error.0.terminal {
                    terminal.error = Some("Committed stream delivery lane closed".into());
                    terminal.finish_reason = Some(OutputFinishReason::Error);
                    state.completed.push_back(terminal);
                }
                let controls = self
                    .request_controls
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                if let Some(control) = controls
                    .get(&session.request_id)
                    .filter(|control| control.session_epoch == session.epoch)
                {
                    control
                        .cancellation
                        .store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }
    }

    async fn deliver_and_route_committed(
        &self,
        committed: core::CommittedEngineStep,
        defer_unregistered_terminal_ack: bool,
    ) -> Result<Vec<EngineOutput>> {
        let started = Instant::now();
        let routed = self
            .route_committed(committed, defer_unregistered_terminal_ack)
            .await;
        metrics::record_engine_step_phase(metrics::EngineStepPhase::Deliver, started.elapsed());
        routed
    }

    async fn route_committed(
        &self,
        committed: core::CommittedEngineStep,
        defer_unregistered_terminal_ack: bool,
    ) -> Result<Vec<EngineOutput>> {
        let mut outputs = Vec::new();
        let mut failed_streams = Vec::new();
        for delivery in committed.stream_deliveries {
            let session = delivery.session.clone();
            let asynchronous = delivery.has_audio_credits()
                || self
                    .delivery_lanes
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .lanes
                    .contains_key(&session);
            if asynchronous {
                self.enqueue_lane_delivery(
                    session,
                    LaneMessage {
                        delivery: Some(delivery),
                        ..LaneMessage::default()
                    },
                );
                continue;
            }
            // The step gate never waits on a client (SCH-F10): whatever the
            // consumer cannot take now continues from the session's lane.
            match delivery.deliver_now() {
                executor::ImmediateDelivery::Delivered => {}
                executor::ImmediateDelivery::Failed(kind) => {
                    failed_streams.push(executor::StreamDeliveryFailure { session, kind });
                }
                executor::ImmediateDelivery::Blocked(rest) => self.enqueue_lane_delivery(
                    session,
                    LaneMessage {
                        delivery: Some(rest),
                        ..LaneMessage::default()
                    },
                ),
            }
        }
        for output in committed.outputs {
            let session = SessionKey::new(output.request_id.clone(), output.sequence_id);
            let deferred = output.is_finished
                && self
                    .delivery_lanes
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .lanes
                    .contains_key(&session);
            if deferred {
                self.enqueue_lane_delivery(
                    session,
                    LaneMessage {
                        terminal: Some(output),
                        ..LaneMessage::default()
                    },
                );
            } else {
                outputs.push(output);
            }
        }
        outputs.extend(
            self.delivery_lanes
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .completed
                .drain(..),
        );
        if !failed_streams.is_empty() {
            let mut core = self.core.write().await;
            core.reconcile_stream_delivery_failures(&mut outputs, failed_streams)
                .await;
        }

        let mut core = self.core.write().await;
        for output in outputs.iter().filter(|output| output.is_finished) {
            let session = SessionKey::new(output.request_id.clone(), output.sequence_id);
            let routed_to_mailbox = if let Some(sender) = self.take_completion_sender(&session) {
                let _ = sender.send(output.clone());
                true
            } else {
                false
            };
            if (routed_to_mailbox || !defer_unregistered_terminal_ack)
                && !core.acknowledge_terminal_output(&session)
            {
                warn!(
                    request_id = %session.request_id,
                    session_epoch = session.epoch,
                    "Terminal output had no matching delivery fence"
                );
            }
            let mut controls = self
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if controls
                .get(&output.request_id)
                .is_some_and(|control| control.session_epoch == output.sequence_id)
            {
                controls.remove(&output.request_id);
            }
        }
        Ok(outputs)
    }

    async fn run(
        self,
        defer_unregistered_terminal_ack: bool,
        scope: scheduler::LaneScope,
    ) -> Result<Vec<EngineOutput>> {
        let step = self.gates.scope(scope).await;
        self.pending_aborts.apply(&self.core, step.shared()).await;
        let prepared = {
            let mut core = self.core.write().await;
            let started = Instant::now();
            let prepared = core.prepare_step_for(scope).await?;
            metrics::record_engine_step_phase(metrics::EngineStepPhase::Prepare, started.elapsed());
            prepared
        };
        let outputs = match prepared {
            Some(prepared) => {
                self.execute_prepared(prepared, defer_unregistered_terminal_ack)
                    .await?
            }
            None => {
                self.deliver_and_route_committed(
                    core::CommittedEngineStep {
                        outputs: Vec::new(),
                        stream_deliveries: Vec::new(),
                    },
                    defer_unregistered_terminal_ack,
                )
                .await?
            }
        };

        // Keep every await before terminal dispatch. Once a completion sender
        // is notified, routing and exact-session acknowledgement finish
        // synchronously inside this owned transaction.
        {
            let mut metrics = self.metrics.write().await;
            metrics.total_steps += 1;
            metrics.requests_processed += outputs.len() as u64;
        }

        Ok(outputs)
    }
}

impl Engine {
    fn physical_execution_telemetry_mode(
        mode: crate::config::PhysicalExecutionMode,
    ) -> EnginePhysicalExecutionMode {
        match mode {
            crate::config::PhysicalExecutionMode::Serial => EnginePhysicalExecutionMode::Serial,
            crate::config::PhysicalExecutionMode::Shadow => EnginePhysicalExecutionMode::Shadow,
            crate::config::PhysicalExecutionMode::Concurrent => {
                EnginePhysicalExecutionMode::Concurrent
            }
        }
    }

    fn physical_execution_telemetry_policy(
        config: &EngineCoreConfig,
        admitted_capacity: Option<usize>,
    ) -> (EnginePhysicalExecutionMode, usize) {
        let capacity = config.resolved_physical_execution_capacity();
        (
            Self::physical_execution_telemetry_mode(config.physical_execution_mode),
            admitted_capacity
                .unwrap_or_else(|| capacity.physical_launch_limit.get())
                .max(1),
        )
    }

    fn queue_capacity_from_env(key: &str) -> Option<usize> {
        std::env::var(key)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|value| *value > 0)
    }

    pub(crate) fn streaming_queue_capacity(request: &EngineCoreRequest) -> usize {
        if let Some(capacity) = request.audio_stream_engine_queue_capacity {
            return capacity;
        }
        let default_capacity = match request.task_type {
            TaskType::TTS => 8usize,
            // Unified speech-to-speech emits bursty interleaved text and audio
            // chunks, so it needs a deeper queue than plain TTS.
            TaskType::SpeechToSpeech => 64usize,
            // ASR can emit per-character deltas in streaming mode.
            // Use a deeper default queue to absorb bursty decode emission.
            TaskType::ASR => 4096usize,
            TaskType::Chat => 64usize,
        };

        static AUDIO: crate::env::ReadOnce<Option<usize>> = crate::env::ReadOnce::new(|| {
            Engine::queue_capacity_from_env("IZWI_STREAM_AUDIO_QUEUE_CAPACITY")
        });
        static TEXT: crate::env::ReadOnce<Option<usize>> = crate::env::ReadOnce::new(|| {
            Engine::queue_capacity_from_env("IZWI_STREAM_TEXT_QUEUE_CAPACITY")
        });
        static ANY: crate::env::ReadOnce<Option<usize>> = crate::env::ReadOnce::new(|| {
            Engine::queue_capacity_from_env("IZWI_STREAM_QUEUE_CAPACITY")
        });
        let task_override = match request.task_type {
            TaskType::TTS | TaskType::SpeechToSpeech => AUDIO.get(),
            TaskType::ASR | TaskType::Chat => TEXT.get(),
        };

        task_override
            .or_else(|| ANY.get())
            .unwrap_or(default_capacity)
    }

    /// Create a new inference engine with the given configuration.
    pub fn new(config: EngineCoreConfig) -> Result<Self> {
        let worker_config = WorkerConfig::from(&config);
        Self::new_with_worker(config, worker_config)
    }

    /// Create a new inference engine with explicit worker configuration.
    pub fn new_with_worker(
        mut config: EngineCoreConfig,
        worker_config: WorkerConfig,
    ) -> Result<Self> {
        config.performance = config.performance.resolve_env()?;
        if let Some(registry) = &worker_config.model_registry {
            registry.performance().validate()?;
            if registry.performance() != &config.performance {
                return Err(Error::ConfigError(
                    "worker registry performance differs from engine configuration; construct the registry with new_with_performance and the engine's resolved policy".into(),
                ));
            }
        }
        // A missing registry selects the legacy direct TTS loader. Preserve it;
        // RuntimeService supplies its configured registry for managed chat loads.
        info!("Initializing inference engine");

        let model_registry = worker_config.model_registry.clone();
        let admitted_capacity = worker_config
            .physical_execution_admission
            .as_ref()
            .map(|admission| admission.capacity());
        let core = EngineCore::new_with_worker(config.clone(), worker_config)?;
        let (physical_execution_mode, effective_physical_execution_cap) =
            Self::physical_execution_telemetry_policy(&config, admitted_capacity);
        metrics::set_engine_effective_physical_execution(
            physical_execution_mode,
            effective_physical_execution_cap,
        );
        let request_processor = RequestProcessor::new(config.clone());
        let direct_request_preparation_capacity = config.max_batch_size.max(1);

        Ok(Self {
            live_demand: core.live_demand_board(),
            core: Arc::new(RwLock::new(core)),
            gates: StepGates::new(config.lane_step_drivers),
            request_processor,
            config,
            model_registry,
            direct_request_preparation_permits: Arc::new(Semaphore::new(
                direct_request_preparation_capacity,
            )),
            metrics: Arc::new(RwLock::new(EngineMetrics::default())),
            wake_notify: Arc::new(Notify::new()),
            request_controls: Arc::new(std::sync::Mutex::new(HashMap::new())),
            completion_mailboxes: Arc::new(std::sync::Mutex::new(HashMap::new())),
            delivery_lanes: Arc::new(std::sync::Mutex::new(DeliveryLaneState::default())),
            pending_aborts: Arc::new(PendingAborts::default()),
            next_completion_registration: std::sync::atomic::AtomicU64::new(1),
            telemetry_cache: std::sync::Mutex::new(None),
        })
    }

    fn register_completion_mailbox(
        &self,
        request_id: RequestId,
    ) -> Result<(CompletionRegistration<'_>, oneshot::Receiver<EngineOutput>)> {
        use std::collections::hash_map::Entry;
        use std::sync::atomic::Ordering;

        let registration_id = self
            .next_completion_registration
            .fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = oneshot::channel();
        let mut mailboxes = self
            .completion_mailboxes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match mailboxes.entry(request_id.clone()) {
            Entry::Occupied(_) => {
                return Err(crate::error::Error::InvalidInput(format!(
                    "Request {request_id} already has a completion waiter"
                )));
            }
            Entry::Vacant(entry) => {
                entry.insert(CompletionMailbox {
                    registration_id,
                    session_epoch: None,
                    sender,
                });
            }
        }
        drop(mailboxes);

        Ok((
            CompletionRegistration {
                engine: self,
                request_id,
                registration_id,
            },
            receiver,
        ))
    }

    fn bind_completion_mailbox(
        &self,
        request_id: &RequestId,
        registration_id: u64,
        session_epoch: SequenceId,
    ) {
        let mut mailboxes = self
            .completion_mailboxes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let mailbox = mailboxes
            .get_mut(request_id)
            .filter(|mailbox| mailbox.registration_id == registration_id)
            .expect("completion registration must remain live while its request is admitted");
        mailbox.session_epoch = Some(session_epoch);
    }

    fn resolve_generation_output(
        request_id: &RequestId,
        output: EngineOutput,
    ) -> Result<EngineOutput> {
        if output.request_id != *request_id {
            return Err(crate::error::Error::InferenceError(format!(
                "Completion mailbox for {request_id} received output for {}",
                output.request_id
            )));
        }
        if output.finish_reason == Some(types::FinishReason::Aborted) {
            return Err(crate::error::Error::Cancelled(request_id.clone()));
        }
        if let Some(err) = output.error.clone() {
            return Err(crate::error::Error::from_display(err));
        }
        Ok(output)
    }

    async fn prepare_direct_chat_request_with<F>(
        request: EngineCoreRequest,
        preparation_permits: Arc<Semaphore>,
        prepare: F,
    ) -> Result<EngineCoreRequest>
    where
        F: FnOnce(
                &EngineCoreRequest,
            ) -> Result<(
                Vec<TokenId>,
                Option<NativeChatPreparedPrompt>,
                Option<(ChatModelLease, usize)>,
            )> + Send
            + 'static,
    {
        if request.task_type != TaskType::Chat {
            return Ok(request);
        }
        if request.has_chat_execution_preparation() {
            request.validate_chat_execution_preparation()?;
            return Ok(request);
        }
        if !request.chat_config.media_inputs.is_empty() {
            return Err(Error::InvalidInput(
                "Direct Engine multimodal chat is not supported; use RuntimeService so media preparation is resource-admitted"
                    .to_string(),
            ));
        }
        let model_variant = request.model_variant.ok_or_else(|| {
            Error::InvalidInput(format!(
                "Chat request {} is missing a model variant for prompt preparation",
                request.id
            ))
        })?;
        if request
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(Error::Timeout(request.id.clone()));
        }

        let request_id = request.id.clone();
        let deadline = request.deadline;
        let acquire_permit = preparation_permits.acquire_owned();
        let permit = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                .await
                .map_err(|_| Error::Timeout(request_id.clone()))?,
            None => acquire_permit.await,
        }
        .map_err(|_| {
            Error::InferenceError("Direct chat preparation queue is unavailable".to_string())
        })?;

        let worker = tokio::task::spawn_blocking(move || -> Result<EngineCoreRequest> {
            // Keep the permit inside the blocking closure: timeout/cancellation
            // drops the JoinHandle but cannot stop native/tokenizer work already
            // running on Tokio's blocking pool.
            let _permit = permit;
            let mut request = request;
            let (prompt_tokens, prepared_chat_prompt, model) = prepare(&request)?;
            if let Some((model, context_limit)) = model {
                request.install_chat_execution_preparation_with_model(
                    model_variant,
                    prompt_tokens,
                    prepared_chat_prompt,
                    model,
                    context_limit,
                )?;
            } else {
                #[cfg(test)]
                request.install_chat_execution_preparation(
                    model_variant,
                    prompt_tokens,
                    prepared_chat_prompt,
                    4096,
                )?;
                #[cfg(not(test))]
                return Err(Error::InferenceError(format!(
                    "Chat request {} preparation did not retain its model instance",
                    request.id
                )));
            }
            Ok(request)
        });
        let prepared = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                .await
                .map_err(|_| Error::Timeout(request_id.clone()))?,
            None => worker.await,
        }
        .map_err(|join_error| {
            Error::InferenceError(format!(
                "Chat request {request_id} prompt preparation worker failed: {join_error}"
            ))
        })??;
        if prepared
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(Error::Timeout(prepared.id));
        }
        Ok(prepared)
    }

    async fn prepare_direct_non_chat_request_with<F>(
        request: EngineCoreRequest,
        preparation_permits: Arc<Semaphore>,
        prepare: F,
    ) -> Result<EngineCoreRequest>
    where
        F: FnOnce(EngineCoreRequest) -> Result<EngineCoreRequest> + Send + 'static,
    {
        debug_assert_ne!(request.task_type, TaskType::Chat);
        if request
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(Error::Timeout(request.id));
        }

        let request_id = request.id.clone();
        let deadline = request.deadline;
        let acquire_permit = preparation_permits.acquire_owned();
        let permit = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                .await
                .map_err(|_| Error::Timeout(request_id.clone()))?,
            None => acquire_permit.await,
        }
        .map_err(|_| {
            Error::InferenceError("Direct request preparation queue is unavailable".to_string())
        })?;

        let worker = tokio::task::spawn_blocking(move || {
            // A timed-out caller cannot cancel blocking work. Retain the permit
            // until the owned request and its validation scan are fully dropped.
            let _permit = permit;
            prepare(request)
        });
        let prepared = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                .await
                .map_err(|_| Error::Timeout(request_id.clone()))?,
            None => worker.await,
        }
        .map_err(|join_error| {
            Error::InferenceError(format!(
                "Direct request {request_id} preparation worker failed: {join_error}"
            ))
        })??;
        if prepared
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(Error::Timeout(prepared.id));
        }
        Ok(prepared)
    }

    async fn prepare_direct_non_chat_request_for_execution(
        &self,
        request: EngineCoreRequest,
    ) -> Result<EngineCoreRequest> {
        if request.task_type == TaskType::Chat {
            return Ok(request);
        }
        let max_seq_len = self.config.max_seq_len;
        let processor = RequestProcessor::new(self.config.clone());
        Self::prepare_direct_non_chat_request_with(
            request,
            self.direct_request_preparation_permits.clone(),
            move |mut request| {
                request.canonicalize_direct_payloads(max_seq_len)?;
                processor.process_canonicalized(request)
            },
        )
        .await
    }

    async fn prepare_chat_request_for_execution(
        &self,
        request: EngineCoreRequest,
    ) -> Result<EngineCoreRequest> {
        if request.task_type != TaskType::Chat {
            return Ok(request);
        }
        if request.has_chat_execution_preparation() {
            request.validate_chat_execution_preparation()?;
            return Ok(request);
        }
        if !request.chat_config.media_inputs.is_empty() {
            return Err(Error::InvalidInput(
                "Direct Engine multimodal chat is not supported; use RuntimeService so media preparation is resource-admitted"
                    .to_string(),
            ));
        }
        let registry = self.model_registry.clone().ok_or_else(|| {
            Error::InvalidInput(
                "Direct Engine chat requires a configured ModelRegistry with the routed model loaded"
                    .to_string(),
            )
        })?;
        let backend = self.config.backend;
        let configured_context_limit = self.config.max_seq_len;

        Self::prepare_direct_chat_request_with(
            request,
            self.direct_request_preparation_permits.clone(),
            move |request| {
                let variant = request.model_variant.ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "Chat request {} is missing a model variant for prompt preparation",
                        request.id
                    ))
                })?;
                let messages = request.chat_messages.as_deref().ok_or_else(|| {
                    Error::InvalidInput(format!("Chat request {} is missing messages", request.id))
                })?;
                let model = registry.blocking_get_chat(variant).ok_or_else(|| {
                    Error::ModelNotFound(format!("Chat model {variant} is not loaded"))
                })?;
                let context_limit =
                    registry
                        .effective_context(variant)
                        .unwrap_or(resolve_backend_model_context(
                            backend,
                            configured_context_limit,
                            model.max_context_tokens()?,
                        )?);
                let (prompt_tokens, prepared_chat_prompt) = model
                    .prepare_prompt_for_execution(messages, &request.chat_generation_config())?;
                Ok((
                    prompt_tokens,
                    prepared_chat_prompt,
                    Some((model, context_limit)),
                ))
            },
        )
        .await
    }

    async fn retain_incremental_model_identity(
        &self,
        mut request: EngineCoreRequest,
    ) -> Result<EngineCoreRequest> {
        let Some(registry) = self.model_registry.as_ref() else {
            return Ok(request);
        };
        let variant = request.model_variant.ok_or_else(|| {
            Error::InvalidInput(format!(
                "Request {} is missing a model variant for execution",
                request.id
            ))
        })?;

        match request.task_type {
            TaskType::ASR if variant.family() == crate::catalog::ModelFamily::Lfm25Audio => {
                let model = registry
                    .get_lfm25_audio_lease(variant)
                    .await
                    .ok_or_else(|| {
                        Error::ModelNotFound(format!(
                            "LFM2.5 Audio ASR model {variant} is not loaded"
                        ))
                    })?;
                if request.prepared_asr_execution_shape().is_none() {
                    let model_for_preparation = model.clone();
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct LFM2.5 Audio ASR preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &model_for_preparation.asr_route_capabilities(),
                            request.streaming,
                        );
                        if plan.requires_chunk_path() {
                            return Self::finalize_direct_lfm25_audio_asr_preparation(
                                request,
                                variant,
                                model_for_preparation,
                                samples,
                                sample_rate,
                                plan,
                                context_limit,
                                None,
                                None,
                            );
                        }

                        let envelope = model_for_preparation
                            .lfm25_audio_asr_preparation_resource_envelope(
                                samples.len(),
                                sample_rate,
                            )?;
                        let artifact = model_for_preparation
                            .prepare_lfm25_audio_asr_artifact(&samples, sample_rate)?;
                        let geometry = envelope.geometry;
                        if artifact.source_samples != geometry.source_samples
                            || artifact.source_sample_rate != geometry.source_sample_rate
                            || artifact.resampled_samples != geometry.resampled_samples
                            || artifact.effective_feature_frames
                                != geometry.effective_feature_frames
                            || artifact.audio_tokens != geometry.encoder_frames
                            || artifact.prompt_tokens != geometry.prompt_tokens
                            || artifact.materialized_tensor_elements
                                != geometry.materialized_tensor_elements
                            || artifact.retained_resident_bytes != geometry.retained_resident_bytes
                            || artifact.retained_resident_bytes
                                > envelope.max_retained_resident_bytes
                            || artifact.materialized_tensor_elements
                                > envelope.max_materialized_tensor_elements
                        {
                            return Err(Error::InferenceError(
                                "Direct LFM2.5 Audio ASR artifact disagrees with its admitted preparation envelope"
                                    .into(),
                            ));
                        }
                        let prompt_tokens = artifact.prompt_tokens;
                        Self::finalize_direct_lfm25_audio_asr_preparation(
                            request,
                            variant,
                            model_for_preparation,
                            samples,
                            sample_rate,
                            plan,
                            context_limit,
                            Some(prompt_tokens),
                            Some(artifact),
                        )
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "LFM2.5 Audio ASR request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                } else {
                    request.install_lfm25_audio_asr_execution_model(variant, model)?;
                }
            }
            TaskType::ASR if variant.family() == crate::catalog::ModelFamily::Lfm3Audio => {
                let model = registry
                    .get_lfm25_audio_lease(variant)
                    .await
                    .ok_or_else(|| {
                        Error::ModelNotFound(format!("LFM3-Audio model {variant} is not loaded"))
                    })?;
                if request
                    .prepared_lfm3_audio_model_lease_for_executor()?
                    .is_none()
                {
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = model.lfm3_audio()?.row_context(
                        crate::models::architectures::lfm3_audio::physical::Lfm3AudioWorkload::Asr,
                    );
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct LFM3-Audio ASR preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let mut request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &model.asr_route_capabilities(),
                            request.streaming,
                        );
                        let artifact = if plan.requires_chunk_path() {
                            request.install_prepared_asr_long_form_atomic(plan)?;
                            None
                        } else {
                            Some(model.lfm3_audio()?.prepare_asr_row(
                                &samples,
                                sample_rate,
                                request.lfm3_audio_asr_language(),
                                request.lfm3_audio_asr_token_limit(),
                            )?)
                        };
                        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                        request.install_lfm3_audio_execution_model(
                            variant,
                            model,
                            artifact,
                            context_limit,
                        )?;
                        Ok::<_, Error>(request)
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "LFM3-Audio ASR request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                }
            }
            TaskType::ASR
                if variant.family() == crate::catalog::ModelFamily::NemotronTranscribeAsr =>
            {
                let model = registry.get_asr_lease(variant).await.ok_or_else(|| {
                    Error::ModelNotFound(format!("ASR model {variant} is not loaded"))
                })?;
                if request
                    .prepared_nemotron_transcribe_artifact_for_executor()?
                    .is_none()
                {
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry.effective_context(variant).unwrap_or(
                        crate::models::architectures::nemotron_transcribe::MAX_CONTEXT_TOKENS,
                    );
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct Nemotron 3.5 Transcribe preparation queue is unavailable"
                                .into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let mut request = request;
                        request.prepare_nemotron_transcribe_row(variant, model, context_limit)?;
                        Ok::<_, Error>(request)
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "Nemotron 3.5 Transcribe request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                }
            }
            TaskType::ASR
                if variant.family() == crate::catalog::ModelFamily::SovTranscribeAsr =>
            {
                let model = registry.get_asr_lease(variant).await.ok_or_else(|| {
                    Error::ModelNotFound(format!("ASR model {variant} is not loaded"))
                })?;
                if request
                    .prepared_sov_transcribe_artifact_for_executor()?
                    .is_none()
                {
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry.effective_context(variant).unwrap_or(
                        crate::models::architectures::sov_transcribe::MAX_CONTEXT_TOKENS,
                    );
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct SOV-Transcribe preparation queue is unavailable"
                                .into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let mut request = request;
                        request.prepare_sov_transcribe_row(variant, model, context_limit)?;
                        Ok::<_, Error>(request)
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "SOV-Transcribe request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                }
            }
            TaskType::ASR if variant.family() != crate::catalog::ModelFamily::Voxtral => {
                let model = registry.get_asr_lease(variant).await.ok_or_else(|| {
                    Error::ModelNotFound(format!("ASR model {variant} is not loaded"))
                })?;
                if variant.family() == crate::catalog::ModelFamily::Qwen3Asr
                    && request.prepared_asr_execution_shape().is_none()
                {
                    let model_for_shape = model.clone();
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct Qwen3 ASR preparation queue is unavailable".to_string(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        // The tower's transient host/device work is bounded by
                        // the same Engine-owned preparation capacity as direct
                        // payload processing. Its immutable result moves into
                        // EngineCoreRequest and is thereafter bounded by the
                        // Engine's retained-sequence/request capacity.
                        let _permit = permit;
                        let request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let capabilities = executor::AsrRouteCapabilities::for_native_model(
                            &model_for_shape,
                            variant,
                            &request,
                            Some(context_limit),
                        )?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &capabilities,
                            request.streaming,
                        );
                        let long_form = plan.requires_chunk_path();
                        let input_tokens = (!long_form)
                            .then(|| {
                                model_for_shape.incremental_prompt_token_count(
                                    &samples,
                                    sample_rate,
                                    request.asr_language_for_execution(),
                                    request.asr_prompt_for_execution(),
                                )
                            })
                            .transpose()?;
                        let prepared_encoder = if long_form {
                            None
                        } else {
                            let geometry = model_for_shape
                                .audio_preparation_row_geometry(samples.len(), sample_rate)?;
                            let rows = [Qwen3AsrAudioBatchRow {
                                audio: &samples,
                                sample_rate,
                            }];
                            let mut artifacts =
                                model_for_shape.prepare_qwen3_audio_tower_batch(&rows)?;
                            let artifact = artifacts.pop().ok_or_else(|| {
                                Error::InferenceError(
                                    "Direct Qwen3 ASR width-one encoder returned no artifact"
                                        .to_string(),
                                )
                            })?;
                            if !artifacts.is_empty()
                                || artifact.audio_tokens()? != geometry.audio_tokens
                                || artifact.resident_tensor_bytes()?
                                    != geometry.retained_artifact_bytes
                            {
                                return Err(Error::InferenceError(
                                    "Direct Qwen3 ASR encoder artifact disagrees with admitted geometry"
                                        .to_string(),
                                ));
                            }
                            Some(Arc::new(artifact))
                        };
                        Self::finalize_direct_qwen_asr_preparation(
                            request,
                            variant,
                            samples,
                            sample_rate,
                            plan,
                            context_limit,
                            input_tokens,
                            prepared_encoder,
                        )
                    });
                    let prepared = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "ASR request {request_id} sequence-shape worker failed: {error}"
                        ))
                    })??;
                    request = prepared;
                } else if variant.family() == crate::catalog::ModelFamily::WhisperAsr
                    && request.prepared_asr_execution_shape().is_none()
                {
                    let model_for_shape = model.clone();
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct Whisper preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let capabilities = executor::AsrRouteCapabilities::for_native_model(
                            &model_for_shape,
                            variant,
                            &request,
                            Some(context_limit),
                        )?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &capabilities,
                            request.streaming,
                        );
                        let long_form = plan.requires_chunk_path();
                        if long_form {
                            return Self::finalize_direct_whisper_asr_preparation(
                                request,
                                variant,
                                samples,
                                sample_rate,
                                plan,
                                context_limit,
                                None,
                                None,
                            );
                        }
                        let geometry = model_for_shape
                            .whisper_window_preparation_geometry(&samples, sample_rate)?;
                        let mut artifacts = model_for_shape.prepare_whisper_window_batch(&[
                            WhisperAudioBatchRow {
                                audio: &samples,
                                sample_rate,
                            },
                        ])?;
                        let artifact = artifacts.pop().ok_or_else(|| {
                            Error::InferenceError(
                                "Direct Whisper width-one encoder returned no artifact".into(),
                            )
                        })?;
                        if !artifacts.is_empty()
                            || artifact.cross_memory_tokens() != geometry.cross_memory_tokens
                            || artifact.resident_tensor_bytes()? != geometry.retained_artifact_bytes
                        {
                            return Err(Error::InferenceError(
                                "Direct Whisper artifact disagrees with prepared geometry".into(),
                            ));
                        }
                        let input_tokens = model_for_shape.whisper_incremental_prompt_token_count(
                            &artifact,
                            request.asr_language_for_execution(),
                            request.asr_prompt_for_execution(),
                        )?;
                        Self::finalize_direct_whisper_asr_preparation(
                            request,
                            variant,
                            samples,
                            sample_rate,
                            plan,
                            context_limit,
                            Some(input_tokens),
                            Some(Arc::new(artifact)),
                        )
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "Whisper request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                } else if variant.family() == crate::catalog::ModelFamily::CohereTranscribe2Asr
                    && request.prepared_asr_execution_shape().is_none()
                {
                    let model_for_shape = model.clone();
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct Cohere Transcribe 2 preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let capabilities = executor::AsrRouteCapabilities::for_native_model(
                            &model_for_shape,
                            variant,
                            &request,
                            Some(context_limit),
                        )?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &capabilities,
                            request.streaming,
                        );
                        let long_form = plan.requires_chunk_path();
                        if long_form {
                            return Self::finalize_direct_cohere_transcribe2_asr_preparation(
                                request,
                                variant,
                                samples,
                                sample_rate,
                                plan,
                                context_limit,
                                None,
                                None,
                            );
                        }
                        let word_timestamps = request.asr_native_word_timestamps;
                        let geometry = model_for_shape
                            .cohere_transcribe2_window_preparation_geometry(
                                samples.len(),
                                sample_rate,
                                word_timestamps,
                            )?;
                        let features = model_for_shape.prepare_cohere_transcribe2_host_features(
                            &samples,
                            sample_rate,
                            word_timestamps,
                        )?;
                        let mut artifacts = model_for_shape
                            .prepare_cohere_transcribe2_window_batch_from_features(&[&features])?;
                        let artifact = artifacts.pop().ok_or_else(|| {
                            Error::InferenceError(
                                "Direct Cohere Transcribe 2 width-one encoder returned no artifact"
                                    .into(),
                            )
                        })?;
                        if !artifacts.is_empty()
                            || artifact.cross_memory_tokens() != geometry.cross_memory_tokens
                            || artifact.resident_tensor_bytes()? != geometry.retained_artifact_bytes
                        {
                            return Err(Error::InferenceError(
                                "Direct Cohere Transcribe 2 artifact disagrees with prepared geometry"
                                    .into(),
                            ));
                        }
                        let options = crate::models::architectures::cohere_transcribe2::CohereTranscribe2RequestOptions::from_request(
                            request.asr_language_for_execution(),
                            &request.asr_task.style,
                        )?;
                        let input_tokens = model_for_shape
                            .cohere_transcribe2_incremental_prompt_token_count(
                                &artifact, &options,
                            )?;
                        Self::finalize_direct_cohere_transcribe2_asr_preparation(
                            request,
                            variant,
                            samples,
                            sample_rate,
                            plan,
                            context_limit,
                            Some(input_tokens),
                            Some(Arc::new(artifact)),
                        )
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "Cohere Transcribe 2 request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                } else if variant.family() == crate::catalog::ModelFamily::VibeVoiceAsr
                    && request.prepared_asr_execution_shape().is_none()
                {
                    let model_for_shape = model.clone();
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct VibeVoice ASR preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let capabilities = executor::AsrRouteCapabilities::for_native_model(
                            &model_for_shape,
                            variant,
                            &request,
                            Some(context_limit),
                        )?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &capabilities,
                            request.streaming,
                        );
                        let decision = model_for_shape.vibevoice_retained_preparation_decision(
                            samples.len(),
                            sample_rate,
                            request.asr_language_for_execution(),
                            request.asr_prompt_for_execution(),
                        )?;
                        match decision {
                            VibeVoiceAsrPreparationDecision::LegacyInvocation => {
                                Self::finalize_direct_vibevoice_asr_preparation(
                                    request,
                                    variant,
                                    samples,
                                    sample_rate,
                                    plan,
                                    context_limit,
                                    None,
                                    None,
                                )
                            }
                            VibeVoiceAsrPreparationDecision::Retained(geometry) => {
                                let artifact = model_for_shape
                                    .prepare_vibevoice_retained_artifact(
                                        &samples,
                                        sample_rate,
                                        request.asr_language_for_execution(),
                                        request.asr_prompt_for_execution(),
                                    )?;
                                if artifact.geometry() != geometry
                                    || artifact.resident_host_bytes()
                                        != geometry.retained_host_bytes
                                    || artifact.resident_tensor_bytes()
                                        != geometry.retained_device_bytes
                                {
                                    return Err(Error::InferenceError(
                                        "Direct VibeVoice ASR artifact disagrees with prepared geometry"
                                            .into(),
                                    ));
                                }
                                model_for_shape.validate_vibevoice_retained_artifact(
                                    &artifact,
                                    &samples,
                                    sample_rate,
                                    request.asr_language_for_execution(),
                                    request.asr_prompt_for_execution(),
                                )?;
                                Self::finalize_direct_vibevoice_asr_preparation(
                                    request,
                                    variant,
                                    samples,
                                    sample_rate,
                                    plan,
                                    context_limit,
                                    Some(geometry.prompt_tokens),
                                    Some(Arc::new(artifact)),
                                )
                            }
                        }
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "VibeVoice ASR request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                } else if variant.family() == crate::catalog::ModelFamily::GraniteSpeechAsr
                    && request.prepared_asr_execution_shape().is_none()
                {
                    let model_for_shape = model.clone();
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct Granite Speech preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let capabilities = executor::AsrRouteCapabilities::for_native_model(
                            &model_for_shape,
                            variant,
                            &request,
                            Some(context_limit),
                        )?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &capabilities,
                            request.streaming,
                        );
                        // Retained preparation renders the plain-ASR prompt; a
                        // native-timestamp request takes the atomic route.
                        let long_form =
                            request.asr_native_word_timestamps || plan.requires_chunk_path();
                        if long_form {
                            return Self::finalize_direct_granite_speech_asr_preparation(
                                request,
                                variant,
                                samples,
                                sample_rate,
                                plan,
                                context_limit,
                                None,
                                None,
                            );
                        }
                        let geometry = model_for_shape
                            .granite_speech_retained_preparation_geometry(
                                &samples,
                                sample_rate,
                                request.asr_language_for_execution(),
                                request.asr_prompt_for_execution(),
                            )?;
                        let artifact = model_for_shape.prepare_granite_speech_prompt_artifact(
                            &samples,
                            sample_rate,
                            request.asr_language_for_execution(),
                            request.asr_prompt_for_execution(),
                        )?;
                        if artifact.prompt_tokens() != geometry.prompt_tokens
                            || artifact.audio_tokens() != geometry.audio_tokens
                            || artifact.resident_tensor_bytes()? != geometry.retained_device_bytes
                        {
                            return Err(Error::InferenceError(
                                "Direct Granite Speech artifact disagrees with prepared geometry"
                                    .into(),
                            ));
                        }
                        Self::finalize_direct_granite_speech_asr_preparation(
                            request,
                            variant,
                            samples,
                            sample_rate,
                            plan,
                            context_limit,
                            Some(geometry.prompt_tokens),
                            Some(artifact),
                        )
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "Granite Speech request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                } else if matches!(
                    variant.family(),
                    crate::catalog::ModelFamily::GraniteSpeech5Asr
                        | crate::catalog::ModelFamily::RumbleAsr
                ) && request.prepared_asr_execution_shape().is_none()
                {
                    // Decode and plan off the device, then dispatch the
                    // chunked stage one chunk at a time.
                    let family_name =
                        if variant.family() == crate::catalog::ModelFamily::RumbleAsr {
                            "Rumble"
                        } else {
                            "Granite Speech 5.0"
                        };
                    let model_for_shape = model.clone();
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(format!(
                            "Direct {family_name} preparation queue is unavailable"
                        ))
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let mut request = request;
                        let (samples, sample_rate) =
                            executor::decode_request_audio_with_rate(&request)?;
                        let capabilities = executor::AsrRouteCapabilities::for_native_model(
                            &model_for_shape,
                            variant,
                            &request,
                            Some(context_limit),
                        )?;
                        let plan = executor::asr_route_plan(
                            &samples,
                            sample_rate,
                            &capabilities,
                            request.streaming,
                        );
                        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                        request.install_prepared_asr_long_form_atomic(plan)?;
                        Ok::<_, Error>(request)
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "{family_name} request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                }
                request.install_asr_execution_model(variant, model)?;
            }
            TaskType::TTS if variant.family() == crate::catalog::ModelFamily::Lfm25Audio => {
                let model = registry
                    .get_lfm25_audio_lease(variant)
                    .await
                    .ok_or_else(|| {
                        Error::ModelNotFound(format!(
                            "LFM2.5 Audio TTS model {variant} is not loaded"
                        ))
                    })?;
                if request
                    .prepared_lfm25_audio_tts_artifact_for_executor()?
                    .is_none()
                {
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = registry
                        .effective_context(variant)
                        .unwrap_or(self.config.max_seq_len);
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct LFM2.5 Audio TTS preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let mut request = request;
                        let messages = request.lfm25_audio_tts_messages_for_preparation()?;
                        let artifact = model.prepare_lfm25_audio_tts_artifact(&messages)?;
                        request.install_lfm25_audio_tts_execution_model(
                            variant,
                            model,
                            artifact,
                            context_limit,
                        )?;
                        Ok::<_, Error>(request)
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "LFM2.5 Audio TTS request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                }
            }
            TaskType::TTS if variant.family() == crate::catalog::ModelFamily::Lfm3Audio => {
                let model = registry
                    .get_lfm25_audio_lease(variant)
                    .await
                    .ok_or_else(|| {
                        Error::ModelNotFound(format!("LFM3-Audio model {variant} is not loaded"))
                    })?;
                if request
                    .prepared_lfm3_audio_artifact_for_executor()?
                    .is_none()
                {
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = model.lfm3_audio()?.row_context(
                        crate::models::architectures::lfm3_audio::physical::Lfm3AudioWorkload::Tts,
                    );
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct LFM3-Audio TTS preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let mut request = request;
                        let speech = request.lfm3_audio_tts_request()?;
                        let artifact = model.lfm3_audio()?.prepare_row(speech)?;
                        request.install_lfm3_audio_execution_model(
                            variant,
                            model,
                            Some(artifact),
                            context_limit,
                        )?;
                        Ok::<_, Error>(request)
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "LFM3-Audio TTS request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                }
            }
            TaskType::SpeechToSpeech
                if variant.family() == crate::catalog::ModelFamily::Lfm3Audio =>
            {
                let model = registry
                    .get_lfm25_audio_lease(variant)
                    .await
                    .ok_or_else(|| {
                        Error::ModelNotFound(format!("LFM3-Audio model {variant} is not loaded"))
                    })?;
                if request
                    .prepared_lfm3_audio_artifact_for_executor()?
                    .is_none()
                {
                    let request_id = request.id.clone();
                    let deadline = request.deadline;
                    let context_limit = model.lfm3_audio()?.row_context(
                        crate::models::architectures::lfm3_audio::physical::Lfm3AudioWorkload::Conversation,
                    );
                    let acquire_permit = self
                        .direct_request_preparation_permits
                        .clone()
                        .acquire_owned();
                    let permit = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), acquire_permit)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => acquire_permit.await,
                    }
                    .map_err(|_| {
                        Error::InferenceError(
                            "Direct LFM3-Audio voice-chat preparation queue is unavailable".into(),
                        )
                    })?;
                    let worker = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let mut request = request;
                        let clips = request.lfm3_audio_reply_clips()?;
                        let reply = request.lfm3_audio_reply_settings();
                        let artifact = model.lfm3_audio()?.prepare_reply_row(
                            &clips,
                            &reply.messages,
                            &reply.tools,
                            reply.max_slots,
                            reply.text_sampling,
                            reply.audio_sampling,
                            reply.seed,
                        )?;
                        request.install_lfm3_audio_execution_model(
                            variant,
                            model,
                            Some(artifact),
                            context_limit,
                        )?;
                        Ok::<_, Error>(request)
                    });
                    request = match deadline {
                        Some(deadline) => tokio::time::timeout_at(deadline.into(), worker)
                            .await
                            .map_err(|_| Error::Timeout(request_id.clone()))?,
                        None => worker.await,
                    }
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "LFM3-Audio voice-chat request {request_id} preparation worker failed: {error}"
                        ))
                    })??;
                }
            }
            TaskType::TTS if variant.family() == crate::catalog::ModelFamily::Qwen3Tts => {
                let model = registry.get_qwen_tts_lease(variant).await.ok_or_else(|| {
                    Error::ModelNotFound(format!("Qwen TTS model {variant} is not loaded"))
                })?;
                let reference = if request.has_tts_reference_for_execution() {
                    let encoded = request
                        .tts_reference_audio_for_execution()
                        .ok_or_else(|| {
                            Error::InvalidInput(
                                "reference_audio and reference_text must both be provided"
                                    .to_string(),
                            )
                        })?
                        .to_string();
                    let text = request
                        .tts_reference_text_for_execution()
                        .filter(|text| !text.trim().is_empty())
                        .ok_or_else(|| {
                            Error::InvalidInput("reference_text cannot be empty".to_string())
                        })?
                        .to_string();
                    let request_id = request.id.clone();
                    let (audio_samples, sample_rate) = tokio::task::spawn_blocking(move || {
                        crate::runtime::audio_io::decode_reference_audio_base64(&encoded)
                    })
                    .await
                    .map_err(|error| {
                        Error::InferenceError(format!(
                            "Qwen TTS request {request_id} reference worker failed: {error}"
                        ))
                    })??;
                    Some(Arc::new(
                        crate::models::architectures::qwen3::tts::SpeakerReference {
                            audio_samples,
                            text,
                            sample_rate,
                        },
                    ))
                } else {
                    None
                };
                let context_limit = registry
                    .effective_context(variant)
                    .unwrap_or(self.config.max_seq_len);
                request.install_qwen_tts_execution_model(
                    variant,
                    model,
                    reference,
                    context_limit,
                )?;
            }
            TaskType::ASR | TaskType::TTS | TaskType::Chat | TaskType::SpeechToSpeech => {}
        }
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_direct_lfm25_audio_asr_preparation(
        mut request: EngineCoreRequest,
        variant: ModelVariant,
        model: Lfm25AudioModelLease,
        samples: Vec<f32>,
        sample_rate: u32,
        plan: PlannedAsrChunks,
        context_limit: usize,
        input_tokens: Option<usize>,
        artifact: Option<Arc<Lfm25AudioPreparedAsrArtifact>>,
    ) -> Result<EngineCoreRequest> {
        Self::validate_direct_lfm25_audio_asr_preparation_pair(input_tokens, artifact.as_deref())?;

        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
        match (input_tokens, artifact) {
            (None, None) => {
                request.install_prepared_asr_long_form_atomic(plan)?;
                request.install_lfm25_audio_asr_execution_model(variant, model)?;
            }
            (Some(input_tokens), Some(artifact)) => {
                request.install_prepared_sequence_input_tokens(input_tokens, context_limit)?;
                request.install_lfm25_audio_asr_execution_model(variant, model)?;
                request.install_prepared_lfm25_audio_asr_artifact(variant, artifact)?;
            }
            _ => unreachable!("route/artifact pair was validated above"),
        }
        Ok(request)
    }

    fn validate_direct_lfm25_audio_asr_preparation_pair(
        input_tokens: Option<usize>,
        artifact: Option<&Lfm25AudioPreparedAsrArtifact>,
    ) -> Result<()> {
        match (input_tokens, artifact) {
            (None, None) => Ok(()),
            (Some(input_tokens), Some(artifact)) if input_tokens == artifact.prompt_tokens => {
                Ok(())
            }
            (Some(_), Some(_)) => Err(Error::InferenceError(
                "Direct LFM2.5 Audio ASR prompt shape disagrees with its prepared artifact".into(),
            )),
            _ => Err(Error::InferenceError(
                "Direct LFM2.5 Audio ASR route and prepared artifact disagree".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_direct_qwen_asr_preparation(
        mut request: EngineCoreRequest,
        variant: ModelVariant,
        samples: Vec<f32>,
        sample_rate: u32,
        plan: PlannedAsrChunks,
        context_limit: usize,
        input_tokens: Option<usize>,
        encoder_artifact: Option<Arc<Qwen3AsrPreparedAudio>>,
    ) -> Result<EngineCoreRequest> {
        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
        match (input_tokens, encoder_artifact) {
            (None, None) => request.install_prepared_asr_long_form_atomic(plan)?,
            (Some(input_tokens), Some(artifact)) => {
                request.install_prepared_sequence_input_tokens(input_tokens, context_limit)?;
                request.install_prepared_asr_encoder_artifact(variant, artifact)?;
            }
            _ => {
                return Err(Error::InferenceError(
                    "Direct Qwen3 ASR route and encoder artifact disagree".to_string(),
                ));
            }
        }
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_direct_whisper_asr_preparation(
        mut request: EngineCoreRequest,
        variant: ModelVariant,
        samples: Vec<f32>,
        sample_rate: u32,
        plan: PlannedAsrChunks,
        context_limit: usize,
        input_tokens: Option<usize>,
        encoder_artifact: Option<
            Arc<crate::models::architectures::whisper::asr::WhisperPreparedWindow>,
        >,
    ) -> Result<EngineCoreRequest> {
        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
        match (input_tokens, encoder_artifact) {
            (None, None) => request.install_prepared_asr_long_form_atomic(plan)?,
            (Some(input_tokens), Some(artifact)) => {
                request.install_prepared_sequence_input_tokens(input_tokens, context_limit)?;
                request.install_prepared_whisper_window(variant, artifact)?;
            }
            _ => {
                return Err(Error::InferenceError(
                    "Direct Whisper route and encoder artifact disagree".into(),
                ));
            }
        }
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_direct_cohere_transcribe2_asr_preparation(
        mut request: EngineCoreRequest,
        variant: ModelVariant,
        samples: Vec<f32>,
        sample_rate: u32,
        plan: PlannedAsrChunks,
        context_limit: usize,
        input_tokens: Option<usize>,
        encoder_artifact: Option<
            Arc<crate::models::architectures::cohere_transcribe2::CohereTranscribe2PreparedWindow>,
        >,
    ) -> Result<EngineCoreRequest> {
        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
        match (input_tokens, encoder_artifact) {
            (None, None) => request.install_prepared_asr_long_form_atomic(plan)?,
            (Some(input_tokens), Some(artifact)) => {
                request.install_prepared_sequence_input_tokens(input_tokens, context_limit)?;
                request.install_prepared_cohere_transcribe2_window(variant, artifact)?;
            }
            _ => {
                return Err(Error::InferenceError(
                    "Direct Cohere Transcribe 2 route and encoder artifact disagree".into(),
                ));
            }
        }
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_direct_vibevoice_asr_preparation(
        mut request: EngineCoreRequest,
        variant: ModelVariant,
        samples: Vec<f32>,
        sample_rate: u32,
        plan: PlannedAsrChunks,
        context_limit: usize,
        input_tokens: Option<usize>,
        artifact: Option<Arc<VibeVoiceAsrPreparedArtifact>>,
    ) -> Result<EngineCoreRequest> {
        let audio_seconds = samples.len() as f32 / sample_rate.max(1) as f32;
        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
        match (input_tokens, artifact) {
            (None, None) => request.install_prepared_asr_long_form_atomic(plan)?,
            (Some(input_tokens), Some(artifact)) => {
                // Admission prices `max_tokens`: narrow an omitted budget to
                // this audio's duration before the context clamp.
                request.params.max_tokens =
                    crate::runtime::vibevoice_asr_planned_max_tokens(&request, audio_seconds);
                request.install_prepared_sequence_input_tokens(input_tokens, context_limit)?;
                request.install_prepared_vibevoice_artifact(variant, artifact)?;
            }
            _ => {
                return Err(Error::InferenceError(
                    "Direct VibeVoice route and prepared artifact disagree".into(),
                ));
            }
        }
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_direct_granite_speech_asr_preparation(
        mut request: EngineCoreRequest,
        variant: ModelVariant,
        samples: Vec<f32>,
        sample_rate: u32,
        plan: PlannedAsrChunks,
        context_limit: usize,
        input_tokens: Option<usize>,
        artifact: Option<
            Arc<crate::models::architectures::granite_speech::asr::GraniteSpeechPreparedPromptArtifact>,
        >,
    ) -> Result<EngineCoreRequest> {
        request.install_prepared_asr_audio(variant, samples, sample_rate)?;
        match (input_tokens, artifact) {
            (None, None) => request.install_prepared_asr_long_form_atomic(plan)?,
            (Some(input_tokens), Some(artifact)) => {
                request.install_prepared_sequence_input_tokens(input_tokens, context_limit)?;
                request.install_prepared_granite_speech_artifact(variant, artifact)?;
            }
            _ => {
                return Err(Error::InferenceError(
                    "Direct Granite Speech route and prepared artifact disagree".into(),
                ));
            }
        }
        Ok(request)
    }

    async fn add_request_with_completion(
        &self,
        request: EngineCoreRequest,
        completion_registration: Option<u64>,
    ) -> Result<(RequestId, SessionKey)> {
        let processed = if request.task_type == TaskType::Chat {
            // Apply the raw-input guard before a blocking tokenizer renders tool
            // JSON. Runtime-prepared chat skips model preparation below.
            request.validate_direct_chat_preparation_input(self.config.max_seq_len)?;
            self.request_processor.process(request)?
        } else {
            // Base64 source scans and canonicalization are O(n). Keep them off
            // async workers and behind one bounded, deadline-aware permit.
            self.prepare_direct_non_chat_request_for_execution(request)
                .await?
        };
        let processed = self.prepare_chat_request_for_execution(processed).await?;
        let mut processed = self.retain_incremental_model_identity(processed).await?;
        let request_id = processed.id.clone();
        let model_variant = processed.model_variant;
        // Runtime-owned invocation handles install their cancellation signal
        // before Engine admission so transport cancellation never needs this
        // core write lock. Preserve that exact signal across preprocessing;
        // direct Engine callers still receive a fresh engine-owned signal.
        let cancellation = processed
            .cancellation
            .clone()
            .unwrap_or_else(|| Arc::new(std::sync::atomic::AtomicBool::new(false)));
        processed.set_cancellation_signal(cancellation.clone());

        // Add to engine core. The core write lock also makes binding a pending
        // completion registration atomic with respect to every engine step.
        let mut core = self.core.write().await;
        core.add_request(processed)?;
        let session = core.get_session_key(&request_id).ok_or_else(|| {
            crate::error::Error::InferenceError(format!(
                "request {request_id} is missing its scheduler session"
            ))
        })?;
        self.request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(
                request_id.clone(),
                RequestControl {
                    session_epoch: session.epoch,
                    cancellation,
                    model_variant,
                },
            );
        if let Some(registration_id) = completion_registration {
            self.bind_completion_mailbox(&request_id, registration_id, session.epoch);
        }
        self.wake_notify.notify_one();

        debug!("Added request {} to engine", request_id);
        Ok((request_id, session))
    }

    /// Add a request to the engine for processing.
    ///
    /// The request will be validated, preprocessed, and added to the scheduler's
    /// waiting queue. Returns a request ID that can be used to track the request.
    pub async fn add_request(&self, request: EngineCoreRequest) -> Result<RequestId> {
        self.add_request_with_completion(request, None)
            .await
            .map(|(request_id, _)| request_id)
    }

    /// Add a request and return the scheduler incarnation established by that
    /// same atomic admission. Runtime dispatchers use this to bind their
    /// completion waiter before a fast terminal step can erase active state.
    pub(crate) async fn add_request_with_session(
        &self,
        request: EngineCoreRequest,
    ) -> Result<SessionKey> {
        self.add_request_with_completion(request, None)
            .await
            .map(|(_, session)| session)
    }

    /// Generate audio synchronously (blocking until complete).
    ///
    /// This is a convenience method that adds a request and waits for completion.
    pub async fn generate(&self, request: EngineCoreRequest) -> Result<EngineOutput> {
        let request_id = request.id.clone();
        let (registration, mut completion) =
            self.register_completion_mailbox(request_id.clone())?;
        let _ = self
            .add_request_with_completion(request, Some(registration.registration_id))
            .await?;
        let mut idle_backoff_ms = 1u64;

        // Run steps until this request completes
        loop {
            let outputs = tokio::select! {
                biased;
                completion = &mut completion => {
                    let output = completion.map_err(|_| {
                        crate::error::Error::InferenceError(format!(
                            "Completion mailbox for {request_id} closed before delivery"
                        ))
                    })?;
                    return Self::resolve_generation_output(&request_id, output);
                }
                outputs = self.step() => outputs?,
            };
            let step_was_idle = outputs.is_empty();

            // Check if request is still in the system
            let core = self.core.read().await;
            if !core.has_request(&request_id) && !core.has_pending_terminal_output(&request_id) {
                drop(core);
                return match completion.try_recv() {
                    Ok(output) => Self::resolve_generation_output(&request_id, output),
                    Err(oneshot::error::TryRecvError::Closed) => {
                        Err(crate::error::Error::InferenceError(format!(
                            "Completion mailbox for {request_id} closed before delivery"
                        )))
                    }
                    Err(oneshot::error::TryRecvError::Empty) => {
                        Err(crate::error::Error::InferenceError(format!(
                            "Request {request_id} was removed unexpectedly"
                        )))
                    }
                };
            }
            drop(core);

            if step_was_idle {
                tokio::select! {
                    biased;
                    completion = &mut completion => {
                        let output = completion.map_err(|_| {
                            crate::error::Error::InferenceError(format!(
                                "Completion mailbox for {request_id} closed before delivery"
                            ))
                        })?;
                        return Self::resolve_generation_output(&request_id, output);
                    }
                    _ = self.wake_notify.notified() => {},
                    _ = tokio::time::sleep(tokio::time::Duration::from_millis(idle_backoff_ms)) => {},
                }
                idle_backoff_ms = idle_backoff_ms.saturating_mul(2).min(50);
            } else {
                idle_backoff_ms = 1;
            }
        }
    }

    /// Generate audio with streaming output.
    ///
    /// Returns a channel receiver that will receive audio chunks as they're generated.
    pub async fn generate_streaming(
        &self,
        request: EngineCoreRequest,
    ) -> Result<(RequestId, mpsc::Receiver<StreamingOutput>)> {
        self.generate_streaming_with_session(request)
            .await
            .map(|(session, receiver)| (session.request_id, receiver))
    }

    /// Start streaming and return the exact scheduler incarnation admitted for
    /// the request. This keeps outer completion routing session-safe even when
    /// a request finishes immediately on another worker thread.
    pub(crate) async fn generate_streaming_with_session(
        &self,
        request: EngineCoreRequest,
    ) -> Result<(SessionKey, mpsc::Receiver<StreamingOutput>)> {
        let capacity = Self::streaming_queue_capacity(&request);
        let (tx, rx) = mpsc::channel(capacity);

        // Add request with streaming callback
        let mut streaming_request = request;
        streaming_request.streaming = true;
        streaming_request.streaming_tx = Some(tx);

        let session = self.add_request_with_session(streaming_request).await?;

        Ok((session, rx))
    }

    /// Execute one step of the inference loop.
    ///
    /// This is the core loop that:
    /// 1. Schedules requests (decides what to process this step)
    /// 2. Runs forward pass on scheduled requests
    /// 3. Processes outputs (sampling, stop conditions)
    ///
    /// Returns outputs for any completed or streaming requests.
    pub async fn step(&self) -> Result<Vec<EngineOutput>> {
        self.step_with_terminal_ack(false, None).await
    }

    /// Execute a step while retaining unregistered terminal fences for an
    /// outer dispatcher. `Engine::generate` mailboxes are still delivered and
    /// acknowledged here.
    pub(crate) async fn step_for_dispatch(&self) -> Result<Vec<EngineOutput>> {
        self.step_with_terminal_ack(true, None).await
    }

    /// [`Self::step_for_dispatch`] for one execution lane. With lane step
    /// drivers, steps of different lanes run concurrently; without, this
    /// is a whole-engine step restricted to the lane's rows.
    pub(crate) async fn step_lane_for_dispatch(
        &self,
        lane: scheduler::ExecutionLane,
    ) -> Result<Vec<EngineOutput>> {
        self.step_with_terminal_ack(true, Some(lane)).await
    }

    /// Whether each lane runs its own step driver.
    pub(crate) fn lane_step_drivers(&self) -> bool {
        self.gates.per_lane
    }

    /// Lanes that hold scheduler work.
    pub(crate) async fn lanes_with_work(&self) -> Vec<scheduler::ExecutionLane> {
        self.core.read().await.lanes_with_work()
    }

    /// The scheduler's live demand per lane (a lane is a model instance):
    /// read by batch work that runs outside the scheduler, between its
    /// device jobs, and written by streams that run outside it.
    pub(crate) fn live_demand(&self) -> Arc<scheduler::LiveDemandBoard> {
        self.live_demand.clone()
    }

    /// How many requests of `model_variant` a caller below the Realtime
    /// class may run at once while the model has live demand; `None` when
    /// the model has none or reserves nothing.
    pub(crate) async fn reserved_admission_limit(
        &self,
        model_variant: crate::model::ModelVariant,
    ) -> Option<usize> {
        self.core
            .read()
            .await
            .reserved_admission_limit(model_variant)
    }

    async fn step_with_terminal_ack(
        &self,
        defer_unregistered_terminal_ack: bool,
        scope: scheduler::LaneScope,
    ) -> Result<Vec<EngineOutput>> {
        let context = OwnedStepContext {
            core: self.core.clone(),
            gates: self.gates.clone(),
            metrics: self.metrics.clone(),
            request_controls: self.request_controls.clone(),
            completion_mailboxes: self.completion_mailboxes.clone(),
            delivery_lanes: self.delivery_lanes.clone(),
            wake_notify: self.wake_notify.clone(),
            pending_aborts: self.pending_aborts.clone(),
        };
        match tokio::spawn(async move { context.run(defer_unregistered_terminal_ack, scope).await })
            .await
        {
            Ok(result) => result,
            Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
            Err(error) => Err(Error::InferenceError(format!(
                "owned engine step task was cancelled: {error}"
            ))),
        }
    }

    /// Confirm delivery after an outer dispatcher has attempted to route a
    /// terminal output to its exact request consumer.
    pub(crate) async fn acknowledge_dispatched_terminal(&self, output: &EngineOutput) -> bool {
        if !output.is_finished {
            return false;
        }
        let session = SessionKey::new(output.request_id.clone(), output.sequence_id);
        self.core
            .write()
            .await
            .acknowledge_terminal_output(&session)
    }

    /// Wait after a step that produced nothing: for `backoff`, but no
    /// later than the next retry, deadline or cleanup time the scheduler
    /// holds, and only until the engine or `external` is woken (SCH-F11).
    pub async fn idle_wait(&self, backoff: std::time::Duration, external: Option<&Notify>) {
        let now = Instant::now();
        let wake_at = {
            let core = self.core.read().await;
            core.end_device_busy_period();
            core.next_wakeup(now)
        };
        let sleep_for = wake_at.map_or(backoff, |at| backoff.min(at.duration_since(now)));
        let external = async {
            match external {
                Some(notify) => notify.notified().await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = tokio::time::sleep(sleep_for) => {}
            _ = self.wake_notify.notified() => {}
            _ = external => {}
        }
    }

    /// Get engine metrics.
    pub async fn metrics(&self) -> EngineMetrics {
        self.metrics.read().await.clone()
    }

    /// Get current configuration.
    pub fn config(&self) -> &EngineCoreConfig {
        &self.config
    }

    /// Abort a specific request.
    pub async fn abort_request(&self, request_id: &RequestId) -> Result<bool> {
        if let Some(control) = self
            .request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(request_id)
        {
            control
                .cancellation
                .store(true, std::sync::atomic::Ordering::Release);
        }
        let Some(session) = self.core.read().await.get_session_key(request_id) else {
            return Ok(false);
        };
        let aborted = self.abort_core_session(&session).await;
        if aborted {
            self.request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .remove(request_id);
            self.wake_notify.notify_one();
        }
        Ok(aborted)
    }

    /// Abort `session` in the engine core under the step gate, without
    /// waiting for a running step to finish when the session has no
    /// in-flight work in it (SCH-F12): the step applies the abort itself.
    /// A session with in-flight work is aborted once that work commits or
    /// the step ends, as before. With lane step drivers only the session's
    /// lane step is waited for.
    async fn abort_core_session(&self, session: &SessionKey) -> bool {
        let (reply, mut answer) = oneshot::channel();
        self.pending_aborts
            .queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push((session.clone(), reply));
        self.pending_aborts.notify.notify_one();
        tokio::select! {
            biased;
            answer = &mut answer => answer.unwrap_or(false),
            step = self.gates.request(&self.core, &session.request_id) => {
                self.pending_aborts.apply(&self.core, step.shared()).await;
                answer.await.unwrap_or(false)
            }
        }
    }

    /// Read the session-fenced identity for the active request ID.
    pub async fn request_session_key(&self, request_id: &RequestId) -> Option<SessionKey> {
        self.core.read().await.get_session_key(request_id)
    }

    /// Start a retained realtime ASR session without publishing it through
    /// RuntimeService capability discovery. The request must already carry the
    /// exact loaded execution/state binding selected by its owner.
    pub(crate) async fn start_realtime_asr_session(
        &self,
        mut request: EngineCoreRequest,
    ) -> Result<RealtimeAsrSessionHandle> {
        let variant = request.model_variant.ok_or_else(|| {
            Error::InvalidInput("realtime ASR session is missing a model variant".into())
        })?;
        if request.task_type != TaskType::ASR
            || !matches!(
                variant.family(),
                crate::catalog::ModelFamily::Voxtral
                    | crate::catalog::ModelFamily::NemotronAsr
                    | crate::catalog::ModelFamily::Lfm3Audio
            )
        {
            return Err(Error::InvalidInput(
                "Engine realtime ASR sessions require an authenticated realtime ASR family".into(),
            ));
        }
        request.enable_realtime_asr_ingress()?;
        let (streaming_tx, committed_outputs) =
            mpsc::channel(Self::streaming_queue_capacity(&request));
        request.streaming = true;
        request.streaming_tx = Some(streaming_tx);
        let cancellation = Arc::new(std::sync::atomic::AtomicBool::new(false));
        request.set_cancellation_signal(cancellation.clone());
        let request_id = request.id.clone();
        let _step = self.gates.engine().await;
        let session = self.core.write().await.add_realtime_asr_session(request)?;
        self.request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(
                request_id,
                RequestControl {
                    session_epoch: session.epoch,
                    cancellation,
                    model_variant: Some(variant),
                },
            );
        self.wake_notify.notify_one();
        Ok(RealtimeAsrSessionHandle {
            session,
            committed_outputs: Arc::new(Mutex::new(committed_outputs)),
            operation_gate: Arc::new(Mutex::new(())),
        })
    }

    async fn await_realtime_asr_operation_with_outputs(
        &self,
        handle: &RealtimeAsrSessionHandle,
        expected_operation: RealtimeOperationId,
        mut waiter: request::RealtimeAsrOperationWaiter,
    ) -> Result<(RealtimeAsrOperationAck, Vec<StreamingOutput>)> {
        let mut receiver = handle.committed_outputs.lock().await;
        let mut outputs = Vec::new();
        let mut receiver_open = true;
        let outcome = loop {
            tokio::select! {
                outcome = &mut waiter => break outcome.map_err(|_| {
                    Error::InferenceError(
                        "realtime ASR operation waiter closed without an authoritative result".into(),
                    )
                })?,
                output = receiver.recv(), if receiver_open => match output {
                    Some(output) => outputs.push(output),
                    None => receiver_open = false,
                },
            }
        };

        // The engine run loop holds this gate through Core commit and stream
        // delivery. The waiter can resolve during Core commit. Continue
        // draining concurrently while waiting to reacquire the gate so a
        // bounded output channel cannot block that delivery and deadlock the
        // operation's final barrier.
        let delivery_barrier = self.gates.request(&self.core, &handle.session.request_id);
        tokio::pin!(delivery_barrier);
        let _delivery_barrier = loop {
            tokio::select! {
                barrier = &mut delivery_barrier => break barrier,
                output = receiver.recv(), if receiver_open => match output {
                    Some(output) => outputs.push(output),
                    None => receiver_open = false,
                },
            }
        };
        while let Ok(output) = receiver.try_recv() {
            outputs.push(output);
        }
        let acknowledgement = Self::realtime_operation_result(expected_operation, outcome)?;
        Ok((acknowledgement, outputs))
    }

    fn realtime_operation_result(
        expected_operation: RealtimeOperationId,
        outcome: request::RealtimeAsrOperationOutcome,
    ) -> Result<RealtimeAsrOperationAck> {
        match outcome {
            Ok(ack) if ack.operation_id() == expected_operation => Ok(ack),
            Ok(_) => Err(Error::InferenceError(
                "realtime ASR acknowledgement crossed its operation identity fence".into(),
            )),
            Err(request::RealtimeAsrTerminalOutcome::Cancelled) => Err(Error::Cancelled(
                "realtime ASR session was cancelled".into(),
            )),
            Err(request::RealtimeAsrTerminalOutcome::TimedOut) => Err(Error::Timeout(
                "realtime ASR session exceeded its deadline".into(),
            )),
            Err(request::RealtimeAsrTerminalOutcome::Unloaded) => Err(Error::ModelNotFound(
                "realtime ASR model was unloaded".into(),
            )),
            Err(request::RealtimeAsrTerminalOutcome::Completed) => Err(Error::InferenceError(
                "realtime ASR session completed before this operation committed".into(),
            )),
            Err(request::RealtimeAsrTerminalOutcome::Failed(message)) => {
                Err(Error::InferenceError(message.to_string()))
            }
        }
    }

    pub(crate) async fn push_realtime_asr_samples_with_outputs_and_cost(
        &self,
        handle: &RealtimeAsrSessionHandle,
        samples: Vec<f32>,
        sample_rate: u32,
        max_output_steps: usize,
        max_cache_append: usize,
        preparation_cost: WorkCost,
    ) -> Result<(RealtimeAsrOperationAck, Vec<StreamingOutput>)> {
        let _operation = handle.operation_gate.lock().await;
        let (operation_id, waiter) = {
            let _step = self
                .gates
                .request(&self.core, &handle.session.request_id)
                .await;
            let mut core = self.core.write().await;
            core.enqueue_realtime_asr_push_with_cost(
                &handle.session,
                Arc::from(samples),
                sample_rate,
                max_output_steps,
                max_cache_append,
                preparation_cost,
            )
            .await?
        };
        self.wake_notify.notify_one();
        self.await_realtime_asr_operation_with_outputs(handle, operation_id, waiter)
            .await
    }

    pub(crate) async fn finish_realtime_asr_session_with_outputs_and_cost(
        &self,
        handle: &RealtimeAsrSessionHandle,
        max_output_steps: usize,
        max_cache_append: usize,
        preparation_cost: WorkCost,
    ) -> Result<(RealtimeAsrOperationAck, Vec<StreamingOutput>)> {
        let _operation = handle.operation_gate.lock().await;
        let (operation_id, waiter) = {
            let _step = self
                .gates
                .request(&self.core, &handle.session.request_id)
                .await;
            let mut core = self.core.write().await;
            core.enqueue_realtime_asr_finish_with_cost(
                &handle.session,
                max_output_steps,
                max_cache_append,
                preparation_cost,
            )
            .await?
        };
        self.wake_notify.notify_one();
        self.await_realtime_asr_operation_with_outputs(handle, operation_id, waiter)
            .await
    }

    /// Begin exact-session cleanup and return proof that executor and managed
    /// cache ownership have both been released. Acceptance of cancellation is
    /// deliberately not treated as cleanup confirmation.
    pub(crate) async fn cleanup_realtime_asr_session(
        &self,
        handle: &RealtimeAsrSessionHandle,
    ) -> Result<RealtimeAsrCleanupReceipt> {
        {
            let controls = self
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if let Some(control) = controls
                .get(&handle.session.request_id)
                .filter(|control| control.session_epoch == handle.session.epoch)
            {
                control
                    .cancellation
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
        // Cleanup has no output consumer. Close the bounded receiver before
        // waiting for confirmation so terminal delivery cannot backpressure
        // the run loop that owns cleanup retries. An active operation holds
        // this mutex until cancellation resolves its exact waiter.
        handle.committed_outputs.lock().await.close();
        let _step = self.gates.engine().await;
        let confirmation = self
            .core
            .write()
            .await
            .begin_confirmed_session_cleanup(&handle.session)
            .await;
        let mut controls = self
            .request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if controls
            .get(&handle.session.request_id)
            .is_some_and(|control| control.session_epoch == handle.session.epoch)
        {
            controls.remove(&handle.session.request_id);
        }
        drop(controls);
        self.wake_notify.notify_one();
        Ok(RealtimeAsrCleanupReceipt { confirmation })
    }

    #[cfg(test)]
    pub(crate) async fn hold_core_step_lock_for_test(
        &self,
        entered: oneshot::Sender<()>,
        release: oneshot::Receiver<()>,
    ) {
        let _core = self.core.write().await;
        let _ = entered.send(());
        let _ = release.await;
    }

    #[cfg(test)]
    pub(crate) async fn set_request_hard_deadline_for_test(
        &self,
        request_id: &RequestId,
        deadline: Instant,
    ) -> bool {
        self.core
            .write()
            .await
            .set_hard_deadline_for_test(request_id, deadline)
    }

    /// Abort only the request incarnation named by `session`.
    pub async fn abort_request_session(&self, session: &SessionKey) -> Result<bool> {
        let signaled = {
            let controls = self
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            controls
                .get(&session.request_id)
                .filter(|control| control.session_epoch == session.epoch)
                .map(|control| {
                    control
                        .cancellation
                        .store(true, std::sync::atomic::Ordering::Release);
                    true
                })
                .unwrap_or(false)
        };
        let aborted = self.abort_core_session(session).await;
        let accepted = signaled || aborted;
        if accepted {
            let mut controls = self
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if controls
                .get(&session.request_id)
                .is_some_and(|control| control.session_epoch == session.epoch)
            {
                controls.remove(&session.request_id);
            }
            drop(controls);
            self.wake_notify.notify_one();
        }
        Ok(accepted)
    }

    /// Abort all requests currently routed to a specific model variant.
    pub async fn abort_requests_for_variant(&self, variant: ModelVariant) -> Vec<RequestId> {
        {
            let controls = self
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for control in controls.values() {
                if control.model_variant == Some(variant) {
                    control
                        .cancellation
                        .store(true, std::sync::atomic::Ordering::Release);
                }
            }
        }
        let _step = self.gates.engine().await;
        let mut core = self.core.write().await;
        let aborted = core.abort_requests_for_variant(variant).await;
        self.request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .retain(|_, control| control.model_variant != Some(variant));
        if !aborted.is_empty() {
            self.wake_notify.notify_one();
        }
        aborted
    }

    /// Run synchronous state work that allocates, zeroes, synchronizes or
    /// frees device memory (model load and unload) under the step gate, on
    /// the device thread. The caller's tokio worker waits for it, as it did
    /// when the work ran inline; device jobs never take the core lock, so
    /// holding it here cannot deadlock.
    async fn with_core_on_device<T: Send>(
        &self,
        scope: scheduler::LaneScope,
        work: impl FnOnce(&mut EngineCore) -> Result<T> + Send,
    ) -> Result<T> {
        let _step = self.gates.scope(scope).await;
        let mut core = self.core.write().await;
        let core: &mut EngineCore = &mut core;
        match core.device_thread() {
            Some(device) => device.run_sync(|| work(core))?,
            None => work(core),
        }
    }

    /// Purge reusable executor cache state owned by one model variant.
    pub async fn purge_model_cache(&self, variant: ModelVariant) -> CacheReleaseReport {
        let _step = self.gates.variant(&self.core, variant).await;
        self.core.write().await.purge_model_cache(variant).await
    }

    pub(crate) async fn synchronize_worker_device(&self) -> Result<()> {
        self.with_core_on_device(None, |core| core.synchronize_worker_device())
            .await
    }

    /// Synchronize the worker device on its thread, then hand its idle pooled
    /// memory back to the driver (CUDA only).
    pub(crate) async fn release_idle_worker_memory(
        &self,
        graph_pool: bool,
    ) -> Result<Option<crate::backends::device::CudaMemoryRelease>> {
        self.with_core_on_device(None, |core| core.release_idle_worker_memory(graph_pool))
            .await
    }

    /// Admit and allocate managed physical state before the model generation
    /// becomes Ready.
    #[cfg(test)]
    pub(crate) async fn load_managed_model_cache(
        &self,
        model_instance: ModelInstanceId,
        capability: &crate::kv::InferenceStateCapability,
        logical_context_tokens: Option<usize>,
    ) -> Result<Option<Arc<ManagedKvModelRuntime>>> {
        self.load_managed_model_cache_with_capacity_policy(
            model_instance,
            capability,
            logical_context_tokens,
            None,
            core::CudaResidentPool::Disabled,
            0,
        )
        .await
    }

    pub(crate) async fn load_managed_model_cache_with_capacity_policy(
        &self,
        model_instance: ModelInstanceId,
        capability: &crate::kv::InferenceStateCapability,
        logical_context_tokens: Option<usize>,
        staged_transaction_rows: Option<u32>,
        cuda_resident_pool: core::CudaResidentPool,
        decode_workspace_reserve_bytes: u64,
    ) -> Result<Option<Arc<ManagedKvModelRuntime>>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_managed_model_cache_with_capacity_policy(
                model_instance,
                capability,
                logical_context_tokens,
                staged_transaction_rows,
                cuda_resident_pool,
                decode_workspace_reserve_bytes,
            )
        })
        .await
    }

    pub(crate) async fn load_managed_model_state(
        &self,
        model_instance: ModelInstanceId,
        retained_state: &crate::kv::v2::InferenceStateContract,
        logical_context_tokens: Option<usize>,
        minimum_tokens: u64,
        reserve: StateFitReserve,
        later_minimum_bytes: u64,
    ) -> Result<Arc<ManagedKvModelRuntime>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_managed_model_state(
                model_instance,
                retained_state,
                logical_context_tokens,
                minimum_tokens,
                reserve,
                later_minimum_bytes,
            )
        })
        .await
    }

    pub(crate) async fn portable_state_minimum_bytes(
        &self,
        retained_state: &crate::kv::v2::InferenceStateContract,
        minimum_tokens: u64,
    ) -> Result<Option<u64>> {
        self.core
            .read()
            .await
            .portable_state_minimum_bytes(retained_state, minimum_tokens)
    }

    pub(crate) async fn portable_state_minimum_bytes_with_rows(
        &self,
        retained_state: &crate::kv::v2::InferenceStateContract,
        minimum_tokens: u64,
        rows: (usize, usize),
    ) -> Result<Option<u64>> {
        self.core
            .read()
            .await
            .portable_state_minimum_bytes_with_rows(retained_state, minimum_tokens, rows)
    }

    pub(crate) async fn price_tensor_rows_with_requests(
        &self,
        model_instance: ModelInstanceId,
    ) -> Result<()> {
        let _step = self.gates.scope(Some(Some(model_instance))).await;
        self.core
            .write()
            .await
            .price_tensor_rows_with_requests(model_instance)
    }

    /// [`Self::load_managed_model_state`] on the model's own sealed
    /// `(retained, staged)` rows instead of the engine's: the same live fit
    /// above `minimum_tokens` per row, keeping `reserve`.
    /// See `EngineCore::load_managed_model_state_with_staged_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn load_managed_model_state_with_staged_rows(
        &self,
        model_instance: ModelInstanceId,
        retained_state: &crate::kv::v2::InferenceStateContract,
        logical_context_tokens: Option<usize>,
        staged_rows: usize,
        minimum_tokens: u64,
        reserve: StateFitReserve,
        later_minimum_bytes: u64,
    ) -> Result<Arc<ManagedKvModelRuntime>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_managed_model_state_with_staged_rows(
                model_instance,
                retained_state,
                logical_context_tokens,
                staged_rows,
                minimum_tokens,
                reserve,
                later_minimum_bytes,
            )
        })
        .await
    }

    pub(crate) async fn load_managed_model_state_with_rows(
        &self,
        model_instance: ModelInstanceId,
        retained_state: &crate::kv::v2::InferenceStateContract,
        logical_context_tokens: Option<usize>,
        rows: (usize, usize),
        minimum_tokens: u64,
        reserve: StateFitReserve,
    ) -> Result<Arc<ManagedKvModelRuntime>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_managed_model_state_with_portable_copies_and_rows(
                model_instance,
                retained_state,
                logical_context_tokens,
                1,
                rows,
                minimum_tokens,
                reserve,
                0,
            )
        })
        .await
    }

    /// [`Self::load_managed_model_state_with_rows`] for a pool the model
    /// sized for its rows; see
    /// `EngineCore::load_pooled_managed_model_state_with_portable_copies`.
    pub(crate) async fn load_pooled_managed_model_state_with_rows(
        &self,
        model_instance: ModelInstanceId,
        retained_state: &crate::kv::v2::InferenceStateContract,
        pool_tokens: usize,
        rows: (usize, usize),
        minimum_tokens: u64,
        reserve: StateFitReserve,
    ) -> Result<Arc<ManagedKvModelRuntime>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_pooled_managed_model_state_with_portable_copies(
                model_instance,
                retained_state,
                pool_tokens,
                1,
                rows,
                minimum_tokens,
                reserve,
            )
        })
        .await
    }

    pub(crate) async fn load_managed_model_state_with_row_limits(
        &self,
        model_instance: ModelInstanceId,
        retained_state: &crate::kv::v2::InferenceStateContract,
        logical_context_tokens: Option<usize>,
        retained_rows: usize,
        staged_rows: usize,
    ) -> Result<Arc<ManagedKvModelRuntime>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_managed_model_state_with_row_limits(
                model_instance,
                retained_state,
                logical_context_tokens,
                retained_rows,
                staged_rows,
            )
        })
        .await
    }

    pub(crate) async fn load_managed_model_state_with_portable_copies(
        &self,
        model_instance: ModelInstanceId,
        retained_state: &crate::kv::v2::InferenceStateContract,
        logical_context_tokens: Option<usize>,
        portable_state_copies: u32,
        rows: (usize, usize),
        minimum_tokens: u64,
    ) -> Result<Arc<ManagedKvModelRuntime>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_managed_model_state_with_portable_copies_and_rows(
                model_instance,
                retained_state,
                logical_context_tokens,
                portable_state_copies,
                rows,
                minimum_tokens,
                // ASR loads reconcile their observed weight growth.
                StateFitReserve::MeasuredUntracked,
                0,
            )
        })
        .await
    }

    /// [`Self::load_managed_model_state_with_portable_copies`] for a pool the
    /// caller sized across its rows; see
    /// `EngineCore::load_pooled_managed_model_state_with_portable_copies`.
    pub(crate) async fn load_pooled_managed_model_state_with_portable_copies(
        &self,
        model_instance: ModelInstanceId,
        retained_state: &crate::kv::v2::InferenceStateContract,
        pool_tokens: usize,
        portable_state_copies: u32,
        rows: (usize, usize),
        minimum_tokens: u64,
    ) -> Result<Arc<ManagedKvModelRuntime>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_pooled_managed_model_state_with_portable_copies(
                model_instance,
                retained_state,
                pool_tokens,
                portable_state_copies,
                rows,
                minimum_tokens,
                // ASR loads reconcile their observed weight growth.
                StateFitReserve::MeasuredUntracked,
            )
        })
        .await
    }

    pub(crate) async fn load_composite_retained_state(
        &self,
        model_instance: ModelInstanceId,
        contract: &crate::kv::v2::InferenceStateContract,
        static_domain: crate::kv::v2::StateDomainId,
        logical_context_tokens: Option<usize>,
        rows: (usize, usize),
        minimum_tokens: u64,
    ) -> Result<Arc<CompositeRetainedStateRuntimeV2>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_composite_retained_state(
                model_instance,
                contract,
                static_domain,
                logical_context_tokens,
                rows,
                minimum_tokens,
            )
        })
        .await
    }

    pub(crate) async fn load_retained_tensor_state(
        &self,
        model_instance: ModelInstanceId,
        contract: &crate::kv::v2::InferenceStateContract,
        sequence_capacity: u32,
    ) -> Result<Arc<RetainedTensorStateRuntimeV2>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.load_retained_tensor_state(model_instance, contract, sequence_capacity)
        })
        .await
    }

    pub(crate) async fn resolve_and_load_invocation_workspace(
        &self,
        model_instance: ModelInstanceId,
        adapter_instance: AdapterInstanceId,
        stage_graph: [u8; 32],
        stage: StageId,
        contract: &crate::kv::v2::InferenceStateContract,
        domain: &crate::kv::v2::InvocationWorkspaceDomain,
        slot_count: u32,
    ) -> Result<Arc<dyn crate::kv::v2::InvocationWorkspaceBackingV2>> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.resolve_and_load_invocation_workspace(
                model_instance,
                adapter_instance,
                stage_graph,
                stage,
                contract,
                domain,
                slot_count,
            )
        })
        .await
    }

    /// Retire the managed KV arenas for one exact loaded-model generation.
    pub async fn unload_managed_model_cache(
        &self,
        model_instance: ModelInstanceId,
    ) -> Result<bool> {
        self.with_core_on_device(Some(Some(model_instance)), |core| {
            core.unload_managed_model_cache(model_instance)
        })
        .await
    }

    /// Abort every request currently tracked by the engine.
    pub async fn abort_all_requests(&self) -> Vec<RequestId> {
        {
            let controls = self
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for control in controls.values() {
                control
                    .cancellation
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }
        let _step = self.gates.engine().await;
        let mut core = self.core.write().await;
        let aborted = core.abort_all_requests().await;
        self.request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clear();
        if !aborted.is_empty() {
            self.wake_notify.notify_one();
        }
        aborted
    }

    /// Check if a request is still tracked by the engine core.
    pub async fn has_request(&self, request_id: &RequestId) -> bool {
        let core = self.core.read().await;
        core.has_request(request_id)
    }

    /// Get model variants currently referenced by active engine requests.
    pub async fn active_model_variants(&self) -> HashSet<ModelVariant> {
        let core = self.core.read().await;
        core.active_model_variants()
    }

    /// Get the number of pending requests.
    pub async fn pending_requests(&self) -> usize {
        let core = self.core.read().await;
        core.pending_request_count()
    }

    /// Get the number of running requests.
    pub async fn running_requests(&self) -> usize {
        let core = self.core.read().await;
        core.running_request_count()
    }

    /// Pending and running counts and the KV snapshot for telemetry without
    /// waiting on a step: read from the core when no step holds it for
    /// writing, else the values last read (marked stale). Only the first
    /// call, with nothing cached, waits for the core.
    pub(crate) async fn core_telemetry(&self) -> EngineCoreTelemetry {
        let read = |core: &EngineCore| EngineCoreTelemetry {
            pending_requests: core.pending_request_count(),
            running_requests: core.running_request_count(),
            kv_cache: core.managed_kv_runtime_snapshot(),
            stale: false,
        };
        let cache = || {
            self.telemetry_cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
        };
        let fresh = match self.core.try_read() {
            Ok(core) => read(&core),
            Err(_) => {
                if let Some(cached) = cache().clone() {
                    return EngineCoreTelemetry {
                        stale: true,
                        ..cached
                    };
                }
                read(&*self.core.read().await)
            }
        };
        *cache() = Some(fresh.clone());
        fresh
    }

    /// Snapshot exact physical arena backing, page ownership, and counters.
    pub async fn kv_cache_snapshot(&self) -> ManagedKvRuntimeSnapshot {
        self.core.read().await.managed_kv_runtime_snapshot()
    }

    /// Check if scheduler currently has runnable or queued work.
    pub async fn has_pending_work(&self) -> bool {
        let core = self.core.read().await;
        core.has_pending_work() || {
            let audio = self
                .delivery_lanes
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            !audio.lanes.is_empty() || !audio.completed.is_empty()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::scheduler::ScheduledRequest;
    use super::*;
    use crate::backends::{BackendKind, DeviceProfile};
    use crate::error::Error;
    use crate::models::shared::chat::{ChatMediaInput, ChatMediaKind, ChatMessage, ChatRole};

    #[test]
    fn non_streaming_qwen_asr_shape_replaces_the_placeholder_before_admission() {
        let mut request = EngineCoreRequest::asr_bytes(vec![1, 2, 3]);
        assert!(!request.streaming);
        assert_eq!(
            request.num_prompt_tokens(),
            1,
            "fixture starts with a placeholder"
        );

        request
            .install_prepared_sequence_input_tokens(37, 64)
            .expect("exact multimodal shape");
        assert_eq!(request.num_prompt_tokens(), 37);
        assert!(request.uses_asr_retained_sequence());
        assert!(request
            .install_prepared_asr_long_form_atomic(
                crate::engine::PlannedAsrChunks::unexecuted_for_tests()
            )
            .is_err());
    }

    #[test]
    fn direct_lfm25_audio_asr_route_requires_a_complete_normal_or_long_form_pair() {
        Engine::validate_direct_lfm25_audio_asr_preparation_pair(None, None)
            .expect("long-form route has neither prompt tokens nor a retained artifact");
        let error = Engine::validate_direct_lfm25_audio_asr_preparation_pair(Some(32), None)
            .expect_err("normal route cannot omit its retained artifact");
        assert!(error
            .to_string()
            .contains("route and prepared artifact disagree"));
    }

    #[test]
    fn direct_qwen_asr_normal_route_installs_the_encoder_artifact_before_core_admission() {
        let variant = ModelVariant::Qwen3Asr06BGguf;
        let request = EngineCoreRequest::asr_bytes(vec![1, 2, 3]).with_model_variant(variant);
        let artifact =
            Arc::new(Qwen3AsrPreparedAudio::for_test(7, 16).expect("test encoder artifact"));

        let prepared = Engine::finalize_direct_qwen_asr_preparation(
            request,
            variant,
            vec![0.0; 16_000],
            16_000,
            crate::engine::PlannedAsrChunks::unexecuted_for_tests(),
            4_096,
            Some(32),
            Some(artifact.clone()),
        )
        .expect("normal direct Qwen3 ASR preparation");

        assert!(prepared.uses_asr_retained_sequence());
        assert_eq!(prepared.num_prompt_tokens(), 32);
        assert_eq!(
            prepared
                .prepared_asr_encoder_artifact_retained_bytes()
                .unwrap(),
            7 * 16 * std::mem::size_of::<f32>() as u64
        );
        assert!(Arc::ptr_eq(
            &prepared
                .prepared_asr_encoder_artifact_for_executor()
                .unwrap()
                .expect("installed artifact"),
            &artifact,
        ));
    }

    #[test]
    fn direct_qwen_asr_long_form_route_retains_no_encoder_artifact() {
        let variant = ModelVariant::Qwen3Asr06BGguf;
        let request = EngineCoreRequest::asr_bytes(vec![1, 2, 3]).with_model_variant(variant);

        let prepared = Engine::finalize_direct_qwen_asr_preparation(
            request,
            variant,
            vec![0.0; 16_000],
            16_000,
            crate::engine::PlannedAsrChunks::unexecuted_for_tests(),
            4_096,
            None,
            None,
        )
        .expect("long-form direct Qwen3 ASR preparation");

        assert!(prepared.uses_asr_long_form_atomic());
        assert!(prepared
            .prepared_asr_encoder_artifact_for_executor()
            .unwrap()
            .is_none());
        assert_eq!(
            prepared
                .prepared_asr_encoder_artifact_retained_bytes()
                .unwrap(),
            0
        );
    }

    #[test]
    fn direct_whisper_normal_route_installs_exact_prepared_window() {
        let variant = ModelVariant::WhisperLargeV3Turbo;
        let request = EngineCoreRequest::asr_bytes(vec![1, 2, 3]).with_model_variant(variant);
        let artifact = Arc::new(
            crate::models::architectures::whisper::asr::WhisperPreparedWindow::for_test(7, 4, 16)
                .unwrap(),
        );
        let expected_bytes = artifact.resident_tensor_bytes().unwrap();
        let prepared = Engine::finalize_direct_whisper_asr_preparation(
            request,
            variant,
            vec![0.0; 16_000],
            16_000,
            crate::engine::PlannedAsrChunks::unexecuted_for_tests(),
            448,
            Some(12),
            Some(artifact.clone()),
        )
        .unwrap();
        assert!(prepared.uses_asr_retained_sequence());
        assert_eq!(prepared.num_prompt_tokens(), 12);
        assert_eq!(
            prepared
                .prepared_asr_encoder_artifact_retained_bytes()
                .unwrap(),
            expected_bytes
        );
        assert!(Arc::ptr_eq(
            &prepared
                .prepared_whisper_window_for_executor()
                .unwrap()
                .unwrap(),
            &artifact,
        ));
    }

    #[test]
    fn direct_whisper_long_form_route_retains_no_prepared_window() {
        let variant = ModelVariant::WhisperLargeV3Turbo;
        let request = EngineCoreRequest::asr_bytes(vec![1, 2, 3]).with_model_variant(variant);
        let prepared = Engine::finalize_direct_whisper_asr_preparation(
            request,
            variant,
            vec![0.0; 16_000],
            16_000,
            crate::engine::PlannedAsrChunks::unexecuted_for_tests(),
            448,
            None,
            None,
        )
        .unwrap();
        assert!(prepared.uses_asr_long_form_atomic());
        assert!(prepared
            .prepared_whisper_window_for_executor()
            .unwrap()
            .is_none());
        assert_eq!(
            prepared
                .prepared_asr_encoder_artifact_retained_bytes()
                .unwrap(),
            0
        );
    }

    #[test]
    fn direct_vibevoice_long_form_route_retains_no_prepared_artifact() {
        let variant = ModelVariant::VibeVoiceAsr;
        let request = EngineCoreRequest::asr_bytes(vec![1, 2, 3]).with_model_variant(variant);
        let prepared = Engine::finalize_direct_vibevoice_asr_preparation(
            request,
            variant,
            vec![0.0; 16_000],
            16_000,
            crate::engine::PlannedAsrChunks::unexecuted_for_tests(),
            4_096,
            None,
            None,
        )
        .unwrap();
        assert!(prepared.uses_asr_long_form_atomic());
        assert!(prepared
            .prepared_vibevoice_artifact_for_executor()
            .unwrap()
            .is_none());
        assert_eq!(
            prepared
                .prepared_asr_encoder_artifact_retained_resources()
                .unwrap(),
            (0, 0)
        );
    }

    #[test]
    fn direct_vibevoice_retained_route_prices_the_duration_budget() {
        let variant = ModelVariant::VibeVoiceAsr;
        let prepare = |auto: bool, max_tokens: usize, seconds: usize, context: usize| {
            let mut request =
                EngineCoreRequest::asr_bytes(vec![1, 2, 3]).with_model_variant(variant);
            request.asr_auto_max_tokens = auto;
            request.params.max_tokens = max_tokens;
            let artifact = VibeVoiceAsrPreparedArtifact::for_test(64, 4..8, 12_800, 2).unwrap();
            Engine::finalize_direct_vibevoice_asr_preparation(
                request,
                variant,
                vec![0.0; 16_000 * seconds],
                16_000,
                crate::engine::PlannedAsrChunks::unexecuted_for_tests(),
                context,
                Some(64),
                Some(Arc::new(artifact)),
            )
            .unwrap()
            .params
            .max_tokens
        };

        // An omitted budget is admitted at the 32768 ceiling, then narrowed to
        // the clip's duration budget before the context clamp.
        assert_eq!(prepare(true, 32_768, 60, 131_072), 976);
        assert_eq!(prepare(true, 32_768, 10, 131_072), 512);
        assert_eq!(prepare(true, 32_768, 60, 564), 500);
        assert_eq!(prepare(false, 200, 60, 131_072), 200);
    }

    struct EndlessSequenceExecutor;

    impl EndlessSequenceExecutor {
        fn outputs(scheduled: &[ScheduledRequest]) -> Vec<ExecutorStepResult> {
            scheduled
                .iter()
                .map(|entry| {
                    ExecutorStepResult::new(
                        entry,
                        ExecutorOutput {
                            request_id: entry.request_id.clone(),
                            audio: None,
                            text: None,
                            input_transcription: None,
                            tokens_processed: usize::from(entry.is_prefill) * entry.num_tokens,
                            tokens_generated: usize::from(!entry.is_prefill),
                            finished: false,
                            phase_timing_override: None,
                            asr_diagnostics: None,
                            error: None,
                            logprobs: Vec::new(),
                        },
                    )
                })
                .collect()
        }
    }

    impl ModelExecutor for EndlessSequenceExecutor {
        fn execution_profile(&self, request: &EngineCoreRequest) -> Option<ExecutionProfile> {
            let mut profile = ExecutionProfile::fail_closed(
                BackendKind::Cpu,
                request.model_variant,
                ExecutionMode::Sequence,
            );
            profile.prefill = PrefillMode::Full;
            Some(profile)
        }

        fn execute_prefill(
            &self,
            _requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            Ok(Self::outputs(scheduled))
        }

        fn execute_decode(
            &self,
            _requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            Ok(Self::outputs(scheduled))
        }

        fn is_ready(&self) -> bool {
            true
        }

        fn initialize(&mut self) -> Result<()> {
            Ok(())
        }

        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }

        fn cleanup_request(&self, _request_id: &str) -> executor::CacheReleaseReport {
            executor::CacheReleaseReport::confirmed(1)
        }
    }

    struct ImmediateTerminalExecutor {
        max_batch_width: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ImmediateTerminalExecutor {
        fn new(max_batch_width: Arc<std::sync::atomic::AtomicUsize>) -> Self {
            Self { max_batch_width }
        }

        fn outputs(&self, scheduled: &[ScheduledRequest]) -> Vec<ExecutorStepResult> {
            use std::sync::atomic::Ordering;

            self.max_batch_width
                .fetch_max(scheduled.len(), Ordering::Relaxed);
            let dispatch = if scheduled.len() > 1 {
                BatchDispatch::new(BatchDispatchKind::TensorStatic, scheduled.len())
            } else {
                BatchDispatch::serial()
            };
            scheduled
                .iter()
                .map(|entry| {
                    ExecutorStepResult::new(
                        entry,
                        ExecutorOutput {
                            request_id: entry.request_id.clone(),
                            audio: None,
                            text: Some(format!("done-{}", entry.request_id)),
                            input_transcription: None,
                            tokens_processed: entry.num_tokens.max(1),
                            tokens_generated: 1,
                            finished: true,
                            phase_timing_override: None,
                            asr_diagnostics: None,
                            error: None,
                            logprobs: Vec::new(),
                        },
                    )
                    .with_dispatch(dispatch)
                })
                .collect()
        }
    }

    impl ModelExecutor for ImmediateTerminalExecutor {
        fn execution_profile(&self, request: &EngineCoreRequest) -> Option<ExecutionProfile> {
            let mut profile = ExecutionProfile::fail_closed(
                BackendKind::Cpu,
                request.model_variant,
                ExecutionMode::Sequence,
            );
            profile.prefill = PrefillMode::Full;
            profile.prefill_batch = NativeBatchMode::Static;
            profile.decode_batch = NativeBatchMode::Static;
            profile.concurrency = ConcurrencyClass::Batchable;
            profile.max_batch_size = 8;
            profile.resolved_from_loaded_model = true;
            Some(profile)
        }

        fn execute_prefill(
            &self,
            _requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            Ok(self.outputs(scheduled))
        }

        fn execute_decode(
            &self,
            _requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            Ok(self.outputs(scheduled))
        }

        fn is_ready(&self) -> bool {
            true
        }

        fn initialize(&mut self) -> Result<()> {
            Ok(())
        }

        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }

        fn cleanup_request(&self, _request_id: &str) -> executor::CacheReleaseReport {
            executor::CacheReleaseReport::confirmed(1)
        }
    }

    struct BlockingForwardExecutor {
        entered: std::sync::Mutex<Option<oneshot::Sender<()>>>,
        release: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    }

    struct IncrementalBlockingExecutor {
        emitted: std::sync::Mutex<Option<oneshot::Sender<()>>>,
        release: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        variant: ModelVariant,
    }

    struct ReverseTerminalExecutor {
        slow_request: RequestId,
        slow_entered: std::sync::Mutex<Option<oneshot::Sender<()>>>,
        release: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        cleanup: Arc<std::sync::Mutex<Vec<RequestId>>>,
        variant: ModelVariant,
    }

    impl ModelExecutor for ReverseTerminalExecutor {
        fn execution_profile(&self, _request: &EngineCoreRequest) -> Option<ExecutionProfile> {
            let mut profile = ExecutionProfile::fail_closed(
                BackendKind::Cpu,
                Some(self.variant),
                ExecutionMode::Atomic,
            );
            profile.concurrency = ConcurrencyClass::Batchable;
            profile.physical_launch_policy = PhysicalLaunchPolicy::concurrent(2).unwrap();
            profile.max_batch_size = 2;
            profile.resolved_from_loaded_model = true;
            Some(profile)
        }

        fn execute_physical_batch(
            &self,
            execution: PhysicalBatchExecution<'_>,
        ) -> PhysicalDispatchResult {
            execution.validate().expect("test physical batch");
            let request = execution.requests[0];
            if request.id == self.slow_request {
                if let Some(entered) = self
                    .slow_entered
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take()
                {
                    let _ = entered.send(());
                }
                let (released, wake) = self.release.as_ref();
                let mut released = released.lock().unwrap_or_else(|poison| poison.into_inner());
                while !*released {
                    released = wake
                        .wait(released)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
            } else {
                request
                    .stream_staging_buffer()
                    .push_with_policy(
                        StreamingOutput {
                            request_id: request.id.clone(),
                            sequence: 0,
                            samples: Vec::new(),
                            sample_rate: 0,
                            is_final: false,
                            text: Some("fast-progress".to_string()),
                            stats: None,
                            asr_progress: None,
                            logprobs: Vec::new(),
                        },
                        request.stream_policy,
                    )
                    .expect("publish fast progress");
            }
            let dispatch = execution.expected_dispatch();
            Ok(execution
                .scheduled
                .iter()
                .map(|scheduled| {
                    ExecutorStepResult::new(
                        scheduled,
                        ExecutorOutput::terminal(scheduled.request_id.clone()),
                    )
                    .with_dispatch(dispatch)
                })
                .collect())
        }

        fn execute_prefill(
            &self,
            _requests: &[&EngineCoreRequest],
            _scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            unreachable!("physical boundary must own dispatch")
        }

        fn execute_decode(
            &self,
            _requests: &[&EngineCoreRequest],
            _scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            unreachable!("physical boundary must own dispatch")
        }

        fn is_ready(&self) -> bool {
            true
        }
        fn initialize(&mut self) -> Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }

        fn cleanup_session(&self, session: &SessionKey) -> CacheReleaseReport {
            self.cleanup
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .push(session.request_id.clone());
            CacheReleaseReport::confirmed(1)
        }
    }

    impl IncrementalBlockingExecutor {
        fn execute(
            &self,
            requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            let request = requests
                .first()
                .copied()
                .ok_or_else(|| Error::InferenceError("missing test request".to_string()))?;
            let scheduled = scheduled
                .first()
                .ok_or_else(|| Error::InferenceError("missing test schedule".to_string()))?;
            let staging = request.stream_staging_buffer();
            if !staging.has_incremental_binding() {
                return Err(Error::InferenceError(
                    "test request was not bound for incremental publication".to_string(),
                ));
            }
            staging.push_with_policy(
                StreamingOutput {
                    request_id: request.id.clone(),
                    sequence: 0,
                    samples: Vec::new(),
                    sample_rate: 0,
                    is_final: false,
                    text: Some("first delta".to_string()),
                    stats: None,
                    asr_progress: None,
                    logprobs: Vec::new(),
                },
                request.stream_policy,
            )?;
            if let Some(emitted) = self
                .emitted
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .take()
            {
                let _ = emitted.send(());
            }

            tokio::task::block_in_place(|| {
                let (released, wake) = self.release.as_ref();
                let mut released = released.lock().unwrap_or_else(|poison| poison.into_inner());
                while !*released {
                    released = wake
                        .wait(released)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
            });

            staging.push_with_policy(
                StreamingOutput {
                    request_id: request.id.clone(),
                    sequence: 1,
                    samples: Vec::new(),
                    sample_rate: 0,
                    is_final: true,
                    text: None,
                    stats: None,
                    asr_progress: None,
                    logprobs: Vec::new(),
                },
                request.stream_policy,
            )?;
            let mut result = ExecutorStepResult::new(
                scheduled,
                ExecutorOutput {
                    request_id: request.id.clone(),
                    audio: None,
                    text: Some("first delta".to_string()),
                    input_transcription: None,
                    tokens_processed: scheduled.num_tokens.max(1),
                    tokens_generated: 1,
                    finished: true,
                    phase_timing_override: None,
                    asr_diagnostics: None,
                    error: None,
                    logprobs: Vec::new(),
                },
            );
            result.staged_stream_outputs = request.take_staged_stream_outputs()?;
            Ok(vec![result])
        }
    }

    impl ModelExecutor for IncrementalBlockingExecutor {
        fn execution_profile(&self, _request: &EngineCoreRequest) -> Option<ExecutionProfile> {
            Some(ExecutionProfile::fail_closed(
                BackendKind::Cpu,
                Some(self.variant),
                ExecutionMode::Atomic,
            ))
        }

        fn execute_prefill(
            &self,
            requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            self.execute(requests, scheduled)
        }

        fn execute_decode(
            &self,
            requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            self.execute(requests, scheduled)
        }

        fn is_ready(&self) -> bool {
            true
        }

        fn initialize(&mut self) -> Result<()> {
            Ok(())
        }

        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }

        fn cleanup_session(&self, _session: &SessionKey) -> CacheReleaseReport {
            CacheReleaseReport::confirmed(1)
        }
    }

    impl BlockingForwardExecutor {
        fn execute(&self, scheduled: &[ScheduledRequest]) -> Vec<ExecutorStepResult> {
            // Only the first call blocks; later calls must not wait on it.
            let entered = self
                .entered
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .take();
            if let Some(entered) = entered {
                let _ = entered.send(());
                let (released, wake) = self.release.as_ref();
                let mut released = released.lock().unwrap_or_else(|poison| poison.into_inner());
                while !*released {
                    released = wake
                        .wait(released)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
            }

            scheduled
                .iter()
                .map(|entry| {
                    ExecutorStepResult::new(
                        entry,
                        ExecutorOutput {
                            request_id: entry.request_id.clone(),
                            audio: None,
                            text: Some("done".to_string()),
                            input_transcription: None,
                            tokens_processed: entry.num_tokens.max(1),
                            tokens_generated: 1,
                            finished: true,
                            phase_timing_override: None,
                            asr_diagnostics: None,
                            error: None,
                            logprobs: Vec::new(),
                        },
                    )
                })
                .collect()
        }
    }

    impl ModelExecutor for BlockingForwardExecutor {
        fn execute_prefill(
            &self,
            _requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            Ok(self.execute(scheduled))
        }

        fn execute_decode(
            &self,
            _requests: &[&EngineCoreRequest],
            scheduled: &[ScheduledRequest],
        ) -> Result<Vec<ExecutorStepResult>> {
            Ok(self.execute(scheduled))
        }

        fn is_ready(&self) -> bool {
            true
        }

        fn initialize(&mut self) -> Result<()> {
            Ok(())
        }

        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }

        fn cleanup_request(&self, _request_id: &str) -> executor::CacheReleaseReport {
            executor::CacheReleaseReport::confirmed(1)
        }
    }

    fn immediate_terminal_request(id: &str) -> EngineCoreRequest {
        let mut request = EngineCoreRequest::tts(format!("terminal output for {id}"));
        request.id = id.to_string();
        request.prompt_tokens = vec![1];
        request
    }

    fn engine_with_test_executor(executor: Box<dyn ModelExecutor>) -> Engine {
        let core = EngineCore::new_with_unified_executor(
            EngineCoreConfig::default(),
            executor::UnifiedExecutor::new_for_test(executor),
        )
        .unwrap();
        engine_around_core(core)
    }

    /// An engine driving `core` through the production step driver.
    pub(super) fn engine_around_core(core: EngineCore) -> Engine {
        let config = core.config().clone();
        Engine {
            live_demand: core.live_demand_board(),
            core: Arc::new(RwLock::new(core)),
            gates: StepGates::new(config.lane_step_drivers),
            request_processor: RequestProcessor::new(config.clone()),
            direct_request_preparation_permits: Arc::new(Semaphore::new(
                config.max_batch_size.max(1),
            )),
            config,
            model_registry: None,
            metrics: Arc::new(RwLock::new(EngineMetrics::default())),
            wake_notify: Arc::new(Notify::new()),
            request_controls: Arc::new(std::sync::Mutex::new(HashMap::new())),
            completion_mailboxes: Arc::new(std::sync::Mutex::new(HashMap::new())),
            delivery_lanes: Arc::new(std::sync::Mutex::new(DeliveryLaneState::default())),
            pending_aborts: Arc::new(PendingAborts::default()),
            next_completion_registration: std::sync::atomic::AtomicU64::new(1),
            telemetry_cache: std::sync::Mutex::new(None),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_lane_steps_and_aborts_while_another_lane_dispatch_runs() {
        /// Unblocks the held dispatch when dropped, also on a failed
        /// assertion, so the runtime can shut down.
        struct Release(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
        impl Drop for Release {
            fn drop(&mut self) {
                let (released, wake) = self.0.as_ref();
                *released.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
                wake.notify_all();
            }
        }
        let (entered_tx, entered_rx) = oneshot::channel();
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let releaser = Release(release.clone());
        let core = EngineCore::new_with_unified_executor(
            EngineCoreConfig {
                lane_step_drivers: true,
                max_batch_size: 1,
                ..Default::default()
            },
            executor::UnifiedExecutor::new_for_test(Box::new(BlockingForwardExecutor {
                entered: std::sync::Mutex::new(Some(entered_tx)),
                release: release.clone(),
            })),
        )
        .unwrap();
        let engine = Arc::new(engine_around_core(core));
        let (held, free) = (ModelInstanceId::new(1), ModelInstanceId::new(2));
        for (id, model) in [("held", held), ("free", free), ("free-queued", free)] {
            let mut request = immediate_terminal_request(id);
            request.bind_model_instance(model).unwrap();
            engine.core.write().await.add_request(request).unwrap();
        }

        let held_step = {
            let engine = engine.clone();
            tokio::spawn(async move { engine.step_lane_for_dispatch(Some(held)).await })
        };
        entered_rx.await.unwrap();
        // The held lane's dispatch is running: the other lane still steps,
        // and an abort in it waits only for that lane.
        let outputs = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            engine.step_lane_for_dispatch(Some(free)),
        )
        .await
        .expect("the free lane steps while the held lane's dispatch runs")
        .unwrap();
        assert!(outputs
            .iter()
            .any(|output| output.request_id == "free" && output.is_finished));
        let aborted = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            engine.abort_request(&"free-queued".to_string()),
        )
        .await
        .expect("an abort in the free lane does not wait for the held lane")
        .unwrap();
        assert!(aborted);

        drop(releaser);
        let outputs = held_step.await.unwrap().unwrap();
        assert!(outputs
            .iter()
            .any(|output| output.request_id == "held" && output.is_finished));
    }

    #[tokio::test]
    async fn credited_audio_delivery_does_not_block_peers_or_overtake_terminal() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let context = OwnedStepContext {
            core: engine.core.clone(),
            gates: engine.gates.clone(),
            metrics: engine.metrics.clone(),
            request_controls: engine.request_controls.clone(),
            completion_mailboxes: engine.completion_mailboxes.clone(),
            delivery_lanes: engine.delivery_lanes.clone(),
            wake_notify: engine.wake_notify.clone(),
            pending_aborts: engine.pending_aborts.clone(),
        };
        let session = SessionKey::new("slow-audio".into(), 1);
        let (tx, mut rx) = mpsc::channel(1);
        let chunk = |sequence| StreamingOutput {
            request_id: "slow-audio".into(),
            sequence,
            samples: vec![0.25],
            sample_rate: 24000,
            is_final: false,
            text: None,
            stats: None,
            asr_progress: None,
            logprobs: Vec::new(),
        };
        tx.send(chunk(0)).await.unwrap();
        context.enqueue_lane_delivery(
            session.clone(),
            LaneMessage {
                predecessor: None,
                delivery: Some(executor::CommittedStreamDelivery::new(
                    session.clone(),
                    tx,
                    EngineStreamPolicy::BlockWithDeadline { timeout_ms: 1000 },
                    vec![chunk(1)],
                )),
                terminal: None,
            },
        );
        let mut processor = OutputProcessor::new(24000);
        let terminal = processor.process(
            executor::ExecutorOutput {
                request_id: session.request_id.clone(),
                audio: None,
                text: None,
                input_transcription: None,
                tokens_processed: 0,
                tokens_generated: 1,
                finished: true,
                phase_timing_override: None,
                asr_diagnostics: None,
                error: None,
                logprobs: Vec::new(),
            },
            session.epoch,
            Duration::from_millis(1),
        );
        context.enqueue_lane_delivery(
            session.clone(),
            LaneMessage {
                predecessor: None,
                delivery: None,
                terminal: Some(terminal),
            },
        );
        // A full client channel cannot hold the engine step mutex or delay a
        // peer's normal terminal request.
        let peer = engine.generate(immediate_terminal_request("peer-audio"));
        let peer_output = tokio::time::timeout(Duration::from_millis(500), peer)
            .await
            .unwrap()
            .unwrap();
        assert!(peer_output.is_finished);
        assert!(engine.delivery_lanes.lock().unwrap().completed.is_empty());
        assert_eq!(rx.recv().await.unwrap().sequence, 0);
        assert_eq!(rx.recv().await.unwrap().sequence, 1);
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if !engine.delivery_lanes.lock().unwrap().completed.is_empty() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let state = engine.delivery_lanes.lock().unwrap();
        assert!(!state.lanes.contains_key(&session));
        assert_eq!(state.completed.front().unwrap().request_id, "slow-audio");
    }

    fn owned_step_context(engine: &Engine) -> OwnedStepContext {
        OwnedStepContext {
            core: engine.core.clone(),
            gates: engine.gates.clone(),
            metrics: engine.metrics.clone(),
            request_controls: engine.request_controls.clone(),
            completion_mailboxes: engine.completion_mailboxes.clone(),
            delivery_lanes: engine.delivery_lanes.clone(),
            wake_notify: engine.wake_notify.clone(),
            pending_aborts: engine.pending_aborts.clone(),
        }
    }

    fn register_test_control(engine: &Engine, session: &SessionKey) {
        engine.request_controls.lock().unwrap().insert(
            session.request_id.clone(),
            RequestControl {
                session_epoch: session.epoch,
                cancellation: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                model_variant: None,
            },
        );
    }

    fn finished_output(session: &SessionKey) -> EngineOutput {
        OutputProcessor::new(24000).process(
            executor::ExecutorOutput {
                request_id: session.request_id.clone(),
                audio: None,
                text: None,
                input_transcription: None,
                tokens_processed: 0,
                tokens_generated: 1,
                finished: true,
                phase_timing_override: None,
                asr_diagnostics: None,
                error: None,
                logprobs: Vec::new(),
            },
            session.epoch,
            Duration::from_millis(1),
        )
    }

    async fn wait_for_lane_completion(engine: &Engine, session: &SessionKey) -> EngineOutput {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                {
                    let mut state = engine.delivery_lanes.lock().unwrap();
                    if let Some(index) = state
                        .completed
                        .iter()
                        .position(|output| output.request_id == session.request_id)
                    {
                        return state.completed.remove(index).unwrap();
                    }
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the lane completes its terminal")
    }

    /// SCH-F10: committed TTS audio without output credits used to be
    /// delivered while the step held the step gate, waiting up to its 30 s
    /// backpressure deadline on a reader that stopped reading, so every
    /// other request stalled behind it. It now continues from the session's
    /// lane: the step returns at once, a concurrent request completes, and
    /// the TTS terminal still follows its audio.
    #[tokio::test]
    async fn slow_tts_reader_does_not_stall_a_concurrent_request() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let context = owned_step_context(&engine);
        let session = SessionKey::new("slow-tts".into(), 1);
        register_test_control(&engine, &session);
        let (tx, mut rx) = mpsc::channel(1);
        let chunk = |sequence| StreamingOutput {
            request_id: "slow-tts".into(),
            sequence,
            samples: vec![0.25],
            sample_rate: 24000,
            is_final: false,
            text: None,
            stats: None,
            asr_progress: None,
            logprobs: Vec::new(),
        };
        tx.send(chunk(0)).await.unwrap();
        let routed = tokio::time::timeout(
            Duration::from_millis(500),
            context.route_committed(
                core::CommittedEngineStep {
                    outputs: vec![finished_output(&session)],
                    stream_deliveries: vec![executor::CommittedStreamDelivery::new(
                        session.clone(),
                        tx,
                        EngineStreamPolicy::BlockWithDeadline { timeout_ms: 30_000 },
                        vec![chunk(1)],
                    )],
                },
                false,
            ),
        )
        .await
        .expect("a full TTS reader held the step")
        .unwrap();
        assert!(routed.is_empty(), "the terminal waits behind its audio");

        let peer = engine.generate(immediate_terminal_request("peer-request"));
        let peer_output = tokio::time::timeout(Duration::from_millis(500), peer)
            .await
            .expect("the peer waited on the TTS reader")
            .unwrap();
        assert!(peer_output.is_finished);

        assert_eq!(rx.recv().await.unwrap().sequence, 0);
        assert_eq!(rx.recv().await.unwrap().sequence, 1);
        let terminal = wait_for_lane_completion(&engine, &session).await;
        assert!(terminal.error.is_none(), "{:?}", terminal.error);
    }

    /// The engine stream hop used to fail a chat stream whose 64-slot channel
    /// was full. A lagging reader now receives the text it missed merged into
    /// fewer deltas, numbered consecutively, then the final marker and the
    /// terminal output.
    #[tokio::test]
    async fn lagging_text_reader_receives_coalesced_deltas_instead_of_a_failure() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let context = owned_step_context(&engine);
        let session = SessionKey::new("lagging-chat".into(), 1);
        register_test_control(&engine, &session);
        let (tx, mut rx) = mpsc::channel(2);
        let output = |sequence, text: Option<&str>| StreamingOutput {
            request_id: "lagging-chat".into(),
            sequence,
            samples: Vec::new(),
            sample_rate: 0,
            is_final: text.is_none(),
            text: text.map(str::to_string),
            stats: None,
            asr_progress: None,
            logprobs: Vec::new(),
        };
        let pieces = ["a", "b", "c", "d", "e"];
        for (sequence, piece) in pieces.iter().enumerate() {
            let routed = context
                .route_committed(
                    core::CommittedEngineStep {
                        outputs: Vec::new(),
                        stream_deliveries: vec![executor::CommittedStreamDelivery::new(
                            session.clone(),
                            tx.clone(),
                            EngineStreamPolicy::FailOnFull,
                            vec![output(sequence, Some(piece))],
                        )],
                    },
                    false,
                )
                .await
                .unwrap();
            assert!(routed.is_empty());
        }
        let routed = context
            .route_committed(
                core::CommittedEngineStep {
                    outputs: vec![finished_output(&session)],
                    stream_deliveries: vec![executor::CommittedStreamDelivery::new(
                        session.clone(),
                        tx,
                        EngineStreamPolicy::FailOnFull,
                        vec![output(pieces.len(), None)],
                    )],
                },
                false,
            )
            .await
            .unwrap();
        assert!(routed.is_empty(), "the terminal waits behind its text");

        let mut received = Vec::new();
        while let Some(output) = rx.recv().await {
            let last = output.is_final;
            received.push(output);
            if last {
                break;
            }
        }
        let text = received
            .iter()
            .filter_map(|output| output.text.as_deref())
            .collect::<String>();
        assert_eq!(text, "abcde");
        assert!(received.len() < pieces.len() + 1, "{received:?}");
        for (index, output) in received.iter().enumerate() {
            assert_eq!(output.sequence, index, "{received:?}");
        }
        let terminal = wait_for_lane_completion(&engine, &session).await;
        assert!(terminal.error.is_none(), "{:?}", terminal.error);
    }

    /// SCH-F11: a decode row deferred to a retry time used to wait out the
    /// idle backoff (up to 50 ms) after its retry time. The idle wait now
    /// ends at the retry time.
    #[tokio::test]
    async fn idle_wait_ends_at_a_deferred_rows_retry_time() {
        let engine = engine_with_test_executor(Box::new(EndlessSequenceExecutor));
        let mut request = EngineCoreRequest::tts("deferred row");
        request.id = "deferred-row".to_string();
        request.prompt_tokens = vec![1];
        request.params.max_tokens = usize::MAX;
        engine.core.write().await.add_request(request).unwrap();
        engine.step().await.unwrap();
        let session = engine
            .request_session_key(&"deferred-row".to_string())
            .await
            .expect("admitted");
        let retry_at = Instant::now() + Duration::from_millis(30);
        assert!(engine
            .core
            .write()
            .await
            .defer_execution_retry_for_test(&session, retry_at));

        let started = Instant::now();
        engine.idle_wait(Duration::from_secs(5), None).await;
        let waited = started.elapsed();
        assert!(Instant::now() >= retry_at, "{waited:?}");
        assert!(waited < Duration::from_secs(1), "{waited:?}");
    }

    #[tokio::test]
    async fn closed_audio_lane_reports_failure_before_terminal_completion() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let context = OwnedStepContext {
            core: engine.core.clone(),
            gates: engine.gates.clone(),
            metrics: engine.metrics.clone(),
            request_controls: engine.request_controls.clone(),
            completion_mailboxes: engine.completion_mailboxes.clone(),
            delivery_lanes: engine.delivery_lanes.clone(),
            wake_notify: engine.wake_notify.clone(),
            pending_aborts: engine.pending_aborts.clone(),
        };
        let session = SessionKey::new("closed-audio".into(), 7);
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let chunk = StreamingOutput {
            request_id: session.request_id.clone(),
            sequence: 0,
            samples: vec![0.25],
            sample_rate: 24000,
            is_final: false,
            text: None,
            stats: None,
            asr_progress: None,
            logprobs: Vec::new(),
        };
        context.enqueue_lane_delivery(
            session.clone(),
            LaneMessage {
                predecessor: None,
                delivery: Some(executor::CommittedStreamDelivery::new(
                    session.clone(),
                    tx,
                    EngineStreamPolicy::FailOnFull,
                    vec![chunk],
                )),
                terminal: None,
            },
        );
        let terminal = OutputProcessor::new(24000).process(
            executor::ExecutorOutput {
                request_id: session.request_id.clone(),
                audio: None,
                text: None,
                input_transcription: None,
                tokens_processed: 0,
                tokens_generated: 1,
                finished: true,
                phase_timing_override: None,
                asr_diagnostics: None,
                error: None,
                logprobs: Vec::new(),
            },
            session.epoch,
            Duration::from_millis(1),
        );
        context.enqueue_lane_delivery(
            session.clone(),
            LaneMessage {
                predecessor: None,
                delivery: None,
                terminal: Some(terminal),
            },
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if !engine.delivery_lanes.lock().unwrap().completed.is_empty() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let state = engine.delivery_lanes.lock().unwrap();
        assert!(!state.lanes.contains_key(&session));
        let terminal = state.completed.front().unwrap();
        assert_eq!(terminal.sequence_id, 7);
        assert_eq!(terminal.finish_reason, Some(OutputFinishReason::Error));
        assert!(terminal.error.as_ref().unwrap().contains("delivery"));
    }

    #[tokio::test]
    async fn audio_lane_cancellation_interrupts_a_blocked_consumer() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let session = SessionKey::new("cancel-audio".into(), 9);
        let cancellation = Arc::new(std::sync::atomic::AtomicBool::new(false));
        engine.request_controls.lock().unwrap().insert(
            session.request_id.clone(),
            RequestControl {
                session_epoch: session.epoch,
                cancellation: cancellation.clone(),
                model_variant: None,
            },
        );
        let context = OwnedStepContext {
            core: engine.core.clone(),
            gates: engine.gates.clone(),
            metrics: engine.metrics.clone(),
            request_controls: engine.request_controls.clone(),
            completion_mailboxes: engine.completion_mailboxes.clone(),
            delivery_lanes: engine.delivery_lanes.clone(),
            wake_notify: engine.wake_notify.clone(),
            pending_aborts: engine.pending_aborts.clone(),
        };
        let (tx, mut rx) = mpsc::channel(1);
        let chunk = |sequence| StreamingOutput {
            request_id: session.request_id.clone(),
            sequence,
            samples: vec![0.25],
            sample_rate: 24000,
            is_final: false,
            text: None,
            stats: None,
            asr_progress: None,
            logprobs: Vec::new(),
        };
        tx.send(chunk(0)).await.unwrap();
        context.enqueue_lane_delivery(
            session.clone(),
            LaneMessage {
                predecessor: None,
                delivery: Some(executor::CommittedStreamDelivery::new(
                    session.clone(),
                    tx,
                    EngineStreamPolicy::BlockWithDeadline { timeout_ms: 60000 },
                    vec![chunk(1)],
                )),
                terminal: None,
            },
        );
        let terminal = OutputProcessor::new(24000).process(
            executor::ExecutorOutput {
                request_id: session.request_id.clone(),
                audio: None,
                text: None,
                input_transcription: None,
                tokens_processed: 0,
                tokens_generated: 1,
                finished: true,
                phase_timing_override: None,
                asr_diagnostics: None,
                error: None,
                logprobs: Vec::new(),
            },
            session.epoch,
            Duration::from_millis(1),
        );
        context.enqueue_lane_delivery(
            session.clone(),
            LaneMessage {
                predecessor: None,
                delivery: None,
                terminal: Some(terminal),
            },
        );
        cancellation.store(true, std::sync::atomic::Ordering::Release);
        tokio::time::timeout(Duration::from_millis(500), async {
            loop {
                if !engine.delivery_lanes.lock().unwrap().completed.is_empty() {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let state = engine.delivery_lanes.lock().unwrap();
        assert_eq!(
            state.completed.front().unwrap().finish_reason,
            Some(OutputFinishReason::Aborted)
        );
        assert!(!state.lanes.contains_key(&session));
        assert_eq!(rx.try_recv().unwrap().sequence, 0);
        assert!(
            rx.try_recv().is_err(),
            "cancelled PCM must not be delivered later"
        );
    }

    #[test]
    fn performance_startup_rejects_a_registry_with_a_different_snapshot() {
        let config = EngineCoreConfig {
            performance: crate::ServeRuntimeConfig::from_sources(
                &Default::default(),
                &Default::default(),
                &Default::default(),
            )
            .performance,
            ..Default::default()
        };
        let mut registry_policy = config.performance.clone();
        registry_policy.cuda.mode = crate::OptimizationMode::Off;
        let mut worker = WorkerConfig::from(&config);
        worker.model_registry = Some(Arc::new(ModelRegistry::new_with_performance(
            config.models_dir.clone(),
            worker.backend_context.device.clone(),
            registry_policy,
        )));
        let error = Engine::new_with_worker(config, worker)
            .err()
            .expect("mismatched policy must fail");
        assert!(error.to_string().contains("registry performance differs"));
    }

    #[tokio::test]
    async fn test_engine_creation() {
        let config = EngineCoreConfig::default();
        let engine = Engine::new(config).unwrap();
        assert!(
            engine.model_registry.is_none(),
            "bare Engine must retain direct TTS loading"
        );
    }

    #[tokio::test]
    async fn realtime_operation_drains_bounded_outputs_before_commit_delivery_barrier() {
        let engine = Arc::new(Engine::new(EngineCoreConfig::default()).unwrap());
        let (tx, rx) = mpsc::channel(1);
        let (ack_tx, ack_rx) = oneshot::channel();
        let operation_id = RealtimeOperationId::new(7);
        let handle = RealtimeAsrSessionHandle {
            session: SessionKey::new("realtime-delivery-barrier".into(), 1),
            committed_outputs: Arc::new(Mutex::new(rx)),
            operation_gate: Arc::new(Mutex::new(())),
        };
        let barrier = engine.gates.engine().await;
        let task_engine = engine.clone();
        let task_handle = handle.clone();
        let drain = tokio::spawn(async move {
            task_engine
                .await_realtime_asr_operation_with_outputs(&task_handle, operation_id, ack_rx)
                .await
        });
        tokio::task::yield_now().await;
        assert!(!drain.is_finished());
        tx.send(StreamingOutput {
            request_id: handle.request_id().to_string(),
            sequence: 0,
            samples: Vec::new(),
            sample_rate: 0,
            is_final: false,
            text: Some("committed".into()),
            stats: None,
            asr_progress: None,
            logprobs: Vec::new(),
        })
        .await
        .unwrap();
        tx.send(StreamingOutput {
            request_id: handle.request_id().to_string(),
            sequence: 1,
            samples: Vec::new(),
            sample_rate: 0,
            is_final: false,
            text: Some(" tail".into()),
            stats: None,
            asr_progress: None,
            logprobs: Vec::new(),
        })
        .await
        .expect("concurrent drain must free the bounded channel");
        ack_tx
            .send(Ok(request::RealtimeAsrOperationAck::for_test(
                operation_id,
                request::RealtimeAsrOperationKind::Push,
                1,
            )))
            .unwrap();
        tokio::task::yield_now().await;
        assert!(!drain.is_finished());
        drop(barrier);
        let (_ack, outputs) = drain.await.unwrap().unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].text.as_deref(), Some("committed"));
        assert_eq!(outputs[1].text.as_deref(), Some(" tail"));
    }

    #[test]
    fn physical_execution_telemetry_mode_preserves_the_bounded_rollout_axis() {
        for (configured, expected) in [
            (
                crate::config::PhysicalExecutionMode::Serial,
                EnginePhysicalExecutionMode::Serial,
            ),
            (
                crate::config::PhysicalExecutionMode::Shadow,
                EnginePhysicalExecutionMode::Shadow,
            ),
            (
                crate::config::PhysicalExecutionMode::Concurrent,
                EnginePhysicalExecutionMode::Concurrent,
            ),
        ] {
            assert_eq!(
                Engine::physical_execution_telemetry_mode(configured),
                expected
            );
        }

        let mut shadow = EngineCoreConfig {
            physical_execution_mode: crate::config::PhysicalExecutionMode::Shadow,
            max_physical_in_flight: crate::config::PhysicalInFlightLimit::new(4).unwrap(),
            ..EngineCoreConfig::default()
        };
        assert_eq!(
            Engine::physical_execution_telemetry_policy(&shadow, None),
            (EnginePhysicalExecutionMode::Shadow, 1)
        );

        shadow.physical_execution_mode = crate::config::PhysicalExecutionMode::Concurrent;
        assert_eq!(
            Engine::physical_execution_telemetry_policy(&shadow, None),
            (EnginePhysicalExecutionMode::Concurrent, 4)
        );
        assert_eq!(
            Engine::physical_execution_telemetry_policy(&shadow, Some(1)),
            (EnginePhysicalExecutionMode::Concurrent, 1),
            "effective telemetry must report the actual shared admission cap"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn model_forward_does_not_hold_the_engine_state_lock() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let engine = Arc::new(engine_with_test_executor(Box::new(
            BlockingForwardExecutor {
                entered: std::sync::Mutex::new(Some(entered_tx)),
                release: release.clone(),
            },
        )));
        let request_id = "forward-lock-release".to_string();
        engine
            .core
            .write()
            .await
            .add_request(immediate_terminal_request(&request_id))
            .unwrap();

        let stepping_engine = engine.clone();
        let step = tokio::spawn(async move { stepping_engine.step().await });
        tokio::time::timeout(Duration::from_secs(1), entered_rx)
            .await
            .expect("executor did not enter the model forward")
            .expect("executor entry signal was dropped");

        let visible =
            tokio::time::timeout(Duration::from_millis(100), engine.has_request(&request_id))
                .await
                .expect("model forward retained the engine state lock");
        assert!(visible);

        let (released, wake) = release.as_ref();
        *released.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
        let outputs = tokio::time::timeout(Duration::from_secs(1), step)
            .await
            .expect("engine step did not complete")
            .expect("engine step task panicked")
            .expect("engine step failed");
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].request_id, request_id);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn incremental_atomic_delta_is_delivered_before_model_completion() {
        let (emitted_tx, emitted_rx) = oneshot::channel();
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let variant = ModelVariant::Qwen3Tts12Hz06BCustomVoice;
        let engine = Arc::new(engine_with_test_executor(Box::new(
            IncrementalBlockingExecutor {
                emitted: std::sync::Mutex::new(Some(emitted_tx)),
                release: release.clone(),
                variant,
            },
        )));
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, Some(variant), ExecutionMode::Atomic);
        profile.prefill = PrefillMode::None;
        let mut stage = StageDescriptor::from_execution_profile(
            StageId::new(41),
            "test.atomic.incremental",
            &profile,
            NativeBatchMode::None,
        );
        stage.selector = StageWorkSelector::Atomic;
        stage.output_visibility = OutputVisibility::IncrementalCommitted;
        let binding = ExecutionAdapterBinding {
            execution_group_id: ExecutionGroupId::new(11),
            model_instance_id: ModelInstanceId::new(12),
            adapter_instance_id: AdapterInstanceId::new(13),
            adapter_abi_revision: AdapterAbiRevision::new(8),
            model_variant: variant,
            capability_id: "tts".to_string(),
            stages: Arc::from([stage]),
        };
        let mut request =
            EngineCoreRequest::tts("stream while running").with_model_variant(variant);
        request.id = "incremental-before-completion".to_string();
        request.prompt_tokens = vec![1];
        request.bind_execution_adapter(binding).unwrap();
        request.streaming = true;
        let (stream_tx, mut stream_rx) = mpsc::channel(8);
        request.streaming_tx = Some(stream_tx);
        engine.core.write().await.add_request(request).unwrap();

        let stepping_engine = engine.clone();
        let step = tokio::spawn(async move { stepping_engine.step().await });
        let emitted = tokio::time::timeout(Duration::from_secs(1), emitted_rx).await;
        let first = tokio::time::timeout(Duration::from_secs(1), stream_rx.recv()).await;
        let completed_early = step.is_finished();

        // Always release the blocking fake before asserting so a failing
        // temporal check cannot strand a Tokio worker during test teardown.
        let (released, wake) = release.as_ref();
        *released.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();

        let outputs = tokio::time::timeout(Duration::from_secs(1), step)
            .await
            .expect("engine step did not complete")
            .expect("engine step task panicked")
            .expect("engine step failed");
        emitted
            .expect("model did not emit its first delta")
            .expect("model emission signal was dropped");
        let first = first.unwrap_or_else(|error| {
            panic!("delta remained buffered until model completion: {error}; outputs={outputs:?}")
        });
        let first = first.expect("stream closed before its first delta");
        assert_eq!(first.sequence, 0);
        assert_eq!(first.text.as_deref(), Some("first delta"));
        assert!(!first.is_final);
        assert!(!completed_early, "model completed before it was released");
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].is_finished);

        let final_output = tokio::time::timeout(Duration::from_secs(1), stream_rx.recv())
            .await
            .expect("final marker was not delivered")
            .expect("stream closed before its final marker");
        assert_eq!(final_output.sequence, 1);
        assert!(final_output.is_final);
    }

    /// EXE-F13: an incremental delivery still waiting on its reader when the
    /// atomic dispatch commits used to fail with a deadline after a 10 ms
    /// barrier grace, although its policy lets it wait 5 s. It now continues
    /// from the session's lane, ahead of the final marker and the terminal
    /// output, and the step returns without waiting for the reader.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blocked_incremental_delivery_outlives_its_commit_barrier() {
        let (emitted_tx, emitted_rx) = oneshot::channel();
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let variant = ModelVariant::Qwen3Tts12Hz06BCustomVoice;
        let engine = Arc::new(engine_with_test_executor(Box::new(
            IncrementalBlockingExecutor {
                emitted: std::sync::Mutex::new(Some(emitted_tx)),
                release: release.clone(),
                variant,
            },
        )));
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, Some(variant), ExecutionMode::Atomic);
        profile.prefill = PrefillMode::None;
        let mut stage = StageDescriptor::from_execution_profile(
            StageId::new(41),
            "test.atomic.incremental",
            &profile,
            NativeBatchMode::None,
        );
        stage.selector = StageWorkSelector::Atomic;
        stage.output_visibility = OutputVisibility::IncrementalCommitted;
        let binding = ExecutionAdapterBinding {
            execution_group_id: ExecutionGroupId::new(11),
            model_instance_id: ModelInstanceId::new(12),
            adapter_instance_id: AdapterInstanceId::new(13),
            adapter_abi_revision: AdapterAbiRevision::new(8),
            model_variant: variant,
            capability_id: "tts".to_string(),
            stages: Arc::from([stage]),
        };
        let mut request =
            EngineCoreRequest::tts("stream while running").with_model_variant(variant);
        request.id = "blocked-incremental".to_string();
        request.prompt_tokens = vec![1];
        request.bind_execution_adapter(binding).unwrap();
        request.streaming = true;
        request.stream_policy = EngineStreamPolicy::BlockWithDeadline { timeout_ms: 5_000 };
        // The reader has not read yet: its one-slot channel is full.
        let (stream_tx, mut stream_rx) = mpsc::channel(1);
        stream_tx
            .try_send(StreamingOutput {
                request_id: "unread".to_string(),
                sequence: 0,
                samples: Vec::new(),
                sample_rate: 0,
                is_final: false,
                text: None,
                stats: None,
                asr_progress: None,
                logprobs: Vec::new(),
            })
            .unwrap();
        request.streaming_tx = Some(stream_tx);
        engine.core.write().await.add_request(request).unwrap();
        let session = engine
            .request_session_key(&"blocked-incremental".to_string())
            .await
            .unwrap();
        register_test_control(&engine, &session);

        let stepping_engine = engine.clone();
        let step = tokio::spawn(async move { stepping_engine.step().await });
        tokio::time::timeout(Duration::from_secs(1), emitted_rx)
            .await
            .expect("model did not emit its first delta")
            .expect("model emission signal was dropped");
        let (released, wake) = release.as_ref();
        *released.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
        let outputs = tokio::time::timeout(Duration::from_secs(1), step)
            .await
            .expect("the step waited on the reader")
            .expect("engine step task panicked")
            .expect("engine step failed");
        assert!(outputs.is_empty(), "the terminal waits behind its stream");

        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(stream_rx.recv().await.unwrap().request_id, "unread");
        let first = stream_rx.recv().await.unwrap();
        assert_eq!(first.sequence, 0);
        assert_eq!(first.text.as_deref(), Some("first delta"));
        let last = stream_rx.recv().await.unwrap();
        assert_eq!(last.sequence, 1);
        assert!(last.is_final);
        let terminal = wait_for_lane_completion(&engine, &session).await;
        assert!(terminal.error.is_none(), "{:?}", terminal.error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_step_future_does_not_abandon_the_owned_transaction() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let engine = Arc::new(engine_with_test_executor(Box::new(
            BlockingForwardExecutor {
                entered: std::sync::Mutex::new(Some(entered_tx)),
                release: release.clone(),
            },
        )));
        let request_id = "cancelled-step-owner".to_string();
        engine
            .core
            .write()
            .await
            .add_request(immediate_terminal_request(&request_id))
            .unwrap();

        let stepping_engine = engine.clone();
        let caller = tokio::spawn(async move { stepping_engine.step().await });
        tokio::time::timeout(Duration::from_secs(1), entered_rx)
            .await
            .expect("executor did not enter the model forward")
            .expect("executor entry signal was dropped");
        caller.abort();

        let (released, wake) = release.as_ref();
        *released.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();

        tokio::time::timeout(Duration::from_secs(1), async {
            while engine.has_request(&request_id).await {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("owned step transaction did not finish after its caller was dropped");
        assert!(engine.step().await.unwrap().is_empty());
    }

    /// SCH-F12: aborting a queued request used to wait for the step gate,
    /// so it waited out a running model call of another request (an atomic
    /// job can take seconds). The running step now applies the abort.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn abort_does_not_wait_for_another_requests_running_step() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let engine = Arc::new(engine_with_test_executor(Box::new(
            BlockingForwardExecutor {
                entered: std::sync::Mutex::new(Some(entered_tx)),
                release: release.clone(),
            },
        )));
        engine
            .core
            .write()
            .await
            .add_request(immediate_terminal_request("running-job"))
            .unwrap();
        let stepping_engine = engine.clone();
        let step = tokio::spawn(async move { stepping_engine.step().await });
        tokio::time::timeout(Duration::from_secs(1), entered_rx)
            .await
            .expect("executor did not enter the model forward")
            .expect("executor entry signal was dropped");

        engine
            .core
            .write()
            .await
            .add_request(immediate_terminal_request("queued-job"))
            .unwrap();
        let queued = engine
            .request_session_key(&"queued-job".to_string())
            .await
            .unwrap();
        let aborted = tokio::time::timeout(
            Duration::from_millis(500),
            engine.abort_request_session(&queued),
        )
        .await;
        let aborted_running = engine.has_request(&"queued-job".to_string()).await;

        let (released, wake) = release.as_ref();
        *released.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
        let outputs = step.await.unwrap().unwrap();

        assert!(
            aborted
                .expect("the abort waited for the running step")
                .unwrap(),
            "the queued session was not aborted"
        );
        assert!(!aborted_running);
        assert!(outputs
            .iter()
            .any(|output| output.request_id == "running-job"));
        assert!(outputs
            .iter()
            .any(|output| output.request_id == "queued-job" && output.is_finished));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_text_chat_preparation_runs_off_thread_and_authorizes_exact_tokens() {
        let caller_thread = std::thread::current().id();
        let mut request = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "prepare me".to_string(),
        }])
        .with_model_variant(ModelVariant::Qwen306B);
        request.prompt_tokens = vec![999];

        let prepared = Engine::prepare_direct_chat_request_with(
            request,
            Arc::new(Semaphore::new(1)),
            move |_| {
                assert_ne!(std::thread::current().id(), caller_thread);
                Ok((vec![10, 20, 30], None, None))
            },
        )
        .await
        .expect("direct text preparation should succeed");

        assert_eq!(prepared.prompt_tokens, vec![10, 20, 30]);
        prepared
            .validate_chat_execution_preparation()
            .expect("exact tokens should carry private execution authorization");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_chat_deadline_bounds_running_blocking_preparation() {
        let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let finished_in_worker = finished.clone();
        let request = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "deadline-bound preparation".to_string(),
        }])
        .with_model_variant(ModelVariant::Qwen306B)
        .with_deadline(Some(Instant::now() + Duration::from_millis(30)));

        let started = Instant::now();
        let error = Engine::prepare_direct_chat_request_with(
            request,
            Arc::new(Semaphore::new(1)),
            move |_| {
                std::thread::sleep(Duration::from_millis(200));
                finished_in_worker.store(true, std::sync::atomic::Ordering::Release);
                Ok((vec![10], None, None))
            },
        )
        .await
        .expect_err("blocking preparation must respect the request deadline");

        assert!(matches!(error, Error::Timeout(_)));
        assert!(started.elapsed() < Duration::from_millis(150));
        assert!(!finished.load(std::sync::atomic::Ordering::Acquire));
        tokio::time::timeout(Duration::from_secs(1), async {
            while !finished.load(std::sync::atomic::Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("timed-out blocking worker did not finish");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_chat_deadline_bounds_preparation_queue_wait() {
        let permits = Arc::new(Semaphore::new(1));
        let held = permits.clone().acquire_owned().await.expect("test permit");
        let worker_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_started_in_closure = worker_started.clone();
        let request = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "queue-bound preparation".to_string(),
        }])
        .with_model_variant(ModelVariant::Qwen306B)
        .with_deadline(Some(Instant::now() + Duration::from_millis(30)));

        let error = Engine::prepare_direct_chat_request_with(request, permits, move |_| {
            worker_started_in_closure.store(true, std::sync::atomic::Ordering::Release);
            Ok((vec![10], None, None))
        })
        .await
        .expect_err("preparation queue wait must respect the request deadline");

        assert!(matches!(error, Error::Timeout(_)));
        assert!(!worker_started.load(std::sync::atomic::Ordering::Acquire));
        drop(held);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_non_chat_preflight_runs_off_thread_and_obeys_running_deadline() {
        let caller_thread = std::thread::current().id();
        let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let finished_in_worker = finished.clone();
        let request = EngineCoreRequest::asr_bytes(vec![1])
            .with_deadline(Some(Instant::now() + Duration::from_millis(30)));

        let started = Instant::now();
        let error = Engine::prepare_direct_non_chat_request_with(
            request,
            Arc::new(Semaphore::new(1)),
            move |request| {
                assert_ne!(std::thread::current().id(), caller_thread);
                std::thread::sleep(Duration::from_millis(200));
                finished_in_worker.store(true, std::sync::atomic::Ordering::Release);
                Ok(request)
            },
        )
        .await
        .expect_err("non-chat blocking preflight must respect the request deadline");

        assert!(matches!(error, Error::Timeout(_)));
        assert!(started.elapsed() < Duration::from_millis(150));
        assert!(!finished.load(std::sync::atomic::Ordering::Acquire));
        tokio::time::timeout(Duration::from_secs(1), async {
            while !finished.load(std::sync::atomic::Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("timed-out non-chat blocking worker did not finish");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_non_chat_deadline_bounds_preparation_permit_wait() {
        let permits = Arc::new(Semaphore::new(1));
        let held = permits.clone().acquire_owned().await.expect("test permit");
        let worker_started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_started_in_closure = worker_started.clone();
        let request = EngineCoreRequest::asr_bytes(vec![1])
            .with_deadline(Some(Instant::now() + Duration::from_millis(30)));

        let error =
            Engine::prepare_direct_non_chat_request_with(request, permits, move |request| {
                worker_started_in_closure.store(true, std::sync::atomic::Ordering::Release);
                Ok(request)
            })
            .await
            .expect_err("non-chat preparation queue wait must respect the request deadline");

        assert!(matches!(error, Error::Timeout(_)));
        assert!(!worker_started.load(std::sync::atomic::Ordering::Acquire));
        drop(held);
    }

    #[tokio::test]
    async fn direct_engine_rejects_oversized_chat_before_model_lookup_or_tokenization() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let request = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "x".repeat(300_000),
        }])
        .with_model_variant(ModelVariant::Qwen306B);

        let error = engine
            .add_request(request)
            .await
            .expect_err("oversized direct input must fail before model lookup");
        assert!(error.to_string().contains("preparation input exceeds"));
        assert_eq!(engine.pending_requests().await, 0);
    }

    #[tokio::test]
    async fn direct_engine_rejects_oversized_non_chat_metadata_before_processing_or_model_lookup() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let metadata_limit = engine.config.max_seq_len * 8;
        let request = EngineCoreRequest::tts("x".repeat(metadata_limit + 1))
            .with_model_variant(ModelVariant::Qwen3Tts12Hz06BBase);

        let error = engine
            .add_request(request)
            .await
            .expect_err("oversized direct metadata must fail before Qwen model lookup");
        assert!(error.to_string().contains("TTS metadata"));
        assert_eq!(engine.pending_requests().await, 0);
    }

    #[tokio::test]
    async fn direct_engine_media_requires_resource_admitted_runtime() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let request = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "<|image_pad|>".to_string(),
        }])
        .with_model_variant(ModelVariant::Qwen359BGguf)
        .with_chat_config(crate::models::shared::chat::ChatRequestConfig {
            media_inputs: vec![ChatMediaInput {
                kind: ChatMediaKind::Image,
                source: "data:image/png;base64,AA==".to_string(),
            }],
            ..Default::default()
        });

        let error = engine
            .add_request(request)
            .await
            .expect_err("direct media chat must not bypass runtime resource admission");
        assert!(error.to_string().contains("use RuntimeService"));
        assert_eq!(engine.pending_requests().await, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_engine_chat_uses_its_configured_registry() {
        let config = EngineCoreConfig::default();
        let mut worker_config = WorkerConfig::from(&config);
        worker_config.model_registry = Some(Arc::new(ModelRegistry::new(
            config.models_dir.clone(),
            DeviceProfile::cpu(),
        )));
        let engine = Engine::new_with_worker(config, worker_config).unwrap();
        let request = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "not loaded".to_string(),
        }])
        .with_model_variant(ModelVariant::Qwen306B);

        let error = engine
            .add_request(request)
            .await
            .expect_err("the configured but empty registry should report the missing model");
        assert!(error.to_string().contains("Chat model"));
        assert!(error.to_string().contains("not loaded"));
        assert_eq!(engine.pending_requests().await, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_generate_callers_receive_their_own_terminal_output() {
        let engine = Arc::new(engine_with_test_executor(Box::new(
            ImmediateTerminalExecutor::new(Arc::new(std::sync::atomic::AtomicUsize::new(0))),
        )));

        // Hold the core until both generate futures install their mailboxes.
        // Bounded blocking preflight may finish independently, so shared-step
        // batching is covered by the deterministic run-dispatch test below;
        // this regression owns concurrent caller/mailbox routing only.
        let admission_gate = engine.core.write().await;
        let first_engine = engine.clone();
        let first = tokio::spawn(async move {
            first_engine
                .generate(immediate_terminal_request("generate-first"))
                .await
        });
        let second_engine = engine.clone();
        let second = tokio::spawn(async move {
            second_engine
                .generate(immediate_terminal_request("generate-second"))
                .await
        });
        tokio::time::timeout(tokio::time::Duration::from_secs(1), async {
            loop {
                let mailbox_count = engine
                    .completion_mailboxes
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .len();
                if mailbox_count == 2 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("both generate callers must register before admission opens");
        drop(admission_gate);

        let first = tokio::time::timeout(tokio::time::Duration::from_secs(1), first)
            .await
            .expect("first generate timed out")
            .expect("first generate task panicked")
            .expect("first generation failed");
        let second = tokio::time::timeout(tokio::time::Duration::from_secs(1), second)
            .await
            .expect("second generate timed out")
            .expect("second generate task panicked")
            .expect("second generation failed");

        assert_eq!(first.request_id, "generate-first");
        assert_eq!(first.text.as_deref(), Some("done-generate-first"));
        assert_eq!(second.request_id, "generate-second");
        assert_eq!(second.text.as_deref(), Some("done-generate-second"));
        assert!(
            engine
                .completion_mailboxes
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .is_empty(),
            "terminal routing must consume both exact-session mailboxes"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fast_terminal_mailbox_and_cache_cleanup_do_not_wait_for_slow_peer() {
        let variant = ModelVariant::Kokoro82M;
        let (slow_entered_tx, slow_entered_rx) = oneshot::channel();
        let release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let cleanup = Arc::new(std::sync::Mutex::new(Vec::new()));
        let config = EngineCoreConfig {
            max_batch_size: 2,
            max_tokens_per_step: 2,
            min_tokens_per_step: 1,
            enable_adaptive_batching: false,
            physical_execution_mode: crate::config::PhysicalExecutionMode::Concurrent,
            max_physical_in_flight: crate::config::PhysicalInFlightLimit::new(2).unwrap(),
            ..Default::default()
        };
        let core = EngineCore::new_with_unified_executor(
            config.clone(),
            executor::UnifiedExecutor::new_for_test(Box::new(ReverseTerminalExecutor {
                slow_request: "slow-mailbox".to_string(),
                slow_entered: std::sync::Mutex::new(Some(slow_entered_tx)),
                release: release.clone(),
                cleanup: cleanup.clone(),
                variant,
            })),
        )
        .unwrap();
        let engine = Arc::new(Engine {
            live_demand: core.live_demand_board(),
            core: Arc::new(RwLock::new(core)),
            gates: StepGates::new(false),
            request_processor: RequestProcessor::new(config.clone()),
            direct_request_preparation_permits: Arc::new(Semaphore::new(2)),
            config,
            model_registry: None,
            metrics: Arc::new(RwLock::new(EngineMetrics::default())),
            wake_notify: Arc::new(Notify::new()),
            request_controls: Arc::new(std::sync::Mutex::new(HashMap::new())),
            completion_mailboxes: Arc::new(std::sync::Mutex::new(HashMap::new())),
            delivery_lanes: Arc::new(std::sync::Mutex::new(DeliveryLaneState::default())),
            pending_aborts: Arc::new(PendingAborts::default()),
            next_completion_registration: std::sync::atomic::AtomicU64::new(1),
            telemetry_cache: std::sync::Mutex::new(None),
        });

        let policy = PhysicalLaunchPolicy::concurrent(2).unwrap();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, Some(variant), ExecutionMode::Atomic);
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.physical_launch_policy = policy;
        profile.max_batch_size = 2;
        profile.resolved_from_loaded_model = true;
        let mut stage = StageDescriptor::from_execution_profile(
            StageId::new(88),
            "test.reverse.terminal",
            &profile,
            NativeBatchMode::None,
        );
        stage.selector = StageWorkSelector::Atomic;
        stage.output_visibility = OutputVisibility::IncrementalCommitted;
        let slow_binding = ExecutionAdapterBinding {
            execution_group_id: ExecutionGroupId::new(88),
            model_instance_id: ModelInstanceId::new(88),
            adapter_instance_id: AdapterInstanceId::new(88),
            adapter_abi_revision: AdapterAbiRevision::new(1),
            model_variant: variant,
            capability_id: "tts".to_string(),
            stages: Arc::from([stage]),
        };
        let mut fast_binding = slow_binding.clone();
        fast_binding.execution_group_id = ExecutionGroupId::new(89);
        fast_binding.model_instance_id = ModelInstanceId::new(89);
        fast_binding.adapter_instance_id = AdapterInstanceId::new(89);
        let mut slow = EngineCoreRequest::tts("slow").with_model_variant(variant);
        slow.id = "slow-mailbox".to_string();
        slow.prompt_tokens = vec![1];
        slow.bind_execution_adapter(slow_binding).unwrap();
        let mut fast = EngineCoreRequest::tts("fast").with_model_variant(variant);
        fast.id = "fast-mailbox".to_string();
        fast.prompt_tokens = vec![1];
        fast.bind_execution_adapter(fast_binding).unwrap();
        fast.streaming = true;
        let (fast_stream_tx, mut fast_stream_rx) = mpsc::channel(4);
        fast.streaming_tx = Some(fast_stream_tx);

        let (slow_registration, slow_rx) =
            engine.register_completion_mailbox(slow.id.clone()).unwrap();
        let (fast_registration, fast_rx) =
            engine.register_completion_mailbox(fast.id.clone()).unwrap();
        {
            let mut core = engine.core.write().await;
            core.add_request(slow).unwrap();
            core.add_request(fast).unwrap();
            let slow_session = core.get_session_key(&"slow-mailbox".to_string()).unwrap();
            let fast_session = core.get_session_key(&"fast-mailbox".to_string()).unwrap();
            engine.bind_completion_mailbox(
                &slow_session.request_id,
                slow_registration.registration_id,
                slow_session.epoch,
            );
            engine.bind_completion_mailbox(
                &fast_session.request_id,
                fast_registration.registration_id,
                fast_session.epoch,
            );
        }

        let stepping = engine.clone();
        let step = tokio::spawn(async move { stepping.step().await });
        slow_entered_rx.await.expect("slow dispatch did not enter");
        let fast_output = tokio::time::timeout(Duration::from_secs(1), fast_rx).await;
        let progress = fast_stream_rx.try_recv();
        let step_finished_early = step.is_finished();
        let fast_still_active = engine.has_request(&"fast-mailbox".to_string()).await;
        let slow_still_active = engine.has_request(&"slow-mailbox".to_string()).await;
        let fast_cleaned = cleanup
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .contains(&"fast-mailbox".to_string());

        let (released, wake) = release.as_ref();
        *released.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
        let slow_output = slow_rx.await.expect("slow mailbox closed");
        assert_eq!(slow_output.request_id, "slow-mailbox");
        step.await.unwrap().unwrap();
        let fast_output = fast_output
            .expect("fast mailbox waited for slow peer")
            .expect("fast mailbox closed");
        assert_eq!(fast_output.request_id, "fast-mailbox");
        assert!(!step_finished_early, "slow peer unexpectedly completed");
        let progress = progress.expect("terminal mailbox overtook committed progress delivery");
        assert_eq!(progress.text.as_deref(), Some("fast-progress"));
        assert!(!fast_still_active);
        assert!(slow_still_active);
        assert!(fast_cleaned);
        drop((slow_registration, fast_registration));
    }

    #[tokio::test]
    async fn outer_dispatcher_acknowledges_only_after_routing_terminal_output() {
        let engine = engine_with_test_executor(Box::new(ImmediateTerminalExecutor::new(Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        ))));
        let request = immediate_terminal_request("outer-dispatch");
        engine.add_request(request.clone()).await.unwrap();

        let outputs = engine.step_for_dispatch().await.unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].is_finished);
        assert!(
            engine.add_request(request.clone()).await.is_err(),
            "returning a batch to the outer dispatcher must retain the ID fence"
        );

        assert!(engine.acknowledge_dispatched_terminal(&outputs[0]).await);
        engine
            .add_request(request)
            .await
            .expect("the exact ID becomes reusable after outer routing acknowledgement");
        engine.abort_all_requests().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn direct_generate_returns_cancelled_after_exact_abort() {
        let engine = Arc::new(engine_with_test_executor(Box::new(EndlessSequenceExecutor)));
        let mut request = EngineCoreRequest::tts("cancel direct generation");
        request.id = "direct-generate-abort".to_string();
        request.prompt_tokens = vec![1];
        request.params.max_tokens = usize::MAX;
        let request_id = request.id.clone();
        let generating_engine = engine.clone();
        let generating = tokio::spawn(async move { generating_engine.generate(request).await });

        let session = tokio::time::timeout(tokio::time::Duration::from_secs(1), async {
            loop {
                if let Some(session) = engine.request_session_key(&request_id).await {
                    break session;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("request was not admitted");
        assert!(engine.abort_request_session(&session).await.unwrap());

        let result = tokio::time::timeout(tokio::time::Duration::from_secs(1), generating)
            .await
            .expect("generate did not observe cancellation")
            .expect("generate task panicked");
        assert!(matches!(
            result,
            Err(Error::Cancelled(id)) if id == request_id
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_direct_generate_aborts_and_releases_its_exact_session() {
        let engine = Arc::new(engine_with_test_executor(Box::new(EndlessSequenceExecutor)));
        let mut request = EngineCoreRequest::tts("drop direct generation");
        request.id = "direct-generate-drop".to_string();
        request.prompt_tokens = vec![1];
        request.params.max_tokens = usize::MAX;
        let request_id = request.id.clone();
        let generating_engine = engine.clone();
        let generating = tokio::spawn(async move { generating_engine.generate(request).await });

        let abandoned_session = tokio::time::timeout(tokio::time::Duration::from_secs(1), async {
            loop {
                if let Some(session) = engine.request_session_key(&request_id).await {
                    break session;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("request was not admitted");

        generating.abort();
        assert!(generating
            .await
            .expect_err("generate task should be cancelled")
            .is_cancelled());

        // The ID stays fenced until the exact session's release finishes:
        // cleanup confirmed and its terminal acknowledged. The session key
        // disappears earlier when an in-flight step sees the cancellation,
        // since that step acknowledges the terminal under a later core lock.
        tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
            loop {
                {
                    let core = engine.core.read().await;
                    if core.get_session_key(&request_id).is_none()
                        && core
                            .abandoned_session_cleanup_delay(&abandoned_session)
                            .is_none()
                    {
                        break;
                    }
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("abandoned exact session was not cleaned up");

        let mut replacement = EngineCoreRequest::tts("reuse abandoned request id");
        replacement.id = request_id.clone();
        replacement.prompt_tokens = vec![2];
        engine
            .add_request(replacement)
            .await
            .expect("abandoned request ID must be reusable after cleanup");
        let replacement_session = engine
            .request_session_key(&request_id)
            .await
            .expect("replacement session");
        assert_ne!(replacement_session.epoch, abandoned_session.epoch);
        engine.abort_all_requests().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_direct_generate_after_external_abort_releases_queued_terminal() {
        let engine = engine_with_test_executor(Box::new(EndlessSequenceExecutor));
        let mut request = EngineCoreRequest::tts("abort before dropping direct generation");
        request.id = "direct-generate-abort-drop".to_string();
        request.prompt_tokens = vec![1];
        request.params.max_tokens = usize::MAX;
        let request_id = request.id.clone();

        // Install the same mailbox/request ownership that `generate` holds,
        // but keep the abort-before-drop ordering deterministic.
        let (registration, completion) = engine
            .register_completion_mailbox(request_id.clone())
            .expect("completion registration");
        engine
            .add_request_with_completion(request, Some(registration.registration_id))
            .await
            .expect("request admission");
        let abandoned_session = engine
            .request_session_key(&request_id)
            .await
            .expect("request session");

        assert!(engine
            .abort_request_session(&abandoned_session)
            .await
            .expect("exact abort"));
        drop(registration);
        assert!(completion.await.is_err());

        let mut replacement = EngineCoreRequest::tts("reuse externally aborted request id");
        replacement.id = request_id.clone();
        replacement.prompt_tokens = vec![2];
        tokio::time::timeout(tokio::time::Duration::from_secs(1), async {
            loop {
                match engine.add_request(replacement.clone()).await {
                    Ok(_) => break,
                    Err(_) => tokio::task::yield_now().await,
                }
            }
        })
        .await
        .expect("abandoned queued terminal kept the request ID fenced");
        let replacement_session = engine
            .request_session_key(&request_id)
            .await
            .expect("replacement session");
        assert_ne!(replacement_session.epoch, abandoned_session.epoch);
        engine.abort_all_requests().await;
    }

    #[test]
    fn speech_to_speech_streaming_queue_defaults_deeper_than_tts() {
        let tts_request = EngineCoreRequest::tts("hello");
        let speech_to_speech_request = EngineCoreRequest::speech_to_speech("audio");

        assert_eq!(Engine::streaming_queue_capacity(&tts_request), 8);
        assert_eq!(
            Engine::streaming_queue_capacity(&speech_to_speech_request),
            64
        );
    }

    #[test]
    fn asr_streaming_queue_default_handles_character_level_deltas() {
        let asr_request = EngineCoreRequest::asr("audio");
        assert_eq!(Engine::streaming_queue_capacity(&asr_request), 4096);
    }

    /// B4: allocating a model's managed KV state at load and its unload
    /// drain and free run on the device thread, not on the lifecycle task.
    #[tokio::test]
    async fn managed_state_load_and_unload_run_on_the_device_thread() {
        let engine = Engine::new(EngineCoreConfig {
            backend: BackendKind::Cpu,
            ..Default::default()
        })
        .unwrap();
        let model_instance = ModelInstanceId::new(4401);
        let capability = crate::kv::InferenceStateCapability::Managed(crate::kv::test_contract());
        let watch = Arc::new(std::sync::atomic::AtomicU64::new(0));
        crate::backends::device_thread::watch_off_thread_ops(Some(watch.clone()));

        engine.synchronize_worker_device().await.expect("synchronize");
        let runtime = engine
            .load_managed_model_cache(model_instance, &capability, None)
            .await
            .expect("load managed state")
            .expect("managed runtime");
        drop(runtime);
        assert!(engine
            .unload_managed_model_cache(model_instance)
            .await
            .expect("unload managed state"));

        crate::backends::device_thread::watch_off_thread_ops(None);
        assert_eq!(watch.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn telemetry_never_waits_behind_a_step_holding_the_core() {
        let engine = Engine::new(EngineCoreConfig::default()).unwrap();
        let fresh = engine.core_telemetry().await;
        assert!(!fresh.stale);
        let step = engine.core.write().await;
        let during = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            engine.core_telemetry(),
        )
        .await
        .expect("telemetry waited for the step");
        assert!(during.stale);
        assert_eq!(during.pending_requests, fresh.pending_requests);
        drop(step);
        assert!(!engine.core_telemetry().await.stale);
    }

    #[tokio::test]
    async fn bulk_abort_signals_and_removes_matching_request_controls() {
        use std::sync::atomic::Ordering;

        let engine = Engine::new(EngineCoreConfig::default()).unwrap();
        let mut first = EngineCoreRequest::tts("first");
        first.id = "first".to_string();
        first.model_variant = Some(ModelVariant::Qwen3Tts12Hz06BBase);
        let mut second = EngineCoreRequest::tts("second");
        second.id = "second".to_string();
        second.model_variant = Some(ModelVariant::Qwen3Tts12Hz06BCustomVoice);
        engine.add_request(first).await.unwrap();
        engine.add_request(second).await.unwrap();

        let (first_signal, second_signal) = {
            let controls = engine
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            (
                controls["first"].cancellation.clone(),
                controls["second"].cancellation.clone(),
            )
        };

        assert_eq!(
            engine
                .abort_requests_for_variant(ModelVariant::Qwen3Tts12Hz06BBase)
                .await,
            vec!["first".to_string()]
        );
        assert!(first_signal.load(Ordering::Acquire));
        assert!(!second_signal.load(Ordering::Acquire));
        {
            let controls = engine
                .request_controls
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            assert!(!controls.contains_key("first"));
            assert!(controls.contains_key("second"));
        }

        assert_eq!(
            engine.abort_all_requests().await,
            vec!["second".to_string()]
        );
        assert!(second_signal.load(Ordering::Acquire));
        assert!(engine
            .request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .is_empty());
    }

    #[tokio::test]
    async fn admission_preserves_a_preinstalled_cancellation_signal() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let engine = Engine::new(EngineCoreConfig::default()).unwrap();
        let cancellation = Arc::new(AtomicBool::new(false));
        let mut request = EngineCoreRequest::tts("worker-owned cancellation");
        request.id = "worker-owned-cancellation".into();
        request.set_cancellation_signal(cancellation.clone());

        let session = engine.add_request_with_session(request).await.unwrap();
        let installed = engine
            .request_controls
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())[&session.request_id]
            .cancellation
            .clone();
        assert!(Arc::ptr_eq(&installed, &cancellation));

        cancellation.store(true, Ordering::Release);
        assert!(installed.load(Ordering::Acquire));
        engine.abort_request_session(&session).await.unwrap();
    }
}
