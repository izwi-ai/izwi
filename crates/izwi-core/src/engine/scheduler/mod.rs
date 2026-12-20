//! Request scheduler with support for FCFS and priority-based scheduling.
//!
//! The scheduler manages request queues and decides which requests to process
//! in each engine step. It handles:
//! - Waiting queue (new requests awaiting processing)
//! - Running queue (requests currently being processed)
//! - Token budget management
//! - Capability-aware execution admission

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::debug;

use super::cache::tensor_snapshots::declared_snapshot_prefill_interval;
use super::config::EngineCoreConfig;
use super::execution::{
    CacheMode, ExecutionProfile, NativeBatchMode, PrefillMode, RealtimePreparationMode,
    RealtimeStageOutcome, RealtimeSubphase, ReplayCapability,
};
use super::request::{EngineCoreRequest, RequestStatus, StreamPacing, WorkloadClass};
use super::types::{Priority, RequestId, SequenceId, TaskType};
use super::{
    InputRange, ModelInstanceId, PlanId, RealtimeOperationId, SequencePhase, SessionKey, WorkUnit,
};
use crate::model::ModelVariant;

pub(super) const MAX_DECODE_ONLY_STEPS_WITH_WAITING_FULL_PREFILL: usize = 8;
pub(super) const MAX_DECODE_ONLY_STEPS_WITH_WAITING_INCREMENTAL_PREFILL: usize = 8;
pub(super) const MAX_REALTIME_ONLY_STEPS_WITH_READY_DECODE: usize = 8;
/// Least common multiple of the workload weights: one class service unit is
/// worth `CLASS_VIRTUAL_TIME_UNITS / weight` units of weighted virtual time.
const CLASS_VIRTUAL_TIME_UNITS: u64 = 120;
/// Lost prefix cursors after which a request stops re-probing the managed
/// prefix index and prefills from zero, so pages evicted between every probe
/// and its prepare cannot replan the same request forever.
const MAX_MANAGED_PREFIX_CURSOR_LOSSES: u8 = 2;

/// Capacity replays after which a request is no longer chosen as a replay
/// victim, so one request cannot be suspended over and over; once no
/// replayable victim is left the claim-deadlock breaker decides.
const MAX_CAPACITY_REPLAYS: u8 = 3;
/// How long a ready AR decode row waits through codec-only transactions,
/// besides the four-transaction bound. A Chatterbox acoustic unit (0.3-0.7 s
/// on Metal) exceeds it on its own, so token decode follows each one.
const AUDIO_ONLY_TIME_BUDGET: Duration = Duration::from_millis(250);
/// How long a lane keeps its real-time reserve after its last live request
/// or session operation. It covers the gap between the turns of a call, so
/// batch work does not fill the lane while a caller is listening.
const REALTIME_RESERVE_HOLD: Duration = Duration::from_secs(30);

/// Schedule-time managed prefix probe for one exact session: the cursor its
/// first prefill span may start at, or `None` for a zero-start prefill.
pub(crate) type ManagedPrefixProbe<'a> = dyn FnMut(&SessionKey) -> Option<u32> + 'a;

/// The execution lane of a request: the loaded model instance it is bound
/// to. Rows with no bound instance share the unbound lane (`None`).
pub(crate) type ExecutionLane = Option<ModelInstanceId>;

/// What one step driver serves: `None` is the whole engine (the single
/// step driver), `Some(lane)` one lane's step driver.
pub(crate) type LaneScope = Option<ExecutionLane>;

/// The lanes one schedule may serve. A lane with a dispatch in flight is
/// busy: none of its rows is scheduled until that dispatch commits or rolls
/// back, so its decode rows cannot be planned twice. Other lanes schedule
/// as usual.
#[derive(Debug, Clone, Default)]
pub(crate) struct LaneSelection {
    only: Option<ExecutionLane>,
    busy: HashSet<ExecutionLane>,
}

impl LaneSelection {
    /// Every lane.
    pub(crate) fn all() -> Self {
        Self::default()
    }

    /// The lanes `scope` serves.
    pub(crate) fn scoped(scope: LaneScope) -> Self {
        Self {
            only: scope,
            busy: HashSet::new(),
        }
    }

    /// This selection without `busy` lanes.
    pub(crate) fn excluding(mut self, busy: impl IntoIterator<Item = ExecutionLane>) -> Self {
        self.busy.extend(busy);
        self
    }

    pub(crate) fn admits(&self, lane: ExecutionLane) -> bool {
        self.only.is_none_or(|only| only == lane) && !self.busy.contains(&lane)
    }

    fn is_unrestricted(&self) -> bool {
        self.only.is_none() && self.busy.is_empty()
    }
}

/// Scheduling policy for the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SchedulingPolicy {
    /// First-come, first-served.
    FCFS,
    /// Priority-based scheduling (higher priority first)
    Priority,
    /// Weighted workload-class service with priority ordering inside each class.
    #[default]
    WeightedFair,
}

/// Configuration for the scheduler.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum batch size
    pub max_batch_size: usize,
    /// Maximum tokens per step (token budget)
    pub max_tokens_per_step: usize,
    /// Scheduling policy
    pub policy: SchedulingPolicy,
    /// Enable chunked prefill
    pub enable_chunked_prefill: bool,
    /// Threshold for chunked prefill
    pub chunked_prefill_threshold: usize,
    /// Defer lower-priority decode while a higher-priority request is waiting.
    pub enable_preemption: bool,
    /// Enable adaptive, latency-aware batching heuristics.
    pub enable_adaptive_batching: bool,
    /// Minimum token budget for adaptive scheduling.
    pub min_tokens_per_step: usize,
    /// Target time-to-first-token.
    pub target_ttft_ms: f64,
    /// Target decode time per output token.
    pub target_decode_tpot_ms: f64,
    /// Wait time interval used for priority aging.
    pub priority_aging_ms: u64,
    /// Enable deadline-aware scheduling boosts.
    pub enable_deadline_scheduling: bool,
    /// Soft SLA budget for critical requests.
    pub critical_sla_ms: u64,
    /// Soft SLA budget for high-priority requests.
    pub high_sla_ms: u64,
    /// Soft SLA budget for normal-priority requests.
    pub normal_sla_ms: u64,
    /// Soft SLA budget for low-priority requests.
    pub low_sla_ms: u64,
    /// Enable thermal/power-aware adaptive throttling.
    pub enable_power_adaptive: bool,
    /// External thermal pressure hint in [0, 1].
    pub thermal_pressure_hint: f64,
    /// Power-save mode for low-power local edge devices.
    pub power_save_mode: bool,
    /// Enable multi-token decode quanta when latency pressure is low.
    pub enable_decode_quanta: bool,
    /// Maximum decode tokens per request in one scheduler step.
    pub max_decode_tokens_per_request: usize,
    /// Physical dispatches the core launches per step (its candidate
    /// dispatch limit). Decode selection never needs more.
    pub physical_dispatch_limit: usize,
    /// Rows one dispatch of an unbatched decode stage holds: the physical
    /// launch limit, which is one unless launches run concurrently.
    pub unbatched_dispatch_rows: usize,
    /// Sequences the engine retains at once; with a model's decode rows it
    /// bounds the sequences one lane runs.
    pub max_retained_sequences: usize,
    /// Sequences a lane keeps free of Batch and Background requests while
    /// it has live demand, and among those beyond its decode rows at all
    /// times. `None` is automatic (a quarter of the lane's capacity, at
    /// least one); zero disables the reserve.
    pub realtime_row_reserve: Option<usize>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 8,
            max_tokens_per_step: 384,
            policy: SchedulingPolicy::WeightedFair,
            enable_chunked_prefill: false,
            chunked_prefill_threshold: 192,
            enable_preemption: false,
            enable_adaptive_batching: false,
            min_tokens_per_step: 96,
            target_ttft_ms: 250.0,
            target_decode_tpot_ms: 40.0,
            priority_aging_ms: 1_000,
            enable_deadline_scheduling: true,
            critical_sla_ms: 200,
            high_sla_ms: 400,
            normal_sla_ms: 1_000,
            low_sla_ms: 2_500,
            enable_power_adaptive: false,
            thermal_pressure_hint: 0.0,
            power_save_mode: false,
            enable_decode_quanta: false,
            max_decode_tokens_per_request: 2,
            physical_dispatch_limit: 1,
            unbatched_dispatch_rows: 1,
            max_retained_sequences: 8,
            realtime_row_reserve: None,
        }
    }
}

impl From<&EngineCoreConfig> for SchedulerConfig {
    fn from(config: &EngineCoreConfig) -> Self {
        let capacity = config.resolved_physical_execution_capacity();
        Self {
            max_batch_size: config.max_batch_size,
            max_tokens_per_step: config.max_tokens_per_step,
            policy: config.scheduling_policy,
            enable_chunked_prefill: config.effective_chunked_prefill(),
            chunked_prefill_threshold: config.chunked_prefill_threshold,
            enable_preemption: config.enable_preemption,
            enable_adaptive_batching: config.enable_adaptive_batching,
            min_tokens_per_step: config.min_tokens_per_step,
            target_ttft_ms: config.target_ttft_ms,
            target_decode_tpot_ms: config.target_decode_tpot_ms,
            priority_aging_ms: config.priority_aging_ms,
            enable_deadline_scheduling: config.enable_deadline_scheduling,
            critical_sla_ms: config.critical_sla_ms,
            high_sla_ms: config.high_sla_ms,
            normal_sla_ms: config.normal_sla_ms,
            low_sla_ms: config.low_sla_ms,
            enable_power_adaptive: config.enable_power_adaptive,
            thermal_pressure_hint: config.thermal_pressure_hint,
            power_save_mode: config.power_save_mode,
            enable_decode_quanta: config.enable_decode_quanta,
            max_decode_tokens_per_request: config.max_decode_tokens_per_request,
            physical_dispatch_limit: capacity.candidate_dispatch_limit.get(),
            unbatched_dispatch_rows: capacity.physical_launch_limit.get(),
            max_retained_sequences: config.max_retained_sequences,
            realtime_row_reserve: config.realtime_row_reserve,
        }
    }
}

/// A request wrapper for priority queue ordering.
#[derive(Debug, Clone)]
struct PriorityRequest {
    request_id: RequestId,
    priority: Priority,
    workload_class: WorkloadClass,
    arrival_time: Instant,
}

impl PartialEq for PriorityRequest {
    fn eq(&self, other: &Self) -> bool {
        self.request_id == other.request_id
    }
}

impl Eq for PriorityRequest {}

impl PartialOrd for PriorityRequest {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PriorityRequest {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher priority first, then earlier arrival time
        match self.priority.cmp(&other.priority) {
            Ordering::Equal => self
                .workload_class
                .adaptive_score_boost()
                .partial_cmp(&other.workload_class.adaptive_score_boost())
                .unwrap_or(Ordering::Equal)
                .then_with(|| other.arrival_time.cmp(&self.arrival_time)), // Earlier is greater
            ord => ord,
        }
    }
}

/// Result of scheduling a step.
#[derive(Debug, Clone)]
pub struct ScheduleResult {
    /// Requests scheduled for decode (already running)
    pub decode_requests: Vec<ScheduledRequest>,
    /// Requests scheduled for prefill (new requests)
    pub prefill_requests: Vec<ScheduledRequest>,
    /// Requests rejected before execution because their caller deadline elapsed.
    pub expired_requests: Vec<ExpiredRequest>,
    /// Total tokens to process this step
    pub total_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpiredRequest {
    pub request_id: RequestId,
    pub sequence_id: SequenceId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TerminalReleaseCause {
    Completed,
    Failed,
    Cancelled,
    TimedOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BeginTerminalRelease {
    Started { confirmation_required: bool },
    AlreadyPending { confirmation_required: bool },
    StaleOrMissing,
}

#[derive(Debug, Clone)]
struct PendingRelease {
    session: SessionKey,
    cause: TerminalReleaseCause,
    confirmation_required: bool,
    cleanup_confirmed: bool,
    terminal_delivered: bool,
    cleanup_attempts: u32,
    retry_at: Instant,
}

impl ExpiredRequest {
    pub fn session_key(&self) -> SessionKey {
        SessionKey::new(self.request_id.clone(), self.sequence_id)
    }
}

impl ScheduleResult {
    pub fn empty() -> Self {
        Self {
            decode_requests: Vec::new(),
            prefill_requests: Vec::new(),
            expired_requests: Vec::new(),
            total_tokens: 0,
        }
    }

    /// Check if there's any work to do
    pub fn has_work(&self) -> bool {
        self.has_execution_work() || !self.expired_requests.is_empty()
    }

    pub fn has_execution_work(&self) -> bool {
        !self.decode_requests.is_empty() || !self.prefill_requests.is_empty()
    }

    /// Get all scheduled request IDs
    pub fn all_request_ids(&self) -> Vec<RequestId> {
        let mut ids: Vec<_> = self
            .decode_requests
            .iter()
            .chain(self.prefill_requests.iter())
            .map(|r| r.request_id.clone())
            .collect();
        ids.dedup();
        ids
    }
}

/// A request that has been scheduled for processing.
#[derive(Debug, Clone)]
pub struct ScheduledRequest {
    /// Monotonic identity for this exact scheduling decision.
    pub plan_id: PlanId,
    /// Request ID
    pub request_id: RequestId,
    /// Sequence ID
    pub sequence_id: SequenceId,
    /// Number of tokens to process this step
    pub num_tokens: usize,
    /// Whether this is a prefill (first pass) or decode (continuation)
    pub is_prefill: bool,
    /// Number of tokens already computed (for chunked prefill)
    pub num_computed_tokens: usize,
    /// Authoritative bounded unit of work for the executor.
    pub work: WorkUnit,
}

impl ScheduledRequest {
    /// Stable identity for the public request ID's current scheduler incarnation.
    pub fn session_key(&self) -> SessionKey {
        SessionKey::new(self.request_id.clone(), self.sequence_id)
    }
}

/// Runtime telemetry used by adaptive scheduling.
#[derive(Debug, Clone)]
pub struct SchedulerTelemetry {
    /// Exponential moving average of time-to-first-token.
    pub avg_ttft_ms: f64,
    /// Exponential moving average of decode time per generated token.
    pub avg_decode_tpot_ms: f64,
    /// Exponential moving average of waiting queue age.
    pub avg_queue_age_ms: f64,
    /// Current adaptive token budget.
    pub dynamic_tokens_per_step: usize,
    /// Current adaptive prefill chunk threshold.
    pub dynamic_prefill_chunk_threshold: usize,
}

impl SchedulerTelemetry {
    fn new(default_budget: usize) -> Self {
        let default_chunk = default_budget.max(32);
        Self {
            avg_ttft_ms: 0.0,
            avg_decode_tpot_ms: 0.0,
            avg_queue_age_ms: 0.0,
            dynamic_tokens_per_step: default_budget.max(1),
            dynamic_prefill_chunk_threshold: default_chunk,
        }
    }

    fn update_ewma(current: &mut f64, sample: f64, alpha: f64) {
        if sample <= 0.0 {
            return;
        }
        if *current <= 0.0 {
            *current = sample;
        } else {
            *current = (*current * (1.0 - alpha)) + (sample * alpha);
        }
    }
}

type TenantServiceKey = (WorkloadClass, Option<[u8; 32]>);

#[derive(Debug, Clone, Copy, Default)]
struct TenantService {
    units: u64,
    last_selected: u64,
}

/// Request scheduler.
pub struct Scheduler {
    config: SchedulerConfig,
    /// Waiting queue (FCFS mode)
    waiting_fcfs: VecDeque<RequestId>,
    /// Waiting queue (Priority mode)
    waiting_priority: BinaryHeap<PriorityRequest>,
    /// Membership index for waiting requests (enables O(1) removals and lazy queue cleanup).
    waiting_members: HashSet<RequestId>,
    /// Running requests (by request ID)
    running: HashMap<RequestId, RunningRequest>,
    /// Request metadata
    requests: HashMap<RequestId, RequestMetadata>,
    /// FIFO ingress for engine-owned realtime sessions. These sessions never
    /// enter the ordinary prompt/decode queues.
    realtime_sessions: HashMap<RequestId, RealtimeSchedulerState>,
    /// Terminal sessions whose executor-owned cache has not yet been proven
    /// released, or whose terminal event has not yet been delivered. Logical
    /// blocks and the public request ID remain fenced until both conditions are
    /// satisfied.
    pending_releases: HashMap<RequestId, PendingRelease>,
    /// Next sequence ID
    next_sequence_id: SequenceId,
    /// Next execution plan identity.
    next_plan_id: PlanId,
    /// Monotonic fair-service clock for realtime session rotation.
    next_realtime_service_clock: u64,
    /// Monotonic scheduling cycle used for one-cycle preemption resume fences.
    /// Adaptive scheduling telemetry.
    telemetry: SchedulerTelemetry,
    /// Completed scheduling quanta by workload class for weighted service.
    class_service: HashMap<WorkloadClass, u64>,
    /// Classes that held waiting or running work at the last schedule.
    active_service_classes: HashSet<WorkloadClass>,
    /// Weighted virtual time reached by every active class; never decreases.
    class_virtual_floor: u64,
    tenant_service: HashMap<TenantServiceKey, TenantService>,
    tenant_service_floor: HashMap<WorkloadClass, u64>,
    /// Starvation debts of the whole engine, read by the single step driver.
    debts: StarvationDebts,
    /// Starvation debts of each lane, read by that lane's step driver. Both
    /// are kept on every commit; a lane is absent while it owes nothing.
    lane_debts: HashMap<ExecutionLane, StarvationDebts>,
    /// Committed non-realtime quanta, stamped on each row they served.
    service_clock: u64,
    /// Lanes with live demand: a Realtime or Streaming request, or a
    /// real-time session operation, seen within `REALTIME_RESERVE_HOLD`.
    live_demand: Arc<LiveDemandBoard>,
}

/// The live demand of every lane. The scheduler keeps it; the runtime holds
/// the same board to read it between the device jobs of batch work that
/// runs outside the scheduler, and to record the streams that do.
#[derive(Debug, Default)]
pub(crate) struct LiveDemandBoard {
    lanes: std::sync::Mutex<HashMap<ExecutionLane, LiveDemand>>,
}

impl LiveDemandBoard {
    fn lanes(&self) -> std::sync::MutexGuard<'_, HashMap<ExecutionLane, LiveDemand>> {
        self.lanes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// When the live demand of `lane` lapses, if it has any at `now`.
    fn held_until(&self, lane: ExecutionLane, now: Instant) -> Option<Instant> {
        self.lanes()
            .get(&lane)
            .map(|demand| demand.until)
            .filter(|until| *until > now)
    }

    /// Whether work of `workload_class` on `lane` should give the device up
    /// between its own units of work: it is Batch or Background work and
    /// the lane has live demand at `now`.
    pub(crate) fn batch_work_yields(
        &self,
        lane: ExecutionLane,
        workload_class: WorkloadClass,
        now: Instant,
    ) -> bool {
        Scheduler::is_reserve_bound_class(workload_class) && self.held_until(lane, now).is_some()
    }

    /// Record the live demand of a Realtime or Streaming stream of
    /// `model_variant` that runs on `lane` outside the scheduler (a
    /// direct-route stream), held from `now` as a request's is.
    pub(crate) fn note_direct_stream(
        &self,
        lane: ExecutionLane,
        model_variant: ModelVariant,
        workload_class: WorkloadClass,
        now: Instant,
    ) {
        if !Scheduler::is_live_class(workload_class) {
            return;
        }
        let mut lanes = self.lanes();
        // The stream has no execution profile; the lane keeps the rows of
        // the same model's last live engine request.
        let decode_dispatch_rows = lanes
            .get(&lane)
            .filter(|demand| demand.model_variant == Some(model_variant))
            .and_then(|demand| demand.decode_dispatch_rows);
        lanes.insert(
            lane,
            LiveDemand {
                until: now + REALTIME_RESERVE_HOLD,
                model_variant: Some(model_variant),
                decode_dispatch_rows,
            },
        );
    }
}

/// The live demand of one lane.
#[derive(Debug, Clone, Copy)]
struct LiveDemand {
    /// When the lane's reserve lapses unless another live request is seen.
    until: Instant,
    /// Model and decode rows of the live request last seen, for callers
    /// that ask for the model's allowance before they submit work.
    model_variant: Option<ModelVariant>,
    decode_dispatch_rows: Option<usize>,
}

/// Bounded-starvation guards, counted over committed transactions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct StarvationDebts {
    /// Decode-only transactions observed while an indivisible full prefill was
    /// waiting. This bounds starvation without pretending that a Full adapter
    /// can safely resume a scheduler-authored chunk.
    decode_only_steps_with_waiting_full_prefill: usize,
    /// Decode-bearing transactions observed while a resumable prefill had no
    /// scheduler slot. Unlike a full prefill, one incremental span can share
    /// the transaction once this bounded wait expires.
    decode_only_steps_with_waiting_incremental_prefill: usize,
    /// Committed decode transactions that served only realtime rows while an
    /// ordinary decode row was ready. Once this bounded debt is reached the
    /// next decode transaction is left to ordinary rows.
    realtime_only_steps_with_ready_decode: usize,
    /// Committed decode transactions that served only codec or finalization
    /// rows while an AR decode row was ready; bounded the same way.
    audio_only_steps_with_ready_decode: usize,
    /// How long those transactions ran. A codec unit can be a Fish chunk of
    /// tens of milliseconds or a Chatterbox acoustic unit of half a second,
    /// so the AR rows' wait is bounded in time as well as in steps.
    audio_only_time_with_ready_decode: Duration,
}

#[derive(Debug, Clone)]
struct RealtimePendingOperation {
    id: RealtimeOperationId,
    external: RealtimeExternalOperation,
    phase: RealtimeSubphase,
    remaining_output_steps: usize,
    committed_cache_append: usize,
}

#[derive(Debug, Clone)]
enum RealtimeExternalOperation {
    Push {
        input: InputRange,
        max_cache_append: usize,
    },
    Finish {
        max_cache_append: usize,
    },
}

impl RealtimePendingOperation {
    fn max_cache_append(&self) -> usize {
        match self.external {
            RealtimeExternalOperation::Push {
                max_cache_append, ..
            }
            | RealtimeExternalOperation::Finish { max_cache_append } => max_cache_append,
        }
    }

    fn work(&self, committed_input_samples: usize, committed_decode_steps: usize) -> WorkUnit {
        match self.phase {
            RealtimeSubphase::Preparation => {
                let (mode, input) = match self.external {
                    RealtimeExternalOperation::Push { input, .. } => {
                        (RealtimePreparationMode::Push, input)
                    }
                    RealtimeExternalOperation::Finish { .. } => (
                        RealtimePreparationMode::Finish,
                        InputRange {
                            start: committed_input_samples,
                            end: committed_input_samples,
                        },
                    ),
                };
                WorkUnit::RealtimePreparation {
                    operation_id: self.id,
                    mode,
                    input,
                    max_output_steps: self.remaining_output_steps,
                    max_cache_append: self.max_cache_append(),
                    retained_state_input: InputRange {
                        start: self.id.get().saturating_sub(1) as usize,
                        end: self.id.get() as usize,
                    },
                    auxiliary_state: None,
                }
            }
            RealtimeSubphase::PromptPrefill { cache_append } => WorkUnit::RealtimePromptPrefill {
                operation_id: self.id,
                max_output_steps: self.remaining_output_steps,
                cache_append,
            },
            RealtimeSubphase::DecodeContinuation => WorkUnit::RealtimeDecodeContinuation {
                operation_id: self.id,
                max_output_steps: self.remaining_output_steps,
                max_cache_append: 1,
                retained_state_input: InputRange {
                    start: committed_decode_steps,
                    end: committed_decode_steps.saturating_add(1),
                },
                auxiliary_state: None,
            },
            RealtimeSubphase::Completion => WorkUnit::RealtimeCompletion {
                operation_id: self.id,
            },
        }
    }
}

#[derive(Debug, Clone)]
struct RealtimeSchedulerState {
    sequence_id: SequenceId,
    committed_input_samples: usize,
    committed_decode_steps: usize,
    enqueued_input_samples: usize,
    next_operation_id: u64,
    pending: VecDeque<RealtimePendingOperation>,
    in_flight: Option<RealtimeInFlight>,
    last_service_clock: u64,
    finish_enqueued: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RealtimeInFlight {
    plan_id: PlanId,
    operation_id: RealtimeOperationId,
    subphase: RealtimeSubphase,
}

/// A scheduler-authenticated realtime transition whose publication contains no
/// remaining fallible work. The scheduler must not be mutated between prepare
/// and publish; the engine core owns that serialized boundary.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedRealtimeStageOutcome {
    session_epoch: SequenceId,
    outcome: RealtimeStageOutcome,
    remaining_output_steps: usize,
    committed_cache_append: usize,
    committed_input_samples: usize,
    committed_decode_steps: usize,
    final_stage: bool,
}

/// Metadata for a request in the scheduler.
#[derive(Debug, Clone)]
struct RequestMetadata {
    request_id: RequestId,
    sequence_id: SequenceId,
    task_type: TaskType,
    model_variant: Option<ModelVariant>,
    lane: ExecutionLane,
    priority: Priority,
    workload_class: WorkloadClass,
    tenant_key: Option<[u8; 32]>,
    arrival_time: Instant,
    deadline_at: Instant,
    hard_deadline: Option<Instant>,
    total_prompt_tokens: usize,
    max_tokens: usize,
    cache_policy: RequestCachePolicy,
    retry_not_before: Option<Instant>,
    replay_prompt_tokens: Option<usize>,
    capacity_blocked_on: Option<SessionKey>,
    /// Capacity replays this request has been through; at
    /// `MAX_CAPACITY_REPLAYS` it is no longer chosen as a replay victim.
    capacity_replays: u8,
    /// Retained per-session bound after a pre-execution workspace rejection.
    workspace_prefill_token_cap: Option<usize>,
    /// DS1.2b: declared `CommittedSnapshots` interval of the loaded contract.
    /// The first prefill chunk is aligned to this boundary so the committed
    /// tensor state can publish a snapshot for cross-request fork.
    managed_snapshot_prefill_interval: Option<u32>,
    /// Phase 5a: the prompt's stable-history boundary declared by the
    /// prepared prompt. A prefill span crossing its interval-aligned floor
    /// is clipped to end there, so the manager can publish the committed
    /// tensor snapshot that the conversation's next turn attaches to.
    managed_snapshot_boundary: Option<u32>,
    /// The prompt's first-turn (system prompt) boundary, clipped like the
    /// history boundary so requests sharing only a system prompt can attach.
    managed_preamble_boundary: Option<u32>,
    /// DS1.5: managed prefix cursor, probed at admission and again when a
    /// resumable prefill is selected before any progress (SCH-F7). Tokens
    /// below this cursor are already resident (shared pages plus a forked
    /// tensor snapshot), so the first prefill span starts here instead of
    /// zero. `None` means a conventional zero-start prefill.
    managed_prefix_cursor: Option<u32>,
    /// Probed cursors this request lost before prepare could attach them.
    managed_prefix_cursor_losses: u8,
    /// The real-time reserve has held this request back at least once.
    reserve_deferred: bool,
    /// The stream's pacing, when its caller measures its lead over real
    /// time, and whether it was paced when this step began.
    pacing: Option<StreamPacing>,
    paced: bool,
}

impl RequestMetadata {
    fn prefill_tokens(&self) -> usize {
        self.replay_prompt_tokens
            .unwrap_or(self.total_prompt_tokens)
    }

    /// The class whose share of service this request draws on: Batch while
    /// its stream is paced, else its own. Pacing changes nothing else: the
    /// request keeps its deadlines, decode quanta, capacity rank and place
    /// outside the real-time reserve.
    fn service_class(&self) -> WorkloadClass {
        if self.paced {
            WorkloadClass::Batch
        } else {
            self.workload_class
        }
    }
}

#[derive(Debug, Clone)]
struct RequestCachePolicy {
    mode: Option<CacheMode>,
    prefill: PrefillMode,
    decode_batch: NativeBatchMode,
    recompute_safe: bool,
    cache_release_safe: bool,
    /// The loaded family rebuilds a released session by replaying its tokens.
    token_replay: bool,
    preferred_decode_tokens: usize,
    sustained_decode_quantum: bool,
    /// DS9.4: the loaded model can run shared speculative envelopes, so
    /// multi-token quanta are granted inside continuous batches (not only
    /// solo) subject to the fairness gates.
    speculative_decode_batch: bool,
    /// Model-preferred prefill span for an isolated request (0: none).
    preferred_prefill_tokens: usize,
    /// Decode rows one physical dispatch of this model holds; `None` until
    /// the loaded profile is installed, which leaves selection unclamped.
    decode_dispatch_rows: Option<usize>,
    /// Phase 3a: prefill spans run in the same mixed dispatch as decode rows
    /// (always resumable), sharing its rows and one token budget.
    mixed_step: bool,
    /// The family's prompts always prefill in spans (see
    /// `ExecutionProfile::prefill_spans_required`).
    prefill_spans_required: bool,
    /// The family's own prefill grid (`ExecutionProfile::prefill_grid_tokens`).
    prefill_grid_tokens: usize,
    /// `ExecutionProfile::prefill_service_decode_steps` (0: the engine's).
    prefill_service_decode_steps: usize,
}

impl Default for RequestCachePolicy {
    fn default() -> Self {
        Self {
            mode: None,
            // Fail closed until the loaded adapter explicitly proves resumable
            // incremental-prefill safe points.
            prefill: PrefillMode::Full,
            decode_batch: NativeBatchMode::None,
            recompute_safe: false,
            cache_release_safe: false,
            token_replay: false,
            preferred_decode_tokens: 1,
            sustained_decode_quantum: false,
            speculative_decode_batch: false,
            preferred_prefill_tokens: 0,
            decode_dispatch_rows: None,
            mixed_step: false,
            prefill_spans_required: false,
            prefill_grid_tokens: 0,
            prefill_service_decode_steps: 0,
        }
    }
}

/// Decode rows that can share one physical dispatch: the same loaded model,
/// task and native decode batching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodeDispatchKey {
    model_variant: Option<ModelVariant>,
    task_type: TaskType,
    decode_batch: NativeBatchMode,
}

/// State for a running request.
#[derive(Debug, Clone)]
struct RunningRequest {
    sequence_id: SequenceId,
    /// Number of tokens processed so far (prompt + generated)
    num_tokens_processed: usize,
    /// Number of tokens generated so far
    num_tokens_generated: usize,
    /// Whether prefill is complete
    prefill_complete: bool,
    /// Whether a prefill quantum has been scheduled but not yet committed.
    prefill_in_flight: bool,
    /// A committed decoder quantum requested a distinct terminal model stage.
    finalize_pending: bool,
    audio_decode_pending: Option<usize>,
    audio_decode_in_flight: bool,
    /// Last codec/finalization dispatch, for fair rotation among equal priorities.
    audio_last_service: u64,
    /// The exact finalization quantum has been planned but not yet committed.
    finalize_in_flight: bool,
    /// Scheduler-visible incremental-prefill quanta committed for this request.
    incremental_prefill_quanta_committed: usize,
    /// Priority of this request
    priority: Priority,
    /// Whether this request has produced its first output token.
    first_token_emitted: bool,
    /// Whether this request is temporarily paused due to preemption.
    paused: bool,
    /// Service clock of this request's last committed quantum or
    /// capacity-withheld turn; decode rotates through equal-priority rows by
    /// it (0: never served).
    last_service: u64,
    /// A resumable atomic prefill (a long-form ASR job) just committed one
    /// operation: its next operation waits until another ready prompt has
    /// taken a prefill slot, so a long job does not hold new requests until
    /// it ends.
    yield_prefill_to_waiting: bool,
}

impl Scheduler {
    /// Create a new scheduler.
    pub fn new(config: SchedulerConfig) -> Self {
        let mut telemetry = SchedulerTelemetry::new(config.max_tokens_per_step);
        telemetry.dynamic_prefill_chunk_threshold = config.chunked_prefill_threshold.max(32);
        Self {
            config,
            waiting_fcfs: VecDeque::new(),
            waiting_priority: BinaryHeap::new(),
            waiting_members: HashSet::new(),
            running: HashMap::new(),
            requests: HashMap::new(),
            realtime_sessions: HashMap::new(),
            pending_releases: HashMap::new(),
            next_sequence_id: 0,
            next_plan_id: 1,
            next_realtime_service_clock: 1,
            telemetry,
            class_service: HashMap::new(),
            active_service_classes: HashSet::new(),
            class_virtual_floor: 0,
            tenant_service: HashMap::new(),
            tenant_service_floor: HashMap::new(),
            debts: StarvationDebts::default(),
            lane_debts: HashMap::new(),
            service_clock: 0,
            live_demand: Arc::default(),
        }
    }

    fn ensure_realtime_service_clock_capacity(&mut self, quanta: usize) {
        let required = u64::try_from(quanta).unwrap_or(u64::MAX);
        if self
            .next_realtime_service_clock
            .checked_add(required)
            .is_some()
        {
            return;
        }
        let mut order = self
            .realtime_sessions
            .iter()
            .map(|(request_id, state)| {
                (
                    state.last_service_clock,
                    state.sequence_id,
                    request_id.clone(),
                )
            })
            .collect::<Vec<_>>();
        order.sort_unstable();
        for (rank, (_, _, request_id)) in order.into_iter().enumerate() {
            if let Some(state) = self.realtime_sessions.get_mut(&request_id) {
                state.last_service_clock = u64::try_from(rank).unwrap_or(u64::MAX - 1);
            }
        }
        self.next_realtime_service_clock = u64::try_from(self.realtime_sessions.len())
            .unwrap_or(u64::MAX - 1)
            .saturating_add(1);
    }

    /// Add a request to the waiting queue.
    pub fn add_request(&mut self, request: &EngineCoreRequest) -> bool {
        if self.requests.contains_key(&request.id)
            || self.pending_releases.contains_key(&request.id)
        {
            return false;
        }

        let sequence_id = self.next_sequence_id;
        self.next_sequence_id += 1;
        let arrival_time = request.arrival_time;

        let max_tokens = match (request.task_type, request.params.max_tokens) {
            (TaskType::TTS, 0) => usize::MAX,
            (_, 0) => 2048,
            (_, value) => value,
        };
        let deadline_at = request.deadline.unwrap_or_else(|| {
            arrival_time + self.deadline_for_request(request.priority, request.workload_class)
        });

        let metadata = RequestMetadata {
            request_id: request.id.clone(),
            sequence_id,
            task_type: request.task_type,
            model_variant: request.model_variant,
            lane: request.model_instance_id(),
            priority: request.priority,
            workload_class: request.workload_class,
            tenant_key: request.tenant_key,
            arrival_time,
            deadline_at,
            hard_deadline: request.deadline,
            total_prompt_tokens: request.num_prompt_tokens(),
            // TTS uses max_tokens=0 to indicate "auto". Keep scheduler decode budget
            // effectively unbounded so model-level stop criteria can terminate naturally.
            // For other task types, guard against zero-budget stalls if upstream
            // validation is ever bypassed.
            max_tokens,
            cache_policy: RequestCachePolicy::default(),
            retry_not_before: None,
            replay_prompt_tokens: None,
            capacity_blocked_on: None,
            capacity_replays: 0,
            workspace_prefill_token_cap: loaded_prefill_token_cap(request),
            managed_snapshot_prefill_interval: request
                .v2_state_descriptor()
                .and_then(declared_snapshot_prefill_interval),
            managed_snapshot_boundary: request.managed_snapshot_boundary(),
            managed_preamble_boundary: request.managed_preamble_boundary(),
            managed_prefix_cursor: request.managed_prefix_cursor(),
            managed_prefix_cursor_losses: 0,
            reserve_deferred: false,
            pacing: request.stream_pacing.clone(),
            paced: false,
        };

        self.requests.insert(request.id.clone(), metadata);
        if Self::is_live_class(request.workload_class) {
            self.note_live_demand(&request.id, Instant::now());
        }

        self.enqueue_waiting_request(request.id.clone());

        debug!(
            "Added request {} to waiting queue (sequence_id={}, prompt_tokens={})",
            request.id,
            sequence_id,
            request.num_prompt_tokens()
        );
        true
    }

    pub(crate) fn add_realtime_session(&mut self, request: &EngineCoreRequest) -> bool {
        if !request.is_realtime_asr_session()
            || self.requests.contains_key(&request.id)
            || self.pending_releases.contains_key(&request.id)
        {
            return false;
        }
        let sequence_id = self.next_sequence_id;
        self.next_sequence_id = self.next_sequence_id.saturating_add(1);
        let arrival_time = request.arrival_time;
        let deadline_at = request.deadline.unwrap_or_else(|| {
            arrival_time + self.deadline_for_request(request.priority, request.workload_class)
        });
        self.requests.insert(
            request.id.clone(),
            RequestMetadata {
                request_id: request.id.clone(),
                sequence_id,
                task_type: request.task_type,
                model_variant: request.model_variant,
                lane: request.model_instance_id(),
                priority: request.priority,
                workload_class: request.workload_class,
                tenant_key: request.tenant_key,
                arrival_time,
                deadline_at,
                hard_deadline: request.deadline,
                total_prompt_tokens: 0,
                max_tokens: usize::MAX,
                cache_policy: RequestCachePolicy::default(),
                retry_not_before: None,
                replay_prompt_tokens: None,
                capacity_blocked_on: None,
                capacity_replays: 0,
                workspace_prefill_token_cap: loaded_prefill_token_cap(request),
                managed_snapshot_prefill_interval: request
                    .v2_state_descriptor()
                    .and_then(declared_snapshot_prefill_interval),
                managed_snapshot_boundary: request.managed_snapshot_boundary(),
                managed_preamble_boundary: request.managed_preamble_boundary(),
                managed_prefix_cursor: request.managed_prefix_cursor(),
                managed_prefix_cursor_losses: 0,
                reserve_deferred: false,
                pacing: None,
                paced: false,
            },
        );
        self.running.insert(
            request.id.clone(),
            RunningRequest {
                sequence_id,
                num_tokens_processed: 0,
                num_tokens_generated: 0,
                prefill_complete: true,
                prefill_in_flight: false,
                finalize_pending: false,
                audio_decode_pending: None,
                audio_decode_in_flight: false,
                audio_last_service: 0,
                finalize_in_flight: false,
                incremental_prefill_quanta_committed: 0,
                priority: request.priority,
                first_token_emitted: false,
                paused: false,
                last_service: 0,
                yield_prefill_to_waiting: false,
            },
        );
        let initial_service_clock = self.next_realtime_service_clock.saturating_sub(1);
        self.realtime_sessions.insert(
            request.id.clone(),
            RealtimeSchedulerState {
                sequence_id,
                committed_input_samples: 0,
                committed_decode_steps: 0,
                enqueued_input_samples: 0,
                next_operation_id: 1,
                pending: VecDeque::new(),
                in_flight: None,
                last_service_clock: initial_service_clock,
                finish_enqueued: false,
            },
        );
        self.note_live_demand(&request.id, Instant::now());
        true
    }

    pub(crate) fn enqueue_realtime_push(
        &mut self,
        session: &SessionKey,
        sample_count: usize,
        max_output_steps: usize,
        max_cache_append: usize,
    ) -> crate::error::Result<(RealtimeOperationId, InputRange)> {
        if sample_count == 0 || max_cache_append == 0 {
            return Err(crate::error::Error::InvalidInput(
                "realtime push requires non-empty samples and a cache append ceiling".into(),
            ));
        }
        let state = self
            .realtime_sessions
            .get_mut(&session.request_id)
            .ok_or_else(|| {
                crate::error::Error::InvalidInput("realtime session is not active".into())
            })?;
        if state.sequence_id != session.epoch || state.finish_enqueued {
            return Err(crate::error::Error::InvalidInput(
                "realtime push crossed its session fence or followed finish".into(),
            ));
        }
        let end = state
            .enqueued_input_samples
            .checked_add(sample_count)
            .ok_or_else(|| {
                crate::error::Error::InvalidInput("realtime sample cursor overflow".into())
            })?;
        let input = InputRange::new(state.enqueued_input_samples, end)?;
        let id = RealtimeOperationId::new(state.next_operation_id);
        state.next_operation_id = state.next_operation_id.checked_add(1).ok_or_else(|| {
            crate::error::Error::InferenceError("realtime operation identity overflow".into())
        })?;
        state.enqueued_input_samples = end;
        state.pending.push_back(RealtimePendingOperation {
            id,
            external: RealtimeExternalOperation::Push {
                input,
                max_cache_append,
            },
            phase: RealtimeSubphase::Preparation,
            remaining_output_steps: max_output_steps,
            committed_cache_append: 0,
        });
        self.note_live_demand(&session.request_id, Instant::now());
        Ok((id, input))
    }

    pub(crate) fn enqueue_realtime_finish(
        &mut self,
        session: &SessionKey,
        max_output_steps: usize,
        max_cache_append: usize,
    ) -> crate::error::Result<RealtimeOperationId> {
        if max_cache_append == 0 {
            return Err(crate::error::Error::InvalidInput(
                "realtime finish requires a cache append ceiling".into(),
            ));
        }
        let state = self
            .realtime_sessions
            .get_mut(&session.request_id)
            .ok_or_else(|| {
                crate::error::Error::InvalidInput("realtime session is not active".into())
            })?;
        if state.sequence_id != session.epoch || state.finish_enqueued {
            return Err(crate::error::Error::InvalidInput(
                "realtime finish crossed its session fence or was already queued".into(),
            ));
        }
        let id = RealtimeOperationId::new(state.next_operation_id);
        state.next_operation_id = state.next_operation_id.checked_add(1).ok_or_else(|| {
            crate::error::Error::InferenceError("realtime operation identity overflow".into())
        })?;
        state.finish_enqueued = true;
        state.pending.push_back(RealtimePendingOperation {
            id,
            external: RealtimeExternalOperation::Finish { max_cache_append },
            phase: RealtimeSubphase::Preparation,
            remaining_output_steps: max_output_steps,
            committed_cache_append: 0,
        });
        self.note_live_demand(&session.request_id, Instant::now());
        Ok(id)
    }

    /// The board this scheduler keeps its lanes' live demand on.
    pub(crate) fn live_demand_board(&self) -> Arc<LiveDemandBoard> {
        self.live_demand.clone()
    }

    /// Classes whose requests are live demand: a caller is waiting on
    /// their output as it is produced.
    fn is_live_class(workload_class: WorkloadClass) -> bool {
        matches!(
            workload_class,
            WorkloadClass::Realtime | WorkloadClass::Streaming
        )
    }

    /// Classes the real-time reserve holds back.
    fn is_reserve_bound_class(workload_class: WorkloadClass) -> bool {
        matches!(
            workload_class,
            WorkloadClass::Batch | WorkloadClass::Background
        )
    }

    /// Record live demand on the lane of `request_id`, held from `now`.
    fn note_live_demand(&mut self, request_id: &RequestId, now: Instant) {
        let Some(metadata) = self.requests.get(request_id) else {
            return;
        };
        // A request added since the last step has no profile yet; the
        // lane keeps the rows of the same model's earlier live request.
        let mut lanes = self.live_demand.lanes();
        let decode_dispatch_rows = metadata.cache_policy.decode_dispatch_rows.or_else(|| {
            lanes
                .get(&metadata.lane)
                .filter(|demand| demand.model_variant == metadata.model_variant)
                .and_then(|demand| demand.decode_dispatch_rows)
        });
        lanes.insert(
            metadata.lane,
            LiveDemand {
                until: now + REALTIME_RESERVE_HOLD,
                model_variant: metadata.model_variant,
                decode_dispatch_rows,
            },
        );
    }

    /// Read every stream's pacing once for this step, so the step charges
    /// and compares a request under one class throughout. A request that
    /// has finished is no longer here, so pacing it changes nothing.
    fn refresh_stream_pacing(&mut self, now: Instant) {
        for metadata in self.requests.values_mut() {
            metadata.paced = metadata
                .pacing
                .as_ref()
                .is_some_and(|pacing| pacing.is_paced(now));
        }
    }

    /// Renew the live demand of every lane that holds a Realtime or
    /// Streaming request, waiting or running, and drop the lanes whose hold
    /// has lapsed. An open real-time session with no operation queued is
    /// not demand: its lane keeps the reserve only for the hold. Neither is
    /// a paced stream, whose listener already holds audio in hand.
    fn refresh_live_demand(&mut self, now: Instant) {
        self.live_demand
            .lanes()
            .retain(|_, demand| demand.until > now);
        let live = self
            .requests
            .iter()
            .filter(
                |(request_id, metadata)| match self.realtime_sessions.get(*request_id) {
                    Some(state) => state.in_flight.is_some() || !state.pending.is_empty(),
                    None => !metadata.paced && Self::is_live_class(metadata.workload_class),
                },
            )
            .map(|(request_id, _)| request_id.clone())
            .collect::<Vec<_>>();
        for request_id in live {
            self.note_live_demand(&request_id, now);
        }
    }

    /// Batch and Background requests a lane of `decode_dispatch_rows` may
    /// run while it has live demand, or `None` when no reserve applies. The
    /// lane's sequence capacity is its model's decode rows, bounded by the
    /// sequences the engine retains; a one-sequence lane has nothing to
    /// reserve, and batch work always keeps at least one sequence.
    fn reserve_limit(&self, decode_dispatch_rows: Option<usize>) -> Option<usize> {
        let capacity = decode_dispatch_rows?.min(self.config.max_retained_sequences);
        if capacity <= 1 {
            return None;
        }
        let reserve = self
            .config
            .realtime_row_reserve
            .unwrap_or((capacity / 4).max(1));
        (reserve > 0).then(|| capacity.saturating_sub(reserve).max(1))
    }

    /// Batch and Background requests a lane of `decode_dispatch_rows` may
    /// run when it has no live demand, or `None` when nothing bounds them.
    /// A lane that retains more sequences than one dispatch decodes gains
    /// no throughput from filling them all, and a sequence cannot be taken
    /// back from a running request, so the first live request after a
    /// quiet spell would wait for a batch request to finish. Batch work
    /// therefore leaves the reserve free among the sequences beyond the
    /// dispatch, and still fills every decode row.
    fn idle_limit(&self, decode_dispatch_rows: Option<usize>) -> Option<usize> {
        let rows = decode_dispatch_rows?;
        let sequences = self.config.max_retained_sequences;
        if sequences <= rows {
            return None;
        }
        let reserve = self
            .config
            .realtime_row_reserve
            .unwrap_or((sequences / 4).max(1));
        (reserve > 0).then(|| sequences.saturating_sub(reserve).max(rows))
    }

    /// Whether the real-time reserve holds a waiting request back: it is
    /// Batch or Background work and its lane already runs as many such
    /// requests as the reserve allows, with live demand or without. A
    /// request whose profile is not installed has no known capacity and is
    /// never held.
    fn reserve_defers(&self, metadata: &RequestMetadata, now: Instant) -> bool {
        if !Self::is_reserve_bound_class(metadata.workload_class) {
            return false;
        }
        let rows = metadata.cache_policy.decode_dispatch_rows;
        let live_limit = self
            .live_demand
            .batch_work_yields(metadata.lane, metadata.workload_class, now)
            .then(|| self.reserve_limit(rows))
            .flatten();
        let Some(limit) = live_limit.or_else(|| self.idle_limit(rows)) else {
            return false;
        };
        let running = self
            .running
            .keys()
            .filter_map(|request_id| self.requests.get(request_id))
            .filter(|other| {
                other.lane == metadata.lane && Self::is_reserve_bound_class(other.workload_class)
            })
            .count();
        running >= limit
    }

    /// How many requests of `model_variant` a caller below the Realtime
    /// class may run at once while the model has live demand; `None` when
    /// it has none or no reserve applies. Long-form fan-out sizes itself
    /// from this, so one long request does not fill the model.
    pub(crate) fn reserved_admission_limit(
        &self,
        model_variant: ModelVariant,
        now: Instant,
    ) -> Option<usize> {
        self.live_demand
            .lanes()
            .values()
            .filter(|demand| demand.until > now && demand.model_variant == Some(model_variant))
            .filter_map(|demand| self.reserve_limit(demand.decode_dispatch_rows))
            .min()
    }

    /// Install the loaded executor's cache contract for one exact scheduler
    /// incarnation. Stale profiles cannot mutate a reused public request ID.
    pub fn update_execution_profile(
        &mut self,
        session: &SessionKey,
        profile: &ExecutionProfile,
    ) -> bool {
        let Some(metadata) = self.requests.get_mut(&session.request_id) else {
            return false;
        };
        if metadata.sequence_id != session.epoch {
            return false;
        }
        let decode_dispatch_rows = if profile.decode_batch == NativeBatchMode::None {
            self.config.unbatched_dispatch_rows
        } else {
            profile.max_batch_size
        };
        metadata.cache_policy = RequestCachePolicy {
            mode: Some(profile.cache_mode),
            // Only an explicit incremental contract is scheduler-resumable.
            // `None` is not a weaker form of incremental prefill; for a
            // sequence with prompt tokens it must fail closed as indivisible.
            prefill: if profile.prefill == PrefillMode::Incremental {
                PrefillMode::Incremental
            } else {
                PrefillMode::Full
            },
            decode_batch: profile.decode_batch,
            recompute_safe: profile.recompute_safe,
            cache_release_safe: profile.cache_release_safe,
            token_replay: profile.replay == ReplayCapability::TokenReplay,
            preferred_decode_tokens: profile.preferred_decode_tokens.max(1),
            sustained_decode_quantum: profile.effective_sustained_decode_quantum(),
            speculative_decode_batch: profile.speculative_decode_batch,
            preferred_prefill_tokens: profile.preferred_prefill_tokens,
            decode_dispatch_rows: Some(decode_dispatch_rows.max(1)),
            mixed_step: profile.mixed_step && profile.prefill == PrefillMode::Incremental,
            prefill_spans_required: profile.prefill_spans_required
                && profile.prefill == PrefillMode::Incremental,
            prefill_grid_tokens: if profile.prefill == PrefillMode::Incremental {
                profile.prefill_grid_tokens
            } else {
                0
            },
            prefill_service_decode_steps: profile.prefill_service_decode_steps,
        };
        metadata.managed_snapshot_prefill_interval = profile.managed_snapshot_prefill_interval;
        true
    }

    /// The next cell of the family's own prefill grid from `start`, rows
    /// `[start, min(next boundary, prompt))`, when the family has one. Such a
    /// span is exact: it is never cut to the step's chunk or budget, since a
    /// shorter span has no exact cut in the family's model.
    fn prefill_grid_cell(metadata: &RequestMetadata, start: usize) -> Option<usize> {
        let grid = metadata.cache_policy.prefill_grid_tokens;
        (grid > 0 && metadata.cache_policy.prefill == PrefillMode::Incremental).then(|| {
            (start / grid)
                .saturating_add(1)
                .saturating_mul(grid)
                .min(metadata.prefill_tokens())
                .saturating_sub(start)
        })
    }

    /// DS1.2b: align the first prefill chunk of a snapshot-sharing contract to
    /// the declared snapshot interval, so its commit cursor is a boundary the
    /// manager can publish a committed tensor snapshot at. Later chunks and
    /// non-incremental modes keep their exact targets.
    fn align_first_prefill_chunk(
        metadata: &RequestMetadata,
        num_computed: usize,
        target_tokens: usize,
    ) -> usize {
        let Some(interval) = metadata.managed_snapshot_prefill_interval else {
            return target_tokens;
        };
        if num_computed != 0 || metadata.cache_policy.prefill != PrefillMode::Incremental {
            return target_tokens;
        }
        let interval = usize::try_from(interval).unwrap_or(0);
        if interval < 2 {
            return target_tokens;
        }
        let boundary = target_tokens - target_tokens % interval;
        if boundary >= interval && boundary < target_tokens {
            boundary
        } else {
            target_tokens
        }
    }

    /// Phase 5a: clip an incremental prefill span `[start, start + tokens)`
    /// that crosses a declared snapshot boundary (the first-turn boundary,
    /// then the history boundary), floored to the snapshot interval, so it
    /// ends exactly on the first one it crosses. Spans that cross none keep
    /// their exact length.
    fn clip_prefill_to_snapshot_boundary(
        metadata: &RequestMetadata,
        start: usize,
        tokens: usize,
    ) -> usize {
        let Some(interval) = metadata.managed_snapshot_prefill_interval else {
            return tokens;
        };
        if metadata.cache_policy.prefill != PrefillMode::Incremental || interval < 2 {
            return tokens;
        }
        let interval = interval as usize;
        let end = start.saturating_add(tokens);
        [
            metadata.managed_preamble_boundary,
            metadata.managed_snapshot_boundary,
        ]
        .into_iter()
        .flatten()
        .map(|boundary| boundary as usize - boundary as usize % interval)
        .filter(|aligned| *aligned > start && *aligned < end)
        .min()
        .map_or(tokens, |aligned| aligned - start)
    }

    /// Schedule requests for the next step.
    pub fn schedule(&mut self) -> ScheduleResult {
        self.schedule_inner(None, &LaneSelection::all())
    }

    /// [`Self::schedule`] for the rows of `lanes` only, re-probing the
    /// managed prefix index for every resumable prefill selected before it
    /// has made progress (SCH-F7).
    pub(crate) fn schedule_with_prefix_probe(
        &mut self,
        probe: &mut ManagedPrefixProbe<'_>,
        lanes: &LaneSelection,
    ) -> ScheduleResult {
        self.schedule_inner(Some(probe), lanes)
    }

    /// Whether `lanes` admits the request's lane.
    fn lane_admits(&self, lanes: &LaneSelection, request_id: &RequestId) -> bool {
        lanes.is_unrestricted()
            || self
                .requests
                .get(request_id)
                .is_some_and(|metadata| lanes.admits(metadata.lane))
    }

    /// Waiting requests in `lanes`.
    fn waiting_in(&self, lanes: &LaneSelection) -> usize {
        if lanes.is_unrestricted() {
            return self.waiting_count();
        }
        self.waiting_members
            .iter()
            .filter(|request_id| self.lane_admits(lanes, request_id))
            .count()
    }

    fn schedule_inner(
        &mut self,
        mut prefix_probe: Option<&mut ManagedPrefixProbe<'_>>,
        lanes: &LaneSelection,
    ) -> ScheduleResult {
        let mut result = ScheduleResult::empty();
        result.expired_requests = self.expire_deadlines();
        let scheduling_now = Instant::now();
        self.refresh_stream_pacing(scheduling_now);
        self.refresh_tenant_service();
        self.refresh_class_service();
        self.refresh_live_demand(scheduling_now);
        let mut remaining_batch = self.config.max_batch_size;
        self.refresh_queue_age_sample();
        self.update_dynamic_budget();

        let total_budget = self.current_token_budget();
        let debts = self.debts(lanes.only);
        let waiting_in_lanes = self.waiting_in(lanes);
        let waiting_full_prefill = self.has_eligible_full_prefill(scheduling_now, lanes);
        let force_full_prefill_service = waiting_full_prefill
            && debts.decode_only_steps_with_waiting_full_prefill
                >= self.full_prefill_service_bound(scheduling_now, lanes);
        let waiting_incremental_prefill =
            self.has_eligible_incremental_prefill(scheduling_now, lanes);
        let force_incremental_prefill_service = !force_full_prefill_service
            && waiting_incremental_prefill
            && debts.decode_only_steps_with_waiting_incremental_prefill
                >= MAX_DECODE_ONLY_STEPS_WITH_WAITING_INCREMENTAL_PREFILL;
        let latency_sensitive_waiting = self.has_latency_sensitive_waiting(lanes);
        let throughput_waiting_only =
            !latency_sensitive_waiting && self.has_throughput_or_background_waiting(lanes);
        let mut decode_budget = total_budget;
        let mut reserved_prefill_budget = 0;
        // When every live request runs mixed steps, prefill spans share the
        // decode dispatch: decode rows take their tokens first and prefill
        // spans the rest of one budget, so no slice is reserved for a slot
        // the phases no longer contend for.
        let unified_budget = self.all_requests_mixed(lanes);
        if !unified_budget && self.config.enable_adaptive_batching && total_budget > 0 {
            let target_ttft_ms = self.config.target_ttft_ms;
            let mut prefill_share: f64 = if self.telemetry.avg_ttft_ms > target_ttft_ms {
                0.55
            } else if self.telemetry.avg_ttft_ms > target_ttft_ms * 0.8 {
                0.40
            } else {
                0.25
            };
            if latency_sensitive_waiting {
                prefill_share = prefill_share.max(0.55);
            } else if throughput_waiting_only {
                prefill_share = if self.running.is_empty() {
                    prefill_share.max(0.50)
                } else {
                    prefill_share.min(0.30)
                };
            }
            reserved_prefill_budget = ((total_budget as f64) * prefill_share) as usize;
            reserved_prefill_budget = reserved_prefill_budget.clamp(1, total_budget);
            decode_budget = total_budget.saturating_sub(reserved_prefill_budget);
        } else if !unified_budget
            && self.config.policy == SchedulingPolicy::WeightedFair
            && waiting_in_lanes > 0
            && total_budget > 0
        {
            reserved_prefill_budget = total_budget.clamp(1, 32);
            decode_budget = total_budget.saturating_sub(reserved_prefill_budget);
        }
        if force_full_prefill_service {
            // Full-prefill adapters expose no resumable scheduler safe point.
            // Give one such prompt an isolated transaction after a bounded
            // number of decode-only commits instead of mixing it behind live
            // decode output or pretending it can honor a token chunk.
            decode_budget = 0;
            reserved_prefill_budget = total_budget;
        } else if force_incremental_prefill_service {
            // Preserve both a token budget and a physical row for one
            // resumable span. The remaining rows/tokens can continue decode.
            let forced_prefill_budget = if total_budget > 1 {
                self.config
                    .chunked_prefill_threshold
                    .max(1)
                    .min(total_budget - 1)
            } else {
                total_budget
            };
            reserved_prefill_budget = reserved_prefill_budget.max(forced_prefill_budget);
            decode_budget = total_budget.saturating_sub(reserved_prefill_budget);
        }
        let mut remaining_decode_budget = decode_budget;

        // Realtime and ordinary rows never share a physical batch, and the
        // core launches the first-formed lane. Once committed realtime-only
        // transactions reach the bound, yield this transaction entirely.
        let reserve_ordinary_decode = debts.realtime_only_steps_with_ready_decode
            >= MAX_REALTIME_ONLY_STEPS_WITH_READY_DECODE
            && self.ordinary_decode_ready(scheduling_now, false, lanes);

        // Realtime operations are already admitted, session-fenced quanta.
        // Schedule at most one FIFO head per session and keep their source
        // sample clock independent from token-prefill/decode accounting.
        self.ensure_realtime_service_clock_capacity(self.realtime_sessions.len());
        let mut realtime_candidates = self
            .realtime_sessions
            .iter()
            .filter_map(|(request_id, state)| {
                (state.in_flight.is_none()
                    && !state.pending.is_empty()
                    && self.lane_admits(lanes, request_id))
                .then_some((
                    state.last_service_clock,
                    state.sequence_id,
                    request_id.clone(),
                ))
            })
            .collect::<Vec<_>>();
        realtime_candidates.sort_unstable();
        for (_, _, request_id) in realtime_candidates {
            if remaining_batch == 0 || remaining_decode_budget == 0 {
                break;
            }
            if reserve_ordinary_decode {
                break;
            }
            let Some(state) = self.realtime_sessions.get_mut(&request_id) else {
                continue;
            };
            let Some(operation) = state.pending.front().cloned() else {
                continue;
            };
            let plan_id = self.next_plan_id;
            self.next_plan_id = self.next_plan_id.saturating_add(1);
            state.in_flight = Some(RealtimeInFlight {
                plan_id,
                operation_id: operation.id,
                subphase: operation.phase,
            });
            state.last_service_clock = self.next_realtime_service_clock;
            self.next_realtime_service_clock = self
                .next_realtime_service_clock
                .checked_add(1)
                .expect("realtime service clock capacity was reserved");
            let num_computed_tokens = state.committed_input_samples;
            let work = operation.work(state.committed_input_samples, state.committed_decode_steps);
            result.decode_requests.push(ScheduledRequest {
                plan_id,
                request_id,
                sequence_id: state.sequence_id,
                num_tokens: 1,
                is_prefill: false,
                num_computed_tokens,
                work,
            });
            remaining_decode_budget = remaining_decode_budget.saturating_sub(1);
            remaining_batch -= 1;
            result.total_tokens = result.total_tokens.saturating_add(1);
        }

        // Finalization is a distinct, cache-free model stage. Schedule it
        // ahead of ordinary decode so a completed acoustic row cannot consume
        // another decoder quantum or be stranded by its output-token ceiling.
        // A sustained supply of codec work must still leave a bounded
        // opportunity for AR to refill other streams' audio buffers. Codec and
        // AR rows form separate lanes, so the reserved transaction is AR-only.
        let reserve_ordinary_decode = (debts.audio_only_steps_with_ready_decode >= 4
            || debts.audio_only_time_with_ready_decode >= AUDIO_ONLY_TIME_BUDGET)
            && self.ordinary_decode_ready(scheduling_now, true, lanes);
        let mut finalize_candidates = self
            .running
            .iter()
            .filter(|(id, running)| {
                (running.finalize_pending || running.audio_decode_pending.is_some())
                    && !running.finalize_in_flight
                    && !running.audio_decode_in_flight
                    && !self.realtime_sessions.contains_key(*id)
                    && self.lane_admits(lanes, id)
            })
            .filter_map(|(id, running)| {
                let metadata = self.requests.get(id)?;
                if self.capacity_waiting(metadata) {
                    return None;
                }
                if metadata
                    .retry_not_before
                    .is_some_and(|not_before| not_before > scheduling_now)
                {
                    return None;
                }
                Some((
                    id.clone(),
                    running.sequence_id,
                    running.priority,
                    running.num_tokens_processed,
                    running.audio_last_service,
                ))
            })
            .collect::<Vec<_>>();
        while !finalize_candidates.is_empty() {
            finalize_candidates.sort_by(|left, right| {
                let left_aged = self.next_plan_id.saturating_sub(left.4) >= 8;
                let right_aged = self.next_plan_id.saturating_sub(right.4) >= 8;
                self.compare_tenant_service_with(&self.tenant_service, &left.0, &right.0)
                    .then_with(|| right_aged.cmp(&left_aged))
                    .then_with(|| {
                        if left_aged && right_aged {
                            left.4.cmp(&right.4)
                        } else {
                            right.2.cmp(&left.2)
                        }
                    })
                    .then_with(|| left.4.cmp(&right.4))
                    .then_with(|| left.1.cmp(&right.1))
            });
            let (request_id, sequence_id, _priority, num_computed_tokens, _) =
                finalize_candidates.remove(0);
            if remaining_batch == 0
                || remaining_decode_budget == 0
                || reserve_ordinary_decode
                || (remaining_batch <= 1 && force_incremental_prefill_service)
            {
                break;
            }
            let plan_id = self.next_plan_id;
            self.next_plan_id = self.next_plan_id.saturating_add(1);
            let work = if let Some(running) = self.running.get_mut(&request_id) {
                running.audio_last_service = plan_id;
                if let Some(max_frames) = running.audio_decode_pending {
                    running.audio_decode_in_flight = true;
                    WorkUnit::SequenceAudioDecode { max_frames }
                } else {
                    running.finalize_in_flight = true;
                    WorkUnit::SequenceFinalize {
                        max_output_steps: 1,
                    }
                }
            } else {
                continue;
            };
            self.record_scheduled_service(&request_id, Self::service_units_for_work(1, &work));
            result.decode_requests.push(ScheduledRequest {
                plan_id,
                request_id,
                sequence_id,
                num_tokens: 1,
                is_prefill: false,
                num_computed_tokens,
                work,
            });
            remaining_decode_budget = remaining_decode_budget.saturating_sub(1);
            remaining_batch -= 1;
            result.total_tokens = result.total_tokens.saturating_add(1);
        }

        // Phase 1: schedule decode requests (already running prefill-complete requests).
        let mut decode_candidates: Vec<_> = self
            .running
            .iter()
            .filter(|(_, r)| {
                r.prefill_complete && !r.finalize_pending && r.audio_decode_pending.is_none()
            })
            .filter(|(id, _)| {
                !self.realtime_sessions.contains_key(*id) && self.lane_admits(lanes, id)
            })
            .filter_map(|(id, r)| {
                let metadata = self.requests.get(id)?;
                if self.capacity_waiting(metadata) {
                    return None;
                }
                if metadata
                    .retry_not_before
                    .is_some_and(|not_before| not_before > scheduling_now)
                {
                    return None;
                }
                let remaining_decode_tokens =
                    metadata.max_tokens.saturating_sub(r.num_tokens_generated);
                if remaining_decode_tokens == 0 {
                    return None;
                }
                let overdue_ms = self.request_overdue_ms(metadata);
                Some((
                    id.clone(),
                    r.sequence_id,
                    r.priority,
                    r.num_tokens_processed,
                    remaining_decode_tokens,
                    r.num_tokens_generated,
                    r.paused,
                    metadata.workload_class,
                    overdue_ms,
                    metadata.cache_policy.decode_batch == NativeBatchMode::Continuous,
                    metadata.cache_policy.preferred_decode_tokens,
                    metadata.cache_policy.sustained_decode_quantum,
                    metadata.cache_policy.speculative_decode_batch,
                    r.last_service,
                ))
            })
            .collect();

        if self.config.enable_adaptive_batching
            && self.config.policy != SchedulingPolicy::WeightedFair
        {
            // Favor overdue requests first, rotating among them by last
            // service, then requests close to completion.
            decode_candidates.sort_by(|a, b| {
                (b.8 > 0.0)
                    .cmp(&(a.8 > 0.0))
                    .then_with(|| a.13.cmp(&b.13))
                    .then_with(|| b.8.partial_cmp(&a.8).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| b.6.cmp(&a.6))
                    .then_with(|| {
                        b.7.adaptive_score_boost()
                            .partial_cmp(&a.7.adaptive_score_boost())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| a.4.cmp(&b.4))
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.5.cmp(&b.5))
            });
        } else if self.config.policy == SchedulingPolicy::WeightedFair {
            // Repeatedly take the row whose workload class, then tenant, has
            // the least simulated service, and charge that group one unit.
            // Rows of one (class, tenant) group always compare by their own
            // keys, so the rows are sorted once and only each group's head
            // competes: O(R log R + R*G) for R rows in G groups, instead of
            // a selection sort over every row (SCH-F9).
            decode_candidates.sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| a.13.cmp(&b.13))
                    .then_with(|| b.8.partial_cmp(&a.8).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let mut groups: Vec<(TenantServiceKey, TenantService, VecDeque<usize>)> = Vec::new();
            let mut group_of = HashMap::<TenantServiceKey, usize>::new();
            for (row, candidate) in decode_candidates.iter().enumerate() {
                let key = self
                    .requests
                    .get(&candidate.0)
                    .map_or((candidate.7, None), |metadata| {
                        (metadata.service_class(), metadata.tenant_key)
                    });
                let group = *group_of.entry(key).or_insert_with(|| {
                    groups.push((
                        key,
                        self.tenant_service.get(&key).copied().unwrap_or_default(),
                        VecDeque::new(),
                    ));
                    groups.len() - 1
                });
                groups[group].2.push_back(row);
            }
            let mut simulated_service = groups
                .iter()
                .map(|(key, _, _)| {
                    (
                        key.0,
                        self.class_service.get(&key.0).copied().unwrap_or_default(),
                    )
                })
                .collect::<HashMap<_, _>>();
            let mut fair_order = Vec::with_capacity(decode_candidates.len());
            while let Some(next) = (0..groups.len())
                .filter(|group| !groups[*group].2.is_empty())
                .min_by(|left, right| {
                    let (a, b) = (&groups[*left], &groups[*right]);
                    Self::compare_class_service_with(&simulated_service, a.0 .0, b.0 .0)
                        .then_with(|| self.compare_tenant_entries(a.1, b.1))
                        .then_with(|| a.2[0].cmp(&b.2[0]))
                })
            {
                let (key, service, rows) = &mut groups[next];
                fair_order.push(rows.pop_front().expect("only non-empty groups compete"));
                let class_service = simulated_service.entry(key.0).or_default();
                *class_service = class_service.saturating_add(1);
                service.units = service.units.saturating_add(1);
                service.last_selected = self.next_plan_id;
            }
            let mut rows = decode_candidates.into_iter().map(Some).collect::<Vec<_>>();
            decode_candidates = fair_order
                .into_iter()
                .map(|row| rows[row].take().expect("each row is ordered once"))
                .collect();
        } else {
            decode_candidates.sort_by(|a, b| match self.config.policy {
                SchedulingPolicy::FCFS => a.13.cmp(&b.13).then_with(|| a.1.cmp(&b.1)),
                SchedulingPolicy::Priority => {
                    b.2.cmp(&a.2)
                        .then_with(|| a.13.cmp(&b.13))
                        .then_with(|| a.1.cmp(&b.1))
                }
                SchedulingPolicy::WeightedFair => Ordering::Equal,
            });
        }
        let has_decode_demand = !decode_candidates.is_empty();
        let highest_waiting_priority = self
            .waiting_members
            .iter()
            .filter(|request_id| self.lane_admits(lanes, request_id))
            .filter_map(|request_id| self.requests.get(request_id).map(|m| m.priority))
            .max();
        let effective_prefill_chunk_threshold = self.effective_prefill_chunk_threshold();
        // The core launches at most `physical_dispatch_limit` dispatches per
        // step, each holding one model's rows up to its dispatch width. A row
        // that would need a further dispatch waits for a later step instead
        // of beginning a plan the core can only roll back; the rotation by
        // last service then reaches it (SCH-F2).
        let mut decode_dispatches: Vec<(DecodeDispatchKey, usize, usize)> = Vec::new();

        for (
            request_id,
            sequence_id,
            priority,
            num_computed,
            remaining_decode_tokens,
            _generated_tokens,
            _paused,
            workload_class,
            overdue_ms,
            continuous_decode,
            preferred_decode_tokens,
            sustained_decode_quantum,
            speculative_decode_batch,
            _last_service,
        ) in decode_candidates
        {
            if self.config.enable_preemption
                && highest_waiting_priority.is_some_and(|waiting| waiting > priority)
            {
                continue;
            }
            if remaining_batch == 0 || remaining_decode_budget == 0 {
                break;
            }
            if force_incremental_prefill_service && remaining_batch <= 1 {
                break;
            }
            if self.config.policy == SchedulingPolicy::WeightedFair
                && waiting_in_lanes > 0
                && remaining_batch <= 1
            {
                break;
            }
            let dispatch = self.requests.get(&request_id).and_then(|metadata| {
                let rows = metadata.cache_policy.decode_dispatch_rows?;
                let key = DecodeDispatchKey {
                    model_variant: metadata.model_variant,
                    task_type: metadata.task_type,
                    decode_batch: metadata.cache_policy.decode_batch,
                };
                Some((key, rows))
            });
            let dispatch_slot = match &dispatch {
                Some((key, _)) => {
                    let open = decode_dispatches
                        .iter()
                        .position(|(open, used, rows)| open == key && used < rows);
                    match open {
                        Some(index) => Some(index),
                        None if decode_dispatches.len() < self.config.physical_dispatch_limit => {
                            Some(decode_dispatches.len())
                        }
                        None => continue,
                    }
                }
                None => None,
            };
            // A mixed dispatch keeps its last row for a waiting prefill span,
            // as the weighted-fair split keeps one row of the step.
            if unified_budget && waiting_incremental_prefill {
                if let (Some((_, rows)), Some(index)) = (&dispatch, dispatch_slot) {
                    let used = decode_dispatches.get(index).map_or(0, |open| open.1);
                    if *rows > 1 && used + 1 >= *rows {
                        continue;
                    }
                }
            }

            // A running row between prefill spans waits too: a multi-token
            // quantum would hold each of its spans back by the whole quantum.
            let num_tokens = self.decode_token_quanta(
                remaining_decode_budget,
                remaining_decode_tokens,
                waiting_in_lanes > 0 || waiting_incremental_prefill,
                overdue_ms,
                workload_class,
                preferred_decode_tokens,
                continuous_decode,
                sustained_decode_quantum,
                speculative_decode_batch,
            );
            if num_tokens == 0 {
                continue;
            }
            if let (Some((key, rows)), Some(index)) = (dispatch, dispatch_slot) {
                match decode_dispatches.get_mut(index) {
                    Some((_, used, _)) => *used += 1,
                    None => decode_dispatches.push((key, 1, rows)),
                }
            }

            let quantum_reason = if num_tokens > 1 {
                "model_preference"
            } else if remaining_decode_budget <= 1 || remaining_decode_tokens <= 1 {
                "token_budget"
            } else if waiting_in_lanes > 0 || self.running.len() > 1 {
                "peer_fairness"
            } else if overdue_ms > 0.0 && !sustained_decode_quantum {
                "soft_deadline"
            } else if preferred_decode_tokens <= 1 {
                "scalar_model_policy"
            } else {
                "workload_policy"
            };
            debug!(
                request_id = %request_id,
                granted_tokens = num_tokens,
                preferred_tokens = preferred_decode_tokens,
                quantum_reason,
                sustained_decode_quantum,
                "Decode quantum granted"
            );

            if let Some(running) = self.running.get_mut(&request_id) {
                running.paused = false;
            }

            let plan_id = self.next_plan_id;
            self.next_plan_id = self.next_plan_id.saturating_add(1);
            result.decode_requests.push(ScheduledRequest {
                plan_id,
                request_id: request_id.clone(),
                sequence_id,
                num_tokens,
                is_prefill: false,
                num_computed_tokens: num_computed,
                work: WorkUnit::SequenceStep {
                    phase: SequencePhase::Decode,
                    input: InputRange {
                        start: num_computed,
                        end: num_computed.saturating_add(num_tokens),
                    },
                    max_output_steps: num_tokens,
                    auxiliary_state: None,
                },
            });

            remaining_decode_budget = remaining_decode_budget.saturating_sub(num_tokens);
            remaining_batch -= 1;
            result.total_tokens += num_tokens;
            self.record_scheduled_service(&request_id, num_tokens);
        }

        // Phase 2: schedule prefill requests.
        let mut remaining_prefill_budget =
            if force_full_prefill_service || force_incremental_prefill_service {
                reserved_prefill_budget
            } else if self.config.enable_adaptive_batching
                || self.config.policy == SchedulingPolicy::WeightedFair
            {
                reserved_prefill_budget.saturating_add(remaining_decode_budget)
            } else {
                remaining_decode_budget
            };
        let mut scheduling_full_prefill_batch = false;

        // Phase 2a: continue incomplete prefills before admitting new waiting requests.
        // An in-flight quantum is excluded until update_after_step commits its
        // progress, preventing duplicate plans when schedule is polled again.
        // A resumable atomic prefill that just ran one operation steps aside
        // until another prompt of its lanes (waiting, or admitted and not yet
        // run) has taken a prefill slot.
        let yielding = self
            .running
            .iter()
            .filter(|(id, running)| running.yield_prefill_to_waiting && self.lane_admits(lanes, id))
            .map(|(id, _)| id.clone())
            .collect::<HashSet<_>>();
        let ready = |metadata: &RequestMetadata| {
            lanes.admits(metadata.lane)
                && !self.capacity_waiting(metadata)
                && metadata
                    .retry_not_before
                    .is_none_or(|retry| retry <= scheduling_now)
        };
        let other_prompt_ready = !yielding.is_empty()
            && (self.waiting_members.iter().any(|request_id| {
                self.requests.get(request_id).is_some_and(|metadata| {
                    ready(metadata) && !self.reserve_defers(metadata, scheduling_now)
                })
            }) || self.running.iter().any(|(request_id, running)| {
                !running.prefill_complete
                    && !running.prefill_in_flight
                    && !yielding.contains(request_id)
                    && self.requests.get(request_id).is_some_and(ready)
            }));
        let mut incomplete_prefill_candidates: Vec<_> = self
            .running
            .iter()
            .filter(|(id, r)| {
                !r.prefill_complete
                    && !r.prefill_in_flight
                    && self.lane_admits(lanes, id)
                    && !(other_prompt_ready && yielding.contains(*id))
            })
            .filter_map(|(id, r)| {
                let metadata = self.requests.get(id)?;
                if self.capacity_waiting(metadata) {
                    return None;
                }
                if metadata
                    .retry_not_before
                    .is_some_and(|not_before| not_before > scheduling_now)
                {
                    return None;
                }
                // Least progress first lets a short chat prompt reach its
                // first token sooner. A transcription's progress says nothing
                // about its wait, so ASR rows rank by arrival alone.
                let progress_rank = if metadata.task_type == TaskType::ASR {
                    0
                } else {
                    r.num_tokens_processed
                };
                Some((
                    id.clone(),
                    r.priority,
                    r.sequence_id,
                    r.num_tokens_processed,
                    progress_rank,
                ))
            })
            .collect();
        while !incomplete_prefill_candidates.is_empty() {
            // A total order: rows that tie on every key go oldest first, not in
            // the running map's hash order. Deferred full prefills (Voxtral,
            // Nemotron offline ASR: progress 0) all tied, so a row could wait
            // behind every later arrival (p95 near the whole run on the H100).
            incomplete_prefill_candidates.sort_by(|a, b| {
                self.compare_tenant_service_with(&self.tenant_service, &a.0, &b.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.4.cmp(&b.4))
                    .then_with(|| a.2.cmp(&b.2))
            });

            let (request_id, _priority, sequence_id, mut num_computed, _progress_rank) =
                incomplete_prefill_candidates.remove(0);
            if remaining_batch == 0 || remaining_prefill_budget == 0 {
                break;
            }

            let metadata = match self.requests.get(&request_id) {
                Some(m) => m.clone(),
                None => continue,
            };

            // A resumable prefill restarting from zero (after a recompute
            // or a lost cursor) starts above the prefix resident now.
            if num_computed == 0 && metadata.cache_policy.prefill == PrefillMode::Incremental {
                if let Some(probe) = prefix_probe.as_deref_mut() {
                    num_computed = self
                        .reprobe_managed_prefix_cursor(&request_id, probe)
                        .map_or(0, |cursor| {
                            (cursor as usize).min(metadata.prefill_tokens().saturating_sub(1))
                        });
                    if let Some(running) = self.running.get_mut(&request_id) {
                        running.num_tokens_processed = num_computed;
                    }
                }
            }

            let remaining_prompt = metadata.prefill_tokens().saturating_sub(num_computed);
            if remaining_prompt == 0 {
                if let Some(running) = self.running.get_mut(&request_id) {
                    running.prefill_complete = true;
                    running.prefill_in_flight = false;
                    running.paused = false;
                }
                continue;
            }

            let full_prefill = metadata.cache_policy.prefill == PrefillMode::Full;
            if force_full_prefill_service && !full_prefill {
                continue;
            }
            if force_incremental_prefill_service && full_prefill {
                continue;
            }
            if !full_prefill && scheduling_full_prefill_batch {
                continue;
            }
            let mut target_tokens = remaining_prompt;
            let (chunk_threshold, prefill_budget) = self.prefill_chunk_for(
                &metadata,
                effective_prefill_chunk_threshold,
                has_decode_demand,
                waiting_in_lanes,
                remaining_prefill_budget,
            );
            if !full_prefill
                && (self.config.enable_chunked_prefill
                    || metadata.cache_policy.mixed_step
                    || metadata.cache_policy.prefill_spans_required)
                && target_tokens > chunk_threshold
            {
                target_tokens = chunk_threshold;
            }
            // A mixed span takes a row of its model's dispatch.
            let mixed_dispatch = metadata
                .cache_policy
                .mixed_step
                .then(|| Self::mixed_prefill_dispatch(&metadata, &decode_dispatches))
                .flatten();
            if mixed_dispatch
                .is_some_and(|(index, _, _)| index >= self.config.physical_dispatch_limit)
            {
                continue;
            }
            if full_prefill {
                if !result.decode_requests.is_empty()
                    || (!result.prefill_requests.is_empty() && !scheduling_full_prefill_batch)
                {
                    continue;
                }
                scheduling_full_prefill_batch = true;
            } else {
                target_tokens = target_tokens
                    .min(prefill_budget)
                    .min(metadata.workspace_prefill_token_cap.unwrap_or(usize::MAX));
            }
            if target_tokens == 0 {
                continue;
            }

            let target_tokens =
                Self::align_first_prefill_chunk(&metadata, num_computed, target_tokens);
            let target_tokens =
                Self::clip_prefill_to_snapshot_boundary(&metadata, num_computed, target_tokens);
            let target_tokens =
                Self::prefill_grid_cell(&metadata, num_computed).unwrap_or(target_tokens);
            let num_tokens = target_tokens;

            if let Some(running) = self.running.get_mut(&request_id) {
                running.prefill_in_flight = true;
                running.paused = false;
            }
            if let Some(dispatch) = mixed_dispatch {
                Self::claim_dispatch_row(&mut decode_dispatches, dispatch);
            }

            let plan_id = self.next_plan_id;
            self.next_plan_id = self.next_plan_id.saturating_add(1);
            result.prefill_requests.push(ScheduledRequest {
                plan_id,
                request_id: request_id.clone(),
                sequence_id,
                num_tokens,
                is_prefill: true,
                num_computed_tokens: num_computed,
                work: WorkUnit::SequenceStep {
                    phase: SequencePhase::Prefill,
                    input: InputRange {
                        start: num_computed,
                        end: num_computed.saturating_add(num_tokens),
                    },
                    max_output_steps: num_tokens.max(1),
                    auxiliary_state: None,
                },
            });

            if full_prefill {
                remaining_batch -= 1;
            } else {
                remaining_prefill_budget = remaining_prefill_budget.saturating_sub(num_tokens);
                remaining_batch -= 1;
            }
            result.total_tokens += num_tokens;
            self.record_scheduled_service(&request_id, num_tokens);
        }

        let mut deferred_waiting = Vec::new();
        let mut reserve_deferred = Vec::new();
        let max_waiting_attempts = self.waiting_count();
        let mut waiting_attempts = 0usize;

        while remaining_batch > 0
            && remaining_prefill_budget > 0
            && waiting_attempts < max_waiting_attempts
        {
            let request_id = match self.take_next_waiting_request() {
                Some(id) => id,
                None => break,
            };
            waiting_attempts = waiting_attempts.saturating_add(1);

            let mut metadata = match self.requests.get(&request_id) {
                Some(m) => m.clone(),
                None => continue,
            };

            // Check if already running (shouldn't happen, but safety check)
            if self.running.contains_key(&request_id) {
                continue;
            }
            if !lanes.admits(metadata.lane) {
                deferred_waiting.push(request_id);
                continue;
            }
            // Batch work starts only below the reserve limit of its lane
            // (lower while the lane has live demand), so a sequence stays
            // free for the next live request. Nothing running is stopped:
            // the reserve fills as running batch requests finish.
            if self.reserve_defers(&metadata, scheduling_now) {
                if let Some(metadata) = self.requests.get_mut(&request_id) {
                    if !metadata.reserve_deferred {
                        metadata.reserve_deferred = true;
                        crate::engine::metrics::record_realtime_reserve_deferral();
                    }
                }
                reserve_deferred.push(request_id);
                continue;
            }

            // Calculate tokens for this prefill. A probed managed prefix
            // cursor makes the shared-prefix span start above zero; the
            // chunk budget then applies to the residual tokens.
            let full_prefill = metadata.cache_policy.prefill == PrefillMode::Full;
            if force_full_prefill_service && !full_prefill {
                deferred_waiting.push(request_id);
                continue;
            }
            if force_incremental_prefill_service && full_prefill {
                deferred_waiting.push(request_id);
                continue;
            }
            if !full_prefill && scheduling_full_prefill_batch {
                deferred_waiting.push(request_id);
                continue;
            }
            // A full-prefill adapter always runs the whole prompt from position
            // 0, so a probed prefix cursor only applies to resumable prefill.
            // Its first selection re-probes: a burst sharing a system prompt
            // is admitted before the first request publishes it.
            if !full_prefill {
                if let Some(probe) = prefix_probe.as_deref_mut() {
                    metadata.managed_prefix_cursor =
                        self.reprobe_managed_prefix_cursor(&request_id, probe);
                }
            }
            let prefix_start = if full_prefill {
                0
            } else {
                metadata
                    .managed_prefix_cursor
                    .map(|cursor| cursor as usize)
                    .unwrap_or(0)
                    .min(metadata.prefill_tokens().saturating_sub(1))
            };
            let mut target_tokens = metadata.prefill_tokens().saturating_sub(prefix_start);
            let (chunk_threshold, prefill_budget) = self.prefill_chunk_for(
                &metadata,
                effective_prefill_chunk_threshold,
                has_decode_demand,
                waiting_in_lanes,
                remaining_prefill_budget,
            );

            // Apply chunked prefill if enabled and prompt is long
            if !full_prefill
                && (self.config.enable_chunked_prefill
                    || metadata.cache_policy.mixed_step
                    || metadata.cache_policy.prefill_spans_required)
                && target_tokens > chunk_threshold
            {
                target_tokens = chunk_threshold;
            }
            let mixed_dispatch = metadata
                .cache_policy
                .mixed_step
                .then(|| Self::mixed_prefill_dispatch(&metadata, &decode_dispatches))
                .flatten();
            if mixed_dispatch
                .is_some_and(|(index, _, _)| index >= self.config.physical_dispatch_limit)
            {
                deferred_waiting.push(request_id);
                continue;
            }

            // Full-prefill executors cannot honor a scheduler chunk. Permit one
            // indivisible prompt only in an otherwise empty transaction.
            if full_prefill {
                if !result.decode_requests.is_empty()
                    || (!result.prefill_requests.is_empty() && !scheduling_full_prefill_batch)
                {
                    deferred_waiting.push(request_id);
                    continue;
                }
                scheduling_full_prefill_batch = true;
            } else {
                target_tokens = target_tokens
                    .min(prefill_budget)
                    .min(metadata.workspace_prefill_token_cap.unwrap_or(usize::MAX));
            }
            if target_tokens == 0 {
                // This request was taken off the waiting queue: put it back
                // for a later step instead of dropping it.
                deferred_waiting.push(request_id);
                break;
            }

            let target_tokens =
                Self::align_first_prefill_chunk(&metadata, prefix_start, target_tokens);
            let target_tokens =
                Self::clip_prefill_to_snapshot_boundary(&metadata, prefix_start, target_tokens);
            let target_tokens =
                Self::prefill_grid_cell(&metadata, prefix_start).unwrap_or(target_tokens);
            let num_tokens = target_tokens;
            let span_end = prefix_start.saturating_add(num_tokens);

            // Create running state. A jumped request counts its shared
            // prefix as already-committed progress so prefill completion
            // still lands at the full prompt length.
            let running = RunningRequest {
                sequence_id: metadata.sequence_id,
                num_tokens_processed: prefix_start,
                num_tokens_generated: 0,
                // Scheduling is not a commit. A failed/retryable prefill must
                // remain a prefill until update_after_step confirms that the
                // complete prompt was actually consumed.
                prefill_complete: false,
                prefill_in_flight: true,
                finalize_pending: false,
                audio_decode_pending: None,
                audio_decode_in_flight: false,
                audio_last_service: 0,
                finalize_in_flight: false,
                incremental_prefill_quanta_committed: 0,
                priority: metadata.priority,
                first_token_emitted: false,
                paused: false,
                last_service: 0,
                yield_prefill_to_waiting: false,
            };

            let plan_id = self.next_plan_id;
            self.next_plan_id = self.next_plan_id.saturating_add(1);
            result.prefill_requests.push(ScheduledRequest {
                plan_id,
                request_id: request_id.clone(),
                sequence_id: metadata.sequence_id,
                num_tokens,
                is_prefill: true,
                num_computed_tokens: prefix_start,
                work: WorkUnit::SequenceStep {
                    phase: SequencePhase::Prefill,
                    input: InputRange {
                        start: prefix_start,
                        end: span_end,
                    },
                    max_output_steps: num_tokens.max(1),
                    auxiliary_state: None,
                },
            });

            self.running.insert(request_id.clone(), running);
            if let Some(dispatch) = mixed_dispatch {
                Self::claim_dispatch_row(&mut decode_dispatches, dispatch);
            }

            if full_prefill {
                remaining_batch -= 1;
            } else {
                remaining_prefill_budget = remaining_prefill_budget.saturating_sub(num_tokens);
                remaining_batch -= 1;
            }
            result.total_tokens += num_tokens;
            self.record_scheduled_service(&request_id, num_tokens);
        }

        for request_id in deferred_waiting {
            self.enqueue_waiting_request(request_id);
        }
        // Requests the reserve held back were not served: they return to
        // the head of the queue in the order they were taken.
        for request_id in reserve_deferred.into_iter().rev() {
            self.requeue_waiting_front(request_id);
        }
        // The step aside ends once another prompt was scheduled, none is
        // ready, or the slot went unused (the prompts cannot run now).
        if !other_prompt_ready
            || result
                .prefill_requests
                .iter()
                .any(|row| !yielding.contains(&row.request_id))
            || (result.decode_requests.is_empty() && result.prefill_requests.is_empty())
        {
            for request_id in &yielding {
                if let Some(running) = self.running.get_mut(request_id) {
                    running.yield_prefill_to_waiting = false;
                }
            }
        }

        result
    }

    /// Whether a non-realtime row can take a token decode step now.
    /// `token_rows_only` excludes rows whose next quantum is codec or
    /// finalization work.
    fn ordinary_decode_ready(
        &self,
        now: Instant,
        token_rows_only: bool,
        lanes: &LaneSelection,
    ) -> bool {
        self.running.iter().any(|(request_id, running)| {
            running.prefill_complete
                && !(token_rows_only
                    && (running.finalize_pending || running.audio_decode_pending.is_some()))
                && !self.realtime_sessions.contains_key(request_id)
                && self.lane_admits(lanes, request_id)
                && self.requests.get(request_id).is_some_and(|metadata| {
                    running.num_tokens_generated < metadata.max_tokens
                        && !self.capacity_waiting(metadata)
                        && metadata.retry_not_before.is_none_or(|until| until <= now)
                })
        })
    }

    /// Whether every live non-realtime request runs mixed steps, so decode
    /// rows and prefill spans share one token budget.
    fn all_requests_mixed(&self, lanes: &LaneSelection) -> bool {
        let mut live = self
            .running
            .keys()
            .chain(self.waiting_members.iter())
            .filter(|request_id| {
                !self.realtime_sessions.contains_key(*request_id)
                    && self.lane_admits(lanes, request_id)
            })
            .peekable();
        live.peek().is_some()
            && live.all(|request_id| {
                self.requests
                    .get(request_id)
                    .is_some_and(|metadata| metadata.cache_policy.mixed_step)
            })
    }

    /// The dispatch a mixed prefill span would join, as `(index, key,
    /// rows)`: its model's open dispatch with a free row, else the next one.
    /// `None` until the model's dispatch width is installed.
    fn mixed_prefill_dispatch(
        metadata: &RequestMetadata,
        dispatches: &[(DecodeDispatchKey, usize, usize)],
    ) -> Option<(usize, DecodeDispatchKey, usize)> {
        let rows = metadata.cache_policy.decode_dispatch_rows?;
        let key = DecodeDispatchKey {
            model_variant: metadata.model_variant,
            task_type: metadata.task_type,
            decode_batch: metadata.cache_policy.decode_batch,
        };
        let index = dispatches
            .iter()
            .position(|(open, used, rows)| *open == key && used < rows)
            .unwrap_or(dispatches.len());
        Some((index, key, rows))
    }

    fn claim_dispatch_row(
        dispatches: &mut Vec<(DecodeDispatchKey, usize, usize)>,
        (index, key, rows): (usize, DecodeDispatchKey, usize),
    ) {
        match dispatches.get_mut(index) {
            Some((_, used, _)) => *used += 1,
            None => dispatches.push((key, 1, rows)),
        }
    }

    /// Update request state after a step.
    pub fn update_after_step(
        &mut self,
        request_id: &RequestId,
        tokens_processed: usize,
        tokens_generated: usize,
        step_time_ms: f64,
    ) {
        if tokens_processed > 0 || tokens_generated > 0 {
            if let Some(metadata) = self.requests.get_mut(request_id) {
                metadata.retry_not_before = None;
            }
        }
        let incremental_prefill = self
            .requests
            .get(request_id)
            .is_some_and(|metadata| metadata.cache_policy.prefill == PrefillMode::Incremental);
        if let Some(running) = self.running.get_mut(request_id) {
            if tokens_processed > 0 || tokens_generated > 0 {
                self.service_clock = self.service_clock.saturating_add(1);
                running.last_service = self.service_clock;
            }
            if running.audio_decode_in_flight {
                running.audio_decode_in_flight = false;
                running.audio_decode_pending = None;
            }

            let committed_incremental_prefill =
                incremental_prefill && !running.prefill_complete && tokens_processed > 0;
            running.prefill_in_flight = false;
            running.paused = false;
            running.num_tokens_processed += tokens_processed;
            running.num_tokens_generated += tokens_generated;
            if committed_incremental_prefill {
                running.incremental_prefill_quanta_committed = running
                    .incremental_prefill_quanta_committed
                    .saturating_add(1);
                crate::engine::metrics::record_engine_incremental_prefill_commit(
                    tokens_processed,
                    running.incremental_prefill_quanta_committed == 2,
                );
            }

            // Check if prefill is now complete
            if let Some(metadata) = self.requests.get(request_id) {
                if running.num_tokens_processed >= metadata.prefill_tokens() {
                    running.prefill_complete = true;
                }

                if !running.first_token_emitted && tokens_generated > 0 {
                    running.first_token_emitted = true;
                    let ttft_ms = metadata.arrival_time.elapsed().as_secs_f64() * 1000.0;
                    SchedulerTelemetry::update_ewma(&mut self.telemetry.avg_ttft_ms, ttft_ms, 0.20);
                }
            }

            if tokens_generated > 0 && step_time_ms > 0.0 {
                let tpot_ms = step_time_ms / tokens_generated as f64;
                SchedulerTelemetry::update_ewma(
                    &mut self.telemetry.avg_decode_tpot_ms,
                    tpot_ms,
                    0.15,
                );
            }
        }
        self.update_dynamic_budget();
    }

    pub(crate) fn request_sequence_audio_decode(
        &mut self,
        request_id: &RequestId,
        max_frames: usize,
    ) -> crate::error::Result<()> {
        let running = self.running.get_mut(request_id).ok_or_else(|| {
            crate::error::Error::InferenceError("audio decode request is not running".into())
        })?;
        if max_frames == 0
            || !running.prefill_complete
            || running.prefill_in_flight
            || running.finalize_pending
            || running.audio_decode_in_flight
        {
            return Err(crate::error::Error::InferenceError(
                "audio decode requires a committed active sequence".into(),
            ));
        }
        running.audio_decode_pending = Some(max_frames);
        Ok(())
    }

    /// A full stream outbox is a scheduling wait, not permission to allocate
    /// another PCM chunk. Keep committed state while healthy rows progress.
    pub(crate) fn defer_audio_output(
        &mut self,
        request_id: &RequestId,
        max_frames: usize,
    ) -> crate::error::Result<()> {
        self.request_sequence_audio_decode(request_id, max_frames)?;
        let metadata = self.requests.get_mut(request_id).ok_or_else(|| {
            crate::error::Error::InferenceError("audio output request metadata missing".into())
        })?;
        let until = Instant::now() + Duration::from_millis(5);
        metadata.retry_not_before = Some(
            metadata
                .retry_not_before
                .map_or(until, |prior| prior.max(until)),
        );
        Ok(())
    }

    /// Move one committed retained sequence onto its load-sealed finalization
    /// stage. This is deliberately independent of generated-token capacity:
    /// the final decoder frame may consume the request's last output token.
    pub fn request_sequence_finalize(
        &mut self,
        request_id: &RequestId,
    ) -> crate::error::Result<()> {
        let running = self.running.get_mut(request_id).ok_or_else(|| {
            crate::error::Error::InferenceError(
                "cannot finalize a request that is not running".into(),
            )
        })?;
        if !running.prefill_complete || running.prefill_in_flight {
            return Err(crate::error::Error::InferenceError(
                "cannot finalize a sequence before committed prefill".into(),
            ));
        }
        running.finalize_pending = true;
        running.audio_decode_pending = None;
        running.finalize_in_flight = false;
        running.audio_decode_in_flight = false;
        running.paused = false;
        Ok(())
    }

    pub(crate) fn prepare_realtime_stage_outcome(
        &self,
        session: &SessionKey,
        outcome: RealtimeStageOutcome,
    ) -> crate::error::Result<PreparedRealtimeStageOutcome> {
        let state = self
            .realtime_sessions
            .get(&session.request_id)
            .ok_or_else(|| {
                crate::error::Error::InferenceError("committed realtime session is missing".into())
            })?;
        let head = state.pending.front().ok_or_else(|| {
            crate::error::Error::InferenceError(
                "committed realtime operation queue is empty".into(),
            )
        })?;
        if state.sequence_id != session.epoch
            || state.in_flight
                != Some(RealtimeInFlight {
                    plan_id: outcome.plan_id,
                    operation_id: outcome.operation_id,
                    subphase: outcome.completed,
                })
            || head.id != outcome.operation_id
            || head.phase != outcome.completed
        {
            return Err(crate::error::Error::InferenceError(
                "realtime operation commit crossed its FIFO session fence".into(),
            ));
        }
        // One operation may feed several prompt spans: a model that writes
        // between input chunks (LFM3-Audio's LiveASR) prefills the next chunk
        // after the previous one's decode.
        let transition_valid = matches!(
            (head.phase, outcome.next),
            (
                RealtimeSubphase::Preparation
                    | RealtimeSubphase::PromptPrefill { .. }
                    | RealtimeSubphase::DecodeContinuation,
                Some(
                    RealtimeSubphase::PromptPrefill { .. }
                        | RealtimeSubphase::DecodeContinuation
                        | RealtimeSubphase::Completion
                )
            ) | (RealtimeSubphase::Completion, None)
        ) || (outcome.next.is_none()
            && !matches!(head.phase, RealtimeSubphase::Completion));
        if !transition_valid {
            return Err(crate::error::Error::InferenceError(
                "realtime stage outcome requested an invalid subphase transition".into(),
            ));
        }
        if matches!(
            head.phase,
            RealtimeSubphase::Preparation | RealtimeSubphase::Completion
        ) && (outcome.output_steps != 0 || outcome.cache_append != 0)
        {
            return Err(crate::error::Error::InferenceError(
                "realtime preparation/completion cannot report decoder progress".into(),
            ));
        }
        match head.phase {
            RealtimeSubphase::PromptPrefill { cache_append }
                if cache_append == 0
                    || outcome.cache_append != cache_append
                    || outcome.output_steps != 1 =>
            {
                return Err(crate::error::Error::InferenceError(
                    "realtime prompt prefill did not append its exact KV span".into(),
                ));
            }
            RealtimeSubphase::DecodeContinuation
                if outcome.cache_append != 1 || outcome.output_steps != 1 =>
            {
                return Err(crate::error::Error::InferenceError(
                    "realtime decode continuation must append exactly one KV token".into(),
                ));
            }
            _ => {}
        }
        if outcome.output_steps > head.remaining_output_steps
            || outcome.output_steps
                > usize::from(matches!(
                    head.phase,
                    RealtimeSubphase::PromptPrefill { .. } | RealtimeSubphase::DecodeContinuation
                ))
        {
            return Err(crate::error::Error::InferenceError(
                "realtime stage exceeded its remaining output-step bound".into(),
            ));
        }
        let committed_cache_append = head
            .committed_cache_append
            .checked_add(outcome.cache_append)
            .ok_or_else(|| {
                crate::error::Error::InferenceError("realtime KV append clock overflow".into())
            })?;
        if committed_cache_append > head.max_cache_append() {
            return Err(crate::error::Error::InferenceError(
                "realtime stage exceeded its operation KV append ceiling".into(),
            ));
        }
        if let Some(RealtimeSubphase::PromptPrefill { cache_append }) = outcome.next {
            if cache_append == 0
                || committed_cache_append
                    .checked_add(cache_append)
                    .is_none_or(|total| total > head.max_cache_append())
            {
                return Err(crate::error::Error::InferenceError(
                    "realtime prompt prefill exceeds its operation KV append ceiling".into(),
                ));
            }
        }
        let remaining_output_steps = head.remaining_output_steps - outcome.output_steps;
        if outcome.next.is_some()
            && remaining_output_steps == 0
            && !matches!(outcome.next, Some(RealtimeSubphase::Completion))
        {
            return Err(crate::error::Error::InferenceError(
                "realtime stage cannot continue after exhausting its output-step bound".into(),
            ));
        }

        let final_stage = outcome.next.is_none();
        if !final_stage && outcome.input_consumed != 0 {
            return Err(crate::error::Error::InferenceError(
                "intermediate realtime stages cannot commit source input".into(),
            ));
        }
        if final_stage {
            match head.external {
                RealtimeExternalOperation::Push { input, .. } => {
                    if input.start != state.committed_input_samples
                        || outcome.input_consumed != input.len()
                    {
                        return Err(crate::error::Error::InferenceError(
                            "realtime push completion did not consume its exact sample interval"
                                .into(),
                        ));
                    }
                }
                RealtimeExternalOperation::Finish { .. } if outcome.input_consumed != 0 => {
                    return Err(crate::error::Error::InferenceError(
                        "realtime finish cannot consume source samples".into(),
                    ));
                }
                RealtimeExternalOperation::Finish { .. } => {}
            }
        }
        let committed_input_samples = if final_stage {
            match head.external {
                RealtimeExternalOperation::Push { input, .. } => input.end,
                RealtimeExternalOperation::Finish { .. } => state.committed_input_samples,
            }
        } else {
            state.committed_input_samples
        };
        let committed_decode_steps = state
            .committed_decode_steps
            .checked_add(outcome.output_steps)
            .ok_or_else(|| {
                crate::error::Error::InferenceError(
                    "realtime retained decode clock overflow".into(),
                )
            })?;
        Ok(PreparedRealtimeStageOutcome {
            session_epoch: session.epoch,
            outcome,
            remaining_output_steps,
            committed_cache_append,
            committed_input_samples,
            committed_decode_steps,
            final_stage,
        })
    }

    /// Publishes a previously prepared transition. All validation and checked
    /// arithmetic happened in `prepare_realtime_stage_outcome`; violating the
    /// serialized prepare/publish boundary is an engine invariant failure.
    pub(crate) fn publish_prepared_realtime_stage_outcome(
        &mut self,
        session: &SessionKey,
        prepared: PreparedRealtimeStageOutcome,
    ) {
        assert_eq!(session.epoch, prepared.session_epoch);
        let state = self
            .realtime_sessions
            .get_mut(&session.request_id)
            .expect("prepared realtime session remains present until publication");
        assert_eq!(state.sequence_id, prepared.session_epoch);
        assert_eq!(
            state.in_flight,
            Some(RealtimeInFlight {
                plan_id: prepared.outcome.plan_id,
                operation_id: prepared.outcome.operation_id,
                subphase: prepared.outcome.completed,
            })
        );
        let head = state
            .pending
            .front_mut()
            .expect("prepared realtime FIFO head remains present until publication");
        assert_eq!(head.id, prepared.outcome.operation_id);
        assert_eq!(head.phase, prepared.outcome.completed);
        head.remaining_output_steps = prepared.remaining_output_steps;
        head.committed_cache_append = prepared.committed_cache_append;
        state.committed_decode_steps = prepared.committed_decode_steps;
        if prepared.final_stage {
            state.committed_input_samples = prepared.committed_input_samples;
            state.pending.pop_front();
        } else {
            head.phase = prepared
                .outcome
                .next
                .expect("prepared non-final transition has a next phase");
        }
        state.in_flight = None;
    }

    #[cfg(test)]
    pub(crate) fn commit_realtime_stage_outcome(
        &mut self,
        session: &SessionKey,
        outcome: RealtimeStageOutcome,
    ) -> crate::error::Result<()> {
        let prepared = self.prepare_realtime_stage_outcome(session, outcome)?;
        self.publish_prepared_realtime_stage_outcome(session, prepared);
        Ok(())
    }

    pub(crate) fn release_realtime_operation_for_retry(
        &mut self,
        session: &SessionKey,
        plan_id: PlanId,
        operation_id: RealtimeOperationId,
        subphase: RealtimeSubphase,
    ) -> bool {
        let Some(state) = self.realtime_sessions.get_mut(&session.request_id) else {
            return false;
        };
        if state.sequence_id != session.epoch
            || state.in_flight
                != Some(RealtimeInFlight {
                    plan_id,
                    operation_id,
                    subphase,
                })
            || state.pending.front().map(|operation| operation.id) != Some(operation_id)
            || state.pending.front().map(|operation| operation.phase) != Some(subphase)
        {
            return false;
        }
        state.in_flight = None;
        true
    }

    /// The starvation debts `scope`'s step driver reads.
    fn debts(&self, scope: LaneScope) -> StarvationDebts {
        match scope {
            None => self.debts,
            Some(lane) => self.lane_debts.get(&lane).copied().unwrap_or_default(),
        }
    }

    /// Apply `update` to the engine's debts and to the debts of each lane
    /// among `rows`, which sees only that lane's rows and requests.
    fn update_debts<T>(
        &mut self,
        rows: &[(&RequestId, T)],
        update: impl Fn(&Self, StarvationDebts, &[(&RequestId, T)], &LaneSelection) -> StarvationDebts,
    ) where
        T: Copy,
    {
        self.debts = update(self, self.debts, rows, &LaneSelection::all());
        let mut lanes = rows
            .iter()
            .map(|(request_id, _)| self.requests.get(*request_id).and_then(|m| m.lane))
            .collect::<Vec<_>>();
        lanes.sort_unstable();
        lanes.dedup();
        for lane in lanes {
            let lane_rows = rows
                .iter()
                .filter(|(request_id, _)| {
                    self.requests.get(*request_id).and_then(|m| m.lane) == lane
                })
                .copied()
                .collect::<Vec<_>>();
            let debts = update(
                self,
                self.debts(Some(lane)),
                &lane_rows,
                &LaneSelection::scoped(Some(lane)),
            );
            if debts == StarvationDebts::default() {
                self.lane_debts.remove(&lane);
            } else {
                self.lane_debts.insert(lane, debts);
            }
        }
    }

    /// Advance starvation debt once per successfully committed physical
    /// transaction. Scheduler polling, retry deferral, and rolled-back model
    /// work must not mutate this service clock.
    /// Keyed on the phase each committed row ran: a mixed transaction that
    /// served a prefill row is prefill service, and one with only decode rows
    /// is decode-only.
    pub(crate) fn record_committed_batch_service(
        &mut self,
        committed_rows: &[(RequestId, SequencePhase)],
    ) {
        if committed_rows.is_empty() {
            return;
        }
        let rows = committed_rows
            .iter()
            .map(|(request_id, phase)| (request_id, *phase))
            .collect::<Vec<_>>();
        self.update_debts(&rows, |scheduler, mut debts, rows, lanes| {
            let decode_transaction = rows
                .iter()
                .all(|(_, phase)| *phase == SequencePhase::Decode);
            let served_prefill = |mode: PrefillMode| {
                rows.iter().any(|(request_id, phase)| {
                    *phase == SequencePhase::Prefill
                        && scheduler
                            .requests
                            .get(*request_id)
                            .is_some_and(|metadata| metadata.cache_policy.prefill == mode)
                })
            };
            if served_prefill(PrefillMode::Full) || !scheduler.has_pending_full_prefill(lanes) {
                debts.decode_only_steps_with_waiting_full_prefill = 0;
            } else if decode_transaction {
                debts.decode_only_steps_with_waiting_full_prefill += 1;
            }
            if served_prefill(PrefillMode::Incremental)
                || !scheduler.has_pending_incremental_prefill(lanes)
            {
                debts.decode_only_steps_with_waiting_incremental_prefill = 0;
            } else if decode_transaction {
                debts.decode_only_steps_with_waiting_incremental_prefill += 1;
            }
            debts
        });
    }

    /// Rows withheld for managed capacity wait on state that running
    /// sequences hold until they finish, so only decode can free it. Clear
    /// the starvation debt of each withheld prefill's mode: the bound then
    /// returns the next transactions to decode instead of forcing the same
    /// prefill again with no decode budget, which no commit would ever
    /// resolve. Each withheld row also takes its rotation turn, so the clamped
    /// decode selection reaches the other rows rather than retrying it first.
    pub(crate) fn yield_capacity_blocked(&mut self, deferred: &[ScheduledRequest]) {
        for scheduled in deferred {
            if let Some(running) = self.running.get_mut(&scheduled.request_id) {
                if running.sequence_id == scheduled.sequence_id {
                    self.service_clock = self.service_clock.saturating_add(1);
                    running.last_service = self.service_clock;
                }
            }
            if !scheduled.is_prefill {
                continue;
            }
            let Some(metadata) = self.requests.get(&scheduled.request_id) else {
                continue;
            };
            let (mode, lane) = (metadata.cache_policy.prefill, metadata.lane);
            for debts in [Some(&mut self.debts), self.lane_debts.get_mut(&lane)]
                .into_iter()
                .flatten()
            {
                match mode {
                    PrefillMode::Full => debts.decode_only_steps_with_waiting_full_prefill = 0,
                    PrefillMode::Incremental => {
                        debts.decode_only_steps_with_waiting_incremental_prefill = 0;
                    }
                    _ => {}
                }
            }
        }
    }

    /// Advance the realtime and codec starvation debts once per committed
    /// decode transaction, keyed on the rows that committed. The core defers
    /// scheduled rows whose lane does not own the physical slot, so a row
    /// that was merely scheduled is not service.
    pub(crate) fn record_committed_decode_service(
        &mut self,
        committed: &[(&RequestId, &WorkUnit)],
        elapsed: Duration,
    ) {
        if committed.is_empty() {
            return;
        }
        let now = Instant::now();
        self.update_debts(committed, |scheduler, mut debts, rows, lanes| {
            let realtime = |work: &WorkUnit| {
                matches!(
                    work,
                    WorkUnit::RealtimePush { .. }
                        | WorkUnit::RealtimeFinish { .. }
                        | WorkUnit::RealtimePreparation { .. }
                        | WorkUnit::RealtimePromptPrefill { .. }
                        | WorkUnit::RealtimeDecodeContinuation { .. }
                        | WorkUnit::RealtimeCompletion { .. }
                )
            };
            let served_ordinary = rows.iter().any(|(_, work)| !realtime(work));
            if served_ordinary || !scheduler.ordinary_decode_ready(now, false, lanes) {
                debts.realtime_only_steps_with_ready_decode = 0;
            } else {
                debts.realtime_only_steps_with_ready_decode += 1;
            }
            let served_token_decode = rows
                .iter()
                .any(|(_, work)| matches!(work, WorkUnit::SequenceStep { .. }));
            let served_codec = rows.iter().any(|(_, work)| {
                matches!(
                    work,
                    WorkUnit::SequenceAudioDecode { .. } | WorkUnit::SequenceFinalize { .. }
                )
            });
            if served_token_decode || !scheduler.ordinary_decode_ready(now, true, lanes) {
                debts.audio_only_steps_with_ready_decode = 0;
                debts.audio_only_time_with_ready_decode = Duration::ZERO;
            } else if served_codec {
                debts.audio_only_steps_with_ready_decode += 1;
                debts.audio_only_time_with_ready_decode += elapsed;
            }
            debts
        });
    }

    /// One operation of a resumable atomic prefill (a long-form ASR chunk)
    /// committed without completing the prompt: offer the next prefill slot
    /// to another ready prompt before the job's next operation.
    pub(crate) fn yield_prefill_to_waiting(&mut self, request_id: &RequestId) {
        if let Some(running) = self.running.get_mut(request_id) {
            running.yield_prefill_to_waiting = true;
        }
    }

    /// Release an uncommitted prefill quantum so the exact request session can
    /// retry it without changing committed scheduler progress.
    pub fn release_execution_quantum_for_retry(&mut self, session: &SessionKey) -> bool {
        let Some(metadata) = self.requests.get(&session.request_id) else {
            return false;
        };
        if metadata.sequence_id != session.epoch {
            return false;
        }

        let Some(running) = self.running.get_mut(&session.request_id) else {
            return false;
        };
        if running.sequence_id != session.epoch {
            return false;
        }

        running.prefill_in_flight = false;
        running.finalize_in_flight = false;
        running.audio_decode_in_flight = false;
        running.prefill_complete = running.num_tokens_processed >= metadata.prefill_tokens();
        true
    }

    /// Release every scheduler fence held by a row that was rolled back before
    /// execution. A realtime row also clears its session's in-flight marker
    /// when it still names this exact plan; its FIFO head stays queued, so the
    /// same operation is scheduled again.
    pub(crate) fn release_unexecuted_quantum(&mut self, scheduled: &ScheduledRequest) -> bool {
        if let Some(state) = self.realtime_sessions.get_mut(&scheduled.request_id) {
            if state.sequence_id == scheduled.sequence_id
                && state
                    .in_flight
                    .is_some_and(|in_flight| in_flight.plan_id == scheduled.plan_id)
            {
                state.in_flight = None;
            }
        }
        self.release_execution_quantum_for_retry(&scheduled.session_key())
    }

    /// Remove service charged when a scheduled quantum never reached
    /// execution. The engine calls this exactly once while removing the
    /// corresponding active plan, so capacity retries cannot lose weighted
    /// fair-share merely by being selected.
    pub(crate) fn refund_unexecuted_service(
        &mut self,
        session: &SessionKey,
        scheduled_tokens: usize,
    ) -> bool {
        if self.config.policy != SchedulingPolicy::WeightedFair {
            return true;
        }
        let Some(metadata) = self.requests.get(&session.request_id) else {
            return false;
        };
        if metadata.sequence_id != session.epoch {
            return false;
        }
        let service_class = metadata.service_class();
        let service = self.class_service.entry(service_class).or_default();
        *service = service.saturating_sub(scheduled_tokens.max(1) as u64);
        if let Some(tenant) = self
            .tenant_service
            .get_mut(&(service_class, metadata.tenant_key))
        {
            tenant.units = tenant.units.saturating_sub(scheduled_tokens.max(1) as u64);
        }
        if let Some(floor) = self
            .tenant_service
            .iter()
            .filter(|(key, _)| key.0 == service_class)
            .map(|(_, value)| value.units)
            .min()
        {
            self.tenant_service_floor.insert(service_class, floor);
        }
        true
    }

    /// Shrink only a resumable prefill after workspace admission rejected an
    /// unstarted quantum. The bound survives retries and replay, but never
    /// changes the logical prompt, committed cursor, or generation budget.
    pub(crate) fn reduce_workspace_prefill_quantum(
        &mut self,
        session: &SessionKey,
        failed_tokens: usize,
    ) -> bool {
        let Some(metadata) = self.requests.get_mut(&session.request_id) else {
            return false;
        };
        if metadata.sequence_id != session.epoch
            || metadata.cache_policy.prefill != PrefillMode::Incremental
            || failed_tokens <= 1
        {
            return false;
        }
        let reduced = (failed_tokens / 2).max(1);
        if metadata
            .workspace_prefill_token_cap
            .is_some_and(|current| current <= reduced)
        {
            return false;
        }
        metadata.workspace_prefill_token_cap = Some(reduced);
        true
    }

    /// DS9.1: the managed prefix depth this request is executing with.
    /// `None` when no prefix was probed, the probe was lost before prepare,
    /// or the request is no longer tracked — callers must treat absence as
    /// "no cached-prefix measurement", never as a zero measurement.
    /// Shared prefix pages may only be attached to a request whose loaded
    /// adapter resumes prefill above a non-zero cursor; a full-prefill request
    /// recomputes its whole prompt from position 0.
    pub(crate) fn admits_prefix_attach(&self, request_id: &RequestId) -> bool {
        self.requests
            .get(request_id)
            .is_some_and(|metadata| metadata.cache_policy.prefill == PrefillMode::Incremental)
    }

    pub(crate) fn managed_prefix_cursor(&self, request_id: &RequestId) -> Option<u32> {
        self.requests
            .get(request_id)
            .and_then(|metadata| metadata.managed_prefix_cursor)
    }

    /// DS1.5: a probed managed prefix cursor could not be honored (pages or
    /// the tensor snapshot were evicted between admission and prepare).
    /// Clear the cursor and reset prefill progress so the request replans as
    /// a conventional zero-start prefill.
    pub(crate) fn reset_managed_prefix_cursor(&mut self, request_id: &RequestId) -> bool {
        let Some(metadata) = self.requests.get_mut(request_id) else {
            return false;
        };
        if metadata.managed_prefix_cursor.is_none() {
            return false;
        }
        metadata.managed_prefix_cursor = None;
        metadata.managed_prefix_cursor_losses =
            metadata.managed_prefix_cursor_losses.saturating_add(1);
        if let Some(running) = self.running.get_mut(request_id) {
            running.num_tokens_processed = 0;
            running.prefill_complete = false;
            running.prefill_in_flight = false;
        }
        true
    }

    /// SCH-F7: replace a not-yet-started resumable prefill's cursor with the
    /// probe's answer for its exact session. A capacity replay keeps its
    /// zero start (the executor restarts a suspended replay only at context
    /// 0), and a request that lost too many cursors stops probing.
    fn reprobe_managed_prefix_cursor(
        &mut self,
        request_id: &RequestId,
        probe: &mut ManagedPrefixProbe<'_>,
    ) -> Option<u32> {
        let metadata = self.requests.get_mut(request_id)?;
        if metadata.replay_prompt_tokens.is_none()
            && metadata.managed_prefix_cursor_losses < MAX_MANAGED_PREFIX_CURSOR_LOSSES
        {
            let session = SessionKey::new(request_id.clone(), metadata.sequence_id);
            metadata.managed_prefix_cursor = probe(&session);
        }
        metadata.managed_prefix_cursor
    }

    /// Defer the next execution quantum for an exact session. This clears an
    /// uncommitted prefill marker without changing committed progress.
    pub(crate) fn defer_execution_retry(
        &mut self,
        session: &SessionKey,
        not_before: Instant,
    ) -> bool {
        let Some(metadata) = self.requests.get_mut(&session.request_id) else {
            return false;
        };
        if metadata.sequence_id != session.epoch {
            return false;
        }
        let Some(running) = self.running.get_mut(&session.request_id) else {
            return false;
        };
        if running.sequence_id != session.epoch {
            return false;
        }
        running.prefill_in_flight = false;
        metadata.retry_not_before = Some(not_before);
        true
    }

    fn capacity_waiting(&self, metadata: &RequestMetadata) -> bool {
        metadata.capacity_blocked_on.as_ref().is_some_and(|owner| {
            self.requests
                .get(&owner.request_id)
                .is_some_and(|m| m.sequence_id == owner.epoch)
        })
    }

    /// Suspend a published sequence without changing generation/output counters.
    pub(crate) fn suspend_for_replay(
        &mut self,
        session: &SessionKey,
        replay_tokens: usize,
        survivor: SessionKey,
    ) -> bool {
        let Some(metadata) = self.requests.get_mut(&session.request_id) else {
            return false;
        };
        let Some(running) = self.running.get_mut(&session.request_id) else {
            return false;
        };
        if metadata.sequence_id != session.epoch || running.sequence_id != session.epoch {
            return false;
        }
        metadata.replay_prompt_tokens = Some(replay_tokens.max(metadata.total_prompt_tokens));
        // A replay rebuilds from a fresh context-0 reservation; a probed
        // cursor must not survive into the replayed spans.
        metadata.managed_prefix_cursor = None;
        metadata.capacity_blocked_on = Some(survivor);
        metadata.capacity_replays = metadata.capacity_replays.saturating_add(1);
        running.num_tokens_processed = 0;
        running.prefill_complete = false;
        running.prefill_in_flight = false;
        running.finalize_pending = false;
        running.audio_decode_pending = None;
        running.finalize_in_flight = false;
        running.audio_decode_in_flight = false;
        running.paused = true;
        true
    }

    /// The rank capacity is kept by: workload class weight, then priority.
    /// A live request therefore outranks batch work of any age.
    fn capacity_rank(metadata: &RequestMetadata) -> (u64, Priority) {
        (
            Self::workload_weight(metadata.workload_class),
            metadata.priority,
        )
    }

    /// A single class/priority/age order governs both survivor and victim
    /// selection, so a younger request of a heavier class or higher priority
    /// cannot deadlock behind a protected owner.
    pub(crate) fn capacity_survivor(
        &self,
        candidates: impl IntoIterator<Item = SessionKey>,
    ) -> Option<SessionKey> {
        candidates
            .into_iter()
            .filter(|candidate| {
                self.requests
                    .get(&candidate.request_id)
                    .is_some_and(|metadata| metadata.sequence_id == candidate.epoch)
            })
            .max_by_key(|candidate| {
                (
                    Self::capacity_rank(&self.requests[&candidate.request_id]),
                    std::cmp::Reverse(candidate.epoch),
                )
            })
    }

    /// Whether the loaded family of `request_id` rebuilds a released session
    /// by replaying its tokens.
    pub(crate) fn replays_tokens(&self, request_id: &RequestId) -> bool {
        self.requests
            .get(request_id)
            .is_some_and(|metadata| metadata.cache_policy.token_replay)
    }

    /// Whether `session` has been replayed for capacity as often as one
    /// request may be.
    pub(crate) fn capacity_replays_exhausted(&self, session: &SessionKey) -> bool {
        self.requests
            .get(&session.request_id)
            .is_some_and(|metadata| {
                metadata.sequence_id == session.epoch
                    && metadata.capacity_replays >= MAX_CAPACITY_REPLAYS
            })
    }

    /// The candidate of the lightest workload class, then lowest priority,
    /// then youngest, below the survivor in the same class/priority/age
    /// order; the older request of equal class and priority is protected. Victims remain suspended until that exact survivor leaves,
    /// and a request replayed `MAX_CAPACITY_REPLAYS` times is not chosen
    /// again, avoiding repeated eviction/replay oscillation.
    pub(crate) fn published_capacity_victim(
        &self,
        candidates: impl IntoIterator<Item = SessionKey>,
        survivor: &SessionKey,
    ) -> Option<SessionKey> {
        let owner = self.requests.get(&survivor.request_id)?;
        candidates
            .into_iter()
            .filter(|candidate| {
                let Some(meta) = self.requests.get(&candidate.request_id) else {
                    return false;
                };
                let Some(running) = self.running.get(&candidate.request_id) else {
                    return false;
                };
                candidate.epoch == meta.sequence_id
                    && candidate.epoch == running.sequence_id
                    && running.prefill_complete
                    && !running.finalize_in_flight
                    && !running.audio_decode_in_flight
                    && !self.capacity_waiting(meta)
                    && meta.capacity_replays < MAX_CAPACITY_REPLAYS
                    && (Self::capacity_rank(meta) < Self::capacity_rank(owner)
                        || Self::capacity_rank(meta) == Self::capacity_rank(owner)
                            && meta.sequence_id > owner.sequence_id)
            })
            .max_by_key(|candidate| {
                (
                    std::cmp::Reverse(Self::capacity_rank(&self.requests[&candidate.request_id])),
                    candidate.epoch,
                )
            })
    }

    /// Restart an exact running request incarnation from prefill after an
    /// executor reports that its session must be recomputed.
    pub fn restart_request_for_recompute(&mut self, session: &SessionKey) -> bool {
        let Some(metadata) = self.requests.get(&session.request_id) else {
            return false;
        };
        if metadata.sequence_id != session.epoch {
            return false;
        }

        // A capacity replay preserves already published output. If its state
        // is lost, fail the request rather than restarting and duplicating it.
        if metadata.replay_prompt_tokens.is_some() {
            return false;
        }

        let Some(running) = self.running.get_mut(&session.request_id) else {
            return false;
        };
        if running.sequence_id != session.epoch {
            return false;
        }
        // A restart rebuilds its first generation span from zero (a semantic
        // restart requires an exact context-0 physical cache); drop any
        // probed prefix cursor.
        self.requests
            .get_mut(&session.request_id)
            .expect("request existed above")
            .managed_prefix_cursor = None;

        running.num_tokens_processed = 0;
        running.incremental_prefill_quanta_committed = 0;
        running.num_tokens_generated = 0;
        running.prefill_complete = false;
        running.prefill_in_flight = false;
        running.finalize_pending = false;
        running.audio_decode_pending = None;
        running.finalize_in_flight = false;
        running.audio_decode_in_flight = false;
        running.first_token_emitted = false;
        running.paused = true;
        true
    }

    /// Select the cheapest lower-priority capacity owner that can be replayed
    /// without changing client-visible output. Once a token has been emitted,
    /// generated-token history would be required for lossless recomputation;
    /// those sessions therefore remain protected.
    pub(crate) fn capacity_preemption_candidate(
        &self,
        candidates: impl IntoIterator<Item = SessionKey>,
        blocked_priority: Priority,
    ) -> Option<SessionKey> {
        if !self.config.enable_preemption {
            return None;
        }
        candidates
            .into_iter()
            .filter_map(|session| {
                let metadata = self.requests.get(&session.request_id)?;
                let running = self.running.get(&session.request_id)?;
                (metadata.sequence_id == session.epoch
                    && running.sequence_id == session.epoch
                    && metadata.priority < blocked_priority
                    && metadata.cache_policy.recompute_safe
                    && metadata.cache_policy.cache_release_safe
                    && !running.first_token_emitted)
                    .then_some((metadata.priority, running.num_tokens_processed, session))
            })
            .min_by(|left, right| {
                left.0
                    .cmp(&right.0)
                    .then_with(|| left.1.cmp(&right.1))
                    .then_with(|| left.2.request_id.cmp(&right.2.request_id))
            })
            .map(|(_, _, session)| session)
    }

    /// Mark a request as finished and remove it.
    pub fn finish_request(&mut self, request_id: &RequestId) {
        self.remove_from_waiting(request_id);
        self.running.remove(request_id);
        self.requests.remove(request_id);
        self.refresh_tenant_service();
        self.realtime_sessions.remove(request_id);
    }

    /// Move an exact active session into terminal quarantine. The request ID
    /// remains fenced until capability-authoritative cleanup is confirmed and
    /// its terminal event has been delivered.
    pub(crate) fn begin_terminal_release(
        &mut self,
        session: &SessionKey,
        cause: TerminalReleaseCause,
    ) -> BeginTerminalRelease {
        if let Some(pending) = self.pending_releases.get(&session.request_id) {
            return if pending.session == *session {
                BeginTerminalRelease::AlreadyPending {
                    confirmation_required: pending.confirmation_required,
                }
            } else {
                BeginTerminalRelease::StaleOrMissing
            };
        }

        let Some(metadata) = self.requests.get(&session.request_id).cloned() else {
            return BeginTerminalRelease::StaleOrMissing;
        };
        if metadata.sequence_id != session.epoch {
            return BeginTerminalRelease::StaleOrMissing;
        }

        self.remove_from_waiting(&session.request_id);
        let running = self.running.remove(&session.request_id);
        if running
            .as_ref()
            .is_some_and(|running| running.sequence_id != session.epoch)
        {
            if let Some(running) = running {
                self.running.insert(session.request_id.clone(), running);
            }
            return BeginTerminalRelease::StaleOrMissing;
        }
        self.requests.remove(&session.request_id);
        self.refresh_tenant_service();
        self.realtime_sessions.remove(&session.request_id);

        let confirmation_required =
            running.is_some() && metadata.cache_policy.mode != Some(CacheMode::None);
        self.pending_releases.insert(
            session.request_id.clone(),
            PendingRelease {
                session: session.clone(),
                cause,
                confirmation_required,
                cleanup_confirmed: false,
                terminal_delivered: false,
                cleanup_attempts: 0,
                retry_at: Instant::now(),
            },
        );
        BeginTerminalRelease::Started {
            confirmation_required,
        }
    }

    /// Confirm capability-authoritative cleanup for an exact terminal session.
    pub(crate) fn confirm_session_release(&mut self, session: &SessionKey) -> bool {
        let remove = {
            let Some(pending) = self.pending_releases.get_mut(&session.request_id) else {
                return false;
            };
            if pending.session != *session {
                return false;
            }
            if !pending.cleanup_confirmed {
                pending.cleanup_confirmed = true;
                debug!(
                    request_id = %session.request_id,
                    session_epoch = session.epoch,
                    cause = ?pending.cause,
                    "Confirmed exact-session terminal cache release"
                );
            }
            pending.terminal_delivered
        };
        if remove {
            self.pending_releases.remove(&session.request_id);
        }
        true
    }

    pub(crate) fn mark_terminal_delivered(&mut self, session: &SessionKey) -> bool {
        let remove = {
            let Some(pending) = self.pending_releases.get_mut(&session.request_id) else {
                return false;
            };
            if pending.session != *session {
                return false;
            }
            pending.terminal_delivered = true;
            pending.cleanup_confirmed
        };
        if remove {
            self.pending_releases.remove(&session.request_id);
        }
        true
    }

    pub(crate) fn pending_release_confirmation_required(
        &self,
        session: &SessionKey,
    ) -> Option<bool> {
        self.pending_releases
            .get(&session.request_id)
            .filter(|pending| pending.session == *session)
            .map(|pending| pending.confirmation_required)
    }

    pub(crate) fn due_cleanup_sessions(&self, now: Instant, limit: usize) -> Vec<SessionKey> {
        let mut pending: Vec<_> = self
            .pending_releases
            .values()
            .filter(|pending| {
                pending.confirmation_required
                    && !pending.cleanup_confirmed
                    && pending.retry_at <= now
            })
            .collect();
        pending.sort_by_key(|pending| (pending.retry_at, pending.session.epoch));
        pending
            .into_iter()
            .take(limit)
            .map(|pending| pending.session.clone())
            .collect()
    }

    pub(crate) fn record_cleanup_retry(
        &mut self,
        session: &SessionKey,
        retry_at: Instant,
    ) -> Option<u32> {
        let pending = self.pending_releases.get_mut(&session.request_id)?;
        if pending.session != *session || pending.cleanup_confirmed {
            return None;
        }
        pending.cleanup_attempts = pending.cleanup_attempts.saturating_add(1);
        pending.retry_at = retry_at;
        Some(pending.cleanup_attempts)
    }

    pub(crate) fn pending_cleanup_attempts(&self, session: &SessionKey) -> Option<u32> {
        self.pending_releases
            .get(&session.request_id)
            .filter(|pending| pending.session == *session)
            .map(|pending| pending.cleanup_attempts)
    }

    pub(crate) fn has_due_cleanup(&self, now: Instant) -> bool {
        self.pending_releases.values().any(|pending| {
            pending.confirmation_required && !pending.cleanup_confirmed && pending.retry_at <= now
        })
    }

    /// The earliest future instant at which work becomes due without any
    /// other event: a deferred row's retry time, a hard deadline, a
    /// cleanup retry, or the end of the live-demand hold on a lane whose
    /// reserve is holding a request back. An idle step driver sleeps no longer than this, so a
    /// deferred row runs at its retry time rather than after the idle
    /// backoff (SCH-F11).
    pub(crate) fn next_wakeup(&self, now: Instant) -> Option<Instant> {
        let rows = self
            .requests
            .values()
            .flat_map(|metadata| [metadata.retry_not_before, metadata.hard_deadline])
            .flatten();
        let cleanups = self
            .pending_releases
            .values()
            .filter(|pending| pending.confirmation_required && !pending.cleanup_confirmed)
            .map(|pending| pending.retry_at);
        let reserve_holds = self
            .waiting_members
            .iter()
            .filter_map(|request_id| self.requests.get(request_id))
            .filter(|metadata| metadata.reserve_deferred)
            .filter_map(|metadata| self.live_demand.held_until(metadata.lane, now));
        rows.chain(cleanups)
            .chain(reserve_holds)
            .filter(|at| *at > now)
            .min()
    }

    pub(crate) fn force_release_all_after_executor_shutdown(&mut self) {
        self.pending_releases.clear();
    }

    /// Compatibility helper retained for scheduler-level tests. Core runtime
    /// paths use the generalized exact-session release protocol above.
    pub fn confirm_expired_session_cleanup(&mut self, session: &SessionKey) -> bool {
        let confirmed = self.confirm_session_release(session);
        if confirmed {
            self.mark_terminal_delivered(session);
        }
        confirmed
    }

    /// Compatibility helper retained for existing deadline tests.
    #[cfg(test)]
    pub(crate) fn pending_expired_cleanup_sessions(&self) -> Vec<SessionKey> {
        let mut sessions: Vec<_> = self
            .pending_releases
            .values()
            .filter(|pending| !pending.cleanup_confirmed)
            .map(|pending| pending.session.clone())
            .collect();
        sessions.sort_by_key(|session| session.epoch);
        sessions
    }

    /// Abort a request.
    pub fn abort_request(&mut self, request_id: &RequestId) -> bool {
        self.remove_from_waiting(request_id);

        // Remove from running
        if self.running.remove(request_id).is_some() {
            self.requests.remove(request_id);
            self.refresh_tenant_service();
            return true;
        }

        self.requests.remove(request_id);
        self.refresh_tenant_service();
        false
    }

    /// Check if a request exists in the scheduler.
    pub fn has_request(&self, request_id: &RequestId) -> bool {
        self.requests.contains_key(request_id)
    }

    /// Get request status.
    pub fn get_status(&self, request_id: &RequestId) -> Option<RequestStatus> {
        if self.running.contains_key(request_id) {
            Some(RequestStatus::Running)
        } else if self.requests.contains_key(request_id) {
            Some(RequestStatus::Waiting)
        } else {
            None
        }
    }

    /// Get number of waiting requests.
    pub fn waiting_count(&self) -> usize {
        self.waiting_members.len()
    }

    /// Get number of running requests.
    pub fn running_count(&self) -> usize {
        self.running.len()
    }

    /// Check if there's pending work.
    pub fn has_pending_work(&self) -> bool {
        self.waiting_count() > 0
            || self
                .running
                .keys()
                .any(|request_id| !self.realtime_sessions.contains_key(request_id))
            || self
                .realtime_sessions
                .values()
                .any(|state| state.in_flight.is_some() || !state.pending.is_empty())
    }

    /// Lanes that hold the work [`Self::has_pending_work`] counts.
    pub(crate) fn lanes_with_work(&self) -> Vec<ExecutionLane> {
        let mut lanes = self
            .waiting_members
            .iter()
            .chain(self.running.keys().filter(|request_id| {
                self.realtime_sessions
                    .get(*request_id)
                    .is_none_or(|state| state.in_flight.is_some() || !state.pending.is_empty())
            }))
            .filter_map(|request_id| self.requests.get(request_id).map(|metadata| metadata.lane))
            .collect::<Vec<_>>();
        lanes.sort_unstable();
        lanes.dedup();
        lanes
    }

    /// Get running request info.
    pub fn get_running_info(&self, request_id: &RequestId) -> Option<(usize, usize)> {
        self.running
            .get(request_id)
            .map(|r| (r.num_tokens_processed, r.num_tokens_generated))
    }

    /// Get sequence ID for a request.
    pub fn get_sequence_id(&self, request_id: &RequestId) -> Option<SequenceId> {
        self.requests.get(request_id).map(|m| m.sequence_id)
    }

    /// Adaptive scheduler telemetry.
    pub fn telemetry(&self) -> SchedulerTelemetry {
        self.telemetry.clone()
    }

    #[cfg(test)]
    pub(crate) fn set_hard_deadline_for_test(
        &mut self,
        request_id: &RequestId,
        deadline: Instant,
    ) -> bool {
        let Some(metadata) = self.requests.get_mut(request_id) else {
            return false;
        };
        metadata.hard_deadline = Some(deadline);
        true
    }

    // Helper methods

    fn select_next_waiting_request(&self) -> Option<RequestId> {
        if self.waiting_members.is_empty() {
            return None;
        }
        if self.config.policy == SchedulingPolicy::WeightedFair {
            return self.select_weighted_waiting_request();
        }
        if !self.config.enable_adaptive_batching {
            return match self.config.policy {
                SchedulingPolicy::FCFS => self.waiting_fcfs.front().cloned(),
                SchedulingPolicy::Priority => {
                    self.waiting_priority.peek().map(|r| r.request_id.clone())
                }
                SchedulingPolicy::WeightedFair => unreachable!("weighted policy handled above"),
            };
        }

        self.waiting_members.iter().cloned().max_by(|a, b| {
            let score_a = self.adaptive_waiting_score(a);
            let score_b = self.adaptive_waiting_score(b);
            score_a.total_cmp(&score_b).then_with(|| {
                let sequence_a = self
                    .requests
                    .get(a)
                    .map(|m| m.sequence_id)
                    .unwrap_or(u64::MAX);
                let sequence_b = self
                    .requests
                    .get(b)
                    .map(|m| m.sequence_id)
                    .unwrap_or(u64::MAX);
                sequence_b.cmp(&sequence_a)
            })
        })
    }

    fn take_next_waiting_request(&mut self) -> Option<RequestId> {
        if self.waiting_members.is_empty() {
            return None;
        }

        if self.config.policy == SchedulingPolicy::WeightedFair {
            let next = self.select_weighted_waiting_request()?;
            self.remove_from_waiting(&next);
            return Some(next);
        }

        if self.config.enable_adaptive_batching {
            let next = self.select_next_waiting_request()?;
            self.remove_from_waiting(&next);
            return Some(next);
        }

        match self.config.policy {
            SchedulingPolicy::FCFS => {
                while let Some(candidate) = self.waiting_fcfs.pop_front() {
                    if self.waiting_members.remove(&candidate) {
                        return Some(candidate);
                    }
                }
                None
            }
            SchedulingPolicy::Priority => {
                while let Some(candidate) = self.waiting_priority.pop() {
                    if self.waiting_members.remove(&candidate.request_id) {
                        return Some(candidate.request_id);
                    }
                }
                None
            }
            SchedulingPolicy::WeightedFair => unreachable!("weighted policy handled above"),
        }
    }

    fn remove_from_waiting(&mut self, request_id: &RequestId) {
        self.waiting_members.remove(request_id);
        self.waiting_fcfs
            .retain(|candidate| candidate != request_id);
        self.waiting_priority
            .retain(|candidate| &candidate.request_id != request_id);
    }

    fn enqueue_waiting_request(&mut self, request_id: RequestId) {
        let Some(metadata) = self.requests.get(&request_id) else {
            return;
        };
        if !self.waiting_members.insert(request_id.clone()) {
            return;
        }
        match self.config.policy {
            SchedulingPolicy::FCFS => self.waiting_fcfs.push_back(request_id),
            SchedulingPolicy::Priority => self.waiting_priority.push(PriorityRequest {
                request_id,
                priority: metadata.priority,
                workload_class: metadata.workload_class,
                arrival_time: metadata.arrival_time,
            }),
            SchedulingPolicy::WeightedFair => self.waiting_fcfs.push_back(request_id),
        }
    }

    /// Return a request taken off the waiting queue to its head.
    fn requeue_waiting_front(&mut self, request_id: RequestId) {
        if self.config.policy == SchedulingPolicy::Priority {
            // The heap orders by priority and arrival, not by insertion.
            return self.enqueue_waiting_request(request_id);
        }
        if self.requests.contains_key(&request_id)
            && self.waiting_members.insert(request_id.clone())
        {
            self.waiting_fcfs.push_front(request_id);
        }
    }

    fn select_weighted_waiting_request(&self) -> Option<RequestId> {
        let selected_class = self
            .waiting_members
            .iter()
            .filter_map(|id| self.requests.get(id).map(RequestMetadata::service_class))
            .min_by(|a, b| self.compare_class_service(*a, *b))?;

        let candidates = self.waiting_members.iter().filter(|id| {
            self.requests
                .get(*id)
                .is_some_and(|metadata| metadata.service_class() == selected_class)
        });
        match self.config.policy {
            SchedulingPolicy::WeightedFair | SchedulingPolicy::Priority => {
                candidates.cloned().max_by(|a, b| {
                    let metadata_a = self.requests.get(a);
                    let metadata_b = self.requests.get(b);
                    self.compare_tenant_service_with(&self.tenant_service, a, b)
                        .reverse()
                        .then_with(|| {
                            metadata_a
                                .map(|m| m.priority)
                                .cmp(&metadata_b.map(|m| m.priority))
                        })
                        .then_with(|| {
                            metadata_b
                                .map(|m| m.deadline_at)
                                .cmp(&metadata_a.map(|m| m.deadline_at))
                        })
                        .then_with(|| self.compare_arrival_for_max(a, b))
                })
            }
            SchedulingPolicy::FCFS => candidates.cloned().min_by_key(|id| {
                self.requests
                    .get(id)
                    .map(|m| m.sequence_id)
                    .unwrap_or(u64::MAX)
            }),
        }
    }

    fn compare_arrival_for_max(&self, a: &RequestId, b: &RequestId) -> Ordering {
        let sequence_a = self
            .requests
            .get(a)
            .map(|metadata| metadata.sequence_id)
            .unwrap_or(u64::MAX);
        let sequence_b = self
            .requests
            .get(b)
            .map(|metadata| metadata.sequence_id)
            .unwrap_or(u64::MAX);
        sequence_b.cmp(&sequence_a)
    }

    fn compare_class_service(&self, a: WorkloadClass, b: WorkloadClass) -> Ordering {
        Self::compare_class_service_with(&self.class_service, a, b)
    }

    fn compare_class_service_with(
        service: &HashMap<WorkloadClass, u64>,
        a: WorkloadClass,
        b: WorkloadClass,
    ) -> Ordering {
        let service_a = service.get(&a).copied().unwrap_or_default();
        let service_b = service.get(&b).copied().unwrap_or_default();
        let weighted_a = service_a.saturating_mul(Self::workload_weight(b));
        let weighted_b = service_b.saturating_mul(Self::workload_weight(a));
        weighted_a
            .cmp(&weighted_b)
            .then_with(|| Self::workload_order(a).cmp(&Self::workload_order(b)))
    }

    fn class_virtual_time(&self, workload_class: WorkloadClass) -> u64 {
        self.class_service
            .get(&workload_class)
            .copied()
            .unwrap_or_default()
            .saturating_mul(CLASS_VIRTUAL_TIME_UNITS / Self::workload_weight(workload_class))
    }

    /// Start-time fair queuing across workload classes. Class service only
    /// grows, so a class returning from idle would otherwise win every
    /// comparison until its total caught up with long-served classes. A class
    /// that becomes active instead starts at the weighted virtual time the
    /// active classes have already reached. An idle realtime session holds no
    /// work and does not keep its class active. The floor is read before this
    /// step charges any service, so refunding unexecuted quanta returns a
    /// class to a total that is still at or above it.
    fn refresh_class_service(&mut self) {
        if self.config.policy != SchedulingPolicy::WeightedFair {
            return;
        }
        let active = self
            .requests
            .iter()
            .filter(|(request_id, _)| {
                self.realtime_sessions
                    .get(*request_id)
                    .is_none_or(|state| state.in_flight.is_some() || !state.pending.is_empty())
            })
            .map(|(_, metadata)| metadata.service_class())
            .collect::<HashSet<_>>();
        for workload_class in &active {
            if !self.active_service_classes.contains(workload_class) {
                let floor = self.class_virtual_floor
                    / (CLASS_VIRTUAL_TIME_UNITS / Self::workload_weight(*workload_class));
                let service = self.class_service.entry(*workload_class).or_default();
                *service = (*service).max(floor);
            }
        }
        if let Some(reached) = active
            .iter()
            .map(|workload_class| self.class_virtual_time(*workload_class))
            .min()
        {
            self.class_virtual_floor = self.class_virtual_floor.max(reached);
        }
        self.active_service_classes = active;
    }

    fn workload_weight(workload_class: WorkloadClass) -> u64 {
        workload_class.service_weight()
    }

    fn workload_order(workload_class: WorkloadClass) -> u8 {
        match workload_class {
            WorkloadClass::Realtime => 0,
            WorkloadClass::Interactive => 1,
            WorkloadClass::Streaming => 2,
            WorkloadClass::Online => 3,
            WorkloadClass::Batch => 4,
            WorkloadClass::Background => 5,
        }
    }

    /// Logical work units are a deterministic fairness proxy, not GPU time.
    pub(crate) fn service_units_for_work(tokens: usize, work: &WorkUnit) -> usize {
        match work {
            WorkUnit::SequenceAudioDecode { max_frames } => (*max_frames).max(1),
            _ => tokens.max(1),
        }
    }

    fn refresh_tenant_service(&mut self) {
        let live = self
            .requests
            .values()
            .map(|metadata| (metadata.service_class(), metadata.tenant_key))
            .collect::<HashSet<_>>();
        self.tenant_service.retain(|key, _| live.contains(key));
        for key in live {
            self.tenant_service.entry(key).or_insert(TenantService {
                units: self.tenant_service_floor.get(&key.0).copied().unwrap_or(0),
                last_selected: self.next_plan_id,
            });
        }
    }

    fn compare_tenant_service_with(
        &self,
        service: &HashMap<TenantServiceKey, TenantService>,
        a: &RequestId,
        b: &RequestId,
    ) -> Ordering {
        if self.config.policy != SchedulingPolicy::WeightedFair {
            return Ordering::Equal;
        }
        let (Some(a), Some(b)) = (self.requests.get(a), self.requests.get(b)) else {
            return Ordering::Equal;
        };
        let key_a = (a.service_class(), a.tenant_key);
        let key_b = (b.service_class(), b.tenant_key);
        if key_a == key_b {
            return Ordering::Equal;
        }
        if key_a.0 != key_b.0 {
            return self.compare_class_service(key_a.0, key_b.0);
        }
        self.compare_tenant_entries(
            service.get(&key_a).copied().unwrap_or_default(),
            service.get(&key_b).copied().unwrap_or_default(),
        )
    }

    /// Order two tenants of one workload class: a tenant unselected for
    /// eight plans first (oldest first), then the least served.
    fn compare_tenant_entries(&self, a: TenantService, b: TenantService) -> Ordering {
        let aged_a = self.next_plan_id.saturating_sub(a.last_selected) >= 8;
        let aged_b = self.next_plan_id.saturating_sub(b.last_selected) >= 8;
        aged_b
            .cmp(&aged_a)
            .then_with(|| {
                if aged_a && aged_b {
                    a.last_selected.cmp(&b.last_selected)
                } else {
                    a.units.cmp(&b.units)
                }
            })
            .then_with(|| a.units.cmp(&b.units))
    }

    fn record_scheduled_service(&mut self, request_id: &RequestId, units: usize) {
        if self.config.policy != SchedulingPolicy::WeightedFair {
            return;
        }
        let Some(metadata) = self.requests.get(request_id) else {
            return;
        };
        let key = (metadata.service_class(), metadata.tenant_key);
        self.record_class_service(key.0, units);
        let entry = self.tenant_service.entry(key).or_insert(TenantService {
            units: self.tenant_service_floor.get(&key.0).copied().unwrap_or(0),
            last_selected: self.next_plan_id,
        });
        entry.units = entry.units.saturating_add(units.max(1) as u64);
        entry.last_selected = self.next_plan_id;
        if let Some(floor) = self
            .tenant_service
            .iter()
            .filter(|(candidate, _)| candidate.0 == key.0)
            .map(|(_, value)| value.units)
            .min()
        {
            let existing = self.tenant_service_floor.entry(key.0).or_default();
            *existing = (*existing).max(floor);
        }
    }

    fn record_class_service(&mut self, workload_class: WorkloadClass, tokens: usize) {
        if self.config.policy != SchedulingPolicy::WeightedFair {
            return;
        }
        let service = self.class_service.entry(workload_class).or_default();
        *service = service.saturating_add(tokens.max(1) as u64);
    }

    fn expire_deadlines(&mut self) -> Vec<ExpiredRequest> {
        let now = Instant::now();
        let mut expired: Vec<_> = self
            .requests
            .values()
            .filter(|metadata| {
                metadata
                    .hard_deadline
                    .is_some_and(|deadline| deadline <= now)
            })
            .map(|metadata| ExpiredRequest {
                request_id: metadata.request_id.clone(),
                sequence_id: metadata.sequence_id,
            })
            .collect();
        expired.sort_by_key(|request| request.sequence_id);
        for request in &expired {
            self.begin_terminal_release(&request.session_key(), TerminalReleaseCause::TimedOut);
        }
        expired
    }

    fn deadline_for_request(&self, priority: Priority, workload_class: WorkloadClass) -> Duration {
        let ms = match priority {
            Priority::Critical => self.config.critical_sla_ms.max(1),
            Priority::High => self.config.high_sla_ms.max(1),
            Priority::Normal => self.config.normal_sla_ms.max(1),
            Priority::Low => self.config.low_sla_ms.max(1),
        };
        let scaled = ((ms as f64) * workload_class.deadline_scale()).round() as u64;
        Duration::from_millis(scaled.max(1))
    }

    fn request_overdue_ms(&self, metadata: &RequestMetadata) -> f64 {
        if !self.config.enable_deadline_scheduling {
            return 0.0;
        }
        let now = Instant::now();
        if now <= metadata.deadline_at {
            0.0
        } else {
            (now - metadata.deadline_at).as_secs_f64() * 1000.0
        }
    }

    fn decode_token_quanta(
        &self,
        remaining_decode_budget: usize,
        remaining_request_tokens: usize,
        has_waiting_work: bool,
        overdue_ms: f64,
        workload_class: WorkloadClass,
        preferred_decode_tokens: usize,
        continuous_decode: bool,
        sustained_decode_quantum: bool,
        speculative_decode_batch: bool,
    ) -> usize {
        let base = remaining_decode_budget.min(remaining_request_tokens).max(1);
        let preferred_decode_tokens = preferred_decode_tokens.max(1);
        if continuous_decode {
            if preferred_decode_tokens > 1 {
                // DS9.4: MTP-eligible rows keep their speculative quanta in
                // continuous batches only when the loaded model opted in; the
                // fairness gates still collapse them to one token while work
                // is waiting or the row is overdue. Without the opt-in the
                // quanta remain exact-solo.
                let fairness_clear =
                    !has_waiting_work && (overdue_ms <= 0.0 || sustained_decode_quantum);
                let exact_solo = self.running.len() == 1
                    && self
                        .running
                        .values()
                        .filter(|request| request.prefill_complete)
                        .count()
                        == 1;
                if fairness_clear && (speculative_decode_batch || exact_solo) {
                    return preferred_decode_tokens.min(base).max(1);
                }
                return 1.min(base);
            }
            return 1.min(base);
        }
        if !self.config.enable_decode_quanta && preferred_decode_tokens == 1 {
            return 1.min(base);
        }
        if workload_class.prefers_single_token_decode() {
            return 1.min(base);
        }
        let active_decode_requests = self.running.values().filter(|r| r.prefill_complete).count();
        if has_waiting_work || (overdue_ms > 0.0 && !sustained_decode_quantum) {
            return 1.min(base);
        }
        if active_decode_requests > 1 {
            return 1.min(base);
        }

        let mut max_quanta = if preferred_decode_tokens > 1 {
            preferred_decode_tokens
        } else {
            self.config.max_decode_tokens_per_request.max(1)
        }
        .min(base);

        if self.config.enable_power_adaptive && self.config.power_save_mode {
            max_quanta = max_quanta.min(2);
        }
        if self.running.len() > 2 {
            max_quanta = max_quanta.min(2);
        }

        max_quanta.max(1)
    }

    fn adaptive_waiting_score(&self, request_id: &RequestId) -> f64 {
        let Some(metadata) = self.requests.get(request_id) else {
            return 0.0;
        };
        let base_priority = metadata.priority as i32 as f64;
        let age_ms = metadata.arrival_time.elapsed().as_millis() as f64;
        let age_boost = age_ms / self.config.priority_aging_ms.max(1) as f64;
        let overdue_ms = self.request_overdue_ms(metadata);
        let overdue_boost = if overdue_ms > 0.0 {
            2.0 + (overdue_ms / self.config.priority_aging_ms.max(1) as f64)
        } else {
            0.0
        };
        let prompt_bonus = 1.0
            / (1.0
                + (metadata.total_prompt_tokens as f64
                    / self.config.chunked_prefill_threshold.max(1) as f64));
        base_priority
            + metadata.workload_class.adaptive_score_boost()
            + age_boost
            + overdue_boost
            + (prompt_bonus * 0.2)
    }

    fn has_latency_sensitive_waiting(&self, lanes: &LaneSelection) -> bool {
        self.waiting_members.iter().any(|request_id| {
            self.lane_admits(lanes, request_id)
                && self
                    .requests
                    .get(request_id)
                    .map(|metadata| metadata.workload_class.is_latency_sensitive())
                    .unwrap_or(false)
        })
    }

    fn has_throughput_or_background_waiting(&self, lanes: &LaneSelection) -> bool {
        self.waiting_members.iter().any(|request_id| {
            self.lane_admits(lanes, request_id)
                && self
                    .requests
                    .get(request_id)
                    .map(|metadata| {
                        matches!(
                            metadata.workload_class,
                            WorkloadClass::Batch | WorkloadClass::Background
                        )
                    })
                    .unwrap_or(false)
        })
    }

    fn has_eligible_full_prefill(&self, now: Instant, lanes: &LaneSelection) -> bool {
        let running_full = self.running.iter().any(|(request_id, running)| {
            !running.prefill_complete
                && !running.prefill_in_flight
                && self.lane_admits(lanes, request_id)
                && self.requests.get(request_id).is_some_and(|metadata| {
                    metadata.cache_policy.prefill == PrefillMode::Full
                        && !self.capacity_waiting(metadata)
                        && metadata.retry_not_before.is_none_or(|retry| retry <= now)
                })
        });
        running_full
            || self.waiting_members.iter().any(|request_id| {
                self.requests.get(request_id).is_some_and(|metadata| {
                    lanes.admits(metadata.lane)
                        && metadata.cache_policy.prefill == PrefillMode::Full
                        && !self.capacity_waiting(metadata)
                        && metadata.retry_not_before.is_none_or(|retry| retry <= now)
                        && !self.reserve_defers(metadata, now)
                })
            })
    }

    /// Decode-only steps after which a waiting full prefill in `lanes` is
    /// served: the lowest bound an eligible one's model declares
    /// (`ExecutionProfile::prefill_service_decode_steps`), else the engine's.
    fn full_prefill_service_bound(&self, now: Instant, lanes: &LaneSelection) -> usize {
        let declared = |request_id: &RequestId, waiting: bool| {
            self.requests.get(request_id).and_then(|metadata| {
                (lanes.admits(metadata.lane)
                    && metadata.cache_policy.prefill == PrefillMode::Full
                    && metadata.cache_policy.prefill_service_decode_steps > 0
                    && !self.capacity_waiting(metadata)
                    && metadata.retry_not_before.is_none_or(|retry| retry <= now)
                    && !(waiting && self.reserve_defers(metadata, now)))
                .then_some(metadata.cache_policy.prefill_service_decode_steps)
            })
        };
        let running = self
            .running
            .iter()
            .filter(|(_, running)| !running.prefill_complete && !running.prefill_in_flight)
            .filter_map(|(request_id, _)| declared(request_id, false));
        let waiting = self
            .waiting_members
            .iter()
            .filter_map(|request_id| declared(request_id, true));
        running
            .chain(waiting)
            .min()
            .unwrap_or(MAX_DECODE_ONLY_STEPS_WITH_WAITING_FULL_PREFILL)
    }

    fn has_pending_full_prefill(&self, lanes: &LaneSelection) -> bool {
        self.running.iter().any(|(request_id, running)| {
            !running.prefill_complete
                && self.lane_admits(lanes, request_id)
                && self
                    .requests
                    .get(request_id)
                    .is_some_and(|metadata| metadata.cache_policy.prefill == PrefillMode::Full)
        }) || self.waiting_members.iter().any(|request_id| {
            self.requests.get(request_id).is_some_and(|metadata| {
                lanes.admits(metadata.lane) && metadata.cache_policy.prefill == PrefillMode::Full
            })
        })
    }

    fn has_eligible_incremental_prefill(&self, now: Instant, lanes: &LaneSelection) -> bool {
        let running_incremental = self.running.iter().any(|(request_id, running)| {
            !running.prefill_complete
                && !running.prefill_in_flight
                && self.lane_admits(lanes, request_id)
                && self.requests.get(request_id).is_some_and(|metadata| {
                    metadata.cache_policy.prefill == PrefillMode::Incremental
                        && !self.capacity_waiting(metadata)
                        && metadata.retry_not_before.is_none_or(|retry| retry <= now)
                })
        });
        running_incremental
            || self.waiting_members.iter().any(|request_id| {
                self.requests.get(request_id).is_some_and(|metadata| {
                    lanes.admits(metadata.lane)
                        && metadata.cache_policy.prefill == PrefillMode::Incremental
                        && !self.capacity_waiting(metadata)
                        && metadata.retry_not_before.is_none_or(|retry| retry <= now)
                        && !self.reserve_defers(metadata, now)
                })
            })
    }

    fn has_pending_incremental_prefill(&self, lanes: &LaneSelection) -> bool {
        self.running.iter().any(|(request_id, running)| {
            !running.prefill_complete
                && self.lane_admits(lanes, request_id)
                && self.requests.get(request_id).is_some_and(|metadata| {
                    metadata.cache_policy.prefill == PrefillMode::Incremental
                })
        }) || self.waiting_members.iter().any(|request_id| {
            self.requests.get(request_id).is_some_and(|metadata| {
                lanes.admits(metadata.lane)
                    && metadata.cache_policy.prefill == PrefillMode::Incremental
            })
        })
    }

    fn refresh_queue_age_sample(&mut self) {
        let (sum_ms, count) = self
            .requests
            .values()
            .fold((0.0, 0usize), |(sum, n), metadata| {
                if self.running.contains_key(&metadata.request_id) {
                    (sum, n)
                } else {
                    (
                        sum + metadata.arrival_time.elapsed().as_secs_f64() * 1000.0,
                        n + 1,
                    )
                }
            });
        if count > 0 {
            let avg = sum_ms / count as f64;
            SchedulerTelemetry::update_ewma(&mut self.telemetry.avg_queue_age_ms, avg, 0.2);
        }
    }

    fn current_token_budget(&self) -> usize {
        let max_tokens = self.config.max_tokens_per_step.max(1);
        let min_tokens = self.config.min_tokens_per_step.min(max_tokens);
        let base = if self.config.enable_adaptive_batching {
            self.telemetry
                .dynamic_tokens_per_step
                .clamp(min_tokens, max_tokens)
        } else {
            max_tokens
        };

        if self.config.enable_power_adaptive {
            let throttled = ((base as f64) * self.thermal_budget_scale()) as usize;
            throttled.max(min_tokens).min(max_tokens)
        } else {
            base
        }
    }

    /// The chunk threshold and token budget for one request's prefill span
    /// this step. A request prefilling alone (nothing decoding, nothing else
    /// running or waiting) gets its loaded model's preferred span when that
    /// is wider, and the step budget stretches to it; otherwise the engine's
    /// threshold and remaining budget apply unchanged.
    fn prefill_chunk_for(
        &self,
        metadata: &RequestMetadata,
        threshold: usize,
        has_decode_demand: bool,
        waiting: usize,
        remaining_budget: usize,
    ) -> (usize, usize) {
        let preferred = metadata.cache_policy.preferred_prefill_tokens;
        let isolated = !has_decode_demand && self.running.len() <= 1 && waiting <= 1;
        if isolated && preferred > threshold {
            (preferred, remaining_budget.max(preferred))
        } else {
            (threshold, remaining_budget)
        }
    }

    /// The prefill chunk this step. It does not shrink under decode load:
    /// prefill and decode take whole steps in turn, so a smaller chunk only
    /// multiplies a prompt's prefill steps (SCH-F3).
    fn effective_prefill_chunk_threshold(&self) -> usize {
        let mut threshold = if self.config.enable_adaptive_batching {
            self.telemetry.dynamic_prefill_chunk_threshold.max(32)
        } else {
            self.config.chunked_prefill_threshold.max(32)
        };

        if self.config.enable_power_adaptive {
            threshold = ((threshold as f64) * self.thermal_budget_scale()) as usize;
        }

        threshold.max(32)
    }

    fn update_dynamic_budget(&mut self) {
        let max_tokens = self.config.max_tokens_per_step.max(1);
        let min_tokens = self.config.min_tokens_per_step.min(max_tokens);
        if !self.config.enable_adaptive_batching {
            self.telemetry.dynamic_tokens_per_step = max_tokens;
            self.telemetry.dynamic_prefill_chunk_threshold =
                self.config.chunked_prefill_threshold.max(32);
            return;
        }

        let current = self.telemetry.dynamic_tokens_per_step;
        let step = (max_tokens / 10).max(1);
        let mut target = current;

        if self.telemetry.avg_ttft_ms > self.config.target_ttft_ms * 1.15 {
            target = (current + step).min(max_tokens);
        } else if self.telemetry.avg_decode_tpot_ms > self.config.target_decode_tpot_ms * 1.20 {
            target = current.saturating_sub(step).max(min_tokens);
        } else if current < max_tokens {
            target = (current + (step / 2).max(1)).min(max_tokens);
        }

        if self.config.enable_power_adaptive {
            let scale = self.thermal_budget_scale();
            target = ((target as f64) * scale).round() as usize;
            target = target.clamp(min_tokens, max_tokens);
        }

        self.telemetry.dynamic_tokens_per_step = target;
        self.update_dynamic_prefill_chunk_threshold();
    }

    fn thermal_budget_scale(&self) -> f64 {
        let mut scale = 1.0;
        if self.config.enable_power_adaptive {
            let pressure = self.config.thermal_pressure_hint.clamp(0.0, 1.0);
            scale *= 1.0 - (pressure * 0.45);
            if self.config.power_save_mode {
                scale *= 0.75;
            }
        }
        scale.clamp(0.40, 1.0)
    }

    fn update_dynamic_prefill_chunk_threshold(&mut self) {
        let base = self.config.chunked_prefill_threshold.max(32);
        let min_chunk = 32usize;
        let max_chunk = base.saturating_mul(2).max(64);
        let mut current = self
            .telemetry
            .dynamic_prefill_chunk_threshold
            .clamp(min_chunk, max_chunk);
        let step = (base / 8).max(8);

        if self.telemetry.avg_ttft_ms > self.config.target_ttft_ms * 1.10 {
            current = current.saturating_add(step).min(max_chunk);
        } else {
            current = current.saturating_add((step / 2).max(4)).min(max_chunk);
        }

        if self.config.enable_power_adaptive {
            current = ((current as f64) * self.thermal_budget_scale()) as usize;
        }

        self.telemetry.dynamic_prefill_chunk_threshold = current.max(min_chunk);
    }
}

/// The most prompt tokens one prefill span of `request` may take: the work
/// budget of its loaded prefill stage, or of the mixed stage whose spans share
/// a step with decode rows.
fn loaded_prefill_token_cap(request: &EngineCoreRequest) -> Option<usize> {
    request.execution_adapter_binding().and_then(|binding| {
        binding
            .stages
            .iter()
            .filter(|stage| {
                matches!(
                    stage.selector,
                    crate::engine::StageWorkSelector::SequencePrefill
                        | crate::engine::StageWorkSelector::SequenceStep
                )
            })
            .map(|stage| usize::try_from(stage.max_work_units).unwrap_or(usize::MAX))
            .min()
    })
}

#[cfg(test)]
mod tests {
    use super::super::types::TaskType;
    use super::*;
    use crate::backends::BackendKind;
    use crate::engine::ExecutionMode;
    use crate::models::shared::chat::{ChatMessage, ChatRole};
    use std::time::Duration;

    fn snapshot_metadata(interval: Option<u32>, prefill: PrefillMode) -> RequestMetadata {
        RequestMetadata {
            request_id: RequestId::new(),
            sequence_id: 1,
            task_type: TaskType::Chat,
            model_variant: None,
            lane: None,
            priority: Priority::Normal,
            workload_class: WorkloadClass::default(),
            tenant_key: None,
            arrival_time: std::time::Instant::now(),
            deadline_at: std::time::Instant::now() + Duration::from_secs(60),
            hard_deadline: None,
            total_prompt_tokens: 0,
            max_tokens: usize::MAX,
            cache_policy: RequestCachePolicy {
                mode: None,
                prefill,
                decode_batch: NativeBatchMode::None,
                recompute_safe: false,
                cache_release_safe: false,
                token_replay: false,
                preferred_decode_tokens: 1,
                sustained_decode_quantum: false,
                speculative_decode_batch: false,
                preferred_prefill_tokens: 0,
                decode_dispatch_rows: None,
                mixed_step: false,
                prefill_spans_required: false,
                prefill_grid_tokens: 0,
                prefill_service_decode_steps: 0,
            },
            retry_not_before: None,
            replay_prompt_tokens: None,
            capacity_blocked_on: None,
            capacity_replays: 0,
            workspace_prefill_token_cap: None,
            managed_snapshot_prefill_interval: interval,
            managed_snapshot_boundary: None,
            managed_preamble_boundary: None,
            managed_prefix_cursor: None,
            managed_prefix_cursor_losses: 0,
            reserve_deferred: false,
            pacing: None,
            paced: false,
        }
    }

    /// A family-owned grid hands over exactly the next cell, the last one
    /// short, and only to a resumable prefill.
    #[test]
    fn prefill_grid_cells_are_exact_and_resumable_only() {
        let mut metadata = snapshot_metadata(None, PrefillMode::Incremental);
        metadata.total_prompt_tokens = 600;
        assert_eq!(Scheduler::prefill_grid_cell(&metadata, 0), None);
        metadata.cache_policy.prefill_grid_tokens = 256;
        assert_eq!(Scheduler::prefill_grid_cell(&metadata, 0), Some(256));
        assert_eq!(Scheduler::prefill_grid_cell(&metadata, 256), Some(256));
        assert_eq!(Scheduler::prefill_grid_cell(&metadata, 512), Some(88));
        // Off the grid (a lost cursor), a span still ends on a boundary.
        assert_eq!(Scheduler::prefill_grid_cell(&metadata, 300), Some(212));
        metadata.cache_policy.prefill = PrefillMode::Full;
        assert_eq!(Scheduler::prefill_grid_cell(&metadata, 0), None);
    }

    #[test]
    fn prefill_spans_clip_to_the_declared_history_boundary() {
        let mut metadata = snapshot_metadata(Some(64), PrefillMode::Incremental);
        metadata.managed_snapshot_boundary = Some(200);
        // Aligned boundary 192: a span crossing it ends there.
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 0, 256),
            192
        );
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 128, 256),
            64
        );
        // Spans ending at or before it, or starting at or past it, keep their length.
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 0, 192),
            192
        );
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 0, 100),
            100
        );
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 192, 64),
            64
        );
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 256, 64),
            64
        );
        // A boundary below one interval floors to zero: nothing to clip.
        metadata.managed_snapshot_boundary = Some(40);
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 0, 256),
            256
        );
        // Without an interval, a boundary, or incremental prefill: unchanged.
        let mut unshared = snapshot_metadata(None, PrefillMode::Incremental);
        unshared.managed_snapshot_boundary = Some(200);
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&unshared, 0, 256),
            256
        );
        let mut full = snapshot_metadata(Some(64), PrefillMode::Full);
        full.managed_snapshot_boundary = Some(200);
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&full, 0, 256),
            256
        );
        let undeclared = snapshot_metadata(Some(64), PrefillMode::Incremental);
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&undeclared, 0, 256),
            256
        );
    }

    /// A shared system prompt ends the first turn: a span crossing both the
    /// first-turn and the history boundary ends on the first-turn floor, and
    /// the next span on the history floor.
    #[test]
    fn prefill_spans_clip_to_the_first_turn_then_the_history_boundary() {
        let mut metadata = snapshot_metadata(Some(16), PrefillMode::Incremental);
        metadata.managed_preamble_boundary = Some(99);
        metadata.managed_snapshot_boundary = Some(126);
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 0, 127),
            96
        );
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 96, 31),
            16
        );
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 112, 15),
            15
        );
        // Only a first-turn boundary declared: it clips on its own.
        metadata.managed_snapshot_boundary = None;
        assert_eq!(
            Scheduler::clip_prefill_to_snapshot_boundary(&metadata, 0, 127),
            96
        );
    }

    #[test]
    fn first_prefill_chunk_aligns_to_the_declared_snapshot_interval() {
        let metadata = snapshot_metadata(Some(32), PrefillMode::Incremental);
        assert_eq!(Scheduler::align_first_prefill_chunk(&metadata, 0, 65), 64);
        assert_eq!(Scheduler::align_first_prefill_chunk(&metadata, 0, 64), 64);
        assert_eq!(
            Scheduler::align_first_prefill_chunk(&metadata, 0, 31),
            31,
            "targets below one interval keep their exact span"
        );
        assert_eq!(
            Scheduler::align_first_prefill_chunk(&metadata, 32, 65),
            65,
            "continuation chunks keep their exact span"
        );

        // Without a declared interval or without incremental prefill, the
        // scheduler changes nothing.
        let unshared = snapshot_metadata(None, PrefillMode::Incremental);
        assert_eq!(Scheduler::align_first_prefill_chunk(&unshared, 0, 65), 65);
        let full = snapshot_metadata(Some(32), PrefillMode::Full);
        assert_eq!(Scheduler::align_first_prefill_chunk(&full, 0, 65), 65);
    }

    fn small_scheduler() -> Scheduler {
        let config = SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::Priority,
            enable_chunked_prefill: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        Scheduler::new(config)
    }

    fn build_request(task_type: TaskType, id: &str, priority: Priority) -> EngineCoreRequest {
        let mut request = match task_type {
            TaskType::TTS => EngineCoreRequest::tts("hello world"),
            TaskType::ASR => EngineCoreRequest::asr("UklGRg=="),
            TaskType::Chat => EngineCoreRequest::chat(vec![ChatMessage {
                role: ChatRole::User,
                content: "hello world".to_string(),
            }]),
            TaskType::SpeechToSpeech => EngineCoreRequest::speech_to_speech("UklGRg=="),
        }
        .with_priority(priority);

        request.id = id.to_string();
        request.prompt_tokens = vec![1];
        request
    }

    fn allow_recompute(scheduler: &mut Scheduler, request_id: &str) {
        let epoch = scheduler
            .get_sequence_id(&request_id.to_string())
            .expect("request epoch");
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.to_string(), epoch), &profile,));
    }

    fn allow_external_paged(scheduler: &mut Scheduler, request_id: &str) {
        let epoch = scheduler
            .get_sequence_id(&request_id.to_string())
            .expect("request epoch");
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.cache_mode = CacheMode::ExternalPaged;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.to_string(), epoch), &profile));
    }

    #[test]
    fn deferred_asr_prefills_are_served_oldest_first() {
        // B5: formation launches one width-1 ASR prefill (Voxtral, offline
        // Nemotron) and returns the rest to the running pool. Those rows tie
        // on tenant, priority and progress, and were served in the pool's
        // hash order, so a request could wait behind every later arrival.
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 8,
            max_tokens_per_step: 4096,
            policy: SchedulingPolicy::WeightedFair,
            ..Default::default()
        });
        let ids: Vec<String> = (0..32).map(|index| format!("r{index:02}")).collect();
        for id in &ids {
            let mut request = build_request(TaskType::ASR, id, Priority::Normal);
            request.prompt_tokens = vec![1; 8];
            assert!(scheduler.add_request(&request));
        }
        let mut served = Vec::new();
        for _ in 0..ids.len() {
            let mut result = scheduler.schedule();
            assert!(
                !result.prefill_requests.is_empty(),
                "a waiting request is scheduled"
            );
            let head = result.prefill_requests.remove(0);
            for row in result.prefill_requests.iter().chain(&result.decode_requests) {
                assert!(scheduler.release_unexecuted_quantum(row));
                scheduler.refund_unexecuted_service(
                    &row.session_key(),
                    Scheduler::service_units_for_work(row.num_tokens, &row.work),
                );
            }
            served.push(head.request_id.clone());
            scheduler.finish_request(&head.request_id);
        }
        assert_eq!(served, ids);
    }

    #[test]
    fn a_resumed_asr_prefill_keeps_its_cursor() {
        // ASR rows rank by arrival, not progress, but the row they are
        // scheduled from must still carry the tokens already computed: a
        // resumed span started from zero diverged from the model's cursor.
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 8,
            max_tokens_per_step: 4,
            min_tokens_per_step: 1,
            enable_chunked_prefill: true,
            policy: SchedulingPolicy::WeightedFair,
            ..Default::default()
        });
        let mut request = build_request(TaskType::ASR, "asr", Priority::Normal);
        request.prompt_tokens = vec![1; 10];
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request.id).expect("epoch");
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Incremental;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request.id.clone(), epoch), &profile));
        let first = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(first.num_computed_tokens, 0);
        assert!(first.num_tokens < 10, "the prompt spans several steps");
        scheduler.update_after_step(&request.id, first.num_tokens, 0, 1.0);
        let second = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(second.num_computed_tokens, first.num_tokens);
    }

    #[test]
    fn resumable_prefill_reprobes_its_prefix_when_selected_from_zero() {
        // SCH-F7: the cursor comes from a probe when the request is selected,
        // and again when a lost cursor sends it back to zero; after
        // MAX_MANAGED_PREFIX_CURSOR_LOSSES losses it prefills from zero.
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 1024,
            enable_chunked_prefill: false,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let mut request = build_request(TaskType::Chat, "reprobed", Priority::Normal);
        request.prompt_tokens = (0..100).collect();
        assert!(scheduler.add_request(&request));
        let epoch = scheduler
            .get_sequence_id(&request.id)
            .expect("request epoch");
        let session = SessionKey::new(request.id.clone(), epoch);
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        assert!(scheduler.update_execution_profile(&session, &profile));

        let mut probes = 0;
        for (offered, expected_start) in [(64, 64), (48, 48), (32, 0)] {
            let scheduled = scheduler.schedule_with_prefix_probe(
                &mut |probed| {
                    assert_eq!(probed, &session);
                    probes += 1;
                    Some(offered)
                },
                &LaneSelection::all(),
            );
            let row = scheduled
                .prefill_requests
                .iter()
                .find(|row| row.request_id == request.id)
                .expect("prefill is scheduled");
            assert_eq!(row.num_computed_tokens, expected_start, "offered {offered}");
            assert_eq!(
                row.work,
                WorkUnit::SequenceStep {
                    phase: SequencePhase::Prefill,
                    input: InputRange {
                        start: expected_start,
                        end: 100,
                    },
                    max_output_steps: 100 - expected_start,
                    auxiliary_state: None,
                }
            );
            if expected_start > 0 {
                // Prepare found the probed pages gone.
                assert!(scheduler.reset_managed_prefix_cursor(&request.id));
            }
        }
        assert_eq!(probes, 2);
    }

    #[test]
    fn full_prefill_requests_ignore_a_probed_prefix_cursor() {
        // H10: a probed cursor makes the first span start above zero. Only a
        // resumable (incremental) adapter can run that span; a full-prefill
        // adapter recomputes the whole prompt, so it must start at 0 and never
        // be offered for prefix attach.
        for (prefill, expected_start) in [(PrefillMode::Full, 0), (PrefillMode::Incremental, 64)] {
            let mut scheduler = Scheduler::new(SchedulerConfig {
                max_batch_size: 1,
                max_tokens_per_step: 1024,
                enable_chunked_prefill: false,
                enable_adaptive_batching: false,
                ..Default::default()
            });
            let mut request = build_request(TaskType::Chat, "probed", Priority::Normal);
            request.prompt_tokens = (0..100).collect();
            request.set_managed_prefix_cursor(Some(64));
            assert!(scheduler.add_request(&request));
            let epoch = scheduler
                .get_sequence_id(&request.id)
                .expect("request epoch");
            let mut profile =
                ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
            profile.prefill = prefill;
            profile.incremental_decode = true;
            assert!(scheduler
                .update_execution_profile(&SessionKey::new(request.id.clone(), epoch), &profile));
            assert_eq!(
                scheduler.admits_prefix_attach(&request.id),
                prefill == PrefillMode::Incremental
            );

            let scheduled = scheduler.schedule();
            let prefill_row = scheduled
                .prefill_requests
                .iter()
                .find(|row| row.request_id == request.id)
                .unwrap_or_else(|| panic!("{prefill:?} prefill is scheduled"));
            assert_eq!(
                prefill_row.num_computed_tokens, expected_start,
                "{prefill:?}"
            );
        }
    }

    #[test]
    fn capacity_survivor_priority_order_prevents_published_owner_deadlock() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 4,
            max_tokens_per_step: 1024,
            enable_adaptive_batching: false,
            enable_chunked_prefill: false,
            ..Default::default()
        });
        let low = build_request(TaskType::Chat, "older-low", Priority::Low);
        let high = build_request(TaskType::Chat, "newer-high", Priority::High);
        let peer = build_request(TaskType::Chat, "newest-high", Priority::High);
        for request in [&low, &high, &peer] {
            assert!(scheduler.add_request(request));
        }
        scheduler.schedule();
        for request in [&low, &high, &peer] {
            scheduler.update_after_step(&request.id, request.num_prompt_tokens(), 1, 1.0);
        }
        let session = |request: &EngineCoreRequest| {
            SessionKey::new(
                request.id.clone(),
                scheduler.get_sequence_id(&request.id).unwrap(),
            )
        };
        let low_session = session(&low);
        let high_session = session(&high);
        let peer_session = session(&peer);
        let survivor = scheduler
            .capacity_survivor([
                low_session.clone(),
                peer_session.clone(),
                high_session.clone(),
            ])
            .unwrap();
        assert_eq!(survivor, high_session);
        assert_eq!(
            scheduler.published_capacity_victim([low_session.clone()], &survivor),
            Some(low_session)
        );
        assert_eq!(
            scheduler.published_capacity_victim([peer_session.clone()], &survivor),
            Some(peer_session)
        );
    }

    /// D4: the replay victim is the lowest-priority claim holder, then the
    /// youngest among equal priority (published or not), never the older
    /// equal-priority survivor, and a request replayed
    /// `MAX_CAPACITY_REPLAYS` times is no longer chosen.
    #[test]
    fn capacity_victim_is_lowest_priority_then_youngest_until_its_replay_cap() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 4,
            max_tokens_per_step: 1024,
            enable_adaptive_batching: false,
            enable_chunked_prefill: false,
            ..Default::default()
        });
        let survivor = build_request(TaskType::Chat, "survivor", Priority::Normal);
        let older_low = build_request(TaskType::Chat, "older-low", Priority::Low);
        let younger_low = build_request(TaskType::Chat, "younger-low", Priority::Low);
        let youngest_normal = build_request(TaskType::Chat, "youngest-normal", Priority::Normal);
        let requests = [&survivor, &older_low, &younger_low, &youngest_normal];
        for request in requests {
            assert!(scheduler.add_request(request));
        }
        scheduler.schedule();
        for request in requests {
            scheduler.update_after_step(&request.id, request.num_prompt_tokens(), 1, 1.0);
        }
        let session = |request: &EngineCoreRequest| {
            SessionKey::new(
                request.id.clone(),
                scheduler.get_sequence_id(&request.id).unwrap(),
            )
        };
        let survivor = session(&survivor);
        let older_low = session(&older_low);
        let younger_low = session(&younger_low);
        let youngest_normal = session(&youngest_normal);
        let candidates = [
            survivor.clone(),
            older_low.clone(),
            younger_low.clone(),
            youngest_normal.clone(),
        ];
        assert_eq!(
            scheduler.published_capacity_victim(candidates.clone(), &survivor),
            Some(younger_low.clone())
        );
        assert_eq!(
            scheduler
                .published_capacity_victim([survivor.clone(), youngest_normal.clone()], &survivor),
            Some(youngest_normal)
        );
        // The survivor is never its own victim.
        assert_eq!(
            scheduler.published_capacity_victim([survivor.clone()], &survivor),
            None
        );
        for _ in 0..MAX_CAPACITY_REPLAYS {
            assert!(!scheduler.capacity_replays_exhausted(&younger_low));
            scheduler
                .requests
                .get_mut(&younger_low.request_id)
                .unwrap()
                .capacity_replays += 1;
        }
        assert!(scheduler.capacity_replays_exhausted(&younger_low));
        assert_eq!(
            scheduler.published_capacity_victim(candidates, &survivor),
            Some(older_low)
        );
    }

    #[test]
    fn realtime_session_preserves_fifo_sample_clock_finish_fence_and_retry_head() {
        let mut scheduler = small_scheduler();
        let mut request = build_request(TaskType::ASR, "realtime", Priority::High);
        request
            .enable_realtime_asr_ingress()
            .expect("ASR realtime ingress");
        assert!(scheduler.add_realtime_session(&request));
        let session = SessionKey::new(
            request.id.clone(),
            scheduler
                .get_sequence_id(&request.id)
                .expect("session epoch"),
        );

        let (first_id, first_input) = scheduler
            .enqueue_realtime_push(&session, 160, 2, 4)
            .expect("first push");
        let (second_id, second_input) = scheduler
            .enqueue_realtime_push(&session, 80, 1, 3)
            .expect("second push");
        let finish_id = scheduler
            .enqueue_realtime_finish(&session, 4, 5)
            .expect("finish");
        assert_eq!(first_input, InputRange::new(0, 160).unwrap());
        assert_eq!(second_input, InputRange::new(160, 240).unwrap());
        assert!(scheduler.enqueue_realtime_push(&session, 1, 1, 1).is_err());
        assert!(scheduler.enqueue_realtime_finish(&session, 1, 1).is_err());

        let first = scheduler.schedule();
        assert_eq!(first.decode_requests.len(), 1);
        assert!(matches!(
            &first.decode_requests[0].work,
            WorkUnit::RealtimePreparation {
                operation_id,
                mode: RealtimePreparationMode::Push,
                input,
                retained_state_input,
                ..
            } if *operation_id == first_id
                && *input == first_input
                && *retained_state_input == InputRange::new(0, 1).unwrap()
        ));
        assert!(scheduler.release_realtime_operation_for_retry(
            &session,
            first.decode_requests[0].plan_id,
            first_id,
            RealtimeSubphase::Preparation,
        ));
        let retried = scheduler.schedule();
        assert!(matches!(
            &retried.decode_requests[0].work,
            WorkUnit::RealtimePreparation { operation_id, .. } if *operation_id == first_id
        ));
        assert!(!scheduler.release_realtime_operation_for_retry(
            &session,
            first.decode_requests[0].plan_id,
            first_id,
            RealtimeSubphase::Preparation,
        ));
        assert!(scheduler
            .commit_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: first.decode_requests[0].plan_id,
                    operation_id: first_id,
                    completed: RealtimeSubphase::Preparation,
                    next: Some(RealtimeSubphase::PromptPrefill { cache_append: 2 }),
                    input_consumed: 0,
                    output_steps: 0,
                    cache_append: 0,
                },
            )
            .is_err());
        assert!(scheduler.schedule().decode_requests.is_empty());
        let prepared = scheduler
            .prepare_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: retried.decode_requests[0].plan_id,
                    operation_id: first_id,
                    completed: RealtimeSubphase::Preparation,
                    next: Some(RealtimeSubphase::PromptPrefill { cache_append: 2 }),
                    input_consumed: 0,
                    output_steps: 0,
                    cache_append: 0,
                },
            )
            .expect("prospective preparation transition");
        assert_eq!(
            scheduler.realtime_sessions[&session.request_id]
                .pending
                .front()
                .expect("FIFO head")
                .phase,
            RealtimeSubphase::Preparation
        );
        assert!(scheduler.schedule().decode_requests.is_empty());
        scheduler.publish_prepared_realtime_stage_outcome(&session, prepared);
        let prompt = scheduler.schedule();
        assert!(matches!(
            &prompt.decode_requests[0].work,
            WorkUnit::RealtimePromptPrefill {
                operation_id,
                cache_append: 2,
                ..
            } if *operation_id == first_id
        ));
        scheduler
            .commit_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: prompt.decode_requests[0].plan_id,
                    operation_id: first_id,
                    completed: RealtimeSubphase::PromptPrefill { cache_append: 2 },
                    next: Some(RealtimeSubphase::DecodeContinuation),
                    input_consumed: 0,
                    output_steps: 1,
                    cache_append: 2,
                },
            )
            .expect("prompt transition");
        let decode = scheduler.schedule();
        assert!(matches!(
            &decode.decode_requests[0].work,
            WorkUnit::RealtimeDecodeContinuation {
                operation_id,
                retained_state_input,
                ..
            } if *operation_id == first_id
                && *retained_state_input == InputRange::new(1, 2).unwrap()
        ));
        scheduler
            .commit_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: decode.decode_requests[0].plan_id,
                    operation_id: first_id,
                    completed: RealtimeSubphase::DecodeContinuation,
                    next: None,
                    input_consumed: first_input.len(),
                    output_steps: 1,
                    cache_append: 1,
                },
            )
            .expect("exact first completion");

        let second = scheduler.schedule();
        assert!(matches!(
            &second.decode_requests[0].work,
            WorkUnit::RealtimePreparation { operation_id, .. } if *operation_id == second_id
        ));
        assert!(scheduler
            .commit_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: second.decode_requests[0].plan_id,
                    operation_id: second_id,
                    completed: RealtimeSubphase::Preparation,
                    next: None,
                    input_consumed: 79,
                    output_steps: 0,
                    cache_append: 0,
                },
            )
            .is_err());
        scheduler
            .commit_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: second.decode_requests[0].plan_id,
                    operation_id: second_id,
                    completed: RealtimeSubphase::Preparation,
                    next: None,
                    input_consumed: second_input.len(),
                    output_steps: 0,
                    cache_append: 0,
                },
            )
            .expect("exact second commit");

        let finish = scheduler.schedule();
        assert!(matches!(
            &finish.decode_requests[0].work,
            WorkUnit::RealtimePreparation {
                operation_id,
                mode: RealtimePreparationMode::Finish,
                input,
                ..
            } if *operation_id == finish_id && input.is_empty()
        ));
        scheduler
            .commit_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: finish.decode_requests[0].plan_id,
                    operation_id: finish_id,
                    completed: RealtimeSubphase::Preparation,
                    next: Some(RealtimeSubphase::Completion),
                    input_consumed: 0,
                    output_steps: 0,
                    cache_append: 0,
                },
            )
            .expect("finish preparation");
        let completion = scheduler.schedule();
        assert!(matches!(
            &completion.decode_requests[0].work,
            WorkUnit::RealtimeCompletion { operation_id } if *operation_id == finish_id
        ));
        scheduler
            .commit_realtime_stage_outcome(
                &session,
                RealtimeStageOutcome {
                    plan_id: completion.decode_requests[0].plan_id,
                    operation_id: finish_id,
                    completed: RealtimeSubphase::Completion,
                    next: None,
                    input_consumed: 0,
                    output_steps: 0,
                    cache_append: 0,
                },
            )
            .expect("finish commit");
        assert!(!scheduler.has_pending_work());
    }

    #[test]
    fn realtime_width_one_rotates_before_serving_an_older_session_continuation() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 1,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::Priority,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let mut older = build_request(TaskType::ASR, "realtime-older", Priority::High);
        let mut newer = build_request(TaskType::ASR, "realtime-newer", Priority::High);
        older
            .enable_realtime_asr_ingress()
            .expect("older realtime ingress");
        newer
            .enable_realtime_asr_ingress()
            .expect("newer realtime ingress");
        assert!(scheduler.add_realtime_session(&older));
        assert!(scheduler.add_realtime_session(&newer));
        let older_session = SessionKey::new(
            older.id.clone(),
            scheduler.get_sequence_id(&older.id).expect("older epoch"),
        );
        let newer_session = SessionKey::new(
            newer.id.clone(),
            scheduler.get_sequence_id(&newer.id).expect("newer epoch"),
        );
        let (older_operation, _) = scheduler
            .enqueue_realtime_push(&older_session, 80, 1, 2)
            .expect("older push");
        let (newer_operation, _) = scheduler
            .enqueue_realtime_push(&newer_session, 80, 1, 2)
            .expect("newer push");

        let first = scheduler.schedule();
        assert_eq!(first.decode_requests[0].request_id, older.id);
        scheduler
            .commit_realtime_stage_outcome(
                &older_session,
                RealtimeStageOutcome {
                    plan_id: first.decode_requests[0].plan_id,
                    operation_id: older_operation,
                    completed: RealtimeSubphase::Preparation,
                    next: Some(RealtimeSubphase::Completion),
                    input_consumed: 0,
                    output_steps: 0,
                    cache_append: 0,
                },
            )
            .expect("older preparation continuation");

        let second = scheduler.schedule();
        assert_eq!(second.decode_requests.len(), 1);
        assert_eq!(second.decode_requests[0].request_id, newer.id);
        assert!(matches!(
            &second.decode_requests[0].work,
            WorkUnit::RealtimePreparation { operation_id, .. }
                if *operation_id == newer_operation
        ));
    }

    #[test]
    fn unexecuted_realtime_row_release_reschedules_the_same_operation() {
        let mut scheduler = small_scheduler();
        let mut realtime = build_request(TaskType::ASR, "deferred-realtime", Priority::High);
        realtime
            .enable_realtime_asr_ingress()
            .expect("realtime ingress");
        assert!(scheduler.add_realtime_session(&realtime));
        scheduler.add_request(&build_request(
            TaskType::Chat,
            "waiting-chat",
            Priority::Normal,
        ));
        allow_incremental_prefill(&mut scheduler, "waiting-chat");
        let session = SessionKey::new(
            realtime.id.clone(),
            scheduler.get_sequence_id(&realtime.id).expect("epoch"),
        );
        let (operation, _) = scheduler
            .enqueue_realtime_push(&session, 80, 1, 2)
            .expect("realtime push");

        // The core defers every row of a mixed schedule it cannot dispatch.
        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests.len(), 1);
        let deferred = first
            .decode_requests
            .iter()
            .find(|row| row.request_id == realtime.id)
            .cloned()
            .expect("realtime row");
        for row in first.decode_requests.iter().chain(&first.prefill_requests) {
            assert!(scheduler.release_unexecuted_quantum(row));
        }

        let second = scheduler.schedule();
        let retried = second
            .decode_requests
            .iter()
            .find(|row| row.request_id == realtime.id)
            .expect("released realtime session is scheduled again");
        assert_ne!(retried.plan_id, deferred.plan_id);
        assert!(matches!(
            &retried.work,
            WorkUnit::RealtimePreparation { operation_id, .. } if *operation_id == operation
        ));
        assert_eq!(second.prefill_requests.len(), 1);

        // A stale release must not free the newer plan's fence.
        scheduler.release_unexecuted_quantum(&deferred);
        assert!(scheduler
            .schedule()
            .decode_requests
            .iter()
            .all(|row| row.request_id != realtime.id));
    }

    #[test]
    fn ready_ordinary_decode_receives_bounded_service_amid_realtime_demand() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 2,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::Priority,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let ordinary = build_request(TaskType::Chat, "ordinary-decode", Priority::Normal);
        scheduler.add_request(&ordinary);
        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&ordinary.id, 1, 0, 1.0);

        let mut realtime = build_request(TaskType::ASR, "fair-realtime", Priority::High);
        realtime
            .enable_realtime_asr_ingress()
            .expect("realtime ingress");
        assert!(scheduler.add_realtime_session(&realtime));
        let session = SessionKey::new(
            realtime.id.clone(),
            scheduler.get_sequence_id(&realtime.id).expect("epoch"),
        );
        for _ in 0..=MAX_REALTIME_ONLY_STEPS_WITH_READY_DECODE {
            scheduler
                .enqueue_realtime_push(&session, 80, 1, 2)
                .expect("realtime push");
        }

        // Both rows fit the width, but realtime forms its own lane first and
        // the core defers the ordinary row. Only committed rows are service.
        for _ in 0..MAX_REALTIME_ONLY_STEPS_WITH_READY_DECODE {
            let step = scheduler.schedule();
            assert_eq!(step.decode_requests.len(), 2);
            let (realtime_rows, deferred): (Vec<_>, Vec<_>) = step
                .decode_requests
                .iter()
                .partition(|row| row.request_id == realtime.id);
            for row in deferred {
                scheduler.release_unexecuted_quantum(row);
            }
            let WorkUnit::RealtimePreparation { operation_id, .. } = realtime_rows[0].work else {
                panic!("realtime push starts with preparation");
            };
            scheduler
                .commit_realtime_stage_outcome(
                    &session,
                    RealtimeStageOutcome {
                        plan_id: realtime_rows[0].plan_id,
                        operation_id,
                        completed: RealtimeSubphase::Preparation,
                        next: None,
                        input_consumed: 80,
                        output_steps: 0,
                        cache_append: 0,
                    },
                )
                .expect("realtime commit");
            scheduler.record_committed_decode_service(
                &[(&realtime_rows[0].request_id, &realtime_rows[0].work)],
                Duration::ZERO,
            );
        }

        let reserved = scheduler.schedule();
        assert_eq!(reserved.decode_requests.len(), 1);
        assert_eq!(reserved.decode_requests[0].request_id, ordinary.id);
        assert!(matches!(
            reserved.decode_requests[0].work,
            WorkUnit::SequenceStep {
                phase: SequencePhase::Decode,
                ..
            }
        ));
        let row = &reserved.decode_requests[0];
        scheduler.record_committed_decode_service(&[(&row.request_id, &row.work)], Duration::ZERO);
        assert_eq!(scheduler.debts.realtime_only_steps_with_ready_decode, 0);
        assert!(scheduler
            .schedule()
            .decode_requests
            .iter()
            .any(|row| row.request_id == realtime.id));
    }

    fn allow_incremental_prefill(scheduler: &mut Scheduler, request_id: &str) {
        let epoch = scheduler
            .get_sequence_id(&request_id.to_string())
            .expect("request epoch");
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Incremental;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.to_string(), epoch), &profile,));
    }

    /// One physical dispatch of up to `max_batch_size` rows; chunked prefill
    /// stays off, as on CPU and Metal.
    fn mixed_scheduler(budget: usize, chunk: usize) -> Scheduler {
        Scheduler::new(SchedulerConfig {
            max_batch_size: 16,
            max_tokens_per_step: budget,
            chunked_prefill_threshold: chunk,
            enable_chunked_prefill: false,
            physical_dispatch_limit: 1,
            ..Default::default()
        })
    }

    /// Add a chat request with a `prompt`-token prompt whose loaded model
    /// runs `width`-row dispatches, mixed or split.
    fn add_chat(scheduler: &mut Scheduler, id: &str, prompt: usize, width: usize, mixed: bool) {
        let mut request = build_request(TaskType::Chat, id, Priority::Normal);
        request.prompt_tokens = (0..prompt as u32).collect();
        request.params.max_tokens = 64;
        assert!(scheduler.add_request(&request));
        let epoch = scheduler
            .get_sequence_id(&request.id)
            .expect("request epoch");
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = if mixed {
            PrefillMode::Incremental
        } else {
            PrefillMode::Full
        };
        profile.incremental_decode = true;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.max_batch_size = width;
        profile.mixed_step = mixed;
        assert!(scheduler.update_execution_profile(&SessionKey::new(request.id, epoch), &profile));
    }

    /// Run `ids` through their one-span prefill so they decode next.
    fn start_decoding(scheduler: &mut Scheduler, ids: &[&str]) {
        let scheduled = scheduler.schedule();
        for id in ids {
            let row = scheduled
                .prefill_requests
                .iter()
                .find(|row| row.request_id == *id)
                .expect("prefill scheduled");
            scheduler.update_after_step(&row.request_id, row.num_tokens, 1, 1.0);
        }
    }

    /// After one operation of a resumable atomic prefill (a long-form ASR
    /// chunk), a waiting prompt takes the next prefill slot; the job's next
    /// operation follows.
    #[test]
    fn a_yielded_atomic_prefill_lets_other_prompts_go_first() {
        let mut scheduler = small_scheduler();
        let long = build_request(TaskType::ASR, "long-form", Priority::Normal);
        assert!(scheduler.add_request(&long));
        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests[0].request_id, "long-form");
        // The chunk committed without completing the prompt.
        scheduler.update_after_step(&long.id, 0, 0, 1.0);
        scheduler.yield_prefill_to_waiting(&long.id);
        let prompt = build_request(TaskType::Chat, "prompt", Priority::Normal);
        assert!(scheduler.add_request(&prompt));

        let next = scheduler.schedule();
        let rows = next
            .prefill_requests
            .iter()
            .map(|row| row.request_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(rows, ["prompt"]);
        // The core withheld the prompt's quantum: admitted but not yet run,
        // it still goes before the job's next operation.
        scheduler.release_unexecuted_quantum(&next.prefill_requests[0]);
        scheduler.yield_prefill_to_waiting(&long.id);
        let retry = scheduler.schedule();
        let rows = retry
            .prefill_requests
            .iter()
            .map(|row| row.request_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(rows, ["prompt"]);
        let after = scheduler.schedule();
        assert_eq!(after.prefill_requests[0].request_id, "long-form");
    }

    /// With lane step drivers each lane's starvation guard counts its own
    /// decode-only transactions: another lane's decode does not force this
    /// lane's waiting full prefill into an isolated step.
    #[test]
    fn starvation_debts_are_kept_per_lane() {
        let mut scheduler = small_scheduler();
        let (lane_a, lane_b) = (Some(ModelInstanceId::new(1)), Some(ModelInstanceId::new(2)));
        for (id, lane) in [("a-decode", lane_a), ("b-decode", lane_b)] {
            let mut request = build_request(TaskType::Chat, id, Priority::Normal);
            request.params.max_tokens = 1_000;
            request.bind_model_instance(lane.unwrap()).unwrap();
            assert!(scheduler.add_request(&request));
        }
        start_decoding(&mut scheduler, &["a-decode", "b-decode"]);
        let mut waiting = build_request(TaskType::Chat, "a-prefill", Priority::Normal);
        waiting.bind_model_instance(lane_a.unwrap()).unwrap();
        assert!(scheduler.add_request(&waiting));

        let schedule = |scheduler: &mut Scheduler, lane| {
            scheduler.schedule_with_prefix_probe(&mut |_| None, &LaneSelection::scoped(Some(lane)))
        };
        let commit_decode = |scheduler: &mut Scheduler, lane| {
            let scheduled = schedule(scheduler, lane);
            let row = &scheduled.decode_requests[0];
            scheduler.update_after_step(&row.request_id, 1, 1, 1.0);
            scheduler
                .record_committed_batch_service(&[(row.request_id.clone(), SequencePhase::Decode)]);
        };
        for _ in 0..MAX_DECODE_ONLY_STEPS_WITH_WAITING_FULL_PREFILL {
            commit_decode(&mut scheduler, lane_b);
        }
        // The whole engine owes the prefill an isolated step; lane A does not.
        assert_eq!(
            scheduler.debts.decode_only_steps_with_waiting_full_prefill,
            MAX_DECODE_ONLY_STEPS_WITH_WAITING_FULL_PREFILL
        );
        assert_eq!(scheduler.debts(Some(lane_a)), StarvationDebts::default());
        let lane_a_step = schedule(&mut scheduler, lane_a);
        assert_eq!(lane_a_step.decode_requests[0].request_id, "a-decode");
        assert!(lane_a_step.prefill_requests.is_empty());
        scheduler.release_unexecuted_quantum(&lane_a_step.decode_requests[0]);

        // Lane A's own decode-only steps do build its debt.
        for _ in 0..MAX_DECODE_ONLY_STEPS_WITH_WAITING_FULL_PREFILL {
            commit_decode(&mut scheduler, lane_a);
        }
        let forced = schedule(&mut scheduler, lane_a);
        assert!(forced.decode_requests.is_empty());
        assert_eq!(forced.prefill_requests[0].request_id, "a-prefill");
    }

    /// An isolated request may take its model's preferred prefill span, but
    /// never more than its loaded mixed stage's work budget: a longer span
    /// fails the physical batch's budget check every step.
    #[test]
    fn mixed_stage_budget_caps_an_isolated_preferred_span() {
        let mut scheduler = mixed_scheduler(64, 32);
        let variant = ModelVariant::Lfm2512BInstructGguf;
        let mut request =
            build_request(TaskType::Chat, "isolated", Priority::Normal).with_model_variant(variant);
        request.prompt_tokens = (0..400).collect();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, Some(variant), ExecutionMode::Sequence);
        let mut stage = crate::engine::StageDescriptor::from_execution_profile(
            crate::engine::StageId::new(3),
            "chat.step.mixed",
            &profile,
            NativeBatchMode::Mixed,
        );
        stage.selector = crate::engine::StageWorkSelector::SequenceStep;
        stage.max_work_units = 64;
        request
            .bind_execution_adapter(crate::engine::ExecutionAdapterBinding {
                execution_group_id: crate::engine::ExecutionGroupId::new(1),
                model_instance_id: crate::engine::ModelInstanceId::new(1),
                adapter_instance_id: crate::engine::AdapterInstanceId::new(1),
                adapter_abi_revision: crate::engine::AdapterAbiRevision::new(1),
                model_variant: variant,
                capability_id: "chat".into(),
                stages: std::sync::Arc::from([stage]),
            })
            .unwrap();
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request.id).unwrap();
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.max_batch_size = 4;
        profile.mixed_step = true;
        profile.preferred_prefill_tokens = 256;
        assert!(scheduler.update_execution_profile(&SessionKey::new(request.id, epoch), &profile));
        let row = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!((row.num_computed_tokens, row.num_tokens), (0, 64));
    }

    #[test]
    fn mixed_requests_share_one_budget_and_the_decode_dispatch() {
        let mut scheduler = mixed_scheduler(64, 32);
        for id in ["decode-a", "decode-b"] {
            add_chat(&mut scheduler, id, 4, 4, true);
        }
        start_decoding(&mut scheduler, &["decode-a", "decode-b"]);
        for id in ["prompt-a", "prompt-b", "prompt-c"] {
            add_chat(&mut scheduler, id, 40, 4, true);
        }

        let scheduled = scheduler.schedule();
        // Decode rows first, one token each, then prefill spans fill the
        // dispatch's remaining rows. Spans are chunked although the engine
        // switch is off, and no slice of the budget was held back.
        assert_eq!(scheduled.decode_requests.len(), 2);
        assert!(scheduled
            .decode_requests
            .iter()
            .all(|row| row.num_tokens == 1));
        let spans = scheduled
            .prefill_requests
            .iter()
            .map(|row| row.num_tokens)
            .collect::<Vec<_>>();
        assert_eq!(spans, [32, 30], "two free rows of a four-row dispatch");
        assert_eq!(scheduled.total_tokens, 64);

        // A tight budget: decode takes its tokens first, prefill the rest.
        let mut scheduler = mixed_scheduler(40, 32);
        for id in ["decode-a", "decode-b"] {
            add_chat(&mut scheduler, id, 4, 4, true);
        }
        start_decoding(&mut scheduler, &["decode-a", "decode-b"]);
        for id in ["prompt-a", "prompt-b"] {
            add_chat(&mut scheduler, id, 40, 4, true);
        }
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 2);
        let spans = scheduled
            .prefill_requests
            .iter()
            .map(|row| row.num_tokens)
            .collect::<Vec<_>>();
        assert_eq!(spans, [32, 6]);
        assert_eq!(scheduled.total_tokens, 40);

        // The weighted-fair split would hold the whole 8-token budget for
        // the waiting prompt and decode nothing; one budget decodes first.
        let mut scheduler = mixed_scheduler(8, 32);
        let decoders = ["decode-a", "decode-b", "decode-c", "decode-d"];
        for id in decoders {
            add_chat(&mut scheduler, id, 1, 4, true);
        }
        start_decoding(&mut scheduler, &decoders);
        add_chat(&mut scheduler, "prompt-a", 40, 4, true);
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 3);
        assert_eq!(scheduled.prefill_requests.len(), 1);
        assert_eq!(scheduled.prefill_requests[0].num_tokens, 5);

        // Rows, not the budget, bound short prompts: the dispatch has two
        // free rows, so the third prompt waits.
        let mut scheduler = mixed_scheduler(64, 32);
        for id in ["decode-a", "decode-b"] {
            add_chat(&mut scheduler, id, 4, 4, true);
        }
        start_decoding(&mut scheduler, &["decode-a", "decode-b"]);
        for id in ["prompt-a", "prompt-b", "prompt-c"] {
            add_chat(&mut scheduler, id, 10, 4, true);
        }
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 2);
        assert_eq!(scheduled.prefill_requests.len(), 2);
        assert_eq!(scheduled.total_tokens, 2 + 20);
    }

    #[test]
    fn split_requests_keep_prefill_out_of_decode_steps() {
        let mut scheduler = mixed_scheduler(64, 32);
        for id in ["decode-a", "decode-b"] {
            add_chat(&mut scheduler, id, 4, 4, false);
        }
        start_decoding(&mut scheduler, &["decode-a", "decode-b"]);
        add_chat(&mut scheduler, "prompt-a", 40, 4, false);
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 2);
        assert!(scheduled.prefill_requests.is_empty());
    }

    #[test]
    fn mixed_decode_leaves_a_dispatch_row_for_a_waiting_prompt() {
        let mut scheduler = mixed_scheduler(64, 32);
        for id in ["decode-a", "decode-b"] {
            add_chat(&mut scheduler, id, 4, 2, true);
        }
        start_decoding(&mut scheduler, &["decode-a", "decode-b"]);
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 2, "no prompt waits");
        for row in &scheduled.decode_requests {
            scheduler.update_after_step(&row.request_id, 1, 1, 1.0);
        }

        add_chat(&mut scheduler, "prompt-a", 40, 2, true);
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 1);
        assert_eq!(scheduled.prefill_requests.len(), 1);
        assert_eq!(scheduled.prefill_requests[0].num_tokens, 32);
    }

    #[test]
    fn prefill_debt_keys_on_the_phase_each_committed_row_ran() {
        let mut scheduler = mixed_scheduler(64, 32);
        add_chat(&mut scheduler, "decode-a", 4, 4, true);
        start_decoding(&mut scheduler, &["decode-a"]);
        add_chat(&mut scheduler, "prompt-a", 40, 4, true);
        let decode = ("decode-a".to_string(), SequencePhase::Decode);
        let prefill = ("prompt-a".to_string(), SequencePhase::Prefill);

        scheduler
            .debts
            .decode_only_steps_with_waiting_incremental_prefill = 5;
        scheduler.record_committed_batch_service(std::slice::from_ref(&decode));
        assert_eq!(
            scheduler
                .debts
                .decode_only_steps_with_waiting_incremental_prefill,
            6,
            "a batch of decode rows is decode-only"
        );
        scheduler.record_committed_batch_service(&[decode, prefill]);
        assert_eq!(
            scheduler
                .debts
                .decode_only_steps_with_waiting_incremental_prefill,
            0,
            "a mixed batch that served a prefill row pays the prefill debt"
        );
    }

    #[test]
    fn test_scheduler_creation() {
        let config = SchedulerConfig::default();
        let scheduler = Scheduler::new(config);
        assert_eq!(scheduler.waiting_count(), 0);
        assert_eq!(scheduler.running_count(), 0);
    }

    #[test]
    fn reused_request_id_receives_a_new_session_epoch() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            ..Default::default()
        });
        let request_id = "reused-id".to_string();

        scheduler.add_request(&build_request(
            TaskType::Chat,
            &request_id,
            Priority::Normal,
        ));
        let first = scheduler.schedule().prefill_requests.remove(0);
        let first_session = first.session_key();
        scheduler.finish_request(&request_id);

        scheduler.add_request(&build_request(
            TaskType::Chat,
            &request_id,
            Priority::Normal,
        ));
        let second = scheduler.schedule().prefill_requests.remove(0);
        let second_session = second.session_key();

        assert_eq!(first_session.request_id, second_session.request_id);
        assert_ne!(first_session.epoch, second_session.epoch);
        assert_eq!(second_session.epoch, second.sequence_id);
    }

    #[test]
    fn failed_capacity_replay_cannot_restart_published_output() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let request = build_request(TaskType::Chat, "published-replay", Priority::Normal);
        scheduler.add_request(&request);
        let session = scheduler.schedule().prefill_requests[0].session_key();
        scheduler
            .requests
            .get_mut(&request.id)
            .unwrap()
            .replay_prompt_tokens = Some(8);
        let running = scheduler.running.get_mut(&request.id).unwrap();
        running.num_tokens_generated = 3;
        running.first_token_emitted = true;
        assert!(!scheduler.restart_request_for_recompute(&session));
        let running = &scheduler.running[&request.id];
        assert_eq!(running.num_tokens_generated, 3);
        assert!(running.first_token_emitted);
    }

    #[test]
    fn recompute_restart_preserves_session_metadata_and_restarts_prefill() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 4,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request_id = "recompute-current-session".to_string();
        let mut request = build_request(TaskType::Chat, &request_id, Priority::High)
            .with_workload_class(WorkloadClass::Batch)
            .with_deadline(Some(Instant::now() + Duration::from_secs(30)));
        request.prompt_tokens = vec![1, 2, 3, 4];
        scheduler.add_request(&request);
        allow_recompute(&mut scheduler, &request_id);

        let scheduled = scheduler.schedule();
        let session = scheduled.prefill_requests[0].session_key();
        scheduler.update_after_step(&request_id, 4, 2, 1.0);
        scheduler
            .request_sequence_finalize(&request_id)
            .expect("committed decode can request finalization");
        let metadata_before = scheduler.requests[&request_id].clone();

        assert!(scheduler.restart_request_for_recompute(&session));

        let metadata_after = &scheduler.requests[&request_id];
        assert_eq!(metadata_after.sequence_id, metadata_before.sequence_id);
        assert_eq!(metadata_after.arrival_time, metadata_before.arrival_time);
        assert_eq!(metadata_after.deadline_at, metadata_before.deadline_at);
        assert_eq!(metadata_after.hard_deadline, metadata_before.hard_deadline);
        assert_eq!(metadata_after.priority, metadata_before.priority);
        assert_eq!(
            metadata_after.workload_class,
            metadata_before.workload_class
        );
        assert_eq!(
            metadata_after.cache_policy.mode,
            metadata_before.cache_policy.mode
        );
        assert_eq!(
            metadata_after.cache_policy.prefill,
            metadata_before.cache_policy.prefill
        );
        assert_eq!(
            metadata_after.cache_policy.recompute_safe,
            metadata_before.cache_policy.recompute_safe
        );
        assert_eq!(
            metadata_after.cache_policy.cache_release_safe,
            metadata_before.cache_policy.cache_release_safe
        );
        let running = &scheduler.running[&request_id];
        assert_eq!(running.sequence_id, session.epoch);
        assert_eq!(running.num_tokens_processed, 0);
        assert_eq!(running.num_tokens_generated, 0);
        assert!(!running.prefill_complete);
        assert!(!running.prefill_in_flight);
        assert!(!running.finalize_pending);
        assert!(!running.first_token_emitted);
        assert!(running.paused);

        let restarted = scheduler.schedule();
        assert_eq!(restarted.prefill_requests.len(), 1);
        assert_eq!(restarted.prefill_requests[0].session_key(), session);
        assert_eq!(restarted.prefill_requests[0].num_computed_tokens, 0);
    }

    #[test]
    fn capacity_preemption_protects_sessions_after_their_first_visible_token() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            enable_preemption: true,
            max_batch_size: 1,
            max_tokens_per_step: 4,
            ..Default::default()
        });
        let request_id = "capacity-preemption-owner".to_string();
        scheduler.add_request(&build_request(TaskType::Chat, &request_id, Priority::Low));
        allow_recompute(&mut scheduler, &request_id);
        let session = scheduler.schedule().prefill_requests[0].session_key();
        scheduler.update_after_step(&request_id, 1, 0, 1.0);

        assert_eq!(
            scheduler.capacity_preemption_candidate([session.clone()], Priority::High),
            Some(session.clone())
        );

        scheduler.update_after_step(&request_id, 1, 1, 1.0);
        assert_eq!(
            scheduler.capacity_preemption_candidate([session], Priority::High),
            None
        );
    }

    #[test]
    fn recompute_restart_rejects_stale_session_without_mutation() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 4,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request_id = "recompute-stale-session".to_string();
        let mut request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        request.prompt_tokens = vec![1, 2, 3, 4];
        scheduler.add_request(&request);

        let scheduled = scheduler.schedule();
        let current = scheduled.prefill_requests[0].session_key();
        let stale = SessionKey::new(request_id.clone(), current.epoch.saturating_add(1));
        assert!(!scheduler.restart_request_for_recompute(&SessionKey::new(
            "missing-recompute-session".to_string(),
            current.epoch
        ),));
        assert!(!scheduler.restart_request_for_recompute(&stale));

        let running = &scheduler.running[&request_id];
        assert_eq!(running.sequence_id, current.epoch);
        assert!(!running.prefill_complete);
        assert!(running.prefill_in_flight);
        assert!(!running.paused);
    }

    #[test]
    fn retry_release_makes_the_current_prefill_quantum_eligible_again() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 4,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request_id = "retry-current-session".to_string();
        let mut request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        request.prompt_tokens = vec![1; 8];
        scheduler.add_request(&request);
        let epoch = scheduler
            .get_sequence_id(&request_id)
            .expect("request session");
        let mut profile = ExecutionProfile::fail_closed(
            crate::backends::BackendKind::Cpu,
            request.model_variant,
            crate::engine::ExecutionMode::Sequence,
        );
        profile.prefill = PrefillMode::Full;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.clone(), epoch), &profile,));

        let first = scheduler.schedule();
        let session = first.prefill_requests[0].session_key();
        assert_eq!(first.prefill_requests[0].num_tokens, 8);
        assert!(scheduler.running[&request_id].prefill_in_flight);

        assert!(scheduler.release_execution_quantum_for_retry(&session));

        let running = &scheduler.running[&request_id];
        assert!(!running.prefill_in_flight);
        assert!(!running.prefill_complete);
        assert_eq!(running.num_tokens_processed, 0);
        assert_eq!(running.num_tokens_generated, 0);
        assert!(!running.paused);

        let retry = scheduler.schedule();
        assert_eq!(retry.prefill_requests.len(), 1);
        assert_eq!(retry.prefill_requests[0].session_key(), session);
        assert_eq!(retry.prefill_requests[0].num_computed_tokens, 0);
        assert_eq!(retry.prefill_requests[0].num_tokens, 8);
    }

    #[test]
    fn unexecuted_quantum_refunds_weighted_service_before_retry() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            policy: SchedulingPolicy::WeightedFair,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request_id = "capacity-service-refund".to_string();
        let mut request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        request.prompt_tokens = vec![1; 8];
        request.workload_class = WorkloadClass::Background;
        scheduler.add_request(&request);

        let scheduled = scheduler.schedule();
        let quantum = &scheduled.prefill_requests[0];
        let session = quantum.session_key();
        let tokens = quantum.num_tokens;
        assert_eq!(
            scheduler.class_service[&WorkloadClass::Background],
            tokens as u64
        );
        assert!(scheduler.refund_unexecuted_service(&session, tokens));
        assert_eq!(scheduler.class_service[&WorkloadClass::Background], 0);

        let stale = SessionKey::new(request_id, session.epoch.saturating_add(1));
        assert!(!scheduler.refund_unexecuted_service(&stale, tokens));
        assert_eq!(scheduler.class_service[&WorkloadClass::Background], 0);
    }

    #[test]
    fn retry_release_rejects_a_stale_session_without_mutation() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 4,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request_id = "retry-stale-session".to_string();
        let mut request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        request.prompt_tokens = vec![1; 8];
        scheduler.add_request(&request);

        let first = scheduler.schedule();
        let current = first.prefill_requests[0].session_key();
        let stale = SessionKey::new(request_id.clone(), current.epoch.saturating_add(1));

        assert!(!scheduler.release_execution_quantum_for_retry(&stale));

        let running = &scheduler.running[&request_id];
        assert!(running.prefill_in_flight);
        assert_eq!(running.num_tokens_processed, 0);
        assert_eq!(running.num_tokens_generated, 0);
        assert!(!running.paused);
    }

    #[test]
    fn deferred_retry_is_not_scheduled_before_its_deadline() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request = build_request(TaskType::Chat, "deferred-retry", Priority::Normal);
        assert!(scheduler.add_request(&request));
        let first = scheduler.schedule().prefill_requests.remove(0);
        let session = first.session_key();

        assert!(scheduler.defer_execution_retry(&session, Instant::now() + Duration::from_secs(1),));
        assert!(!scheduler.schedule().has_execution_work());

        assert!(scheduler.defer_execution_retry(&session, Instant::now()));
        let retry = scheduler.schedule();
        assert_eq!(retry.prefill_requests.len(), 1);
        assert_eq!(retry.prefill_requests[0].session_key(), session);
    }

    #[test]
    fn loaded_prefill_limit_bounds_the_first_and_following_quanta() {
        let mut scheduler = small_scheduler();
        scheduler.config.enable_chunked_prefill = true;
        let variant = ModelVariant::Kokoro82M;
        let mut request = build_request(TaskType::TTS, "sealed-prefill", Priority::Normal)
            .with_model_variant(variant);
        request.prompt_tokens = vec![7; 32];
        let profile = crate::engine::ExecutionProfile::fail_closed(
            BackendKind::Cpu,
            Some(variant),
            ExecutionMode::Atomic,
        );
        let mut stage = crate::engine::StageDescriptor::from_execution_profile(
            crate::engine::StageId::new(0),
            "bounded.prefill",
            &profile,
            crate::engine::NativeBatchMode::None,
        );
        stage.selector = crate::engine::StageWorkSelector::SequencePrefill;
        stage.max_work_units = 3;
        request
            .bind_execution_adapter(crate::engine::ExecutionAdapterBinding {
                execution_group_id: crate::engine::ExecutionGroupId::new(1),
                model_instance_id: crate::engine::ModelInstanceId::new(1),
                adapter_instance_id: crate::engine::AdapterInstanceId::new(1),
                adapter_abi_revision: crate::engine::AdapterAbiRevision::new(1),
                model_variant: variant,
                capability_id: "tts".into(),
                stages: std::sync::Arc::from([stage]),
            })
            .unwrap();
        assert!(scheduler.add_request(&request));
        allow_incremental_prefill(&mut scheduler, &request.id);
        for cursor in [0, 3] {
            let row = scheduler.schedule().prefill_requests.remove(0);
            assert_eq!((row.num_computed_tokens, row.num_tokens), (cursor, 3));
            scheduler.update_after_step(&request.id, 3, 0, 1.0);
        }
    }

    #[test]
    fn workspace_prefill_retry_shrinks_at_the_committed_cursor() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            enable_chunked_prefill: true,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let mut request = build_request(TaskType::Chat, "workspace-retry", Priority::Normal);
        request.prompt_tokens = vec![7; 32];
        assert!(scheduler.add_request(&request));
        allow_incremental_prefill(&mut scheduler, &request.id);
        let first = scheduler.schedule().prefill_requests.remove(0);
        let session = first.session_key();
        assert_eq!(first.num_tokens, 8);
        scheduler.update_after_step(&request.id, 8, 0, 1.0);
        let failed = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(failed.num_computed_tokens, 8);
        assert_eq!(failed.num_tokens, 8);
        let logical_prompt = scheduler.requests[&request.id].total_prompt_tokens;
        let generation_budget = scheduler.requests[&request.id].max_tokens;
        assert!(scheduler.reduce_workspace_prefill_quantum(&session, failed.num_tokens));
        assert!(scheduler.defer_execution_retry(&session, Instant::now()));
        let retry = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(retry.num_computed_tokens, 8);
        assert_eq!(retry.num_tokens, 4);
        assert_eq!(
            scheduler.requests[&request.id].total_prompt_tokens,
            logical_prompt
        );
        assert_eq!(
            scheduler.requests[&request.id].max_tokens,
            generation_budget
        );
        assert_eq!(scheduler.running[&request.id].num_tokens_generated, 0);
        scheduler.update_after_step(&request.id, 4, 0, 1.0);
        let subsequent = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(subsequent.num_computed_tokens, 12);
        assert_eq!(
            subsequent.num_tokens, 4,
            "retain the learned bound after progress"
        );
        assert!(scheduler.reduce_workspace_prefill_quantum(&session, 3));
        assert!(scheduler.defer_execution_retry(&session, Instant::now()));
        assert_eq!(scheduler.schedule().prefill_requests[0].num_tokens, 1);
        assert!(!scheduler.reduce_workspace_prefill_quantum(&session, 1));
        assert!(!scheduler.reduce_workspace_prefill_quantum(&session, 0));
    }

    #[test]
    fn workspace_prefill_cap_applies_to_waiting_requests_and_fences_epochs() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            enable_chunked_prefill: true,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let mut request = build_request(TaskType::Chat, "workspace-waiting", Priority::Normal);
        request.prompt_tokens = vec![7; 16];
        assert!(scheduler.add_request(&request));
        let session = SessionKey::new(
            request.id.clone(),
            scheduler.requests[&request.id].sequence_id,
        );
        assert!(
            !scheduler.reduce_workspace_prefill_quantum(&session, 8),
            "full prefill cannot shrink"
        );
        allow_incremental_prefill(&mut scheduler, &request.id);
        let stale = SessionKey::new(request.id.clone(), session.epoch.saturating_add(1));
        assert!(!scheduler.reduce_workspace_prefill_quantum(&stale, 8));
        assert_eq!(
            scheduler.requests[&request.id].workspace_prefill_token_cap,
            None
        );
        assert!(scheduler.reduce_workspace_prefill_quantum(&session, 8));
        assert!(
            !scheduler.reduce_workspace_prefill_quantum(&session, 16),
            "never enlarge a retained cap"
        );
        let first = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(first.num_computed_tokens, 0);
        assert_eq!(first.num_tokens, 4);
    }

    /// A waiting request whose step budget leaves it no prefill tokens stays
    /// queued for a later step (it was dequeued, then dropped).
    #[test]
    fn a_waiting_request_with_no_prefill_tokens_stays_queued() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            enable_chunked_prefill: true,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let mut request = build_request(TaskType::Chat, "zero-budget", Priority::Normal);
        request.prompt_tokens = vec![7; 16];
        assert!(scheduler.add_request(&request));
        allow_incremental_prefill(&mut scheduler, &request.id);
        scheduler
            .requests
            .get_mut(&request.id)
            .unwrap()
            .workspace_prefill_token_cap = Some(0);
        assert!(scheduler.schedule().prefill_requests.is_empty());

        scheduler
            .requests
            .get_mut(&request.id)
            .unwrap()
            .workspace_prefill_token_cap = None;
        let scheduled = scheduler.schedule().prefill_requests;
        assert_eq!(scheduled.len(), 1, "the request is still waiting");
        assert_eq!(scheduled[0].request_id, request.id);
    }

    /// A prefill chunk keeps its configured size while other rows decode
    /// (SCH-F3): halving it under decode load only doubled a prompt's steps.
    #[test]
    fn prefill_chunk_keeps_its_size_while_rows_decode() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 4,
            max_tokens_per_step: 2_048,
            enable_chunked_prefill: true,
            chunked_prefill_threshold: 512,
            ..Default::default()
        });
        let mut decoding = build_request(TaskType::Chat, "decoding", Priority::Normal);
        decoding.prompt_tokens = vec![7; 8];
        assert!(scheduler.add_request(&decoding));
        allow_incremental_prefill(&mut scheduler, &decoding.id);
        let prefill = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(prefill.num_tokens, 8);
        scheduler.update_after_step(&decoding.id, 8, 1, 1.0);

        let mut long = build_request(TaskType::Chat, "long", Priority::Normal);
        long.prompt_tokens = vec![7; 2_000];
        assert!(scheduler.add_request(&long));
        allow_incremental_prefill(&mut scheduler, &long.id);
        let step = scheduler.schedule();
        assert_eq!(step.decode_requests.len(), 1, "{step:?}");
        assert_eq!(step.decode_requests[0].request_id, decoding.id);
        assert_eq!(step.prefill_requests.len(), 1, "{step:?}");
        assert_eq!(step.prefill_requests[0].num_tokens, 512);
    }

    #[test]
    fn test_adaptive_aging_can_promote_old_request() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 32,
            policy: SchedulingPolicy::Priority,
            enable_adaptive_batching: true,
            priority_aging_ms: 100,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let old_id = "old-low".to_string();
        let fresh_id = "fresh-high".to_string();
        let old = EngineCoreRequest::tts("old request").with_priority(Priority::Low);
        let fresh = EngineCoreRequest::tts("new request").with_priority(Priority::High);

        let mut old = EngineCoreRequest {
            id: old_id.clone(),
            ..old
        };
        old.arrival_time = Instant::now() - Duration::from_secs(3);
        let fresh = EngineCoreRequest {
            id: fresh_id.clone(),
            ..fresh
        };

        scheduler.add_request(&old);
        scheduler.add_request(&fresh);
        if let Some(meta) = scheduler.requests.get_mut(&old_id) {
            meta.arrival_time = Instant::now() - Duration::from_secs(3);
        }

        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.prefill_requests.len(), 1);
        assert_eq!(scheduled.prefill_requests[0].request_id, old_id);
    }

    #[test]
    fn adaptive_scheduler_promotes_latency_sensitive_workload() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 32,
            policy: SchedulingPolicy::Priority,
            enable_adaptive_batching: true,
            priority_aging_ms: 10_000,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let mut online = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "summarize this report".to_string(),
        }])
        .with_priority(Priority::High)
        .with_workload_class(WorkloadClass::Online);
        online.id = "online-high".to_string();
        online.prompt_tokens = vec![1, 2, 3, 4];

        let mut realtime = EngineCoreRequest::speech_to_speech("UklGRg==")
            .with_priority(Priority::Normal)
            .with_workload_class(WorkloadClass::Realtime);
        realtime.id = "realtime-normal".to_string();
        realtime.prompt_tokens = vec![5, 6];

        scheduler.add_request(&online);
        scheduler.add_request(&realtime);

        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.prefill_requests.len(), 1);
        assert_eq!(scheduled.prefill_requests[0].request_id, "realtime-normal");
    }

    #[test]
    fn decode_quanta_respect_latency_sensitive_workload_class() {
        fn schedule_decode_for(workload_class: WorkloadClass) -> usize {
            let config = SchedulerConfig {
                max_batch_size: 1,
                max_tokens_per_step: 16,
                min_tokens_per_step: 1,
                policy: SchedulingPolicy::FCFS,
                enable_chunked_prefill: false,
                enable_preemption: false,
                enable_adaptive_batching: true,
                enable_decode_quanta: true,
                max_decode_tokens_per_request: 4,
                ..Default::default()
            };
            let mut scheduler = Scheduler::new(config);

            let mut request = EngineCoreRequest::chat(vec![ChatMessage {
                role: ChatRole::User,
                content: "continue".to_string(),
            }])
            .with_workload_class(workload_class);
            request.id = format!("decode-{}", workload_class.as_str());
            request.prompt_tokens = vec![1];
            request.params.max_tokens = 16;

            scheduler.add_request(&request);
            let first = scheduler.schedule();
            assert_eq!(first.prefill_requests.len(), 1);
            scheduler.update_after_step(&request.id, 1, 1, 1.0);

            let second = scheduler.schedule();
            assert_eq!(second.decode_requests.len(), 1);
            second.decode_requests[0].num_tokens
        }

        assert_eq!(schedule_decode_for(WorkloadClass::Realtime), 1);
        assert_eq!(schedule_decode_for(WorkloadClass::Streaming), 1);
        assert_eq!(schedule_decode_for(WorkloadClass::Batch), 4);
    }

    #[test]
    fn test_abort_running_request_across_task_types() {
        let task_types = [
            TaskType::TTS,
            TaskType::ASR,
            TaskType::Chat,
            TaskType::SpeechToSpeech,
        ];

        for task_type in task_types {
            let mut scheduler = small_scheduler();
            let request_id = format!("abort-{task_type:?}");
            let request = build_request(task_type, &request_id, Priority::Normal);
            scheduler.add_request(&request);

            let scheduled = scheduler.schedule();
            assert_eq!(
                scheduled.prefill_requests.len(),
                1,
                "expected running request before abort for {task_type:?}"
            );
            assert_eq!(
                scheduler.get_status(&request_id),
                Some(RequestStatus::Running)
            );

            assert!(
                scheduler.abort_request(&request_id),
                "abort should report running request removal for {task_type:?}"
            );
            assert!(
                !scheduler.has_request(&request_id),
                "aborted {task_type:?} request should be removed from scheduler metadata"
            );
            assert_eq!(
                scheduler.get_status(&request_id),
                None,
                "aborted {task_type:?} request must not remain queued/running"
            );

            let after_abort = scheduler.schedule();
            assert!(
                !after_abort.has_work(),
                "no work should remain after aborting sole {task_type:?} request"
            );
        }
    }

    #[test]
    fn test_tts_auto_max_tokens_allows_decode_after_prefill() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let request_id = "tts-auto-max".to_string();
        let mut request = EngineCoreRequest::tts("hello world");
        request.id = request_id.clone();
        request.prompt_tokens = vec![1];
        request.params.max_tokens = 0;
        scheduler.add_request(&request);

        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests.len(), 1);
        assert_eq!(first.prefill_requests[0].request_id, request_id);
        scheduler.update_after_step(&request_id, 1, 1, 1.0);

        let second = scheduler.schedule();
        assert_eq!(
            second.decode_requests.len(),
            1,
            "TTS auto max_tokens must still schedule decode"
        );
        assert_eq!(second.decode_requests[0].request_id, request_id);
    }

    #[test]
    fn test_non_tts_zero_max_tokens_gets_safe_default_budget() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let request_id = "chat-zero-max".to_string();
        let mut request = EngineCoreRequest::chat(vec![ChatMessage {
            role: ChatRole::User,
            content: "hello world".to_string(),
        }]);
        request.id = request_id.clone();
        request.prompt_tokens = vec![1];
        request.params.max_tokens = 0;
        scheduler.add_request(&request);

        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests.len(), 1);
        assert_eq!(first.prefill_requests[0].request_id, request_id);
        scheduler.update_after_step(&request_id, 1, 1, 1.0);

        let second = scheduler.schedule();
        assert_eq!(
            second.decode_requests.len(),
            1,
            "Non-TTS zero max_tokens should be normalized to a safe decode budget"
        );
        assert_eq!(second.decode_requests[0].request_id, request_id);
    }

    #[test]
    fn configured_prefill_chunk_threshold_is_respected() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 16,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: true,
            chunked_prefill_threshold: 8,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let request_id = "backoff-prefill".to_string();
        let mut request = EngineCoreRequest::tts("long prompt");
        request.id = request_id.clone();
        request.prompt_tokens = vec![7; 8];
        scheduler.add_request(&request);
        allow_incremental_prefill(&mut scheduler, &request_id);

        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.prefill_requests.len(), 1);
        assert_eq!(scheduled.prefill_requests[0].request_id, request_id);
        assert_eq!(
            scheduled.prefill_requests[0].num_tokens, 8,
            "scheduler should use its configured token chunk without fake KV pressure"
        );
    }

    /// A loaded model's preferred prefill span replaces the engine threshold,
    /// and stretches the step budget, only while its request prefills alone.
    /// With a peer decoding, a newcomer gets the threshold so the peer's
    /// tokens are not held behind a wide prefill.
    #[test]
    fn preferred_prefill_span_applies_only_to_an_isolated_prefill() {
        // The engine floors its threshold at 32.
        let config = || SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 48,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: true,
            chunked_prefill_threshold: 32,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let admit = |scheduler: &mut Scheduler, id: &str, prompt: usize, preferred: usize| {
            let mut request = EngineCoreRequest::tts("prompt");
            request.id = id.to_string();
            request.prompt_tokens = vec![7; prompt];
            assert!(scheduler.add_request(&request));
            let epoch = scheduler.get_sequence_id(&id.to_string()).unwrap();
            let mut profile =
                ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
            profile.prefill = PrefillMode::Incremental;
            profile.preferred_prefill_tokens = preferred;
            assert!(scheduler
                .update_execution_profile(&SessionKey::new(id.to_string(), epoch), &profile));
        };

        // Alone: 80-token spans, past both the threshold (32) and the step
        // budget (48), for the first span and the ones after it.
        let mut scheduler = Scheduler::new(config());
        admit(&mut scheduler, "alone", 200, 80);
        for (cursor, span) in [(0, 80), (80, 80), (160, 40)] {
            let row = scheduler.schedule().prefill_requests.remove(0);
            assert_eq!((row.num_computed_tokens, row.num_tokens), (cursor, span));
            scheduler.update_after_step(&"alone".to_string(), span, 0, 1.0);
        }

        // A model without a preference keeps the threshold.
        let mut scheduler = Scheduler::new(config());
        admit(&mut scheduler, "plain", 200, 0);
        assert_eq!(scheduler.schedule().prefill_requests[0].num_tokens, 32);

        // With a peer decoding, the newcomer's span is the threshold.
        let mut scheduler = Scheduler::new(config());
        admit(&mut scheduler, "peer", 4, 0);
        assert_eq!(scheduler.schedule().prefill_requests[0].num_tokens, 4);
        scheduler.update_after_step(&"peer".to_string(), 4, 1, 1.0);
        admit(&mut scheduler, "newcomer", 200, 80);
        let scheduled = scheduler.schedule();
        assert_eq!(
            scheduled.decode_requests.len(),
            1,
            "the peer keeps decoding"
        );
        let newcomer = scheduled
            .prefill_requests
            .iter()
            .find(|row| row.request_id == "newcomer")
            .expect("the newcomer prefills beside the decode");
        assert_eq!(newcomer.num_tokens, 32);
    }

    #[test]
    fn incremental_prefill_continues_after_committed_partial_step() {
        let telemetry_before = crate::engine::metrics::engine_batch_metrics_snapshot();
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 4,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: true,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let request_id = "incremental-prefill".to_string();
        let mut request = EngineCoreRequest::tts("incremental prompt");
        request.id = request_id.clone();
        request.prompt_tokens = vec![7; 8];
        scheduler.add_request(&request);
        allow_incremental_prefill(&mut scheduler, &request_id);

        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests.len(), 1);
        assert_eq!(first.prefill_requests[0].num_tokens, 4);
        assert_eq!(first.prefill_requests[0].num_computed_tokens, 0);

        let duplicate = scheduler.schedule();
        assert!(
            !duplicate.has_work(),
            "an in-flight prefill quantum must not be scheduled twice"
        );

        scheduler.update_after_step(&request_id, 4, 0, 1.0);

        let second = scheduler.schedule();
        assert_eq!(second.prefill_requests.len(), 1);
        assert_eq!(second.prefill_requests[0].request_id, request_id);
        assert_eq!(second.prefill_requests[0].num_computed_tokens, 4);
        assert_eq!(second.prefill_requests[0].num_tokens, 4);
        assert_eq!(
            second.prefill_requests[0].work,
            WorkUnit::SequenceStep {
                phase: SequencePhase::Prefill,
                input: InputRange { start: 4, end: 8 },
                max_output_steps: 4,
                auxiliary_state: None,
            }
        );
        scheduler.update_after_step(&request_id, 4, 0, 1.0);
        let telemetry_after = crate::engine::metrics::engine_batch_metrics_snapshot();
        assert!(
            telemetry_after.incremental_prefill_quanta_committed_total
                >= telemetry_before.incremental_prefill_quanta_committed_total + 2
        );
        assert!(
            telemetry_after.incremental_prefill_tokens_committed_total
                >= telemetry_before.incremental_prefill_tokens_committed_total + 8
        );
        assert!(
            telemetry_after.multispan_prefill_requests_total
                > telemetry_before.multispan_prefill_requests_total
        );
    }

    #[test]
    fn unproven_prefill_profile_fails_closed_to_an_isolated_full_prompt() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 4,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: true,
            chunked_prefill_threshold: 4,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let request_id = "full-prefill".to_string();
        let mut request = EngineCoreRequest::tts("full prompt");
        request.id = request_id.clone();
        request.prompt_tokens = vec![7; 8];
        scheduler.add_request(&request);

        let epoch = scheduler
            .get_sequence_id(&request_id)
            .expect("request epoch");
        let session = SessionKey::new(request_id.clone(), epoch);
        let scheduled = scheduler.schedule();

        assert_eq!(scheduled.prefill_requests.len(), 1);
        assert_eq!(scheduled.prefill_requests[0].session_key(), session);
        assert_eq!(scheduled.prefill_requests[0].num_tokens, 8);
        assert_eq!(scheduled.total_tokens, 8);
        assert_eq!(
            scheduled.prefill_requests[0].work,
            WorkUnit::SequenceStep {
                phase: SequencePhase::Prefill,
                input: InputRange { start: 0, end: 8 },
                max_output_steps: 8,
                auxiliary_state: None,
            }
        );
    }

    #[test]
    fn full_prefill_is_isolated_from_live_decode() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 16,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_adaptive_batching: false,
            ..Default::default()
        });

        let decode_id = "live-decode".to_string();
        let decode = build_request(TaskType::Chat, &decode_id, Priority::Normal);
        assert!(scheduler.add_request(&decode));
        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&decode_id, decode.num_prompt_tokens(), 1, 1.0);

        let full_id = "waiting-full-prefill".to_string();
        let mut full = build_request(TaskType::Chat, &full_id, Priority::Normal);
        full.prompt_tokens = vec![7; 4];
        assert!(scheduler.add_request(&full));

        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 1);
        assert!(scheduled.prefill_requests.is_empty());
    }

    #[test]
    fn compatible_full_prefills_remain_logically_batchable() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 4,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        for request_id in ["full-a", "full-b"] {
            let mut request = build_request(TaskType::Chat, request_id, Priority::Normal);
            request.prompt_tokens = vec![1; 8];
            assert!(scheduler.add_request(&request));
        }

        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.prefill_requests.len(), 2);
        assert!(scheduled.decode_requests.is_empty());
        assert_eq!(scheduled.total_tokens, 16);
    }

    #[test]
    fn waiting_full_prefill_gets_bounded_service_among_decode_steps() {
        full_prefill_is_served_within(0, MAX_DECODE_ONLY_STEPS_WITH_WAITING_FULL_PREFILL);
    }

    /// A model whose requests wait at the prefill, not for the device,
    /// declares a lower bound, and its waiting prefill is served after that
    /// many decode-only steps.
    #[test]
    fn a_model_can_declare_a_tighter_prefill_service_bound() {
        full_prefill_is_served_within(1, 1);
        full_prefill_is_served_within(3, 3);
    }

    /// A waiting full prefill whose model declares `declared` decode-only
    /// steps is served alone at step `bound`, not before.
    fn full_prefill_is_served_within(declared: usize, bound: usize) {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 16,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_adaptive_batching: false,
            ..Default::default()
        });

        let decode_id = "persistent-decode".to_string();
        let mut decode = build_request(TaskType::Chat, &decode_id, Priority::Normal);
        decode.params.max_tokens = 64;
        assert!(scheduler.add_request(&decode));
        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&decode_id, decode.num_prompt_tokens(), 1, 1.0);

        let full_id = "bounded-full-prefill".to_string();
        let full = build_request(TaskType::Chat, &full_id, Priority::Normal);
        assert!(scheduler.add_request(&full));
        let epoch = scheduler.get_sequence_id(&full_id).unwrap();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill_service_decode_steps = declared;
        assert!(
            scheduler.update_execution_profile(&SessionKey::new(full_id.clone(), epoch), &profile)
        );

        for step in 0..=bound {
            let scheduled = scheduler.schedule();
            if !scheduled.prefill_requests.is_empty() {
                assert_eq!(scheduled.prefill_requests.len(), 1);
                assert_eq!(scheduled.prefill_requests[0].request_id, full_id);
                assert!(scheduled.decode_requests.is_empty());
                assert_eq!(step, bound);
                return;
            }
            assert_eq!(
                scheduled.decode_requests.len(),
                1,
                "decode unexpectedly absent at bounded-service step {step}: {scheduled:?}"
            );
            scheduler.update_after_step(&decode_id, 1, 1, 1.0);
            scheduler.record_committed_batch_service(&[(decode_id.clone(), SequencePhase::Decode)]);
        }
        panic!("full prefill was starved beyond the bounded decode-only window");
    }

    #[test]
    fn waiting_incremental_prefill_gets_a_bounded_shared_slot() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 16,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: true,
            chunked_prefill_threshold: 32,
            enable_adaptive_batching: false,
            ..Default::default()
        });

        let decode_ids = ["persistent-decode-a", "persistent-decode-b"];
        let mut decode_requests = Vec::new();
        for request_id in decode_ids {
            let mut request = build_request(TaskType::Chat, request_id, Priority::Normal);
            request.params.max_tokens = 64;
            assert!(scheduler.add_request(&request));
            decode_requests.push(request);
        }
        let initial = scheduler.schedule();
        assert_eq!(initial.prefill_requests.len(), 2);
        for request in &decode_requests {
            scheduler.update_after_step(&request.id, request.num_prompt_tokens(), 1, 1.0);
        }

        let incremental_id = "bounded-incremental-prefill".to_string();
        let mut incremental = build_request(TaskType::Chat, &incremental_id, Priority::Normal);
        incremental.prompt_tokens = vec![7; 64];
        assert!(scheduler.add_request(&incremental));
        let epoch = scheduler.get_sequence_id(&incremental_id).unwrap();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Incremental;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(incremental_id.clone(), epoch), &profile,));

        for step in 0..=MAX_DECODE_ONLY_STEPS_WITH_WAITING_INCREMENTAL_PREFILL {
            let debt_before = scheduler
                .debts
                .decode_only_steps_with_waiting_incremental_prefill;
            let scheduled = scheduler.schedule();
            assert_eq!(
                scheduler
                    .debts
                    .decode_only_steps_with_waiting_incremental_prefill,
                debt_before,
                "scheduler polling changed committed-service debt"
            );
            if let Some(prefill) = scheduled.prefill_requests.first() {
                assert_eq!(prefill.request_id, incremental_id);
                assert_eq!(scheduled.decode_requests.len(), 1);
                assert_eq!(step, MAX_DECODE_ONLY_STEPS_WITH_WAITING_INCREMENTAL_PREFILL);
                return;
            }
            assert_eq!(
                scheduled.decode_requests.len(),
                2,
                "decode rows disappeared before the bounded service step {step}: {scheduled:?}"
            );
            for request in &decode_requests {
                scheduler.update_after_step(&request.id, 1, 1, 1.0);
            }
            scheduler.record_committed_batch_service(
                &decode_requests
                    .iter()
                    .map(|request| (request.id.clone(), SequencePhase::Decode))
                    .collect::<Vec<_>>(),
            );
        }
        panic!("incremental prefill was starved beyond the bounded decode-only window");
    }

    #[test]
    fn prefill_none_contract_cannot_be_misclassified_as_resumable() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let request_id = "none-is-not-resumable".to_string();
        let request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request_id).unwrap();
        let profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        assert_eq!(profile.prefill, PrefillMode::None);
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.clone(), epoch), &profile,));

        assert_eq!(
            scheduler.requests[&request_id].cache_policy.prefill,
            PrefillMode::Full
        );
    }

    #[test]
    fn retry_backoff_prefill_is_not_force_service_eligible() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let request_id = "incremental-retry-backoff".to_string();
        let request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        assert!(scheduler.add_request(&request));
        allow_incremental_prefill(&mut scheduler, &request_id);
        scheduler
            .requests
            .get_mut(&request_id)
            .unwrap()
            .retry_not_before = Some(Instant::now() + Duration::from_secs(60));
        scheduler
            .debts
            .decode_only_steps_with_waiting_incremental_prefill =
            MAX_DECODE_ONLY_STEPS_WITH_WAITING_INCREMENTAL_PREFILL - 1;
        scheduler
            .record_committed_batch_service(&[("decode-row".to_string(), SequencePhase::Decode)]);

        assert!(!scheduler.has_eligible_incremental_prefill(Instant::now(), &LaneSelection::all()));
        assert_eq!(
            scheduler
                .debts
                .decode_only_steps_with_waiting_incremental_prefill,
            MAX_DECODE_ONLY_STEPS_WITH_WAITING_INCREMENTAL_PREFILL
        );
    }

    #[test]
    fn continuous_decode_profiles_schedule_one_token_membership_quanta() {
        let config = SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);
        let request_id = "continuous-decode".to_string();
        let mut request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        request.workload_class = WorkloadClass::Streaming;
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request_id).unwrap();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Full;
        profile.incremental_decode = true;
        profile.decode_batch = NativeBatchMode::Continuous;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.clone(), epoch), &profile,));

        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&request_id, request.num_prompt_tokens(), 1, 1.0);
        let decode = scheduler.schedule();

        assert_eq!(decode.decode_requests.len(), 1);
        assert_eq!(decode.decode_requests[0].num_tokens, 1);
        assert_eq!(
            decode.decode_requests[0].work,
            WorkUnit::SequenceStep {
                phase: SequencePhase::Decode,
                input: InputRange {
                    start: request.num_prompt_tokens(),
                    end: request.num_prompt_tokens() + 1,
                },
                max_output_steps: 1,
                auxiliary_state: None,
            }
        );
    }

    #[test]
    fn continuous_decode_preserves_an_isolated_model_preferred_quantum() {
        let config = SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            enable_decode_quanta: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);
        let request_id = "continuous-solo-quantum".to_string();
        let mut request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        request.workload_class = WorkloadClass::Streaming;
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request_id).unwrap();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Full;
        profile.incremental_decode = true;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.preferred_decode_tokens = 4;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.clone(), epoch), &profile));

        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&request_id, request.num_prompt_tokens(), 1, 1.0);

        let decode = scheduler.schedule();
        assert_eq!(decode.decode_requests.len(), 1);
        assert_eq!(decode.decode_requests[0].num_tokens, 4);
    }

    /// A loaded model's sustained-quantum opt-in outlives the soft SLA on
    /// every backend; without the opt-in, or from an unloaded profile, the
    /// row falls back to one token per step.
    #[test]
    fn sustained_quantum_survives_soft_sla_only_with_loaded_opt_in() {
        for (backend, loaded, enabled, expected) in [
            (BackendKind::Cuda, true, true, 2),
            (BackendKind::Cuda, true, false, 1),
            (BackendKind::Cuda, false, true, 1),
            (BackendKind::Cpu, true, true, 2),
            (BackendKind::Cpu, true, false, 1),
            (BackendKind::Metal, true, true, 2),
            (BackendKind::Metal, false, true, 1),
        ] {
            let mut scheduler = Scheduler::new(SchedulerConfig {
                max_batch_size: 2,
                max_tokens_per_step: 8,
                min_tokens_per_step: 1,
                policy: SchedulingPolicy::FCFS,
                enable_chunked_prefill: false,
                enable_adaptive_batching: false,
                enable_decode_quanta: false,
                ..Default::default()
            });
            let id = "sustained-soft-sla".to_string();
            let mut request = build_request(TaskType::Chat, &id, Priority::Normal);
            request.workload_class = WorkloadClass::Streaming;
            assert!(scheduler.add_request(&request));
            let epoch = scheduler.get_sequence_id(&id).unwrap();
            let mut profile = ExecutionProfile::fail_closed(backend, None, ExecutionMode::Sequence);
            profile.prefill = PrefillMode::Full;
            profile.incremental_decode = true;
            profile.decode_batch = NativeBatchMode::Continuous;
            profile.preferred_decode_tokens = 2;
            profile.sustained_decode_quantum = enabled;
            profile.resolved_from_loaded_model = loaded;
            assert!(
                scheduler.update_execution_profile(&SessionKey::new(id.clone(), epoch), &profile)
            );
            assert_eq!(scheduler.schedule().prefill_requests.len(), 1);
            scheduler.update_after_step(&id, request.num_prompt_tokens(), 1, 1.0);
            // Move the soft deadline instead of sleeping: prefill may already
            // have consumed the entire interactive/streaming SLA in production.
            scheduler.requests.get_mut(&id).unwrap().deadline_at =
                Instant::now() - Duration::from_millis(750);
            let scheduled = scheduler.schedule();
            assert_eq!(scheduled.decode_requests.len(), 1);
            assert_eq!(
                scheduled.decode_requests[0].num_tokens, expected,
                "backend={backend:?}, loaded={loaded}, enabled={enabled}"
            );
        }
    }

    /// Qwen3.8 CUDA graph decode without MTP reports `(8, true, false)`
    /// (`speculative_decode_profile`; pinned by the model's own test). Trace
    /// the continuous grant with production chat settings: an exact-solo
    /// streaming or interactive row keeps the whole 8-token quantum after its
    /// soft SLA has passed, and the same row without the sustained flag
    /// collapses to one token.
    #[test]
    fn qwen38_graph_decode_quantum_is_granted_past_the_soft_sla() {
        for workload in [WorkloadClass::Streaming, WorkloadClass::Interactive] {
            for (sustained, expected) in [(true, 8), (false, 1)] {
                let mut scheduler = Scheduler::new(SchedulerConfig {
                    max_batch_size: 4,
                    max_tokens_per_step: 64,
                    min_tokens_per_step: 1,
                    policy: SchedulingPolicy::FCFS,
                    enable_chunked_prefill: false,
                    enable_adaptive_batching: false,
                    ..Default::default()
                });
                let id = format!("qwen38-graph-quantum-{workload:?}-{sustained}");
                let mut request = build_request(TaskType::Chat, &id, Priority::Normal);
                request.workload_class = workload;
                request.params.max_tokens = 64;
                assert!(scheduler.add_request(&request));
                let epoch = scheduler.get_sequence_id(&id).unwrap();
                let mut profile =
                    ExecutionProfile::fail_closed(BackendKind::Cuda, None, ExecutionMode::Sequence);
                profile.prefill = PrefillMode::Full;
                profile.incremental_decode = true;
                profile.decode_batch = NativeBatchMode::Continuous;
                profile.preferred_decode_tokens = 8;
                profile.sustained_decode_quantum = sustained;
                profile.speculative_decode_batch = false;
                profile.resolved_from_loaded_model = true;
                assert!(scheduler
                    .update_execution_profile(&SessionKey::new(id.clone(), epoch), &profile));
                assert_eq!(scheduler.schedule().prefill_requests.len(), 1);
                scheduler.update_after_step(&id, request.num_prompt_tokens(), 1, 1.0);
                scheduler.requests.get_mut(&id).unwrap().deadline_at =
                    Instant::now() - Duration::from_millis(750);
                let scheduled = scheduler.schedule();
                assert_eq!(scheduled.decode_requests.len(), 1);
                assert_eq!(
                    scheduled.decode_requests[0].num_tokens, expected,
                    "workload={workload:?}, sustained={sustained}"
                );
            }
        }
    }

    #[test]
    fn sustained_cuda_quantum_yields_to_peers_and_respects_output_and_hard_deadline() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 4,
            max_tokens_per_step: 32,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let id = "sustained-peer-fairness".to_string();
        let mut request = build_request(TaskType::Chat, &id, Priority::Normal);
        request.params.max_tokens = 5;
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&id).unwrap();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cuda, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Full;
        profile.incremental_decode = true;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.preferred_decode_tokens = 4;
        profile.sustained_decode_quantum = true;
        profile.resolved_from_loaded_model = true;
        assert!(scheduler.update_execution_profile(&SessionKey::new(id.clone(), epoch), &profile));
        assert_eq!(scheduler.schedule().prefill_requests.len(), 1);
        scheduler.update_after_step(&id, request.num_prompt_tokens(), 1, 1.0);
        scheduler.requests.get_mut(&id).unwrap().deadline_at =
            Instant::now() - Duration::from_secs(2);
        assert_eq!(scheduler.schedule().decode_requests[0].num_tokens, 4);

        let peer = build_request(TaskType::Chat, "sustained-peer", Priority::Normal);
        assert!(scheduler.add_request(&peer));
        let peer_epoch = scheduler.get_sequence_id(&peer.id).unwrap();
        let mut peer_profile = profile.clone();
        peer_profile.prefill = PrefillMode::Incremental;
        assert!(scheduler.update_execution_profile(
            &SessionKey::new(peer.id.clone(), peer_epoch),
            &peer_profile,
        ));
        let scheduled = scheduler.schedule();
        assert_eq!(
            scheduled.prefill_requests.len(),
            1,
            "waiting peer must receive service"
        );
        assert_eq!(scheduled.decode_requests[0].num_tokens, 1);
        scheduler.update_after_step(&peer.id, peer.num_prompt_tokens(), 1, 1.0);
        let scheduled = scheduler.schedule();
        assert!(
            scheduled
                .decode_requests
                .iter()
                .all(|row| row.num_tokens == 1),
            "multiple active sequences must retain single-token fairness"
        );
        scheduler.finish_request(&peer.id);
        scheduler.update_after_step(&id, 3, 3, 1.0);
        assert_eq!(
            scheduler.schedule().decode_requests[0].num_tokens,
            1,
            "the last output token caps a larger preferred quantum"
        );
        scheduler.requests.get_mut(&id).unwrap().hard_deadline =
            Some(Instant::now() - Duration::from_millis(1));
        let scheduled = scheduler.schedule();
        assert!(scheduled.decode_requests.is_empty());
        assert_eq!(scheduled.expired_requests.len(), 1);
    }

    #[test]
    fn fcfs_prefill_preserves_head_order_without_fake_capacity_pressure() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 32,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let big_id = "big-head".to_string();
        let mut big = EngineCoreRequest::tts("big prompt");
        big.id = big_id.clone();
        big.prompt_tokens = vec![1; 12];
        scheduler.add_request(&big);

        let small_id = "small-tail".to_string();
        let mut small = EngineCoreRequest::tts("small prompt");
        small.id = small_id.clone();
        small.prompt_tokens = vec![2; 4];
        scheduler.add_request(&small);

        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.prefill_requests.len(), 1);
        assert_eq!(
            scheduled.prefill_requests[0].request_id, big_id,
            "FCFS must not skip the queue head based on disconnected KV capacity"
        );
        assert_eq!(
            scheduler.get_status(&small_id),
            Some(RequestStatus::Waiting)
        );
    }

    #[test]
    fn external_paged_decode_uses_capability_authoritative_state() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request = build_request(TaskType::Chat, "managed-decode", Priority::Normal);
        let request_id = request.id.clone();
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request_id).expect("epoch");
        let session = SessionKey::new(request_id.clone(), epoch);
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.cache_mode = CacheMode::ExternalPaged;
        assert!(scheduler.update_execution_profile(&session, &profile));

        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&request_id, 1, 0, 1.0);

        let decode = scheduler.schedule();
        assert_eq!(decode.decode_requests.len(), 1);
    }

    #[test]
    fn cacheless_sequences_schedule_without_block_projection() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let request_id = "cacheless-capability-cache".to_string();
        let request = build_request(TaskType::Chat, &request_id, Priority::Normal);
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request_id).expect("epoch");
        let session = SessionKey::new(request_id.clone(), epoch);
        let profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        assert!(scheduler.update_execution_profile(&session, &profile));

        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&request_id, 1, 0, 1.0);

        let decode = scheduler.schedule();
        assert_eq!(decode.decode_requests.len(), 1);
    }

    #[test]
    fn external_paged_prefill_admission_is_scheduler_metadata_only() {
        let config = SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 32,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let req1_id = "prefix-source".to_string();
        let mut req1 = EngineCoreRequest::tts("prefix source");
        req1.id = req1_id.clone();
        req1.prompt_tokens = vec![10, 11, 12, 13];
        scheduler.add_request(&req1);
        allow_external_paged(&mut scheduler, &req1_id);

        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests.len(), 1);
        scheduler.update_after_step(&req1_id, 4, 0, 1.0);
        scheduler.finish_request(&req1_id);

        let req2_id = "prefix-reuser".to_string();
        let mut req2 = EngineCoreRequest::tts("prefix reuser");
        req2.id = req2_id.clone();
        req2.prompt_tokens = vec![10, 11, 12, 13];
        scheduler.add_request(&req2);
        allow_external_paged(&mut scheduler, &req2_id);

        let second = scheduler.schedule();
        assert!(
            second
                .prefill_requests
                .iter()
                .any(|entry| entry.request_id == req2_id),
            "managed prefill admission must not depend on a scheduler cache projection"
        );
    }

    #[test]
    fn test_decode_quanta_can_schedule_multiple_tokens_per_step() {
        let config = SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            enable_decode_quanta: true,
            max_decode_tokens_per_request: 4,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        let request_id = "decode-quanta".to_string();
        let mut request = EngineCoreRequest::tts("hello");
        request.id = request_id.clone();
        request.prompt_tokens = vec![1];
        scheduler.add_request(&request);

        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests.len(), 1);
        scheduler.update_after_step(&request_id, 1, 1, 1.0);

        let second = scheduler.schedule();
        assert_eq!(second.decode_requests.len(), 1);
        assert_eq!(
            second.decode_requests[0].num_tokens, 4,
            "decode quanta should grant multi-token decode when queue pressure is low"
        );
    }

    #[test]
    fn model_preferred_decode_quantum_works_with_global_quanta_disabled() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            enable_adaptive_batching: false,
            enable_decode_quanta: false,
            ..Default::default()
        });
        let request_id = "model-preferred-decode-quantum".to_string();
        let mut request = EngineCoreRequest::tts("hello");
        request.id = request_id.clone();
        request.prompt_tokens = vec![1];
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request_id).expect("epoch");
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.preferred_decode_tokens = 4;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new(request_id.clone(), epoch), &profile));

        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&request_id, 1, 1, 1.0);

        let decode = scheduler.schedule();
        assert_eq!(decode.decode_requests.len(), 1);
        assert_eq!(decode.decode_requests[0].num_tokens, 4);
    }

    #[test]
    fn speculative_quanta_survive_continuous_batches_only_when_opted_in() {
        // DS9.4: two concurrent decodable rows that cannot claim exact-solo
        // keep their MTP quanta in a continuous batch only when the loaded
        // model opted in via its execution profile; otherwise the fairness
        // gates collapse every shared row to one token.
        for (speculative_decode_batch, expected) in [(true, 4usize), (false, 1usize)] {
            let mut scheduler = Scheduler::new(SchedulerConfig {
                max_batch_size: 2,
                max_tokens_per_step: 8,
                min_tokens_per_step: 1,
                enable_adaptive_batching: false,
                enable_decode_quanta: false,
                ..Default::default()
            });
            for name in ["spec-quanta-a", "spec-quanta-b"] {
                let request_id = name.to_string();
                let mut request = EngineCoreRequest::tts("hello");
                request.id = request_id.clone();
                request.prompt_tokens = vec![1];
                assert!(scheduler.add_request(&request));
                allow_incremental_prefill(&mut scheduler, &request_id);
                let epoch = scheduler.get_sequence_id(&request_id).expect("epoch");
                let mut profile =
                    ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
                profile.decode_batch = NativeBatchMode::Continuous;
                profile.max_batch_size = 2;
                profile.preferred_decode_tokens = 4;
                profile.speculative_decode_batch = speculative_decode_batch;
                assert!(scheduler
                    .update_execution_profile(&SessionKey::new(request_id.clone(), epoch), &profile));
            }

            let first = scheduler.schedule();
            assert_eq!(first.prefill_requests.len(), 2);
            for name in ["spec-quanta-a", "spec-quanta-b"] {
                scheduler.update_after_step(&name.to_string(), 1, 1, 1.0);
            }

            let decode = scheduler.schedule();
            assert_eq!(decode.decode_requests.len(), 2);
            assert!(
                decode
                    .decode_requests
                    .iter()
                    .all(|request| request.num_tokens == expected),
                "opted-in={speculative_decode_batch}: expected every shared row to be granted {expected} tokens"
            );
        }
    }

    /// A running row still between its prefill spans holds every decoding
    /// row to one token per quantum, as a waiting request does: a sustained
    /// multi-token quantum would hold each of its spans back by the whole
    /// quantum.
    #[test]
    fn sustained_quanta_drop_to_one_step_while_a_running_row_prefills() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 64,
            min_tokens_per_step: 1,
            enable_adaptive_batching: false,
            enable_decode_quanta: false,
            enable_chunked_prefill: true,
            chunked_prefill_threshold: 32,
            ..Default::default()
        });
        for (name, prompt) in [("quanta-decoder", 1usize), ("quanta-prefiller", 100)] {
            let request_id = name.to_string();
            let mut request = EngineCoreRequest::tts("hello");
            request.id = request_id.clone();
            request.prompt_tokens = vec![1; prompt];
            assert!(scheduler.add_request(&request));
            let epoch = scheduler.get_sequence_id(&request_id).expect("epoch");
            let mut profile =
                ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
            profile.prefill = PrefillMode::Incremental;
            profile.decode_batch = NativeBatchMode::Continuous;
            profile.max_batch_size = 2;
            profile.preferred_decode_tokens = 4;
            profile.sustained_decode_quantum = true;
            profile.speculative_decode_batch = true;
            assert!(scheduler
                .update_execution_profile(&SessionKey::new(request_id.clone(), epoch), &profile));
        }
        let first = scheduler.schedule();
        let spans = first
            .prefill_requests
            .iter()
            .map(|request| (request.request_id.clone(), request.num_tokens))
            .collect::<Vec<_>>();
        assert!(
            spans.contains(&("quanta-decoder".to_string(), 1)),
            "{spans:?}"
        );
        let (_, span) = spans
            .iter()
            .find(|(id, _)| id == "quanta-prefiller")
            .expect("the long prompt starts")
            .clone();
        assert!(span < 100, "{spans:?}");
        scheduler.update_after_step(&"quanta-decoder".to_string(), 1, 1, 1.0);
        scheduler.update_after_step(&"quanta-prefiller".to_string(), span, 0, 1.0);

        let next = scheduler.schedule();
        let decoder = next
            .decode_requests
            .iter()
            .find(|request| request.request_id == "quanta-decoder")
            .expect("the decoder decodes");
        assert_eq!(decoder.num_tokens, 1);
    }

    /// SCH-F2: decode selection never exceeds what the physical dispatches
    /// of one step hold (dispatch limit x width, not the eight scheduler
    /// rows), and equal-priority streams rotate by last service so every
    /// running stream advances.
    #[test]
    fn decode_selection_fills_the_physical_width_and_rotates_streams() {
        for (dispatch_limit, per_step) in [(1usize, 2usize), (2, 4)] {
            let mut scheduler = Scheduler::new(SchedulerConfig {
                max_batch_size: 8,
                physical_dispatch_limit: dispatch_limit,
                ..Default::default()
            });
            let ids = ["rr-0", "rr-1", "rr-2", "rr-3", "rr-4", "rr-5", "rr-6"];
            for id in ids {
                let mut request = EngineCoreRequest::tts("hello");
                request.id = id.to_string();
                request.prompt_tokens = vec![1];
                assert!(scheduler.add_request(&request));
                let epoch = scheduler.get_sequence_id(&request.id).expect("epoch");
                let mut profile =
                    ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
                profile.prefill = PrefillMode::Incremental;
                profile.decode_batch = NativeBatchMode::Continuous;
                profile.max_batch_size = 2;
                assert!(scheduler
                    .update_execution_profile(&SessionKey::new(request.id, epoch), &profile));
            }
            let prefill = scheduler.schedule();
            assert_eq!(prefill.prefill_requests.len(), ids.len());
            for id in ids {
                scheduler.update_after_step(&id.to_string(), 1, 1, 1.0);
            }

            let mut served = HashMap::<RequestId, usize>::new();
            let rounds = ids.len() * 4 / per_step;
            for _ in 0..rounds {
                let step = scheduler.schedule();
                assert!(step.prefill_requests.is_empty());
                assert_eq!(
                    step.decode_requests.len(),
                    per_step,
                    "limit {dispatch_limit}"
                );
                for row in &step.decode_requests {
                    *served.entry(row.request_id.clone()).or_default() += 1;
                    scheduler.update_after_step(
                        &row.request_id,
                        row.num_tokens,
                        row.num_tokens,
                        1.0,
                    );
                }
            }
            for id in ids {
                assert_eq!(
                    served.get(id),
                    Some(&4),
                    "limit {dispatch_limit}: {served:?}"
                );
            }
        }
    }

    #[test]
    fn test_decode_quanta_backs_off_when_multiple_decodes_are_active() {
        let config = SchedulerConfig {
            max_batch_size: 2,
            max_tokens_per_step: 8,
            min_tokens_per_step: 1,
            policy: SchedulingPolicy::FCFS,
            enable_chunked_prefill: false,
            enable_preemption: false,
            enable_adaptive_batching: false,
            enable_decode_quanta: true,
            max_decode_tokens_per_request: 4,
            // Two unbatched decode rows run as two physical dispatches.
            physical_dispatch_limit: 2,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        for request_id in ["decode-a", "decode-b"] {
            let mut request = EngineCoreRequest::tts("hello");
            request.id = request_id.to_string();
            request.prompt_tokens = vec![1];
            scheduler.add_request(&request);
            allow_incremental_prefill(&mut scheduler, request_id);
        }

        let first = scheduler.schedule();
        assert_eq!(first.prefill_requests.len(), 2);
        for request_id in ["decode-a", "decode-b"] {
            scheduler.update_after_step(&request_id.to_string(), 1, 1, 1.0);
        }

        let second = scheduler.schedule();
        assert_eq!(second.decode_requests.len(), 2);
        assert!(second
            .decode_requests
            .iter()
            .all(|request| request.num_tokens == 1));
    }

    #[test]
    fn adaptive_queue_cleanup_is_deterministic_and_bounded() {
        let config = SchedulerConfig {
            enable_adaptive_batching: true,
            enable_preemption: false,
            ..Default::default()
        };
        let mut scheduler = Scheduler::new(config);

        for index in 0..256 {
            let mut request = EngineCoreRequest::tts("same workload");
            request.id = format!("request-{index:03}");
            scheduler.add_request(&request);
        }

        assert_eq!(
            scheduler.select_next_waiting_request().as_deref(),
            Some("request-000")
        );
        for index in 0..256 {
            scheduler.abort_request(&format!("request-{index:03}"));
        }
        assert!(scheduler.waiting_members.is_empty());
        assert!(scheduler.waiting_fcfs.is_empty());
        assert!(scheduler.waiting_priority.is_empty());
    }

    #[test]
    fn explicit_request_deadline_overrides_synthetic_sla() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let deadline = Instant::now() + Duration::from_secs(30);
        let request = EngineCoreRequest::tts("deadline").with_deadline(Some(deadline));
        let request_id = request.id.clone();
        scheduler.add_request(&request);

        assert_eq!(scheduler.requests[&request_id].deadline_at, deadline);
    }

    #[test]
    fn hard_deadlines_expire_in_sequence_order_without_execution() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        for id in ["expired-a", "expired-b"] {
            let mut request = EngineCoreRequest::tts(id)
                .with_deadline(Some(Instant::now() - Duration::from_millis(1)));
            request.id = id.to_string();
            scheduler.add_request(&request);
        }

        let result = scheduler.schedule();

        assert_eq!(
            result
                .expired_requests
                .iter()
                .map(|request| request.request_id.as_str())
                .collect::<Vec<_>>(),
            vec!["expired-a", "expired-b"]
        );
        assert!(!result.has_execution_work());
        assert_eq!(scheduler.waiting_count(), 0);
        assert_eq!(scheduler.running_count(), 0);
    }

    #[test]
    fn synthetic_sla_is_a_soft_priority_signal_not_a_hard_deadline() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let mut request = EngineCoreRequest::tts("soft-sla");
        request.id = "soft-sla".to_string();
        request.prompt_tokens = vec![1];
        scheduler.add_request(&request);
        scheduler.requests.get_mut(&request.id).unwrap().deadline_at =
            Instant::now() - Duration::from_secs(1);

        let result = scheduler.schedule();

        assert!(result.expired_requests.is_empty());
        assert_eq!(result.prefill_requests.len(), 1);
    }

    #[test]
    fn expiring_running_request_waits_for_exact_cleanup_before_id_reuse() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let mut request = EngineCoreRequest::tts("running-deadline");
        request.id = "running-deadline".to_string();
        request.prompt_tokens = vec![1];
        scheduler.add_request(&request);
        assert_eq!(scheduler.schedule().prefill_requests.len(), 1);
        scheduler
            .requests
            .get_mut(&request.id)
            .unwrap()
            .hard_deadline = Some(Instant::now() - Duration::from_millis(1));

        let result = scheduler.schedule();

        assert_eq!(result.expired_requests.len(), 1);
        assert_eq!(scheduler.running_count(), 0);
        let session = result.expired_requests[0].session_key();
        assert_eq!(
            scheduler.pending_expired_cleanup_sessions(),
            vec![session.clone()]
        );
        let stale = SessionKey::new(session.request_id.clone(), session.epoch + 1);
        assert!(!scheduler.confirm_expired_session_cleanup(&stale));
        assert!(!scheduler.add_request(&request));

        assert!(scheduler.confirm_expired_session_cleanup(&session));
        assert!(scheduler.pending_expired_cleanup_sessions().is_empty());
        assert!(scheduler.add_request(&request));
    }

    #[test]
    fn terminal_release_requires_exact_cleanup_and_delivery_before_id_reuse() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let request = build_request(TaskType::Chat, "terminal-fence", Priority::Normal);
        assert!(scheduler.add_request(&request));
        let epoch = scheduler.get_sequence_id(&request.id).unwrap();
        let session = SessionKey::new(request.id.clone(), epoch);
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_release_safe = true;
        assert!(scheduler.update_execution_profile(&session, &profile));
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.prefill_requests.len(), 1);

        assert_eq!(
            scheduler.begin_terminal_release(&session, TerminalReleaseCause::Completed),
            BeginTerminalRelease::Started {
                confirmation_required: true,
            }
        );
        assert!(!scheduler.add_request(&request));
        let stale = SessionKey::new(request.id.clone(), session.epoch + 1);
        assert!(!scheduler.confirm_session_release(&stale));
        assert!(!scheduler.mark_terminal_delivered(&stale));

        assert!(scheduler.mark_terminal_delivered(&session));
        assert!(!scheduler.add_request(&request));
        assert!(scheduler.confirm_session_release(&session));
        assert!(scheduler.add_request(&request));
    }

    #[test]
    fn weighted_fair_policy_gives_background_bounded_service() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 1,
            policy: SchedulingPolicy::WeightedFair,
            ..Default::default()
        });
        for index in 0..8 {
            let mut request = EngineCoreRequest::tts("realtime");
            request.id = format!("realtime-{index}");
            request.prompt_tokens = vec![1];
            request.workload_class = WorkloadClass::Realtime;
            scheduler.add_request(&request);
        }
        let mut background = EngineCoreRequest::tts("background");
        background.id = "background".to_string();
        background.prompt_tokens = vec![1];
        background.workload_class = WorkloadClass::Background;
        scheduler.add_request(&background);

        let mut selected = Vec::new();
        for _ in 0..3 {
            let result = scheduler.schedule();
            let request_id = result.prefill_requests[0].request_id.clone();
            selected.push(request_id.clone());
            scheduler.finish_request(&request_id);
        }

        assert!(selected.iter().any(|id| id == "background"));
    }

    #[test]
    fn newly_active_class_starts_at_the_served_classes_virtual_time() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            policy: SchedulingPolicy::WeightedFair,
            enable_adaptive_batching: false,
            ..Default::default()
        });
        let mut interactive = build_request(TaskType::Chat, "interactive", Priority::Normal);
        interactive.workload_class = WorkloadClass::Interactive;
        interactive.params.max_tokens = 1_000;
        scheduler.add_request(&interactive);
        assert_eq!(scheduler.schedule().prefill_requests.len(), 1);
        scheduler.update_after_step(&interactive.id, 1, 0, 1.0);
        // An hour of interactive traffic.
        scheduler
            .class_service
            .insert(WorkloadClass::Interactive, 6_000_000);
        assert_eq!(scheduler.schedule().decode_requests.len(), 1);

        let mut background = build_request(TaskType::Chat, "background", Priority::Normal);
        background.workload_class = WorkloadClass::Background;
        background.params.max_tokens = 1_000;
        scheduler.add_request(&background);
        let admitted = scheduler.schedule();
        assert_eq!(admitted.prefill_requests[0].request_id, background.id);
        scheduler.update_after_step(&background.id, 1, 0, 1.0);

        let mut served = HashMap::<RequestId, usize>::new();
        for _ in 0..14 {
            let step = scheduler.schedule();
            assert_eq!(step.decode_requests.len(), 1);
            *served
                .entry(step.decode_requests[0].request_id.clone())
                .or_default() += 1;
        }
        // Weights 6:1 share the slot; history accrued while background was
        // idle buys it nothing.
        assert!(served.get(&background.id).copied().unwrap_or(0) >= 1);
        assert!(served.get(&interactive.id).copied().unwrap_or(0) >= 11);
    }

    #[test]
    fn tenant_fairness_prevents_request_count_from_buying_prefill_share() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            ..Default::default()
        });
        for index in 0..7 {
            let mut request =
                build_request(TaskType::TTS, &format!("flood-{index}"), Priority::High);
            request.tenant_key = Some([1; 32]);
            scheduler.add_request(&request);
        }
        let mut peer = build_request(TaskType::TTS, "peer", Priority::Low);
        peer.tenant_key = Some([2; 32]);
        scheduler.add_request(&peer);
        let first = scheduler.schedule().prefill_requests.remove(0);
        assert!(first.request_id.starts_with("flood-"));
        scheduler.finish_request(&first.request_id);
        let second = scheduler.schedule().prefill_requests.remove(0);
        assert_eq!(second.request_id, "peer");
        scheduler.finish_request(&peer.id);
        assert!(!scheduler
            .tenant_service
            .contains_key(&(WorkloadClass::Online, Some([2; 32]))));
    }

    #[test]
    fn tenant_fairness_forms_decode_batches_across_tenants() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 8,
            max_tokens_per_step: 32,
            ..Default::default()
        });
        for index in 0..8 {
            let mut request =
                build_request(TaskType::TTS, &format!("row-{index}"), Priority::Normal);
            request.tenant_key = Some([if index == 7 { 2 } else { 1 }; 32]);
            scheduler.add_request(&request);
        }
        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 8);
        for row in prefill.prefill_requests {
            scheduler.update_after_step(&row.request_id, row.num_tokens, 0, 1.0);
        }
        for tenant in scheduler.tenant_service.values_mut() {
            tenant.units = 0;
            tenant.last_selected = scheduler.next_plan_id;
        }
        scheduler.config.max_batch_size = 2;
        let decode = scheduler.schedule();
        assert_eq!(decode.decode_requests.len(), 2);
        assert!(decode
            .decode_requests
            .iter()
            .any(|row| row.request_id == "row-7"));
    }

    #[test]
    fn tenant_codec_work_is_charged_by_frames_and_refunded_if_unexecuted() {
        let mut scheduler = Scheduler::new(SchedulerConfig {
            max_batch_size: 1,
            max_tokens_per_step: 8,
            ..Default::default()
        });
        let mut request = build_request(TaskType::TTS, "codec-tenant", Priority::Normal);
        request.tenant_key = Some([3; 32]);
        scheduler.add_request(&request);
        let prefill = scheduler.schedule().prefill_requests.remove(0);
        scheduler.update_after_step(&request.id, prefill.num_tokens, 0, 1.0);
        scheduler
            .request_sequence_audio_decode(&request.id, 16)
            .unwrap();
        let key = (request.workload_class, request.tenant_key);
        let before = scheduler.tenant_service[&key].units;
        // Repeated output-credit waits must not accumulate codec service.
        // Core refunds once under its active-plan fence before each deferral.
        for _ in 0..3 {
            let codec = scheduler.schedule().decode_requests.remove(0);
            assert_eq!(scheduler.tenant_service[&key].units - before, 16);
            scheduler.update_after_step(&request.id, 0, 0, 1.0);
            assert!(scheduler.refund_unexecuted_service(
                &codec.session_key(),
                Scheduler::service_units_for_work(codec.num_tokens, &codec.work),
            ));
            scheduler.defer_audio_output(&request.id, 16).unwrap();
            assert_eq!(scheduler.tenant_service[&key].units, before);
            scheduler
                .requests
                .get_mut(&request.id)
                .unwrap()
                .retry_not_before = Some(Instant::now() + Duration::from_secs(60));
            assert!(scheduler.schedule().decode_requests.is_empty());
            scheduler
                .requests
                .get_mut(&request.id)
                .unwrap()
                .retry_not_before = None;
        }
        let codec = scheduler.schedule().decode_requests.remove(0);
        assert_eq!(scheduler.tenant_service[&key].units - before, 16);
        let units = Scheduler::service_units_for_work(codec.num_tokens, &codec.work);
        assert!(scheduler.refund_unexecuted_service(&codec.session_key(), units));
        assert_eq!(scheduler.tenant_service[&key].units, before);
        let stale = SessionKey::new(request.id.clone(), codec.sequence_id + 1);
        assert!(!scheduler.refund_unexecuted_service(&stale, units));
        scheduler.abort_request(&request.id);
        assert!(scheduler.tenant_service.is_empty());
    }

    #[test]
    fn tenant_age_bounds_cost_catchup_and_new_tenants_start_at_service_floor() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default());
        let mut a = build_request(TaskType::TTS, "a", Priority::Normal);
        a.tenant_key = Some([1; 32]);
        scheduler.add_request(&a);
        scheduler.refresh_tenant_service();
        scheduler.record_scheduled_service(&a.id, 100);
        let mut b = build_request(TaskType::TTS, "b", Priority::Normal);
        b.tenant_key = Some([2; 32]);
        scheduler.add_request(&b);
        scheduler.refresh_tenant_service();
        assert_eq!(
            scheduler.tenant_service[&(b.workload_class, b.tenant_key)].units,
            100
        );
        scheduler.next_plan_id = 100;
        let old = scheduler
            .tenant_service
            .get_mut(&(b.workload_class, b.tenant_key))
            .unwrap();
        old.units = 10_000;
        old.last_selected = 1;
        scheduler
            .tenant_service
            .get_mut(&(a.workload_class, a.tenant_key))
            .unwrap()
            .last_selected = 100;
        assert_eq!(
            scheduler.compare_tenant_service_with(&scheduler.tenant_service, &b.id, &a.id),
            Ordering::Less
        );
    }

    #[test]
    fn production_defaults_only_enable_physically_enforced_features() {
        let config = SchedulerConfig::default();
        assert_eq!(config.policy, SchedulingPolicy::WeightedFair);
        assert!(!config.enable_chunked_prefill);
        assert!(!config.enable_preemption);
        assert!(!config.enable_adaptive_batching);
        assert!(!config.enable_power_adaptive);
        assert!(!config.enable_decode_quanta);
    }

    #[test]
    fn committed_sequence_finalization_is_scheduled_as_a_distinct_cache_free_stage() {
        let mut scheduler = small_scheduler();
        let request = build_request(TaskType::TTS, "tts-finalize", Priority::Normal);
        assert!(scheduler.add_request(&request));
        let prefill = scheduler.schedule();
        assert_eq!(prefill.prefill_requests.len(), 1);
        scheduler.update_after_step(&request.id, request.num_prompt_tokens(), 0, 1.0);
        scheduler
            .request_sequence_finalize(&request.id)
            .expect("committed sequence can finalize");

        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 1);
        let row = &scheduled.decode_requests[0];
        assert_eq!(row.request_id, request.id);
        assert_eq!(row.num_tokens, 1);
        assert!(matches!(
            row.work,
            WorkUnit::SequenceFinalize {
                max_output_steps: 1
            }
        ));
        assert!(scheduler.schedule().decode_requests.is_empty());

        let session = row.session_key();
        assert!(scheduler.release_execution_quantum_for_retry(&session));
        let retry = scheduler.schedule();
        assert_eq!(retry.decode_requests.len(), 1);
        assert!(matches!(
            retry.decode_requests[0].work,
            WorkUnit::SequenceFinalize { .. }
        ));
    }

    fn two_ready_audio_requests() -> (Scheduler, EngineCoreRequest, EngineCoreRequest) {
        let mut scheduler = small_scheduler();
        scheduler.config.max_tokens_per_step = 128;
        let first = build_request(TaskType::TTS, "audio-first", Priority::Normal);
        let second = build_request(TaskType::TTS, "audio-second", Priority::Normal);
        for request in [&first, &second] {
            assert!(scheduler.add_request(request));
        }
        let prefill = scheduler.schedule().prefill_requests;
        assert_eq!(prefill.len(), 2);
        for row in prefill {
            scheduler.update_after_step(&row.request_id, row.num_tokens, 0, 1.0);
        }
        scheduler.config.max_batch_size = 1;
        (scheduler, first, second)
    }

    #[test]
    fn blocked_audio_output_defers_without_advancing_tokens_or_stalling_healthy_ar() {
        let (mut scheduler, blocked, healthy) = two_ready_audio_requests();
        scheduler
            .request_sequence_audio_decode(&blocked.id, 4)
            .unwrap();
        let row = scheduler.schedule().decode_requests.remove(0);
        assert_eq!(row.request_id, blocked.id);
        scheduler.update_after_step(&blocked.id, 0, 0, 1.0);
        let before = scheduler.get_running_info(&blocked.id).unwrap();
        scheduler.defer_audio_output(&blocked.id, 4).unwrap();
        // Extend the wait in this deterministic test; production uses five ms.
        scheduler
            .requests
            .get_mut(&blocked.id)
            .unwrap()
            .retry_not_before = Some(Instant::now() + Duration::from_secs(1));
        let row = scheduler.schedule().decode_requests.remove(0);
        assert_eq!(row.request_id, healthy.id);
        assert!(matches!(row.work, WorkUnit::SequenceStep { .. }));
        assert_eq!(scheduler.get_running_info(&blocked.id).unwrap(), before);
        assert_eq!(scheduler.running[&blocked.id].audio_decode_pending, Some(4));
    }

    #[test]
    fn audio_rows_rotate_and_sustained_codec_work_preserves_ar_progress() {
        let (mut scheduler, first, second) = two_ready_audio_requests();
        for request in [&first, &second] {
            scheduler
                .request_sequence_audio_decode(&request.id, 4)
                .unwrap();
        }
        let served = scheduler.schedule().decode_requests.remove(0);
        scheduler.update_after_step(&served.request_id, 0, 0, 1.0);
        scheduler
            .request_sequence_audio_decode(&served.request_id, 4)
            .unwrap();
        assert_ne!(
            scheduler.schedule().decode_requests[0].request_id,
            served.request_id
        );

        // Codec and AR rows fit the width together, but form separate lanes:
        // the core launches the codec lane and defers AR. Only committed
        // codec-only transactions build the debt that reserves AR service.
        let (mut scheduler, codec, ar) = two_ready_audio_requests();
        scheduler.config.max_batch_size = 2;
        scheduler
            .request_sequence_audio_decode(&codec.id, 4)
            .unwrap();
        for _ in 0..4 {
            let step = scheduler.schedule();
            assert_eq!(step.decode_requests.len(), 2);
            let row = &step.decode_requests[0];
            assert_eq!(row.request_id, codec.id);
            assert!(matches!(row.work, WorkUnit::SequenceAudioDecode { .. }));
            scheduler.release_unexecuted_quantum(&step.decode_requests[1]);
            scheduler.update_after_step(&codec.id, 0, 0, 1.0);
            scheduler
                .record_committed_decode_service(&[(&row.request_id, &row.work)], Duration::ZERO);
            scheduler
                .request_sequence_audio_decode(&codec.id, 4)
                .unwrap();
        }
        let reserved = scheduler.schedule();
        assert!(reserved
            .decode_requests
            .iter()
            .all(|row| matches!(row.work, WorkUnit::SequenceStep { .. })));
        assert!(reserved
            .decode_requests
            .iter()
            .any(|row| row.request_id == ar.id));

        let (mut scheduler, high, low) = two_ready_audio_requests();
        scheduler.running.get_mut(&high.id).unwrap().priority = Priority::High;
        for request in [&high, &low] {
            scheduler
                .request_sequence_audio_decode(&request.id, 4)
                .unwrap();
        }
        let mut low_served = false;
        for _ in 0..9 {
            let row = scheduler.schedule().decode_requests.remove(0);
            if row.request_id == low.id {
                low_served = true;
                break;
            }
            scheduler.update_after_step(&row.request_id, 0, 0, 1.0);
            scheduler
                .request_sequence_audio_decode(&row.request_id, 4)
                .unwrap();
        }
        assert!(low_served, "aging must prevent priority starvation");
    }

    #[test]
    fn a_long_codec_transaction_reserves_the_next_for_ar_decode() {
        // One Chatterbox acoustic unit can run for half a second: a ready AR
        // row waits through at most the time budget, not four such units.
        let (mut scheduler, codec, ar) = two_ready_audio_requests();
        scheduler.config.max_batch_size = 2;
        let serve_codec = |scheduler: &mut Scheduler, elapsed| {
            scheduler
                .request_sequence_audio_decode(&codec.id, 4)
                .unwrap();
            let step = scheduler.schedule();
            let row = &step.decode_requests[0];
            assert_eq!(row.request_id, codec.id);
            assert!(matches!(row.work, WorkUnit::SequenceAudioDecode { .. }));
            for deferred in &step.decode_requests[1..] {
                scheduler.release_unexecuted_quantum(deferred);
            }
            scheduler.update_after_step(&codec.id, 0, 0, 1.0);
            scheduler.record_committed_decode_service(&[(&row.request_id, &row.work)], elapsed);
        };

        serve_codec(&mut scheduler, AUDIO_ONLY_TIME_BUDGET / 2);
        serve_codec(&mut scheduler, AUDIO_ONLY_TIME_BUDGET / 2);
        scheduler
            .request_sequence_audio_decode(&codec.id, 4)
            .unwrap();
        let reserved = scheduler.schedule();
        assert!(reserved
            .decode_requests
            .iter()
            .all(|row| matches!(row.work, WorkUnit::SequenceStep { .. })));
        let row = reserved
            .decode_requests
            .iter()
            .find(|row| row.request_id == ar.id)
            .expect("the AR row is served once the budget is spent");
        scheduler.update_after_step(&ar.id, 0, 1, 1.0);
        scheduler.record_committed_decode_service(&[(&row.request_id, &row.work)], Duration::ZERO);
        assert_eq!(scheduler.debts.audio_only_steps_with_ready_decode, 0);
        assert_eq!(
            scheduler.debts.audio_only_time_with_ready_decode,
            Duration::ZERO
        );
    }

    #[test]
    fn committed_audio_decode_retries_without_advancing_tokens_then_resumes() {
        let mut scheduler = small_scheduler();
        let mut request = build_request(TaskType::TTS, "tts-audio", Priority::Normal);
        request.params.max_tokens = 2;
        assert!(scheduler.add_request(&request));
        assert!(scheduler
            .request_sequence_audio_decode(&request.id, 4)
            .is_err());
        scheduler.schedule();
        scheduler.update_after_step(&request.id, request.num_prompt_tokens(), 1, 1.0);
        let before = scheduler.get_running_info(&request.id).unwrap();
        scheduler
            .request_sequence_audio_decode(&request.id, 1)
            .unwrap();
        let row = scheduler.schedule().decode_requests.remove(0);
        assert!(matches!(
            row.work,
            WorkUnit::SequenceAudioDecode { max_frames: 1 }
        ));
        assert!(scheduler.schedule().decode_requests.is_empty());
        assert!(scheduler.release_execution_quantum_for_retry(&row.session_key()));
        let retry = scheduler.schedule().decode_requests.remove(0);
        assert_eq!(retry.work, row.work);
        scheduler.update_after_step(&request.id, 0, 0, 1.0);
        assert_eq!(scheduler.get_running_info(&request.id).unwrap(), before);
        let resumed = scheduler.schedule().decode_requests.remove(0);
        assert!(matches!(resumed.work, WorkUnit::SequenceStep { .. }));
        scheduler.update_after_step(&request.id, 1, 1, 1.0);
        // The last audio chunk remains schedulable at the generation ceiling.
        scheduler
            .request_sequence_audio_decode(&request.id, 1)
            .unwrap();
        assert!(matches!(
            scheduler.schedule().decode_requests[0].work,
            WorkUnit::SequenceAudioDecode { .. }
        ));
        scheduler.update_after_step(&request.id, 0, 0, 1.0);
        scheduler.request_sequence_finalize(&request.id).unwrap();
        assert!(matches!(
            scheduler.schedule().decode_requests[0].work,
            WorkUnit::SequenceFinalize { .. }
        ));
    }

    #[test]
    fn sequence_finalization_cannot_bypass_uncommitted_prefill() {
        let mut scheduler = small_scheduler();
        let request = build_request(TaskType::TTS, "tts-finalize-early", Priority::Normal);
        assert!(scheduler.add_request(&request));
        assert!(scheduler.request_sequence_finalize(&request.id).is_err());
    }

    /// A scheduler whose models decode `width` rows a dispatch, with room
    /// for every prompt of a test in one step.
    fn reserve_scheduler(reserve: Option<usize>, policy: SchedulingPolicy) -> Scheduler {
        Scheduler::new(SchedulerConfig {
            max_batch_size: 16,
            max_tokens_per_step: 1024,
            policy,
            realtime_row_reserve: reserve,
            ..Default::default()
        })
    }

    /// Add a one-token request of `class` whose loaded model decodes
    /// `width` rows a dispatch.
    fn add_classed(scheduler: &mut Scheduler, id: &str, class: WorkloadClass, width: usize) {
        let mut request = build_request(TaskType::TTS, id, Priority::Normal);
        request.workload_class = class;
        add_with_width(scheduler, request, width);
    }

    /// Add a Streaming request as [`add_classed`] does, and return the
    /// pacing its caller would drive.
    fn add_paceable_stream(scheduler: &mut Scheduler, id: &str, width: usize) -> StreamPacing {
        let mut request = build_request(TaskType::TTS, id, Priority::Normal);
        request.workload_class = WorkloadClass::Streaming;
        let pacing = StreamPacing::default();
        request.stream_pacing = Some(pacing.clone());
        add_with_width(scheduler, request, width);
        pacing
    }

    fn add_with_width(scheduler: &mut Scheduler, mut request: EngineCoreRequest, width: usize) {
        request.model_variant = Some(ModelVariant::Kokoro82M);
        assert!(scheduler.add_request(&request));
        let epoch = scheduler
            .get_sequence_id(&request.id)
            .expect("request epoch");
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.max_batch_size = width;
        assert!(scheduler.update_execution_profile(&SessionKey::new(request.id, epoch), &profile));
    }

    /// Schedule until no new request starts, committing every row, and
    /// return the requests that started, in order.
    fn admit_all(scheduler: &mut Scheduler) -> Vec<String> {
        let mut started = Vec::new();
        loop {
            let scheduled = scheduler.schedule();
            let before = started.len();
            for row in &scheduled.prefill_requests {
                scheduler.update_after_step(&row.request_id, row.num_tokens, 0, 1.0);
                if !started.contains(&row.request_id) {
                    started.push(row.request_id.clone());
                }
            }
            for row in &scheduled.decode_requests {
                scheduler.update_after_step(&row.request_id, 0, row.num_tokens, 1.0);
            }
            if started.len() == before {
                return started;
            }
        }
    }

    fn running_of(scheduler: &Scheduler, class: WorkloadClass) -> usize {
        scheduler
            .running
            .keys()
            .filter(|request_id| scheduler.requests[*request_id].workload_class == class)
            .count()
    }

    /// End the live-demand hold of every lane, as 30 idle seconds would.
    fn lapse_live_demand(scheduler: &mut Scheduler) {
        for demand in scheduler.live_demand.lanes().values_mut() {
            demand.until = Instant::now();
        }
    }

    /// P2.2: batch work that runs outside the scheduler is told to give
    /// the device up between its units of work only while its lane has
    /// live demand, and only when it is Batch or Background work.
    #[test]
    fn batch_work_yields_only_on_a_lane_with_live_demand() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        let board = scheduler.live_demand_board();
        assert!(!board.batch_work_yields(None, WorkloadClass::Batch, Instant::now()));

        add_classed(&mut scheduler, "live", WorkloadClass::Streaming, 4);
        let now = Instant::now();
        assert!(board.batch_work_yields(None, WorkloadClass::Batch, now));
        assert!(board.batch_work_yields(None, WorkloadClass::Background, now));
        assert!(!board.batch_work_yields(None, WorkloadClass::Interactive, now));
        assert!(!board.batch_work_yields(None, WorkloadClass::Realtime, now));
        let other_lane = Some(crate::engine::ModelInstanceId::new(77));
        assert!(!board.batch_work_yields(other_lane, WorkloadClass::Batch, now));

        scheduler.finish_request(&"live".to_string());
        lapse_live_demand(&mut scheduler);
        assert!(!board.batch_work_yields(None, WorkloadClass::Batch, Instant::now()));
    }

    /// P2.6: a paced stream draws on the Batch class's share of service and
    /// keeps its own class for everything else; when its pacing ends it
    /// draws on its own class's share again.
    #[test]
    fn a_paced_stream_is_served_from_the_batch_share_until_its_pacing_ends() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        let pacing = add_paceable_stream(&mut scheduler, "stream", 4);
        assert_eq!(admit_all(&mut scheduler), ["stream"]);
        let service = |scheduler: &Scheduler, class: WorkloadClass| {
            scheduler.class_service.get(&class).copied().unwrap_or(0)
        };
        let streaming_service = service(&scheduler, WorkloadClass::Streaming);
        let batch_service = service(&scheduler, WorkloadClass::Batch);

        pacing.pace_until(Instant::now() + Duration::from_secs(60));
        let scheduled = scheduler.schedule();
        assert_eq!(scheduled.decode_requests.len(), 1);
        let metadata = &scheduler.requests["stream"];
        assert!(metadata.paced);
        assert_eq!(metadata.workload_class, WorkloadClass::Streaming);
        let charged = service(&scheduler, WorkloadClass::Batch);
        assert!(charged > batch_service);
        assert_eq!(
            service(&scheduler, WorkloadClass::Streaming),
            streaming_service
        );
        // Unexecuted service goes back to the class that was charged.
        let row = &scheduled.decode_requests[0];
        assert!(scheduler.refund_unexecuted_service(&row.session_key(), row.num_tokens));
        let refunded = service(&scheduler, WorkloadClass::Batch);
        assert!(refunded < charged);

        pacing.pace_until(Instant::now());
        assert_eq!(scheduler.schedule().decode_requests.len(), 1);
        assert!(!scheduler.requests["stream"].paced);
        assert!(service(&scheduler, WorkloadClass::Streaming) > streaming_service);
        assert_eq!(service(&scheduler, WorkloadClass::Batch), refunded);
    }

    /// P2.6: a paced stream is already running, so the real-time reserve
    /// neither holds it nor counts it as batch work, and its deadline is
    /// untouched. It is not live demand: the lane's hold lapses under it
    /// and returns when its pacing ends.
    #[test]
    fn a_paced_stream_is_outside_the_reserve_and_is_not_live_demand() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        let pacing = add_paceable_stream(&mut scheduler, "stream", 4);
        let deadlines = |scheduler: &Scheduler| {
            let metadata = &scheduler.requests["stream"];
            (metadata.deadline_at, metadata.hard_deadline)
        };
        let admitted_deadlines = deadlines(&scheduler);
        pacing.pace_until(Instant::now() + Duration::from_secs(60));
        for index in 0..4 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }
        // Its arrival was live demand: four rows reserve one, and the
        // paced stream takes none of the three that batch work may hold.
        let started = admit_all(&mut scheduler);
        assert!(started.contains(&"stream".to_string()));
        assert!(scheduler.requests["stream"].paced);
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 3);
        assert_eq!(deadlines(&scheduler), admitted_deadlines);

        lapse_live_demand(&mut scheduler);
        assert_eq!(admit_all(&mut scheduler), ["batch-3"]);
        assert!(scheduler.live_demand.lanes().is_empty());

        pacing.pace_until(Instant::now());
        scheduler.schedule();
        assert!(!scheduler.live_demand.lanes().is_empty());
    }

    /// P2.6: pacing a stream whose request has finished changes nothing.
    #[test]
    fn pacing_a_finished_request_changes_nothing() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        let pacing = add_paceable_stream(&mut scheduler, "stream", 4);
        add_classed(&mut scheduler, "other", WorkloadClass::Interactive, 4);
        assert_eq!(admit_all(&mut scheduler).len(), 2);
        scheduler.finish_request(&"stream".to_string());

        pacing.pace_until(Instant::now() + Duration::from_secs(60));
        assert_eq!(scheduler.schedule().decode_requests.len(), 1);
        assert!(!scheduler.requests.contains_key("stream"));
        assert!(scheduler.requests.values().all(|metadata| !metadata.paced));
        assert!(!scheduler.class_service.contains_key(&WorkloadClass::Batch));
    }

    /// P2.5: a Realtime or Streaming stream that runs outside the scheduler
    /// is live demand on its lane like an engine stream: batch requests of
    /// the lane start only below the reserve limit and batch work outside
    /// the scheduler yields, until the hold lapses. A stream of another
    /// class, or on another lane, records nothing.
    #[test]
    fn a_direct_stream_is_live_demand_on_its_lane() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        let board = scheduler.live_demand_board();
        let other_lane = Some(crate::engine::ModelInstanceId::new(77));
        let now = Instant::now();
        for class in [
            WorkloadClass::Interactive,
            WorkloadClass::Batch,
            WorkloadClass::Background,
        ] {
            board.note_direct_stream(None, ModelVariant::Kokoro82M, class, now);
        }
        board.note_direct_stream(
            other_lane,
            ModelVariant::Kokoro82M,
            WorkloadClass::Streaming,
            now,
        );
        assert!(!board.batch_work_yields(None, WorkloadClass::Batch, now));
        for index in 0..4 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }
        assert_eq!(admit_all(&mut scheduler).len(), 4);

        board.note_direct_stream(
            None,
            ModelVariant::Kokoro82M,
            WorkloadClass::Streaming,
            Instant::now(),
        );
        assert!(board.batch_work_yields(None, WorkloadClass::Batch, Instant::now()));
        for index in 4..8 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }
        // Four rows reserve one, and four batch requests already run.
        assert!(admit_all(&mut scheduler).is_empty());
        for index in 0..2 {
            scheduler.finish_request(&format!("batch-{index}"));
        }
        assert_eq!(admit_all(&mut scheduler).len(), 1);
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 3);

        lapse_live_demand(&mut scheduler);
        assert!(!admit_all(&mut scheduler).is_empty());
        assert!(!board.batch_work_yields(None, WorkloadClass::Batch, Instant::now()));
    }

    /// P2.1: with a live request on the lane, a batch flood runs at most
    /// `rows - reserve` requests; the rest start as running ones finish.
    #[test]
    fn realtime_reserve_holds_under_a_batch_flood() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        add_classed(&mut scheduler, "live", WorkloadClass::Streaming, 4);
        for index in 0..8 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }

        let started = admit_all(&mut scheduler);
        assert!(started.contains(&"live".to_string()));
        // Four rows reserve one: three batch requests run beside the stream.
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 3);
        assert_eq!(scheduler.waiting_count(), 5);

        // Batch is not starved: each one that finishes lets the next start.
        let finished = started
            .iter()
            .find(|id| id.starts_with("batch"))
            .expect("a batch request started")
            .clone();
        scheduler.finish_request(&finished);
        assert_eq!(admit_all(&mut scheduler).len(), 1);
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 3);
        assert_eq!(scheduler.waiting_count(), 4);
    }

    /// P2.1: batch work that filled the lane before any live demand keeps
    /// running, a live request then starts at once, and no further batch
    /// request starts until the lane is back under its reserve limit.
    #[test]
    fn a_live_request_starts_while_batch_holds_the_reserve_limit() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        for index in 0..6 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }
        // No live demand: nothing is reserved.
        assert_eq!(admit_all(&mut scheduler).len(), 6);

        add_classed(&mut scheduler, "live", WorkloadClass::Realtime, 4);
        for index in 6..9 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }
        assert_eq!(admit_all(&mut scheduler), vec!["live".to_string()]);
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 6);

        // Six running against a limit of three: the fourth to finish frees
        // the first slot below it.
        for index in 0..3 {
            scheduler.finish_request(&format!("batch-{index}"));
            assert!(admit_all(&mut scheduler).is_empty());
        }
        scheduler.finish_request(&"batch-3".to_string());
        assert_eq!(admit_all(&mut scheduler).len(), 1);
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 3);
    }

    /// A lane that retains more sequences than a dispatch decodes keeps the
    /// reserve free of batch work even with no live demand, so live requests
    /// that arrive after a quiet spell start at once instead of waiting for
    /// a batch request to finish. Batch work still fills every decode row.
    #[test]
    fn batch_leaves_sequences_free_for_live_requests_on_a_quiet_lane() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        for index in 0..8 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                2,
            );
        }
        // Eight retained sequences keep a quarter free: six requests share
        // the two decode rows and two wait.
        assert_eq!(admit_all(&mut scheduler).len(), 6);
        assert_eq!(scheduler.waiting_count(), 2);
        assert_eq!(scheduler.schedule().decode_requests.len(), 2);

        for id in ["live-0", "live-1"] {
            add_classed(&mut scheduler, id, WorkloadClass::Streaming, 2);
        }
        assert_eq!(admit_all(&mut scheduler), ["live-0", "live-1"]);
        assert_eq!(scheduler.running.len(), 8);

        // Batch is not starved: once the lane is quiet again, each request
        // that finishes lets a waiting one start.
        for id in ["live-0", "live-1", "batch-0"] {
            scheduler.finish_request(&id.to_string());
        }
        lapse_live_demand(&mut scheduler);
        assert_eq!(admit_all(&mut scheduler).len(), 1);
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 6);
    }

    /// The quiet-lane limit applies only to sequences beyond the dispatch:
    /// batch work always fills the decode rows, and a lane no wider than
    /// its dispatch, or with the reserve off, is not limited.
    #[test]
    fn quiet_lane_limit_follows_rows_and_configuration() {
        let automatic = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        assert_eq!(automatic.idle_limit(None), None);
        assert_eq!(automatic.idle_limit(Some(1)), Some(6));
        assert_eq!(automatic.idle_limit(Some(2)), Some(6));
        assert_eq!(automatic.idle_limit(Some(7)), Some(7));
        assert_eq!(automatic.idle_limit(Some(8)), None);
        assert_eq!(automatic.idle_limit(Some(32)), None);

        let disabled = reserve_scheduler(Some(0), SchedulingPolicy::WeightedFair);
        assert_eq!(disabled.idle_limit(Some(2)), None);
        let explicit = reserve_scheduler(Some(3), SchedulingPolicy::WeightedFair);
        assert_eq!(explicit.idle_limit(Some(2)), Some(5));
        assert_eq!(explicit.idle_limit(Some(6)), Some(6));
    }

    /// P2.1: the reserve outlives the live request by the hold, then batch
    /// work takes the whole lane again; an idle driver wakes at that time.
    #[test]
    fn realtime_reserve_is_released_after_the_hold() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        add_classed(&mut scheduler, "live", WorkloadClass::Streaming, 4);
        for index in 0..6 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }
        admit_all(&mut scheduler);
        scheduler.finish_request(&"live".to_string());

        // Between the turns of a call the reserve is kept.
        assert!(admit_all(&mut scheduler).is_empty());
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 3);
        let now = Instant::now();
        let wakeup = scheduler.next_wakeup(now).expect("hold expiry");
        assert!(wakeup > now && wakeup <= now + REALTIME_RESERVE_HOLD);
        // Long-form fan-out on the model is told the same limit.
        assert_eq!(
            scheduler.reserved_admission_limit(ModelVariant::Kokoro82M, now),
            Some(3)
        );

        lapse_live_demand(&mut scheduler);
        assert_eq!(admit_all(&mut scheduler).len(), 3);
        assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 6);
        assert!(scheduler.live_demand.lanes().is_empty());
        assert_eq!(
            scheduler.reserved_admission_limit(ModelVariant::Kokoro82M, Instant::now()),
            None
        );
    }

    /// P2.1: a real-time session operation is live demand; an open session
    /// with nothing queued is not, once the hold has passed.
    #[test]
    fn realtime_session_operations_hold_the_reserve() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        let mut session_request = build_request(TaskType::ASR, "session", Priority::Normal);
        session_request
            .enable_realtime_asr_ingress()
            .expect("ASR realtime ingress");
        assert!(scheduler.add_realtime_session(&session_request));
        let session = SessionKey::new(
            session_request.id.clone(),
            scheduler.get_sequence_id(&session_request.id).unwrap(),
        );
        lapse_live_demand(&mut scheduler);
        for index in 0..4 {
            add_classed(
                &mut scheduler,
                &format!("batch-{index}"),
                WorkloadClass::Batch,
                4,
            );
        }
        // The session is open but idle: batch work takes every row.
        assert_eq!(admit_all(&mut scheduler).len(), 4);

        scheduler
            .enqueue_realtime_push(&session, 160, 1, 4)
            .expect("push");
        add_classed(&mut scheduler, "batch-late", WorkloadClass::Batch, 4);
        assert!(admit_all(&mut scheduler).is_empty());
        assert_eq!(
            scheduler.get_status(&"batch-late".to_string()),
            Some(RequestStatus::Waiting)
        );
    }

    /// P2.1: the reserve is configurable, never takes a model's only row,
    /// and never leaves batch work without one.
    #[test]
    fn realtime_reserve_limit_follows_rows_and_configuration() {
        let automatic = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        assert_eq!(automatic.reserve_limit(None), None);
        assert_eq!(automatic.reserve_limit(Some(1)), None);
        assert_eq!(automatic.reserve_limit(Some(2)), Some(1));
        assert_eq!(automatic.reserve_limit(Some(4)), Some(3));
        // Bounded by the sequences the engine retains (8 here).
        assert_eq!(automatic.reserve_limit(Some(32)), Some(6));

        let disabled = reserve_scheduler(Some(0), SchedulingPolicy::WeightedFair);
        assert_eq!(disabled.reserve_limit(Some(8)), None);
        let explicit = reserve_scheduler(Some(3), SchedulingPolicy::WeightedFair);
        assert_eq!(explicit.reserve_limit(Some(8)), Some(5));
        assert_eq!(explicit.reserve_limit(Some(2)), Some(1));

        // With the reserve off, or on a one-row model, a live request
        // holds no batch request back.
        for (reserve, width) in [(Some(0), 4), (None, 1)] {
            let mut scheduler = reserve_scheduler(reserve, SchedulingPolicy::WeightedFair);
            add_classed(&mut scheduler, "live", WorkloadClass::Streaming, width);
            for index in 0..6 {
                add_classed(
                    &mut scheduler,
                    &format!("batch-{index}"),
                    WorkloadClass::Batch,
                    width,
                );
            }
            admit_all(&mut scheduler);
            assert_eq!(running_of(&scheduler, WorkloadClass::Batch), 6);
        }
    }

    /// P2.1: a request the reserve holds back is not charged service and
    /// keeps its place in the queue.
    #[test]
    fn reserve_deferral_charges_no_service_and_keeps_queue_order() {
        // Two lanes of work that differ only in three held-back requests
        // end with the same service charged to the batch class and tenant.
        let batch_service = |requests: usize| {
            let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
            add_classed(&mut scheduler, "live", WorkloadClass::Streaming, 4);
            for index in 0..requests {
                add_classed(
                    &mut scheduler,
                    &format!("batch-{index}"),
                    WorkloadClass::Batch,
                    4,
                );
            }
            admit_all(&mut scheduler);
            for _ in 0..4 {
                scheduler.schedule();
            }
            assert_eq!(scheduler.waiting_count(), requests - 3);
            (
                scheduler.class_service[&WorkloadClass::Batch],
                scheduler.tenant_service[&(WorkloadClass::Batch, None)].units,
            )
        };
        assert_eq!(batch_service(6), batch_service(3));

        // First come, first served: held requests return to the head in
        // arrival order, ahead of a later arrival.
        let mut fcfs = reserve_scheduler(None, SchedulingPolicy::FCFS);
        add_classed(&mut fcfs, "live", WorkloadClass::Streaming, 2);
        for id in ["batch-0", "batch-1", "batch-2"] {
            add_classed(&mut fcfs, id, WorkloadClass::Batch, 2);
        }
        assert_eq!(admit_all(&mut fcfs), ["live", "batch-0"]);
        add_classed(&mut fcfs, "interactive", WorkloadClass::Interactive, 2);
        assert_eq!(admit_all(&mut fcfs), ["interactive"]);
        assert_eq!(fcfs.waiting_fcfs, ["batch-1", "batch-2"]);
        fcfs.finish_request(&"batch-0".to_string());
        assert_eq!(admit_all(&mut fcfs), ["batch-1"]);
    }

    /// P2.1: a full prefill the reserve holds back is not owed a forced
    /// transaction, which would stop the lane's decode with nothing to run.
    #[test]
    fn a_reserve_held_full_prefill_does_not_stall_decode() {
        let mut scheduler = reserve_scheduler(None, SchedulingPolicy::WeightedFair);
        add_classed(&mut scheduler, "live", WorkloadClass::Streaming, 2);
        add_classed(&mut scheduler, "batch-0", WorkloadClass::Batch, 2);
        assert_eq!(admit_all(&mut scheduler).len(), 2);
        add_classed(&mut scheduler, "batch-held", WorkloadClass::Batch, 2);
        let epoch = scheduler
            .get_sequence_id(&"batch-held".to_string())
            .unwrap();
        let mut profile =
            ExecutionProfile::fail_closed(BackendKind::Cpu, None, ExecutionMode::Sequence);
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.max_batch_size = 2;
        assert!(scheduler
            .update_execution_profile(&SessionKey::new("batch-held".to_string(), epoch), &profile));

        for _ in 0..3 * MAX_DECODE_ONLY_STEPS_WITH_WAITING_FULL_PREFILL {
            let scheduled = scheduler.schedule();
            assert!(scheduled.prefill_requests.is_empty());
            assert_eq!(scheduled.decode_requests.len(), 2);
            let committed = scheduled
                .decode_requests
                .iter()
                .map(|row| {
                    scheduler.update_after_step(&row.request_id, 0, row.num_tokens, 1.0);
                    (row.request_id.clone(), SequencePhase::Decode)
                })
                .collect::<Vec<_>>();
            scheduler.record_committed_batch_service(&committed);
        }
    }

    /// P2.1: capacity goes to the heavier workload class first, so batch
    /// work, not the newest live request, is replayed under pressure.
    #[test]
    fn capacity_victim_is_the_lightest_class_before_priority_and_age() {
        let mut scheduler = reserve_scheduler(Some(0), SchedulingPolicy::WeightedFair);
        for (id, class) in [
            ("older-batch", WorkloadClass::Batch),
            ("background", WorkloadClass::Background),
            ("interactive", WorkloadClass::Interactive),
            ("younger-batch", WorkloadClass::Batch),
            ("live", WorkloadClass::Realtime),
        ] {
            add_classed(&mut scheduler, id, class, 8);
        }
        scheduler.requests.get_mut("older-batch").unwrap().priority = Priority::High;
        assert_eq!(admit_all(&mut scheduler).len(), 5);
        let session = |id: &str| {
            SessionKey::new(
                id.to_string(),
                scheduler.get_sequence_id(&id.to_string()).unwrap(),
            )
        };
        let all = [
            "older-batch",
            "background",
            "interactive",
            "younger-batch",
            "live",
        ]
        .map(session);

        // The youngest request survives: it is the live one.
        let survivor = scheduler.capacity_survivor(all.clone()).unwrap();
        assert_eq!(survivor, session("live"));
        // Lightest class first, then lowest priority, then youngest.
        let mut candidates = all.to_vec();
        for expected in ["background", "younger-batch", "older-batch", "interactive"] {
            let victim = scheduler
                .published_capacity_victim(candidates.clone(), &survivor)
                .unwrap();
            assert_eq!(victim, session(expected));
            candidates.retain(|candidate| *candidate != victim);
        }
        assert_eq!(
            scheduler.published_capacity_victim(candidates, &survivor),
            None
        );
        // A batch survivor never replays a live request.
        assert_eq!(
            scheduler.published_capacity_victim([session("live")], &session("older-batch")),
            None
        );
    }
}
