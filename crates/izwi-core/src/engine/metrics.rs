//! Metrics infrastructure for the inference engine.
//!
//! Provides detailed performance tracking including:
//! - Request latency histograms
//! - Throughput measurements
//! - Real-time factor (RTF) tracking
//! - KV cache utilization
//! - Queue depth monitoring

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

use super::{
    BatchDispatch, BatchDispatchKind, DeadlinePhase, DispatchState, FailureOrigin, NativeBatchMode,
    OutcomeProvenance, PhysicalBatch, ResourceAmount,
};
use crate::runtime::prometheus::{buckets, HistogramFamily};

/// Stable metric names for scheduler and KV-cache observability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct EngineMetricDescriptor {
    pub name: &'static str,
    pub description: &'static str,
}

pub const ENGINE_SCHEDULER_QUEUE_DEPTH: &str = "engine.scheduler.queue_depth";
pub const ENGINE_SCHEDULER_RUNNING_REQUESTS: &str = "engine.scheduler.running_requests";
pub const ENGINE_SCHEDULER_STEP_TOKENS_TOTAL: &str = "engine.scheduler.step_tokens_total";
pub const ENGINE_SCHEDULER_INCREMENTAL_PREFILL_QUANTA_COMMITTED_TOTAL: &str =
    "engine.scheduler.incremental_prefill_quanta_committed_total";
pub const ENGINE_SCHEDULER_INCREMENTAL_PREFILL_TOKENS_COMMITTED_TOTAL: &str =
    "engine.scheduler.incremental_prefill_tokens_committed_total";
pub const ENGINE_SCHEDULER_MULTISPAN_PREFILL_REQUESTS_TOTAL: &str =
    "engine.scheduler.multispan_prefill_requests_total";
pub const ENGINE_KV_CACHE_HITS_TOTAL: &str = "engine.kv_cache.hits_total";
pub const ENGINE_KV_CACHE_MISSES_TOTAL: &str = "engine.kv_cache.misses_total";
pub const ENGINE_KV_CACHE_EVICTIONS_TOTAL: &str = "engine.kv_cache.evictions_total";
pub const ENGINE_KV_CACHE_ALLOCATED_BLOCKS: &str = "engine.kv_cache.allocated_blocks";
pub const ENGINE_KV_CACHE_FREE_BLOCKS: &str = "engine.kv_cache.free_blocks";
pub const ENGINE_KV_CACHE_UTILIZATION_RATIO: &str = "engine.kv_cache.utilization_ratio";
pub const ENGINE_KV_CACHE_MEMORY_USED_BYTES: &str = "engine.kv_cache.memory_used_bytes";
pub const ENGINE_KV_CACHE_MEMORY_CAPACITY_BYTES: &str = "engine.kv_cache.memory_capacity_bytes";
pub const ENGINE_KV_CACHE_GPU_RESIDENT_BLOCKS: &str = "engine.kv_cache.gpu_resident_blocks";
pub const ENGINE_KV_HOST_PAGES: &str = "engine.kv_cache.host_pages";
pub const ENGINE_KV_DEMOTIONS_TOTAL: &str = "engine.kv_cache.demotions_total";
pub const ENGINE_KV_PROMOTIONS_TOTAL: &str = "engine.kv_cache.promotions_total";
pub const ENGINE_KV_PREFIX_QUERY_TOKENS_TOTAL: &str = "engine.kv_cache.prefix_query_tokens_total";
pub const ENGINE_KV_PREFIX_HIT_TOKENS_TOTAL: &str = "engine.kv_cache.prefix_hit_tokens_total";
pub const ENGINE_KV_MODEL_CAPACITY_PAGES: &str = "engine.kv_cache.model_capacity_pages";
pub const ENGINE_KV_MODEL_ALLOCATED_PAGES: &str = "engine.kv_cache.model_allocated_pages";
pub const ENGINE_KV_MODEL_PREFIX_RETAINED_PAGES: &str =
    "engine.kv_cache.model_prefix_retained_pages";
pub const ENGINE_KV_MODEL_ADMISSION_CLAIMED_PAGES: &str =
    "engine.kv_cache.model_admission_claimed_pages";
pub const ENGINE_KV_MODEL_ADMISSION_AVAILABLE_PAGES: &str =
    "engine.kv_cache.model_admission_available_pages";
pub const ENGINE_SCHEDULER_PREEMPTIONS_TOTAL: &str = "engine.scheduler.preemptions_total";
pub const ENGINE_SCHEDULER_KV_BLOCKED_REQUESTS: &str = "engine.scheduler.kv_blocked_requests";
pub const ENGINE_SCHEDULER_RESERVE_DEFERRALS_TOTAL: &str =
    "engine.scheduler.reserve_deferrals_total";
pub const ENGINE_ASR_ENCODER_LIVE_YIELDS_TOTAL: &str = "engine.asr.encoder_live_yields_total";
pub const ENGINE_SCHEDULER_STREAM_PACING_TRANSITIONS_TOTAL: &str =
    "engine.scheduler.stream_pacing_transitions_total";
pub const ENGINE_KV_PROMOTION_LATENCY_AVG_SECONDS: &str =
    "engine.kv_cache.promotion_latency_avg_seconds";
pub const ENGINE_STREAM_BACKPRESSURE_TOTAL: &str = "engine.stream.backpressure_total";
pub const ENGINE_STREAM_CHECKPOINTS_COMMITTED_TOTAL: &str =
    "engine.stream.checkpoints_committed_total";
pub const ENGINE_STREAM_CHECKPOINT_REJECTIONS_TOTAL: &str =
    "engine.stream.checkpoint_rejections_total";
pub const ENGINE_STREAM_DELIVERY_FAILURES_TOTAL: &str = "engine.stream.delivery_failures_total";
pub const ENGINE_EXECUTOR_TENSOR_BATCHES_TOTAL: &str = "engine.executor.tensor_batches_total";
pub const ENGINE_EXECUTOR_REQUEST_PARALLEL_BATCHES_TOTAL: &str =
    "engine.executor.request_parallel_batches_total";
pub const ENGINE_EXECUTOR_TENSOR_BATCH_MAX_WIDTH: &str = "engine.executor.tensor_batch_max_width";
pub const ENGINE_EXECUTOR_TENSOR_STATIC_BATCHES_TOTAL: &str =
    "engine.executor.tensor_static_batches_total";
pub const ENGINE_EXECUTOR_TENSOR_CONTINUOUS_BATCHES_TOTAL: &str =
    "engine.executor.tensor_continuous_batches_total";
pub const ENGINE_EXECUTOR_TENSOR_CONTINUOUS_MULTIROW_BATCHES_TOTAL: &str =
    "engine.executor.tensor_continuous_multirow_batches_total";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_REJECTIONS_TOTAL: &str =
    "engine.executor.physical_batch_rejections_total";
pub const ENGINE_EXECUTOR_TENSOR_BATCH_ROWS_TOTAL: &str = "engine.executor.tensor_batch_rows_total";
pub const ENGINE_EXECUTOR_TENSOR_BATCH_CAPACITY_ROWS_TOTAL: &str =
    "engine.executor.tensor_batch_capacity_rows_total";
pub const ENGINE_EXECUTOR_TENSOR_BATCH_USEFUL_ELEMENTS_TOTAL: &str =
    "engine.executor.tensor_batch_useful_elements_total";
pub const ENGINE_EXECUTOR_TENSOR_BATCH_MATERIALIZED_ELEMENTS_TOTAL: &str =
    "engine.executor.tensor_batch_materialized_elements_total";
pub const ENGINE_EXECUTOR_BATCH_WORKSPACE_BYTES_TOTAL: &str =
    "engine.executor.batch_workspace_bytes_total";
pub const ENGINE_EXECUTOR_DISPATCH_STATE_ROWS_TOTAL: &str =
    "engine.executor.dispatch_state_rows_total";
pub const ENGINE_EXECUTOR_FAILURE_ORIGIN_ROWS_TOTAL: &str =
    "engine.executor.failure_origin_rows_total";
pub const ENGINE_EXECUTOR_DEADLINE_PHASE_ROWS_TOTAL: &str =
    "engine.executor.deadline_phase_rows_total";
pub const ENGINE_EXECUTOR_BATCH_WORKSPACE_DOMAIN_BYTES_TOTAL: &str =
    "engine.executor.batch_workspace_domain_bytes_total";
pub const ENGINE_EXECUTOR_TENSOR_BATCH_FILL_RATIO: &str = "engine.executor.tensor_batch_fill_ratio";
pub const ENGINE_EXECUTOR_TENSOR_BATCH_PADDING_RATIO: &str =
    "engine.executor.tensor_batch_padding_ratio";
pub const ENGINE_EXECUTOR_MODEL_TENSOR_BATCHES_TOTAL: &str =
    "engine.executor.model_tensor_batches_total";
pub const ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_ROWS_TOTAL: &str =
    "engine.executor.model_tensor_batch_rows_total";
pub const ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_MAX_WIDTH: &str =
    "engine.executor.model_tensor_batch_max_width";
pub const ENGINE_EXECUTOR_MODEL_SCALAR_ROW_DISPATCHES_TOTAL: &str =
    "engine.executor.model_scalar_row_dispatches_total";
pub const ENGINE_EXECUTOR_MODEL_DECODE_CALLS_TOTAL: &str =
    "engine.executor.model_decode_calls_total";
pub const ENGINE_EXECUTOR_MODEL_TENSOR_MULTIROW_CALLS_TOTAL: &str =
    "engine.executor.model_tensor_multirow_calls_total";
pub const ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_WIDTH_CALLS_TOTAL: &str =
    "engine.executor.model_tensor_batch_width_calls_total";
pub const ENGINE_SCHEDULER_CAPACITY_SUSPENSIONS_TOTAL: &str =
    "engine.scheduler.capacity_suspensions_total";
pub const ENGINE_SCHEDULER_CAPACITY_REPLAY_TOKENS_TOTAL: &str =
    "engine.scheduler.capacity_replay_tokens_total";
pub const ENGINE_EXECUTOR_CONTINUOUS_ENVELOPE_SCALAR_FALLBACKS_TOTAL: &str =
    "engine.executor.continuous_envelope_scalar_fallbacks_total";
pub const ENGINE_EXECUTOR_PHYSICAL_EXECUTION_MODE: &str = "engine.executor.physical_execution_mode";
pub const ENGINE_EXECUTOR_PHYSICAL_EXECUTION_CAP: &str = "engine.executor.physical_execution_cap";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_IN_FLIGHT: &str =
    "engine.executor.physical_dispatches_in_flight";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_MAX_IN_FLIGHT: &str =
    "engine.executor.physical_dispatches_max_in_flight";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_STARTED_TOTAL: &str =
    "engine.executor.physical_dispatches_started_total";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_COMPLETED_TOTAL: &str =
    "engine.executor.physical_dispatches_completed_total";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_TOTAL: &str =
    "engine.executor.physical_dispatch_seconds_total";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCH_OBSERVATIONS_TOTAL: &str =
    "engine.executor.physical_dispatch_observations_total";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_MAX: &str =
    "engine.executor.physical_dispatch_seconds_max";
pub const ENGINE_RESOURCES_LIVE_CAPACITY_REFUSALS_TOTAL: &str =
    "engine.resources.live_capacity_refusals_total";
pub const ENGINE_SCHEDULER_WORKSPACE_CAPPED_SESSIONS: &str =
    "engine.scheduler.workspace_capped_sessions";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCH_WIDTH_MICROS_TOTAL: &str =
    "engine.executor.physical_dispatch_width_micros_total";
pub const ENGINE_EXECUTOR_PHYSICAL_DISPATCH_WIDTH_DISPATCHES_TOTAL: &str =
    "engine.executor.physical_dispatch_width_dispatches_total";
pub const ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_TOTAL: &str =
    "engine.executor.physical_cohort_wait_seconds_total";
pub const ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_OBSERVATIONS_TOTAL: &str =
    "engine.executor.physical_cohort_wait_observations_total";
pub const ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_MAX: &str =
    "engine.executor.physical_cohort_wait_seconds_max";
pub const ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_TOTAL: &str =
    "engine.executor.physical_permit_wait_seconds_total";
pub const ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_OBSERVATIONS_TOTAL: &str =
    "engine.executor.physical_permit_wait_observations_total";
pub const ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_MAX: &str =
    "engine.executor.physical_permit_wait_seconds_max";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCHES_TOTAL: &str = "engine.executor.physical_batches_total";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_MAX_WIDTH: &str =
    "engine.executor.physical_batch_max_width";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_ROWS_TOTAL: &str =
    "engine.executor.physical_batch_rows_total";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_CAPACITY_ROWS_TOTAL: &str =
    "engine.executor.physical_batch_capacity_rows_total";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_USEFUL_ELEMENTS_TOTAL: &str =
    "engine.executor.physical_batch_useful_elements_total";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_MATERIALIZED_ELEMENTS_TOTAL: &str =
    "engine.executor.physical_batch_materialized_elements_total";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_FILL_RATIO: &str =
    "engine.executor.physical_batch_fill_ratio";
pub const ENGINE_EXECUTOR_PHYSICAL_BATCH_PADDING_RATIO: &str =
    "engine.executor.physical_batch_padding_ratio";
pub const ENGINE_EXECUTOR_PHYSICAL_FALLBACKS_TOTAL: &str =
    "engine.executor.physical_fallbacks_total";
pub const ENGINE_EXECUTOR_PHYSICAL_DEFERS_TOTAL: &str = "engine.executor.physical_defers_total";
pub const ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_CURRENT_BYTES: &str =
    "engine.executor.physical_workspace_current_bytes";
pub const ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES: &str =
    "engine.executor.physical_workspace_high_water_bytes";
pub const ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_WAITS_TOTAL: &str =
    "engine.executor.physical_workspace_waits_total";

pub const ENGINE_METRIC_CATALOG: &[EngineMetricDescriptor] = &[
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_QUEUE_DEPTH,
        description: "Requests waiting in the scheduler queue.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_RUNNING_REQUESTS,
        description: "Requests currently running in the scheduler.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_STEP_TOKENS_TOTAL,
        description: "Tokens admitted into scheduler execution steps.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_INCREMENTAL_PREFILL_QUANTA_COMMITTED_TOTAL,
        description: "Successfully committed scheduler-visible incremental-prefill quanta.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_INCREMENTAL_PREFILL_TOKENS_COMMITTED_TOTAL,
        description: "Prompt tokens committed by scheduler-visible incremental-prefill quanta.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_MULTISPAN_PREFILL_REQUESTS_TOTAL,
        description: "Requests observed committing at least two incremental-prefill quanta.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_HITS_TOTAL,
        description: "Managed prefix-cache lookups that reused at least one physical KV page.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_MISSES_TOTAL,
        description: "Managed prefix-cache lookups that reused no physical KV pages.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_EVICTIONS_TOTAL,
        description: "KV-cache evictions labeled by reason when emitted.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_ALLOCATED_BLOCKS,
        description: "Currently allocated physical KV-cache pages (legacy metric name retained).",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_FREE_BLOCKS,
        description: "Currently free physical KV-cache pages (legacy metric name retained).",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_UTILIZATION_RATIO,
        description: "Physical KV-cache page utilization ratio.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_MEMORY_USED_BYTES,
        description: "Physical bytes owned by currently allocated managed KV pages.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_MEMORY_CAPACITY_BYTES,
        description: "Resident managed KV pages plus authorized retained tensor-state bytes.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_CACHE_GPU_RESIDENT_BLOCKS,
        description:
            "Allocated physical KV pages in Metal or CUDA arenas (legacy metric name retained).",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_HOST_PAGES,
        description: "Host-resident offloaded KV pages currently held by the DS4 host pool.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_DEMOTIONS_TOTAL,
        description: "Cumulative pages demoted from device arenas to the DS4 host pool.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_PROMOTIONS_TOTAL,
        description: "Cumulative pages promoted from the DS4 host pool back into device arenas.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_PROMOTION_LATENCY_AVG_SECONDS,
        description: "Mean promotion copy latency in seconds across promoted pages (DS4).",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_PREFIX_QUERY_TOKENS_TOTAL,
        description: "Prompt tokens offered to managed prefix-cache lookups at request preparation.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_PREFIX_HIT_TOKENS_TOTAL,
        description: "Prompt tokens served from the managed prefix cache at request preparation.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_MODEL_CAPACITY_PAGES,
        description: "Physical pages of one managed KV arena, by model, backend, domain and storage dtype.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_MODEL_ALLOCATED_PAGES,
        description: "Allocated physical pages of one managed KV arena, including evictable prefix-only pages.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_MODEL_PREFIX_RETAINED_PAGES,
        description: "Pages of one managed KV arena held by its prefix cache.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_MODEL_ADMISSION_CLAIMED_PAGES,
        description: "Pages of one managed KV arena promised to admitted requests.",
    },
    EngineMetricDescriptor {
        name: ENGINE_KV_MODEL_ADMISSION_AVAILABLE_PAGES,
        description: "Pages of one managed KV arena still available to admission claims.",
    },
    EngineMetricDescriptor {
        name: ENGINE_STREAM_BACKPRESSURE_TOTAL,
        description: "Engine stream backpressure events.",
    },
    EngineMetricDescriptor {
        name: ENGINE_STREAM_CHECKPOINTS_COMMITTED_TOTAL,
        description: "Incremental stream checkpoints accepted by exact engine transaction fences.",
    },
    EngineMetricDescriptor {
        name: ENGINE_STREAM_CHECKPOINT_REJECTIONS_TOTAL,
        description: "Incremental stream checkpoints rejected by lifecycle or protocol validation.",
    },
    EngineMetricDescriptor {
        name: ENGINE_STREAM_DELIVERY_FAILURES_TOTAL,
        description: "Committed stream outboxes that could not be delivered to their consumer.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCHES_TOTAL,
        description: "Legacy physical batch envelopes declared native-batch by their adapter; use model_tensor_batches_total for proven tensor forwards.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_REQUEST_PARALLEL_BATCHES_TOTAL,
        description: "Observed thread-parallel request groups; these are not tensor batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCH_MAX_WIDTH,
        description: "Largest legacy native-batch envelope width; use model_tensor_batch_max_width for proven tensor forwards.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_STATIC_BATCHES_TOTAL,
        description: "Observed static model-native tensor batch dispatches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_CONTINUOUS_BATCHES_TOTAL,
        description: "Observed continuous model-native tensor batch dispatches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_CONTINUOUS_MULTIROW_BATCHES_TOTAL,
        description: "Observed continuous tensor batches containing at least two rows.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_REJECTIONS_TOTAL,
        description: "Physical batches rejected before entering model code.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCH_ROWS_TOTAL,
        description: "Rows dispatched through model-native tensor batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCH_CAPACITY_ROWS_TOTAL,
        description: "Configured row capacity of dispatched model-native tensor batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCH_USEFUL_ELEMENTS_TOTAL,
        description: "Useful tensor elements dispatched through model-native batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCH_MATERIALIZED_ELEMENTS_TOTAL,
        description: "Materialized tensor elements, including padding, in model-native batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_BATCH_WORKSPACE_BYTES_TOTAL,
        description: "Transient workspace bytes admitted for dispatched physical batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_DISPATCH_STATE_ROWS_TOTAL,
        description: "Execution rows by bounded dispatch-state label.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_FAILURE_ORIGIN_ROWS_TOTAL,
        description: "Failed execution rows by bounded failure-origin label.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_DEADLINE_PHASE_ROWS_TOTAL,
        description: "Timed-out execution rows by bounded deadline-phase label.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_BATCH_WORKSPACE_DOMAIN_BYTES_TOTAL,
        description: "Transient physical-batch workspace bytes by bounded memory-domain label.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCH_FILL_RATIO,
        description: "Cumulative tensor-batch row utilization against configured capacity.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_TENSOR_BATCH_PADDING_RATIO,
        description: "Cumulative padded tensor elements as a fraction of materialized elements.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_MODEL_TENSOR_BATCHES_TOTAL,
        description: "Model calls proven to execute their live rows in one tensor-batched forward path.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_ROWS_TOTAL,
        description: "Rows executed by proven tensor-batched model forward paths.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_MAX_WIDTH,
        description: "Largest live row width observed in a proven tensor-batched model forward path.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_MODEL_SCALAR_ROW_DISPATCHES_TOTAL,
        description: "Rows observed in actual scalar model calls inside a native batch envelope.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_MODEL_DECODE_CALLS_TOTAL,
        description: "Actual model-call invocations after exact native-route validation.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_MODEL_TENSOR_MULTIROW_CALLS_TOTAL,
        description: "Proven tensor-batched model call paths that executed at least two live rows.",
    },
    EngineMetricDescriptor {
        name: ENGINE_RESOURCES_LIVE_CAPACITY_REFUSALS_TOTAL,
        description: "Claims the guarded resource authority refused for live headroom, by reservation class; /v1/metrics lists the latest ones with their margins.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_WORKSPACE_CAPPED_SESSIONS,
        description: "Sessions whose batch width is capped below the model's width after a refused workspace reservation.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCH_WIDTH_MICROS_TOTAL,
        description: "Wall microseconds of physical dispatches on the device thread, by row count (1 through 64; 0 collects wider) and phase (decode, prefill, other).",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCH_WIDTH_DISPATCHES_TOTAL,
        description: "Physical dispatches by row count (1 through 64; 0 collects wider) and phase (decode, prefill, other); with the microseconds counter it gives each width's mean step time.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_MODEL_TENSOR_BATCH_WIDTH_CALLS_TOTAL,
        description: "Actual native tensor forward calls by exact width 1 through 64; width 0 collects overflow above 64 and never certifies an exact width.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_CAPACITY_SUSPENSIONS_TOTAL,
        description: "Committed request suspensions that release model state for cache capacity recovery.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_PREEMPTIONS_TOTAL,
        description: "Requests preempted for KV capacity: replay (suspended, replayed later), recompute (unpublished, restarted) and abort (claim deadlock, failed).",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_KV_BLOCKED_REQUESTS,
        description: "Scheduled requests the last engine step deferred for managed KV capacity.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_RESERVE_DEFERRALS_TOTAL,
        description: "Batch and Background requests whose start waited for the real-time reserve of a model with live demand; each request counts once.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_STREAM_PACING_TRANSITIONS_TOTAL,
        description: "Times a speech stream that ran ahead of real time by more than IZWI_STREAM_LEAD_SECS was lowered to the Batch class's share of service; the return to its own class is not counted.",
    },
    EngineMetricDescriptor {
        name: ENGINE_ASR_ENCODER_LIVE_YIELDS_TOTAL,
        description: "Times a Batch or Background long-audio encode ended its device job after a window group because its model had live demand, and continued in a new job.",
    },
    EngineMetricDescriptor {
        name: ENGINE_SCHEDULER_CAPACITY_REPLAY_TOKENS_TOTAL,
        description: "Canonical tokens replayed while restoring a capacity-suspended request, without emitting output again.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_CONTINUOUS_ENVELOPE_SCALAR_FALLBACKS_TOTAL,
        description: "Continuous physical envelopes executed through scalar model call paths.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_EXECUTION_MODE,
        description: "Effective physical execution mode as a bounded one-hot mode label.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_EXECUTION_CAP,
        description: "Effective upper bound on simultaneously active physical dispatches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_IN_FLIGHT,
        description: "Physical model dispatches currently inside the execution boundary.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_MAX_IN_FLIGHT,
        description: "Process high-water mark for simultaneous physical model dispatches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_STARTED_TOTAL,
        description: "Physical model dispatches that entered the execution boundary.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_COMPLETED_TOTAL,
        description: "Physical model dispatch scopes that exited the execution boundary.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_TOTAL,
        description: "Cumulative wall time spent inside physical model dispatch scopes.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCH_OBSERVATIONS_TOTAL,
        description: "Physical dispatch duration observations.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_MAX,
        description: "Longest observed physical dispatch duration in seconds.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_TOTAL,
        description: "Cumulative time eligible work spent waiting for physical cohort formation.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_OBSERVATIONS_TOTAL,
        description: "Physical cohort-formation wait observations.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_MAX,
        description: "Longest observed physical cohort-formation wait in seconds.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_TOTAL,
        description: "Cumulative time physical dispatches spent waiting for execution permits.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_OBSERVATIONS_TOTAL,
        description: "Physical execution-permit wait observations.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_MAX,
        description: "Longest observed physical execution-permit wait in seconds.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCHES_TOTAL,
        description: "Successfully dispatched physical batches across scalar and native modes.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_MAX_WIDTH,
        description: "Largest successfully dispatched physical batch width.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_ROWS_TOTAL,
        description: "Rows carried by successfully dispatched physical batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_CAPACITY_ROWS_TOTAL,
        description: "Configured row capacity of successfully dispatched physical batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_USEFUL_ELEMENTS_TOTAL,
        description: "Useful tensor elements carried by successfully dispatched physical batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_MATERIALIZED_ELEMENTS_TOTAL,
        description: "Materialized tensor elements, including padding, in physical batches.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_FILL_RATIO,
        description: "Cumulative physical-batch row utilization against configured capacity.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_BATCH_PADDING_RATIO,
        description: "Cumulative physical-batch padding as a fraction of materialized elements.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_FALLBACKS_TOTAL,
        description: "Physical execution fallbacks by bounded reason label.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_DEFERS_TOTAL,
        description: "Physical execution deferrals by bounded reason label.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_CURRENT_BYTES,
        description: "Workspace bytes held by active physical dispatches by bounded memory domain.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES,
        description: "Process high-water workspace bytes held by physical dispatches by domain.",
    },
    EngineMetricDescriptor {
        name: ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_WAITS_TOTAL,
        description: "Refused batch workspaces by outcome: retried after a backoff, recovered by a later admission, or exhausted after the wait budget.",
    },
];

static ENGINE_STREAM_BACKPRESSURE_EVENTS: AtomicU64 = AtomicU64::new(0);
static ENGINE_STREAM_CHECKPOINTS_COMMITTED: AtomicU64 = AtomicU64::new(0);
static ENGINE_STREAM_CHECKPOINT_REJECTIONS: AtomicU64 = AtomicU64::new(0);
static ENGINE_STREAM_DELIVERY_FAILURES: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_BATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_REQUEST_PARALLEL_BATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_BATCH_MAX_WIDTH: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_STATIC_BATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_CONTINUOUS_BATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_CONTINUOUS_MULTIROW_BATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_BATCH_REJECTIONS: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_BATCH_ROWS: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_BATCH_CAPACITY_ROWS: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_BATCH_USEFUL_ELEMENTS: AtomicU64 = AtomicU64::new(0);
static ENGINE_TENSOR_BATCH_MATERIALIZED_ELEMENTS: AtomicU64 = AtomicU64::new(0);
static ENGINE_BATCH_WORKSPACE_BYTES: AtomicU64 = AtomicU64::new(0);
static ENGINE_MODEL_TENSOR_BATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_MODEL_TENSOR_BATCH_ROWS: AtomicU64 = AtomicU64::new(0);
static ENGINE_MODEL_TENSOR_BATCH_MAX_WIDTH: AtomicU64 = AtomicU64::new(0);
static ENGINE_MODEL_SCALAR_ROW_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_MODEL_DECODE_CALLS: AtomicU64 = AtomicU64::new(0);
static ENGINE_MODEL_TENSOR_MULTIROW_CALLS: AtomicU64 = AtomicU64::new(0);
static ENGINE_CONTINUOUS_ENVELOPE_SCALAR_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static ENGINE_DISPATCH_STATE_ROWS: [AtomicU64; 3] =
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static ENGINE_FAILURE_ORIGIN_ROWS: [AtomicU64; 9] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static ENGINE_DEADLINE_PHASE_ROWS: [AtomicU64; 5] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static ENGINE_WORKSPACE_DOMAIN_BYTES: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static ENGINE_PHYSICAL_EXECUTION_MODE: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_EXECUTION_CAP: AtomicU64 = AtomicU64::new(1);
static ENGINE_PHYSICAL_DISPATCHES_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_DISPATCHES_MAX_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_DISPATCHES_STARTED: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_DISPATCHES_COMPLETED: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_DISPATCH_DURATION_NANOS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_DISPATCH_DURATION_OBSERVATIONS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_DISPATCH_DURATION_MAX_NANOS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_COHORT_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_COHORT_WAIT_OBSERVATIONS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_COHORT_WAIT_MAX_NANOS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_PERMIT_WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_PERMIT_WAIT_OBSERVATIONS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_PERMIT_WAIT_MAX_NANOS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_BATCHES: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_BATCH_MAX_WIDTH: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_BATCH_ROWS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_BATCH_CAPACITY_ROWS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_BATCH_USEFUL_ELEMENTS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_BATCH_MATERIALIZED_ELEMENTS: AtomicU64 = AtomicU64::new(0);
static ENGINE_PHYSICAL_FALLBACK_REASONS: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static ENGINE_PHYSICAL_DEFER_REASONS: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static ENGINE_PHYSICAL_WORKSPACE_CURRENT_BYTES: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static ENGINE_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static ENGINE_PHYSICAL_WORKSPACE_WAITS: [AtomicU64; 3] =
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EngineDispatchStateMetricsSnapshot {
    pub not_started: u64,
    pub started: u64,
    pub produced_output: u64,
}

impl EngineDispatchStateMetricsSnapshot {
    pub fn labeled_values(self) -> [(&'static str, u64); 3] {
        [
            ("not_started", self.not_started),
            ("started", self.started),
            ("produced_output", self.produced_output),
        ]
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EngineFailureOriginMetricsSnapshot {
    pub adapter_planning: u64,
    pub dispatch_coordination: u64,
    pub workspace_admission: u64,
    pub executor_validation: u64,
    pub model: u64,
    pub stream_delivery: u64,
    pub state_commit: u64,
    pub cleanup: u64,
    pub panic: u64,
}

impl EngineFailureOriginMetricsSnapshot {
    pub fn labeled_values(self) -> [(&'static str, u64); 9] {
        [
            ("adapter_planning", self.adapter_planning),
            ("dispatch_coordination", self.dispatch_coordination),
            ("workspace_admission", self.workspace_admission),
            ("executor_validation", self.executor_validation),
            ("model", self.model),
            ("stream_delivery", self.stream_delivery),
            ("state_commit", self.state_commit),
            ("cleanup", self.cleanup),
            ("panic", self.panic),
        ]
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EngineDeadlinePhaseMetricsSnapshot {
    pub scheduler_queue: u64,
    pub dispatch_wait: u64,
    pub model_execution: u64,
    pub stream_delivery: u64,
    pub terminal_delivery: u64,
}

impl EngineDeadlinePhaseMetricsSnapshot {
    pub fn labeled_values(self) -> [(&'static str, u64); 5] {
        [
            ("scheduler_queue", self.scheduler_queue),
            ("dispatch_wait", self.dispatch_wait),
            ("model_execution", self.model_execution),
            ("stream_delivery", self.stream_delivery),
            ("terminal_delivery", self.terminal_delivery),
        ]
    }
}

/// What became of one refused batch workspace for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineWorkspaceWaitOutcome {
    /// Deferred to a later attempt inside the wait budget.
    Retried,
    /// A session that had waited was admitted.
    Recovered,
    /// The wait budget elapsed without an admission; the session failed.
    Exhausted,
}

impl EngineWorkspaceWaitOutcome {
    const fn index(self) -> usize {
        match self {
            Self::Retried => 0,
            Self::Recovered => 1,
            Self::Exhausted => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EngineWorkspaceWaitMetricsSnapshot {
    pub retried: u64,
    pub recovered: u64,
    pub exhausted: u64,
}

impl EngineWorkspaceWaitMetricsSnapshot {
    pub fn labeled_values(self) -> [(&'static str, u64); 3] {
        [
            ("retried", self.retried),
            ("recovered", self.recovered),
            ("exhausted", self.exhausted),
        ]
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EngineWorkspaceDomainMetricsSnapshot {
    pub host: u64,
    pub device: u64,
    pub unified: u64,
    pub temporary: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EngineStreamMetricsSnapshot {
    pub backpressure_total: u64,
    pub checkpoints_committed_total: u64,
    pub checkpoint_rejections_total: u64,
    pub delivery_failures_total: u64,
}

impl EngineWorkspaceDomainMetricsSnapshot {
    pub fn labeled_values(self) -> [(&'static str, u64); 4] {
        [
            ("host", self.host),
            ("device", self.device),
            ("unified", self.unified),
            ("temporary", self.temporary),
        ]
    }
}

/// Effective, post-policy execution mode. The fixed variants are also the only
/// label values exported for this dimension.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(u64)]
pub enum EnginePhysicalExecutionMode {
    #[default]
    Serial = 0,
    Shadow = 1,
    Concurrent = 2,
}

impl EnginePhysicalExecutionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Shadow => "shadow",
            Self::Concurrent => "concurrent",
        }
    }

    pub const fn labeled_values(self) -> [(&'static str, u64); 3] {
        [
            ("serial", matches!(self, Self::Serial) as u64),
            ("shadow", matches!(self, Self::Shadow) as u64),
            ("concurrent", matches!(self, Self::Concurrent) as u64),
        ]
    }

    const fn from_metric_value(value: u64) -> Self {
        match value {
            1 => Self::Shadow,
            2 => Self::Concurrent,
            _ => Self::Serial,
        }
    }
}

/// Bounded causes for demoting otherwise eligible work to a safer execution
/// path. Free-form diagnostics belong in logs or traces, not metric labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EnginePhysicalFallbackReason {
    PolicyDisabled,
    UncertifiedProfile,
    BackendUnsupported,
    AdapterUnsupported,
    BatchIncompatible,
    ResourcePressure,
    DispatchFailure,
}

impl EnginePhysicalFallbackReason {
    const fn index(self) -> usize {
        match self {
            Self::PolicyDisabled => 0,
            Self::UncertifiedProfile => 1,
            Self::BackendUnsupported => 2,
            Self::AdapterUnsupported => 3,
            Self::BatchIncompatible => 4,
            Self::ResourcePressure => 5,
            Self::DispatchFailure => 6,
        }
    }
}

/// Bounded reasons why otherwise scheduled physical work was deferred without
/// entering model execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EnginePhysicalDeferReason {
    CohortFormation,
    ExecutionCapacity,
    WorkspaceCapacity,
    ManagedCacheCapacity,
    TransactionLimit,
    PhaseConflict,
}

impl EnginePhysicalDeferReason {
    const fn index(self) -> usize {
        match self {
            Self::CohortFormation => 0,
            Self::ExecutionCapacity => 1,
            Self::WorkspaceCapacity => 2,
            Self::ManagedCacheCapacity => 3,
            Self::TransactionLimit => 4,
            Self::PhaseConflict => 5,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct EngineDurationMetricsSnapshot {
    pub observations_total: u64,
    pub total_seconds: f64,
    pub max_seconds: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EnginePhysicalFallbackMetricsSnapshot {
    pub policy_disabled: u64,
    pub uncertified_profile: u64,
    pub backend_unsupported: u64,
    pub adapter_unsupported: u64,
    pub batch_incompatible: u64,
    pub resource_pressure: u64,
    pub dispatch_failure: u64,
}

impl EnginePhysicalFallbackMetricsSnapshot {
    pub fn labeled_values(self) -> [(&'static str, u64); 7] {
        [
            ("policy_disabled", self.policy_disabled),
            ("uncertified_profile", self.uncertified_profile),
            ("backend_unsupported", self.backend_unsupported),
            ("adapter_unsupported", self.adapter_unsupported),
            ("batch_incompatible", self.batch_incompatible),
            ("resource_pressure", self.resource_pressure),
            ("dispatch_failure", self.dispatch_failure),
        ]
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EnginePhysicalDeferMetricsSnapshot {
    pub cohort_formation: u64,
    pub execution_capacity: u64,
    pub workspace_capacity: u64,
    pub managed_cache_capacity: u64,
    pub transaction_limit: u64,
    pub phase_conflict: u64,
}

impl EnginePhysicalDeferMetricsSnapshot {
    pub fn labeled_values(self) -> [(&'static str, u64); 6] {
        [
            ("cohort_formation", self.cohort_formation),
            ("execution_capacity", self.execution_capacity),
            ("workspace_capacity", self.workspace_capacity),
            ("managed_cache_capacity", self.managed_cache_capacity),
            ("transaction_limit", self.transaction_limit),
            ("phase_conflict", self.phase_conflict),
        ]
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct EnginePhysicalExecutionMetricsSnapshot {
    pub effective_mode: EnginePhysicalExecutionMode,
    pub effective_cap: u64,
    pub dispatches_in_flight: u64,
    pub dispatches_max_in_flight: u64,
    pub dispatches_started_total: u64,
    pub dispatches_completed_total: u64,
    pub dispatch_duration: EngineDurationMetricsSnapshot,
    pub cohort_wait: EngineDurationMetricsSnapshot,
    pub permit_wait: EngineDurationMetricsSnapshot,
    pub batches_total: u64,
    pub batch_max_width: u64,
    pub batch_rows_total: u64,
    pub batch_capacity_rows_total: u64,
    pub batch_useful_elements_total: u64,
    pub batch_materialized_elements_total: u64,
    pub batch_fill_ratio: f64,
    pub batch_padding_ratio: f64,
    pub fallbacks: EnginePhysicalFallbackMetricsSnapshot,
    pub defers: EnginePhysicalDeferMetricsSnapshot,
    pub workspace_current: EngineWorkspaceDomainMetricsSnapshot,
    pub workspace_high_water: EngineWorkspaceDomainMetricsSnapshot,
    pub workspace_waits: EngineWorkspaceWaitMetricsSnapshot,
}

/// Drop-scoped accounting prevents cancellation or unwind from leaving the
/// in-flight gauge elevated. It deliberately does not encode a result label;
/// result provenance is already recorded by `record_engine_execution_outcome`.
#[must_use = "dropping the guard closes the physical dispatch observation"]
pub(crate) struct EnginePhysicalDispatchMetricsGuard {
    started_at: Instant,
    shape: Option<(usize, EngineDispatchPhase)>,
}

impl Drop for EnginePhysicalDispatchMetricsGuard {
    fn drop(&mut self) {
        let elapsed = self.started_at.elapsed();
        if let Some((rows, phase)) = self.shape {
            ENGINE_DISPATCH_WIDTH_TIMES.record(rows, phase, elapsed);
        }
        record_duration(
            elapsed,
            &ENGINE_PHYSICAL_DISPATCH_DURATION_NANOS,
            &ENGINE_PHYSICAL_DISPATCH_DURATION_OBSERVATIONS,
            &ENGINE_PHYSICAL_DISPATCH_DURATION_MAX_NANOS,
        );
        saturating_atomic_sub(&ENGINE_PHYSICAL_DISPATCHES_IN_FLIGHT, 1);
        saturating_atomic_add(&ENGINE_PHYSICAL_DISPATCHES_COMPLETED, 1);
    }
}

/// Drop-scoped workspace accounting mirrors the lifetime of the authoritative
/// workspace lease without taking ownership of that lease.
#[must_use = "dropping the guard releases current physical workspace accounting"]
pub(crate) struct EnginePhysicalWorkspaceMetricsGuard {
    bytes: [u64; 4],
}

impl Drop for EnginePhysicalWorkspaceMetricsGuard {
    fn drop(&mut self) {
        for (current, bytes) in ENGINE_PHYSICAL_WORKSPACE_CURRENT_BYTES
            .iter()
            .zip(self.bytes)
        {
            saturating_atomic_sub(current, bytes);
        }
    }
}

pub(crate) fn set_engine_effective_physical_execution(
    mode: EnginePhysicalExecutionMode,
    cap: usize,
) {
    ENGINE_PHYSICAL_EXECUTION_MODE.store(mode as u64, Ordering::Relaxed);
    ENGINE_PHYSICAL_EXECUTION_CAP.store(cap.max(1) as u64, Ordering::Relaxed);
}

pub(crate) fn begin_engine_physical_dispatch() -> EnginePhysicalDispatchMetricsGuard {
    begin_dispatch_guard(None)
}

/// [`begin_engine_physical_dispatch`] for a batch of `rows` rows in `phase`:
/// its duration is also counted under that width and phase.
pub(crate) fn begin_engine_physical_dispatch_shaped(
    rows: usize,
    phase: EngineDispatchPhase,
) -> EnginePhysicalDispatchMetricsGuard {
    begin_dispatch_guard(Some((rows, phase)))
}

fn begin_dispatch_guard(
    shape: Option<(usize, EngineDispatchPhase)>,
) -> EnginePhysicalDispatchMetricsGuard {
    let active = saturating_atomic_add(&ENGINE_PHYSICAL_DISPATCHES_IN_FLIGHT, 1);
    ENGINE_PHYSICAL_DISPATCHES_MAX_IN_FLIGHT.fetch_max(active, Ordering::Relaxed);
    saturating_atomic_add(&ENGINE_PHYSICAL_DISPATCHES_STARTED, 1);
    EnginePhysicalDispatchMetricsGuard {
        started_at: Instant::now(),
        shape,
    }
}

/// What a physical dispatch's rows do, for the per-width step times.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineDispatchPhase {
    /// Every row is a decode step.
    Decode,
    /// At least one row prefills.
    Prefill,
    /// Neither, such as preparation or audio work.
    Other,
}

impl EngineDispatchPhase {
    const ALL: [Self; 3] = [Self::Decode, Self::Prefill, Self::Other];

    pub fn label(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
            Self::Other => "other",
        }
    }

    /// The phase of a batch whose rows run `works`.
    pub(crate) fn of_work<'a>(works: impl IntoIterator<Item = &'a super::WorkUnit>) -> Self {
        let mut phase = None;
        for work in works {
            let row = match work {
                super::WorkUnit::SequenceStep {
                    phase: super::SequencePhase::Prefill,
                    ..
                } => return Self::Prefill,
                super::WorkUnit::SequenceStep {
                    phase: super::SequencePhase::Decode,
                    ..
                } => Self::Decode,
                _ => Self::Other,
            };
            phase = Some(match phase {
                None | Some(Self::Decode) => row,
                Some(other) => other,
            });
        }
        phase.unwrap_or(Self::Other)
    }
}

/// Dispatch time of one (width, phase) cell since the process started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct EngineDispatchWidthTime {
    pub phase: EngineDispatchPhase,
    /// Rows in the batch, 1 through 64; 0 collects wider batches.
    pub width: u64,
    pub dispatches: u64,
    pub micros: u64,
}

struct DispatchWidthTimes {
    micros: [[AtomicU64; EXACT_MODEL_WIDTH_LIMIT + 1]; 3],
    dispatches: [[AtomicU64; EXACT_MODEL_WIDTH_LIMIT + 1]; 3],
}

impl DispatchWidthTimes {
    const fn new() -> Self {
        Self {
            micros: [const { [const { AtomicU64::new(0) }; EXACT_MODEL_WIDTH_LIMIT + 1] }; 3],
            dispatches: [const { [const { AtomicU64::new(0) }; EXACT_MODEL_WIDTH_LIMIT + 1] }; 3],
        }
    }

    fn record(&self, rows: usize, phase: EngineDispatchPhase, elapsed: Duration) {
        let width = if (1..=EXACT_MODEL_WIDTH_LIMIT).contains(&rows) {
            rows
        } else {
            0
        };
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        let phase = phase as usize;
        saturating_atomic_add(&self.micros[phase][width], micros);
        saturating_atomic_add(&self.dispatches[phase][width], 1);
    }

    fn snapshot(&self) -> Vec<EngineDispatchWidthTime> {
        let mut cells = Vec::new();
        for phase in EngineDispatchPhase::ALL {
            for width in 0..=EXACT_MODEL_WIDTH_LIMIT {
                let dispatches = self.dispatches[phase as usize][width].load(Ordering::Relaxed);
                if dispatches > 0 {
                    cells.push(EngineDispatchWidthTime {
                        phase,
                        width: width as u64,
                        dispatches,
                        micros: self.micros[phase as usize][width].load(Ordering::Relaxed),
                    });
                }
            }
        }
        cells
    }
}

static ENGINE_DISPATCH_WIDTH_TIMES: DispatchWidthTimes = DispatchWidthTimes::new();

/// One claim the guarded resource authority refused for live headroom.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EngineCapacityRefusal {
    pub unix_ms: u64,
    /// The reservation class: request, batch_workspace, model, cache, pipeline.
    pub class: &'static str,
    /// The first domain that did not fit, such as "GPU memory".
    pub domain: &'static str,
    /// Bytes (or slots) the claim needed in that domain.
    pub need: u64,
    /// Already reserved there but not yet allocated.
    pub held: u64,
    /// Live free capacity there; `None` when unknown.
    pub available: Option<u64>,
}

/// Refusal counts by class, and the latest refusals with their margins.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct EngineCapacityRefusalMetricsSnapshot {
    pub by_class: BTreeMap<&'static str, u64>,
    pub recent: Vec<EngineCapacityRefusal>,
}

const RECENT_REFUSALS: usize = 16;
static ENGINE_CAPACITY_REFUSALS: std::sync::Mutex<(
    BTreeMap<&'static str, u64>,
    VecDeque<EngineCapacityRefusal>,
)> = std::sync::Mutex::new((BTreeMap::new(), VecDeque::new()));

fn unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as u64)
}

pub(crate) fn record_live_capacity_refusal(
    class: &'static str,
    domain: &'static str,
    need: u64,
    held: u64,
    available: Option<u64>,
) {
    let unix_ms = unix_ms();
    let mut refusals = ENGINE_CAPACITY_REFUSALS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *refusals.0.entry(class).or_default() += 1;
    if refusals.1.len() == RECENT_REFUSALS {
        refusals.1.pop_front();
    }
    refusals.1.push_back(EngineCapacityRefusal {
        unix_ms,
        class,
        domain,
        need,
        held,
        available,
    });
}

fn capacity_refusals_snapshot() -> EngineCapacityRefusalMetricsSnapshot {
    let refusals = ENGINE_CAPACITY_REFUSALS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    EngineCapacityRefusalMetricsSnapshot {
        by_class: refusals.0.clone(),
        recent: refusals.1.iter().cloned().collect(),
    }
}

/// One request that failed: a row the engine failed terminally, or a request
/// the runtime refused to admit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EngineRecentFailure {
    pub unix_ms: u64,
    pub request_id: String,
    /// Where it failed: an engine failure origin such as "model" or
    /// "workspace_admission", "engine" when none was recorded, or
    /// "admission" for a refused request.
    pub origin: &'static str,
    pub kind: String,
    /// The failure's message, truncated.
    pub message: String,
}

const RECENT_FAILURES: usize = 32;
const FAILURE_MESSAGE_CHARS: usize = 400;
static ENGINE_RECENT_FAILURES: std::sync::Mutex<VecDeque<EngineRecentFailure>> =
    std::sync::Mutex::new(VecDeque::new());

/// Keep `request_id`'s failure among the latest [`RECENT_FAILURES`], so
/// `/v1/metrics` shows why recent requests failed without the server log.
pub(crate) fn record_engine_request_failure(
    request_id: &str,
    origin: &'static str,
    kind: impl Into<String>,
    message: &str,
) {
    let failure = EngineRecentFailure {
        unix_ms: unix_ms(),
        request_id: request_id.to_string(),
        origin,
        kind: kind.into(),
        message: message.chars().take(FAILURE_MESSAGE_CHARS).collect(),
    };
    let mut failures = ENGINE_RECENT_FAILURES
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if failures.len() == RECENT_FAILURES {
        failures.pop_front();
    }
    failures.push_back(failure);
}

/// Held by tests that assert on the shared failure ring, so one test's
/// burst of failures cannot evict another's entry mid-assertion.
#[cfg(test)]
pub(crate) static RECENT_FAILURES_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn recent_failures_snapshot() -> Vec<EngineRecentFailure> {
    ENGINE_RECENT_FAILURES
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .iter()
        .cloned()
        .collect()
}

/// The metric label of a failure origin.
pub(crate) const fn failure_origin_label(origin: FailureOrigin) -> &'static str {
    match origin {
        FailureOrigin::AdapterPlanning => "adapter_planning",
        FailureOrigin::DispatchCoordination => "dispatch_coordination",
        FailureOrigin::WorkspaceAdmission => "workspace_admission",
        FailureOrigin::ExecutorValidation => "executor_validation",
        FailureOrigin::Model => "model",
        FailureOrigin::StreamDelivery => "stream_delivery",
        FailureOrigin::StateCommit => "state_commit",
        FailureOrigin::Cleanup => "cleanup",
        FailureOrigin::Panic => "panic",
    }
}

static ENGINE_WORKSPACE_CAPPED_SESSIONS: AtomicU64 = AtomicU64::new(0);

/// A session's batch width became capped (`true`) or its cap was cleared.
pub(crate) fn record_workspace_cap_change(capped: bool) {
    if capped {
        saturating_atomic_add(&ENGINE_WORKSPACE_CAPPED_SESSIONS, 1);
    } else {
        saturating_atomic_sub(&ENGINE_WORKSPACE_CAPPED_SESSIONS, 1);
    }
}

pub(crate) fn begin_engine_physical_workspace(
    resources: super::ResourceVector,
) -> EnginePhysicalWorkspaceMetricsGuard {
    let bytes = workspace_domain_bytes(resources);
    for ((current, high_water), bytes) in ENGINE_PHYSICAL_WORKSPACE_CURRENT_BYTES
        .iter()
        .zip(ENGINE_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES.iter())
        .zip(bytes)
    {
        let observed = saturating_atomic_add(current, bytes);
        high_water.fetch_max(observed, Ordering::Relaxed);
    }
    EnginePhysicalWorkspaceMetricsGuard { bytes }
}

pub(crate) fn record_engine_physical_cohort_wait(duration: Duration) {
    record_duration(
        duration,
        &ENGINE_PHYSICAL_COHORT_WAIT_NANOS,
        &ENGINE_PHYSICAL_COHORT_WAIT_OBSERVATIONS,
        &ENGINE_PHYSICAL_COHORT_WAIT_MAX_NANOS,
    );
}

pub(crate) fn record_engine_physical_permit_wait(duration: Duration) {
    record_duration(
        duration,
        &ENGINE_PHYSICAL_PERMIT_WAIT_NANOS,
        &ENGINE_PHYSICAL_PERMIT_WAIT_OBSERVATIONS,
        &ENGINE_PHYSICAL_PERMIT_WAIT_MAX_NANOS,
    );
}

pub(crate) fn record_engine_workspace_wait(outcome: EngineWorkspaceWaitOutcome) {
    saturating_atomic_add(&ENGINE_PHYSICAL_WORKSPACE_WAITS[outcome.index()], 1);
}

pub(crate) fn record_engine_physical_fallback(reason: EnginePhysicalFallbackReason) {
    saturating_atomic_add(&ENGINE_PHYSICAL_FALLBACK_REASONS[reason.index()], 1);
}

pub(crate) fn record_engine_physical_defer(reason: EnginePhysicalDeferReason) {
    saturating_atomic_add(&ENGINE_PHYSICAL_DEFER_REASONS[reason.index()], 1);
}

fn workspace_domain_bytes(resources: super::ResourceVector) -> [u64; 4] {
    [
        resources.host_bytes,
        resources.device_bytes,
        resources.unified_bytes,
        resources.temporary_bytes,
    ]
    .map(|amount| match amount {
        ResourceAmount::Known(bytes) => bytes,
        ResourceAmount::Unknown => 0,
    })
}

fn duration_nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn record_duration(
    duration: Duration,
    total: &AtomicU64,
    observations: &AtomicU64,
    maximum: &AtomicU64,
) {
    let nanos = duration_nanos(duration);
    saturating_atomic_add(total, nanos);
    saturating_atomic_add(observations, 1);
    maximum.fetch_max(nanos, Ordering::Relaxed);
}

fn duration_snapshot(
    total: &AtomicU64,
    observations: &AtomicU64,
    maximum: &AtomicU64,
) -> EngineDurationMetricsSnapshot {
    EngineDurationMetricsSnapshot {
        observations_total: observations.load(Ordering::Relaxed),
        total_seconds: Duration::from_nanos(total.load(Ordering::Relaxed)).as_secs_f64(),
        max_seconds: Duration::from_nanos(maximum.load(Ordering::Relaxed)).as_secs_f64(),
    }
}

fn saturating_atomic_add(value: &AtomicU64, amount: u64) -> u64 {
    match value.try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_add(amount))
    }) {
        Ok(previous) => previous.saturating_add(amount),
        Err(current) => current,
    }
}

fn saturating_atomic_sub(value: &AtomicU64, amount: u64) {
    let _ = value.try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_sub(amount))
    });
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineBatchMetricsSnapshot {
    pub incremental_prefill_quanta_committed_total: u64,
    pub incremental_prefill_tokens_committed_total: u64,
    pub multispan_prefill_requests_total: u64,
    pub tensor_batches_total: u64,
    pub tensor_static_batches_total: u64,
    pub tensor_continuous_batches_total: u64,
    pub tensor_continuous_multirow_batches_total: u64,
    pub request_parallel_batches_total: u64,
    pub physical_batch_rejections_total: u64,
    pub tensor_batch_max_width: u64,
    pub tensor_batch_rows_total: u64,
    pub tensor_batch_capacity_rows_total: u64,
    pub tensor_batch_useful_elements_total: u64,
    pub tensor_batch_materialized_elements_total: u64,
    pub batch_workspace_bytes_total: u64,
    pub dispatch_states: EngineDispatchStateMetricsSnapshot,
    pub failure_origins: EngineFailureOriginMetricsSnapshot,
    pub deadline_phases: EngineDeadlinePhaseMetricsSnapshot,
    pub workspace_domains: EngineWorkspaceDomainMetricsSnapshot,
    pub tensor_batch_fill_ratio: f64,
    pub tensor_batch_padding_ratio: f64,
    pub model_tensor_batches_total: u64,
    pub model_tensor_batch_rows_total: u64,
    pub model_tensor_batch_max_width: u64,
    pub model_scalar_row_dispatches_total: u64,
    pub model_decode_calls_total: u64,
    pub model_tensor_multirow_calls_total: u64,
    /// Actual forwards by exact tensor width 1..=64; key 0 is overflow above 64.
    pub model_tensor_batch_width_counts: BTreeMap<u64, u64>,
    /// Physical dispatch time by row count and phase.
    pub physical_dispatch_widths: Vec<EngineDispatchWidthTime>,
    pub capacity_refusals: EngineCapacityRefusalMetricsSnapshot,
    pub workspace_capped_sessions: u64,
    /// The latest failed and refused requests with their messages.
    pub recent_failures: Vec<EngineRecentFailure>,
    pub capacity_suspensions_total: u64,
    pub capacity_replay_tokens_total: u64,
    pub capacity_replay_capped_total: u64,
    pub recompute_preemptions_total: u64,
    pub claim_deadlock_aborts_total: u64,
    pub kv_blocked_requests: u64,
    pub realtime_reserve_deferrals_total: u64,
    pub asr_encoder_live_yields_total: u64,
    pub stream_pacing_transitions_total: u64,
    pub continuous_envelope_scalar_fallbacks_total: u64,
    pub physical_execution: EnginePhysicalExecutionMetricsSnapshot,
}

// Bound cardinality and remove allocation/locking from the model-call hot path.
// Overflow cannot be interpreted as an exact width by the evidence runner.
const EXACT_MODEL_WIDTH_LIMIT: usize = 64;
struct ModelWidthCounts([AtomicU64; EXACT_MODEL_WIDTH_LIMIT + 1]);
impl ModelWidthCounts {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; EXACT_MODEL_WIDTH_LIMIT + 1])
    }

    fn record(&self, call: EngineModelCall) {
        if let EngineModelCall::NativeTensor { rows, .. } = call {
            if rows == 0 {
                return;
            }
            let bucket = if rows <= EXACT_MODEL_WIDTH_LIMIT {
                rows
            } else {
                0
            };
            self.0[bucket].fetch_add(1, Ordering::Relaxed);
        }
    }

    fn snapshot(&self) -> BTreeMap<u64, u64> {
        self.0
            .iter()
            .enumerate()
            .filter_map(|(width, count)| {
                let count = count.load(Ordering::Relaxed);
                (count > 0).then_some((width as u64, count))
            })
            .collect()
    }
}
static ENGINE_MODEL_WIDTH_COUNTS: ModelWidthCounts = ModelWidthCounts::new();
static ENGINE_CAPACITY_SUSPENSIONS: AtomicU64 = AtomicU64::new(0);
static ENGINE_CAPACITY_REPLAY_TOKENS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_capacity_suspension() {
    ENGINE_CAPACITY_SUSPENSIONS.fetch_add(1, Ordering::Relaxed);
}
pub(crate) fn record_capacity_replay(tokens: usize) {
    ENGINE_CAPACITY_REPLAY_TOKENS.fetch_add(tokens as u64, Ordering::Relaxed);
}

static ENGINE_CAPACITY_REPLAY_CAPPED: AtomicU64 = AtomicU64::new(0);

/// Every replayable claim holder had reached its replay cap, so capacity
/// pressure fell through to the claim-deadlock breaker.
pub(crate) fn record_capacity_replay_capped() {
    ENGINE_CAPACITY_REPLAY_CAPPED.fetch_add(1, Ordering::Relaxed);
}

static ENGINE_RECOMPUTE_PREEMPTIONS: AtomicU64 = AtomicU64::new(0);
static ENGINE_CLAIM_DEADLOCK_ABORTS: AtomicU64 = AtomicU64::new(0);
static ENGINE_KV_BLOCKED_REQUESTS: AtomicU64 = AtomicU64::new(0);

/// An unpublished session released for capacity and restarted from scratch.
pub(crate) fn record_recompute_preemption() {
    ENGINE_RECOMPUTE_PREEMPTIONS.fetch_add(1, Ordering::Relaxed);
}

/// A request failed because every claim holder was waiting to grow.
pub(crate) fn record_claim_deadlock_abort() {
    ENGINE_CLAIM_DEADLOCK_ABORTS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_kv_blocked_requests(requests: usize) {
    ENGINE_KV_BLOCKED_REQUESTS.store(requests as u64, Ordering::Relaxed);
}

static ENGINE_REALTIME_RESERVE_DEFERRALS: AtomicU64 = AtomicU64::new(0);

/// A Batch or Background request waited for the real-time reserve of its
/// lane; recorded once per request.
pub(crate) fn record_realtime_reserve_deferral() {
    ENGINE_REALTIME_RESERVE_DEFERRALS.fetch_add(1, Ordering::Relaxed);
}

static ENGINE_ASR_ENCODER_LIVE_YIELDS: AtomicU64 = AtomicU64::new(0);

/// A batch long-audio encode gave the device up between two window groups
/// because its model had live demand.
pub(crate) fn record_asr_encoder_live_yield() {
    ENGINE_ASR_ENCODER_LIVE_YIELDS.fetch_add(1, Ordering::Relaxed);
}

static ENGINE_STREAM_PACING_TRANSITIONS: AtomicU64 = AtomicU64::new(0);

/// A speech stream ran far enough ahead of real time to be scheduled from
/// the Batch class's share.
pub(crate) fn record_stream_pacing_transition() {
    ENGINE_STREAM_PACING_TRANSITIONS.fetch_add(1, Ordering::Relaxed);
}

static ENGINE_INCREMENTAL_PREFILL_QUANTA_COMMITTED: AtomicU64 = AtomicU64::new(0);
static ENGINE_INCREMENTAL_PREFILL_TOKENS_COMMITTED: AtomicU64 = AtomicU64::new(0);
static ENGINE_MULTISPAN_PREFILL_REQUESTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_engine_incremental_prefill_commit(tokens: usize, became_multispan: bool) {
    ENGINE_INCREMENTAL_PREFILL_QUANTA_COMMITTED.fetch_add(1, Ordering::Relaxed);
    ENGINE_INCREMENTAL_PREFILL_TOKENS_COMMITTED.fetch_add(tokens as u64, Ordering::Relaxed);
    if became_multispan {
        ENGINE_MULTISPAN_PREFILL_REQUESTS.fetch_add(1, Ordering::Relaxed);
    }
}

static ENGINE_INTER_TOKEN_LATENCY: HistogramFamily = HistogramFamily::new(
    "izwi_engine_inter_token_latency_seconds",
    "Gap between successive committed tokens (audio frames for speech models) of one request; a commit of k tokens after a gap g counts k gaps of g/k.",
    &["model", "task"],
    buckets::INTER_TOKEN_SECONDS,
);
static ENGINE_STEP_HOST_SECONDS: HistogramFamily = HistogramFamily::new(
    "izwi_engine_step_host_seconds",
    "Host time of one engine step phase under the step gate: prepare (scheduling and batch planning), commit (state commit of one physical batch) and deliver (stream delivery and terminal routing).",
    &["phase"],
    buckets::STEP_SECONDS,
);
static ENGINE_BATCH_ROWS: HistogramFamily = HistogramFamily::new(
    "izwi_engine_batch_rows",
    "Rows in one dispatched physical batch.",
    &[],
    buckets::BATCH_ROWS,
);
static ENGINE_BATCH_TOKENS: HistogramFamily = HistogramFamily::new(
    "izwi_engine_batch_tokens",
    "Work units in one dispatched physical batch: tokens for text models, frames or samples for speech models.",
    &[],
    buckets::BATCH_TOKENS,
);
static ASR_PREPARATION_BATCH_ROWS: HistogramFamily = HistogramFamily::new(
    "izwi_asr_preparation_batch_rows",
    "Requests one cross-request ASR encoder batch ran in one device call.",
    &["model"],
    buckets::BATCH_ROWS,
);

/// Record the requests one ASR encoder preparation batch of `model` ran.
pub(crate) fn record_asr_preparation_batch_rows(model: &str, rows: usize) {
    ASR_PREPARATION_BATCH_ROWS.observe(&[model], rows as f64);
}

/// Observations and total rows of `model`'s preparation batch histogram.
#[cfg(test)]
pub(crate) fn asr_preparation_batch_rows_totals(model: &str) -> (u64, f64) {
    let snapshot = ASR_PREPARATION_BATCH_ROWS.series(&[model]).snapshot();
    (snapshot.count, snapshot.sum)
}

static ASR_ENCODER_PASS_ROWS: HistogramFamily = HistogramFamily::new(
    "izwi_asr_encoder_pass_rows",
    "Requests one ASR encoder pass carried, by the length bucket its rows were queued in (the bucket's longest clip, in seconds). Only families that queue by length report it.",
    &["model", "max_audio_seconds"],
    buckets::BATCH_ROWS,
);

/// Record the requests one encoder pass of `model` carried from the queue
/// of clips up to `max_audio_seconds` long.
pub(crate) fn record_asr_encoder_pass_rows(model: &str, max_audio_seconds: f64, rows: usize) {
    ASR_ENCODER_PASS_ROWS.observe(&[model, &format!("{max_audio_seconds:.2}")], rows as f64);
}

static ASR_ENCODER_QUEUE_WAIT_SECONDS: HistogramFamily = HistogramFamily::new(
    "izwi_asr_encoder_queue_wait_seconds",
    "Seconds a request waited in front of its ASR encoder, from the end of its host features to the encoder batch that took it.",
    &["model"],
    buckets::STEP_SECONDS,
);

/// Record how long a request of `model` waited for its encoder batch.
pub(crate) fn record_asr_encoder_queue_wait(model: &str, waited: Duration) {
    ASR_ENCODER_QUEUE_WAIT_SECONDS.observe_duration(&[model], waited);
}

/// Observations of `model`'s encoder queue wait histogram.
#[cfg(test)]
pub(crate) fn asr_encoder_queue_wait_count(model: &str) -> u64 {
    ASR_ENCODER_QUEUE_WAIT_SECONDS
        .series(&[model])
        .snapshot()
        .count
}

static ASR_LONG_FILE_SECONDS: HistogramFamily = HistogramFamily::new(
    "izwi_asr_long_file_seconds",
    "Seconds of one stage of a long file transcribed as concurrent chunks: decode (encoded file to samples), plan (end of the decode to the chunk plan), first_chunk (start to the first committed chunk) and total, once per file; row_wait (a chunk waiting for a free row) once per chunk. Stages overlap: chunks start while the file is still being decoded.",
    &["model", "stage"],
    buckets::REQUEST_SECONDS,
);

/// One stage of a long file, the `stage` label of
/// `izwi_asr_long_file_seconds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsrFileStage {
    Decode,
    Plan,
    RowWait,
    FirstChunk,
    Total,
}

impl AsrFileStage {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Plan => "plan",
            Self::RowWait => "row_wait",
            Self::FirstChunk => "first_chunk",
            Self::Total => "total",
        }
    }
}

/// Record `elapsed_ms` of one stage of a long file `model` transcribed.
pub(crate) fn record_asr_file_stage(model: &str, stage: AsrFileStage, elapsed_ms: f64) {
    ASR_LONG_FILE_SECONDS
        .series(&[model, stage.as_str()])
        .observe(elapsed_ms.max(0.0) / 1000.0);
}

static ASR_PHASE_SECONDS: HistogramFamily = HistogramFamily::new(
    "izwi_asr_phase_seconds",
    "Seconds an ASR model spent in one phase: per request for host work (decode_audio, features), per physical call for device-thread work (encoder, prefill, decode, detok). Device phases are device-thread time; IZWI_ASR_PHASE_SYNC=1 makes CUDA phases wait for the device first.",
    &["model", "phase"],
    buckets::STEP_SECONDS,
);

/// One phase of an ASR request, the `phase` label of `izwi_asr_phase_seconds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsrPhase {
    /// Decoding the uploaded file into samples, on a host worker.
    DecodeAudio,
    /// Resampling and log-mel features computed on a host worker.
    Features,
    /// One encoder (preparation) batch on the device thread.
    Encoder,
    /// One engine dispatch whose rows prefill.
    Prefill,
    /// One engine dispatch of decode steps.
    Decode,
    /// Detokenisation inside one engine dispatch.
    Detok,
    /// Nemotron Transcribe prefill by decoder layer kind, under
    /// `IZWI_NEMOTRON_TRANSCRIBE_PREFILL_PROFILE` only.
    PrefillMamba,
    PrefillMoe,
    PrefillAttention,
}

impl AsrPhase {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::DecodeAudio => "decode_audio",
            Self::Features => "features",
            Self::Encoder => "encoder",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Detok => "detok",
            Self::PrefillMamba => "prefill_mamba",
            Self::PrefillMoe => "prefill_moe",
            Self::PrefillAttention => "prefill_attention",
        }
    }
}

/// Record `elapsed` seconds of `model`'s `phase`.
pub(crate) fn record_asr_phase(model: &str, phase: AsrPhase, elapsed: Duration) {
    ASR_PHASE_SECONDS.observe_duration(&[model, phase.as_str()], elapsed);
}

/// Record a device-thread phase that started at `started`. With
/// `IZWI_ASR_PHASE_SYNC=1` a CUDA phase first waits for the work it queued,
/// so the time is device time rather than launch time.
pub(crate) fn record_asr_device_phase(model: &str, phase: AsrPhase, started: Instant) {
    asr_phase_sync();
    record_asr_phase(model, phase, started.elapsed());
}

/// Whether device-thread ASR phases synchronize the device before they are
/// recorded (`IZWI_ASR_PHASE_SYNC`, off by default: it costs throughput).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn asr_phase_sync_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_ASR_PHASE_SYNC", false));
    ENABLED.get()
}

/// Waits for the calling thread's current CUDA context when phase sync is on.
/// A no-op on other backends and off a device thread.
pub(crate) fn asr_phase_sync() {
    #[cfg(feature = "cuda")]
    if asr_phase_sync_enabled() {
        if let Err(error) = cudarc::driver::result::ctx::synchronize() {
            tracing::debug!("ASR phase sync skipped: {error}");
        }
    }
}

thread_local! {
    /// Detokenisation time on this thread since the last
    /// [`take_asr_detok`], in nanoseconds.
    static ASR_DETOK_NANOS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Adds its lifetime to this thread's detokenisation clock when dropped.
pub(crate) struct AsrDetokScope(Instant);

impl Drop for AsrDetokScope {
    fn drop(&mut self) {
        let nanos = u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        ASR_DETOK_NANOS.with(|clock| clock.set(clock.get().saturating_add(nanos)));
    }
}

/// Times one detokenisation call on this thread's clock.
pub(crate) fn asr_detok_scope() -> AsrDetokScope {
    AsrDetokScope(Instant::now())
}

/// The detokenisation time this thread accumulated since the last call.
pub(crate) fn take_asr_detok() -> Duration {
    Duration::from_nanos(ASR_DETOK_NANOS.with(|clock| clock.replace(0)))
}

/// Observations and total seconds of `model`'s `phase`.
#[cfg(test)]
pub(crate) fn asr_phase_totals(model: &str, phase: AsrPhase) -> (u64, f64) {
    let snapshot = ASR_PHASE_SECONDS
        .series(&[model, phase.as_str()])
        .snapshot();
    (snapshot.count, snapshot.sum)
}

static ENGINE_MODEL_CALLS_PER_STEP: HistogramFamily = HistogramFamily::new(
    "izwi_engine_model_calls_per_step",
    "Model calls one engine step dispatched: one per tensor batch or serial row, one per row of a request-parallel batch.",
    &[],
    buckets::BATCH_ROWS,
);

static ENGINE_DEVICE_IDLE_SECONDS: HistogramFamily = HistogramFamily::new(
    "izwi_engine_device_idle_seconds",
    "Time a device waited between the end of one model step and the start of the next while the engine had work: the host gap (commit, delivery, prepare, dispatch) between steps.",
    &["device"],
    buckets::STEP_SECONDS,
);

/// Record the device idle gap before a model step that followed another
/// step without the engine going idle in between.
pub(crate) fn record_engine_device_idle(device: &str, idle: Duration) {
    ENGINE_DEVICE_IDLE_SECONDS.observe_duration(&[device], idle);
}

static ENGINE_DEVICE_QUEUE_WAIT_SECONDS: HistogramFamily = HistogramFamily::new(
    "izwi_engine_device_queue_wait_seconds",
    "Time a model dispatch waited on its device's queue before it started, by the workload class it was arbitrated as.",
    &["device", "class"],
    buckets::STEP_SECONDS,
);

/// Record how long a model dispatch waited for its device.
pub(crate) fn record_engine_device_queue_wait(device: &str, class: &str, waited: Duration) {
    ENGINE_DEVICE_QUEUE_WAIT_SECONDS.observe_duration(&[device, class], waited);
}

/// Observations and total seconds of one device's idle histogram.
#[cfg(test)]
pub(crate) fn engine_device_idle_totals(device: &str) -> (u64, f64) {
    let snapshot = ENGINE_DEVICE_IDLE_SECONDS.series(&[device]).snapshot();
    (snapshot.count, snapshot.sum)
}

/// Model entries one dispatched physical batch made.
pub(crate) fn model_calls_for_dispatch(dispatch: BatchDispatch) -> usize {
    match dispatch.kind {
        BatchDispatchKind::NotDispatched => 0,
        BatchDispatchKind::RequestParallel => dispatch.width,
        BatchDispatchKind::Serial
        | BatchDispatchKind::TensorStatic
        | BatchDispatchKind::TensorContinuous
        | BatchDispatchKind::TensorMixed => 1,
    }
}

static ENGINE_MIXED_ROWS: HistogramFamily = HistogramFamily::new(
    "izwi_engine_mixed_rows",
    "Rows of each phase in one committed mixed prefill+decode batch.",
    &["phase"],
    buckets::BATCH_ROWS,
);
static ENGINE_MIXED_TOKENS: HistogramFamily = HistogramFamily::new(
    "izwi_engine_mixed_tokens",
    "Tokens (decode rows plus prefill spans) in one committed mixed prefill+decode batch.",
    &[],
    buckets::BATCH_TOKENS,
);

/// Record one committed mixed batch: its decode and prefill rows and its
/// tokens.
pub(crate) fn record_engine_mixed_batch(decode_rows: usize, prefill_rows: usize, tokens: usize) {
    ENGINE_MIXED_ROWS.observe(&["decode"], decode_rows as f64);
    ENGINE_MIXED_ROWS.observe(&["prefill"], prefill_rows as f64);
    ENGINE_MIXED_TOKENS.observe(&[], tokens as f64);
}

/// Record the model calls of one committed engine step that dispatched work.
pub(crate) fn record_engine_step_model_calls(calls: usize) {
    if calls > 0 {
        ENGINE_MODEL_CALLS_PER_STEP.observe(&[], calls as f64);
    }
}

/// Host phases of one engine step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngineStepPhase {
    Prepare,
    Commit,
    Deliver,
}

impl EngineStepPhase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::Commit => "commit",
            Self::Deliver => "deliver",
        }
    }
}

pub(crate) fn record_engine_step_phase(phase: EngineStepPhase, elapsed: Duration) {
    ENGINE_STEP_HOST_SECONDS.observe_duration(&[phase.as_str()], elapsed);
}

/// Record `tokens` tokens committed `gap` after the request's previous
/// commit. Tokens of one commit arrive together, so the gap is spread evenly
/// over them.
pub(crate) fn record_engine_inter_token_gap(model: &str, task: &str, gap: Duration, tokens: usize) {
    if tokens == 0 {
        return;
    }
    let series = ENGINE_INTER_TOKEN_LATENCY.series(&[model, task]);
    let per_token = gap.as_secs_f64() / tokens as f64;
    for _ in 0..tokens {
        series.observe(per_token);
    }
}

/// Append the engine histograms in the Prometheus text format.
pub fn push_engine_histograms(payload: &mut String) {
    ENGINE_INTER_TOKEN_LATENCY.render(payload);
    ENGINE_STEP_HOST_SECONDS.render(payload);
    ENGINE_BATCH_ROWS.render(payload);
    ENGINE_BATCH_TOKENS.render(payload);
    ENGINE_MODEL_CALLS_PER_STEP.render(payload);
    ASR_PREPARATION_BATCH_ROWS.render(payload);
    ASR_PHASE_SECONDS.render(payload);
    ASR_LONG_FILE_SECONDS.render(payload);
    ASR_ENCODER_PASS_ROWS.render(payload);
    ASR_ENCODER_QUEUE_WAIT_SECONDS.render(payload);
    ENGINE_MIXED_ROWS.render(payload);
    ENGINE_MIXED_TOKENS.render(payload);
    ENGINE_DEVICE_IDLE_SECONDS.render(payload);
    ENGINE_DEVICE_QUEUE_WAIT_SECONDS.render(payload);
    payload.push_str(
        "# HELP izwi_engine_device_ops_off_thread_total Device operations (model calls, KV page operations, state allocation and frees) that ran off their device thread. Zero in a healthy process.\n\
         # TYPE izwi_engine_device_ops_off_thread_total counter\n",
    );
    payload.push_str(&format!(
        "izwi_engine_device_ops_off_thread_total {}\n",
        crate::backends::device_ops_off_thread_total()
    ));
    payload.push_str(
        "# HELP izwi_engine_device_frees_rerouted_total Device buffers whose last drop began off their CUDA device thread and was moved onto it (request-owned ASR encoder artifacts).\n\
         # TYPE izwi_engine_device_frees_rerouted_total counter\n",
    );
    payload.push_str(&format!(
        "izwi_engine_device_frees_rerouted_total {}\n",
        crate::backends::device_frees_rerouted_total()
    ));
}

pub fn engine_metric_catalog() -> &'static [EngineMetricDescriptor] {
    ENGINE_METRIC_CATALOG
}

pub(crate) fn record_engine_stream_backpressure() {
    ENGINE_STREAM_BACKPRESSURE_EVENTS.fetch_add(1, Ordering::Relaxed);
}

pub fn engine_stream_backpressure_total() -> u64 {
    ENGINE_STREAM_BACKPRESSURE_EVENTS.load(Ordering::Relaxed)
}

pub(crate) fn record_engine_stream_checkpoint_committed() {
    ENGINE_STREAM_CHECKPOINTS_COMMITTED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_engine_stream_checkpoint_rejection() {
    ENGINE_STREAM_CHECKPOINT_REJECTIONS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_engine_stream_delivery_failure() {
    ENGINE_STREAM_DELIVERY_FAILURES.fetch_add(1, Ordering::Relaxed);
}

pub fn engine_stream_metrics_snapshot() -> EngineStreamMetricsSnapshot {
    EngineStreamMetricsSnapshot {
        backpressure_total: engine_stream_backpressure_total(),
        checkpoints_committed_total: ENGINE_STREAM_CHECKPOINTS_COMMITTED.load(Ordering::Relaxed),
        checkpoint_rejections_total: ENGINE_STREAM_CHECKPOINT_REJECTIONS.load(Ordering::Relaxed),
        delivery_failures_total: ENGINE_STREAM_DELIVERY_FAILURES.load(Ordering::Relaxed),
    }
}

pub(crate) fn record_engine_execution_outcome(provenance: OutcomeProvenance) {
    let dispatch_index = match provenance.dispatch_state {
        DispatchState::NotStarted => 0,
        DispatchState::Started => 1,
        DispatchState::ProducedOutput => 2,
    };
    ENGINE_DISPATCH_STATE_ROWS[dispatch_index].fetch_add(1, Ordering::Relaxed);

    if let Some(origin) = provenance.failure_origin {
        let origin_index = match origin {
            FailureOrigin::AdapterPlanning => 0,
            FailureOrigin::DispatchCoordination => 1,
            FailureOrigin::WorkspaceAdmission => 2,
            FailureOrigin::ExecutorValidation => 3,
            FailureOrigin::Model => 4,
            FailureOrigin::StreamDelivery => 5,
            FailureOrigin::StateCommit => 6,
            FailureOrigin::Cleanup => 7,
            FailureOrigin::Panic => 8,
        };
        ENGINE_FAILURE_ORIGIN_ROWS[origin_index].fetch_add(1, Ordering::Relaxed);
    }

    if let Some(phase) = provenance.deadline_phase {
        let phase_index = match phase {
            DeadlinePhase::SchedulerQueue => 0,
            DeadlinePhase::DispatchWait => 1,
            DeadlinePhase::ModelExecution => 2,
            DeadlinePhase::StreamDelivery => 3,
            DeadlinePhase::TerminalDelivery => 4,
        };
        ENGINE_DEADLINE_PHASE_ROWS[phase_index].fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn record_engine_batch_dispatch(dispatch: BatchDispatch) {
    match dispatch.kind {
        BatchDispatchKind::TensorStatic => {
            ENGINE_TENSOR_BATCHES.fetch_add(1, Ordering::Relaxed);
            ENGINE_TENSOR_STATIC_BATCHES.fetch_add(1, Ordering::Relaxed);
            ENGINE_TENSOR_BATCH_MAX_WIDTH.fetch_max(dispatch.width as u64, Ordering::Relaxed);
        }
        BatchDispatchKind::TensorContinuous => {
            ENGINE_TENSOR_BATCHES.fetch_add(1, Ordering::Relaxed);
            ENGINE_TENSOR_CONTINUOUS_BATCHES.fetch_add(1, Ordering::Relaxed);
            ENGINE_TENSOR_BATCH_MAX_WIDTH.fetch_max(dispatch.width as u64, Ordering::Relaxed);
        }
        BatchDispatchKind::TensorMixed => {
            ENGINE_TENSOR_BATCHES.fetch_add(1, Ordering::Relaxed);
            ENGINE_TENSOR_BATCH_MAX_WIDTH.fetch_max(dispatch.width as u64, Ordering::Relaxed);
        }
        BatchDispatchKind::RequestParallel => {
            ENGINE_REQUEST_PARALLEL_BATCHES.fetch_add(1, Ordering::Relaxed);
        }
        BatchDispatchKind::Serial | BatchDispatchKind::NotDispatched => {}
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngineModelCall {
    /// One native tensor call consumed all live rows.
    NativeTensor { mode: NativeBatchMode, rows: usize },
    /// The envelope was executed as one scalar call per live row.
    ScalarRows {
        envelope: NativeBatchMode,
        rows: usize,
    },
}

pub(crate) fn record_engine_model_call(call: EngineModelCall) {
    ENGINE_MODEL_WIDTH_COUNTS.record(call);
    match call {
        EngineModelCall::NativeTensor { mode, rows } => {
            debug_assert!(mode != NativeBatchMode::None);
            let rows = rows.max(1) as u64;
            ENGINE_MODEL_DECODE_CALLS.fetch_add(1, Ordering::Relaxed);
            ENGINE_MODEL_TENSOR_BATCHES.fetch_add(1, Ordering::Relaxed);
            ENGINE_MODEL_TENSOR_BATCH_ROWS.fetch_add(rows, Ordering::Relaxed);
            ENGINE_MODEL_TENSOR_BATCH_MAX_WIDTH.fetch_max(rows, Ordering::Relaxed);
            if rows >= 2 {
                ENGINE_MODEL_TENSOR_MULTIROW_CALLS.fetch_add(1, Ordering::Relaxed);
            }
        }
        EngineModelCall::ScalarRows { envelope, rows } => {
            let rows = rows.max(1) as u64;
            // Scalar fallback means one distinct model call per row, not one
            // tensor call whose width happens to equal the envelope width.
            ENGINE_MODEL_DECODE_CALLS.fetch_add(rows, Ordering::Relaxed);
            ENGINE_MODEL_SCALAR_ROW_DISPATCHES.fetch_add(rows, Ordering::Relaxed);
            if envelope == NativeBatchMode::Continuous {
                ENGINE_CONTINUOUS_ENVELOPE_SCALAR_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

pub(crate) fn record_engine_physical_batch(batch: &PhysicalBatch, dispatch: BatchDispatch) {
    if dispatch.kind == BatchDispatchKind::NotDispatched {
        ENGINE_PHYSICAL_BATCH_REJECTIONS.fetch_add(1, Ordering::Relaxed);
        return;
    }

    let useful_elements = batch.rows.iter().fold(0u64, |total, row| {
        total.saturating_add(row.cost.tensor_elements)
    });
    let work_units = batch.rows.iter().fold(0u64, |total, row| {
        total.saturating_add(row.cost.logical_units)
    });
    ENGINE_BATCH_ROWS.observe(&[], batch.rows.len() as f64);
    ENGINE_BATCH_TOKENS.observe(&[], work_units as f64);
    saturating_atomic_add(&ENGINE_PHYSICAL_BATCHES, 1);
    ENGINE_PHYSICAL_BATCH_MAX_WIDTH.fetch_max(batch.rows.len() as u64, Ordering::Relaxed);
    saturating_atomic_add(&ENGINE_PHYSICAL_BATCH_ROWS, batch.rows.len() as u64);
    saturating_atomic_add(
        &ENGINE_PHYSICAL_BATCH_CAPACITY_ROWS,
        batch.budget.max_rows as u64,
    );
    saturating_atomic_add(&ENGINE_PHYSICAL_BATCH_USEFUL_ELEMENTS, useful_elements);
    saturating_atomic_add(
        &ENGINE_PHYSICAL_BATCH_MATERIALIZED_ELEMENTS,
        batch.materialized_tensor_elements,
    );

    let workspace_bytes = batch.workspace.workspace_bytes().unwrap_or(0);
    ENGINE_BATCH_WORKSPACE_BYTES.fetch_add(workspace_bytes, Ordering::Relaxed);
    for (index, amount) in [
        batch.workspace.host_bytes,
        batch.workspace.device_bytes,
        batch.workspace.unified_bytes,
        batch.workspace.temporary_bytes,
    ]
    .into_iter()
    .enumerate()
    {
        if let ResourceAmount::Known(bytes) = amount {
            ENGINE_WORKSPACE_DOMAIN_BYTES[index].fetch_add(bytes, Ordering::Relaxed);
        }
    }
    if !matches!(
        dispatch.kind,
        BatchDispatchKind::TensorStatic
            | BatchDispatchKind::TensorContinuous
            | BatchDispatchKind::TensorMixed
    ) {
        record_engine_batch_dispatch(dispatch);
        return;
    }

    record_engine_batch_dispatch(dispatch);
    if dispatch.kind == BatchDispatchKind::TensorContinuous && batch.rows.len() >= 2 {
        ENGINE_TENSOR_CONTINUOUS_MULTIROW_BATCHES.fetch_add(1, Ordering::Relaxed);
    }
    ENGINE_TENSOR_BATCH_ROWS.fetch_add(batch.rows.len() as u64, Ordering::Relaxed);
    ENGINE_TENSOR_BATCH_CAPACITY_ROWS.fetch_add(batch.budget.max_rows as u64, Ordering::Relaxed);
    ENGINE_TENSOR_BATCH_USEFUL_ELEMENTS.fetch_add(useful_elements, Ordering::Relaxed);
    ENGINE_TENSOR_BATCH_MATERIALIZED_ELEMENTS
        .fetch_add(batch.materialized_tensor_elements, Ordering::Relaxed);
}

pub fn engine_tensor_batches_total() -> u64 {
    ENGINE_TENSOR_BATCHES.load(Ordering::Relaxed)
}

pub fn engine_request_parallel_batches_total() -> u64 {
    ENGINE_REQUEST_PARALLEL_BATCHES.load(Ordering::Relaxed)
}

pub fn engine_tensor_batch_max_width() -> u64 {
    ENGINE_TENSOR_BATCH_MAX_WIDTH.load(Ordering::Relaxed)
}

pub fn engine_physical_execution_metrics_snapshot() -> EnginePhysicalExecutionMetricsSnapshot {
    let rows = ENGINE_PHYSICAL_BATCH_ROWS.load(Ordering::Relaxed);
    let capacity_rows = ENGINE_PHYSICAL_BATCH_CAPACITY_ROWS.load(Ordering::Relaxed);
    let useful_elements = ENGINE_PHYSICAL_BATCH_USEFUL_ELEMENTS.load(Ordering::Relaxed);
    let materialized_elements = ENGINE_PHYSICAL_BATCH_MATERIALIZED_ELEMENTS.load(Ordering::Relaxed);

    EnginePhysicalExecutionMetricsSnapshot {
        effective_mode: EnginePhysicalExecutionMode::from_metric_value(
            ENGINE_PHYSICAL_EXECUTION_MODE.load(Ordering::Relaxed),
        ),
        effective_cap: ENGINE_PHYSICAL_EXECUTION_CAP.load(Ordering::Relaxed),
        dispatches_in_flight: ENGINE_PHYSICAL_DISPATCHES_IN_FLIGHT.load(Ordering::Relaxed),
        dispatches_max_in_flight: ENGINE_PHYSICAL_DISPATCHES_MAX_IN_FLIGHT.load(Ordering::Relaxed),
        dispatches_started_total: ENGINE_PHYSICAL_DISPATCHES_STARTED.load(Ordering::Relaxed),
        dispatches_completed_total: ENGINE_PHYSICAL_DISPATCHES_COMPLETED.load(Ordering::Relaxed),
        dispatch_duration: duration_snapshot(
            &ENGINE_PHYSICAL_DISPATCH_DURATION_NANOS,
            &ENGINE_PHYSICAL_DISPATCH_DURATION_OBSERVATIONS,
            &ENGINE_PHYSICAL_DISPATCH_DURATION_MAX_NANOS,
        ),
        cohort_wait: duration_snapshot(
            &ENGINE_PHYSICAL_COHORT_WAIT_NANOS,
            &ENGINE_PHYSICAL_COHORT_WAIT_OBSERVATIONS,
            &ENGINE_PHYSICAL_COHORT_WAIT_MAX_NANOS,
        ),
        permit_wait: duration_snapshot(
            &ENGINE_PHYSICAL_PERMIT_WAIT_NANOS,
            &ENGINE_PHYSICAL_PERMIT_WAIT_OBSERVATIONS,
            &ENGINE_PHYSICAL_PERMIT_WAIT_MAX_NANOS,
        ),
        batches_total: ENGINE_PHYSICAL_BATCHES.load(Ordering::Relaxed),
        batch_max_width: ENGINE_PHYSICAL_BATCH_MAX_WIDTH.load(Ordering::Relaxed),
        batch_rows_total: rows,
        batch_capacity_rows_total: capacity_rows,
        batch_useful_elements_total: useful_elements,
        batch_materialized_elements_total: materialized_elements,
        batch_fill_ratio: ratio(rows, capacity_rows),
        batch_padding_ratio: ratio(
            materialized_elements.saturating_sub(useful_elements),
            materialized_elements,
        ),
        fallbacks: EnginePhysicalFallbackMetricsSnapshot {
            policy_disabled: ENGINE_PHYSICAL_FALLBACK_REASONS[0].load(Ordering::Relaxed),
            uncertified_profile: ENGINE_PHYSICAL_FALLBACK_REASONS[1].load(Ordering::Relaxed),
            backend_unsupported: ENGINE_PHYSICAL_FALLBACK_REASONS[2].load(Ordering::Relaxed),
            adapter_unsupported: ENGINE_PHYSICAL_FALLBACK_REASONS[3].load(Ordering::Relaxed),
            batch_incompatible: ENGINE_PHYSICAL_FALLBACK_REASONS[4].load(Ordering::Relaxed),
            resource_pressure: ENGINE_PHYSICAL_FALLBACK_REASONS[5].load(Ordering::Relaxed),
            dispatch_failure: ENGINE_PHYSICAL_FALLBACK_REASONS[6].load(Ordering::Relaxed),
        },
        defers: EnginePhysicalDeferMetricsSnapshot {
            cohort_formation: ENGINE_PHYSICAL_DEFER_REASONS[0].load(Ordering::Relaxed),
            execution_capacity: ENGINE_PHYSICAL_DEFER_REASONS[1].load(Ordering::Relaxed),
            workspace_capacity: ENGINE_PHYSICAL_DEFER_REASONS[2].load(Ordering::Relaxed),
            managed_cache_capacity: ENGINE_PHYSICAL_DEFER_REASONS[3].load(Ordering::Relaxed),
            transaction_limit: ENGINE_PHYSICAL_DEFER_REASONS[4].load(Ordering::Relaxed),
            phase_conflict: ENGINE_PHYSICAL_DEFER_REASONS[5].load(Ordering::Relaxed),
        },
        workspace_current: EngineWorkspaceDomainMetricsSnapshot {
            host: ENGINE_PHYSICAL_WORKSPACE_CURRENT_BYTES[0].load(Ordering::Relaxed),
            device: ENGINE_PHYSICAL_WORKSPACE_CURRENT_BYTES[1].load(Ordering::Relaxed),
            unified: ENGINE_PHYSICAL_WORKSPACE_CURRENT_BYTES[2].load(Ordering::Relaxed),
            temporary: ENGINE_PHYSICAL_WORKSPACE_CURRENT_BYTES[3].load(Ordering::Relaxed),
        },
        workspace_high_water: EngineWorkspaceDomainMetricsSnapshot {
            host: ENGINE_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES[0].load(Ordering::Relaxed),
            device: ENGINE_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES[1].load(Ordering::Relaxed),
            unified: ENGINE_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES[2].load(Ordering::Relaxed),
            temporary: ENGINE_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES[3].load(Ordering::Relaxed),
        },
        workspace_waits: EngineWorkspaceWaitMetricsSnapshot {
            retried: ENGINE_PHYSICAL_WORKSPACE_WAITS[0].load(Ordering::Relaxed),
            recovered: ENGINE_PHYSICAL_WORKSPACE_WAITS[1].load(Ordering::Relaxed),
            exhausted: ENGINE_PHYSICAL_WORKSPACE_WAITS[2].load(Ordering::Relaxed),
        },
    }
}

pub fn engine_batch_metrics_snapshot() -> EngineBatchMetricsSnapshot {
    let rows = ENGINE_TENSOR_BATCH_ROWS.load(Ordering::Relaxed);
    let capacity_rows = ENGINE_TENSOR_BATCH_CAPACITY_ROWS.load(Ordering::Relaxed);
    let useful_elements = ENGINE_TENSOR_BATCH_USEFUL_ELEMENTS.load(Ordering::Relaxed);
    let materialized_elements = ENGINE_TENSOR_BATCH_MATERIALIZED_ELEMENTS.load(Ordering::Relaxed);
    EngineBatchMetricsSnapshot {
        incremental_prefill_quanta_committed_total: ENGINE_INCREMENTAL_PREFILL_QUANTA_COMMITTED
            .load(Ordering::Relaxed),
        incremental_prefill_tokens_committed_total: ENGINE_INCREMENTAL_PREFILL_TOKENS_COMMITTED
            .load(Ordering::Relaxed),
        multispan_prefill_requests_total: ENGINE_MULTISPAN_PREFILL_REQUESTS.load(Ordering::Relaxed),
        tensor_batches_total: engine_tensor_batches_total(),
        tensor_static_batches_total: ENGINE_TENSOR_STATIC_BATCHES.load(Ordering::Relaxed),
        tensor_continuous_batches_total: ENGINE_TENSOR_CONTINUOUS_BATCHES.load(Ordering::Relaxed),
        tensor_continuous_multirow_batches_total: ENGINE_TENSOR_CONTINUOUS_MULTIROW_BATCHES
            .load(Ordering::Relaxed),
        request_parallel_batches_total: engine_request_parallel_batches_total(),
        physical_batch_rejections_total: ENGINE_PHYSICAL_BATCH_REJECTIONS.load(Ordering::Relaxed),
        tensor_batch_max_width: engine_tensor_batch_max_width(),
        tensor_batch_rows_total: rows,
        tensor_batch_capacity_rows_total: capacity_rows,
        tensor_batch_useful_elements_total: useful_elements,
        tensor_batch_materialized_elements_total: materialized_elements,
        batch_workspace_bytes_total: ENGINE_BATCH_WORKSPACE_BYTES.load(Ordering::Relaxed),
        dispatch_states: EngineDispatchStateMetricsSnapshot {
            not_started: ENGINE_DISPATCH_STATE_ROWS[0].load(Ordering::Relaxed),
            started: ENGINE_DISPATCH_STATE_ROWS[1].load(Ordering::Relaxed),
            produced_output: ENGINE_DISPATCH_STATE_ROWS[2].load(Ordering::Relaxed),
        },
        failure_origins: EngineFailureOriginMetricsSnapshot {
            adapter_planning: ENGINE_FAILURE_ORIGIN_ROWS[0].load(Ordering::Relaxed),
            dispatch_coordination: ENGINE_FAILURE_ORIGIN_ROWS[1].load(Ordering::Relaxed),
            workspace_admission: ENGINE_FAILURE_ORIGIN_ROWS[2].load(Ordering::Relaxed),
            executor_validation: ENGINE_FAILURE_ORIGIN_ROWS[3].load(Ordering::Relaxed),
            model: ENGINE_FAILURE_ORIGIN_ROWS[4].load(Ordering::Relaxed),
            stream_delivery: ENGINE_FAILURE_ORIGIN_ROWS[5].load(Ordering::Relaxed),
            state_commit: ENGINE_FAILURE_ORIGIN_ROWS[6].load(Ordering::Relaxed),
            cleanup: ENGINE_FAILURE_ORIGIN_ROWS[7].load(Ordering::Relaxed),
            panic: ENGINE_FAILURE_ORIGIN_ROWS[8].load(Ordering::Relaxed),
        },
        deadline_phases: EngineDeadlinePhaseMetricsSnapshot {
            scheduler_queue: ENGINE_DEADLINE_PHASE_ROWS[0].load(Ordering::Relaxed),
            dispatch_wait: ENGINE_DEADLINE_PHASE_ROWS[1].load(Ordering::Relaxed),
            model_execution: ENGINE_DEADLINE_PHASE_ROWS[2].load(Ordering::Relaxed),
            stream_delivery: ENGINE_DEADLINE_PHASE_ROWS[3].load(Ordering::Relaxed),
            terminal_delivery: ENGINE_DEADLINE_PHASE_ROWS[4].load(Ordering::Relaxed),
        },
        workspace_domains: EngineWorkspaceDomainMetricsSnapshot {
            host: ENGINE_WORKSPACE_DOMAIN_BYTES[0].load(Ordering::Relaxed),
            device: ENGINE_WORKSPACE_DOMAIN_BYTES[1].load(Ordering::Relaxed),
            unified: ENGINE_WORKSPACE_DOMAIN_BYTES[2].load(Ordering::Relaxed),
            temporary: ENGINE_WORKSPACE_DOMAIN_BYTES[3].load(Ordering::Relaxed),
        },
        tensor_batch_fill_ratio: ratio(rows, capacity_rows),
        tensor_batch_padding_ratio: ratio(
            materialized_elements.saturating_sub(useful_elements),
            materialized_elements,
        ),
        model_tensor_batches_total: ENGINE_MODEL_TENSOR_BATCHES.load(Ordering::Relaxed),
        model_tensor_batch_rows_total: ENGINE_MODEL_TENSOR_BATCH_ROWS.load(Ordering::Relaxed),
        model_tensor_batch_max_width: ENGINE_MODEL_TENSOR_BATCH_MAX_WIDTH.load(Ordering::Relaxed),
        model_scalar_row_dispatches_total: ENGINE_MODEL_SCALAR_ROW_DISPATCHES
            .load(Ordering::Relaxed),
        model_decode_calls_total: ENGINE_MODEL_DECODE_CALLS.load(Ordering::Relaxed),
        model_tensor_multirow_calls_total: ENGINE_MODEL_TENSOR_MULTIROW_CALLS
            .load(Ordering::Relaxed),
        model_tensor_batch_width_counts: ENGINE_MODEL_WIDTH_COUNTS.snapshot(),
        physical_dispatch_widths: ENGINE_DISPATCH_WIDTH_TIMES.snapshot(),
        capacity_refusals: capacity_refusals_snapshot(),
        workspace_capped_sessions: ENGINE_WORKSPACE_CAPPED_SESSIONS.load(Ordering::Relaxed),
        recent_failures: recent_failures_snapshot(),
        capacity_suspensions_total: ENGINE_CAPACITY_SUSPENSIONS.load(Ordering::Relaxed),
        capacity_replay_tokens_total: ENGINE_CAPACITY_REPLAY_TOKENS.load(Ordering::Relaxed),
        capacity_replay_capped_total: ENGINE_CAPACITY_REPLAY_CAPPED.load(Ordering::Relaxed),
        recompute_preemptions_total: ENGINE_RECOMPUTE_PREEMPTIONS.load(Ordering::Relaxed),
        claim_deadlock_aborts_total: ENGINE_CLAIM_DEADLOCK_ABORTS.load(Ordering::Relaxed),
        kv_blocked_requests: ENGINE_KV_BLOCKED_REQUESTS.load(Ordering::Relaxed),
        realtime_reserve_deferrals_total: ENGINE_REALTIME_RESERVE_DEFERRALS.load(Ordering::Relaxed),
        asr_encoder_live_yields_total: ENGINE_ASR_ENCODER_LIVE_YIELDS.load(Ordering::Relaxed),
        stream_pacing_transitions_total: ENGINE_STREAM_PACING_TRANSITIONS.load(Ordering::Relaxed),
        continuous_envelope_scalar_fallbacks_total: ENGINE_CONTINUOUS_ENVELOPE_SCALAR_FALLBACKS
            .load(Ordering::Relaxed),
        physical_execution: engine_physical_execution_metrics_snapshot(),
    }
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

pub fn prometheus_engine_metric_name(name: &str) -> String {
    format!("izwi_{}", name.replace('.', "_"))
}

pub fn prometheus_engine_metric_type(name: &str) -> &'static str {
    if name.ends_with("_total") {
        "counter"
    } else {
        "gauge"
    }
}

/// Immutable startup policy, distinct from live request admission or GPU certification.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct EngineChatConcurrencyPolicySnapshot {
    pub cuda_incremental_chat_requested: bool,
    pub cuda_incremental_chat_effective: bool,
    /// Families with published-token replay support used by this rollout.
    pub replay_eligible_families: Vec<&'static str>,
    pub chunked_prefill_effective: bool,
    /// Unsupported adapters retain their existing prefill behavior.
    pub chunked_prefill_requires_adapter_support: bool,
}

impl EngineChatConcurrencyPolicySnapshot {
    pub fn from_config(config: &super::EngineCoreConfig) -> Self {
        Self {
            cuda_incremental_chat_requested: config.enable_cuda_incremental_chat,
            cuda_incremental_chat_effective: config.cuda_incremental_chat_enabled(),
            replay_eligible_families: vec!["qwen38_chat"],
            chunked_prefill_effective: config.effective_chunked_prefill(),
            chunked_prefill_requires_adapter_support: true,
        }
    }
}

/// Global metrics collector for the engine.
#[derive(Debug)]
pub struct MetricsCollector {
    /// Request latency samples (for histogram)
    latency_samples: RwLock<VecDeque<f64>>,
    /// RTF samples
    rtf_samples: RwLock<VecDeque<f64>>,
    /// Throughput samples (tokens/sec)
    throughput_samples: RwLock<VecDeque<f64>>,
    /// Total requests processed
    total_requests: AtomicU64,
    /// Total tokens generated
    total_tokens: AtomicU64,
    /// Total audio duration generated (microseconds)
    total_audio_duration_us: AtomicU64,
    /// Total processing time (microseconds)
    total_processing_time_us: AtomicU64,
    /// Start time for uptime tracking
    start_time: Instant,
    /// Maximum samples to keep
    max_samples: usize,
}

impl MetricsCollector {
    /// Create a new metrics collector.
    pub fn new() -> Self {
        Self {
            latency_samples: RwLock::new(VecDeque::with_capacity(1000)),
            rtf_samples: RwLock::new(VecDeque::with_capacity(1000)),
            throughput_samples: RwLock::new(VecDeque::with_capacity(1000)),
            total_requests: AtomicU64::new(0),
            total_tokens: AtomicU64::new(0),
            total_audio_duration_us: AtomicU64::new(0),
            total_processing_time_us: AtomicU64::new(0),
            start_time: Instant::now(),
            max_samples: 1000,
        }
    }

    /// Record a completed request.
    pub async fn record_request(
        &self,
        latency: Duration,
        tokens_generated: u64,
        audio_duration: Duration,
    ) {
        let latency_ms = latency.as_secs_f64() * 1000.0;
        let audio_secs = audio_duration.as_secs_f64();
        let rtf = if audio_secs > 0.0 {
            latency.as_secs_f64() / audio_secs
        } else {
            0.0
        };
        let tokens_per_sec = if latency.as_secs_f64() > 0.0 {
            tokens_generated as f64 / latency.as_secs_f64()
        } else {
            0.0
        };

        // Update counters
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_tokens
            .fetch_add(tokens_generated, Ordering::Relaxed);
        self.total_audio_duration_us
            .fetch_add(audio_duration.as_micros() as u64, Ordering::Relaxed);
        self.total_processing_time_us
            .fetch_add(latency.as_micros() as u64, Ordering::Relaxed);

        // Add samples
        {
            let mut samples = self.latency_samples.write().await;
            if samples.len() >= self.max_samples {
                samples.pop_front();
            }
            samples.push_back(latency_ms);
        }

        {
            let mut samples = self.rtf_samples.write().await;
            if samples.len() >= self.max_samples {
                samples.pop_front();
            }
            samples.push_back(rtf);
        }

        {
            let mut samples = self.throughput_samples.write().await;
            if samples.len() >= self.max_samples {
                samples.pop_front();
            }
            samples.push_back(tokens_per_sec);
        }
    }

    /// Get current metrics snapshot.
    pub async fn snapshot(&self) -> MetricsSnapshot {
        let latency_samples = self.latency_samples.read().await;
        let rtf_samples = self.rtf_samples.read().await;
        let throughput_samples = self.throughput_samples.read().await;

        let total_requests = self.total_requests.load(Ordering::Relaxed);
        let total_tokens = self.total_tokens.load(Ordering::Relaxed);
        let total_audio_us = self.total_audio_duration_us.load(Ordering::Relaxed);
        let total_processing_us = self.total_processing_time_us.load(Ordering::Relaxed);

        MetricsSnapshot {
            uptime_secs: self.start_time.elapsed().as_secs_f64(),
            total_requests,
            total_tokens,
            total_audio_duration_secs: total_audio_us as f64 / 1_000_000.0,
            total_processing_time_secs: total_processing_us as f64 / 1_000_000.0,
            avg_latency_ms: compute_mean(&latency_samples),
            p50_latency_ms: compute_percentile(&latency_samples, 0.50),
            p90_latency_ms: compute_percentile(&latency_samples, 0.90),
            p99_latency_ms: compute_percentile(&latency_samples, 0.99),
            avg_rtf: compute_mean(&rtf_samples),
            avg_tokens_per_sec: compute_mean(&throughput_samples),
            requests_per_sec: if self.start_time.elapsed().as_secs_f64() > 0.0 {
                total_requests as f64 / self.start_time.elapsed().as_secs_f64()
            } else {
                0.0
            },
        }
    }

    /// Reset all metrics.
    pub async fn reset(&self) {
        self.total_requests.store(0, Ordering::Relaxed);
        self.total_tokens.store(0, Ordering::Relaxed);
        self.total_audio_duration_us.store(0, Ordering::Relaxed);
        self.total_processing_time_us.store(0, Ordering::Relaxed);

        self.latency_samples.write().await.clear();
        self.rtf_samples.write().await.clear();
        self.throughput_samples.write().await.clear();
    }
}

impl Default for MetricsCollector {
    fn default() -> Self {
        Self::new()
    }
}

/// A snapshot of current metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    /// Engine uptime in seconds
    pub uptime_secs: f64,
    /// Total requests processed
    pub total_requests: u64,
    /// Total tokens generated
    pub total_tokens: u64,
    /// Total audio duration generated (seconds)
    pub total_audio_duration_secs: f64,
    /// Total processing time (seconds)
    pub total_processing_time_secs: f64,
    /// Average latency (milliseconds)
    pub avg_latency_ms: f64,
    /// 50th percentile latency (milliseconds)
    pub p50_latency_ms: f64,
    /// 90th percentile latency (milliseconds)
    pub p90_latency_ms: f64,
    /// 99th percentile latency (milliseconds)
    pub p99_latency_ms: f64,
    /// Average real-time factor
    pub avg_rtf: f64,
    /// Average tokens per second
    pub avg_tokens_per_sec: f64,
    /// Requests per second
    pub requests_per_sec: f64,
}

impl MetricsSnapshot {
    /// Create an empty snapshot.
    pub fn empty() -> Self {
        Self {
            uptime_secs: 0.0,
            total_requests: 0,
            total_tokens: 0,
            total_audio_duration_secs: 0.0,
            total_processing_time_secs: 0.0,
            avg_latency_ms: 0.0,
            p50_latency_ms: 0.0,
            p90_latency_ms: 0.0,
            p99_latency_ms: 0.0,
            avg_rtf: 0.0,
            avg_tokens_per_sec: 0.0,
            requests_per_sec: 0.0,
        }
    }
}

/// Timer for tracking request latency.
pub struct RequestTimer {
    start: Instant,
    metrics: Arc<MetricsCollector>,
}

impl RequestTimer {
    /// Start a new request timer.
    pub fn start(metrics: Arc<MetricsCollector>) -> Self {
        Self {
            start: Instant::now(),
            metrics,
        }
    }

    /// Stop the timer and record metrics.
    pub async fn stop(self, tokens_generated: u64, audio_duration: Duration) {
        let latency = self.start.elapsed();
        self.metrics
            .record_request(latency, tokens_generated, audio_duration)
            .await;
    }

    /// Get elapsed time without stopping.
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }
}

/// Compute mean of samples.
fn compute_mean(samples: &VecDeque<f64>) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.iter().sum::<f64>() / samples.len() as f64
}

/// Compute percentile of samples.
fn compute_percentile(samples: &VecDeque<f64>, percentile: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }

    let mut sorted: Vec<f64> = samples.iter().copied().collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let index = ((percentile * sorted.len() as f64) as usize).min(sorted.len() - 1);
    sorted[index]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::BackendKind;
    use crate::engine::{
        AdapterAbiRevision, AdapterInstanceId, BatchBudget, BatchId, BatchLaneKey,
        ExecutionGroupId, InputRange, ModelInstanceId, NativeBatchMode, PlanId, ReadyQuantum,
        ResourceVector, SequencePhase, SessionKey, StageId, WorkCost, WorkUnit,
    };

    #[tokio::test]
    async fn test_metrics_collector() {
        let collector = MetricsCollector::new();

        // Record some requests
        collector
            .record_request(Duration::from_millis(100), 50, Duration::from_secs(1))
            .await;

        collector
            .record_request(Duration::from_millis(200), 100, Duration::from_secs(2))
            .await;

        let snapshot = collector.snapshot().await;
        assert_eq!(snapshot.total_requests, 2);
        assert_eq!(snapshot.total_tokens, 150);
    }

    #[test]
    fn asr_preparation_batch_rows_are_exported_per_model() {
        let model = "asr-preparation-batch-rows-test";
        record_asr_preparation_batch_rows(model, 1);
        record_asr_preparation_batch_rows(model, 7);
        assert_eq!(asr_preparation_batch_rows_totals(model), (2, 8.0));
        let mut payload = String::new();
        push_engine_histograms(&mut payload);
        assert!(payload.contains(&format!(
            "izwi_asr_preparation_batch_rows_count{{model=\"{model}\"}} 2"
        )));
    }

    #[test]
    fn asr_encoder_pass_rows_are_exported_per_length_bucket() {
        let model = "asr-encoder-pass-rows-test";
        record_asr_encoder_pass_rows(model, 5.11, 3);
        record_asr_encoder_pass_rows(model, 5.11, 9);
        record_asr_encoder_pass_rows(model, 20.47, 2);
        let mut payload = String::new();
        push_engine_histograms(&mut payload);
        assert!(payload.contains(&format!(
            "izwi_asr_encoder_pass_rows_sum{{model=\"{model}\",max_audio_seconds=\"5.11\"}} 12"
        )));
        assert!(payload.contains(&format!(
            "izwi_asr_encoder_pass_rows_count{{model=\"{model}\",max_audio_seconds=\"20.47\"}} 1"
        )));
    }

    #[test]
    fn asr_encoder_queue_waits_are_exported_per_model() {
        let model = "asr-encoder-queue-wait-test";
        record_asr_encoder_queue_wait(model, Duration::from_millis(2));
        record_asr_encoder_queue_wait(model, Duration::from_millis(40));
        assert_eq!(asr_encoder_queue_wait_count(model), 2);
        let mut payload = String::new();
        push_engine_histograms(&mut payload);
        assert!(payload.contains(&format!(
            "izwi_asr_encoder_queue_wait_seconds_count{{model=\"{model}\"}} 2"
        )));
    }

    #[test]
    fn long_file_stages_are_exported_per_model() {
        let model = "asr-long-file-test";
        record_asr_file_stage(model, AsrFileStage::Decode, 1_500.0);
        record_asr_file_stage(model, AsrFileStage::RowWait, 0.0);
        record_asr_file_stage(model, AsrFileStage::RowWait, 20.0);
        let mut payload = String::new();
        push_engine_histograms(&mut payload);
        for line in [
            "count{model=\"asr-long-file-test\",stage=\"row_wait\"} 2",
            "sum{model=\"asr-long-file-test\",stage=\"decode\"} 1.5",
        ] {
            let line = format!("izwi_asr_long_file_seconds_{line}");
            assert!(payload.contains(&line), "{line}");
        }
    }

    #[test]
    fn asr_phase_seconds_are_exported_per_model_and_phase() {
        let model = "asr-phase-seconds-test";
        record_asr_phase(model, AsrPhase::Features, Duration::from_millis(3));
        record_asr_device_phase(model, AsrPhase::Encoder, Instant::now());
        record_asr_device_phase(model, AsrPhase::Encoder, Instant::now());
        assert_eq!(asr_phase_totals(model, AsrPhase::Features), (1, 0.003));
        assert_eq!(asr_phase_totals(model, AsrPhase::Encoder).0, 2);
        assert_eq!(asr_phase_totals(model, AsrPhase::Decode).0, 0);
        let mut payload = String::new();
        push_engine_histograms(&mut payload);
        assert!(payload.contains("# TYPE izwi_asr_phase_seconds histogram"));
        assert!(payload.contains(&format!(
            "izwi_asr_phase_seconds_count{{model=\"{model}\",phase=\"encoder\"}} 2"
        )));
        assert!(payload.contains(&format!(
            "izwi_asr_phase_seconds_sum{{model=\"{model}\",phase=\"features\"}}"
        )));
    }

    #[test]
    fn test_percentile() {
        let mut samples = VecDeque::new();
        for i in 1..=100 {
            samples.push_back(i as f64);
        }

        assert!((compute_percentile(&samples, 0.50) - 50.0).abs() < 2.0);
        assert!((compute_percentile(&samples, 0.90) - 90.0).abs() < 2.0);
    }

    #[test]
    fn engine_metric_catalog_exposes_scheduler_and_cache_contract() {
        let names = engine_metric_catalog()
            .iter()
            .map(|descriptor| descriptor.name)
            .collect::<std::collections::HashSet<_>>();

        assert!(names.contains(ENGINE_SCHEDULER_QUEUE_DEPTH));
        assert!(names.contains(ENGINE_KV_CACHE_HITS_TOTAL));
        assert!(names.contains(ENGINE_KV_CACHE_EVICTIONS_TOTAL));
        for metric in [
            ENGINE_KV_PREFIX_QUERY_TOKENS_TOTAL,
            ENGINE_KV_PREFIX_HIT_TOKENS_TOTAL,
            ENGINE_KV_MODEL_CAPACITY_PAGES,
            ENGINE_KV_MODEL_ALLOCATED_PAGES,
            ENGINE_KV_MODEL_PREFIX_RETAINED_PAGES,
            ENGINE_KV_MODEL_ADMISSION_CLAIMED_PAGES,
            ENGINE_KV_MODEL_ADMISSION_AVAILABLE_PAGES,
            ENGINE_SCHEDULER_PREEMPTIONS_TOTAL,
            ENGINE_SCHEDULER_KV_BLOCKED_REQUESTS,
            ENGINE_SCHEDULER_RESERVE_DEFERRALS_TOTAL,
            ENGINE_ASR_ENCODER_LIVE_YIELDS_TOTAL,
            ENGINE_SCHEDULER_STREAM_PACING_TRANSITIONS_TOTAL,
        ] {
            assert!(names.contains(metric), "{metric} is not catalogued");
        }
        assert!(names.contains(ENGINE_STREAM_BACKPRESSURE_TOTAL));
        assert!(names.contains(ENGINE_STREAM_CHECKPOINTS_COMMITTED_TOTAL));
        assert!(names.contains(ENGINE_STREAM_CHECKPOINT_REJECTIONS_TOTAL));
        assert!(names.contains(ENGINE_STREAM_DELIVERY_FAILURES_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_TENSOR_BATCHES_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_REQUEST_PARALLEL_BATCHES_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_TENSOR_BATCH_MAX_WIDTH));
        assert!(names.contains(ENGINE_EXECUTOR_TENSOR_STATIC_BATCHES_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_TENSOR_CONTINUOUS_BATCHES_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_PHYSICAL_BATCH_REJECTIONS_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_DISPATCH_STATE_ROWS_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_FAILURE_ORIGIN_ROWS_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_DEADLINE_PHASE_ROWS_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_BATCH_WORKSPACE_DOMAIN_BYTES_TOTAL));
        assert!(names.contains(ENGINE_EXECUTOR_TENSOR_BATCH_FILL_RATIO));
        assert!(names.contains(ENGINE_EXECUTOR_TENSOR_BATCH_PADDING_RATIO));
        for metric in [
            ENGINE_EXECUTOR_PHYSICAL_EXECUTION_MODE,
            ENGINE_EXECUTOR_PHYSICAL_EXECUTION_CAP,
            ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_IN_FLIGHT,
            ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_MAX_IN_FLIGHT,
            ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_STARTED_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_DISPATCHES_COMPLETED_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_DISPATCH_OBSERVATIONS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_DISPATCH_SECONDS_MAX,
            ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_OBSERVATIONS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_COHORT_WAIT_SECONDS_MAX,
            ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_OBSERVATIONS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_PERMIT_WAIT_SECONDS_MAX,
            ENGINE_EXECUTOR_PHYSICAL_BATCHES_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_BATCH_MAX_WIDTH,
            ENGINE_EXECUTOR_PHYSICAL_BATCH_ROWS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_BATCH_CAPACITY_ROWS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_BATCH_USEFUL_ELEMENTS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_BATCH_MATERIALIZED_ELEMENTS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_BATCH_FILL_RATIO,
            ENGINE_EXECUTOR_PHYSICAL_BATCH_PADDING_RATIO,
            ENGINE_EXECUTOR_PHYSICAL_FALLBACKS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_DEFERS_TOTAL,
            ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_CURRENT_BYTES,
            ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_HIGH_WATER_BYTES,
            ENGINE_EXECUTOR_PHYSICAL_WORKSPACE_WAITS_TOTAL,
        ] {
            assert!(names.contains(metric), "missing physical metric {metric}");
        }
        assert_eq!(names.len(), ENGINE_METRIC_CATALOG.len());
    }

    #[test]
    fn engine_metric_prometheus_helpers_preserve_counter_suffix() {
        assert_eq!(
            prometheus_engine_metric_name(ENGINE_KV_CACHE_HITS_TOTAL),
            "izwi_engine_kv_cache_hits_total"
        );
        assert_eq!(
            prometheus_engine_metric_type(ENGINE_KV_CACHE_HITS_TOTAL),
            "counter"
        );
        assert_eq!(
            prometheus_engine_metric_type(ENGINE_KV_CACHE_ALLOCATED_BLOCKS),
            "gauge"
        );
    }

    #[test]
    fn engine_stream_counters_are_observable() {
        let before = engine_stream_metrics_snapshot();
        record_engine_stream_backpressure();
        record_engine_stream_checkpoint_committed();
        record_engine_stream_checkpoint_rejection();
        record_engine_stream_delivery_failure();
        let after = engine_stream_metrics_snapshot();
        assert_eq!(after.backpressure_total, before.backpressure_total + 1);
        assert_eq!(
            after.checkpoints_committed_total,
            before.checkpoints_committed_total + 1
        );
        assert_eq!(
            after.checkpoint_rejections_total,
            before.checkpoint_rejections_total + 1
        );
        assert_eq!(
            after.delivery_failures_total,
            before.delivery_failures_total + 1
        );
    }

    #[test]
    fn batch_dispatch_metrics_distinguish_tensor_and_request_parallel_work() {
        let tensor_before = engine_tensor_batches_total();
        let parallel_before = engine_request_parallel_batches_total();
        record_engine_batch_dispatch(BatchDispatch::new(BatchDispatchKind::TensorStatic, 3));
        record_engine_batch_dispatch(BatchDispatch::new(BatchDispatchKind::RequestParallel, 4));
        assert!(engine_tensor_batches_total() > tensor_before);
        assert!(engine_request_parallel_batches_total() > parallel_before);
        assert!(engine_tensor_batch_max_width() >= 3);
    }

    #[test]
    fn model_dispatch_metrics_distinguish_true_tensor_batches_from_scalar_rows() {
        let before = engine_batch_metrics_snapshot();
        record_engine_model_call(EngineModelCall::NativeTensor {
            mode: NativeBatchMode::Continuous,
            rows: 3,
        });
        record_engine_model_call(EngineModelCall::ScalarRows {
            envelope: NativeBatchMode::Continuous,
            rows: 2,
        });
        let after = engine_batch_metrics_snapshot();

        assert!(after.model_tensor_batches_total > before.model_tensor_batches_total);
        assert!(after.model_tensor_batch_rows_total >= before.model_tensor_batch_rows_total + 3);
        assert!(after.model_tensor_batch_max_width >= 3);
        assert!(
            after.model_scalar_row_dispatches_total >= before.model_scalar_row_dispatches_total + 2
        );
        assert!(after.model_decode_calls_total >= before.model_decode_calls_total + 2);
        assert!(after.model_tensor_multirow_calls_total > before.model_tensor_multirow_calls_total);
        assert!(
            after.continuous_envelope_scalar_fallbacks_total
                > before.continuous_envelope_scalar_fallbacks_total
        );
    }

    #[test]
    fn concurrency_policy_uses_resolved_config_and_cuda_eligibility() {
        for backend in [
            crate::backends::BackendKind::Cpu,
            crate::backends::BackendKind::Metal,
            crate::backends::BackendKind::Cuda,
        ] {
            for requested in [false, true] {
                for chunked in [false, true] {
                    let config = super::super::EngineCoreConfig {
                        backend,
                        enable_cuda_incremental_chat: requested,
                        enable_chunked_prefill: chunked,
                        ..super::super::EngineCoreConfig::default()
                    };
                    let policy = EngineChatConcurrencyPolicySnapshot::from_config(&config);
                    let effective = backend == crate::backends::BackendKind::Cuda && requested;
                    assert_eq!(policy.cuda_incremental_chat_requested, requested);
                    assert_eq!(policy.cuda_incremental_chat_effective, effective);
                    assert_eq!(policy.chunked_prefill_effective, chunked || effective);
                    assert_eq!(policy.replay_eligible_families, vec!["qwen38_chat"]);
                    assert!(policy.chunked_prefill_requires_adapter_support);
                }
            }
        }
    }

    #[test]
    fn model_width_counts_exclude_scalar_envelopes_and_bound_cardinality() {
        let counts = ModelWidthCounts::new();
        for _ in 0..3 {
            counts.record(EngineModelCall::NativeTensor {
                mode: NativeBatchMode::Continuous,
                rows: 3,
            });
        }
        counts.record(EngineModelCall::ScalarRows {
            envelope: NativeBatchMode::Continuous,
            rows: 8,
        });
        counts.record(EngineModelCall::NativeTensor {
            mode: NativeBatchMode::Static,
            rows: 0,
        });
        assert_eq!(counts.snapshot(), BTreeMap::from([(3, 3)]));
        for rows in 1..=1024 {
            counts.record(EngineModelCall::NativeTensor {
                mode: NativeBatchMode::Continuous,
                rows,
            });
        }
        let snapshot = counts.snapshot();
        assert_eq!(snapshot.len(), EXACT_MODEL_WIDTH_LIMIT + 1);
        assert_eq!(snapshot[&0], (1024 - EXACT_MODEL_WIDTH_LIMIT) as u64);
        assert_eq!(snapshot[&3], 4);
        assert_eq!(snapshot[&64], 1);
    }

    #[test]
    fn execution_outcome_metrics_use_only_bounded_provenance_dimensions() {
        let before = engine_batch_metrics_snapshot();
        record_engine_execution_outcome(OutcomeProvenance::failure(
            FailureOrigin::WorkspaceAdmission,
            DispatchState::NotStarted,
        ));
        record_engine_execution_outcome(OutcomeProvenance::deadline(
            DeadlinePhase::ModelExecution,
            DispatchState::Started,
        ));
        record_engine_execution_outcome(OutcomeProvenance::produced_output());
        let after = engine_batch_metrics_snapshot();

        assert!(after.dispatch_states.not_started > before.dispatch_states.not_started);
        assert!(after.dispatch_states.started > before.dispatch_states.started);
        assert!(after.dispatch_states.produced_output > before.dispatch_states.produced_output);
        assert!(
            after.failure_origins.workspace_admission > before.failure_origins.workspace_admission
        );
        assert!(after.deadline_phases.model_execution > before.deadline_phases.model_execution);
        assert_eq!(after.failure_origins.labeled_values().len(), 9);
        assert_eq!(after.deadline_phases.labeled_values().len(), 5);
    }

    #[test]
    fn shaped_dispatches_count_time_by_width_and_phase() {
        let cell = |phase, width| {
            ENGINE_DISPATCH_WIDTH_TIMES
                .snapshot()
                .into_iter()
                .find(|cell| cell.phase == phase && cell.width == width)
                .map_or((0, 0), |cell| (cell.dispatches, cell.micros))
        };
        let (decode_before, _) = cell(EngineDispatchPhase::Decode, 37);
        let (wide_before, _) = cell(EngineDispatchPhase::Prefill, 0);
        {
            let _dispatch = begin_engine_physical_dispatch_shaped(37, EngineDispatchPhase::Decode);
            std::thread::sleep(Duration::from_millis(2));
        }
        drop(begin_engine_physical_dispatch_shaped(
            EXACT_MODEL_WIDTH_LIMIT + 5,
            EngineDispatchPhase::Prefill,
        ));
        let (decode_after, decode_micros) = cell(EngineDispatchPhase::Decode, 37);
        assert!(decode_after > decode_before);
        assert!(decode_micros >= 2_000, "{decode_micros}");
        assert!(cell(EngineDispatchPhase::Prefill, 0).0 > wide_before);
    }

    #[test]
    fn recent_failures_are_bounded_and_truncated() {
        let _ring = RECENT_FAILURES_TEST_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let long = "x".repeat(FAILURE_MESSAGE_CHARS * 2);
        record_engine_request_failure("ring-long", "model", "Model", &long);
        let failures = recent_failures_snapshot();
        let recorded = failures
            .iter()
            .find(|failure| failure.request_id == "ring-long")
            .unwrap();
        assert_eq!(recorded.message.chars().count(), FAILURE_MESSAGE_CHARS);
        for index in 0..RECENT_FAILURES + 3 {
            record_engine_request_failure(&format!("ring-{index}"), "model", "Model", "m");
        }
        let failures = recent_failures_snapshot();
        assert_eq!(failures.len(), RECENT_FAILURES);
        assert!(failures
            .iter()
            .all(|failure| failure.request_id != "ring-long"));
        assert_eq!(
            failure_origin_label(FailureOrigin::WorkspaceAdmission),
            "workspace_admission"
        );
    }

    #[test]
    fn a_batch_prefills_when_any_row_prefills() {
        let step = |phase| crate::engine::WorkUnit::SequenceStep {
            phase,
            input: crate::engine::InputRange { start: 0, end: 1 },
            max_output_steps: 1,
            auxiliary_state: None,
        };
        let decode = step(crate::engine::SequencePhase::Decode);
        let prefill = step(crate::engine::SequencePhase::Prefill);
        let other = crate::engine::WorkUnit::PreSequencePreparation {
            kind: "codec".into(),
        };
        let of = |works: &[&crate::engine::WorkUnit]| {
            EngineDispatchPhase::of_work(works.iter().copied())
        };
        assert_eq!(of(&[&decode, &decode]), EngineDispatchPhase::Decode);
        assert_eq!(of(&[&decode, &prefill]), EngineDispatchPhase::Prefill);
        assert_eq!(of(&[&other, &prefill]), EngineDispatchPhase::Prefill);
        assert_eq!(of(&[&decode, &other]), EngineDispatchPhase::Other);
        assert_eq!(of(&[]), EngineDispatchPhase::Other);
    }

    #[test]
    fn physical_execution_metrics_have_bounded_dimensions_and_drop_scoped_lifecycle() {
        let before = engine_physical_execution_metrics_snapshot();
        let before_cohort_wait_nanos = ENGINE_PHYSICAL_COHORT_WAIT_NANOS.load(Ordering::Relaxed);
        let before_permit_wait_nanos = ENGINE_PHYSICAL_PERMIT_WAIT_NANOS.load(Ordering::Relaxed);
        set_engine_effective_physical_execution(EnginePhysicalExecutionMode::Concurrent, 4);
        record_engine_physical_cohort_wait(Duration::from_millis(3));
        record_engine_physical_permit_wait(Duration::from_millis(5));
        record_engine_physical_fallback(EnginePhysicalFallbackReason::UncertifiedProfile);
        record_engine_physical_defer(EnginePhysicalDeferReason::WorkspaceCapacity);

        let first_dispatch = begin_engine_physical_dispatch();
        let second_dispatch = begin_engine_physical_dispatch();
        let workspace = begin_engine_physical_workspace(ResourceVector {
            host_bytes: ResourceAmount::Known(11),
            device_bytes: ResourceAmount::Known(13),
            unified_bytes: ResourceAmount::Known(17),
            temporary_bytes: ResourceAmount::Known(19),
            ..ResourceVector::zero()
        });

        let active = engine_physical_execution_metrics_snapshot();
        assert_eq!(
            active.effective_mode,
            EnginePhysicalExecutionMode::Concurrent
        );
        assert_eq!(active.effective_cap, 4);
        assert_eq!(
            active.effective_mode.labeled_values(),
            [("serial", 0), ("shadow", 0), ("concurrent", 1)]
        );
        assert!(active.dispatches_in_flight >= 2);
        assert!(active.dispatches_max_in_flight >= active.dispatches_in_flight);
        assert!(active.dispatches_started_total >= before.dispatches_started_total + 2);
        assert!(active.cohort_wait.observations_total > before.cohort_wait.observations_total);
        assert!(
            ENGINE_PHYSICAL_COHORT_WAIT_NANOS.load(Ordering::Relaxed)
                >= before_cohort_wait_nanos
                    .saturating_add(duration_nanos(Duration::from_millis(3)))
        );
        assert!(active.permit_wait.observations_total > before.permit_wait.observations_total);
        assert!(
            ENGINE_PHYSICAL_PERMIT_WAIT_NANOS.load(Ordering::Relaxed)
                >= before_permit_wait_nanos
                    .saturating_add(duration_nanos(Duration::from_millis(5)))
        );
        assert!(active.fallbacks.uncertified_profile > before.fallbacks.uncertified_profile);
        assert!(active.defers.workspace_capacity > before.defers.workspace_capacity);
        assert_eq!(
            active.fallbacks.labeled_values().map(|(reason, _)| reason),
            [
                "policy_disabled",
                "uncertified_profile",
                "backend_unsupported",
                "adapter_unsupported",
                "batch_incompatible",
                "resource_pressure",
                "dispatch_failure",
            ]
        );
        assert_eq!(
            active.defers.labeled_values().map(|(reason, _)| reason),
            [
                "cohort_formation",
                "execution_capacity",
                "workspace_capacity",
                "managed_cache_capacity",
                "transaction_limit",
                "phase_conflict",
            ]
        );
        assert!(active.workspace_current.host >= before.workspace_current.host + 11);
        assert!(active.workspace_current.device >= before.workspace_current.device + 13);
        assert!(active.workspace_current.unified >= before.workspace_current.unified + 17);
        assert!(active.workspace_current.temporary >= before.workspace_current.temporary + 19);
        assert!(active.workspace_high_water.host >= active.workspace_current.host);
        assert!(active.workspace_high_water.device >= active.workspace_current.device);

        drop(workspace);
        drop(second_dispatch);
        drop(first_dispatch);
        let after = engine_physical_execution_metrics_snapshot();
        assert!(after.dispatches_completed_total >= before.dispatches_completed_total + 2);
        assert!(
            after.dispatch_duration.observations_total
                >= before.dispatch_duration.observations_total + 2
        );
        assert!(after.workspace_high_water.host >= active.workspace_current.host);

        // The gauges are process-wide and other tests dispatch concurrently,
        // so exact accounting is checked in a window no other dispatch
        // touched. A gauge that leaks or double-counts has no such window.
        let exact_window = (0..1_000).any(|_| {
            let before = engine_physical_execution_metrics_snapshot();
            let first = begin_engine_physical_dispatch();
            let second = begin_engine_physical_dispatch();
            let workspace = begin_engine_physical_workspace(ResourceVector {
                host_bytes: ResourceAmount::Known(11),
                ..ResourceVector::zero()
            });
            let active = engine_physical_execution_metrics_snapshot();
            drop(workspace);
            drop(second);
            drop(first);
            let after = engine_physical_execution_metrics_snapshot();
            active.dispatches_in_flight == before.dispatches_in_flight + 2
                && active.dispatch_duration.observations_total
                    == before.dispatch_duration.observations_total
                && active.workspace_current.host == before.workspace_current.host + 11
                && after.dispatches_in_flight == before.dispatches_in_flight
                && after.workspace_current == before.workspace_current
        });
        assert!(
            exact_window,
            "in-flight and workspace gauges never balanced in an undisturbed window"
        );
    }

    #[test]
    fn physical_batch_metrics_measure_fill_padding_workspace_and_rejection() {
        let lane = BatchLaneKey {
            execution_group: ExecutionGroupId::new(1),
            model_instance: ModelInstanceId::new(2),
            adapter_instance: AdapterInstanceId::new(3),
            adapter_abi: AdapterAbiRevision::new(1),
            capability_id: "chat".to_string(),
            stage_id: StageId::new(4),
            backend: BackendKind::Cpu,
            device_ordinal: None,
            compute_dtype: "f32".to_string(),
            state_dtype: "f32".to_string(),
            tensor_layout: "ragged".to_string(),
            quantization: "none".to_string(),
            state_schema: "test.v1".to_string(),
            kernel_mode: "test".to_string(),
            semantic_mode: "greedy".to_string(),
            shape_bucket: "token.1".to_string(),
        };
        let row = |plan: PlanId, request: &str| ReadyQuantum {
            plan_id: plan,
            session: SessionKey::new(request.to_string(), plan),
            lane: lane.clone(),
            work: WorkUnit::SequenceStep {
                phase: SequencePhase::Decode,
                input: InputRange { start: 0, end: 1 },
                max_output_steps: 1,
                auxiliary_state: None,
            },
            cost: WorkCost::new(1, 10, 0),
            managed_cache: None,
        };
        let batch = PhysicalBatch {
            batch_id: BatchId::new(5),
            lane: lane.clone(),
            mode: NativeBatchMode::Static,
            budget: BatchBudget {
                max_rows: 4,
                max_logical_units: 4,
                max_tensor_elements: 40,
                max_workspace_bytes: 8,
                max_padding_basis_points: 5_000,
                max_formation_delay: Duration::ZERO,
            },
            rows: vec![row(1, "a"), row(2, "b")],
            materialized_tensor_elements: 30,
            workspace: ResourceVector {
                host_bytes: ResourceAmount::Known(1),
                device_bytes: ResourceAmount::Known(2),
                unified_bytes: ResourceAmount::Known(3),
                temporary_bytes: ResourceAmount::Known(2),
                ..ResourceVector::zero()
            },
        };
        batch.validate().unwrap();

        let before = engine_batch_metrics_snapshot();
        let physical_before = engine_physical_execution_metrics_snapshot();
        record_engine_physical_batch(
            &batch,
            BatchDispatch::new(BatchDispatchKind::TensorStatic, 2),
        );
        let dispatched = engine_batch_metrics_snapshot();
        let physical_dispatched = engine_physical_execution_metrics_snapshot();
        assert!(dispatched.tensor_static_batches_total > before.tensor_static_batches_total);
        assert!(dispatched.tensor_batch_rows_total >= before.tensor_batch_rows_total + 2);
        assert!(
            dispatched.tensor_batch_capacity_rows_total
                >= before.tensor_batch_capacity_rows_total + 4
        );
        assert!(
            dispatched.tensor_batch_useful_elements_total
                >= before.tensor_batch_useful_elements_total + 20
        );
        assert!(
            dispatched.tensor_batch_materialized_elements_total
                >= before.tensor_batch_materialized_elements_total + 30
        );
        assert!(dispatched.batch_workspace_bytes_total >= before.batch_workspace_bytes_total + 8);
        assert!(dispatched.workspace_domains.host > before.workspace_domains.host);
        assert!(dispatched.workspace_domains.device >= before.workspace_domains.device + 2);
        assert!(dispatched.workspace_domains.unified >= before.workspace_domains.unified + 3);
        assert!(dispatched.workspace_domains.temporary >= before.workspace_domains.temporary + 2);
        assert!(physical_dispatched.batches_total > physical_before.batches_total);
        assert!(physical_dispatched.batch_max_width >= 2);
        assert!(physical_dispatched.batch_rows_total >= physical_before.batch_rows_total + 2);
        assert!(
            physical_dispatched.batch_capacity_rows_total
                >= physical_before.batch_capacity_rows_total + 4
        );
        assert!(
            physical_dispatched.batch_useful_elements_total
                >= physical_before.batch_useful_elements_total + 20
        );
        assert!(
            physical_dispatched.batch_materialized_elements_total
                >= physical_before.batch_materialized_elements_total + 30
        );
        assert!(physical_dispatched.batch_fill_ratio > 0.0);
        assert!(physical_dispatched.batch_padding_ratio > 0.0);

        record_engine_physical_batch(
            &batch,
            BatchDispatch::new(BatchDispatchKind::TensorContinuous, 2),
        );
        let continuous = engine_batch_metrics_snapshot();
        assert!(
            continuous.tensor_continuous_multirow_batches_total
                > dispatched.tensor_continuous_multirow_batches_total
        );

        record_engine_physical_batch(&batch, BatchDispatch::not_dispatched(2));
        let rejected = engine_batch_metrics_snapshot();
        assert!(
            rejected.physical_batch_rejections_total > continuous.physical_batch_rejections_total
        );
        assert!(rejected.batch_workspace_bytes_total >= continuous.batch_workspace_bytes_total);
    }
}
