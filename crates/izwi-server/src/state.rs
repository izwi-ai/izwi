//! Application state management with high-concurrency optimizations

use crate::artifact_store::{ArtifactStore, ArtifactStoreLimits};
use crate::batch_runtime::{store::BatchRuntimeStore, worker::BatchWorkerHealth};
use crate::chat_store::ChatStore;
use crate::db::StoreDatabase;
use crate::diarization_store::DiarizationStore;
use crate::error::{ApiError, ApiErrorDetail};
use crate::media_ingest::MediaIngestService;
use crate::node_identity::NodeIdentity;
use crate::onboarding_store::OnboardingStore;
use crate::persistence::{LocalMediaStorageProvider, PersistenceContext};
use crate::saved_voice_store::SavedVoiceStore;
use crate::speech_history_store::SpeechHistoryStore;
use crate::storage_layout;
use crate::studio_project_store::StudioProjectStore;
use crate::transcription_store::TranscriptionStore;
use crate::voice_observation_store::VoiceObservationStore;
use crate::voice_store::VoiceStore;
use izwi_core::{
    JobCancellation, RuntimeRequestContext, RuntimeService, ServeRuntimeConfig, WorkloadClass,
};
use izwi_hooks::{EnterpriseHooks, MediaStorageProvider};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore, SemaphorePermit};

const DEFAULT_RESPONSE_STORE_LIMIT: usize = 512;
const DEFAULT_MAX_REALTIME_SESSIONS: usize = 32;
const DEFAULT_ADMISSION_QUEUE_TIMEOUT_SECS: u64 = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RequestAdmissionClassSnapshot {
    pub capacity: usize,
    pub available: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RequestAdmissionSnapshot {
    pub global: RequestAdmissionClassSnapshot,
    pub non_realtime: RequestAdmissionClassSnapshot,
    pub realtime: RequestAdmissionClassSnapshot,
    pub interactive: RequestAdmissionClassSnapshot,
    pub streaming: RequestAdmissionClassSnapshot,
    pub online: RequestAdmissionClassSnapshot,
    pub batch: RequestAdmissionClassSnapshot,
    pub background: RequestAdmissionClassSnapshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RealtimeSessionAdmissionSnapshot {
    pub capacity: usize,
    pub active: usize,
    pub available: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RequestAdmissionLimits {
    global: usize,
    realtime: usize,
    interactive: usize,
    streaming: usize,
    online: usize,
    batch: usize,
    background: usize,
    long_audio: usize,
}

impl RequestAdmissionLimits {
    fn from_env(global_capacity: usize) -> Self {
        let global_capacity = global_capacity.max(1);
        let throughput_default = if global_capacity > 1 {
            global_capacity - 1
        } else {
            1
        };
        Self {
            global: global_capacity,
            realtime: class_limit_from_env("IZWI_MAX_REALTIME_REQUESTS", global_capacity),
            interactive: class_limit_from_env("IZWI_MAX_INTERACTIVE_REQUESTS", global_capacity),
            streaming: class_limit_from_env("IZWI_MAX_STREAMING_REQUESTS", global_capacity),
            online: class_limit_from_env("IZWI_MAX_ONLINE_REQUESTS", global_capacity),
            batch: class_limit_from_env("IZWI_MAX_BATCH_REQUESTS", throughput_default),
            background: class_limit_from_env("IZWI_MAX_BACKGROUND_REQUESTS", throughput_default),
            long_audio: class_limit_from_env("IZWI_MAX_LONG_AUDIO_REQUESTS", global_capacity / 2),
        }
    }
}

#[derive(Clone)]
pub struct RequestAdmissionLimiter {
    limits: RequestAdmissionLimits,
    /// How long an HTTP request waits for admission before it is refused;
    /// `None` waits without limit.
    queue_timeout: Option<Duration>,
    non_realtime_limit: usize,
    non_realtime: Arc<Semaphore>,
    realtime: Arc<Semaphore>,
    interactive: Arc<Semaphore>,
    streaming: Arc<Semaphore>,
    online: Arc<Semaphore>,
    batch: Arc<Semaphore>,
    background: Arc<Semaphore>,
    /// Long recordings of the latency-sensitive classes.
    long_audio: Arc<Semaphore>,
}

pub struct AdmissionPermit<'a> {
    _class_permit: SemaphorePermit<'a>,
    _non_realtime_permit: Option<SemaphorePermit<'a>>,
    _global_permit: SemaphorePermit<'a>,
    class: WorkloadClass,
    wait_ms: f64,
}

impl AdmissionPermit<'_> {
    pub fn wait_ms(&self) -> f64 {
        self.wait_ms
    }

    pub fn runtime_context(&self) -> RuntimeRequestContext {
        RuntimeRequestContext::new(self.class).with_admission_ms(self.wait_ms)
    }
}

pub struct OwnedAdmissionPermit {
    _class_permit: OwnedSemaphorePermit,
    _non_realtime_permit: Option<OwnedSemaphorePermit>,
    _global_permit: OwnedSemaphorePermit,
    /// A long recording's place.
    _long_audio_permit: Option<OwnedSemaphorePermit>,
    class: WorkloadClass,
    wait_ms: f64,
}

impl OwnedAdmissionPermit {
    pub fn runtime_context(&self) -> RuntimeRequestContext {
        RuntimeRequestContext::new(self.class).with_admission_ms(self.wait_ms)
    }
}

impl RequestAdmissionLimiter {
    fn new(global_capacity: usize) -> Self {
        Self::from_limits(RequestAdmissionLimits::from_env(global_capacity))
            .with_queue_timeout(admission_queue_timeout_from_env())
    }

    fn with_queue_timeout(mut self, queue_timeout: Option<Duration>) -> Self {
        self.queue_timeout = queue_timeout;
        self
    }

    fn from_limits(limits: RequestAdmissionLimits) -> Self {
        let non_realtime_capacity = if limits.global > 1 {
            limits.global - 1
        } else {
            1
        };
        Self {
            limits,
            queue_timeout: None,
            non_realtime_limit: non_realtime_capacity,
            non_realtime: Arc::new(Semaphore::new(non_realtime_capacity)),
            realtime: Arc::new(Semaphore::new(limits.realtime)),
            interactive: Arc::new(Semaphore::new(limits.interactive)),
            streaming: Arc::new(Semaphore::new(limits.streaming)),
            online: Arc::new(Semaphore::new(limits.online)),
            batch: Arc::new(Semaphore::new(limits.batch)),
            background: Arc::new(Semaphore::new(limits.background)),
            long_audio: Arc::new(Semaphore::new(limits.long_audio.max(1))),
        }
    }

    async fn acquire<'a>(
        &'a self,
        class: WorkloadClass,
        global: &'a Semaphore,
    ) -> AdmissionPermit<'a> {
        let started = Instant::now();
        let class_permit = self
            .semaphore_for(class)
            .acquire()
            .await
            .expect("class admission semaphore should never be closed");
        let non_realtime_permit = if class == WorkloadClass::Realtime {
            None
        } else {
            Some(
                self.non_realtime
                    .acquire()
                    .await
                    .expect("non-realtime admission semaphore should never be closed"),
            )
        };
        let global_permit = global
            .acquire()
            .await
            .expect("global request semaphore should never be closed");
        AdmissionPermit {
            _class_permit: class_permit,
            _non_realtime_permit: non_realtime_permit,
            _global_permit: global_permit,
            class,
            wait_ms: started.elapsed().as_secs_f64() * 1000.0,
        }
    }

    async fn acquire_owned(
        &self,
        class: WorkloadClass,
        global: Arc<Semaphore>,
    ) -> Result<OwnedAdmissionPermit, tokio::sync::AcquireError> {
        let started = Instant::now();
        let class_permit = self.semaphore_for(class).clone().acquire_owned().await?;
        let non_realtime_permit = if class == WorkloadClass::Realtime {
            None
        } else {
            Some(self.non_realtime.clone().acquire_owned().await?)
        };
        let global_permit = global.acquire_owned().await?;
        Ok(OwnedAdmissionPermit {
            _class_permit: class_permit,
            _non_realtime_permit: non_realtime_permit,
            _global_permit: global_permit,
            _long_audio_permit: None,
            class,
            wait_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// How long a request of `class` may wait for admission. Realtime work
    /// has its own reserved slot and session limit, and is never timed out.
    fn queue_timeout_for(&self, class: WorkloadClass) -> Option<Duration> {
        self.queue_timeout
            .filter(|_| class != WorkloadClass::Realtime)
    }

    /// [`Self::acquire`] for an HTTP request: a request not admitted within
    /// the queue timeout is refused with `429`.
    async fn admit<'a>(
        &'a self,
        class: WorkloadClass,
        global: &'a Semaphore,
    ) -> Result<AdmissionPermit<'a>, ApiError> {
        match self.queue_timeout_for(class) {
            Some(limit) => tokio::time::timeout(limit, self.acquire(class, global))
                .await
                .map_err(|_| admission_timeout_error(class, limit)),
            None => Ok(self.acquire(class, global).await),
        }
    }

    /// [`Self::acquire_owned`] for an HTTP request, bounded as [`Self::admit`].
    async fn admit_owned(
        &self,
        class: WorkloadClass,
        global: Arc<Semaphore>,
    ) -> Result<OwnedAdmissionPermit, ApiError> {
        self.bounded(class, self.acquire_owned(class, global)).await
    }

    /// [`Self::admit_owned`] for a long recording, which takes its place
    /// before its permit: one that waits for a place holds no permit.
    async fn admit_recording_owned(
        &self,
        class: WorkloadClass,
        global: Arc<Semaphore>,
    ) -> Result<OwnedAdmissionPermit, ApiError> {
        let started = Instant::now();
        let acquire = async {
            let place = if class.is_latency_sensitive() {
                Some(self.long_audio.clone().acquire_owned().await?)
            } else {
                None
            };
            let mut permit = self.acquire_owned(class, global).await?;
            permit._long_audio_permit = place;
            permit.wait_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(permit)
        };
        self.bounded(class, acquire).await
    }

    /// Bounds an owned admission by its class's queue timeout.
    async fn bounded(
        &self,
        class: WorkloadClass,
        acquire: impl Future<Output = Result<OwnedAdmissionPermit, tokio::sync::AcquireError>>,
    ) -> Result<OwnedAdmissionPermit, ApiError> {
        let acquired = match self.queue_timeout_for(class) {
            Some(limit) => tokio::time::timeout(limit, acquire)
                .await
                .map_err(|_| admission_timeout_error(class, limit))?,
            None => acquire.await,
        };
        acquired.map_err(|_| ApiError::service_unavailable("Server is shutting down"))
    }

    fn snapshot(&self, global: &Semaphore, global_capacity: usize) -> RequestAdmissionSnapshot {
        RequestAdmissionSnapshot {
            global: RequestAdmissionClassSnapshot {
                capacity: global_capacity,
                available: global.available_permits(),
            },
            non_realtime: RequestAdmissionClassSnapshot {
                capacity: self.non_realtime_limit,
                available: self.non_realtime.available_permits(),
            },
            realtime: self.class_snapshot(WorkloadClass::Realtime),
            interactive: self.class_snapshot(WorkloadClass::Interactive),
            streaming: self.class_snapshot(WorkloadClass::Streaming),
            online: self.class_snapshot(WorkloadClass::Online),
            batch: self.class_snapshot(WorkloadClass::Batch),
            background: self.class_snapshot(WorkloadClass::Background),
        }
    }

    fn class_snapshot(&self, class: WorkloadClass) -> RequestAdmissionClassSnapshot {
        RequestAdmissionClassSnapshot {
            capacity: self.limit_for(class),
            available: self.semaphore_for(class).available_permits(),
        }
    }

    fn limit_for(&self, class: WorkloadClass) -> usize {
        match class {
            WorkloadClass::Realtime => self.limits.realtime,
            WorkloadClass::Interactive => self.limits.interactive,
            WorkloadClass::Streaming => self.limits.streaming,
            WorkloadClass::Online => self.limits.online,
            WorkloadClass::Batch => self.limits.batch,
            WorkloadClass::Background => self.limits.background,
        }
    }

    fn semaphore_for(&self, class: WorkloadClass) -> &Arc<Semaphore> {
        match class {
            WorkloadClass::Realtime => &self.realtime,
            WorkloadClass::Interactive => &self.interactive,
            WorkloadClass::Streaming => &self.streaming,
            WorkloadClass::Online => &self.online,
            WorkloadClass::Batch => &self.batch,
            WorkloadClass::Background => &self.background,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredResponseInputItem {
    pub role: String,
    pub content: String,
    /// A `function_call` or `function_call_output` input item as it was
    /// sent; `None` for a message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<serde_json::Value>,
}

/// A `function_call` output item of a stored response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredFunctionCall {
    pub id: String,
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredResponseRecord {
    pub id: String,
    /// Owning tenant ([`RequestContext::tenant_scope`]); lookups from any
    /// other tenant see the record as missing.
    ///
    /// [`RequestContext::tenant_scope`]: crate::api::request_context::RequestContext::tenant_scope
    #[serde(default)]
    pub tenant_scope: String,
    pub created_at: u64,
    pub status: String,
    pub model: String,
    pub input_items: Vec<StoredResponseInputItem>,
    pub output_text: Option<String>,
    /// Tool calls the answer made, after its text.
    #[serde(default)]
    pub output_function_calls: Vec<StoredFunctionCall>,
    #[serde(default)]
    pub input_tokens: usize,
    pub output_tokens: usize,
    /// DS9.1: cached subset of `input_tokens` measured by the serving
    /// runtime; 0 when prefix reuse was unavailable or not measured.
    #[serde(default)]
    pub input_cached_tokens: u64,
    pub error: Option<String>,
    pub metadata: Option<serde_json::Value>,
}

pub use izwi_gateway::lifecycle::ServerLifecycle;

/// Cancellation handles of the diarization jobs this process is running, by
/// record id, so cancelling a record stops its pipeline (PIPE-7).
#[derive(Debug, Clone, Default)]
pub struct DiarizationJobRegistry(Arc<std::sync::Mutex<HashMap<String, JobCancellation>>>);

impl DiarizationJobRegistry {
    /// Track `record_id` while the returned guard lives.
    pub fn register(&self, record_id: &str) -> RegisteredDiarizationJob {
        let cancellation = JobCancellation::new();
        self.jobs()
            .insert(record_id.to_string(), cancellation.clone());
        RegisteredDiarizationJob {
            registry: self.clone(),
            record_id: record_id.to_string(),
            cancellation,
        }
    }

    /// Cancel the running job of `record_id`; false when none is running.
    pub fn cancel(&self, record_id: &str) -> bool {
        self.jobs()
            .get(record_id)
            .map(JobCancellation::cancel)
            .is_some()
    }

    fn jobs(&self) -> std::sync::MutexGuard<'_, HashMap<String, JobCancellation>> {
        self.0.lock().unwrap_or_else(|poison| poison.into_inner())
    }
}

/// A running diarization job; it leaves the registry when dropped.
#[derive(Debug)]
pub struct RegisteredDiarizationJob {
    registry: DiarizationJobRegistry,
    record_id: String,
    cancellation: JobCancellation,
}

impl RegisteredDiarizationJob {
    pub fn cancellation(&self) -> &JobCancellation {
        &self.cancellation
    }
}

impl Drop for RegisteredDiarizationJob {
    fn drop(&mut self) {
        self.registry.jobs().remove(&self.record_id);
    }
}

/// In-process tasks of this process by record id: streamed transcriptions
/// and text-to-speech streams. A stream's task outlives its client, so a
/// reload, a closed window or navigating away does not lose the job;
/// cancelling the record aborts the task, which drops its runtime call and
/// stops the engine request.
#[derive(Debug, Clone, Default)]
pub struct RecordTaskRegistry(Arc<std::sync::Mutex<HashMap<String, tokio::task::AbortHandle>>>);

impl RecordTaskRegistry {
    /// Track `record_id`'s task until it finishes.
    pub fn insert(&self, record_id: &str, handle: tokio::task::AbortHandle) {
        let mut tasks = self.tasks();
        tasks.retain(|_, task| !task.is_finished());
        if !handle.is_finished() {
            tasks.insert(record_id.to_string(), handle);
        }
    }

    /// Abort `record_id`'s running task; false when none is running.
    pub fn abort(&self, record_id: &str) -> bool {
        match self.tasks().remove(record_id) {
            Some(task) if !task.is_finished() => {
                task.abort();
                true
            }
            _ => false,
        }
    }

    fn tasks(&self) -> std::sync::MutexGuard<'_, HashMap<String, tokio::task::AbortHandle>> {
        self.0.lock().unwrap_or_else(|poison| poison.into_inner())
    }
}

/// Shared application state with fine-grained locking and backpressure
#[derive(Clone)]
pub struct AppState {
    /// Runtime service reference - using Arc for cheap clones
    pub runtime: Arc<RuntimeService>,
    /// Enterprise integration hooks. Community builds use no-op hooks.
    pub enterprise_hooks: EnterpriseHooks,
    /// The gateway keys this server trusts a signed caller identity from
    /// (`IZWI_TRUSTED_GATEWAY_KEY_REFS`). Empty: no gateway is trusted, and
    /// the local anonymous principal owns everything, as on a single node.
    pub trusted_gateway_keys: Arc<[izwi_gateway::gateway_identity::GatewayIdentityKey]>,
    /// The directory the local media provider was built with, resolved once
    /// with it; `None` when the startup-resolved media provider is not local.
    pub local_media_root: Option<std::path::PathBuf>,
    /// Server lifecycle state used by readiness and liveness probes.
    pub lifecycle: ServerLifecycle,
    /// Concurrency limiter to prevent resource exhaustion
    pub request_semaphore: Arc<Semaphore>,
    /// Configured global request limit used for admission snapshots.
    pub request_global_capacity: usize,
    /// Class-aware limiter layered in front of the global request semaphore.
    pub request_admission: RequestAdmissionLimiter,
    /// Dedicated active websocket-session limiter, separate from inference admission.
    realtime_session_semaphore: Arc<Semaphore>,
    realtime_session_capacity: usize,
    /// Request timeout configuration (seconds)
    pub request_timeout_secs: u64,
    /// Max retained OpenAI-compatible response objects in memory.
    response_store_limit: usize,
    /// Max retained agent session records in memory.
    /// In-memory store for OpenAI-compatible `/v1/responses` objects.
    pub response_store: Arc<RwLock<HashMap<String, StoredResponseRecord>>>,
    /// Outcomes of `/v1/audio/speech` requests, process-local and bounded.
    pub(crate) speech_outcomes: Arc<crate::speech_outcomes::SpeechOutcomeStore>,
    /// SQLite-backed chat thread/message store.
    pub chat_store: Arc<ChatStore>,
    /// SQLite-backed transcription history store.
    pub transcription_store: Arc<TranscriptionStore>,
    /// SQLite-backed diarization history store.
    pub diarization_store: Arc<DiarizationStore>,
    /// Diarization jobs running in this process.
    pub diarization_jobs: DiarizationJobRegistry,
    /// Streamed transcription tasks running in this process.
    pub transcription_tasks: RecordTaskRegistry,
    /// Text-to-speech stream tasks running in this process.
    pub speech_stream_tasks: RecordTaskRegistry,
    /// SQLite-backed speech generation history store.
    pub speech_history_store: Arc<SpeechHistoryStore>,
    /// SQLite-backed saved voice store.
    pub saved_voice_store: Arc<SavedVoiceStore>,
    /// SQLite-backed onboarding completion store.
    pub onboarding_store: Arc<OnboardingStore>,
    /// SQLite-backed Studio project store.
    pub studio_store: Arc<StudioProjectStore>,
    /// Wakes the Studio render worker when a render is queued.
    pub studio_render_wake: Arc<tokio::sync::Notify>,
    /// SQLite-backed voice profile/session store.
    pub voice_store: Arc<VoiceStore>,
    /// SQLite-backed voice observation store.
    pub voice_observation_store: Arc<VoiceObservationStore>,
    /// Durable batch runtime store for media/text assets, jobs, stages, and artifacts.
    pub batch_runtime_store: Arc<BatchRuntimeStore>,
    /// Tenant-scoped opaque artifacts plus durable physical-deletion recovery.
    pub artifact_store: Arc<ArtifactStore>,
    /// The files of `/v1/files`, stored as artifacts of their tenant.
    pub(crate) file_store: Arc<crate::file_store::FileStore>,
    /// The batches of `/v1/batches` and their finished lines.
    pub(crate) batch_api_store: Arc<crate::batch_api_store::BatchApiStore>,
    /// Wakes the batch executor when a batch is created or cancelled.
    pub(crate) batch_api_wake: Arc<tokio::sync::Notify>,
    /// Shared strict media validation, canonicalization, storage, and asset registration service.
    pub media_ingest: Arc<MediaIngestService>,
    /// In-process batch worker health snapshot used by readiness and diagnostics.
    pub batch_worker_health: BatchWorkerHealth,
    /// Turns `true` when shutdown ends the live chat streams with a
    /// terminal "shutting down" event.
    pub(crate) stream_shutdown: Arc<tokio::sync::watch::Sender<bool>>,
    /// The media provider the stores write to: the tenant data worker
    /// deletes, reads and archives a tenant's objects with it.
    pub(crate) media_storage: Arc<dyn MediaStorageProvider>,
    /// Wakes the tenant data worker when an admin queues an operation.
    pub(crate) tenant_data_wake: Arc<tokio::sync::Notify>,
    /// The tenants a purge refuses writes from while it runs.
    pub(crate) tenant_write_fence: Arc<crate::tenant_data::fence::TenantWriteFence>,
}

impl AppState {
    pub fn new(runtime: RuntimeService, serve_config: &ServeRuntimeConfig) -> anyhow::Result<Self> {
        Self::with_enterprise_hooks(runtime, serve_config, EnterpriseHooks::noop())
    }

    pub fn with_enterprise_hooks(
        runtime: RuntimeService,
        serve_config: &ServeRuntimeConfig,
        enterprise_hooks: EnterpriseHooks,
    ) -> anyhow::Result<Self> {
        let (max_concurrent_requests, request_timeout_secs) = request_limits(serve_config);
        let response_store_limit = store_limit_from_env(
            "IZWI_MAX_RESPONSE_STORE_ENTRIES",
            DEFAULT_RESPONSE_STORE_LIMIT,
        );
        let realtime_session_capacity = realtime_session_limit_from_env();

        let chat_store = Arc::new(ChatStore::initialize()?);
        let transcription_store = Arc::new(TranscriptionStore::initialize()?);
        let diarization_store = Arc::new(DiarizationStore::initialize()?);
        let saved_voice_store = Arc::new(SavedVoiceStore::initialize()?);
        let studio_store = Arc::new(StudioProjectStore::initialize()?);
        let voice_store = Arc::new(VoiceStore::initialize()?);
        let voice_observation_store = Arc::new(VoiceObservationStore::initialize()?);
        let onboarding_store = Arc::new(OnboardingStore::initialize()?);
        let store_database = StoreDatabase::from_default_path()?;
        let batch_runtime_store = Arc::new(BatchRuntimeStore::initialize_with_database(
            store_database.clone(),
        ));
        let local_media_root = storage_layout::resolve_media_root();
        let media_storage: Arc<dyn MediaStorageProvider> =
            Arc::new(LocalMediaStorageProvider::new(local_media_root.clone()));
        let artifact_store = Arc::new(ArtifactStore::new(
            batch_runtime_store.clone(),
            media_storage.clone(),
            ArtifactStoreLimits::default(),
        )?);
        let file_store = Arc::new(crate::file_store::FileStore::new(
            store_database.clone(),
            artifact_store.clone(),
        ));
        let batch_api_store = Arc::new(crate::batch_api_store::BatchApiStore::new(
            store_database.clone(),
        ));
        let speech_history_store = Arc::new(SpeechHistoryStore::initialize_with_storage(
            store_database,
            media_storage.clone(),
            artifact_store.clone(),
        ));
        let media_ingest = Arc::new(MediaIngestService::new(
            media_storage.clone(),
            batch_runtime_store.clone(),
        ));
        let batch_worker_health = BatchWorkerHealth::new("local-batch-worker");

        let tenant_write_fence = Arc::new(crate::tenant_data::fence::TenantWriteFence::new(
            batch_runtime_store.clone(),
        ));
        let runtime = Arc::new(runtime);
        crate::enterprise_actions::install_model_load_gate(&runtime, &enterprise_hooks);
        Ok(Self {
            runtime,
            enterprise_hooks,
            trusted_gateway_keys: Arc::from(Vec::new()),
            local_media_root: Some(local_media_root),
            lifecycle: ServerLifecycle::new(),
            request_semaphore: Arc::new(Semaphore::new(max_concurrent_requests)),
            request_global_capacity: max_concurrent_requests,
            request_admission: RequestAdmissionLimiter::new(max_concurrent_requests),
            realtime_session_semaphore: Arc::new(Semaphore::new(realtime_session_capacity)),
            realtime_session_capacity,
            request_timeout_secs,
            response_store_limit,
            response_store: Arc::new(RwLock::new(HashMap::new())),
            speech_outcomes: Arc::new(crate::speech_outcomes::SpeechOutcomeStore::from_tuning()),
            chat_store,
            transcription_store,
            diarization_store,
            diarization_jobs: DiarizationJobRegistry::default(),
            transcription_tasks: RecordTaskRegistry::default(),
            speech_stream_tasks: RecordTaskRegistry::default(),
            speech_history_store,
            saved_voice_store,
            onboarding_store,
            studio_store,
            studio_render_wake: Arc::new(tokio::sync::Notify::new()),
            voice_store,
            voice_observation_store,
            batch_runtime_store,
            artifact_store,
            file_store,
            batch_api_store,
            batch_api_wake: Arc::new(tokio::sync::Notify::new()),
            media_ingest,
            batch_worker_health,
            stream_shutdown: Arc::new(tokio::sync::watch::Sender::new(false)),
            tenant_write_fence,
            media_storage,
            tenant_data_wake: Arc::new(tokio::sync::Notify::new()),
        })
    }

    /// Trust a signed caller identity from a gateway holding one of `keys`.
    pub fn with_trusted_gateway_keys(
        mut self,
        keys: Vec<izwi_gateway::gateway_identity::GatewayIdentityKey>,
    ) -> Self {
        self.trusted_gateway_keys = Arc::from(keys);
        self
    }

    pub fn with_enterprise_hooks_and_persistence(
        runtime: RuntimeService,
        serve_config: &ServeRuntimeConfig,
        enterprise_hooks: EnterpriseHooks,
        persistence: PersistenceContext,
    ) -> anyhow::Result<Self> {
        let (max_concurrent_requests, request_timeout_secs) = request_limits(serve_config);
        let response_store_limit = store_limit_from_env(
            "IZWI_MAX_RESPONSE_STORE_ENTRIES",
            DEFAULT_RESPONSE_STORE_LIMIT,
        );
        let realtime_session_capacity = realtime_session_limit_from_env();
        let store_database = StoreDatabase::from_connection(persistence.database.connection());
        let media_storage = persistence.media_storage();
        // The node that owns the in-process jobs these stores start (P1V-1).
        let node = NodeIdentity::from_env();

        let chat_store = Arc::new(ChatStore::initialize_with_database(store_database.clone()));
        let transcription_store = Arc::new(
            TranscriptionStore::initialize_with_storage(
                store_database.clone(),
                media_storage.clone(),
            )
            .with_node_identity(node.clone()),
        );
        let diarization_store = Arc::new(
            DiarizationStore::initialize_with_storage(
                store_database.clone(),
                media_storage.clone(),
            )
            .with_node_identity(node.clone()),
        );
        let saved_voice_store = Arc::new(SavedVoiceStore::initialize_with_storage(
            store_database.clone(),
            media_storage.clone(),
        ));
        let studio_store = Arc::new(StudioProjectStore::initialize_with_database(
            store_database.clone(),
        ));
        let voice_store = Arc::new(VoiceStore::initialize_with_database(store_database.clone()));
        let voice_observation_store = Arc::new(VoiceObservationStore::initialize_with_database(
            store_database.clone(),
        ));
        let onboarding_store = Arc::new(OnboardingStore::initialize_with_database(
            store_database.clone(),
        ));
        let batch_runtime_store = Arc::new(BatchRuntimeStore::initialize_with_database(
            store_database.clone(),
        ));
        let artifact_store = Arc::new(ArtifactStore::new(
            batch_runtime_store.clone(),
            media_storage.clone(),
            ArtifactStoreLimits::default(),
        )?);
        let file_store = Arc::new(crate::file_store::FileStore::new(
            store_database.clone(),
            artifact_store.clone(),
        ));
        let batch_api_store = Arc::new(crate::batch_api_store::BatchApiStore::new(
            store_database.clone(),
        ));
        let speech_history_store = Arc::new(
            SpeechHistoryStore::initialize_with_storage(
                store_database.clone(),
                media_storage.clone(),
                artifact_store.clone(),
            )
            .with_node_identity(node),
        );
        let media_ingest = Arc::new(MediaIngestService::new(
            media_storage.clone(),
            batch_runtime_store.clone(),
        ));
        let batch_worker_health = BatchWorkerHealth::new("local-batch-worker");

        let tenant_write_fence = Arc::new(crate::tenant_data::fence::TenantWriteFence::new(
            batch_runtime_store.clone(),
        ));
        let runtime = Arc::new(runtime);
        crate::enterprise_actions::install_model_load_gate(&runtime, &enterprise_hooks);
        Ok(Self {
            runtime,
            enterprise_hooks,
            trusted_gateway_keys: Arc::from(Vec::new()),
            local_media_root: persistence.local_media_root().cloned(),
            lifecycle: ServerLifecycle::new(),
            request_semaphore: Arc::new(Semaphore::new(max_concurrent_requests)),
            request_global_capacity: max_concurrent_requests,
            request_admission: RequestAdmissionLimiter::new(max_concurrent_requests),
            realtime_session_semaphore: Arc::new(Semaphore::new(realtime_session_capacity)),
            realtime_session_capacity,
            request_timeout_secs,
            response_store_limit,
            response_store: Arc::new(RwLock::new(HashMap::new())),
            speech_outcomes: Arc::new(crate::speech_outcomes::SpeechOutcomeStore::from_tuning()),
            chat_store,
            transcription_store,
            diarization_store,
            diarization_jobs: DiarizationJobRegistry::default(),
            transcription_tasks: RecordTaskRegistry::default(),
            speech_stream_tasks: RecordTaskRegistry::default(),
            speech_history_store,
            saved_voice_store,
            onboarding_store,
            studio_store,
            studio_render_wake: Arc::new(tokio::sync::Notify::new()),
            voice_store,
            voice_observation_store,
            batch_runtime_store,
            artifact_store,
            file_store,
            batch_api_store,
            batch_api_wake: Arc::new(tokio::sync::Notify::new()),
            media_ingest,
            batch_worker_health,
            stream_shutdown: Arc::new(tokio::sync::watch::Sender::new(false)),
            tenant_write_fence,
            media_storage,
            tenant_data_wake: Arc::new(tokio::sync::Notify::new()),
        })
    }

    /// Admit a synchronous HTTP request (chat, agent turns, `/v1/audio/*`)
    /// of `class`, waiting at most
    /// `IZWI_ADMISSION_QUEUE_TIMEOUT_SECS` for a slot (realtime requests wait
    /// without limit). A request that is not admitted in time is refused
    /// with `429`: `rate_limit_exceeded`, or OpenAI's flex answer
    /// `resource_unavailable` for batch-class work.
    pub async fn admit_request(
        &self,
        class: WorkloadClass,
    ) -> Result<AdmissionPermit<'_>, ApiError> {
        self.request_admission
            .admit(class, &self.request_semaphore)
            .await
    }

    /// [`Self::admit_request`] with an owned permit, for spawned tasks.
    pub async fn admit_request_owned(
        &self,
        class: WorkloadClass,
    ) -> Result<OwnedAdmissionPermit, ApiError> {
        self.request_admission
            .admit_owned(class, self.request_semaphore.clone())
            .await
    }

    /// [`Self::admit_request_owned`] for a long recording. One is a single
    /// request, but it can hold its permit for as long as hundreds of short
    /// clips, so live ones also take one of `IZWI_MAX_LONG_AUDIO_REQUESTS`
    /// places (half the request limit) and leave the rest of the permits to
    /// short requests. Batch work is bounded by its own class limit instead,
    /// so its recordings never take a live one's place.
    pub async fn admit_recording_owned(
        &self,
        class: WorkloadClass,
    ) -> Result<OwnedAdmissionPermit, ApiError> {
        self.request_admission
            .admit_recording_owned(class, self.request_semaphore.clone())
            .await
    }

    /// The admission queue timeout, for tests of a full server.
    #[cfg(test)]
    pub(crate) fn with_admission_queue_timeout(mut self, queue_timeout: Option<Duration>) -> Self {
        self.request_admission = self.request_admission.with_queue_timeout(queue_timeout);
        self
    }

    /// Acquire a permit for a specific workload class, waiting as long as
    /// it takes: background work, durable jobs and work already under way.
    pub async fn acquire_workload_permit(&self, class: WorkloadClass) -> AdmissionPermit<'_> {
        self.request_admission
            .acquire(class, &self.request_semaphore)
            .await
    }

    /// [`Self::acquire_workload_permit`] with an owned permit, for spawned
    /// tasks.
    pub async fn acquire_owned_workload_permit(
        &self,
        class: WorkloadClass,
    ) -> Result<OwnedAdmissionPermit, tokio::sync::AcquireError> {
        self.request_admission
            .acquire_owned(class, self.request_semaphore.clone())
            .await
    }

    pub fn request_admission_snapshot(&self) -> RequestAdmissionSnapshot {
        self.request_admission
            .snapshot(&self.request_semaphore, self.request_global_capacity)
    }

    /// Reserve an active realtime websocket slot before allocating session buffers.
    pub fn try_acquire_realtime_session(&self) -> Option<OwnedSemaphorePermit> {
        self.realtime_session_semaphore
            .clone()
            .try_acquire_owned()
            .ok()
    }

    pub fn realtime_session_admission_snapshot(&self) -> RealtimeSessionAdmissionSnapshot {
        let available = self.realtime_session_semaphore.available_permits();
        RealtimeSessionAdmissionSnapshot {
            capacity: self.realtime_session_capacity,
            active: self.realtime_session_capacity.saturating_sub(available),
            available,
        }
    }

    pub async fn store_response_record(&self, record: StoredResponseRecord) {
        let mut store = self.response_store.write().await;
        store.insert(record.id.clone(), record);
        trim_store_by(&mut store, self.response_store_limit, |record| {
            record.created_at
        });
    }
}

fn request_limits(serve_config: &ServeRuntimeConfig) -> (usize, u64) {
    (
        serve_config.max_concurrent_requests.max(1),
        serve_config.request_timeout_secs.max(1),
    )
}

fn store_limit_from_env(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn class_limit_from_env(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default.max(1))
}

/// `IZWI_ADMISSION_QUEUE_TIMEOUT_SECS`: how long an HTTP request waits for
/// admission; 0 waits without limit.
fn admission_queue_timeout_from_env() -> Option<Duration> {
    let secs = std::env::var("IZWI_ADMISSION_QUEUE_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ADMISSION_QUEUE_TIMEOUT_SECS);
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// The `429` for a request of `class` that waited `waited` for admission.
/// Batch-class work is a flex request, which OpenAI answers with "Resource
/// Unavailable" when no capacity is free.
fn admission_timeout_error(class: WorkloadClass, waited: Duration) -> ApiError {
    let secs = waited.as_secs();
    let (code, message) = match class {
        WorkloadClass::Batch => (
            "resource_unavailable",
            format!(
                "Resource Unavailable: no capacity for flex requests became free within {secs} seconds. Retry later, or send the request at the default service tier."
            ),
        ),
        _ => (
            "rate_limit_exceeded",
            format!(
                "The server is at capacity: the request waited {secs} seconds for admission. Retry shortly."
            ),
        ),
    };
    ApiError {
        status: axum::http::StatusCode::TOO_MANY_REQUESTS,
        message,
        detail: Some(ApiErrorDetail {
            param: None,
            code: Some(code),
        }),
    }
}

fn realtime_session_limit_from_env() -> usize {
    std::env::var("IZWI_MAX_REALTIME_SESSIONS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_MAX_REALTIME_SESSIONS)
}

fn trim_store_by<T>(
    store: &mut HashMap<String, T>,
    max_entries: usize,
    timestamp_of: impl Fn(&T) -> u64,
) {
    while store.len() > max_entries {
        let Some(oldest_key) = store
            .iter()
            .min_by(|(left_key, left), (right_key, right)| {
                timestamp_of(left)
                    .cmp(&timestamp_of(right))
                    .then_with(|| left_key.cmp(right_key))
            })
            .map(|(key, _)| key.clone())
        else {
            break;
        };
        store.remove(&oldest_key);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        request_limits, trim_store_by, AppState, DiarizationJobRegistry, RequestAdmissionLimiter,
        RequestAdmissionLimits, StoredResponseInputItem, StoredResponseRecord,
    };
    use crate::test_support::env_lock;
    use izwi_core::{
        backends::BackendPreference, RuntimeService, ServeRuntimeConfig, WorkloadClass,
    };
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::Semaphore;

    /// PIPE-7: a registered job can be cancelled by its record id, and it
    /// leaves the registry once its task drops the registration.
    #[test]
    fn diarization_job_registry_cancels_running_jobs_by_record_id() {
        let registry = DiarizationJobRegistry::default();
        let job = registry.register("dir_running");
        assert!(!job.cancellation().is_cancelled());
        assert!(!registry.cancel("dir_other"));
        assert!(registry.cancel("dir_running"));
        assert!(job.cancellation().is_cancelled());
        drop(job);
        assert!(!registry.cancel("dir_running"));
    }

    #[test]
    fn trim_store_by_evicts_oldest_response_record() {
        let mut store = HashMap::new();
        store.insert(
            "resp-old".to_string(),
            StoredResponseRecord {
                id: "resp-old".to_string(),
                tenant_scope: String::new(),
                created_at: 10,
                status: "completed".to_string(),
                model: "test".to_string(),
                input_items: vec![StoredResponseInputItem {
                    role: "user".to_string(),
                    content: "old".to_string(),
                    item: None,
                }],
                output_text: Some("old".to_string()),
                output_function_calls: Vec::new(),
                input_tokens: 1,
                output_tokens: 1,
                input_cached_tokens: 1,
                error: None,
                metadata: None,
            },
        );
        store.insert(
            "resp-new".to_string(),
            StoredResponseRecord {
                id: "resp-new".to_string(),
                tenant_scope: String::new(),
                created_at: 20,
                status: "completed".to_string(),
                model: "test".to_string(),
                input_items: Vec::new(),
                output_text: Some("new".to_string()),
                output_function_calls: Vec::new(),
                input_tokens: 1,
                output_tokens: 1,
                input_cached_tokens: 1,
                error: None,
                metadata: None,
            },
        );

        trim_store_by(&mut store, 1, |record| record.created_at);

        assert!(store.contains_key("resp-new"));
        assert!(!store.contains_key("resp-old"));
    }

    #[test]
    fn request_limits_use_serve_runtime_limits() {
        let serve_config = ServeRuntimeConfig {
            max_concurrent_requests: 7,
            request_timeout_secs: 91,
            ..ServeRuntimeConfig::default()
        };

        let (max_concurrent_requests, request_timeout_secs) = request_limits(&serve_config);

        assert_eq!(request_timeout_secs, 91);
        assert_eq!(max_concurrent_requests, 7);
    }

    #[tokio::test]
    async fn admission_limiter_reserves_capacity_from_batch_by_default() {
        let limits = RequestAdmissionLimits {
            global: 4,
            realtime: 4,
            interactive: 4,
            streaming: 4,
            online: 4,
            batch: 3,
            background: 3,
            long_audio: 1,
        };
        let limiter = RequestAdmissionLimiter::from_limits(limits);
        let global = Arc::new(Semaphore::new(4));

        let _batch_1 = limiter
            .acquire_owned(WorkloadClass::Batch, global.clone())
            .await
            .expect("batch permit should acquire");
        let _batch_2 = limiter
            .acquire_owned(WorkloadClass::Batch, global.clone())
            .await
            .expect("batch permit should acquire");
        let _batch_3 = limiter
            .acquire_owned(WorkloadClass::Batch, global.clone())
            .await
            .expect("batch permit should acquire");

        let snapshot = limiter.snapshot(&global, 4);
        assert_eq!(snapshot.global.available, 1);
        assert_eq!(snapshot.batch.available, 0);

        let _realtime = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            limiter.acquire_owned(WorkloadClass::Realtime, global.clone()),
        )
        .await
        .expect("realtime should not wait behind saturated batch class")
        .expect("realtime permit should acquire");
        assert_eq!(global.available_permits(), 0);
    }

    #[tokio::test]
    async fn admission_limiter_reserves_realtime_capacity_across_non_realtime_classes() {
        let limits = RequestAdmissionLimits {
            global: 4,
            realtime: 4,
            interactive: 4,
            streaming: 4,
            online: 4,
            batch: 4,
            background: 4,
            long_audio: 1,
        };
        let limiter = RequestAdmissionLimiter::from_limits(limits);
        let global = Arc::new(Semaphore::new(4));

        let _interactive = limiter
            .acquire_owned(WorkloadClass::Interactive, global.clone())
            .await
            .expect("interactive permit should acquire");
        let _batch = limiter
            .acquire_owned(WorkloadClass::Batch, global.clone())
            .await
            .expect("batch permit should acquire");
        let _background = limiter
            .acquire_owned(WorkloadClass::Background, global.clone())
            .await
            .expect("background permit should acquire");

        let snapshot = limiter.snapshot(&global, 4);
        assert_eq!(snapshot.non_realtime.available, 0);
        assert_eq!(snapshot.global.available, 1);

        let realtime = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            limiter.acquire_owned(WorkloadClass::Realtime, global.clone()),
        )
        .await
        .expect("realtime should retain reserved global capacity")
        .expect("realtime permit should acquire");
        let context = realtime.runtime_context();
        assert_eq!(context.workload_class, WorkloadClass::Realtime);
        assert!(context.admission_ms.is_some_and(|wait_ms| wait_ms >= 0.0));
    }

    /// Long recordings never take every request permit: the next one waits
    /// outside, and short requests still get in.
    #[tokio::test]
    async fn long_recordings_leave_room_for_short_requests() {
        let limits = RequestAdmissionLimits {
            global: 4,
            realtime: 4,
            interactive: 4,
            streaming: 4,
            online: 4,
            batch: 4,
            background: 4,
            long_audio: 1,
        };
        let limiter = RequestAdmissionLimiter::from_limits(limits)
            .with_queue_timeout(Some(Duration::from_millis(20)));
        let global = Arc::new(Semaphore::new(4));

        let recording = limiter
            .admit_recording_owned(WorkloadClass::Interactive, global.clone())
            .await
            .expect("the first recording has a place");
        let refused = limiter
            .admit_recording_owned(WorkloadClass::Streaming, global.clone())
            .await
            .err()
            .expect("the second waits, and is refused in time");
        assert_eq!(refused.status, axum::http::StatusCode::TOO_MANY_REQUESTS);
        let _short = limiter
            .admit(WorkloadClass::Interactive, &global)
            .await
            .expect("a short request gets in");

        drop(recording);
        let _batch = limiter
            .admit_recording_owned(WorkloadClass::Batch, global.clone())
            .await
            .expect("a batch recording runs");
        let _next = limiter
            .admit_recording_owned(WorkloadClass::Streaming, global.clone())
            .await
            .expect("without taking the place the first one freed");
    }

    fn full_limiter(queue_timeout: Option<Duration>) -> (RequestAdmissionLimiter, Arc<Semaphore>) {
        let limits = RequestAdmissionLimits {
            global: 2,
            realtime: 1,
            interactive: 1,
            streaming: 1,
            online: 1,
            batch: 1,
            background: 1,
            long_audio: 1,
        };
        let limiter =
            RequestAdmissionLimiter::from_limits(limits).with_queue_timeout(queue_timeout);
        // Nothing is free: the realtime slot and the non-realtime slot are taken.
        (limiter, Arc::new(Semaphore::new(0)))
    }

    /// A request that is not admitted within the queue timeout is refused
    /// with 429: `rate_limit_exceeded` for interactive, streaming and online
    /// work, OpenAI's flex answer for batch work.
    #[tokio::test]
    async fn admission_times_out_with_a_429_in_the_shape_of_its_class() {
        let (limiter, global) = full_limiter(Some(Duration::from_millis(20)));
        for (class, code) in [
            (WorkloadClass::Interactive, "rate_limit_exceeded"),
            (WorkloadClass::Streaming, "rate_limit_exceeded"),
            (WorkloadClass::Online, "rate_limit_exceeded"),
            (WorkloadClass::Batch, "resource_unavailable"),
        ] {
            let borrowed = limiter.admit(class, &global).await.err();
            let owned = limiter.admit_owned(class, global.clone()).await.err();
            for error in [borrowed, owned] {
                let error = error.unwrap_or_else(|| panic!("{class:?} should time out"));
                assert_eq!(error.status, axum::http::StatusCode::TOO_MANY_REQUESTS);
                assert_eq!(error.detail.and_then(|detail| detail.code), Some(code));
                assert_eq!(
                    error.message.contains("Resource Unavailable"),
                    class == WorkloadClass::Batch,
                    "{class:?}: {}",
                    error.message
                );
                let body = error.openai_body();
                assert_eq!(body["error"]["type"], "rate_limit_error");
                assert_eq!(body["error"]["code"], code);
            }
        }
        // A timed-out wait holds nothing.
        let snapshot = limiter.snapshot(&global, 2);
        assert_eq!(snapshot.interactive.available, 1);
        assert_eq!(snapshot.batch.available, 1);
        assert_eq!(snapshot.non_realtime.available, 1);
    }

    /// A timeout of 0 keeps the unbounded wait, and realtime work waits
    /// without limit whatever the timeout.
    #[tokio::test]
    async fn admission_waits_without_limit_for_realtime_and_when_unbounded() {
        for (queue_timeout, class) in [
            (None, WorkloadClass::Interactive),
            (None, WorkloadClass::Batch),
            (Some(Duration::from_millis(20)), WorkloadClass::Realtime),
        ] {
            let (limiter, global) = full_limiter(queue_timeout);
            let waiting = {
                let limiter = limiter.clone();
                let global = global.clone();
                tokio::spawn(async move { limiter.admit_owned(class, global).await })
            };
            tokio::time::sleep(Duration::from_millis(80)).await;
            assert!(!waiting.is_finished(), "{class:?} should still be waiting");
            global.add_permits(1);
            let permit = tokio::time::timeout(Duration::from_secs(5), waiting)
                .await
                .expect("the wait ends once a slot is free")
                .expect("task")
                .unwrap_or_else(|error| panic!("{class:?}: {}", error.message));
            assert_eq!(permit.runtime_context().workload_class, class);
        }
    }

    /// Internal callers (durable workers, background work) keep the
    /// unbounded wait even when HTTP admission is bounded.
    #[tokio::test]
    async fn internal_acquisition_is_not_bounded_by_the_queue_timeout() {
        let (limiter, global) = full_limiter(Some(Duration::from_millis(20)));
        let waiting = {
            let limiter = limiter.clone();
            let global = global.clone();
            tokio::spawn(async move { limiter.acquire_owned(WorkloadClass::Batch, global).await })
        };
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!waiting.is_finished());
        global.add_permits(1);
        assert!(tokio::time::timeout(Duration::from_secs(5), waiting)
            .await
            .expect("the wait ends once a slot is free")
            .expect("task")
            .is_ok());
    }

    #[test]
    fn admission_queue_timeout_defaults_to_30_seconds_and_0_is_unbounded() {
        let _guard = env_lock();
        let key = "IZWI_ADMISSION_QUEUE_TIMEOUT_SECS";
        std::env::remove_var(key);
        assert_eq!(
            super::admission_queue_timeout_from_env(),
            Some(Duration::from_secs(30))
        );
        std::env::set_var(key, "5");
        assert_eq!(
            super::admission_queue_timeout_from_env(),
            Some(Duration::from_secs(5))
        );
        std::env::set_var(key, "0");
        assert_eq!(super::admission_queue_timeout_from_env(), None);
        std::env::remove_var(key);
    }

    #[test]
    fn admission_limits_leave_one_slot_for_non_batch_work_when_possible() {
        let _guard = env_lock();
        clear_admission_env();

        let limits = RequestAdmissionLimits::from_env(4);
        assert_eq!(limits.realtime, 4);
        assert_eq!(limits.interactive, 4);
        assert_eq!(limits.streaming, 4);
        assert_eq!(limits.online, 4);
        assert_eq!(limits.batch, 3);
        assert_eq!(limits.background, 3);

        clear_admission_env();
    }

    #[tokio::test]
    async fn app_state_response_store_limit_evicts_oldest_record() {
        let _guard = env_lock();
        let (state, _temp_dir) = test_app_state("response_store_limit", 1);

        state
            .store_response_record(response_record("resp-old", 10))
            .await;
        state
            .store_response_record(response_record("resp-new", 20))
            .await;

        let store = state.response_store.read().await;
        assert!(store.contains_key("resp-new"));
        assert!(!store.contains_key("resp-old"));
    }

    #[test]
    fn app_state_bounds_active_realtime_sessions_independently() {
        let _guard = env_lock();
        std::env::set_var("IZWI_MAX_REALTIME_SESSIONS", "1");
        let (state, _temp_dir) = test_app_state("realtime_session_limit", 8);

        assert_eq!(
            state.realtime_session_admission_snapshot(),
            super::RealtimeSessionAdmissionSnapshot {
                capacity: 1,
                active: 0,
                available: 1,
            }
        );

        let permit = state
            .try_acquire_realtime_session()
            .expect("first realtime session should be admitted");
        assert!(state.try_acquire_realtime_session().is_none());
        assert_eq!(state.realtime_session_admission_snapshot().active, 1);

        drop(permit);
        assert_eq!(state.realtime_session_admission_snapshot().available, 1);
        std::env::remove_var("IZWI_MAX_REALTIME_SESSIONS");
    }

    fn response_record(id: &str, created_at: u64) -> StoredResponseRecord {
        StoredResponseRecord {
            id: id.to_string(),
            tenant_scope: String::new(),
            created_at,
            status: "completed".to_string(),
            model: "test".to_string(),
            input_items: Vec::new(),
            output_text: Some(id.to_string()),
            output_function_calls: Vec::new(),
            input_tokens: 1,
            output_tokens: 1,
            input_cached_tokens: 1,
            error: None,
            metadata: None,
        }
    }

    fn test_app_state(name: &str, response_limit: usize) -> (AppState, tempfile::TempDir) {
        let temp_dir = tempfile::tempdir().expect("temp dir should create");
        let models_dir = temp_dir.path().join("models");
        let media_dir = temp_dir.path().join("media");
        std::fs::create_dir_all(&models_dir).expect("models dir should be created");

        std::env::set_var(
            "IZWI_DB_PATH",
            temp_dir.path().join(format!("{name}.sqlite3")),
        );
        std::env::set_var("IZWI_MEDIA_DIR", &media_dir);
        std::env::set_var(
            "IZWI_MAX_RESPONSE_STORE_ENTRIES",
            response_limit.to_string(),
        );

        let serve_config = ServeRuntimeConfig {
            backend: BackendPreference::Cpu,
            models_dir,
            ..ServeRuntimeConfig::default()
        };
        let runtime =
            with_suppressed_panic_hook(|| RuntimeService::new(serve_config.engine_config()))
                .expect("runtime should initialize");
        let state = AppState::new(runtime, &serve_config).expect("state should initialize");
        clear_store_env();

        (state, temp_dir)
    }

    fn clear_store_env() {
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
        std::env::remove_var("IZWI_MAX_RESPONSE_STORE_ENTRIES");
    }

    fn clear_admission_env() {
        for key in [
            "IZWI_MAX_REALTIME_REQUESTS",
            "IZWI_MAX_INTERACTIVE_REQUESTS",
            "IZWI_MAX_STREAMING_REQUESTS",
            "IZWI_MAX_ONLINE_REQUESTS",
            "IZWI_MAX_BATCH_REQUESTS",
            "IZWI_MAX_BACKGROUND_REQUESTS",
            "IZWI_MAX_LONG_AUDIO_REQUESTS",
        ] {
            std::env::remove_var(key);
        }
    }

    fn with_suppressed_panic_hook<T>(f: impl FnOnce() -> T) -> T {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = f();
        std::panic::set_hook(default_hook);
        result
    }
}
