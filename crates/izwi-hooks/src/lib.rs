//! OSS enterprise hook contracts for Izwi.
//!
//! The open-source build uses the no-op implementations in this crate. A private
//! enterprise repository can depend on these traits, implement them, and pass an
//! [`EnterpriseHooks`] bundle into the reusable server entry point.
//!
//! Prefer `izwi_server::run_from_cli_blocking(hooks)` from a synchronous
//! `fn main`: it sizes the engine's CPU thread pools before any thread starts,
//! then runs the server on its own Tokio runtime. The async
//! `izwi_server::run_from_cli(hooks).await` stays supported for a
//! `#[tokio::main]` binary and behaves as before. To migrate, drop
//! `#[tokio::main]`, make `main` synchronous, build the hooks without
//! `.await`, and call `run_from_cli_blocking`.

pub mod model_check;
#[cfg(feature = "test-support")]
pub mod recording;
mod tenant_scope;
pub mod usage_keys;

pub use tenant_scope::{TenantScope, ANONYMOUS_TENANT_SCOPE};

use async_trait::async_trait;
use sea_orm::DatabaseConnection;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

pub type HookResult<T> = Result<T, HookError>;
pub type HookMetadata = BTreeMap<String, String>;

#[derive(Debug, thiserror::Error)]
pub enum HookError {
    #[error("enterprise hook denied request: {0}")]
    Denied(String),
    /// The request itself is malformed (HTTP 400), not merely unauthorized.
    #[error("enterprise hook rejected a malformed request: {0}")]
    Invalid(String),
    #[error("enterprise hook did not find resource: {0}")]
    NotFound(String),
    #[error("enterprise hook failed: {0}")]
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Principal {
    pub id: String,
    pub display_name: Option<String>,
    pub tenant_id: Option<String>,
    pub roles: Vec<String>,
    pub attributes: HookMetadata,
}

impl Principal {
    pub fn local_anonymous() -> Self {
        Self {
            id: "local-anonymous".to_string(),
            display_name: Some("Local user".to_string()),
            tenant_id: None,
            roles: vec!["local".to_string()],
            attributes: HookMetadata::new(),
        }
    }

    /// Whether this is exactly [`Principal::local_anonymous`]: the no-op
    /// auth hook's caller, who owns a single-user install's records.
    pub fn is_local_anonymous(&self) -> bool {
        *self == Self::local_anonymous()
    }

    /// The name quotas, leases and record scopes derive from:
    /// `tenant:<tenant_id>`, or `principal:<id>` for a principal with no
    /// tenant.
    pub fn namespace(&self) -> String {
        match &self.tenant_id {
            Some(tenant) => format!("tenant:{tenant}"),
            None => format!("principal:{}", self.id),
        }
    }

    /// Whether a role of this principal is `role`.
    pub fn has_role(&self, role: &str) -> bool {
        self.roles.iter().any(|candidate| candidate == role)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeaderPair {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestEnvelope {
    pub correlation_id: String,
    pub method: String,
    pub path: String,
    pub headers: Vec<HeaderPair>,
    pub remote_addr: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnterpriseAction {
    HttpRequest,
    /// The gateway's once-per-request admission of an inference request
    /// (resource: the route), and the action of quota requests, usage
    /// commits and WebSocket session-end events.
    Inference,
    /// May this caller run this model: asked once per inference, after the
    /// request is parsed and its model resolved, with an `InferenceRequest`
    /// resource naming the model and the caller's tenant
    /// ([`ResourceDescriptor::inference`]) and the [`model_check`] metadata.
    /// It is a check, not an admission: a policy must not count it as a
    /// request (the request was admitted, and counted, by its `HttpRequest`
    /// or `Inference` call).
    InferenceModel,
    ModelDownload,
    ModelLoad,
    /// Taking a loaded model out of memory.
    ModelUnload,
    ModelDelete,
    DataRead,
    DataWrite,
    DataDelete,
    DataExport,
    VoiceClone,
    AgentToolExecute,
    AdminOperation,
    DesktopStartup,
    SecretRead,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceKind {
    HttpRoute,
    InferenceRequest,
    ModelArtifact,
    DataRecord,
    MediaObject,
    VoiceProfile,
    AgentTool,
    DesktopRuntime,
    AdminWorkflow,
    Secret,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceDescriptor {
    pub kind: ResourceKind,
    pub id: Option<String>,
    pub model_id: Option<String>,
    pub tenant_id: Option<String>,
    pub attributes: HookMetadata,
}

impl ResourceDescriptor {
    pub fn http_route(path: impl Into<String>) -> Self {
        Self {
            kind: ResourceKind::HttpRoute,
            id: Some(path.into()),
            model_id: None,
            tenant_id: None,
            attributes: HookMetadata::new(),
        }
    }

    /// A model's weights, named by the model id the catalog uses.
    pub fn model_artifact(model_id: impl Into<String>) -> Self {
        let model_id = model_id.into();
        Self {
            kind: ResourceKind::ModelArtifact,
            id: Some(model_id.clone()),
            model_id: Some(model_id),
            tenant_id: None,
            attributes: HookMetadata::new(),
        }
    }

    /// A stored record. `record_kind` (`transcription`, `chat_thread`, ...)
    /// is the `record_kind` attribute; `id` is `None` for a whole listing.
    pub fn data_record(record_kind: impl Into<String>, id: Option<String>) -> Self {
        Self {
            kind: ResourceKind::DataRecord,
            id,
            model_id: None,
            tenant_id: None,
            attributes: HookMetadata::from([("record_kind".to_string(), record_kind.into())]),
        }
    }

    /// One inference request on `model_id` (the canonical model id), for
    /// the principal of tenant `tenant_id` (the principal's own
    /// `tenant_id`): the resource of quota requests and usage commits.
    pub fn inference(model_id: impl Into<String>, tenant_id: Option<String>) -> Self {
        Self {
            kind: ResourceKind::InferenceRequest,
            id: None,
            model_id: Some(model_id.into()),
            tenant_id,
            attributes: HookMetadata::new(),
        }
    }

    /// A voice: a saved voice by its id, or `None` for reference audio that
    /// arrives with a request and is not stored as a voice.
    pub fn voice_profile(id: Option<String>) -> Self {
        Self {
            kind: ResourceKind::VoiceProfile,
            id,
            model_id: None,
            tenant_id: None,
            attributes: HookMetadata::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorizationRequest {
    pub principal: Principal,
    pub action: EnterpriseAction,
    pub resource: ResourceDescriptor,
    pub request: Option<RequestEnvelope>,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorizationDecision {
    pub allowed: bool,
    pub reason: Option<String>,
}

impl AuthorizationDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            reason: None,
        }
    }

    pub fn deny(reason: impl Into<String>) -> Self {
        Self {
            allowed: false,
            reason: Some(reason.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditCategory {
    Request,
    Inference,
    Data,
    Model,
    Admin,
    Agent,
    Desktop,
    Security,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditOutcome {
    Success,
    Failure,
    Denied,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEvent {
    pub category: AuditCategory,
    pub action: EnterpriseAction,
    pub outcome: AuditOutcome,
    pub principal: Option<Principal>,
    pub resource: Option<ResourceDescriptor>,
    pub correlation_id: Option<String>,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataGovernanceAction {
    Read,
    Write,
    Delete,
    Export,
    Retain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataGovernanceRequest {
    pub principal: Option<Principal>,
    pub action: DataGovernanceAction,
    pub resource: ResourceDescriptor,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataGovernanceDecision {
    pub allowed: bool,
    pub retain_for_days: Option<u32>,
    pub reason: Option<String>,
}

impl DataGovernanceDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            retain_for_days: None,
            reason: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArtifactOperation {
    ResolveCatalog,
    Download,
    Verify,
    Load,
    Unload,
    Delete,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArtifactRequest {
    pub principal: Option<Principal>,
    pub operation: ModelArtifactOperation,
    pub model_id: String,
    pub source: Option<String>,
    pub expected_sha256: Option<String>,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArtifactDecision {
    pub allowed: bool,
    pub source_override: Option<String>,
    pub required_sha256: Option<String>,
    pub reason: Option<String>,
}

impl ModelArtifactDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            source_override: None,
            required_sha256: None,
            reason: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservabilityEventKind {
    Request,
    Inference,
    Runtime,
    Model,
    Data,
    Admin,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservabilityEvent {
    pub kind: ObservabilityEventKind,
    pub name: String,
    pub principal: Option<Principal>,
    pub correlation_id: Option<String>,
    pub attributes: HookMetadata,
}

/// Whether an inference request may run, asked before it is admitted. Izwi
/// names the inference in `metadata` with the [`usage_keys`]
/// (`correlation_id`, `model`, `route_class`, `units_kind`, and an estimate
/// such as `characters` or `audio_input_seconds` when it has one).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotaRequest {
    pub principal: Option<Principal>,
    pub action: EnterpriseAction,
    pub resource: ResourceDescriptor,
    pub estimated_units: Option<u64>,
    pub metadata: HookMetadata,
}

/// What an admitted request actually used, reported once it completes so a
/// metering backend can settle against the estimate it admitted. Izwi
/// describes the inference in `metadata` with the [`usage_keys`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotaUsage {
    pub principal: Option<Principal>,
    pub action: EnterpriseAction,
    pub resource: ResourceDescriptor,
    /// The `estimated_units` the request was evaluated with.
    pub estimated_units: Option<u64>,
    /// Input units consumed (prompt tokens for chat).
    pub input_units: u64,
    /// Output units produced (completion tokens for chat).
    pub output_units: u64,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotaDecision {
    pub allowed: bool,
    pub reason: Option<String>,
}

impl QuotaDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            reason: None,
        }
    }
}

/// The tenant [`QuotaLimiter::tenant_limits`] is asked about. Izwi builds
/// it; fields may be added.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantLimitsRequest {
    /// The caller whose request needed the limits. The answer is kept per
    /// tenant, so the other principals of `tenant_scope` share it.
    pub principal: Principal,
    /// The tenant key the gateway counts the caller's requests and
    /// concurrent work under, as a [`TenantScope`]:
    /// [`TenantScope::for_tenant`] of the principal's tenant, or
    /// [`TenantScope::for_principal`] for a principal with no tenant.
    pub tenant_scope: TenantScope,
}

/// One tenant's gateway limits, in place of the gateway's
/// `IZWI_GATEWAY_TENANT_*` defaults. A `None` field keeps the default for
/// that limit.
///
/// Values mean what the environment variables mean: totals for the whole
/// fleet, which a gateway in a partitioned fleet divides by the fleet size.
/// The gateway clamps each one to its hard caps, and `max_concurrent` to its
/// maximum in-flight requests; a `0` request rate, burst or concurrency
/// counts as `1`, and `tokens_per_minute: Some(0)` turns the token limit
/// off for the tenant.
///
/// Fields may be added, so build it with `..Default::default()`:
///
/// ```
/// let limits = izwi_hooks::TenantLimits {
///     requests_per_minute: Some(120),
///     max_concurrent: Some(2),
///     ..Default::default()
/// };
/// assert_eq!(limits.burst_requests, None);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TenantLimits {
    /// Requests per minute (`IZWI_GATEWAY_TENANT_REQUESTS_PER_MINUTE`).
    pub requests_per_minute: Option<u32>,
    /// Request burst (`IZWI_GATEWAY_TENANT_BURST_REQUESTS`).
    pub burst_requests: Option<u32>,
    /// Chat tokens per minute (`IZWI_GATEWAY_TENANT_TOKENS_PER_MINUTE`).
    pub tokens_per_minute: Option<u32>,
    /// Concurrent requests (`IZWI_GATEWAY_TENANT_MAX_CONCURRENT`).
    pub max_concurrent: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretRequest {
    pub key: String,
    pub purpose: String,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretValue {
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminWorkflowRequest {
    pub principal: Option<Principal>,
    pub action: EnterpriseAction,
    pub resource: ResourceDescriptor,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminWorkflowDecision {
    pub allowed: bool,
    pub requires_approval: bool,
    pub reason: Option<String>,
}

impl AdminWorkflowDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            requires_approval: false,
            reason: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentToolRequest {
    pub principal: Option<Principal>,
    pub tool_name: String,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentToolDecision {
    pub allowed: bool,
    pub reason: Option<String>,
}

impl AgentToolDecision {
    pub fn allow() -> Self {
        Self {
            allowed: true,
            reason: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopPolicyRequest {
    pub host: String,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesktopPolicy {
    pub allow_local_server: bool,
    pub allow_telemetry: bool,
    pub managed_server_url: Option<String>,
    pub metadata: HookMetadata,
}

impl DesktopPolicy {
    pub fn community_default() -> Self {
        Self {
            allow_local_server: true,
            allow_telemetry: true,
            managed_server_url: None,
            metadata: HookMetadata::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatabaseProviderRequest {
    pub purpose: String,
    pub metadata: HookMetadata,
}

impl DatabaseProviderRequest {
    pub fn server_runtime() -> Self {
        Self {
            purpose: "server_runtime".to_string(),
            metadata: HookMetadata::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatabaseBackend {
    Sqlite,
    Postgres,
    Mysql,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatabaseMigrationMode {
    IzwiManaged,
    ProviderManaged,
    Disabled,
}

#[derive(Clone)]
pub struct DatabaseConnectionDecision {
    pub connection: DatabaseConnection,
    pub backend: DatabaseBackend,
    pub migration_mode: DatabaseMigrationMode,
    pub metadata: HookMetadata,
}

#[derive(Clone)]
pub enum DatabaseProviderDecision {
    UseDefault,
    UseConnection(DatabaseConnectionDecision),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaStorageProviderRequest {
    pub purpose: String,
    pub metadata: HookMetadata,
}

impl MediaStorageProviderRequest {
    pub fn server_media() -> Self {
        Self {
            purpose: "server_media".to_string(),
            metadata: HookMetadata::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaNamespace {
    TranscriptionUpload,
    DiarizationUpload,
    GeneratedSpeech,
    SavedVoice,
    ChatMedia,
    Export,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaObjectKey {
    pub key: String,
}

impl MediaObjectKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self { key: key.into() }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaObjectMetadata {
    pub content_type: String,
    pub filename: Option<String>,
    pub content_length: Option<u64>,
    pub sha256: Option<String>,
    pub tenant_id: Option<String>,
    pub attributes: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaWriteRequest {
    pub namespace: MediaNamespace,
    pub record_id: String,
    pub preferred_filename: Option<String>,
    pub content_type: String,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMediaObject {
    pub key: MediaObjectKey,
    pub metadata: MediaObjectMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaReadRequest {
    pub key: MediaObjectKey,
    pub metadata: HookMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMediaBytes {
    pub bytes: Vec<u8>,
    pub metadata: MediaObjectMetadata,
}

/// A bounded reader; providers must not buffer the complete object before returning.
pub struct StoredMediaStream {
    pub reader: std::pin::Pin<Box<dyn tokio::io::AsyncRead + Send>>,
    pub metadata: MediaObjectMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaDeleteRequest {
    pub key: MediaObjectKey,
    pub metadata: HookMetadata,
}

/// Version one of the opt-in crash-recoverable media write protocol.
pub const MEDIA_RESERVED_WRITE_VERSION: u16 = 1;

/// A provider-visible write identity recorded durably before bytes are sent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaReservedWriteRequest {
    pub version: u16,
    pub write_id: String,
    pub expires_at_unix_ms: u64,
    pub content_length: u64,
    pub sha256: String,
    pub request: MediaWriteRequest,
}

/// Recover an expired or explicitly abandoned reserved write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaReservedWriteRecoveryRequest {
    pub version: u16,
    pub write_id: String,
    pub expires_at_unix_ms: u64,
    pub content_length: u64,
    pub sha256: String,
    pub request: MediaWriteRequest,
    pub storage_key: Option<MediaObjectKey>,
}

#[derive(Clone)]
pub enum MediaStorageProviderDecision {
    UseDefault,
    UseProvider(Arc<dyn MediaStorageProvider>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edition {
    Community,
    Enterprise,
    Other(String),
}

#[async_trait]
pub trait AuthProvider: Send + Sync {
    async fn authenticate(&self, request: &RequestEnvelope) -> HookResult<Principal>;
}

#[async_trait]
pub trait PolicyEngine: Send + Sync {
    async fn authorize(&self, request: &AuthorizationRequest) -> HookResult<AuthorizationDecision>;
}

#[async_trait]
pub trait AuditSink: Send + Sync {
    async fn record(&self, event: AuditEvent) -> HookResult<()>;
}

#[async_trait]
pub trait DataGovernanceProvider: Send + Sync {
    async fn evaluate(&self, request: &DataGovernanceRequest)
        -> HookResult<DataGovernanceDecision>;
}

#[async_trait]
pub trait ModelArtifactPolicy: Send + Sync {
    async fn evaluate(&self, request: &ModelArtifactRequest) -> HookResult<ModelArtifactDecision>;
}

#[async_trait]
pub trait ObservabilitySink: Send + Sync {
    async fn record(&self, event: ObservabilityEvent) -> HookResult<()>;
}

#[async_trait]
pub trait QuotaLimiter: Send + Sync {
    async fn evaluate(&self, request: &QuotaRequest) -> HookResult<QuotaDecision>;

    /// Records the actual usage of a request `evaluate` admitted, once it
    /// completes. Best effort: the response has already been served, so a
    /// failure here is logged, never surfaced to the caller.
    async fn commit(&self, _usage: &QuotaUsage) -> HookResult<()> {
        Ok(())
    }

    /// The gateway limits of the tenant `request` names: its request rate,
    /// token rate and concurrent requests. `Ok(None)` (the default) keeps
    /// the gateway's defaults for every limit.
    ///
    /// The gateway keeps the answer for each tenant for
    /// `IZWI_GATEWAY_TENANT_LIMITS_TTL_SECS` (30 s by default), asks again
    /// for one tenant at most once at a time, and gives each call 2 s. When
    /// a call fails or runs out of time it keeps the answer it had, or uses
    /// its defaults when it had none. This is not a request admission: it
    /// must not count as one.
    async fn tenant_limits(
        &self,
        _request: &TenantLimitsRequest,
    ) -> HookResult<Option<TenantLimits>> {
        Ok(None)
    }
}

#[async_trait]
pub trait SecretProvider: Send + Sync {
    async fn get_secret(&self, request: &SecretRequest) -> HookResult<Option<SecretValue>>;
}

#[async_trait]
pub trait AdminWorkflowHooks: Send + Sync {
    async fn review(&self, request: &AdminWorkflowRequest) -> HookResult<AdminWorkflowDecision>;
}

#[async_trait]
pub trait AgentToolPolicy: Send + Sync {
    async fn authorize_tool(&self, request: &AgentToolRequest) -> HookResult<AgentToolDecision>;
}

#[async_trait]
pub trait DesktopPolicyProvider: Send + Sync {
    async fn desktop_policy(&self, request: &DesktopPolicyRequest) -> HookResult<DesktopPolicy>;
}

#[async_trait]
pub trait DatabaseProvider: Send + Sync {
    async fn resolve_database(
        &self,
        request: &DatabaseProviderRequest,
    ) -> HookResult<DatabaseProviderDecision>;
}

#[async_trait]
pub trait MediaStorageResolver: Send + Sync {
    async fn resolve_media_storage(
        &self,
        request: &MediaStorageProviderRequest,
    ) -> HookResult<MediaStorageProviderDecision>;
}

#[async_trait]
pub trait MediaStorageProvider: Send + Sync {
    /// Reserved-write protocol implemented by these methods, if any.
    fn reserved_write_protocol_version(&self) -> Option<u16> {
        None
    }

    /// Whether protocol v1 reserved writes can stream from a finalized file.
    ///
    /// This is separate from `reserved_write_protocol_version` so an existing
    /// bytes-only provider is never silently treated as safe for large files.
    fn supports_reserved_file_writes(&self) -> bool {
        false
    }

    async fn put(
        &self,
        request: MediaWriteRequest,
        bytes: Vec<u8>,
    ) -> HookResult<StoredMediaObject>;

    /// Atomically publish one idempotent object for a pre-recorded write ID.
    ///
    /// Implementations must reject publication at or after `expires_at_unix_ms`.
    /// Repeating an ID may return the original object only when its bytes and
    /// metadata match. This is opt-in so legacy providers keep their existing
    /// behavior without being treated as crash-recoverable.
    async fn put_reserved(
        &self,
        _request: MediaReservedWriteRequest,
        _bytes: Vec<u8>,
    ) -> HookResult<StoredMediaObject> {
        Err(HookError::Failed(
            "Media provider does not support reserved writes".into(),
        ))
    }

    /// Atomically publish a finalized file for a pre-recorded write ID.
    ///
    /// Implementations must read with bounded buffers, validate the declared
    /// length and digest while reading, reject publication at or after the
    /// deadline, and provide the same idempotency/recovery fence as
    /// [`Self::put_reserved`].
    async fn put_reserved_file(
        &self,
        _request: MediaReservedWriteRequest,
        _path: std::path::PathBuf,
    ) -> HookResult<StoredMediaObject> {
        Err(HookError::Failed(
            "Media provider does not support reserved file writes".into(),
        ))
    }

    /// Remove every object associated with a reserved write after its deadline.
    ///
    /// The call must serialize with publication for the same write ID. A
    /// `NotFound` result means both that no object exists and that no future
    /// commit for this expired write ID can become visible.
    async fn recover_reserved_write(
        &self,
        _request: MediaReservedWriteRecoveryRequest,
    ) -> HookResult<()> {
        Err(HookError::Failed(
            "Media provider does not support reserved-write recovery".into(),
        ))
    }

    async fn get(&self, request: MediaReadRequest) -> HookResult<StoredMediaBytes>;

    /// Persist a stable, finalized file without a duration-sized allocation.
    /// Implementations must validate length and publish atomically; remote providers
    /// should use bounded multipart upload and abort incomplete uploads on failure.
    async fn put_file(
        &self,
        _request: MediaWriteRequest,
        _path: std::path::PathBuf,
        _content_length: u64,
    ) -> HookResult<StoredMediaObject> {
        Err(HookError::Failed(
            "Media provider does not support bounded file uploads".into(),
        ))
    }

    async fn get_stream(&self, _request: MediaReadRequest) -> HookResult<StoredMediaStream> {
        Err(HookError::Failed(
            "Media provider does not support streaming reads".into(),
        ))
    }

    async fn delete(&self, request: MediaDeleteRequest) -> HookResult<()>;
}

pub trait EditionCapabilities: Send + Sync {
    fn edition(&self) -> Edition;
    fn capability_enabled(&self, capability: &str) -> bool;
}

#[derive(Clone)]
pub struct EnterpriseHooks {
    pub auth: Arc<dyn AuthProvider>,
    pub policy: Arc<dyn PolicyEngine>,
    pub audit: Arc<dyn AuditSink>,
    pub data_governance: Arc<dyn DataGovernanceProvider>,
    pub model_artifacts: Arc<dyn ModelArtifactPolicy>,
    pub observability: Arc<dyn ObservabilitySink>,
    pub quotas: Arc<dyn QuotaLimiter>,
    pub secrets: Arc<dyn SecretProvider>,
    pub admin_workflows: Arc<dyn AdminWorkflowHooks>,
    pub agent_tools: Arc<dyn AgentToolPolicy>,
    pub desktop_policy: Arc<dyn DesktopPolicyProvider>,
    pub database: Arc<dyn DatabaseProvider>,
    pub media_storage: Arc<dyn MediaStorageResolver>,
    pub edition: Arc<dyn EditionCapabilities>,
}

impl EnterpriseHooks {
    pub fn noop() -> Self {
        Self {
            auth: Arc::new(NoopAuthProvider),
            policy: Arc::new(NoopPolicyEngine),
            audit: Arc::new(NoopAuditSink),
            data_governance: Arc::new(NoopDataGovernanceProvider),
            model_artifacts: Arc::new(NoopModelArtifactPolicy),
            observability: Arc::new(NoopObservabilitySink),
            quotas: Arc::new(NoopQuotaLimiter),
            secrets: Arc::new(NoopSecretProvider),
            admin_workflows: Arc::new(NoopAdminWorkflowHooks),
            agent_tools: Arc::new(NoopAgentToolPolicy),
            desktop_policy: Arc::new(NoopDesktopPolicyProvider),
            database: Arc::new(NoopDatabaseProvider),
            media_storage: Arc::new(NoopMediaStorageResolver),
            edition: Arc::new(NoopEditionCapabilities),
        }
    }
}

impl Default for EnterpriseHooks {
    fn default() -> Self {
        Self::noop()
    }
}

impl fmt::Debug for EnterpriseHooks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnterpriseHooks")
            .field("edition", &self.edition.edition())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Default)]
pub struct NoopAuthProvider;

#[async_trait]
impl AuthProvider for NoopAuthProvider {
    async fn authenticate(&self, _request: &RequestEnvelope) -> HookResult<Principal> {
        Ok(Principal::local_anonymous())
    }
}

#[derive(Debug, Default)]
pub struct NoopPolicyEngine;

#[async_trait]
impl PolicyEngine for NoopPolicyEngine {
    async fn authorize(
        &self,
        _request: &AuthorizationRequest,
    ) -> HookResult<AuthorizationDecision> {
        Ok(AuthorizationDecision::allow())
    }
}

#[derive(Debug, Default)]
pub struct NoopAuditSink;

#[async_trait]
impl AuditSink for NoopAuditSink {
    async fn record(&self, _event: AuditEvent) -> HookResult<()> {
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct NoopDataGovernanceProvider;

#[async_trait]
impl DataGovernanceProvider for NoopDataGovernanceProvider {
    async fn evaluate(
        &self,
        _request: &DataGovernanceRequest,
    ) -> HookResult<DataGovernanceDecision> {
        Ok(DataGovernanceDecision::allow())
    }
}

#[derive(Debug, Default)]
pub struct NoopModelArtifactPolicy;

#[async_trait]
impl ModelArtifactPolicy for NoopModelArtifactPolicy {
    async fn evaluate(&self, _request: &ModelArtifactRequest) -> HookResult<ModelArtifactDecision> {
        Ok(ModelArtifactDecision::allow())
    }
}

#[derive(Debug, Default)]
pub struct NoopObservabilitySink;

#[async_trait]
impl ObservabilitySink for NoopObservabilitySink {
    async fn record(&self, _event: ObservabilityEvent) -> HookResult<()> {
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct NoopQuotaLimiter;

#[async_trait]
impl QuotaLimiter for NoopQuotaLimiter {
    async fn evaluate(&self, _request: &QuotaRequest) -> HookResult<QuotaDecision> {
        Ok(QuotaDecision::allow())
    }
}

#[derive(Debug, Default)]
pub struct NoopSecretProvider;

#[async_trait]
impl SecretProvider for NoopSecretProvider {
    async fn get_secret(&self, _request: &SecretRequest) -> HookResult<Option<SecretValue>> {
        Ok(None)
    }
}

#[derive(Debug, Default)]
pub struct NoopAdminWorkflowHooks;

#[async_trait]
impl AdminWorkflowHooks for NoopAdminWorkflowHooks {
    async fn review(&self, _request: &AdminWorkflowRequest) -> HookResult<AdminWorkflowDecision> {
        Ok(AdminWorkflowDecision::allow())
    }
}

#[derive(Debug, Default)]
pub struct NoopAgentToolPolicy;

#[async_trait]
impl AgentToolPolicy for NoopAgentToolPolicy {
    async fn authorize_tool(&self, _request: &AgentToolRequest) -> HookResult<AgentToolDecision> {
        Ok(AgentToolDecision::allow())
    }
}

#[derive(Debug, Default)]
pub struct NoopDesktopPolicyProvider;

#[async_trait]
impl DesktopPolicyProvider for NoopDesktopPolicyProvider {
    async fn desktop_policy(&self, _request: &DesktopPolicyRequest) -> HookResult<DesktopPolicy> {
        Ok(DesktopPolicy::community_default())
    }
}

#[derive(Debug, Default)]
pub struct NoopDatabaseProvider;

#[async_trait]
impl DatabaseProvider for NoopDatabaseProvider {
    async fn resolve_database(
        &self,
        _request: &DatabaseProviderRequest,
    ) -> HookResult<DatabaseProviderDecision> {
        Ok(DatabaseProviderDecision::UseDefault)
    }
}

#[derive(Debug, Default)]
pub struct NoopMediaStorageResolver;

#[async_trait]
impl MediaStorageResolver for NoopMediaStorageResolver {
    async fn resolve_media_storage(
        &self,
        _request: &MediaStorageProviderRequest,
    ) -> HookResult<MediaStorageProviderDecision> {
        Ok(MediaStorageProviderDecision::UseDefault)
    }
}

#[derive(Debug, Default)]
pub struct NoopEditionCapabilities;

impl EditionCapabilities for NoopEditionCapabilities {
    fn edition(&self) -> Edition {
        Edition::Community
    }

    fn capability_enabled(&self, _capability: &str) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> RequestEnvelope {
        RequestEnvelope {
            correlation_id: "request-1".to_string(),
            method: "GET".to_string(),
            path: "/v1/models".to_string(),
            headers: Vec::new(),
            remote_addr: None,
        }
    }

    #[tokio::test]
    async fn noop_hooks_authenticate_local_principal() {
        let hooks = EnterpriseHooks::noop();

        let principal = hooks
            .auth
            .authenticate(&request())
            .await
            .expect("noop auth should succeed");

        assert_eq!(principal.id, "local-anonymous");
        assert!(principal.roles.iter().any(|role| role == "local"));
    }

    #[tokio::test]
    async fn noop_policy_allows_requests() {
        let hooks = EnterpriseHooks::noop();
        let principal = Principal::local_anonymous();
        let decision = hooks
            .policy
            .authorize(&AuthorizationRequest {
                principal,
                action: EnterpriseAction::HttpRequest,
                resource: ResourceDescriptor::http_route("/v1/models"),
                request: Some(request()),
                metadata: HookMetadata::new(),
            })
            .await
            .expect("noop policy should succeed");

        assert!(decision.allowed);
    }

    #[test]
    fn an_inference_resource_names_its_model_and_tenant() {
        let resource = ResourceDescriptor::inference("Qwen3.5-4B", Some("acme".to_string()));
        assert_eq!(resource.kind, ResourceKind::InferenceRequest);
        assert_eq!(resource.id, None);
        assert_eq!(resource.model_id.as_deref(), Some("Qwen3.5-4B"));
        assert_eq!(resource.tenant_id.as_deref(), Some("acme"));
        assert!(resource.attributes.is_empty());
    }

    #[test]
    fn the_model_check_is_its_own_action_on_the_wire() {
        assert_eq!(
            serde_json::to_value(EnterpriseAction::InferenceModel).unwrap(),
            serde_json::json!("inference_model")
        );
        assert_ne!(
            EnterpriseAction::InferenceModel,
            EnterpriseAction::Inference
        );
        assert_eq!(model_check::ROUTE_CLASS, usage_keys::ROUTE_CLASS);
    }

    #[tokio::test]
    async fn noop_policy_allows_the_model_check() {
        let decision = EnterpriseHooks::noop()
            .policy
            .authorize(&AuthorizationRequest {
                principal: Principal::local_anonymous(),
                action: EnterpriseAction::InferenceModel,
                resource: ResourceDescriptor::inference("Qwen3.5-4B", None),
                request: None,
                metadata: HookMetadata::from([(
                    model_check::ROUTE_CLASS.to_string(),
                    usage_keys::route_class::CHAT.to_string(),
                )]),
            })
            .await
            .expect("noop policy should succeed");
        assert!(decision.allowed);
    }

    #[tokio::test]
    async fn noop_quota_allows_and_commits_nowhere() {
        let hooks = EnterpriseHooks::noop();
        let resource = ResourceDescriptor::inference("Qwen3.5-4B", None);
        let decision = hooks
            .quotas
            .evaluate(&QuotaRequest {
                principal: Some(Principal::local_anonymous()),
                action: EnterpriseAction::Inference,
                resource: resource.clone(),
                estimated_units: Some(16),
                metadata: HookMetadata::from([(
                    usage_keys::ROUTE_CLASS.to_string(),
                    usage_keys::route_class::CHAT.to_string(),
                )]),
            })
            .await
            .expect("noop quota should succeed");
        assert!(decision.allowed);
        hooks
            .quotas
            .commit(&QuotaUsage {
                principal: None,
                action: EnterpriseAction::Inference,
                resource,
                estimated_units: None,
                input_units: 1,
                output_units: 2,
                metadata: HookMetadata::new(),
            })
            .await
            .expect("noop commit should succeed");
    }

    #[tokio::test]
    async fn noop_quota_keeps_the_gateway_default_limits() {
        let principal = Principal {
            id: "key-1".to_string(),
            display_name: None,
            tenant_id: Some("acme".to_string()),
            roles: vec!["inference".to_string()],
            attributes: HookMetadata::new(),
        };
        let limits = EnterpriseHooks::noop()
            .quotas
            .tenant_limits(&TenantLimitsRequest {
                tenant_scope: TenantScope::for_principal(&principal),
                principal,
            })
            .await
            .expect("noop tenant limits should succeed");
        assert_eq!(limits, None);
    }

    #[test]
    fn tenant_limits_leave_unnamed_limits_at_their_defaults() {
        let limits: TenantLimits =
            serde_json::from_value(serde_json::json!({"max_concurrent": 2})).unwrap();
        assert_eq!(
            limits,
            TenantLimits {
                max_concurrent: Some(2),
                ..Default::default()
            }
        );
        assert_eq!(TenantLimits::default().requests_per_minute, None);
    }

    #[test]
    fn default_hooks_report_community_edition() {
        let hooks = EnterpriseHooks::default();

        assert_eq!(hooks.edition.edition(), Edition::Community);
        assert!(!hooks.edition.capability_enabled("enterprise.sso"));
        assert!(!hooks
            .edition
            .capability_enabled("enterprise.persistence.database"));
        assert!(!hooks
            .edition
            .capability_enabled("enterprise.persistence.storage"));
    }

    #[tokio::test]
    async fn noop_persistence_hooks_use_local_defaults() {
        let hooks = EnterpriseHooks::noop();

        let database = hooks
            .database
            .resolve_database(&DatabaseProviderRequest::server_runtime())
            .await
            .expect("noop database hook should succeed");
        assert!(matches!(database, DatabaseProviderDecision::UseDefault));

        let media_storage = hooks
            .media_storage
            .resolve_media_storage(&MediaStorageProviderRequest::server_media())
            .await
            .expect("noop media storage hook should succeed");
        assert!(matches!(
            media_storage,
            MediaStorageProviderDecision::UseDefault
        ));
    }
}
