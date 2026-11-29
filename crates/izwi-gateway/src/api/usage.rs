//! What inference used, reported to the enterprise quota hook
//! (`QuotaLimiter::commit`), and the quota question asked before it runs
//! (`QuotaLimiter::evaluate`).
//!
//! Every inference route commits its usage in exactly one place. An HTTP
//! route writes it to its request's [`UsageCell`], and the request
//! middleware commits the cell once, when the response body ends or is
//! dropped, and only when a route wrote to it: a refused or non-inference
//! request commits nothing. A socket, a job, a batch line or a task with no
//! response body commits with [`commit_usage`] (or a [`UsageReporter`]).
//!
//! A commit runs on its own task, gives up after
//! [`MAX_QUOTA_COMMIT_TIME`], and at most [`MAX_PENDING_QUOTA_COMMITS`] run
//! at once; past that a commit is dropped and counted in
//! `izwi_quota_commit_dropped_total`. A commit never delays or fails a
//! response.
//!
//! Before the quota question, the policy hook is asked whether the caller
//! may run the model at all: the model check, `InferenceModel`
//! ([`InferenceCheck::model_check`], [`authorize_model`]).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use izwi_hooks::usage_keys::{self, outcome, units_kind};
use izwi_hooks::{
    model_check, AuditCategory, AuditEvent, AuditOutcome, AuthorizationRequest, EnterpriseAction,
    EnterpriseHooks, HookError, HookMetadata, Principal, QuotaLimiter, QuotaRequest, QuotaUsage,
    ResourceDescriptor, ResourceKind,
};
use tokio::sync::Semaphore;
use tracing::warn;

use super::{RequestCells, RequestContext};
use crate::error::ApiError;

/// How long a usage commit may take before it is abandoned.
pub const MAX_QUOTA_COMMIT_TIME: Duration = Duration::from_secs(2);
/// How long the quota hook may take to answer `evaluate`.
pub const MAX_QUOTA_EVALUATE_TIME: Duration = Duration::from_secs(2);
/// How long the policy hook may take to answer the model check.
pub const MAX_MODEL_CHECK_TIME: Duration = Duration::from_secs(2);
/// The OpenAI error code of a model check the policy hook could not
/// answer (it failed, or took longer than [`MAX_MODEL_CHECK_TIME`]): a
/// `503`.
pub const POLICY_UNAVAILABLE_CODE: &str = "policy_unavailable";
/// Usage commits running at once; more are dropped and counted.
pub const MAX_PENDING_QUOTA_COMMITS: usize = 1024;
/// The Prometheus counter of dropped commits. It has no labels.
pub const QUOTA_COMMIT_DROPPED_METRIC: &str = "izwi_quota_commit_dropped_total";

static PENDING_COMMITS: Semaphore = Semaphore::const_new(MAX_PENDING_QUOTA_COMMITS);
static DROPPED_COMMITS: AtomicU64 = AtomicU64::new(0);

/// Usage commits dropped because [`MAX_PENDING_QUOTA_COMMITS`] were running.
pub fn dropped_quota_commits() -> u64 {
    DROPPED_COMMITS.load(Ordering::Relaxed)
}

/// Append the dropped-commit counter to a Prometheus exposition.
pub fn render_quota_commit_metrics(out: &mut String) {
    let _ = writeln!(
        out,
        "# HELP {QUOTA_COMMIT_DROPPED_METRIC} Quota usage commits dropped because too many were pending."
    );
    let _ = writeln!(out, "# TYPE {QUOTA_COMMIT_DROPPED_METRIC} counter");
    let _ = writeln!(
        out,
        "{QUOTA_COMMIT_DROPPED_METRIC} {}",
        dropped_quota_commits()
    );
}

/// How an inference ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UsageOutcome {
    #[default]
    Completed,
    Failed,
    Cancelled,
}

impl UsageOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => outcome::COMPLETED,
            Self::Failed => outcome::FAILED,
            Self::Cancelled => outcome::CANCELLED,
        }
    }
}

/// What one inference used, as the quota hook is told it.
#[derive(Clone, Debug, PartialEq)]
pub struct InferenceUsage {
    /// One of `izwi_hooks::usage_keys::route_class`.
    pub route_class: &'static str,
    /// The canonical model id.
    pub model: String,
    pub input_units: u64,
    pub output_units: u64,
    /// Whether the units are tokens (`units_kind=tokens`) or there are none
    /// (`units_kind=none`).
    pub tokens: bool,
    /// The estimate the request was evaluated with, when it had one.
    pub estimated_units: Option<u64>,
    pub audio_input_seconds: Option<f64>,
    pub audio_output_seconds: Option<f64>,
    pub characters: Option<u64>,
    /// How long a realtime session was open (session-end commits).
    pub duration: Option<Duration>,
    pub outcome: UsageOutcome,
}

impl InferenceUsage {
    /// Token usage: `input` prompt tokens, `output` generated tokens.
    pub fn tokens(
        route_class: &'static str,
        model: impl Into<String>,
        input: u64,
        output: u64,
    ) -> Self {
        Self {
            route_class,
            model: model.into(),
            input_units: input,
            output_units: output,
            tokens: true,
            estimated_units: None,
            audio_input_seconds: None,
            audio_output_seconds: None,
            characters: None,
            duration: None,
            outcome: UsageOutcome::Completed,
        }
    }

    /// Usage with no token counts (`units_kind=none`): what it used is in
    /// its audio seconds.
    pub fn untokenized(route_class: &'static str, model: impl Into<String>) -> Self {
        Self {
            tokens: false,
            ..Self::tokens(route_class, model, 0, 0)
        }
    }

    pub fn with_audio_input(mut self, seconds: f64) -> Self {
        self.audio_input_seconds = finite_seconds(seconds);
        self
    }

    pub fn with_audio_output(mut self, seconds: f64) -> Self {
        self.audio_output_seconds = finite_seconds(seconds);
        self
    }

    /// The Unicode scalar values of `text`, spoken by text-to-speech.
    pub fn with_characters_of(mut self, text: &str) -> Self {
        self.characters = Some(text.chars().count() as u64);
        self
    }

    pub fn with_estimate(mut self, estimated_units: Option<u64>) -> Self {
        self.estimated_units = estimated_units;
        self
    }

    pub fn with_duration(mut self, duration: Duration) -> Self {
        self.duration = Some(duration);
        self
    }

    pub fn with_outcome(mut self, outcome: UsageOutcome) -> Self {
        self.outcome = outcome;
        self
    }

    /// Add `other`'s units, audio and characters to this usage (the items
    /// of one speech batch).
    pub fn absorb(&mut self, other: &InferenceUsage) {
        self.input_units = self.input_units.saturating_add(other.input_units);
        self.output_units = self.output_units.saturating_add(other.output_units);
        self.audio_input_seconds = sum_seconds(self.audio_input_seconds, other.audio_input_seconds);
        self.audio_output_seconds =
            sum_seconds(self.audio_output_seconds, other.audio_output_seconds);
        self.characters = match (self.characters, other.characters) {
            (None, None) => None,
            (left, right) => Some(left.unwrap_or(0).saturating_add(right.unwrap_or(0))),
        };
    }

    /// The usage keys this usage sets, besides `correlation_id`.
    pub fn write_metadata(&self, metadata: &mut HookMetadata) {
        metadata.insert(usage_keys::MODEL.to_string(), self.model.clone());
        metadata.insert(
            usage_keys::ROUTE_CLASS.to_string(),
            self.route_class.to_string(),
        );
        metadata.insert(
            usage_keys::OUTCOME.to_string(),
            self.outcome.as_str().to_string(),
        );
        metadata.insert(
            usage_keys::UNITS_KIND.to_string(),
            if self.tokens {
                units_kind::TOKENS
            } else {
                units_kind::NONE
            }
            .to_string(),
        );
        if let Some(seconds) = self.audio_input_seconds {
            metadata.insert(
                usage_keys::AUDIO_INPUT_SECONDS.to_string(),
                format_seconds(seconds),
            );
        }
        if let Some(seconds) = self.audio_output_seconds {
            metadata.insert(
                usage_keys::AUDIO_OUTPUT_SECONDS.to_string(),
                format_seconds(seconds),
            );
        }
        if let Some(characters) = self.characters {
            metadata.insert(usage_keys::CHARACTERS.to_string(), characters.to_string());
        }
        if let Some(duration) = self.duration {
            metadata.insert(
                usage_keys::DURATION_MS.to_string(),
                duration.as_millis().to_string(),
            );
        }
    }

    /// The commit this usage makes for `principal`.
    pub fn quota_usage(&self, principal: Principal, correlation_id: &str) -> QuotaUsage {
        let mut metadata = HookMetadata::from([(
            usage_keys::CORRELATION_ID.to_string(),
            correlation_id.to_string(),
        )]);
        self.write_metadata(&mut metadata);
        QuotaUsage {
            resource: ResourceDescriptor::inference(&self.model, principal.tenant_id.clone()),
            principal: Some(principal),
            action: EnterpriseAction::Inference,
            estimated_units: self.estimated_units,
            input_units: self.input_units,
            output_units: self.output_units,
            metadata,
        }
    }
}

fn finite_seconds(seconds: f64) -> Option<f64> {
    (seconds.is_finite() && seconds >= 0.0).then_some(seconds)
}

fn sum_seconds(left: Option<f64>, right: Option<f64>) -> Option<f64> {
    match (left, right) {
        (None, None) => None,
        (left, right) => Some(left.unwrap_or(0.0) + right.unwrap_or(0.0)),
    }
}

fn format_seconds(seconds: f64) -> String {
    format!("{seconds:.3}")
}

/// Where an HTTP route writes what its inference used, for the request
/// middleware to commit once the response body ends. Clones share one
/// cell; a later write replaces an earlier one.
#[derive(Clone)]
pub struct UsageCell(Arc<RequestCells>);

impl std::fmt::Debug for UsageCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UsageCell")
    }
}

impl UsageCell {
    pub(super) fn of(cells: Arc<RequestCells>) -> Self {
        Self(cells)
    }

    /// A cell of no request, which nothing commits: the caller reads it
    /// back with [`Self::take`] (a batch item, a batch line).
    pub fn detached() -> Self {
        Self(Arc::default())
    }

    pub fn record(&self, usage: InferenceUsage) {
        *self.0.usage.lock().unwrap_or_else(|e| e.into_inner()) = Some(usage);
    }

    pub fn take(&self) -> Option<InferenceUsage> {
        self.0
            .usage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

/// Commits usage for one principal from outside a request's response: a
/// socket, a spawned task, a job.
#[derive(Clone)]
pub struct UsageReporter {
    quotas: Arc<dyn QuotaLimiter>,
    principal: Principal,
    correlation_id: String,
    /// The route template of the request the work came from, when one did.
    route: Option<String>,
}

impl std::fmt::Debug for UsageReporter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UsageReporter")
            .field("principal", &self.principal.id)
            .field("correlation_id", &self.correlation_id)
            .finish_non_exhaustive()
    }
}

impl UsageReporter {
    pub fn new(
        hooks: &EnterpriseHooks,
        principal: Principal,
        correlation_id: impl Into<String>,
    ) -> Self {
        Self {
            quotas: Arc::clone(&hooks.quotas),
            principal,
            correlation_id: correlation_id.into(),
            route: None,
        }
    }

    pub fn principal(&self) -> &Principal {
        &self.principal
    }

    /// The route template of the request the work came from.
    pub fn route(&self) -> Option<&str> {
        self.route.as_deref()
    }

    pub fn correlation_id(&self) -> &str {
        &self.correlation_id
    }

    pub fn quotas(&self) -> &Arc<dyn QuotaLimiter> {
        &self.quotas
    }

    pub fn commit(&self, usage: &InferenceUsage) {
        commit_usage(
            &self.quotas,
            self.principal.clone(),
            &self.correlation_id,
            usage,
        );
    }
}

impl RequestContext {
    /// This request's usage cell, committed when its response body ends.
    pub fn usage(&self) -> UsageCell {
        UsageCell::of(Arc::clone(&self.stream_outcome.0))
    }

    /// A reporter that commits for this request's caller and correlation
    /// id, for work that outlives the response (a socket, a spawned task).
    pub fn usage_reporter(&self, hooks: &EnterpriseHooks) -> UsageReporter {
        let mut reporter =
            UsageReporter::new(hooks, self.principal.clone(), self.correlation_id.clone());
        reporter.route = self.route().map(str::to_string);
        reporter
    }
}

/// Commit `usage` for `principal`, detached: see the module docs.
pub fn commit_usage(
    quotas: &Arc<dyn QuotaLimiter>,
    principal: Principal,
    correlation_id: &str,
    usage: &InferenceUsage,
) {
    commit_quota_usage(
        Arc::clone(quotas),
        usage.quota_usage(principal, correlation_id),
    );
}

/// Commit a prepared `QuotaUsage`, detached: see the module docs.
pub fn commit_quota_usage(quotas: Arc<dyn QuotaLimiter>, usage: QuotaUsage) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        warn!("No runtime to commit quota usage on");
        return;
    };
    let Ok(permit) = PENDING_COMMITS.try_acquire() else {
        DROPPED_COMMITS.fetch_add(1, Ordering::Relaxed);
        warn!("Too many quota usage commits are pending; dropped one");
        return;
    };
    runtime.spawn(async move {
        let _permit = permit;
        match tokio::time::timeout(MAX_QUOTA_COMMIT_TIME, quotas.commit(&usage)).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => warn!(error = %err, "Enterprise quota usage commit failed"),
            Err(_) => warn!("Enterprise quota usage commit timed out"),
        }
    });
}

/// What an inference is about to use, asked of `QuotaLimiter::evaluate`
/// before it is admitted.
#[derive(Clone, Debug, PartialEq)]
pub struct InferenceCheck {
    /// One of `izwi_hooks::usage_keys::route_class`.
    pub route_class: &'static str,
    /// The canonical model id; `None` when the request names no single
    /// model yet (a batch, whose lines are read later).
    pub model: Option<String>,
    /// Chat: the output token budget. Speech: the characters to speak.
    /// Speech-to-text: whole seconds of audio, when known.
    pub estimated_units: Option<u64>,
    pub tokens: bool,
    pub characters: Option<u64>,
    pub audio_input_seconds: Option<f64>,
    /// Speech: how the request names the voice it speaks with, one of
    /// `izwi_hooks::model_check::voice_kind`. The model check carries it;
    /// the quota request does not.
    pub voice_kind: Option<&'static str>,
    /// Speech: the voice's id (a saved voice's id, a speaker's name).
    pub voice_id: Option<String>,
}

impl InferenceCheck {
    /// A token-metered request with an output budget of `max_tokens`.
    pub fn tokens(
        route_class: &'static str,
        model: impl Into<String>,
        max_tokens: Option<u64>,
    ) -> Self {
        Self {
            route_class,
            model: Some(model.into()),
            estimated_units: max_tokens,
            tokens: true,
            characters: None,
            audio_input_seconds: None,
            voice_kind: None,
            voice_id: None,
        }
    }

    /// Text-to-speech of `text`.
    pub fn speech(route_class: &'static str, model: impl Into<String>, text: &str) -> Self {
        let characters = text.chars().count() as u64;
        Self {
            route_class,
            model: Some(model.into()),
            estimated_units: Some(characters),
            tokens: true,
            characters: Some(characters),
            audio_input_seconds: None,
            voice_kind: None,
            voice_id: None,
        }
    }

    /// Audio in, with no token counts; `audio_seconds` when known.
    pub fn audio(
        route_class: &'static str,
        model: impl Into<String>,
        audio_seconds: Option<f64>,
    ) -> Self {
        let audio_seconds = audio_seconds.and_then(finite_seconds);
        Self {
            route_class,
            model: Some(model.into()),
            estimated_units: audio_seconds.map(|seconds| seconds.ceil() as u64),
            tokens: false,
            characters: None,
            audio_input_seconds: audio_seconds,
            voice_kind: None,
            voice_id: None,
        }
    }

    /// Work that names no single model yet.
    pub fn unspecified(route_class: &'static str) -> Self {
        Self {
            route_class,
            model: None,
            estimated_units: None,
            tokens: false,
            characters: None,
            audio_input_seconds: None,
            voice_kind: None,
            voice_id: None,
        }
    }

    /// Speech spoken with a voice of `kind`
    /// (`izwi_hooks::model_check::voice_kind`) and, when it has one, `id`.
    pub fn with_voice(mut self, kind: &'static str, id: Option<String>) -> Self {
        self.voice_kind = Some(kind);
        self.voice_id = id.filter(|id| !id.trim().is_empty());
        self
    }

    /// The model check (`InferenceModel`) of this inference for
    /// `principal`: the resource `ResourceDescriptor::inference(model,
    /// tenant)` and the `izwi_hooks::model_check` metadata, with `route`
    /// when the inference came in on one. `None` when no single model is
    /// known yet (a `/v1/batches` batch, whose lines are checked as they
    /// run).
    pub fn model_check(&self, principal: &Principal, route: Option<&str>) -> Option<ModelCheck> {
        let model = self
            .model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())?;
        let mut metadata = HookMetadata::from([(
            model_check::ROUTE_CLASS.to_string(),
            self.route_class.to_string(),
        )]);
        if let Some(route) = route {
            metadata.insert(model_check::ROUTE.to_string(), route.to_string());
        }
        if let Some(kind) = self.voice_kind {
            metadata.insert(model_check::VOICE_KIND.to_string(), kind.to_string());
        }
        if let Some(id) = &self.voice_id {
            metadata.insert(model_check::VOICE_ID.to_string(), id.clone());
        }
        Some(ModelCheck {
            resource: ResourceDescriptor::inference(model, principal.tenant_id.clone()),
            metadata,
        })
    }

    /// The `evaluate` request for `principal`.
    pub fn quota_request(&self, principal: &Principal, correlation_id: &str) -> QuotaRequest {
        let mut metadata = HookMetadata::from([
            (
                usage_keys::CORRELATION_ID.to_string(),
                correlation_id.to_string(),
            ),
            (
                usage_keys::ROUTE_CLASS.to_string(),
                self.route_class.to_string(),
            ),
            (
                usage_keys::UNITS_KIND.to_string(),
                if self.tokens {
                    units_kind::TOKENS
                } else {
                    units_kind::NONE
                }
                .to_string(),
            ),
        ]);
        if let Some(model) = &self.model {
            metadata.insert(usage_keys::MODEL.to_string(), model.clone());
        }
        if let Some(characters) = self.characters {
            metadata.insert(usage_keys::CHARACTERS.to_string(), characters.to_string());
        }
        if let Some(seconds) = self.audio_input_seconds {
            metadata.insert(
                usage_keys::AUDIO_INPUT_SECONDS.to_string(),
                format_seconds(seconds),
            );
        }
        let resource = match &self.model {
            Some(model) => ResourceDescriptor::inference(model, principal.tenant_id.clone()),
            None => ResourceDescriptor {
                kind: ResourceKind::InferenceRequest,
                id: None,
                model_id: None,
                tenant_id: principal.tenant_id.clone(),
                attributes: HookMetadata::new(),
            },
        };
        QuotaRequest {
            principal: Some(principal.clone()),
            action: EnterpriseAction::Inference,
            resource,
            estimated_units: self.estimated_units,
            metadata,
        }
    }
}

/// What the policy hook is asked about an inference's model, with action
/// `InferenceModel`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelCheck {
    pub resource: ResourceDescriptor,
    pub metadata: HookMetadata,
}

/// Ask the policy hook whether `principal` may run `check`'s model
/// (`InferenceModel`, at most [`MAX_MODEL_CHECK_TIME`]), as the gateway
/// does before it admits a chat completion. A refusal is audited
/// (`Inference`, `Denied`, with its `reason`) and is `403` with the hook's
/// reason; a hook that fails or does not answer in time is `503`
/// ([`POLICY_UNAVAILABLE_CODE`]). A check that names no model passes.
///
/// The server asks the same question through its typed-action helper.
pub async fn authorize_model(
    hooks: &EnterpriseHooks,
    principal: &Principal,
    correlation_id: &str,
    check: &InferenceCheck,
    route: Option<&str>,
) -> Result<(), ApiError> {
    let Some(ModelCheck { resource, metadata }) = check.model_check(principal, route) else {
        return Ok(());
    };
    let request = AuthorizationRequest {
        principal: principal.clone(),
        action: EnterpriseAction::InferenceModel,
        resource,
        request: None,
        metadata,
    };
    let reason =
        match tokio::time::timeout(MAX_MODEL_CHECK_TIME, hooks.policy.authorize(&request)).await {
            Ok(Ok(decision)) if decision.allowed => return Ok(()),
            Ok(Ok(decision)) => decision.reason,
            Ok(Err(HookError::Denied(reason))) => Some(reason),
            Ok(Err(err)) => {
                warn!(error = %err, "Enterprise model check failed");
                return Err(policy_unavailable());
            }
            Err(_) => {
                warn!("Enterprise model check timed out");
                return Err(policy_unavailable());
            }
        };
    let reason = reason.unwrap_or_else(|| "This model is not allowed for this caller".to_string());
    let mut metadata = request.metadata;
    metadata.insert("reason".to_string(), reason.clone());
    record_detached_audit(
        hooks,
        AuditEvent {
            category: AuditCategory::Inference,
            action: EnterpriseAction::InferenceModel,
            outcome: AuditOutcome::Denied,
            principal: Some(request.principal),
            resource: Some(request.resource),
            correlation_id: Some(correlation_id.to_string()),
            metadata,
        },
    );
    Err(ApiError::forbidden(reason))
}

/// The `503` of a model check the policy hook could not answer.
pub fn policy_unavailable() -> ApiError {
    let mut error =
        ApiError::service_unavailable("The authorization service is unavailable; retry shortly");
    error.detail = Some(crate::error::ApiErrorDetail {
        param: None,
        code: Some(POLICY_UNAVAILABLE_CODE),
    });
    error
}

/// Record `event` on a task of its own: an audit sink never delays a
/// response.
fn record_detached_audit(hooks: &EnterpriseHooks, event: AuditEvent) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        warn!("No runtime to record an audit event on");
        return;
    };
    let audit = Arc::clone(&hooks.audit);
    runtime.spawn(async move {
        if let Err(err) = audit.record(event).await {
            warn!(error = %err, "Enterprise audit hook failed for a model check");
        }
    });
}

/// Why the quota hook did not let an inference run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuotaRefusal {
    /// The hook refused it, with its reason when it gave one.
    Denied(Option<String>),
    /// The hook failed or did not answer within its time.
    Unavailable,
}

/// Ask the quota hook whether `request` may run, waiting at most `budget`.
pub async fn evaluate_quota(
    quotas: &dyn QuotaLimiter,
    request: &QuotaRequest,
    budget: Duration,
) -> Result<(), QuotaRefusal> {
    match tokio::time::timeout(budget, quotas.evaluate(request)).await {
        Ok(Ok(decision)) if decision.allowed => Ok(()),
        Ok(Ok(decision)) => Err(QuotaRefusal::Denied(decision.reason)),
        Ok(Err(err)) => {
            warn!(error = %err, "Enterprise quota hook failed");
            Err(QuotaRefusal::Unavailable)
        }
        Err(_) => {
            warn!("Enterprise quota hook timed out");
            Err(QuotaRefusal::Unavailable)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_describes_itself_with_the_usage_keys() {
        let usage = InferenceUsage::untokenized(usage_keys::route_class::TRANSCRIPTION, "whisper")
            .with_audio_input(12.3456)
            .with_outcome(UsageOutcome::Cancelled);
        let mut principal = Principal::local_anonymous();
        principal.tenant_id = Some("acme".into());
        let commit = usage.quota_usage(principal, "req-1");
        assert_eq!(commit.resource.kind, ResourceKind::InferenceRequest);
        assert_eq!(commit.resource.model_id.as_deref(), Some("whisper"));
        assert_eq!(commit.resource.tenant_id.as_deref(), Some("acme"));
        assert_eq!(commit.action, EnterpriseAction::Inference);
        assert_eq!((commit.input_units, commit.output_units), (0, 0));
        let expected = HookMetadata::from(
            [
                ("correlation_id", "req-1"),
                ("model", "whisper"),
                ("route_class", "transcription"),
                ("outcome", "cancelled"),
                ("units_kind", "none"),
                ("audio_input_seconds", "12.346"),
            ]
            .map(|(key, value)| (key.to_string(), value.to_string())),
        );
        assert_eq!(commit.metadata, expected);
    }

    #[test]
    fn a_batch_sums_its_items() {
        let mut total = InferenceUsage::tokens(usage_keys::route_class::SPEECH_BATCH, "tts", 0, 0);
        total.absorb(
            &InferenceUsage::tokens("speech", "tts", 0, 10)
                .with_characters_of("héllo")
                .with_audio_output(1.5),
        );
        total.absorb(
            &InferenceUsage::tokens("speech", "tts", 0, 5)
                .with_characters_of("hi")
                .with_audio_output(0.25),
        );
        assert_eq!(total.output_units, 15);
        assert_eq!(total.characters, Some(7));
        assert_eq!(total.audio_output_seconds, Some(1.75));
        assert_eq!(total.route_class, "speech_batch");
    }

    #[test]
    fn a_check_names_its_estimate() {
        let request = InferenceCheck::speech("speech", "tts", "héllo")
            .quota_request(&Principal::local_anonymous(), "req-2");
        assert_eq!(request.estimated_units, Some(5));
        assert_eq!(request.metadata["characters"], "5");
        assert_eq!(request.metadata["route_class"], "speech");
        assert_eq!(request.metadata["model"], "tts");
        assert_eq!(request.resource.model_id.as_deref(), Some("tts"));

        let request = InferenceCheck::audio("transcription", "asr", Some(2.2))
            .quota_request(&Principal::local_anonymous(), "req-3");
        assert_eq!(request.estimated_units, Some(3));
        assert_eq!(request.metadata["audio_input_seconds"], "2.200");
        assert_eq!(request.metadata["units_kind"], "none");

        let request = InferenceCheck::unspecified("batch_line")
            .quota_request(&Principal::local_anonymous(), "req-4");
        assert_eq!(request.resource.model_id, None);
        assert!(!request.metadata.contains_key("model"));
    }

    #[test]
    fn the_model_check_names_the_model_tenant_route_and_voice() {
        let mut principal = Principal::local_anonymous();
        principal.tenant_id = Some("acme".into());
        let check = InferenceCheck::speech("speech", "Kokoro-82M", "hello")
            .with_voice(model_check::voice_kind::SAVED, Some("voice-1".into()))
            .model_check(&principal, Some("/v1/audio/speech"))
            .expect("a model check");
        assert_eq!(
            check.resource,
            ResourceDescriptor::inference("Kokoro-82M", Some("acme".into()))
        );
        let expected = HookMetadata::from(
            [
                ("route_class", "speech"),
                ("route", "/v1/audio/speech"),
                ("voice_kind", "saved"),
                ("voice_id", "voice-1"),
            ]
            .map(|(key, value)| (key.to_string(), value.to_string())),
        );
        assert_eq!(check.metadata, expected);
        // The voice is the model check's alone.
        let quota = InferenceCheck::speech("speech", "Kokoro-82M", "hello")
            .with_voice(model_check::voice_kind::SAVED, Some("voice-1".into()))
            .quota_request(&principal, "req-5");
        assert!(!quota.metadata.contains_key("voice_kind"));

        let chat = InferenceCheck::tokens("chat", "Qwen3.5-4B", Some(8))
            .model_check(&principal, None)
            .expect("a model check");
        assert_eq!(
            chat.metadata,
            HookMetadata::from([("route_class".to_string(), "chat".to_string())])
        );
        // A voice with no id carries its kind alone.
        let designed = InferenceCheck::speech("speech", "Kokoro-82M", "hello")
            .with_voice(model_check::voice_kind::DESIGNED, Some(" ".into()))
            .model_check(&principal, None)
            .expect("a model check");
        assert!(!designed.metadata.contains_key("voice_id"));
    }

    #[test]
    fn work_that_names_no_model_has_no_model_check() {
        let principal = Principal::local_anonymous();
        assert_eq!(
            InferenceCheck::unspecified("batch_line").model_check(&principal, None),
            None
        );
        assert_eq!(
            InferenceCheck::speech("studio_render", "", "text").model_check(&principal, None),
            None
        );
    }

    #[tokio::test]
    async fn the_no_op_policy_allows_every_model() {
        let hooks = EnterpriseHooks::noop();
        authorize_model(
            &hooks,
            &Principal::local_anonymous(),
            "req-6",
            &InferenceCheck::tokens("chat", "Qwen3.5-4B", None),
            None,
        )
        .await
        .expect("allowed");
    }

    #[test]
    fn a_detached_cell_hands_back_what_was_written() {
        let cell = UsageCell::detached();
        assert!(cell.take().is_none());
        cell.record(InferenceUsage::tokens("chat", "m", 1, 2));
        assert_eq!(cell.clone().take().map(|usage| usage.output_units), Some(2));
        assert!(cell.take().is_none());
    }
}
