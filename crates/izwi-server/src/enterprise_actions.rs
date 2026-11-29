//! Typed enterprise actions: the one place the server asks its hooks
//! whether something more specific than "this HTTP request" may happen, and
//! records that it did.
//!
//! [`authorize_action`] asks the policy hook about an [`EnterpriseAction`]
//! on a resource, then the hook that owns that kind of resource (the model
//! artifact policy for model actions, data governance for record actions),
//! and audits a refusal. What it returns records how the action ended. The
//! community build's no-op hooks allow everything and record nothing.
//!
//! Who is acting comes from the request ([`Actor`]); work with no request
//! behind it (a batch line, a preload, a load an evicted model needs) acts
//! as the background principal.

use std::fmt::Display;
use std::future::Future;
use std::sync::Weak;

use axum::extract::{MatchedPath, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use izwi_core::{ModelVariant, RuntimeService};
use izwi_hooks::{
    AuditCategory, AuditEvent, AuditOutcome, AuthorizationRequest, DataGovernanceAction,
    DataGovernanceRequest, EnterpriseAction, EnterpriseHooks, HookError, HookMetadata,
    ModelArtifactDecision, ModelArtifactOperation, ModelArtifactRequest, Principal,
    ResourceDescriptor,
};
use tracing::warn;

use crate::api::request_context::usage::MAX_MODEL_CHECK_TIME;
use crate::api::request_context::{policy_unavailable, InferenceCheck, ModelCheck, RequestContext};
use crate::error::ApiError;
use crate::state::AppState;

tokio::task_local! {
    /// Who the current task works for.
    static ACTOR: Actor;
}

pub(crate) use izwi_gateway::api::request_context::BACKGROUND_PRINCIPAL;

/// Who an action is taken for.
#[derive(Clone, Debug)]
pub(crate) struct Actor {
    pub(crate) principal: Principal,
    pub(crate) correlation_id: Option<String>,
}

impl Actor {
    /// The caller of a request.
    pub(crate) fn of(ctx: &RequestContext) -> Self {
        Self {
            principal: ctx.principal.clone(),
            correlation_id: Some(ctx.correlation_id.clone()),
        }
    }

    /// Work no request is waiting on. A policy sees a principal with the
    /// single role `background` and no tenant, and decides what it may do.
    pub(crate) fn background() -> Self {
        Self {
            principal: izwi_gateway::api::request_context::background_principal(),
            correlation_id: None,
        }
    }

    /// The caller of the request this task serves, or the background
    /// principal when it serves none.
    pub(crate) fn current() -> Self {
        ACTOR
            .try_with(Clone::clone)
            .unwrap_or_else(|_| Self::background())
    }

    /// Run `work` for this actor: [`Actor::current`] inside it is `self`.
    /// A task `work` spawns does not inherit it.
    pub(crate) async fn scope<F: Future>(self, work: F) -> F::Output {
        ACTOR.scope(self, work).await
    }

    fn is_background(&self) -> bool {
        self.principal.id == BACKGROUND_PRINCIPAL
    }
}

/// An action the hooks allowed. Record how it ended with
/// [`succeeded`](Self::succeeded), [`failed`](Self::failed) or
/// [`finish`](Self::finish); one dropped without that is recorded as a
/// failure (`abandoned`: the caller stopped waiting).
pub(crate) struct AuthorizedAction {
    hooks: EnterpriseHooks,
    actor: Actor,
    action: EnterpriseAction,
    resource: ResourceDescriptor,
    metadata: HookMetadata,
    /// The model artifact policy's answer, for a model action.
    pub(crate) model: Option<ModelArtifactDecision>,
    recorded: bool,
}

impl AuthorizedAction {
    /// The resource's id, once the action has created it.
    pub(crate) fn set_resource_id(&mut self, id: impl Into<String>) {
        self.resource.id = Some(id.into());
    }

    pub(crate) fn succeeded(mut self) {
        self.record(AuditOutcome::Success, None);
    }

    pub(crate) fn failed(mut self, reason: impl Display) {
        self.record(AuditOutcome::Failure, Some(reason.to_string()));
    }

    /// Record nothing more: the action's outcome is its request's, audited
    /// when the request ends (the model check).
    pub(crate) fn unaudited(mut self) {
        self.recorded = true;
    }

    /// Record `result`'s outcome.
    pub(crate) fn finish<T, E: Display>(self, result: &Result<T, E>) {
        match result {
            Ok(_) => self.succeeded(),
            Err(error) => self.failed(error),
        }
    }

    fn record(&mut self, outcome: AuditOutcome, reason: Option<String>) {
        self.recorded = true;
        let mut metadata = std::mem::take(&mut self.metadata);
        if let Some(reason) = reason {
            metadata.insert("reason".to_string(), reason);
        }
        record_audit(
            &self.hooks,
            AuditEvent {
                category: audit_category(&self.action),
                action: self.action.clone(),
                outcome,
                principal: Some(self.actor.principal.clone()),
                resource: Some(self.resource.clone()),
                correlation_id: self.actor.correlation_id.clone(),
                metadata,
            },
        );
    }
}

impl Drop for AuthorizedAction {
    fn drop(&mut self) {
        if !self.recorded {
            self.record(AuditOutcome::Failure, Some("abandoned".to_string()));
        }
    }
}

/// Ask the hooks whether `actor` may take `action` on `resource`.
///
/// The policy hook is asked first. A model action then goes to the model
/// artifact policy (`resource.model_id` names the model, `metadata["source"]`
/// where its files come from) and a record action to data governance. A
/// refusal from either is audited as `Denied` and answered `403`; a hook
/// that fails answers `503` (`400` for a request it calls malformed), and
/// the action does not happen.
pub(crate) async fn authorize_action(
    hooks: &EnterpriseHooks,
    actor: &Actor,
    action: EnterpriseAction,
    resource: ResourceDescriptor,
    mut metadata: HookMetadata,
) -> Result<AuthorizedAction, ApiError> {
    if actor.is_background() {
        metadata.insert("trigger".to_string(), "background".to_string());
    }
    let denied = |reason: Option<String>, fallback: &str| {
        let reason = reason.unwrap_or_else(|| fallback.to_string());
        let mut metadata = metadata.clone();
        metadata.insert("reason".to_string(), reason.clone());
        record_audit(
            hooks,
            AuditEvent {
                category: audit_category(&action),
                action: action.clone(),
                outcome: AuditOutcome::Denied,
                principal: Some(actor.principal.clone()),
                resource: Some(resource.clone()),
                correlation_id: actor.correlation_id.clone(),
                metadata,
            },
        );
        ApiError::forbidden(reason)
    };

    // A hook may refuse with an error (`HookError::Denied`) rather than a
    // decision: that is a refusal too, audited the same way.
    let decision = match hooks
        .policy
        .authorize(&AuthorizationRequest {
            principal: actor.principal.clone(),
            action: action.clone(),
            resource: resource.clone(),
            request: None,
            metadata: metadata.clone(),
        })
        .await
    {
        Ok(decision) => decision,
        Err(HookError::Denied(reason)) => {
            return Err(denied(Some(reason), "denied by enterprise policy"))
        }
        Err(error) => return Err(hook_failure("policy", error)),
    };
    if !decision.allowed {
        return Err(denied(decision.reason, "denied by enterprise policy"));
    }

    let mut model = None;
    if let Some(operation) = model_operation(&action) {
        let decision = hooks
            .model_artifacts
            .evaluate(&ModelArtifactRequest {
                principal: Some(actor.principal.clone()),
                operation,
                model_id: resource.model_id.clone().unwrap_or_default(),
                source: metadata.get("source").cloned(),
                expected_sha256: None,
                metadata: metadata.clone(),
            })
            .await;
        let decision = match decision {
            Ok(decision) => decision,
            Err(HookError::Denied(reason)) => {
                return Err(denied(Some(reason), "denied by the model policy"))
            }
            Err(error) => return Err(hook_failure("model artifact", error)),
        };
        if !decision.allowed {
            return Err(denied(decision.reason, "denied by the model policy"));
        }
        model = Some(decision);
    } else if let Some(governed) = data_governance_action(&action) {
        let decision = hooks
            .data_governance
            .evaluate(&DataGovernanceRequest {
                principal: Some(actor.principal.clone()),
                action: governed,
                resource: resource.clone(),
                metadata: metadata.clone(),
            })
            .await;
        let decision = match decision {
            Ok(decision) => decision,
            Err(HookError::Denied(reason)) => {
                return Err(denied(Some(reason), "denied by data governance"))
            }
            Err(error) => return Err(hook_failure("data governance", error)),
        };
        if !decision.allowed {
            return Err(denied(decision.reason, "denied by data governance"));
        }
    }

    Ok(AuthorizedAction {
        hooks: hooks.clone(),
        actor: actor.clone(),
        action,
        resource,
        metadata,
        model,
        recorded: false,
    })
}

fn audit_category(action: &EnterpriseAction) -> AuditCategory {
    match action {
        EnterpriseAction::ModelDownload
        | EnterpriseAction::ModelLoad
        | EnterpriseAction::ModelUnload
        | EnterpriseAction::ModelDelete => AuditCategory::Model,
        EnterpriseAction::DataRead
        | EnterpriseAction::DataWrite
        | EnterpriseAction::DataDelete
        | EnterpriseAction::DataExport
        | EnterpriseAction::VoiceClone => AuditCategory::Data,
        EnterpriseAction::Inference | EnterpriseAction::InferenceModel => AuditCategory::Inference,
        EnterpriseAction::AgentToolExecute => AuditCategory::Agent,
        _ => AuditCategory::Admin,
    }
}

fn model_operation(action: &EnterpriseAction) -> Option<ModelArtifactOperation> {
    match action {
        EnterpriseAction::ModelDownload => Some(ModelArtifactOperation::Download),
        EnterpriseAction::ModelLoad => Some(ModelArtifactOperation::Load),
        EnterpriseAction::ModelUnload => Some(ModelArtifactOperation::Unload),
        EnterpriseAction::ModelDelete => Some(ModelArtifactOperation::Delete),
        _ => None,
    }
}

fn data_governance_action(action: &EnterpriseAction) -> Option<DataGovernanceAction> {
    match action {
        EnterpriseAction::DataRead => Some(DataGovernanceAction::Read),
        EnterpriseAction::DataWrite => Some(DataGovernanceAction::Write),
        EnterpriseAction::DataDelete => Some(DataGovernanceAction::Delete),
        EnterpriseAction::DataExport => Some(DataGovernanceAction::Export),
        _ => None,
    }
}

fn hook_failure(hook: &str, error: HookError) -> ApiError {
    warn!(%error, "Enterprise {hook} hook failed");
    match error {
        HookError::Denied(reason) => ApiError::forbidden(reason),
        HookError::Invalid(reason) => ApiError::bad_request(reason),
        HookError::NotFound(_) | HookError::Failed(_) => {
            ApiError::service_unavailable(format!("The enterprise {hook} hook is unavailable"))
        }
    }
}

/// Record on a task of its own: an audit sink never delays the action.
pub(crate) fn record_audit(hooks: &EnterpriseHooks, event: AuditEvent) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        warn!("No runtime to record an enterprise action audit on");
        return;
    };
    let audit = hooks.audit.clone();
    runtime.spawn(async move {
        if let Err(error) = audit.record(event).await {
            warn!(%error, "Enterprise audit hook failed for an action");
        }
    });
}

/// Ask the policy hook whether `actor` may run `check`'s model: the model
/// check, `InferenceModel` on `ResourceDescriptor::inference(model,
/// tenant)` with the `izwi_hooks::model_check` metadata (`route` when the
/// inference came in on one). The hook has 2 s.
///
/// A refusal is audited (`Inference`, `Denied`, with its `reason`) and is
/// `403` with the hook's reason. A hook that fails or does not answer in
/// time is `503` (code `policy_unavailable`). An allowed check records
/// nothing more: its request is audited when it ends. It is a check, never
/// an admission, so a policy must not count it as a request. A check that
/// names no model yet (a `/v1/batches` batch) passes; its lines are
/// checked as they run.
pub(crate) async fn authorize_inference(
    hooks: &EnterpriseHooks,
    actor: &Actor,
    check: &InferenceCheck,
    route: Option<&str>,
) -> Result<(), ApiError> {
    let Some(ModelCheck { resource, metadata }) = check.model_check(&actor.principal, route) else {
        return Ok(());
    };
    let asked = authorize_action(
        hooks,
        actor,
        EnterpriseAction::InferenceModel,
        resource,
        metadata,
    );
    match tokio::time::timeout(MAX_MODEL_CHECK_TIME, asked).await {
        Ok(Ok(allowed)) => {
            allowed.unaudited();
            Ok(())
        }
        Ok(Err(error)) if error.status == StatusCode::FORBIDDEN => Err(error),
        Ok(Err(_)) => Err(policy_unavailable()),
        Err(_) => {
            warn!("Enterprise model check timed out");
            Err(policy_unavailable())
        }
    }
}

/// The resource of a model action: the model by its catalog id.
pub(crate) fn model_resource(variant: ModelVariant) -> ResourceDescriptor {
    ResourceDescriptor::model_artifact(variant.dir_name())
}

/// Put every model load under the hooks: an explicit load, a request that
/// needs a model that is not in memory, a preload. The load is a
/// `ModelLoad` by the caller of the request it happens for (the background
/// principal otherwise), and a policy that pins the weights
/// (`required_sha256`) has them checked before they are read.
pub(crate) fn install_model_load_gate(
    runtime: &std::sync::Arc<RuntimeService>,
    hooks: &EnterpriseHooks,
) {
    let hooks = hooks.clone();
    let runtime_ref: Weak<RuntimeService> = std::sync::Arc::downgrade(runtime);
    runtime.set_model_load_gate(std::sync::Arc::new(move |variant| {
        let hooks = hooks.clone();
        let runtime = runtime_ref.clone();
        Box::pin(async move {
            let authorized = authorize_action(
                &hooks,
                &Actor::current(),
                EnterpriseAction::ModelLoad,
                model_resource(variant),
                HookMetadata::new(),
            )
            .await
            .map_err(|error| izwi_core::Error::PolicyDenied(error.message))?;
            let required = authorized
                .model
                .as_ref()
                .and_then(|decision| decision.required_sha256.clone());
            if let Some(required) = required {
                if let Err(error) = verify_model_digest(&runtime, variant, &required).await {
                    authorized.failed(&error);
                    return Err(error);
                }
            }
            let ticket: izwi_core::ModelLoadTicket = Box::new(move |failure| match failure {
                None => authorized.succeeded(),
                Some(error) => authorized.failed(error),
            });
            Ok(ticket)
        })
    }));
}

/// A model a policy pins is loaded only when its files have the pinned
/// digest. A model that is not downloaded fails its load as usual.
async fn verify_model_digest(
    runtime: &Weak<RuntimeService>,
    variant: ModelVariant,
    required: &str,
) -> izwi_core::Result<()> {
    let Some(runtime) = runtime.upgrade() else {
        return Ok(());
    };
    let digest = match runtime.model_digest(variant).await {
        Ok(digest) => digest,
        Err(izwi_core::Error::ModelNotFound(_)) => return Ok(()),
        Err(error) => return Err(error),
    };
    if digest.eq_ignore_ascii_case(required.trim()) {
        Ok(())
    } else {
        Err(izwi_core::Error::PolicyDenied(format!(
            "{variant} does not match the SHA-256 its policy requires (got {digest})"
        )))
    }
}

/// The consent behind a voice clone, as the hooks are told it.
#[derive(Debug, Clone, Default)]
pub(crate) struct VoiceCloneConsent {
    /// The caller stated or proved permission to clone the voice.
    pub(crate) given: bool,
    /// How: `attestation`, `recording` or `verified`; `none` for audio that
    /// arrives with no consent at all.
    pub(crate) mode: &'static str,
    /// The stored consent recording, when there is one.
    pub(crate) consent_id: Option<String>,
}

impl VoiceCloneConsent {
    /// Reference audio sent with a synthesis request carries no consent.
    pub(crate) fn none() -> Self {
        Self {
            given: false,
            mode: "none",
            consent_id: None,
        }
    }
}

/// Ask the hooks whether the caller may clone a voice (`VoiceClone` on a
/// voice profile). `source` says where the voice comes from: `saved_voice`
/// for a voice being stored, `inline_reference` or `url_reference` for
/// reference audio that arrives with a synthesis request. The policy reads
/// the consent as `voice_clone_consent` (`true` or `false`), `consent_mode`
/// and `consent_id`.
pub(crate) async fn authorize_voice_clone(
    hooks: &EnterpriseHooks,
    source: &'static str,
    consent: VoiceCloneConsent,
    mut metadata: HookMetadata,
) -> Result<AuthorizedAction, ApiError> {
    metadata.insert("voice_source".to_string(), source.to_string());
    metadata.insert("voice_clone_consent".to_string(), consent.given.to_string());
    metadata.insert("consent_mode".to_string(), consent.mode.to_string());
    if let Some(consent_id) = consent.consent_id {
        metadata.insert("consent_id".to_string(), consent_id);
    }
    authorize_action(
        hooks,
        &Actor::current(),
        EnterpriseAction::VoiceClone,
        ResourceDescriptor::voice_profile(None),
        metadata,
    )
    .await
}

/// Reference audio that arrives with a synthesis request (`reference_audio`
/// inline or as a URL, or a dialogue reference's clip) clones a voice the
/// server holds no consent for: the hooks decide, before a URL is fetched
/// or any model runs. A request that names only saved voices passes; their
/// consent was checked when they were stored.
pub(crate) async fn authorize_request_reference_audio<'a>(
    hooks: &EnterpriseHooks,
    model_id: &str,
    reference_audio: Option<&str>,
    reference_clips: impl Iterator<Item = &'a str>,
) -> Result<(), ApiError> {
    let clips = reference_clips
        .filter(|clip| !clip.trim().is_empty())
        .count();
    let source = match reference_audio.filter(|audio| !audio.trim().is_empty()) {
        Some(audio) if crate::api::remote_audio::is_remote_audio_url(audio) => "url_reference",
        Some(_) => "inline_reference",
        None if clips > 0 => "inline_reference",
        None => return Ok(()),
    };
    let mut metadata = HookMetadata::from([("model".to_string(), model_id.to_string())]);
    if clips > 0 {
        metadata.insert("reference_clips".to_string(), clips.to_string());
    }
    authorize_voice_clone(hooks, source, VoiceCloneConsent::none(), metadata)
        .await?
        .succeeded();
    Ok(())
}

/// A read, export or delete of stored records, as a route names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DataAccess {
    pub(crate) action: EnterpriseAction,
    /// What is stored: `transcription`, `chat_thread`, `file`, ...
    pub(crate) record_kind: &'static str,
    /// The record, or `None` for a listing or a whole collection.
    pub(crate) record_id: Option<String>,
}

/// Record stores by the route prefix (below `/v1`) that serves them.
const RECORD_ROUTES: &[(&str, &str)] = &[
    ("/speech-to-text/jobs", "transcription"),
    ("/diarizations", "diarization"),
    ("/text-to-speech", "speech"),
    ("/voice-designs", "voice_design"),
    ("/voice-clones", "voice_clone"),
    ("/audio/speech/{speech_id}", "speech"),
    ("/chat/threads", "chat_thread"),
    ("/responses", "response"),
    ("/voices", "saved_voice"),
    ("/audio/voices", "saved_voice"),
    ("/audio/voice_consents", "voice_consent"),
    ("/voice/sessions", "voice_session"),
    ("/voice/observations", "voice_observation"),
    ("/voice/profile", "voice_profile"),
    ("/onboarding", "onboarding_state"),
    ("/studio/projects", "studio_project"),
    ("/studio/folders", "studio_folder"),
    ("/files", "file"),
    ("/batches", "batch"),
    ("/jobs", "job"),
    ("/media", "media"),
];

/// Route endings that hand out a record's bytes or an export of it.
const EXPORTS: &[&str] = &["audio", "content", "export", "events"];

impl DataAccess {
    /// What `method` on the route `template` does to stored records, with
    /// the record `path` names; `None` for a route that reads none (and
    /// for writes, which are not governed yet).
    pub(crate) fn of(method: &Method, template: &str, path: &str) -> Option<Self> {
        let route = template.strip_prefix("/v1")?;
        let (_, record_kind) = RECORD_ROUTES.iter().find(|(prefix, _)| {
            route
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        })?;
        let last = route.rsplit('/').next().unwrap_or_default();
        let action =
            if method == Method::DELETE || (method == Method::POST && last == "bulk-delete") {
                EnterpriseAction::DataDelete
            } else if matches!(*method, Method::GET | Method::HEAD) {
                if EXPORTS.contains(&last) || *record_kind == "media" && route != "/media" {
                    EnterpriseAction::DataExport
                } else {
                    EnterpriseAction::DataRead
                }
            } else {
                return None;
            };
        Some(Self {
            action,
            record_kind,
            record_id: first_path_parameter(template, path),
        })
    }

    fn resource(&self) -> ResourceDescriptor {
        ResourceDescriptor::data_record(self.record_kind, self.record_id.clone())
    }
}

/// The value of the first `{parameter}` of `template` in `path` (the rest
/// of the path for a `{*wildcard}`).
fn first_path_parameter(template: &str, path: &str) -> Option<String> {
    let mut offset = 0;
    let mut segments = path.split('/');
    for name in template.split('/') {
        let segment = segments.next()?;
        if name.starts_with("{*") {
            return path.get(offset..).map(str::to_string);
        }
        if name.starts_with('{') {
            return Some(segment.to_string());
        }
        offset += segment.len() + 1;
    }
    None
}

/// Inside the request-context middleware: the handler runs as the request's
/// caller ([`Actor::current`]), and a route that reads, exports or deletes
/// stored records is put to the hooks first (`DataRead`, `DataExport`,
/// `DataDelete` through the policy hook and data governance) and audited
/// with how it ended.
pub(crate) async fn enterprise_actions_layer(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let Some(actor) = req.extensions().get::<RequestContext>().map(Actor::of) else {
        return next.run(req).await;
    };
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|matched| matched.as_str().to_string());
    let access = route
        .as_deref()
        .and_then(|route| DataAccess::of(req.method(), route, req.uri().path()));
    actor
        .clone()
        .scope(async move {
            let Some(access) = access else {
                return next.run(req).await;
            };
            let mut metadata = HookMetadata::new();
            if let Some(route) = route {
                metadata.insert("route".to_string(), route);
            }
            let authorized = match authorize_action(
                &state.enterprise_hooks,
                &actor,
                access.action.clone(),
                access.resource(),
                metadata,
            )
            .await
            {
                Ok(authorized) => authorized,
                Err(error) => return error.into_response(),
            };
            let response = next.run(req).await;
            let status = response.status();
            if status.is_success() || status.is_redirection() {
                authorized.succeeded();
            } else {
                authorized.failed(format!("status {}", status.as_u16()));
            }
            response
        })
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(
        method: &str,
        template: &str,
        path: &str,
    ) -> Option<(EnterpriseAction, &'static str, Option<String>)> {
        let method: Method = method.parse().unwrap();
        DataAccess::of(&method, template, path)
            .map(|access| (access.action, access.record_kind, access.record_id))
    }

    #[test]
    fn record_routes_are_reads_exports_or_deletes() {
        use EnterpriseAction::{DataDelete, DataExport, DataRead};
        let id = |id: &str| Some(id.to_string());
        let cases = [
            (
                "GET",
                "/v1/speech-to-text/jobs",
                "/v1/speech-to-text/jobs",
                Some((DataRead, "transcription", None)),
            ),
            (
                "GET",
                "/v1/speech-to-text/jobs/{record_id}",
                "/v1/speech-to-text/jobs/r1",
                Some((DataRead, "transcription", id("r1"))),
            ),
            (
                "GET",
                "/v1/speech-to-text/jobs/{record_id}/audio",
                "/v1/speech-to-text/jobs/r1/audio",
                Some((DataExport, "transcription", id("r1"))),
            ),
            (
                "DELETE",
                "/v1/diarizations/{record_id}",
                "/v1/diarizations/d1",
                Some((DataDelete, "diarization", id("d1"))),
            ),
            (
                "GET",
                "/v1/text-to-speech/{record_id}/events",
                "/v1/text-to-speech/s1/events",
                Some((DataExport, "speech", id("s1"))),
            ),
            (
                "GET",
                "/v1/audio/speech/{speech_id}",
                "/v1/audio/speech/sp1",
                Some((DataRead, "speech", id("sp1"))),
            ),
            (
                "DELETE",
                "/v1/chat/threads/{thread_id}/messages/{message_id}",
                "/v1/chat/threads/t1/messages/m1",
                Some((DataDelete, "chat_thread", id("t1"))),
            ),
            (
                "GET",
                "/v1/responses/{response_id}/input_items",
                "/v1/responses/resp_1/input_items",
                Some((DataRead, "response", id("resp_1"))),
            ),
            (
                "GET",
                "/v1/voices/{voice_id}/audio",
                "/v1/voices/v1/audio",
                Some((DataExport, "saved_voice", id("v1"))),
            ),
            (
                "DELETE",
                "/v1/audio/voices/{voice_id}",
                "/v1/audio/voices/v1",
                Some((DataDelete, "saved_voice", id("v1"))),
            ),
            (
                "DELETE",
                "/v1/audio/voice_consents/{consent_id}",
                "/v1/audio/voice_consents/cons_1",
                Some((DataDelete, "voice_consent", id("cons_1"))),
            ),
            (
                "GET",
                "/v1/voice/sessions/{session_id}/export",
                "/v1/voice/sessions/s1/export",
                Some((DataExport, "voice_session", id("s1"))),
            ),
            (
                "DELETE",
                "/v1/voice/observations",
                "/v1/voice/observations",
                Some((DataDelete, "voice_observation", None)),
            ),
            (
                "POST",
                "/v1/studio/projects/{project_id}/segments/bulk-delete",
                "/v1/studio/projects/p1/segments/bulk-delete",
                Some((DataDelete, "studio_project", id("p1"))),
            ),
            (
                "GET",
                "/v1/studio/projects/{project_id}/audio",
                "/v1/studio/projects/p1/audio",
                Some((DataExport, "studio_project", id("p1"))),
            ),
            (
                "GET",
                "/v1/files/{file_id}/content",
                "/v1/files/file-1/content",
                Some((DataExport, "file", id("file-1"))),
            ),
            (
                "DELETE",
                "/v1/files/{file_id}",
                "/v1/files/file-1",
                Some((DataDelete, "file", id("file-1"))),
            ),
            (
                "GET",
                "/v1/batches/{batch_id}",
                "/v1/batches/batch_1",
                Some((DataRead, "batch", id("batch_1"))),
            ),
            (
                "GET",
                "/v1/jobs/{job_id}/artifacts",
                "/v1/jobs/j1/artifacts",
                Some((DataRead, "job", id("j1"))),
            ),
            (
                "GET",
                "/v1/media",
                "/v1/media",
                Some((DataRead, "media", None)),
            ),
            (
                "GET",
                "/v1/media/{*path}",
                "/v1/media/speech/a b.wav",
                Some((DataExport, "media", id("speech/a b.wav"))),
            ),
            (
                "DELETE",
                "/v1/media/{*path}",
                "/v1/media/speech/a.wav",
                Some((DataDelete, "media", id("speech/a.wav"))),
            ),
            // Writes, inference and sockets are not record access.
            ("POST", "/v1/files", "/v1/files", None),
            ("POST", "/v1/text-to-speech", "/v1/text-to-speech", None),
            ("POST", "/v1/audio/voices", "/v1/audio/voices", None),
            (
                "GET",
                "/v1/audio/speech/stream",
                "/v1/audio/speech/stream",
                None,
            ),
            (
                "GET",
                "/v1/speech-to-text/realtime/ws",
                "/v1/speech-to-text/realtime/ws",
                None,
            ),
            (
                "GET",
                "/v1/audio/consent_phrases",
                "/v1/audio/consent_phrases",
                None,
            ),
            ("GET", "/v1/models", "/v1/models", None),
            ("GET", "/v1/voicemail", "/v1/voicemail", None),
            ("GET", "/livez", "/livez", None),
        ];
        for (method, template, path, expected) in cases {
            assert_eq!(
                access(method, template, path),
                expected,
                "{method} {template}"
            );
        }
    }
}
