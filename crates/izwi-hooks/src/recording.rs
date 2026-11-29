//! A hook bundle that records every call and can be told to deny, for tests
//! that prove where the server calls its hooks (feature `test-support`).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use crate::{
    AuditEvent, AuditSink, AuthorizationDecision, AuthorizationRequest, DataGovernanceAction,
    DataGovernanceDecision, DataGovernanceProvider, DataGovernanceRequest, EnterpriseAction,
    EnterpriseHooks, HookError, HookResult, ModelArtifactDecision, ModelArtifactOperation,
    ModelArtifactPolicy, ModelArtifactRequest, ObservabilityEvent, ObservabilitySink, PolicyEngine,
    QuotaDecision, QuotaLimiter, QuotaRequest, QuotaUsage, TenantLimits, TenantLimitsRequest,
    TenantScope,
};

/// How long [`RecordingHooks::audit_where`] and its siblings wait for an
/// event: request events are recorded off the response path.
const EVENT_WAIT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct Recorded {
    authorizations: Vec<AuthorizationRequest>,
    audits: Vec<AuditEvent>,
    observations: Vec<ObservabilityEvent>,
    model_requests: Vec<ModelArtifactRequest>,
    data_requests: Vec<DataGovernanceRequest>,
    denied_actions: Vec<EnterpriseAction>,
    refused_actions: Vec<EnterpriseAction>,
    failed_actions: Vec<EnterpriseAction>,
    model_decisions: Vec<(ModelArtifactOperation, ModelArtifactDecision)>,
    denied_data: Vec<DataGovernanceAction>,
    data_decisions: Vec<(DataGovernanceAction, Option<String>, DataGovernanceDecision)>,
    quota_requests: Vec<QuotaRequest>,
    quota_usages: Vec<QuotaUsage>,
    quota_rule: QuotaRule,
    quota_commit_delay: Option<Duration>,
    tenant_limits_requests: Vec<TenantLimitsRequest>,
    tenant_limits: Vec<(TenantScope, TenantLimits)>,
    tenant_limits_fail: bool,
    tenant_limits_delay: Option<Duration>,
}

/// How the quota hook answers `evaluate`.
#[derive(Clone, Default)]
enum QuotaRule {
    #[default]
    Allow,
    Deny(String),
    Fail,
}

/// Records the calls made to the policy, audit, observability, model
/// artifact, data governance and quota hooks. Everything is allowed until a
/// `deny_*` call says otherwise.
#[derive(Clone, Default)]
pub struct RecordingHooks(Arc<Mutex<Recorded>>);

impl RecordingHooks {
    pub fn new() -> Self {
        Self::default()
    }

    /// A no-op bundle with this recorder as its policy, audit,
    /// observability, model artifact, data governance and quota hooks.
    pub fn hooks(&self) -> EnterpriseHooks {
        let mut hooks = EnterpriseHooks::noop();
        hooks.policy = Arc::new(self.clone());
        hooks.audit = Arc::new(self.clone());
        hooks.observability = Arc::new(self.clone());
        hooks.model_artifacts = Arc::new(self.clone());
        hooks.data_governance = Arc::new(self.clone());
        hooks.quotas = Arc::new(self.clone());
        hooks
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Recorded> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The policy hook denies `action` from now on.
    pub fn deny_action(&self, action: EnterpriseAction) {
        self.lock().denied_actions.push(action);
    }

    /// The policy hook refuses `action` with an error
    /// (`HookError::Denied`) rather than a decision, from now on.
    pub fn refuse_action(&self, action: EnterpriseAction) {
        self.lock().refused_actions.push(action);
    }

    /// The policy hook fails (`HookError::Failed`) for `action` from now
    /// on.
    pub fn fail_action(&self, action: EnterpriseAction) {
        self.lock().failed_actions.push(action);
    }

    /// The model artifact hook denies `operation` from now on.
    pub fn deny_model(&self, operation: ModelArtifactOperation) {
        self.decide_model(
            operation,
            ModelArtifactDecision {
                allowed: false,
                source_override: None,
                required_sha256: None,
                reason: Some("denied by the recording hooks".to_string()),
            },
        );
    }

    /// The model artifact hook answers `operation` with `decision` from now
    /// on.
    pub fn decide_model(&self, operation: ModelArtifactOperation, decision: ModelArtifactDecision) {
        let mut recorded = self.lock();
        recorded
            .model_decisions
            .retain(|(decided, _)| *decided != operation);
        recorded.model_decisions.push((operation, decision));
    }

    /// The data governance hook denies `action` from now on.
    pub fn deny_data(&self, action: DataGovernanceAction) {
        self.lock().denied_data.push(action);
    }

    /// The data governance hook answers `action` with `decision` from now
    /// on: for resources whose `record_kind` attribute is `record_kind`,
    /// or for every resource when it is `None`. The latest matching rule
    /// wins over [`Self::deny_data`].
    pub fn decide_data(
        &self,
        action: DataGovernanceAction,
        record_kind: Option<&str>,
        decision: DataGovernanceDecision,
    ) {
        self.lock()
            .data_decisions
            .push((action, record_kind.map(str::to_string), decision));
    }

    /// The quota hook refuses every `evaluate` from now on, with `reason`.
    pub fn deny_quota(&self, reason: impl Into<String>) {
        self.lock().quota_rule = QuotaRule::Deny(reason.into());
    }

    /// The quota hook's `evaluate` fails (`HookError::Failed`) from now on.
    pub fn fail_quota(&self) {
        self.lock().quota_rule = QuotaRule::Fail;
    }

    /// The quota hook's `commit` records the usage, then takes `delay`
    /// before it returns, from now on.
    pub fn delay_quota_commits(&self, delay: Duration) {
        self.lock().quota_commit_delay = Some(delay);
    }

    /// The quota hook's `tenant_limits` answers `limits` for the tenant
    /// `scope` from now on; other tenants keep the gateway defaults
    /// (`Ok(None)`).
    pub fn set_tenant_limits(&self, scope: TenantScope, limits: TenantLimits) {
        let mut recorded = self.lock();
        recorded.tenant_limits.retain(|(set, _)| *set != scope);
        recorded.tenant_limits.push((scope, limits));
    }

    /// The quota hook's `tenant_limits` fails (`HookError::Failed`) from
    /// now on, until everything is allowed again.
    pub fn fail_tenant_limits(&self) {
        self.lock().tenant_limits_fail = true;
    }

    /// The quota hook's `tenant_limits` records the request, then takes
    /// `delay` before it answers, from now on.
    pub fn delay_tenant_limits(&self, delay: Duration) {
        self.lock().tenant_limits_delay = Some(delay);
    }

    /// Allow everything again.
    pub fn allow_all(&self) {
        let mut recorded = self.lock();
        recorded.denied_actions.clear();
        recorded.refused_actions.clear();
        recorded.failed_actions.clear();
        recorded.data_decisions.clear();
        recorded.model_decisions.clear();
        recorded.denied_data.clear();
        recorded.quota_rule = QuotaRule::Allow;
        recorded.quota_commit_delay = None;
        recorded.tenant_limits_fail = false;
        recorded.tenant_limits_delay = None;
    }

    /// Forget what was recorded so far; the deny rules stay.
    pub fn clear(&self) {
        let mut recorded = self.lock();
        recorded.authorizations.clear();
        recorded.audits.clear();
        recorded.observations.clear();
        recorded.model_requests.clear();
        recorded.data_requests.clear();
        recorded.quota_requests.clear();
        recorded.quota_usages.clear();
        recorded.tenant_limits_requests.clear();
    }

    pub fn authorizations(&self) -> Vec<AuthorizationRequest> {
        self.lock().authorizations.clone()
    }

    pub fn audits(&self) -> Vec<AuditEvent> {
        self.lock().audits.clone()
    }

    pub fn observations(&self) -> Vec<ObservabilityEvent> {
        self.lock().observations.clone()
    }

    pub fn model_requests(&self) -> Vec<ModelArtifactRequest> {
        self.lock().model_requests.clone()
    }

    pub fn data_requests(&self) -> Vec<DataGovernanceRequest> {
        self.lock().data_requests.clone()
    }

    /// The quota hook's `evaluate` calls.
    pub fn quota_requests(&self) -> Vec<QuotaRequest> {
        self.lock().quota_requests.clone()
    }

    /// The quota hook's `commit` calls.
    pub fn quota_usages(&self) -> Vec<QuotaUsage> {
        self.lock().quota_usages.clone()
    }

    /// The quota hook's `tenant_limits` calls.
    pub fn tenant_limits_requests(&self) -> Vec<TenantLimitsRequest> {
        self.lock().tenant_limits_requests.clone()
    }

    /// The first usage commit `matches` accepts, waiting for it to arrive:
    /// commits are made off the response path. Panics when none does.
    pub async fn quota_usage_where(&self, matches: impl Fn(&QuotaUsage) -> bool) -> QuotaUsage {
        self.wait("quota usage commit", || {
            self.quota_usages().into_iter().find(|usage| matches(usage))
        })
        .await
    }

    /// The policy requests for `action`.
    pub fn authorizations_of(&self, action: &EnterpriseAction) -> Vec<AuthorizationRequest> {
        self.authorizations()
            .into_iter()
            .filter(|request| request.action == *action)
            .collect()
    }

    /// The audit records of `action`.
    pub fn audits_of(&self, action: &EnterpriseAction) -> Vec<AuditEvent> {
        self.audits()
            .into_iter()
            .filter(|event| event.action == *action)
            .collect()
    }

    /// The first audit record `matches` accepts, waiting for it to arrive.
    /// Panics when none does.
    pub async fn audit_where(&self, matches: impl Fn(&AuditEvent) -> bool) -> AuditEvent {
        self.wait("audit record", || {
            self.audits().into_iter().find(|event| matches(event))
        })
        .await
    }

    /// The first observability event `matches` accepts, waiting for it to
    /// arrive. Panics when none does.
    pub async fn observation_where(
        &self,
        matches: impl Fn(&ObservabilityEvent) -> bool,
    ) -> ObservabilityEvent {
        self.wait("observability event", || {
            self.observations().into_iter().find(|event| matches(event))
        })
        .await
    }

    async fn wait<T>(&self, what: &str, find: impl Fn() -> Option<T>) -> T {
        let deadline = tokio::time::Instant::now() + EVENT_WAIT;
        loop {
            if let Some(found) = find() {
                return found;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "no matching {what} was recorded; audits: {:#?}",
                self.audits()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

#[async_trait]
impl PolicyEngine for RecordingHooks {
    async fn authorize(&self, request: &AuthorizationRequest) -> HookResult<AuthorizationDecision> {
        let mut recorded = self.lock();
        recorded.authorizations.push(request.clone());
        if recorded.refused_actions.contains(&request.action) {
            return Err(HookError::Denied(
                "refused by the recording hooks".to_string(),
            ));
        }
        if recorded.failed_actions.contains(&request.action) {
            return Err(HookError::Failed(
                "failed by the recording hooks".to_string(),
            ));
        }
        Ok(if recorded.denied_actions.contains(&request.action) {
            AuthorizationDecision::deny("denied by the recording hooks")
        } else {
            AuthorizationDecision::allow()
        })
    }
}

#[async_trait]
impl AuditSink for RecordingHooks {
    async fn record(&self, event: AuditEvent) -> HookResult<()> {
        self.lock().audits.push(event);
        Ok(())
    }
}

#[async_trait]
impl ObservabilitySink for RecordingHooks {
    async fn record(&self, event: ObservabilityEvent) -> HookResult<()> {
        self.lock().observations.push(event);
        Ok(())
    }
}

#[async_trait]
impl QuotaLimiter for RecordingHooks {
    async fn evaluate(&self, request: &QuotaRequest) -> HookResult<QuotaDecision> {
        let mut recorded = self.lock();
        recorded.quota_requests.push(request.clone());
        match &recorded.quota_rule {
            QuotaRule::Allow => Ok(QuotaDecision::allow()),
            QuotaRule::Deny(reason) => Ok(QuotaDecision {
                allowed: false,
                reason: Some(reason.clone()),
            }),
            QuotaRule::Fail => Err(HookError::Failed(
                "failed by the recording hooks".to_string(),
            )),
        }
    }

    async fn commit(&self, usage: &QuotaUsage) -> HookResult<()> {
        let delay = {
            let mut recorded = self.lock();
            recorded.quota_usages.push(usage.clone());
            recorded.quota_commit_delay
        };
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
        Ok(())
    }

    async fn tenant_limits(
        &self,
        request: &TenantLimitsRequest,
    ) -> HookResult<Option<TenantLimits>> {
        let (answer, delay) = {
            let mut recorded = self.lock();
            recorded.tenant_limits_requests.push(request.clone());
            let answer = if recorded.tenant_limits_fail {
                Err(HookError::Failed(
                    "failed by the recording hooks".to_string(),
                ))
            } else {
                Ok(recorded
                    .tenant_limits
                    .iter()
                    .find(|(scope, _)| *scope == request.tenant_scope)
                    .map(|(_, limits)| limits.clone()))
            };
            (answer, recorded.tenant_limits_delay)
        };
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
        answer
    }
}

#[async_trait]
impl ModelArtifactPolicy for RecordingHooks {
    async fn evaluate(&self, request: &ModelArtifactRequest) -> HookResult<ModelArtifactDecision> {
        let mut recorded = self.lock();
        recorded.model_requests.push(request.clone());
        Ok(recorded
            .model_decisions
            .iter()
            .find(|(operation, _)| *operation == request.operation)
            .map(|(_, decision)| decision.clone())
            .unwrap_or_else(ModelArtifactDecision::allow))
    }
}

#[async_trait]
impl DataGovernanceProvider for RecordingHooks {
    async fn evaluate(
        &self,
        request: &DataGovernanceRequest,
    ) -> HookResult<DataGovernanceDecision> {
        let mut recorded = self.lock();
        recorded.data_requests.push(request.clone());
        let record_kind = request.resource.attributes.get("record_kind");
        if let Some((_, _, decision)) =
            recorded
                .data_decisions
                .iter()
                .rev()
                .find(|(action, kind, _)| {
                    *action == request.action
                        && kind.as_ref().is_none_or(|kind| Some(kind) == record_kind)
                })
        {
            return Ok(decision.clone());
        }
        Ok(if recorded.denied_data.contains(&request.action) {
            DataGovernanceDecision {
                allowed: false,
                retain_for_days: None,
                reason: Some("denied by the recording hooks".to_string()),
            }
        } else {
            DataGovernanceDecision::allow()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Principal, ResourceDescriptor};

    fn request(action: EnterpriseAction) -> AuthorizationRequest {
        AuthorizationRequest {
            principal: Principal::local_anonymous(),
            action,
            resource: ResourceDescriptor::inference("Kokoro-82M", None),
            request: None,
            metadata: Default::default(),
        }
    }

    #[tokio::test]
    async fn a_failed_action_fails_until_everything_is_allowed_again() {
        let recorder = RecordingHooks::new();
        recorder.fail_action(EnterpriseAction::InferenceModel);
        assert!(matches!(
            recorder
                .authorize(&request(EnterpriseAction::InferenceModel))
                .await,
            Err(HookError::Failed(_))
        ));
        assert!(
            recorder
                .authorize(&request(EnterpriseAction::Inference))
                .await
                .expect("another action is answered")
                .allowed
        );
        recorder.allow_all();
        assert!(
            recorder
                .authorize(&request(EnterpriseAction::InferenceModel))
                .await
                .expect("answered again")
                .allowed
        );
        assert_eq!(recorder.authorizations().len(), 3);
    }

    #[tokio::test]
    async fn tenant_limits_answer_per_tenant_and_fail_until_allowed_again() {
        let recorder = RecordingHooks::new();
        let acme = TenantScope::for_tenant("acme");
        let ask = |scope: &TenantScope| TenantLimitsRequest {
            principal: Principal::local_anonymous(),
            tenant_scope: scope.clone(),
        };
        let limits = TenantLimits {
            requests_per_minute: Some(5),
            ..Default::default()
        };
        recorder.set_tenant_limits(acme.clone(), limits.clone());
        assert_eq!(
            recorder.tenant_limits(&ask(&acme)).await.unwrap(),
            Some(limits)
        );
        let globex = TenantScope::for_tenant("globex");
        assert_eq!(recorder.tenant_limits(&ask(&globex)).await.unwrap(), None);
        recorder.fail_tenant_limits();
        assert!(matches!(
            recorder.tenant_limits(&ask(&acme)).await,
            Err(HookError::Failed(_))
        ));
        recorder.allow_all();
        assert!(recorder.tenant_limits(&ask(&acme)).await.unwrap().is_some());
        let asked: Vec<_> = recorder
            .tenant_limits_requests()
            .into_iter()
            .map(|request| request.tenant_scope)
            .collect();
        assert_eq!(asked, [acme.clone(), globex, acme.clone(), acme]);
    }
}
