//! A hook bundle that records every call and can be told to deny, for tests
//! that prove where the server calls its hooks (feature `test-support`).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use crate::{
    AuditEvent, AuditSink, AuthorizationDecision, AuthorizationRequest, DataGovernanceAction,
    DataGovernanceDecision, DataGovernanceProvider, DataGovernanceRequest, EnterpriseAction,
    EnterpriseHooks, HookResult, ModelArtifactDecision, ModelArtifactOperation,
    ModelArtifactPolicy, ModelArtifactRequest, ObservabilityEvent, ObservabilitySink, PolicyEngine,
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
    model_decisions: Vec<(ModelArtifactOperation, ModelArtifactDecision)>,
    denied_data: Vec<DataGovernanceAction>,
}

/// Records the calls made to the policy, audit, observability, model
/// artifact and data governance hooks. Everything is allowed until a
/// `deny_*` call says otherwise.
#[derive(Clone, Default)]
pub struct RecordingHooks(Arc<Mutex<Recorded>>);

impl RecordingHooks {
    pub fn new() -> Self {
        Self::default()
    }

    /// A no-op bundle with this recorder as its policy, audit,
    /// observability, model artifact and data governance hooks.
    pub fn hooks(&self) -> EnterpriseHooks {
        let mut hooks = EnterpriseHooks::noop();
        hooks.policy = Arc::new(self.clone());
        hooks.audit = Arc::new(self.clone());
        hooks.observability = Arc::new(self.clone());
        hooks.model_artifacts = Arc::new(self.clone());
        hooks.data_governance = Arc::new(self.clone());
        hooks
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Recorded> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The policy hook denies `action` from now on.
    pub fn deny_action(&self, action: EnterpriseAction) {
        self.lock().denied_actions.push(action);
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

    /// Allow everything again.
    pub fn allow_all(&self) {
        let mut recorded = self.lock();
        recorded.denied_actions.clear();
        recorded.model_decisions.clear();
        recorded.denied_data.clear();
    }

    /// Forget what was recorded so far; the deny rules stay.
    pub fn clear(&self) {
        let mut recorded = self.lock();
        recorded.authorizations.clear();
        recorded.audits.clear();
        recorded.observations.clear();
        recorded.model_requests.clear();
        recorded.data_requests.clear();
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
