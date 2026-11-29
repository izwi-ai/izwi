//! Whether inference may run, and who it is for, as the quota hook is
//! told it.
//!
//! [`govern_inference`] asks the hook before an inference is admitted.
//!
//! Work that runs after its request has answered (a durable job, a batch's
//! lines, a Studio render) keeps a [`PrincipalSnapshot`] of the caller that
//! created it, so what it uses is committed for them and not for the
//! background principal the work acts as.

use izwi_hooks::Principal;
use serde::{Deserialize, Serialize};

use crate::api::request_context::usage::MAX_QUOTA_EVALUATE_TIME;
use crate::api::request_context::{
    background_principal, evaluate_quota, InferenceCheck, QuotaRefusal, RequestContext,
    UsageReporter,
};
use crate::error::ApiError;
use crate::state::AppState;

/// The error code of a socket that refuses an inference in-band because
/// the quota hook said no.
pub(crate) const INSUFFICIENT_QUOTA: &str = "insufficient_quota";
/// The error code of a socket that refuses an inference in-band because
/// the quota hook failed or did not answer in time.
pub(crate) const QUOTA_UNAVAILABLE: &str = "quota_unavailable";

/// Whether the caller may run this inference, asked of the enterprise
/// hooks after the request's body is parsed and its model resolved, and
/// before it is admitted (durable work: before it is queued).
///
/// - The quota hook (`QuotaLimiter::evaluate`, at most 2 s) refusing it is
///   `429` with OpenAI's code `insufficient_quota` and the hook's reason.
///   The response carries no `Retry-After`: a quota does not reset in
///   seconds.
/// - The hook failing or not answering in time is `503`.
pub(crate) async fn govern_inference(
    state: &AppState,
    ctx: &RequestContext,
    check: InferenceCheck,
) -> Result<(), ApiError> {
    govern_inference_as(state, &ctx.principal, &ctx.correlation_id, check).await
}

/// [`govern_inference`] for the caller a socket or task kept (`usage`).
pub(crate) async fn govern_inference_for(
    state: &AppState,
    usage: &UsageReporter,
    check: InferenceCheck,
) -> Result<(), ApiError> {
    govern_inference_as(state, usage.principal(), usage.correlation_id(), check).await
}

async fn govern_inference_as(
    state: &AppState,
    principal: &Principal,
    correlation_id: &str,
    check: InferenceCheck,
) -> Result<(), ApiError> {
    let request = check.quota_request(principal, correlation_id);
    match evaluate_quota(
        state.enterprise_hooks.quotas.as_ref(),
        &request,
        MAX_QUOTA_EVALUATE_TIME,
    )
    .await
    {
        Ok(()) => Ok(()),
        Err(QuotaRefusal::Denied(reason)) => {
            Err(ApiError::insufficient_quota(reason.unwrap_or_else(|| {
                "This request exceeds your quota".to_string()
            })))
        }
        Err(QuotaRefusal::Unavailable) => Err(ApiError::service_unavailable(
            "The quota service is unavailable; retry shortly",
        )),
    }
}

/// The code a socket names when it refuses an inference in-band.
pub(crate) fn refusal_code(error: &ApiError) -> &'static str {
    if error.is_insufficient_quota() {
        INSUFFICIENT_QUOTA
    } else {
        QUOTA_UNAVAILABLE
    }
}

/// The identity of the principal that created deferred work: its id,
/// tenant and roles, and nothing else (no display name, no attributes, so
/// no credential detail is ever stored).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrincipalSnapshot {
    pub(crate) id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tenant_id: Option<String>,
    #[serde(default)]
    pub(crate) roles: Vec<String>,
}

impl PrincipalSnapshot {
    pub(crate) fn of(principal: &Principal) -> Self {
        Self {
            id: principal.id.clone(),
            tenant_id: principal.tenant_id.clone(),
            roles: principal.roles.clone(),
        }
    }

    /// The principal again. The local anonymous principal comes back as
    /// itself.
    pub(crate) fn principal(&self) -> Principal {
        let anonymous = Principal::local_anonymous();
        if self.id == anonymous.id && self.tenant_id.is_none() && self.roles == anonymous.roles {
            return anonymous;
        }
        Principal {
            id: self.id.clone(),
            display_name: None,
            tenant_id: self.tenant_id.clone(),
            roles: self.roles.clone(),
            attributes: Default::default(),
        }
    }

    pub(crate) fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a principal snapshot serializes")
    }

    /// A stored snapshot; a column that holds none, or one this version
    /// cannot read, is `None`.
    pub(crate) fn from_json(raw: Option<&str>) -> Option<Self> {
        raw.and_then(|raw| serde_json::from_str(raw).ok())
    }
}

/// The principal deferred work commits its usage for: the one that created
/// it, or the background principal for work stored before it was
/// remembered.
pub(crate) fn work_principal(snapshot: Option<&PrincipalSnapshot>) -> Principal {
    snapshot
        .map(PrincipalSnapshot::principal)
        .unwrap_or_else(background_principal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_keeps_identity_and_drops_everything_else() {
        let mut principal = Principal::local_anonymous();
        principal.id = "a-user".into();
        principal.display_name = Some("A".into());
        principal.tenant_id = Some("acme".into());
        principal.roles = vec!["inference".into()];
        principal
            .attributes
            .insert("credential_type".into(), "api_key".into());
        let snapshot = PrincipalSnapshot::of(&principal);
        assert_eq!(
            snapshot.to_json(),
            r#"{"id":"a-user","tenant_id":"acme","roles":["inference"]}"#
        );
        let restored = PrincipalSnapshot::from_json(Some(&snapshot.to_json()))
            .expect("a snapshot")
            .principal();
        assert_eq!(restored.id, "a-user");
        assert_eq!(restored.tenant_id.as_deref(), Some("acme"));
        assert_eq!(restored.roles, ["inference"]);
        assert_eq!(restored.display_name, None);
        assert!(restored.attributes.is_empty());
    }

    #[test]
    fn the_local_anonymous_principal_comes_back_as_itself() {
        let snapshot = PrincipalSnapshot::of(&Principal::local_anonymous());
        assert!(snapshot.principal().is_local_anonymous());
    }

    #[test]
    fn work_without_a_snapshot_is_the_background_principal() {
        assert_eq!(work_principal(None), background_principal());
        assert_eq!(PrincipalSnapshot::from_json(None), None);
        assert_eq!(PrincipalSnapshot::from_json(Some("not json")), None);
    }
}
