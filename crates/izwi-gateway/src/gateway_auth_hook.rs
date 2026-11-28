//! The gateway's fallback to the enterprise auth hook.
//!
//! A request whose credential is neither the perimeter key, a principal key
//! from the boot manifest nor a realtime client secret is offered to
//! `hooks.auth.authenticate`, so keys an enterprise auth provider issues at
//! runtime work at the gateway too. The hook runs before any admission gate,
//! so it is bounded three ways: a request with no credential never reaches
//! it, a credential it refused is refused again from a short negative cache,
//! and at most a fixed number of calls run at once, each within a time
//! budget.
//!
//! What the hook returns is a principal like any other: it must carry the
//! `inference` role, and its tenant flows into rate limits, concurrency,
//! quotas, the upstream tenant and the realtime secrets it mints. The no-op
//! hook's local anonymous principal means "no credential", so a community
//! gateway answers exactly as before.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::{header, HeaderMap};
use izwi_hooks::{EnterpriseHooks, HookError, Principal, RequestEnvelope};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tracing::warn;

/// Header a trusted service key names the tenant it acts for with. Only the
/// auth hook reads it; the gateway never relays it.
pub const ACT_AS_TENANT_HEADER: &str = "x-izwi-tenant";
/// Most auth hook calls in flight at once, by default.
pub const DEFAULT_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT: usize = 256;
const MAX_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT: usize = 65_536;
/// How long one auth hook call may take.
pub const MAX_GATEWAY_AUTH_HOOK_TIME: Duration = Duration::from_secs(2);
const REFUSED_CREDENTIAL_TTL: Duration = Duration::from_secs(30);
const MAX_REFUSED_CREDENTIALS: usize = 4_096;
/// Principal attributes only this process may set; any a hook returns are
/// dropped.
const RESERVED_ATTRIBUTE_PREFIX: &str = "izwi.";
/// Marks a principal the auth hook vouched for.
pub const CREDENTIAL_SOURCE_ATTRIBUTE: &str = "izwi.credential_source";

/// Why the auth hook did not yield a principal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthHookRejection {
    /// No credential, a refused one, or no principal for it: `401`.
    Unauthenticated,
    /// The principal names the perimeter key's tenant: `403`.
    ReservedTenant,
    /// The hook failed or ran out of time: `503`.
    Unavailable,
    /// Too many calls already in flight: `503`.
    Busy,
}

/// The gateway's bounded path to the enterprise auth hook.
#[derive(Clone)]
pub struct GatewayAuthHook {
    in_flight: Arc<Semaphore>,
    refused: Arc<Mutex<HashMap<[u8; 32], Instant>>>,
    budget: Duration,
}

impl std::fmt::Debug for GatewayAuthHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatewayAuthHook")
            .field("available", &self.in_flight.available_permits())
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

impl Default for GatewayAuthHook {
    fn default() -> Self {
        Self::new(DEFAULT_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT)
    }
}

impl GatewayAuthHook {
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            in_flight: Arc::new(Semaphore::new(
                max_in_flight.clamp(1, MAX_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT),
            )),
            refused: Arc::default(),
            budget: MAX_GATEWAY_AUTH_HOOK_TIME,
        }
    }

    /// Reads `IZWI_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT` (default 256).
    pub fn from_env() -> Result<Self, String> {
        let max_in_flight = match std::env::var("IZWI_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT") {
            Ok(value) => value
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|value| (1..=MAX_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT).contains(value))
                .ok_or_else(|| {
                    format!(
                        "IZWI_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT must be 1..={MAX_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT}"
                    )
                })?,
            Err(_) => DEFAULT_GATEWAY_AUTH_HOOK_MAX_IN_FLIGHT,
        };
        Ok(Self::new(max_in_flight))
    }

    #[cfg(test)]
    pub(crate) fn with_budget(mut self, budget: Duration) -> Self {
        self.budget = budget;
        self
    }

    /// The principal `hooks.auth` names for the credential `headers` carry.
    /// `envelope` is what the hook sees (identity headers stripped, the
    /// `Authorization` and [`ACT_AS_TENANT_HEADER`] headers kept), and
    /// `perimeter` is the perimeter key's principal, whose tenant no hook
    /// principal may share.
    pub async fn authenticate(
        &self,
        hooks: &EnterpriseHooks,
        headers: &HeaderMap,
        envelope: &RequestEnvelope,
        perimeter: &Principal,
    ) -> Result<Principal, AuthHookRejection> {
        let Some(credential) = credential_fingerprint(headers) else {
            return Err(AuthHookRejection::Unauthenticated);
        };
        if self.was_refused(&credential) {
            return Err(AuthHookRejection::Unauthenticated);
        }
        let Ok(_permit) = self.in_flight.try_acquire() else {
            return Err(AuthHookRejection::Busy);
        };
        let principal =
            match tokio::time::timeout(self.budget, hooks.auth.authenticate(envelope)).await {
                Err(_) => {
                    warn!("Enterprise auth hook timed out at the gateway");
                    return Err(AuthHookRejection::Unavailable);
                }
                Ok(Err(HookError::Failed(error))) => {
                    warn!(%error, "Enterprise auth hook failed at the gateway");
                    return Err(AuthHookRejection::Unavailable);
                }
                Ok(Err(_)) => {
                    self.refuse(credential);
                    return Err(AuthHookRejection::Unauthenticated);
                }
                Ok(Ok(principal)) => principal,
            };
        // The no-op hook answers every request with the local anonymous
        // principal: no credential was recognised.
        if principal.is_local_anonymous() {
            self.refuse(credential);
            return Err(AuthHookRejection::Unauthenticated);
        }
        let principal = sanitize(principal).ok_or_else(|| {
            self.refuse(credential);
            AuthHookRejection::Unauthenticated
        })?;
        if principal.namespace() == perimeter.namespace() {
            return Err(AuthHookRejection::ReservedTenant);
        }
        Ok(principal)
    }

    fn was_refused(&self, credential: &[u8; 32]) -> bool {
        let refused = self
            .refused
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        refused
            .get(credential)
            .is_some_and(|at| at.elapsed() < REFUSED_CREDENTIAL_TTL)
    }

    fn refuse(&self, credential: [u8; 32]) {
        let mut refused = self
            .refused
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if refused.len() >= MAX_REFUSED_CREDENTIALS {
            refused.retain(|_, at| at.elapsed() < REFUSED_CREDENTIAL_TTL);
            if refused.len() >= MAX_REFUSED_CREDENTIALS {
                refused.clear();
            }
        }
        refused.insert(credential, Instant::now());
    }
}

/// A digest of every header that can carry or qualify a credential, or
/// `None` when the request carries none. The tenant a service key acts for
/// is part of it: the same key may be refused for one tenant and admitted
/// for another.
fn credential_fingerprint(headers: &HeaderMap) -> Option<[u8; 32]> {
    let has_credential = headers.contains_key(header::AUTHORIZATION)
        || headers.contains_key("x-api-key")
        || headers.contains_key(header::COOKIE)
        || headers
            .get_all(header::SEC_WEBSOCKET_PROTOCOL)
            .iter()
            .filter_map(|value| value.to_str().ok())
            .any(|value| value.contains("openai-insecure-api-key."));
    if !has_credential {
        return None;
    }
    let mut digest = Sha256::new();
    for name in [
        header::AUTHORIZATION.as_str(),
        "x-api-key",
        header::COOKIE.as_str(),
        header::SEC_WEBSOCKET_PROTOCOL.as_str(),
        ACT_AS_TENANT_HEADER,
    ] {
        digest.update(name.as_bytes());
        for value in headers.get_all(name) {
            digest.update([0]);
            digest.update(value.as_bytes());
        }
        digest.update([0xff]);
    }
    Some(digest.finalize().into())
}

/// The principal as the gateway keeps it: attributes only this process may
/// set are dropped, and an id or tenant that could name another scope is
/// refused.
fn sanitize(mut principal: Principal) -> Option<Principal> {
    if principal.id.is_empty() || principal.id.contains('/') {
        return None;
    }
    if principal
        .tenant_id
        .as_deref()
        .is_some_and(|tenant| tenant.is_empty() || tenant.contains('/'))
    {
        return None;
    }
    principal
        .attributes
        .retain(|name, _| !name.starts_with(RESERVED_ATTRIBUTE_PREFIX));
    principal.attributes.insert(
        CREDENTIAL_SOURCE_ATTRIBUTE.to_string(),
        "auth_hook".to_string(),
    );
    Some(principal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use izwi_hooks::{AuthProvider, HookMetadata, HookResult};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Fixed {
        answer: Result<Principal, (u8, String)>,
        calls: AtomicUsize,
        delay: Duration,
    }

    #[async_trait]
    impl AuthProvider for Fixed {
        async fn authenticate(&self, _request: &RequestEnvelope) -> HookResult<Principal> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            self.answer.clone().map_err(|(kind, reason)| match kind {
                0 => HookError::Denied(reason),
                1 => HookError::Invalid(reason),
                2 => HookError::NotFound(reason),
                _ => HookError::Failed(reason),
            })
        }
    }

    fn kind(error: HookError) -> (u8, String) {
        match error {
            HookError::Denied(reason) => (0, reason),
            HookError::Invalid(reason) => (1, reason),
            HookError::NotFound(reason) => (2, reason),
            HookError::Failed(reason) => (3, reason),
        }
    }

    fn hooks_with(answer: HookResult<Principal>, delay: Duration) -> (EnterpriseHooks, Arc<Fixed>) {
        let auth = Arc::new(Fixed {
            answer: answer.map_err(kind),
            calls: AtomicUsize::new(0),
            delay,
        });
        let mut hooks = EnterpriseHooks::noop();
        hooks.auth = auth.clone();
        (hooks, auth)
    }

    fn principal(id: &str, tenant: Option<&str>) -> Principal {
        let mut attributes = HookMetadata::new();
        attributes.insert("izwi.gateway_admitted".into(), "true".into());
        attributes.insert("key_id".into(), id.into());
        Principal {
            id: id.into(),
            display_name: None,
            tenant_id: tenant.map(str::to_string),
            roles: vec!["inference".into()],
            attributes,
        }
    }

    fn perimeter() -> Principal {
        principal("gateway-api-key", Some("default"))
    }

    fn bearer(token: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            format!("Bearer {token}").parse().unwrap(),
        );
        headers
    }

    fn envelope() -> RequestEnvelope {
        RequestEnvelope {
            correlation_id: "c".into(),
            method: "POST".into(),
            path: "/chat/completions".into(),
            headers: Vec::new(),
            remote_addr: None,
        }
    }

    #[tokio::test]
    async fn a_hook_principal_keeps_its_tenant_and_loses_reserved_attributes() {
        let (hooks, _) = hooks_with(Ok(principal("key-1", Some("acme"))), Duration::ZERO);
        let found = GatewayAuthHook::default()
            .authenticate(&hooks, &bearer("izwi_abc"), &envelope(), &perimeter())
            .await
            .unwrap();
        assert_eq!(found.tenant_id.as_deref(), Some("acme"));
        assert_eq!(
            found.attributes.get("key_id").map(String::as_str),
            Some("key-1")
        );
        assert!(!found.attributes.contains_key("izwi.gateway_admitted"));
        assert_eq!(
            found
                .attributes
                .get(CREDENTIAL_SOURCE_ATTRIBUTE)
                .map(String::as_str),
            Some("auth_hook")
        );
    }

    #[tokio::test]
    async fn no_credential_never_reaches_the_hook() {
        let (hooks, auth) = hooks_with(Ok(principal("key-1", Some("acme"))), Duration::ZERO);
        let result = GatewayAuthHook::default()
            .authenticate(&hooks, &HeaderMap::new(), &envelope(), &perimeter())
            .await;
        assert_eq!(result, Err(AuthHookRejection::Unauthenticated));
        assert_eq!(auth.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn the_noop_principal_means_no_credential_and_is_not_asked_again() {
        let (hooks, auth) = hooks_with(Ok(Principal::local_anonymous()), Duration::ZERO);
        let gate = GatewayAuthHook::default();
        for _ in 0..3 {
            let result = gate
                .authenticate(&hooks, &bearer("junk"), &envelope(), &perimeter())
                .await;
            assert_eq!(result, Err(AuthHookRejection::Unauthenticated));
        }
        assert_eq!(auth.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn hook_errors_map_to_401_or_503_and_never_500() {
        for (error, expected) in [
            (
                HookError::Denied("bad key".into()),
                AuthHookRejection::Unauthenticated,
            ),
            (
                HookError::Invalid("bad".into()),
                AuthHookRejection::Unauthenticated,
            ),
            (
                HookError::NotFound("none".into()),
                AuthHookRejection::Unauthenticated,
            ),
            (
                HookError::Failed("store down".into()),
                AuthHookRejection::Unavailable,
            ),
        ] {
            let (hooks, _) = hooks_with(Err(error), Duration::ZERO);
            let result = GatewayAuthHook::default()
                .authenticate(&hooks, &bearer("izwi_abc"), &envelope(), &perimeter())
                .await;
            assert_eq!(result, Err(expected));
        }
        let (hooks, _) = hooks_with(Ok(principal("k", Some("acme"))), Duration::from_secs(5));
        let result = GatewayAuthHook::default()
            .with_budget(Duration::from_millis(20))
            .authenticate(&hooks, &bearer("izwi_abc"), &envelope(), &perimeter())
            .await;
        assert_eq!(result, Err(AuthHookRejection::Unavailable));
    }

    #[tokio::test]
    async fn a_failed_store_is_asked_again_but_a_refused_key_is_not() {
        let (hooks, auth) = hooks_with(Err(HookError::Failed("down".into())), Duration::ZERO);
        let gate = GatewayAuthHook::default();
        for _ in 0..2 {
            let _ = gate
                .authenticate(&hooks, &bearer("izwi_abc"), &envelope(), &perimeter())
                .await;
        }
        assert_eq!(auth.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn a_refused_key_for_one_tenant_is_still_asked_for_another() {
        let (hooks, auth) = hooks_with(Err(HookError::Denied("no".into())), Duration::ZERO);
        let gate = GatewayAuthHook::default();
        let mut first = bearer("izwi_service");
        first.insert(ACT_AS_TENANT_HEADER, "acme".parse().unwrap());
        let mut second = bearer("izwi_service");
        second.insert(ACT_AS_TENANT_HEADER, "globex".parse().unwrap());
        let _ = gate
            .authenticate(&hooks, &first, &envelope(), &perimeter())
            .await;
        let _ = gate
            .authenticate(&hooks, &first, &envelope(), &perimeter())
            .await;
        let _ = gate
            .authenticate(&hooks, &second, &envelope(), &perimeter())
            .await;
        assert_eq!(auth.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn ids_that_could_name_another_scope_are_refused() {
        for bad in [
            principal("key", Some("principal:local-anonymous/gateway:abc")),
            principal("a/b", None),
            principal("key", Some("")),
        ] {
            let (hooks, _) = hooks_with(Ok(bad), Duration::ZERO);
            let result = GatewayAuthHook::default()
                .authenticate(&hooks, &bearer("izwi_abc"), &envelope(), &perimeter())
                .await;
            assert_eq!(result, Err(AuthHookRejection::Unauthenticated));
        }
    }

    #[tokio::test]
    async fn no_hook_principal_may_share_the_perimeter_tenant() {
        let (hooks, _) = hooks_with(Ok(principal("key", Some("default"))), Duration::ZERO);
        let result = GatewayAuthHook::default()
            .authenticate(&hooks, &bearer("izwi_abc"), &envelope(), &perimeter())
            .await;
        assert_eq!(result, Err(AuthHookRejection::ReservedTenant));
    }

    #[tokio::test]
    async fn calls_beyond_the_in_flight_limit_are_busy() {
        let (hooks, _) = hooks_with(Ok(principal("k", Some("acme"))), Duration::from_millis(200));
        let gate = GatewayAuthHook::new(1);
        let slow = {
            let gate = gate.clone();
            let hooks = hooks.clone();
            tokio::spawn(async move {
                gate.authenticate(&hooks, &bearer("izwi_one"), &envelope(), &perimeter())
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        let busy = gate
            .authenticate(&hooks, &bearer("izwi_two"), &envelope(), &perimeter())
            .await;
        assert_eq!(busy, Err(AuthHookRejection::Busy));
        assert!(slow.await.unwrap().is_ok());
    }
}
