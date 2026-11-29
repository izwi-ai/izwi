//! While a purge of a tenant's data is queued or running, the tenant's
//! writes answer `409` ("tenant data is being purged"), so nothing it
//! writes outlives the purge. Every node reads the purges from
//! `tenant_operations` through a short cache. Callers should still revoke
//! the tenant's access first: reads keep working, and a write that started
//! before the fence took effect is caught by the purge's final pass.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{Request, State};
use axum::http::Method;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::api::request_context::RequestContext;
use crate::batch_runtime::store::BatchRuntimeStore;
use crate::error::{ApiError, ErrorClass};
use crate::state::AppState;

/// How long a node trusts the purges it read.
pub(crate) const FENCE_CACHE: Duration = Duration::from_secs(5);

/// The message of a fenced write.
pub(crate) const FENCED: &str = "Tenant data is being purged.";

pub(crate) struct TenantWriteFence {
    store: Arc<BatchRuntimeStore>,
    cached: Mutex<Option<(Instant, Arc<HashSet<String>>)>>,
}

impl TenantWriteFence {
    pub(crate) fn new(store: Arc<BatchRuntimeStore>) -> Self {
        Self {
            store,
            cached: Mutex::new(None),
        }
    }

    /// Read the purges again on the next check: this node just queued or
    /// finished one.
    pub(crate) fn invalidate(&self) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Whether a purge of `scope` is queued or running. A store failure
    /// fences nothing (the write would most likely fail on its own).
    pub(crate) async fn is_purging(&self, scope: &str) -> bool {
        let cached = self
            .cached
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|(read_at, _)| read_at.elapsed() < FENCE_CACHE)
            .map(|(_, scopes)| scopes.clone());
        let scopes = match cached {
            Some(scopes) => scopes,
            None => match self.store.purging_tenant_scopes().await {
                Ok(scopes) => {
                    let scopes = Arc::new(scopes.into_iter().collect::<HashSet<_>>());
                    *self.cached.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((Instant::now(), scopes.clone()));
                    scopes
                }
                Err(error) => {
                    tracing::warn!("Could not read the tenant purges: {error:#}");
                    return false;
                }
            },
        };
        scopes.contains(scope)
    }
}

/// Answer `409` to a write (any method but `GET`, `HEAD` and `OPTIONS`)
/// from a tenant whose data is being purged. Admin routes stay open, so an
/// admin can still follow or cancel the purge.
pub(crate) async fn write_fence(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let reads = matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    if reads || req.uri().path().starts_with("/v1/admin/") {
        return next.run(req).await;
    }
    let Some(scope) = req
        .extensions()
        .get::<RequestContext>()
        .map(RequestContext::tenant_scope)
    else {
        return next.run(req).await;
    };
    if state.tenant_write_fence.is_purging(scope.as_str()).await {
        return ApiError::of(ErrorClass::Conflict, FENCED).into_response();
    }
    next.run(req).await
}
