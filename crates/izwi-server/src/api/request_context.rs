//! Request context middleware. The context, request ids, tracing and the
//! enterprise and gateway middleware live in izwi-gateway, which both roles
//! share; this module binds the local role's middleware to its state.

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

pub use izwi_gateway::api::request_context::*;

use crate::state::AppState;

pub async fn attach_enterprise_request_context(
    State(state): State<AppState>,
    mut req: Request,
    next: Next,
) -> Response {
    // A realtime socket opened with a client secret this server minted acts
    // for the principal that minted it, whatever headers carry it (a gateway
    // relays the secret as the bearer).
    let minted_by = crate::app::openai_realtime::secrets::minting_principal(
        req.method().as_str(),
        req.uri().path(),
        req.headers()
            .iter()
            .filter_map(|(name, value)| Some((name.as_str(), value.to_str().ok()?))),
    );
    if let Some(principal) = minted_by {
        req.extensions_mut()
            .insert(PreauthenticatedPrincipal(principal));
    } else {
        // A trusted gateway vouches for the caller it authenticated, so the
        // caller's records and hooks see its own tenant.
        let path_and_query = req
            .uri()
            .path_and_query()
            .map(|path| path.as_str())
            .unwrap_or_else(|| req.uri().path());
        match izwi_gateway::gateway_identity::verify(
            &state.trusted_gateway_keys,
            req.method().as_str(),
            path_and_query,
            req.headers(),
        ) {
            Ok(Some(principal)) => {
                req.extensions_mut()
                    .insert(PreauthenticatedPrincipal(principal));
            }
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(%error, "Refused a gateway identity");
                let mut response =
                    crate::error::ApiError::unauthorized(error.to_string()).into_response();
                if let Some(id) = req.headers().get("x-request-id").cloned() {
                    response.headers_mut().insert("x-request-id", id);
                }
                return response;
            }
        }
    }
    attach_enterprise_request_context_with_hooks(
        &state.enterprise_hooks,
        Some(state.request_admission_snapshot().global.capacity),
        crate::env_config::tuning().max_speech_requests_per_tenant,
        // Behind a trusted gateway the local principal is any holder of the
        // upstream key, not the install's owner.
        state.trusted_gateway_keys.is_empty(),
        req,
        next,
    )
    .await
}
