use axum::{
    extract::{Extension, State},
    Json,
};
use izwi_hooks::TenantScope;
use serde::{Deserialize, Serialize};

use crate::api::request_context::RequestContext;
use crate::error::{ApiError, ApiJson};
use crate::state::AppState;

#[derive(Debug, Serialize)]
pub struct UserPreferencesResponse {
    pub analytics_opt_in: bool,
}

#[derive(Debug, Deserialize)]
pub struct UpdateAnalyticsPreferenceRequest {
    pub opt_in: bool,
}

/// The install's preferences, which every caller reads.
pub async fn get_preferences(
    State(state): State<AppState>,
) -> Result<Json<UserPreferencesResponse>, ApiError> {
    let stored = state
        .onboarding_store
        .get_state(&TenantScope::anonymous())
        .await
        .map_err(map_store_error)?;

    Ok(Json(UserPreferencesResponse {
        analytics_opt_in: stored.analytics_opt_in,
    }))
}

/// Change the install's analytics choice: an admin's setting, so any other
/// caller gets `403`.
pub async fn update_analytics_preference(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    ApiJson(request): ApiJson<UpdateAnalyticsPreferenceRequest>,
) -> Result<Json<UserPreferencesResponse>, ApiError> {
    if !ctx.is_admin() {
        return Err(ApiError::forbidden(
            "Only an admin can change the install's analytics preference.",
        ));
    }
    let stored = state
        .onboarding_store
        .set_analytics_opt_in(request.opt_in)
        .await
        .map_err(map_store_error)?;

    Ok(Json(UserPreferencesResponse {
        analytics_opt_in: stored.analytics_opt_in,
    }))
}

fn map_store_error(err: anyhow::Error) -> ApiError {
    ApiError::internal(format!("Preferences storage error: {err}"))
}
