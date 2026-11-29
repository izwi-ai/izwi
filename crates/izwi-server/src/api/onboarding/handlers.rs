use axum::{
    extract::{Extension, State},
    Json,
};
use serde::Serialize;

use crate::api::request_context::RequestContext;
use crate::error::ApiError;
use crate::onboarding_store::OnboardingState;
use crate::state::AppState;
use crate::tenancy;

#[derive(Debug, Serialize)]
pub struct OnboardingStateResponse {
    pub completed: bool,
    pub completed_at: Option<u64>,
    pub analytics_opt_in: bool,
}

/// The caller's own first-run state; each tenant goes through setup once.
pub async fn get_onboarding_state(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
) -> Result<Json<OnboardingStateResponse>, ApiError> {
    let stored = state
        .onboarding_store
        .get_state(&tenancy::owner(&ctx))
        .await
        .map_err(map_store_error)?;
    Ok(Json(map_state(stored)))
}

pub async fn complete_onboarding(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
) -> Result<Json<OnboardingStateResponse>, ApiError> {
    let stored = state
        .onboarding_store
        .mark_completed(&tenancy::owner(&ctx))
        .await
        .map_err(map_store_error)?;
    Ok(Json(map_state(stored)))
}

/// Show the caller first-run setup on the next launch ("Run setup again").
pub async fn reset_onboarding(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
) -> Result<Json<OnboardingStateResponse>, ApiError> {
    let stored = state
        .onboarding_store
        .reset(&tenancy::owner(&ctx))
        .await
        .map_err(map_store_error)?;
    Ok(Json(map_state(stored)))
}

fn map_state(stored: OnboardingState) -> OnboardingStateResponse {
    OnboardingStateResponse {
        completed: stored.completed,
        completed_at: stored.completed_at,
        analytics_opt_in: stored.analytics_opt_in,
    }
}

fn map_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Onboarding storage error")
}
