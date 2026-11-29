use axum::{
    body::Body,
    extract::{Extension, Path, Query, State},
    http::header,
    response::Response,
    Json,
};
use serde::{Deserialize, Serialize};

use crate::api::request_context::RequestContext;
use crate::error::{ApiError, ApiJson};
use crate::state::AppState;
use crate::tenancy::{self, RecordScope};
use crate::voice_defaults::DEFAULT_VOICE_AGENT_SYSTEM_PROMPT;
use crate::voice_observation_store::VoiceObservation;
use crate::voice_store::{
    CreateVoiceSessionRequest as StoreCreateVoiceSessionRequest, VoiceProfile, VoiceSessionDetail,
    VoiceSessionSummary, VoiceTurnRecord,
};

#[derive(Debug, Deserialize)]
pub struct UpdateVoiceProfileRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub observational_memory_enabled: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct ListVoiceSessionsQuery {
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct CreateVoiceSessionApiRequest {
    #[serde(default)]
    pub profile_id: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct UpdateVoiceSessionRequest {
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub ended: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct ExportVoiceSessionQuery {
    #[serde(default)]
    pub format: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ListVoiceObservationsQuery {
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, serde::Serialize)]
pub struct VoiceProfileResponse {
    pub id: String,
    pub name: String,
    pub system_prompt: String,
    pub observational_memory_enabled: bool,
    pub created_at: u64,
    pub updated_at: u64,
    pub default_system_prompt: &'static str,
}

#[derive(Debug, Serialize)]
pub struct VoiceSessionExport<'a> {
    pub session: &'a VoiceSessionSummary,
    pub turns: &'a [VoiceTurnRecord],
    pub transcript: String,
}

#[derive(Debug, Serialize)]
pub struct VoiceToolServer {
    pub label: String,
    /// `stdio` (a local command) or `http`.
    pub transport: &'static str,
}

#[derive(Debug, Serialize)]
pub struct VoiceToolServersResponse {
    pub servers: Vec<VoiceToolServer>,
}

/// The MCP servers set up in this server's MCP servers file, which a voice
/// or Realtime session may use by naming a label. Commands, addresses and
/// credentials stay on the server.
pub async fn list_voice_tool_servers() -> Json<VoiceToolServersResponse> {
    let servers = crate::app::mcp::ConfiguredServers::shared()
        .list()
        .into_iter()
        .map(|(label, transport)| VoiceToolServer {
            label: label.to_string(),
            transport,
        })
        .collect();
    Json(VoiceToolServersResponse { servers })
}

/// The caller's own voice profile (each tenant has one).
pub async fn get_voice_profile(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
) -> Result<Json<VoiceProfileResponse>, ApiError> {
    let profile = state
        .voice_store
        .get_or_create_profile(&tenancy::owner(&ctx))
        .await
        .map_err(map_store_error)?;
    Ok(Json(map_profile_response(profile)))
}

pub async fn update_voice_profile(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    ApiJson(req): ApiJson<UpdateVoiceProfileRequest>,
) -> Result<Json<VoiceProfileResponse>, ApiError> {
    let profile = state
        .voice_store
        .update_profile(
            &tenancy::owner(&ctx),
            req.name,
            req.system_prompt,
            req.observational_memory_enabled,
        )
        .await
        .map_err(map_store_error)?;
    Ok(Json(map_profile_response(profile)))
}

pub async fn list_voice_sessions(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Query(query): Query<ListVoiceSessionsQuery>,
    Query(listing): Query<crate::tenancy::TenantScopeFilter>,
) -> Result<axum::response::Response, ApiError> {
    let listing = crate::tenancy::list_scope(&ctx, listing.tenant_scope.as_deref())?;
    let sessions = state
        .voice_store
        .list_sessions(query.limit.unwrap_or(25).clamp(1, 100), &listing.scope)
        .await
        .map_err(map_store_error)?;
    crate::tenancy::list_response(&state, &listing, &["voice_sessions"], "", sessions).await
}

/// A session on the caller's profile; a `profile_id` that names any other
/// profile is not found.
pub async fn create_voice_session(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    ApiJson(req): ApiJson<CreateVoiceSessionApiRequest>,
) -> Result<Json<VoiceSessionDetail>, ApiError> {
    let owner = tenancy::owner(&ctx);
    let profile = state
        .voice_store
        .get_or_create_profile(&owner)
        .await
        .map_err(map_store_error)?;
    if req
        .profile_id
        .is_some_and(|profile_id| profile_id != profile.id)
    {
        return Err(ApiError::not_found("Voice profile not found"));
    }
    let mode = req.mode.unwrap_or_else(|| "modular".to_string());
    let system_prompt = req
        .system_prompt
        .unwrap_or_else(|| profile.system_prompt.clone());

    let expiry = crate::tenant_data::retention::expiry_on_create(
        &state,
        &owner,
        &crate::tenant_data::retention::VOICE_SESSION,
    )
    .await?;
    let session = state
        .voice_store
        .create_session(
            StoreCreateVoiceSessionRequest {
                profile_id: profile.id,
                mode,
                system_prompt,
            },
            &owner,
        )
        .await
        .map_err(map_store_error)?;
    crate::tenant_data::retention::apply(
        &state,
        &crate::tenant_data::retention::VOICE_SESSION,
        &session.id,
        expiry,
    )
    .await;
    let detail = state
        .voice_store
        .get_session(session.id, &RecordScope::Tenant(owner))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Voice session not found"))?;
    Ok(Json(detail))
}

/// What the caller's voice profile remembers about it.
pub async fn list_voice_observations(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Query(query): Query<ListVoiceObservationsQuery>,
) -> Result<Json<Vec<VoiceObservation>>, ApiError> {
    let owner = tenancy::owner(&ctx);
    let profile = state
        .voice_store
        .get_or_create_profile(&owner)
        .await
        .map_err(map_store_error)?;
    let observations = state
        .voice_observation_store
        .list_active(
            profile.id,
            query.limit.unwrap_or(25).clamp(1, 100),
            &RecordScope::Tenant(owner),
        )
        .await
        .map_err(map_observation_store_error)?;
    Ok(Json(observations))
}

/// Forget one of the caller's profile's observations; any other is not
/// found.
pub async fn delete_voice_observation(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(observation_id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let owner = tenancy::owner(&ctx);
    let profile = state
        .voice_store
        .get_or_create_profile(&owner)
        .await
        .map_err(map_store_error)?;
    let deleted = state
        .voice_observation_store
        .forget_observation(
            observation_id.clone(),
            profile.id,
            &RecordScope::Tenant(owner),
        )
        .await
        .map_err(map_observation_store_error)?;
    if !deleted {
        return Err(ApiError::not_found("Voice observation not found"));
    }
    Ok(Json(serde_json::json!({
        "id": observation_id,
        "deleted": true,
    })))
}

pub async fn clear_voice_observations(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let owner = tenancy::owner(&ctx);
    let profile = state
        .voice_store
        .get_or_create_profile(&owner)
        .await
        .map_err(map_store_error)?;
    let cleared = state
        .voice_observation_store
        .clear_profile(profile.id, &RecordScope::Tenant(owner))
        .await
        .map_err(map_observation_store_error)?;
    Ok(Json(serde_json::json!({
        "cleared": cleared,
    })))
}

pub async fn get_voice_session(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(session_id): Path<String>,
) -> Result<Json<VoiceSessionDetail>, ApiError> {
    let session = state
        .voice_store
        .get_session(session_id, &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Voice session not found"))?;
    Ok(Json(session))
}

pub async fn list_voice_session_turns(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(session_id): Path<String>,
) -> Result<Json<Vec<VoiceTurnRecord>>, ApiError> {
    let turns = state
        .voice_store
        .list_turns(session_id, &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Voice session not found"))?;
    Ok(Json(turns))
}

pub async fn update_voice_session(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(session_id): Path<String>,
    ApiJson(req): ApiJson<UpdateVoiceSessionRequest>,
) -> Result<Json<VoiceSessionDetail>, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    if let Some(system_prompt) = req.system_prompt {
        if system_prompt.trim().is_empty() {
            return Err(ApiError::bad_request(
                "Voice session system_prompt cannot be empty",
            ));
        }
        let updated = state
            .voice_store
            .update_session_system_prompt(session_id.clone(), system_prompt, &scope)
            .await
            .map_err(map_store_error)?;
        if !updated {
            return Err(ApiError::not_found("Voice session not found"));
        }
    }

    if let Some(ended) = req.ended {
        if !ended {
            return Err(ApiError::bad_request(
                "Voice sessions can only be ended through this endpoint",
            ));
        }
        let updated = state
            .voice_store
            .end_session(session_id.clone(), &scope)
            .await
            .map_err(map_store_error)?;
        if !updated {
            return Err(ApiError::not_found("Voice session not found"));
        }
    }

    let session = state
        .voice_store
        .get_session(session_id, &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Voice session not found"))?;
    Ok(Json(session))
}

pub async fn end_voice_session(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(session_id): Path<String>,
) -> Result<Json<VoiceSessionDetail>, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    let updated = state
        .voice_store
        .end_session(session_id.clone(), &scope)
        .await
        .map_err(map_store_error)?;
    if !updated {
        return Err(ApiError::not_found("Voice session not found"));
    }

    let session = state
        .voice_store
        .get_session(session_id, &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Voice session not found"))?;
    Ok(Json(session))
}

pub async fn export_voice_session(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(session_id): Path<String>,
    Query(query): Query<ExportVoiceSessionQuery>,
) -> Result<Response<Body>, ApiError> {
    let session = state
        .voice_store
        .get_session(session_id, &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Voice session not found"))?;
    let format = query
        .format
        .as_deref()
        .unwrap_or("json")
        .to_ascii_lowercase();
    let transcript = format_voice_session_transcript(&session);

    match format.as_str() {
        "json" => json_response(&VoiceSessionExport {
            session: &session.session,
            turns: &session.turns,
            transcript,
        }),
        "text" | "txt" => Response::builder()
            .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
            .body(Body::from(transcript))
            .map_err(|err| ApiError::internal(format!("Failed building export response: {err}"))),
        _ => Err(ApiError::bad_request(
            "Unsupported voice session export format. Supported: json, text",
        )),
    }
}

pub async fn delete_voice_session(
    State(state): State<AppState>,
    Path(session_id): Path<String>,
    Extension(ctx): Extension<RequestContext>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    let deleted = state
        .voice_store
        .delete_session(session_id.clone(), &scope)
        .await
        .map_err(map_store_error)?;
    if !deleted {
        return Err(ApiError::not_found("Voice session not found"));
    }
    // The agent's memory of the session goes with it, as far as the caller
    // reaches.
    state
        .chat_store
        .delete_voice_threads(session_id.clone(), &scope)
        .await
        .map_err(map_store_error)?;
    Ok(Json(serde_json::json!({
        "id": session_id,
        "deleted": true,
    })))
}

fn map_profile_response(profile: VoiceProfile) -> VoiceProfileResponse {
    VoiceProfileResponse {
        id: profile.id,
        name: profile.name,
        system_prompt: profile.system_prompt,
        observational_memory_enabled: profile.observational_memory_enabled,
        created_at: profile.created_at,
        updated_at: profile.updated_at,
        default_system_prompt: DEFAULT_VOICE_AGENT_SYSTEM_PROMPT,
    }
}

fn json_response<T: Serialize>(body: &T) -> Result<Response<Body>, ApiError> {
    let body = serde_json::to_string(body)
        .map_err(|err| ApiError::internal(format!("Failed serializing JSON response: {err}")))?;
    Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .map_err(|err| ApiError::internal(format!("Failed building JSON response: {err}")))
}

fn format_voice_session_transcript(detail: &VoiceSessionDetail) -> String {
    let mut lines = Vec::new();
    lines.push(format!("Voice session {}", detail.session.id));

    for turn in &detail.turns {
        if let Some(user_text) = turn.user_text.as_deref().filter(|text| !text.is_empty()) {
            lines.push(format!("User: {user_text}"));
        }
        if let Some(assistant_text) = turn
            .assistant_text
            .as_deref()
            .filter(|text| !text.is_empty())
        {
            lines.push(format!("Assistant: {assistant_text}"));
        }
    }

    lines.join("\n")
}

fn map_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Voice storage error")
}

fn map_observation_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Voice memory storage error")
}
