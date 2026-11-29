use axum::{
    extract::{Path, State},
    Extension, Json,
};
use izwi_core::{parse_model_variant, ModelVariant};
use izwi_hooks::{
    AuditCategory, AuditEvent, AuditOutcome, EnterpriseAction, HookMetadata, ResourceDescriptor,
    ResourceKind,
};
use serde::Serialize;
use tracing::warn;

use crate::{
    api::request_context::RequestContext,
    batch_runtime::{
        store::is_terminal_job_status,
        types::{JobStage, RuntimeArtifact, RuntimeJob, RuntimeJobKind, RuntimeJobStatus},
    },
    error::ApiError,
    speech_history_store::{SpeechHistoryProcessingStatus, SpeechRouteKind},
    state::AppState,
    tenancy::RecordScope,
    transcription_store::TranscriptionProcessingStatus,
};

#[derive(Debug, Serialize)]
pub struct RuntimeJobTraceResponse {
    pub job: RuntimeJob,
    pub stages: Vec<JobStage>,
    pub artifacts: Vec<RuntimeArtifact>,
}

#[derive(Debug, Serialize)]
pub struct RuntimeJobArtifactsResponse {
    pub job_id: String,
    pub artifacts: Vec<RuntimeArtifact>,
}

pub async fn get_job(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(job_id): Path<String>,
) -> Result<Json<RuntimeJobTraceResponse>, ApiError> {
    let job = load_owned_job(&state, &ctx, &job_id).await?;
    Ok(Json(job_trace(&state, job).await?))
}

pub async fn list_job_artifacts(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(job_id): Path<String>,
) -> Result<Json<RuntimeJobArtifactsResponse>, ApiError> {
    let job = load_owned_job(&state, &ctx, &job_id).await?;
    let artifacts = state
        .batch_runtime_store
        .list_artifacts_for_job(&job.id)
        .await
        .map_err(map_store_error)?;

    Ok(Json(RuntimeJobArtifactsResponse {
        job_id: job.id,
        artifacts,
    }))
}

pub async fn cancel_job(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(job_id): Path<String>,
) -> Result<Json<RuntimeJobTraceResponse>, ApiError> {
    let existing = load_owned_job(&state, &ctx, &job_id).await?;
    if is_terminal_job_status(existing.status) {
        return Err(ApiError::bad_request("Runtime job is already terminal"));
    }

    let cancelled = state
        .batch_runtime_store
        .cancel_job(&job_id, Some("Cancelled by API request".to_string()))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::bad_request("Runtime job is not cancellable"))?;
    record_job_audit(
        &state,
        Some(&ctx),
        &cancelled,
        "runtime_job.cancel",
        AuditOutcome::Success,
        None,
    )
    .await;

    Ok(Json(load_job_trace(&state, &job_id).await?))
}

pub async fn retry_job(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(job_id): Path<String>,
) -> Result<Json<RuntimeJobTraceResponse>, ApiError> {
    let existing = load_owned_job(&state, &ctx, &job_id).await?;
    if !matches!(existing.status, RuntimeJobStatus::Failed | RuntimeJobStatus::Cancelled) {
        return Err(ApiError::bad_request(
            "Runtime job can only be retried from failed or cancelled status",
        ));
    }

    let retried = state
        .batch_runtime_store
        .retry_job(&job_id)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::bad_request("Runtime job has no retryable stages"))?;
    update_route_projection_for_retry(&state, &ctx, &retried).await?;
    record_job_audit(
        &state,
        Some(&ctx),
        &retried,
        "runtime_job.retry",
        AuditOutcome::Success,
        None,
    )
    .await;

    Ok(Json(load_job_trace(&state, &job_id).await?))
}

/// Load a job in the caller's reach: its tenant's own, or any job for an
/// admin. Another tenant's job (including its `request_json`) answers the
/// same `404` as a missing one, before anything is cancelled or retried.
async fn load_owned_job(
    state: &AppState,
    ctx: &RequestContext,
    job_id: &str,
) -> Result<RuntimeJob, ApiError> {
    state
        .batch_runtime_store
        .get_job_in_reach(job_id, &RecordScope::reachable(ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Runtime job not found"))
}

pub(crate) async fn cancel_active_audio_jobs_for_model(
    state: &AppState,
    variant: ModelVariant,
) -> Result<usize, ApiError> {
    let mut cancelled = 0usize;

    for job_kind in [RuntimeJobKind::AsrTranscription, RuntimeJobKind::TtsSpeech] {
        let jobs = state
            .batch_runtime_store
            .list_active_jobs_by_kind(job_kind)
            .await
            .map_err(map_store_error)?;

        for job in jobs
            .into_iter()
            .filter(|job| runtime_job_targets_variant(job, variant))
        {
            let Some(_) = state
                .batch_runtime_store
                .cancel_job(
                    &job.id,
                    Some("Cancelled because the model is being unloaded".to_string()),
                )
                .await
                .map_err(map_store_error)?
            else {
                continue;
            };
            cancelled = cancelled.saturating_add(1);
        }
    }

    Ok(cancelled)
}

fn runtime_job_targets_variant(job: &RuntimeJob, variant: ModelVariant) -> bool {
    model_id_targets_variant(job.model_id.as_deref(), variant)
}

fn model_id_targets_variant(model_id: Option<&str>, variant: ModelVariant) -> bool {
    model_id.and_then(|model_id| parse_model_variant(model_id).ok()) == Some(variant)
}

async fn load_job_trace(
    state: &AppState,
    job_id: &str,
) -> Result<RuntimeJobTraceResponse, ApiError> {
    let job = state
        .batch_runtime_store
        .get_job(job_id)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Runtime job not found"))?;
    job_trace(state, job).await
}

async fn job_trace(
    state: &AppState,
    mut job: RuntimeJob,
) -> Result<RuntimeJobTraceResponse, ApiError> {
    // Who created the job is the server's own bookkeeping for the quota
    // hook, not something to show another principal of the tenant.
    if let Some(request) = job.request_json.as_object_mut() {
        request.remove("principal");
    }
    let stages = state
        .batch_runtime_store
        .list_stages_for_job(&job.id)
        .await
        .map_err(map_store_error)?;
    let artifacts = state
        .batch_runtime_store
        .list_artifacts_for_job(&job.id)
        .await
        .map_err(map_store_error)?;

    Ok(RuntimeJobTraceResponse {
        job,
        stages,
        artifacts,
    })
}

/// Put the record a retried job projects back to pending. The record is
/// the caller's job's, and is looked up in the caller's reach as well.
async fn update_route_projection_for_retry(
    state: &AppState,
    ctx: &RequestContext,
    job: &RuntimeJob,
) -> Result<(), ApiError> {
    match (
        job.job_kind,
        job.route_record_kind.as_deref(),
        job.route_record_id.as_deref(),
    ) {
        (
            RuntimeJobKind::AsrTranscription,
            Some("transcription" | "speaker_attributed_asr"),
            Some(record_id),
        ) => {
            let updated = state
                .transcription_store
                .update_processing_status(
                    record_id.to_string(),
                    TranscriptionProcessingStatus::Pending,
                    None,
                    &RecordScope::reachable(ctx),
                )
                .await
                .map_err(map_store_error)?;
            warn_if_projection_missing(updated.is_some(), job);
        }
        (RuntimeJobKind::TtsSpeech, Some(route_kind), Some(record_id)) => {
            let Some(route_kind) = parse_speech_route_kind(route_kind) else {
                return Ok(());
            };
            let updated = state
                .speech_history_store
                .update_processing_status(
                    route_kind,
                    record_id.to_string(),
                    SpeechHistoryProcessingStatus::Pending,
                    None,
                    &RecordScope::reachable(ctx),
                )
                .await
                .map_err(map_store_error)?;
            warn_if_projection_missing(updated.is_some(), job);
        }
        _ => {}
    }
    Ok(())
}

/// The tenant of the principal that created `job` (the snapshot durable
/// jobs keep in their request); `None` for a job stored before it was
/// kept, or created by a principal with no tenant.
fn job_owner_tenant(job: &RuntimeJob) -> Option<String> {
    job.request_json
        .pointer("/principal/tenant_id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

async fn record_job_audit(
    state: &AppState,
    context: Option<&RequestContext>,
    job: &RuntimeJob,
    action: &'static str,
    outcome: AuditOutcome,
    reason: Option<&str>,
) {
    let mut metadata = HookMetadata::new();
    metadata.insert("action".to_string(), action.to_string());
    metadata.insert(
        "job_kind".to_string(),
        job.job_kind.as_db_value().to_string(),
    );
    metadata.insert("status".to_string(), job.status.as_db_value().to_string());
    if let Some(route_record_kind) = &job.route_record_kind {
        metadata.insert("route_record_kind".to_string(), route_record_kind.clone());
    }
    if let Some(route_record_id) = &job.route_record_id {
        metadata.insert("route_record_id".to_string(), route_record_id.clone());
    }
    if let Some(reason) = reason {
        metadata.insert("reason".to_string(), reason.to_string());
    }

    let resource = ResourceDescriptor {
        kind: ResourceKind::DataRecord,
        id: Some(job.id.clone()),
        model_id: job.model_id.clone(),
        // The job's owner, not the caller: an admin acting on another
        // tenant's job audits that tenant.
        tenant_id: job_owner_tenant(job),
        attributes: metadata.clone(),
    };
    let event = AuditEvent {
        category: AuditCategory::Data,
        action: EnterpriseAction::Other(action.to_string()),
        outcome,
        principal: context.map(|ctx| ctx.principal.clone()),
        resource: Some(resource),
        correlation_id: context.map(|ctx| ctx.correlation_id.clone()),
        metadata,
    };

    if let Err(err) = state.enterprise_hooks.audit.record(event).await {
        warn!(error = %err, "Enterprise audit hook failed for runtime job action");
    }
}

fn parse_speech_route_kind(value: &str) -> Option<SpeechRouteKind> {
    match value {
        "text_to_speech" => Some(SpeechRouteKind::TextToSpeech),
        "voice_design" => Some(SpeechRouteKind::VoiceDesign),
        "voice_cloning" => Some(SpeechRouteKind::VoiceCloning),
        _ => None,
    }
}

fn warn_if_projection_missing(updated: bool, job: &RuntimeJob) {
    if !updated {
        warn!(
            job_id = %job.id,
            route_record_kind = ?job.route_record_kind,
            route_record_id = ?job.route_record_id,
            "Runtime job route projection record was not found"
        );
    }
}

fn map_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Batch runtime storage error")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unload_target_matching_accepts_asr_and_tts_model_ids() {
        assert!(model_id_targets_variant(
            Some("Qwen3-ASR-0.6B-GGUF"),
            ModelVariant::Qwen3Asr06BGguf,
        ));
        assert!(model_id_targets_variant(
            Some("Kokoro-82M"),
            ModelVariant::Kokoro82M,
        ));
        assert!(!model_id_targets_variant(
            Some("Kokoro-82M"),
            ModelVariant::Qwen3Asr06BGguf,
        ));
        assert!(!model_id_targets_variant(
            None,
            ModelVariant::Qwen3Asr06BGguf,
        ));
    }
}
