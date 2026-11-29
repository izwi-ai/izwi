use axum::{
    body::Body,
    extract::{Extension, Multipart, Path, Query, Request, State},
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json, RequestExt,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::api::audio_payload::{
    decode_audio_payload_canonical_with_diagnostics, decode_base64_audio_payload,
    read_multipart_audio_base64_payload, read_multipart_audio_file_payload,
};
use crate::api::pagination::{encode_cursor, CursorPagination, CursorPaginationQuery};
use crate::api::request_context::{InferenceCheck, InferenceUsage, RequestContext, UsageReporter};
use crate::diarization_store::{
    CompleteDiarizationRecord, DiarizationProcessingStatus, DiarizationRecord,
    DiarizationRecordListCursor, DiarizationRecordSummary, DiarizationSegmentRecord,
    DiarizationStore, DiarizationSummaryStatus, DiarizationUtteranceRecord, DiarizationWordRecord,
    NewDiarizationRecord, StoredDiarizationAudio, UpdateDiarizationSummary,
};
use crate::error::{core_api_error, ApiError, ApiJson};
use crate::state::AppState;
use crate::tenancy::{self, RecordScope};
use izwi_core::{
    parse_model_variant, resolve_diarization_asr_model_variant, resolve_diarization_llm_variant,
    resolve_diarization_model_variant, resolve_diarization_model_variant_strict,
    validate_diarization_speaker_limits, DiarizationConfig, DiarizationPipelineOptions,
    DiarizationTranscriptResult, JobCancellation, ModelVariant, RuntimeService, WorkloadClass,
};
use izwi_hooks::TenantScope;
use tracing::{info, info_span, warn, Instrument};

use super::AUDIO_UPLOAD_LIMIT_BYTES;
use crate::api::speech_text_upload::{multipart_upload_error, resolve_source_audio_mime_type};
use crate::api::summary::{
    spawn_summary_generation, truncate_summary_error, SummaryJob, SummaryKind,
    DEFAULT_SUMMARY_MODEL,
};

const HISTORY_LIST_LIMIT: usize = 200;

#[derive(Debug, Serialize)]
pub struct DiarizationRecordListResponse {
    pub records: Vec<DiarizationRecordSummary>,
    pub pagination: CursorPagination,
}

#[derive(Debug, Serialize)]
pub struct DeleteDiarizationRecordResponse {
    pub id: String,
    pub deleted: bool,
}

#[derive(Debug, Deserialize)]
pub struct UpdateDiarizationRecordRequest {
    #[serde(default)]
    pub speaker_name_overrides: BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
pub struct RerunDiarizationRecordRequest {
    #[serde(default)]
    pub min_speakers: Option<usize>,
    #[serde(default)]
    pub max_speakers: Option<usize>,
    #[serde(default)]
    pub min_speech_duration_ms: Option<f64>,
    #[serde(default)]
    pub min_silence_duration_ms: Option<f64>,
    /// Defaults to whether the source record asked for a summary.
    #[serde(default)]
    pub generate_summary: Option<bool>,
    /// Defaults to the source record's language hint.
    #[serde(default)]
    pub language: Option<String>,
    /// Defaults to the source record's VAD gate.
    #[serde(default)]
    pub vad_gate: Option<bool>,
}

#[derive(Debug, Default)]
struct ParsedDiarizationCreateRequest {
    audio_bytes: Vec<u8>,
    /// The upload as canonical 16 kHz mono samples, decoded once when the
    /// request was validated (PIPE-14); a rerun has none and decodes the
    /// stored audio in the pipeline.
    decoded_samples: Option<Vec<f32>>,
    audio_mime_type: Option<String>,
    audio_filename: Option<String>,
    model_id: Option<String>,
    asr_model_id: Option<String>,
    aligner_model_id: Option<String>,
    llm_model_id: Option<String>,
    min_speakers: Option<usize>,
    max_speakers: Option<usize>,
    min_speech_duration_ms: Option<f64>,
    min_silence_duration_ms: Option<f64>,
    /// Summarize the transcript with the pipeline LLM once it is ready (D6).
    generate_summary: bool,
    /// ASR language hint; `None` detects the language per chunk.
    language: Option<String>,
    /// Clip Sortformer segments to VAD speech; `None` keeps the default.
    vad_gate: Option<bool>,
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct JsonCreateRequest {
    audio_base64: String,
    #[serde(default, alias = "model", alias = "diarization_model")]
    model_id: Option<String>,
    #[serde(default, alias = "asr_model")]
    asr_model_id: Option<String>,
    #[serde(default, alias = "aligner_model")]
    aligner_model_id: Option<String>,
    #[serde(default, alias = "llm_model")]
    llm_model_id: Option<String>,
    #[serde(default)]
    min_speakers: Option<usize>,
    #[serde(default)]
    max_speakers: Option<usize>,
    #[serde(default)]
    min_speech_duration_ms: Option<f64>,
    #[serde(default)]
    min_silence_duration_ms: Option<f64>,
    #[serde(default)]
    generate_summary: Option<bool>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    vad_gate: Option<bool>,
    #[serde(default)]
    audio_mime_type: Option<String>,
    #[serde(default)]
    audio_filename: Option<String>,
    #[serde(default)]
    stream: Option<bool>,
}

pub async fn list_records(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Query(query): Query<CursorPaginationQuery>,
    Query(listing): Query<crate::tenancy::TenantScopeFilter>,
) -> Result<axum::response::Response, ApiError> {
    let listing = crate::tenancy::list_scope(&ctx, listing.tenant_scope.as_deref())?;
    let limit = query.resolved_limit(HISTORY_LIST_LIMIT, 500);
    let cursor = query.decode_cursor::<DiarizationRecordListCursor>()?;
    let (records, next_cursor) = state
        .diarization_store
        .list_records_page(limit, cursor, &listing.scope)
        .await
        .map_err(map_store_error)?;

    let has_more = next_cursor.is_some();
    crate::tenancy::list_response(
        &state,
        &listing,
        &["diarization_records"],
        "records",
        DiarizationRecordListResponse {
            records,
            pagination: CursorPagination {
                next_cursor: next_cursor.map(|value| encode_cursor(&value)),
                has_more,
                limit,
            },
        },
    )
    .await
}

pub async fn get_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Json<DiarizationRecord>, ApiError> {
    let record = state
        .diarization_store
        .get_record(record_id, &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Diarization record not found"))?;

    Ok(Json(record))
}

pub async fn get_record_audio(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Response, ApiError> {
    let audio = state
        .diarization_store
        .get_audio(record_id, &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Diarization audio not found"))?;

    Ok(audio_response(audio))
}

pub async fn delete_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Json<DeleteDiarizationRecordResponse>, ApiError> {
    let deleted = state
        .diarization_store
        .delete_record(record_id.clone(), &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?;

    if !deleted {
        return Err(ApiError::not_found("Diarization record not found"));
    }
    // A run still in progress stops instead of working on for a record that
    // no longer exists.
    state.diarization_jobs.cancel(&record_id);

    Ok(Json(DeleteDiarizationRecordResponse {
        id: record_id,
        deleted: true,
    }))
}

pub async fn update_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
    ApiJson(req): ApiJson<UpdateDiarizationRecordRequest>,
) -> Result<Json<DiarizationRecord>, ApiError> {
    let updated = state
        .diarization_store
        .update_speaker_name_overrides(
            record_id,
            req.speaker_name_overrides,
            &RecordScope::reachable(&ctx),
        )
        .await
        .map_err(map_store_error)?;

    let record = updated.ok_or_else(|| ApiError::not_found("Diarization record not found"))?;
    Ok(Json(record))
}

/// Diarize a record's audio again as a new record, which belongs to the
/// source record's owner whoever reran it.
pub async fn rerun_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
    ApiJson(req): ApiJson<RerunDiarizationRecordRequest>,
) -> Result<Response, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    let source_record = state
        .diarization_store
        .get_record(record_id.clone(), &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Diarization record not found"))?;
    let source_audio = state
        .diarization_store
        .get_audio(record_id, &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Diarization audio not found"))?;
    let owner = TenantScope::parse(&source_record.tenant_scope)
        .ok_or_else(|| ApiError::internal("Diarization record has an invalid tenant scope"))?;

    let mut rerun_request = build_rerun_create_request(&source_record, source_audio, req);
    crate::usage::govern_inference(
        &state,
        &ctx,
        diarization_check(&rerun_request, source_record.duration_secs),
    )
    .await?;
    let placeholder = create_pending_record(&state, &mut rerun_request, &owner).await?;
    spawn_diarization_processing_task(
        state.clone(),
        state.request_timeout_secs,
        placeholder.id.clone(),
        rerun_request,
        ctx.usage_reporter(&state.enterprise_hooks),
    );

    Ok((StatusCode::ACCEPTED, Json(placeholder)).into_response())
}

pub async fn cancel_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Json<DiarizationRecord>, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    let existing = state
        .diarization_store
        .get_record(record_id.clone(), &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Diarization record not found"))?;

    if existing.processing_status != DiarizationProcessingStatus::Pending
        && existing.processing_status != DiarizationProcessingStatus::Processing
    {
        return Ok(Json(existing));
    }

    let cancelled = state
        .diarization_store
        .update_processing_status(
            record_id.clone(),
            DiarizationProcessingStatus::Failed,
            Some("Cancelled by user.".to_string()),
            &scope,
        )
        .await
        .map_err(map_store_error)?;
    let Some(cancelled) = cancelled else {
        // It finished since it was read: report that outcome instead.
        let current = state
            .diarization_store
            .get_record(record_id, &scope)
            .await
            .map_err(map_store_error)?
            .ok_or_else(|| ApiError::not_found("Diarization record not found"))?;
        return Ok(Json(current));
    };
    // The record says why it stopped; now stop the pipeline (PIPE-7).
    state.diarization_jobs.cancel(&record_id);

    Ok(Json(cancelled))
}

pub async fn create_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    req: Request,
) -> Result<Response, ApiError> {
    let mut parsed = parse_create_request(req).await?;

    if parsed.stream {
        return Err(ApiError::bad_request(
            "Streaming diarization is not supported on persisted diarization resources",
        ));
    }

    let audio_seconds = parsed
        .decoded_samples
        .as_ref()
        .map(|samples| samples.len() as f64 / 16_000.0);
    crate::usage::govern_inference(&state, &ctx, diarization_check(&parsed, audio_seconds)).await?;
    let placeholder = create_pending_record(&state, &mut parsed, &tenancy::owner(&ctx)).await?;
    spawn_diarization_processing_task(
        state.clone(),
        state.request_timeout_secs,
        placeholder.id.clone(),
        parsed,
        ctx.usage_reporter(&state.enterprise_hooks),
    );

    Ok((StatusCode::ACCEPTED, Json(placeholder)).into_response())
}

pub async fn regenerate_summary(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Json<DiarizationRecord>, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    let existing = state
        .diarization_store
        .get_record(record_id.clone(), &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Diarization record not found"))?;
    let record = state
        .diarization_store
        .update_summary(
            record_id,
            UpdateDiarizationSummary {
                status: DiarizationSummaryStatus::Pending,
                model_id: Some(summary_model_id(existing.llm_model_id.as_deref())),
                text: None,
                error: None,
                updated_at: None,
            },
            &scope,
        )
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Diarization record not found"))?;

    maybe_spawn_summary_generation(
        state.clone(),
        state.request_timeout_secs,
        &record,
        ctx.usage_reporter(&state.enterprise_hooks),
    );

    Ok(Json(record))
}

async fn create_pending_record(
    state: &AppState,
    parsed: &mut ParsedDiarizationCreateRequest,
    owner: &TenantScope,
) -> Result<DiarizationRecord, ApiError> {
    reject_granite_diarization_model(parsed.model_id.as_deref())?;
    validate_diarization_model_id(parsed.model_id.as_deref())?;
    reject_pipeline_models_for_one_model_diarization(parsed)?;
    resolve_pipeline_model_ids(parsed)?;
    validate_speaker_bounds(
        parsed.model_id.as_deref(),
        parsed.min_speakers,
        parsed.max_speakers,
    )?;

    let expiry = crate::tenant_data::retention::expiry_on_create(
        &state,
        owner,
        &crate::tenant_data::retention::DIARIZATION,
    )
    .await?;
    let record = state
        .diarization_store
        .create_record(
            NewDiarizationRecord {
                model_id: parsed.model_id.clone(),
                asr_model_id: parsed.asr_model_id.clone(),
                aligner_model_id: parsed.aligner_model_id.clone(),
                llm_model_id: parsed.llm_model_id.clone(),
                processing_status: DiarizationProcessingStatus::Pending,
                processing_error: None,
                min_speakers: parsed.min_speakers,
                max_speakers: parsed.max_speakers,
                min_speech_duration_ms: parsed.min_speech_duration_ms,
                min_silence_duration_ms: parsed.min_silence_duration_ms,
                language: parsed.language.clone(),
                vad_gate: parsed.vad_gate,
                processing_time_ms: 0.0,
                duration_secs: None,
                rtf: None,
                speaker_count: 0,
                alignment_coverage: None,
                unattributed_words: 0,
                asr_text: String::new(),
                raw_transcript: String::new(),
                transcript: String::new(),
                summary_status: DiarizationSummaryStatus::NotRequested,
                summary_model_id: None,
                summary_text: None,
                summary_error: None,
                summary_updated_at: None,
                segments: Vec::new(),
                words: Vec::new(),
                utterances: Vec::new(),
                speaker_name_overrides: BTreeMap::new(),
                audio_mime_type: resolve_source_audio_mime_type(
                    parsed.audio_mime_type.as_deref(),
                    parsed.audio_filename.as_deref(),
                ),
                audio_filename: parsed.audio_filename.clone(),
                audio_bytes: std::mem::take(&mut parsed.audio_bytes),
            },
            owner,
        )
        .await
        .map_err(map_store_error)?;
    crate::tenant_data::retention::apply(
        &state,
        &crate::tenant_data::retention::DIARIZATION,
        &record.id,
        expiry,
    )
    .await;
    Ok(record)
}

fn reject_granite_diarization_model(model_id: Option<&str>) -> Result<(), ApiError> {
    let Some(raw_model_id) = model_id else {
        return Ok(());
    };
    let Ok(variant) = parse_model_variant(raw_model_id) else {
        return Ok(());
    };
    if variant == ModelVariant::GraniteSpeech412BPlus {
        return Err(ApiError::bad_request(
            "Granite-Speech-4.1-2B-Plus is a speaker-attributed ASR model, not a diarization model. Use `job_kind=speaker_attributed_asr` to preserve Granite's speaker-turn transcript.",
        ));
    }
    Ok(())
}

/// A model that diarizes on its own (Nemotron 3.5 Transcribe) runs no
/// pipeline: an ASR or aligner id beside it would be silently ignored, so it
/// is refused.
fn reject_pipeline_models_for_one_model_diarization(
    parsed: &ParsedDiarizationCreateRequest,
) -> Result<(), ApiError> {
    let Some(variant) = parsed
        .model_id
        .as_deref()
        .and_then(|raw| parse_model_variant(raw).ok())
        .filter(ModelVariant::diarizes_in_one_model)
    else {
        return Ok(());
    };
    if parsed.asr_model_id.is_some() || parsed.aligner_model_id.is_some() {
        return Err(ApiError::bad_request(format!(
            "{variant} diarizes on its own; omit `asr_model` and `aligner_model`."
        )));
    }
    Ok(())
}

/// An explicitly provided diarization model id is the source of truth: reject
/// ids that do not resolve to a diarization variant instead of silently
/// falling back to the legacy default. A missing id keeps the documented
/// server-side default.
fn validate_diarization_model_id(model_id: Option<&str>) -> Result<(), ApiError> {
    let Some(raw_model_id) = model_id else {
        return Ok(());
    };
    resolve_diarization_model_variant_strict(raw_model_id)
        .map_err(ApiError::bad_request)
        .map(|_| ())
}

/// Explicit pipeline ASR and aligner ids are the source of truth as well:
/// reject ids the pipeline cannot run before the job starts (instead of
/// failing it after diarization or silently using the default), and persist
/// the resolved catalog ids. Missing ids keep the server-side defaults.
fn resolve_pipeline_model_ids(parsed: &mut ParsedDiarizationCreateRequest) -> Result<(), ApiError> {
    if let Some(raw) = parsed.asr_model_id.as_deref() {
        let variant =
            resolve_diarization_asr_model_variant(Some(raw)).map_err(ApiError::bad_request)?;
        parsed.asr_model_id = Some(variant.dir_name().to_string());
    }
    if let Some(raw) = parsed.aligner_model_id.as_deref() {
        let variant = match parse_model_variant(raw) {
            Ok(variant) if variant.is_forced_aligner() => variant,
            // A removed aligner is refused with its replacement named.
            Err(error) if error.removed_variant().is_some() => {
                return Err(ApiError::bad_request(error.to_string()));
            }
            _ => {
                return Err(ApiError::bad_request(format!(
                    "Model '{raw}' is not a forced aligner model."
                )));
            }
        };
        parsed.aligner_model_id = Some(variant.dir_name().to_string());
    }
    if let Some(raw) = parsed.llm_model_id.as_deref() {
        let variant = resolve_diarization_llm_variant(Some(raw)).map_err(|_| {
            ApiError::bad_request(format!(
                "Model '{raw}' is not a chat model for diarization summaries."
            ))
        })?;
        parsed.llm_model_id = Some(variant.dir_name().to_string());
    }
    Ok(())
}

#[derive(Debug)]
struct GeneratedDiarizationArtifacts {
    duration_secs: f64,
    processing_time_ms: f64,
    rtf: Option<f64>,
    speaker_count: usize,
    alignment_coverage: Option<f64>,
    unattributed_words: usize,
    asr_text: String,
    raw_transcript: String,
    transcript: String,
    warnings: Vec<String>,
    summary_status: DiarizationSummaryStatus,
    summary_model_id: Option<String>,
    segments: Vec<DiarizationSegmentRecord>,
    words: Vec<DiarizationWordRecord>,
    utterances: Vec<DiarizationUtteranceRecord>,
}

/// What a diarization asks the quota hook for.
fn diarization_check(
    parsed: &ParsedDiarizationCreateRequest,
    audio_seconds: Option<f64>,
) -> InferenceCheck {
    InferenceCheck::audio(
        izwi_hooks::usage_keys::route_class::DIARIZATION,
        resolve_diarization_model_variant(parsed.model_id.as_deref()).dir_name(),
        audio_seconds,
    )
}

/// Diarize a pending record in the background. What it used is committed
/// to the quota hook for `usage`'s principal, the caller that asked for it,
/// once the record is complete.
fn spawn_diarization_processing_task(
    state: AppState,
    request_timeout_secs: u64,
    record_id: String,
    parsed: ParsedDiarizationCreateRequest,
    usage: UsageReporter,
) {
    let correlation_id = Some(usage.correlation_id().to_string());
    // The job outlives its request's span: carry the ids into its own logs.
    let span = diarization_job_span(&record_id, correlation_id.as_deref());
    let task = async move {
        let runtime = state.runtime.clone();
        let diarization_store = state.diarization_store.clone();
        // Registered before the record turns processing, so a cancel either
        // finds this job or has already made the record terminal.
        let job = state.diarization_jobs.register(&record_id);
        // The task works on the record it was started for, by id.
        let started = diarization_store
            .update_processing_status(
                record_id.clone(),
                DiarizationProcessingStatus::Processing,
                None,
                &RecordScope::All,
            )
            .await;
        if matches!(started, Ok(None)) {
            // Cancelled (or deleted) before it started.
            return;
        }

        let mut parsed = parsed;
        // A create hands over the samples its validation decoded; a rerun
        // reads the stored upload, which the pipeline decodes (PIPE-14).
        let audio = match parsed.decoded_samples.take() {
            Some(samples) => Ok(Some(JobAudio::Samples(samples))),
            None => diarization_store
                .get_audio(record_id.clone(), &RecordScope::All)
                .await
                .map(|audio| audio.map(|audio| JobAudio::Encoded(audio.audio_bytes))),
        };
        let audio = match audio {
            Ok(Some(audio)) => audio,
            Ok(None) => {
                let _ = diarization_store
                    .update_processing_status(
                        record_id,
                        DiarizationProcessingStatus::Failed,
                        Some("Diarization audio payload not found".to_string()),
                        &RecordScope::All,
                    )
                    .await;
                return;
            }
            Err(err) => {
                let _ = diarization_store
                    .update_processing_status(
                        record_id,
                        DiarizationProcessingStatus::Failed,
                        Some(format!("Failed to read diarization audio payload: {err}")),
                        &RecordScope::All,
                    )
                    .await;
                return;
            }
        };

        match generate_diarization_artifacts(
            &state,
            runtime.clone(),
            audio,
            &parsed,
            job.cancellation(),
            correlation_id.as_deref(),
        )
        .await
        {
            Ok(artifacts) => {
                match diarization_store
                    .complete_record(
                        record_id.clone(),
                        CompleteDiarizationRecord {
                            model_id: parsed.model_id,
                            asr_model_id: parsed.asr_model_id,
                            aligner_model_id: parsed.aligner_model_id,
                            llm_model_id: parsed.llm_model_id,
                            min_speakers: parsed.min_speakers,
                            max_speakers: parsed.max_speakers,
                            min_speech_duration_ms: parsed.min_speech_duration_ms,
                            min_silence_duration_ms: parsed.min_silence_duration_ms,
                            processing_time_ms: artifacts.processing_time_ms,
                            duration_secs: Some(artifacts.duration_secs),
                            rtf: artifacts.rtf,
                            speaker_count: artifacts.speaker_count,
                            alignment_coverage: artifacts.alignment_coverage,
                            unattributed_words: artifacts.unattributed_words,
                            asr_text: artifacts.asr_text,
                            raw_transcript: artifacts.raw_transcript,
                            transcript: artifacts.transcript,
                            warnings: artifacts.warnings,
                            summary_status: artifacts.summary_status,
                            summary_model_id: artifacts.summary_model_id,
                            summary_text: None,
                            summary_error: None,
                            summary_updated_at: None,
                            segments: artifacts.segments,
                            words: artifacts.words,
                            utterances: artifacts.utterances,
                        },
                    )
                    .await
                {
                    Ok(Some(record)) => {
                        usage.commit(
                            &InferenceUsage::untokenized(
                                izwi_hooks::usage_keys::route_class::DIARIZATION,
                                resolve_diarization_model_variant(record.model_id.as_deref())
                                    .dir_name(),
                            )
                            .with_audio_input(record.duration_secs.unwrap_or_default()),
                        );
                        maybe_spawn_summary_generation(
                            state.clone(),
                            request_timeout_secs,
                            &record,
                            usage,
                        );
                    }
                    Ok(None) => {}
                    Err(err) => {
                        let _ = diarization_store
                            .update_processing_status(
                                record_id,
                                DiarizationProcessingStatus::Failed,
                                Some(format!("Failed to save diarization record: {err}")),
                                &RecordScope::All,
                            )
                            .await;
                    }
                }
            }
            Err(_) if job.cancellation().is_cancelled() => {
                // The record already says "Cancelled by user.".
                info!(record_id = %record_id, "diarization pipeline cancelled");
            }
            Err(err) => {
                // The record carries the error, but operators debug from the
                // server log: surface every terminal pipeline failure here.
                warn!(
                    record_id = %record_id,
                    model = parsed.model_id.as_deref().unwrap_or("default"),
                    error = %err.message,
                    "diarization pipeline failed"
                );
                let _ = diarization_store
                    .update_processing_status(
                        record_id,
                        DiarizationProcessingStatus::Failed,
                        Some(err.message),
                        &RecordScope::All,
                    )
                    .await;
            }
        }
    };
    tokio::spawn(task.instrument(span));
}

/// The span of one diarization job's processing, so its pipeline logs carry
/// the record and the request's correlation id (PIPE-18).
fn diarization_job_span(record_id: &str, correlation_id: Option<&str>) -> tracing::Span {
    info_span!(
        "diarization_job",
        record_id = %record_id,
        correlation_id = correlation_id.unwrap_or("-")
    )
}

/// The audio a diarization job runs on.
enum JobAudio {
    /// Canonical 16 kHz mono samples, already decoded.
    Samples(Vec<f32>),
    /// A stored upload the pipeline decodes.
    Encoded(Vec<u8>),
}

async fn generate_diarization_artifacts(
    state: &AppState,
    runtime: Arc<RuntimeService>,
    audio: JobAudio,
    parsed: &ParsedDiarizationCreateRequest,
    cancellation: &JobCancellation,
    _correlation_id: Option<&str>,
) -> Result<GeneratedDiarizationArtifacts, ApiError> {
    let _permit = state.acquire_workload_permit(WorkloadClass::Online).await;
    let started = Instant::now();
    let (model_id, asr_model_id, aligner_model_id) = (
        parsed.model_id.as_deref(),
        parsed.asr_model_id.as_deref(),
        parsed.aligner_model_id.as_deref(),
    );
    let config = DiarizationConfig {
        min_speakers: parsed.min_speakers,
        max_speakers: parsed.max_speakers,
        min_speech_duration_ms: parsed.min_speech_duration_ms.map(|v| v as f32),
        min_silence_duration_ms: parsed.min_silence_duration_ms.map(|v| v as f32),
        vad_gate: parsed.vad_gate,
    };
    let options = DiarizationPipelineOptions {
        language: parsed.language.clone(),
        cancellation: cancellation.clone(),
    };
    // Keep diarization processing unbounded by wall-clock timeout so valid
    // long jobs can finish and persist successfully.
    let output = match audio {
        JobAudio::Samples(samples) => runtime
            .diarize_with_transcript_samples(
                samples,
                model_id,
                asr_model_id,
                aligner_model_id,
                &config,
                &options,
            )
            .await
            .map_err(core_api_error)?,
        JobAudio::Encoded(bytes) => runtime
            .diarize_with_transcript_bytes(
                &bytes,
                model_id,
                asr_model_id,
                aligner_model_id,
                &config,
                &options,
            )
            .await
            .map_err(core_api_error)?,
    };

    Ok(diarization_artifacts(
        output,
        started.elapsed().as_secs_f64() * 1000.0,
        parsed
            .generate_summary
            .then(|| summary_model_id(parsed.llm_model_id.as_deref())),
    ))
}

/// The record fields of one pipeline result, warnings included, so a record
/// with estimated timings says so.
fn diarization_artifacts(
    output: DiarizationTranscriptResult,
    processing_time_ms: f64,
    summary_model: Option<String>,
) -> GeneratedDiarizationArtifacts {
    let rtf = if output.duration_secs > 0.0 {
        Some((processing_time_ms / 1000.0) / output.duration_secs as f64)
    } else {
        None
    };
    let (summary_status, summary_model_id) =
        initial_summary_state(output.transcript.as_str(), summary_model);

    GeneratedDiarizationArtifacts {
        duration_secs: output.duration_secs as f64,
        processing_time_ms,
        rtf,
        speaker_count: output.speaker_count,
        alignment_coverage: Some(output.alignment_coverage as f64),
        unattributed_words: output.unattributed_words,
        asr_text: output.asr_text,
        raw_transcript: output.raw_transcript,
        transcript: output.transcript,
        warnings: output.warnings,
        summary_status,
        summary_model_id,
        segments: output
            .segments
            .into_iter()
            .map(|segment| DiarizationSegmentRecord {
                speaker: segment.speaker,
                start: segment.start_secs,
                end: segment.end_secs,
                confidence: segment.confidence,
            })
            .collect(),
        words: output
            .words
            .into_iter()
            .map(|word| DiarizationWordRecord {
                word: word.word,
                speaker: word.speaker,
                start: word.start_secs,
                end: word.end_secs,
                speaker_confidence: word.speaker_confidence,
                overlaps_segment: word.overlaps_segment,
            })
            .collect(),
        utterances: output
            .utterances
            .into_iter()
            .map(|utterance| DiarizationUtteranceRecord {
                speaker: utterance.speaker,
                start: utterance.start_secs,
                end: utterance.end_secs,
                text: utterance.text,
                word_start: utterance.word_start,
                word_end: utterance.word_end,
            })
            .collect(),
    }
}

fn build_rerun_create_request(
    source_record: &DiarizationRecord,
    source_audio: StoredDiarizationAudio,
    rerun: RerunDiarizationRecordRequest,
) -> ParsedDiarizationCreateRequest {
    ParsedDiarizationCreateRequest {
        audio_bytes: source_audio.audio_bytes,
        decoded_samples: None,
        audio_mime_type: Some(source_audio.audio_mime_type),
        audio_filename: source_audio.audio_filename,
        model_id: source_record.model_id.clone(),
        asr_model_id: source_record.asr_model_id.clone(),
        aligner_model_id: source_record
            .aligner_model_id
            .as_deref()
            .map(|id| izwi_core::normalize_stored_model_id(id).into_owned()),
        llm_model_id: source_record.llm_model_id.clone(),
        min_speakers: rerun.min_speakers.or(source_record.min_speakers),
        max_speakers: rerun.max_speakers.or(source_record.max_speakers),
        min_speech_duration_ms: rerun
            .min_speech_duration_ms
            .or(source_record.min_speech_duration_ms),
        min_silence_duration_ms: rerun
            .min_silence_duration_ms
            .or(source_record.min_silence_duration_ms),
        generate_summary: rerun
            .generate_summary
            .unwrap_or(source_record.summary_status != DiarizationSummaryStatus::NotRequested),
        language: sanitize_optional(rerun.language).or_else(|| source_record.language.clone()),
        vad_gate: rerun.vad_gate.or(source_record.vad_gate),
        stream: false,
    }
}

/// Speaker limits the diarization model can meet: at most its speaker
/// channels (4 for the default v2.1, 8 for Nemotron-3), and `min_speakers`
/// no greater than `max_speakers`. A job that would clamp them silently is
/// refused when it is created.
fn validate_speaker_bounds(
    model_id: Option<&str>,
    min_speakers: Option<usize>,
    max_speakers: Option<usize>,
) -> Result<(), ApiError> {
    let channels = resolve_diarization_model_variant(model_id)
        .diarization_speaker_channels()
        .unwrap_or(usize::MAX);
    validate_diarization_speaker_limits(min_speakers, max_speakers, channels)
        .map_err(ApiError::bad_request)
}

/// The model that summarizes a record: its pipeline LLM, else the default.
fn summary_model_id(llm_model_id: Option<&str>) -> String {
    llm_model_id.unwrap_or(DEFAULT_SUMMARY_MODEL).to_string()
}

/// A summary is generated only when the job asked for one (`summary_model`)
/// and there is a transcript to summarize (D6): it loads a chat model.
fn initial_summary_state(
    transcript: &str,
    summary_model: Option<String>,
) -> (DiarizationSummaryStatus, Option<String>) {
    match summary_model {
        Some(model) if !transcript.trim().is_empty() => {
            (DiarizationSummaryStatus::Pending, Some(model))
        }
        _ => (DiarizationSummaryStatus::NotRequested, None),
    }
}

/// Summarize `record` when it asked for a summary, for `usage`'s principal.
fn maybe_spawn_summary_generation(
    state: AppState,
    summary_timeout_secs: u64,
    record: &DiarizationRecord,
    usage: UsageReporter,
) {
    if record.summary_status != DiarizationSummaryStatus::Pending {
        return;
    }

    spawn_summary_generation_task(
        state,
        summary_timeout_secs,
        record.id.clone(),
        transcript_with_speaker_names(&record.transcript, &record.speaker_name_overrides),
        record
            .summary_model_id
            .clone()
            .unwrap_or_else(|| summary_model_id(record.llm_model_id.as_deref())),
        usage,
    );
}

/// The transcript with each line's speaker label (`SPEAKER_00 [0.00s - …]:`)
/// replaced by the name the user gave that speaker, so a summary says
/// "Erin" instead of "Speaker 00".
fn transcript_with_speaker_names(
    transcript: &str,
    speaker_names: &BTreeMap<String, String>,
) -> String {
    if speaker_names.is_empty() {
        return transcript.to_string();
    }
    transcript
        .lines()
        .map(|line| {
            let label_end = line.find([' ', ':']).unwrap_or(line.len());
            match speaker_names.get(&line[..label_end]) {
                Some(name) if !name.trim().is_empty() => {
                    format!("{}{}", name.trim(), &line[label_end..])
                }
                _ => line.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn spawn_summary_generation_task(
    state: AppState,
    summary_timeout_secs: u64,
    record_id: String,
    transcript: String,
    model_id: String,
    usage: UsageReporter,
) {
    let diarization_store = state.diarization_store.clone();
    let variant = match resolve_diarization_llm_variant(Some(&model_id)) {
        Ok(variant) => variant,
        Err(err) => {
            tokio::spawn(async move {
                persist_summary_update(
                    &diarization_store,
                    record_id.as_str(),
                    summary_failure_update(
                        &format!("Invalid summary model '{model_id}': {err}"),
                        &model_id,
                    ),
                )
                .await;
            });
            return;
        }
    };
    let job = SummaryJob {
        kind: SummaryKind::DiarizedTranscript,
        variant,
        transcript,
        correlation_id: Some(usage.correlation_id().to_string()),
        timeout_secs: summary_timeout_secs,
        usage: Some(usage),
    };
    spawn_summary_generation(state, job, move |result| async move {
        let summary_update = match result {
            Ok(summary_text) => UpdateDiarizationSummary {
                status: DiarizationSummaryStatus::Ready,
                model_id: Some(model_id),
                text: Some(summary_text),
                error: None,
                updated_at: None,
            },
            Err(err) => summary_failure_update(&err, &model_id),
        };
        persist_summary_update(&diarization_store, record_id.as_str(), summary_update).await;
    });
}

fn summary_failure_update(error: &str, model_id: &str) -> UpdateDiarizationSummary {
    UpdateDiarizationSummary {
        status: DiarizationSummaryStatus::Failed,
        model_id: Some(model_id.to_string()),
        text: None,
        error: Some(truncate_summary_error(error)),
        updated_at: None,
    }
}

async fn persist_summary_update(
    diarization_store: &DiarizationStore,
    record_id: &str,
    update: UpdateDiarizationSummary,
) {
    match diarization_store
        .update_summary(record_id.to_string(), update, &RecordScope::All)
        .await
    {
        Ok(Some(_)) => {}
        Ok(None) => {
            tracing::warn!(
                "diarization summary persist skipped: record_id={} not found",
                record_id
            );
        }
        Err(err) => {
            tracing::warn!(
                "diarization summary persist failed: record_id={} error={}",
                record_id,
                err
            );
        }
    }
}

async fn parse_create_request(req: Request) -> Result<ParsedDiarizationCreateRequest, ApiError> {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    if content_type.starts_with("application/json") {
        let Json(payload) = req
            .extract::<Json<JsonCreateRequest>, _>()
            .await
            .map_err(|err| ApiError::bad_request(format!("Invalid JSON payload: {err}")))?;

        let audio_payload = decode_base64_audio_payload(payload.audio_base64.as_str())?;
        let (audio_payload, decoded_samples) =
            decode_audio_payload_canonical_with_diagnostics("diarization.create", audio_payload)
                .await?;
        let audio_filename = sanitize_optional(payload.audio_filename);
        let audio_mime_type = sanitize_optional(payload.audio_mime_type)
            .or_else(|| audio_payload.content_type_hint().map(str::to_string))
            .or_else(|| {
                if audio_filename.is_none() {
                    Some("audio/wav".to_string())
                } else {
                    None
                }
            });

        return Ok(ParsedDiarizationCreateRequest {
            audio_bytes: audio_payload.bytes,
            decoded_samples: Some(decoded_samples),
            audio_mime_type,
            audio_filename,
            model_id: sanitize_optional(payload.model_id),
            asr_model_id: sanitize_optional(payload.asr_model_id),
            aligner_model_id: sanitize_optional(payload.aligner_model_id),
            llm_model_id: sanitize_optional(payload.llm_model_id),
            min_speakers: payload.min_speakers,
            max_speakers: payload.max_speakers,
            min_speech_duration_ms: payload.min_speech_duration_ms,
            min_silence_duration_ms: payload.min_silence_duration_ms,
            generate_summary: payload.generate_summary.unwrap_or(false),
            language: sanitize_optional(payload.language),
            vad_gate: payload.vad_gate,
            stream: payload.stream.unwrap_or(false),
        });
    }

    if content_type.starts_with("multipart/form-data") {
        let mut multipart = req
            .extract::<Multipart, _>()
            .await
            .map_err(|err| ApiError::bad_request(format!("Invalid multipart payload: {err}")))?;

        let mut out = ParsedDiarizationCreateRequest::default();

        while let Some(field) = multipart.next_field().await.map_err(|err| {
            multipart_upload_error("Diarization", "field", AUDIO_UPLOAD_LIMIT_BYTES, err)
        })? {
            let name = field.name().unwrap_or_default().to_string();
            match name.as_str() {
                "file" | "audio" => {
                    if let Some(payload) = read_multipart_audio_file_payload(
                        field,
                        "Diarization",
                        &name,
                        AUDIO_UPLOAD_LIMIT_BYTES,
                    )
                    .await?
                    {
                        let (payload, samples) = decode_audio_payload_canonical_with_diagnostics(
                            "diarization.create",
                            payload,
                        )
                        .await?;
                        out.audio_mime_type = payload.source_mime_type;
                        out.audio_filename = payload.filename;
                        out.audio_bytes = payload.bytes;
                        out.decoded_samples = Some(samples);
                    }
                }
                "audio_base64" => {
                    if let Some(payload) = read_multipart_audio_base64_payload(
                        field,
                        "Diarization",
                        "audio_base64",
                        AUDIO_UPLOAD_LIMIT_BYTES,
                    )
                    .await?
                    {
                        let (payload, samples) = decode_audio_payload_canonical_with_diagnostics(
                            "diarization.create",
                            payload,
                        )
                        .await?;
                        if out.audio_mime_type.is_none() {
                            out.audio_mime_type = payload.content_type_hint().map(str::to_string);
                        }
                        out.audio_bytes = payload.bytes;
                        out.decoded_samples = Some(samples);
                    }
                }
                "audio_mime_type" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'audio_mime_type' field: {err}"
                        ))
                    })?;
                    out.audio_mime_type = sanitize_optional(Some(text));
                }
                "audio_filename" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'audio_filename' field: {err}"
                        ))
                    })?;
                    out.audio_filename = sanitize_optional(Some(text));
                }
                "model" | "diarization_model" | "model_id" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{}' field: {err}",
                            name
                        ))
                    })?;
                    out.model_id = sanitize_optional(Some(text));
                }
                "asr_model" | "asr_model_id" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{}' field: {err}",
                            name
                        ))
                    })?;
                    out.asr_model_id = sanitize_optional(Some(text));
                }
                "aligner_model" | "aligner_model_id" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{}' field: {err}",
                            name
                        ))
                    })?;
                    out.aligner_model_id = sanitize_optional(Some(text));
                }
                "llm_model" | "llm_model_id" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{}' field: {err}",
                            name
                        ))
                    })?;
                    out.llm_model_id = sanitize_optional(Some(text));
                }
                "min_speakers" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'min_speakers' field: {err}"
                        ))
                    })?;
                    out.min_speakers = text.trim().parse::<usize>().ok();
                }
                "max_speakers" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'max_speakers' field: {err}"
                        ))
                    })?;
                    out.max_speakers = text.trim().parse::<usize>().ok();
                }
                "min_speech_duration_ms" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'min_speech_duration_ms' field: {err}"
                        ))
                    })?;
                    out.min_speech_duration_ms = text.trim().parse::<f64>().ok();
                }
                "min_silence_duration_ms" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'min_silence_duration_ms' field: {err}"
                        ))
                    })?;
                    out.min_silence_duration_ms = text.trim().parse::<f64>().ok();
                }
                "generate_summary" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'generate_summary' field: {err}"
                        ))
                    })?;
                    out.generate_summary = parse_truthy(text.as_str());
                }
                "language" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'language' field: {err}"
                        ))
                    })?;
                    out.language = sanitize_optional(Some(text));
                }
                "vad_gate" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'vad_gate' field: {err}"
                        ))
                    })?;
                    out.vad_gate = Some(parse_truthy(text.as_str()));
                }
                "stream" => {
                    let text = field.text().await.map_err(|err| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'stream' field: {err}"
                        ))
                    })?;
                    out.stream = parse_truthy(text.as_str());
                }
                _ => {}
            }
        }

        if out.audio_bytes.is_empty() {
            return Err(ApiError::bad_request(
                "Missing audio input (`file` or `audio_base64`).",
            ));
        }

        return Ok(out);
    }

    Err(ApiError {
        status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
        message: "Expected `Content-Type: application/json` or `multipart/form-data`".to_string(),
        detail: None,
    })
}

fn parse_truthy(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
fn multipart_field_api_error(
    field_name: &str,
    status: StatusCode,
    raw: impl AsRef<str>,
) -> ApiError {
    crate::api::speech_text_upload::multipart_upload_api_error(
        "Diarization",
        field_name,
        AUDIO_UPLOAD_LIMIT_BYTES,
        status,
        raw,
    )
}

fn sanitize_optional<T>(raw: Option<T>) -> Option<String>
where
    T: Into<String>,
{
    let value: String = raw?.into();
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn audio_response(audio: StoredDiarizationAudio) -> Response {
    let mut response = Response::builder().status(StatusCode::OK);

    if let Ok(content_type) = HeaderValue::from_str(audio.audio_mime_type.as_str()) {
        response = response.header(header::CONTENT_TYPE, content_type);
    }

    if let Some(filename) = audio.audio_filename {
        let disposition = format!("inline; filename=\"{}\"", filename.replace('"', ""));
        if let Ok(value) = HeaderValue::from_str(disposition.as_str()) {
            response = response.header(header::CONTENT_DISPOSITION, value);
        }
    }

    response
        .body(Body::from(audio.audio_bytes))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn map_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Diarization storage error")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use base64::Engine as _;
    use izwi_core::audio::{AudioEncoder, AudioFormat};
    use std::time::Duration;

    fn wav_data_url(content_type: &str) -> String {
        let wav = AudioEncoder::new(16_000, 1)
            .encode(&[0.0, 0.1, -0.1, 0.0], AudioFormat::Wav)
            .expect("wav should encode");
        let b64 = base64::engine::general_purpose::STANDARD.encode(wav);
        format!("data:{content_type};base64, {b64}\n")
    }

    fn sample_record() -> DiarizationRecord {
        DiarizationRecord {
            id: "dir_test".to_string(),
            created_at: 1,
            model_id: Some("diar_streaming_sortformer_4spk-v2.1".to_string()),
            asr_model_id: Some("Parakeet-TDT-0.6B-v3".to_string()),
            aligner_model_id: Some("Qwen3-ForcedAligner-0.6B".to_string()),
            llm_model_id: Some("Qwen3.5-4B".to_string()),
            processing_status: DiarizationProcessingStatus::Ready,
            processing_error: None,
            min_speakers: Some(1),
            max_speakers: Some(4),
            min_speech_duration_ms: Some(240.0),
            min_silence_duration_ms: Some(200.0),
            processing_time_ms: 120.0,
            duration_secs: Some(9.5),
            rtf: Some(0.4),
            speaker_count: 2,
            corrected_speaker_count: 2,
            alignment_coverage: Some(0.94),
            unattributed_words: 0,
            asr_text: "hello there".to_string(),
            raw_transcript: "SPEAKER_00: hello there".to_string(),
            transcript: "SPEAKER_00: hello there".to_string(),
            warnings: Vec::new(),
            language: None,
            vad_gate: None,
            summary_status: DiarizationSummaryStatus::Ready,
            summary_model_id: Some("Qwen3.5-4B".to_string()),
            summary_text: Some("Speaker 00 greets.".to_string()),
            summary_error: None,
            summary_updated_at: Some(1),
            segments: Vec::new(),
            words: Vec::new(),
            utterances: Vec::new(),
            speaker_name_overrides: BTreeMap::new(),
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: Some("meeting.wav".to_string()),
            tenant_scope: "anonymous".to_string(),
        }
    }

    /// LIVE-9: a pipeline result whose aligner could not load carries a
    /// warning, and the record fields keep it instead of looking aligned.
    #[test]
    fn pipeline_warnings_reach_the_record() {
        let warning =
            "Forced aligner unavailable (needs 2.77 GB); word timings are estimated, not aligned";
        let output = DiarizationTranscriptResult {
            segments: Vec::new(),
            words: Vec::new(),
            utterances: Vec::new(),
            asr_text: "hello there".to_string(),
            raw_transcript: "hello there".to_string(),
            transcript: "hello there".to_string(),
            duration_secs: 3.0,
            speaker_count: 1,
            alignment_coverage: 0.0,
            unattributed_words: 0,
            warnings: vec![warning.to_string()],
        };
        let artifacts = diarization_artifacts(output, 1_500.0, None);
        assert_eq!(artifacts.warnings, [warning]);
        assert_eq!(artifacts.alignment_coverage, Some(0.0));
    }

    fn sample_audio() -> StoredDiarizationAudio {
        StoredDiarizationAudio {
            audio_bytes: vec![1_u8, 2_u8, 3_u8],
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: Some("meeting.wav".to_string()),
        }
    }

    #[tokio::test]
    async fn json_create_request_accepts_data_url_audio_and_uses_mime_hint() {
        let request = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url("audio/wav"),
                    "model_id": "diar_streaming_sortformer_4spk-v2.1"
                })
                .to_string(),
            ))
            .expect("request should build");

        let parsed = parse_create_request(request)
            .await
            .expect("request should parse");

        assert!(!parsed.audio_bytes.is_empty());
        assert_eq!(parsed.decoded_samples.as_ref().map(Vec::len), Some(4));
        assert_eq!(parsed.audio_mime_type.as_deref(), Some("audio/wav"));
        assert_eq!(
            parsed.model_id.as_deref(),
            Some("diar_streaming_sortformer_4spk-v2.1")
        );
    }

    /// LLM refinement was removed in 0.1.0-beta-18: older clients that still send
    /// `enable_llm_refinement` keep working, and the field does nothing.
    #[tokio::test]
    async fn create_and_rerun_requests_ignore_the_removed_refinement_field() {
        let request = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url("audio/wav"),
                    "enable_llm_refinement": true
                })
                .to_string(),
            ))
            .expect("request should build");
        parse_create_request(request)
            .await
            .expect("a create naming the removed field should parse");

        let rerun: RerunDiarizationRecordRequest =
            serde_json::from_value(serde_json::json!({ "enable_llm_refinement": false }))
                .expect("a rerun naming the removed field should parse");
        assert!(rerun.min_speakers.is_none());
    }

    #[test]
    fn summaries_read_the_names_the_user_gave_speakers() {
        let transcript =
            "SPEAKER_00 [0.00s - 1.00s]: Hi\nSPEAKER_01 [1.00s - 2.00s]: Hello\nSPEAKER_10: Hey";
        let names = BTreeMap::from([
            ("SPEAKER_00".to_string(), "Erin".to_string()),
            ("SPEAKER_01".to_string(), "  ".to_string()),
        ]);
        assert_eq!(
            transcript_with_speaker_names(transcript, &names),
            "Erin [0.00s - 1.00s]: Hi\nSPEAKER_01 [1.00s - 2.00s]: Hello\nSPEAKER_10: Hey"
        );
        assert_eq!(
            transcript_with_speaker_names(transcript, &BTreeMap::new()),
            transcript
        );
    }

    /// A record made with the removed 4-bit aligner reruns on the
    /// full-precision one, while a new request naming it is refused with
    /// the replacement named.
    #[test]
    fn rerun_of_a_removed_aligner_record_uses_its_replacement() {
        let mut source = sample_record();
        source.aligner_model_id = Some("Qwen3-ForcedAligner-0.6B-4bit".to_string());
        let mut parsed =
            build_rerun_create_request(&source, sample_audio(), Default::default());
        assert_eq!(
            parsed.aligner_model_id.as_deref(),
            Some("Qwen3-ForcedAligner-0.6B")
        );
        resolve_pipeline_model_ids(&mut parsed).expect("the replacement resolves");

        parsed.aligner_model_id = Some("Qwen3-ForcedAligner-0.6B-4bit".to_string());
        let error = resolve_pipeline_model_ids(&mut parsed).expect_err("removed aligner");
        assert!(
            error.message.contains("no longer supported")
                && error.message.contains("Use Qwen3-ForcedAligner-0.6B instead"),
            "{}",
            error.message
        );
    }

    #[test]
    fn rerun_request_inherits_existing_record_settings() {
        let parsed = build_rerun_create_request(
            &sample_record(),
            sample_audio(),
            RerunDiarizationRecordRequest::default(),
        );

        assert_eq!(
            parsed.model_id.as_deref(),
            Some("diar_streaming_sortformer_4spk-v2.1")
        );
        assert_eq!(parsed.asr_model_id.as_deref(), Some("Parakeet-TDT-0.6B-v3"));
        assert_eq!(
            parsed.aligner_model_id.as_deref(),
            Some("Qwen3-ForcedAligner-0.6B")
        );
        assert_eq!(parsed.llm_model_id.as_deref(), Some("Qwen3.5-4B"));
        assert_eq!(parsed.min_speakers, Some(1));
        assert_eq!(parsed.max_speakers, Some(4));
        assert_eq!(parsed.min_speech_duration_ms, Some(240.0));
        assert_eq!(parsed.min_silence_duration_ms, Some(200.0));
        assert_eq!(parsed.audio_bytes, vec![1_u8, 2_u8, 3_u8]);
    }

    /// PIPE-18, D3: `language` reaches the pipeline ASR and `vad_gate` the
    /// diarizer from JSON and multipart creates, and a rerun keeps the
    /// source's values unless it overrides them.
    #[tokio::test]
    async fn create_and_rerun_carry_language_and_vad_gate() {
        let json = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url("audio/wav"),
                    "language": " German ",
                    "vad_gate": true
                })
                .to_string(),
            ))
            .unwrap();
        let parsed = parse_create_request(json).await.unwrap();
        assert_eq!(parsed.language.as_deref(), Some("German"));
        assert_eq!(parsed.vad_gate, Some(true));

        let boundary = "izwi-test-boundary";
        let wav = AudioEncoder::new(16_000, 1)
            .encode(&[0.0, 0.1, -0.1, 0.0], AudioFormat::Wav)
            .unwrap();
        let mut body = Vec::new();
        for (name, value) in [("language", "French"), ("vad_gate", "false")] {
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let multipart = Request::builder()
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .unwrap();
        let parsed = parse_create_request(multipart).await.unwrap();
        assert_eq!(parsed.language.as_deref(), Some("French"));
        assert_eq!(parsed.vad_gate, Some(false));

        let mut source = sample_record();
        source.language = Some("German".to_string());
        source.vad_gate = Some(true);
        let kept = build_rerun_create_request(&source, sample_audio(), Default::default());
        assert_eq!(kept.language.as_deref(), Some("German"));
        assert_eq!(kept.vad_gate, Some(true));
        let overridden = build_rerun_create_request(
            &source,
            sample_audio(),
            RerunDiarizationRecordRequest {
                language: Some("Spanish".to_string()),
                vad_gate: Some(false),
                ..Default::default()
            },
        );
        assert_eq!(overridden.language.as_deref(), Some("Spanish"));
        assert_eq!(overridden.vad_gate, Some(false));
    }

    /// PIPE-14: a job decodes its upload once. A create keeps the samples
    /// its validation decoded and drops the encoded bytes once they are
    /// stored, so the pipeline decodes nothing; a rerun has only the stored
    /// upload, which the pipeline decodes once.
    #[tokio::test]
    async fn each_job_decodes_its_upload_once() {
        use izwi_core::{backends::BackendPreference, ServeRuntimeConfig};
        let (state, _temp_dir) = {
            let _guard = crate::test_support::env_lock();
            let temp_dir = tempfile::tempdir().unwrap();
            let models_dir = temp_dir.path().join("models");
            std::fs::create_dir_all(&models_dir).unwrap();
            std::env::set_var("IZWI_DB_PATH", temp_dir.path().join("decode-once.sqlite3"));
            std::env::set_var("IZWI_MEDIA_DIR", temp_dir.path().join("media"));
            let serve_config = ServeRuntimeConfig {
                backend: BackendPreference::Cpu,
                models_dir,
                ..ServeRuntimeConfig::default()
            };
            let runtime = RuntimeService::new(serve_config.engine_config()).unwrap();
            let state = AppState::new(runtime, &serve_config).unwrap();
            std::env::remove_var("IZWI_DB_PATH");
            std::env::remove_var("IZWI_MEDIA_DIR");
            (state, temp_dir)
        };
        let wav = AudioEncoder::new(16_000, 1)
            .encode(&vec![0.1; 16_000], AudioFormat::Wav)
            .unwrap();
        let request = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": base64::engine::general_purpose::STANDARD.encode(&wav)
                })
                .to_string(),
            ))
            .unwrap();
        // No checkpoints exist here: each job fails at the Sortformer load,
        // after its audio reached the pipeline.
        let run = |mut parsed: ParsedDiarizationCreateRequest| {
            let state = state.clone();
            async move {
                let record = create_pending_record(
                    &state,
                    &mut parsed,
                    &izwi_hooks::TenantScope::anonymous(),
                )
                .await
                .unwrap();
                assert!(parsed.audio_bytes.is_empty(), "the store owns the upload");
                spawn_diarization_processing_task(
                    state.clone(),
                    30,
                    record.id.clone(),
                    parsed,
                    UsageReporter::new(
                        &state.enterprise_hooks,
                        izwi_hooks::Principal::local_anonymous(),
                        "diarization-test",
                    ),
                );
                for _ in 0..500 {
                    let current = state
                        .diarization_store
                        .get_record(record.id.clone(), &RecordScope::All)
                        .await
                        .unwrap()
                        .unwrap();
                    if current.processing_status == DiarizationProcessingStatus::Failed {
                        return current;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                panic!("the job never finished");
            }
        };

        let parsed = parse_create_request(request).await.unwrap();
        assert_eq!(parsed.decoded_samples.as_ref().map(Vec::len), Some(16_000));
        let created = run(parsed).await;
        assert_eq!(state.runtime.diarization_audio_decodes(), 0);

        let source_audio = state
            .diarization_store
            .get_audio(created.id.clone(), &RecordScope::All)
            .await
            .unwrap()
            .unwrap();
        let rerun = build_rerun_create_request(&created, source_audio, Default::default());
        assert!(rerun.decoded_samples.is_none());
        run(rerun).await;
        assert_eq!(state.runtime.diarization_audio_decodes(), 1);
    }

    /// PIPE-18: a job's pipeline logs carry its record id and the request's
    /// correlation id, though the job outlives the request.
    #[test]
    fn diarization_job_logs_carry_the_correlation_id() {
        #[derive(Clone, Default)]
        struct Buffer(Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Buffer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buffer = Buffer::default();
        let writer = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .json()
            .with_current_span(true)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            runtime.block_on(
                async { warn!("diarization pipeline failed") }
                    .instrument(diarization_job_span("dir_42", Some("corr-7"))),
            );
        });
        let logged = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
        let line: serde_json::Value = serde_json::from_str(logged.trim()).unwrap();
        assert_eq!(line["span"]["correlation_id"], "corr-7", "{logged}");
        assert_eq!(line["span"]["record_id"], "dir_42", "{logged}");
    }

    #[test]
    fn rerun_request_applies_requested_overrides() {
        let parsed = build_rerun_create_request(
            &sample_record(),
            sample_audio(),
            RerunDiarizationRecordRequest {
                min_speakers: Some(2),
                max_speakers: Some(5),
                min_speech_duration_ms: Some(180.0),
                min_silence_duration_ms: Some(140.0),
                ..Default::default()
            },
        );

        assert_eq!(parsed.min_speakers, Some(2));
        assert_eq!(parsed.max_speakers, Some(5));
        assert_eq!(parsed.min_speech_duration_ms, Some(180.0));
        assert_eq!(parsed.min_silence_duration_ms, Some(140.0));
    }

    #[test]
    fn rejects_invalid_speaker_bounds() {
        let err = validate_speaker_bounds(None, Some(4), Some(2))
            .expect_err("min speakers should not exceed max speakers");
        assert_eq!(
            err.message,
            "`min_speakers` cannot be greater than `max_speakers`."
        );
    }

    /// PIPE-18: limits above the model's speaker channels are a 400, not a
    /// silent clamp: 4 for the default v2.1, 8 for Nemotron-3.
    #[test]
    fn rejects_speaker_bounds_above_the_model_channels() {
        for (model_id, min, max, field) in [
            (None, None, Some(5), "max_speakers"),
            (None, Some(5), None, "min_speakers"),
            (
                Some("diar_streaming_sortformer_4spk-v2.1"),
                Some(1),
                Some(6),
                "max_speakers",
            ),
            (
                Some("Nemotron-3-Diarization"),
                None,
                Some(9),
                "max_speakers",
            ),
        ] {
            let err = validate_speaker_bounds(model_id, min, max)
                .expect_err("limits above the speaker channels are refused");
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert!(err.message.contains(field), "{}", err.message);
        }
        assert!(validate_speaker_bounds(None, Some(1), Some(4)).is_ok());
        assert!(validate_speaker_bounds(Some("Nemotron-3-Diarization"), Some(2), Some(8)).is_ok());
    }

    #[test]
    fn multipart_error_mentions_diarization_upload_limit() {
        let err = multipart_field_api_error(
            "file",
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request payload is too large",
        );
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(err.message.contains("64 MiB"));
    }

    /// D6, LIVE-10: a summary loads a chat model, so a job gets one only
    /// when it asks, and it uses the job's pipeline LLM.
    #[test]
    fn summary_is_generated_only_on_request_with_the_pipeline_llm() {
        let (status, model_id) = initial_summary_state("SPEAKER_00: hello", None);
        assert_eq!(status, DiarizationSummaryStatus::NotRequested);
        assert_eq!(model_id, None);

        let requested = Some(summary_model_id(Some("Qwen3-8B")));
        let (status, model_id) = initial_summary_state("SPEAKER_00: hello", requested.clone());
        assert_eq!(status, DiarizationSummaryStatus::Pending);
        assert_eq!(model_id.as_deref(), Some("Qwen3-8B"));

        let (status, model_id) = initial_summary_state("   ", requested);
        assert_eq!(status, DiarizationSummaryStatus::NotRequested);
        assert_eq!(model_id, None);
        assert_eq!(summary_model_id(None), DEFAULT_SUMMARY_MODEL);
    }

    #[tokio::test]
    async fn create_requests_a_summary_only_when_asked() {
        let request = |extra: serde_json::Value| {
            let mut body = serde_json::json!({ "audio_base64": wav_data_url("audio/wav") });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            Request::builder()
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let plain = parse_create_request(request(serde_json::json!({})))
            .await
            .unwrap();
        assert!(!plain.generate_summary);
        let asked = parse_create_request(request(serde_json::json!({ "generate_summary": true })))
            .await
            .unwrap();
        assert!(asked.generate_summary);

        // A rerun keeps the source's choice unless it overrides it.
        let mut source = sample_record();
        source.summary_status = DiarizationSummaryStatus::NotRequested;
        let rerun = |source: &DiarizationRecord, generate_summary| {
            build_rerun_create_request(
                source,
                sample_audio(),
                RerunDiarizationRecordRequest {
                    generate_summary,
                    ..Default::default()
                },
            )
            .generate_summary
        };
        assert!(!rerun(&source, None));
        assert!(rerun(&source, Some(true)));
        source.summary_status = DiarizationSummaryStatus::Ready;
        assert!(rerun(&source, None));
        assert!(!rerun(&source, Some(false)));
    }

    #[test]
    fn summary_failure_update_sets_failed_status_and_truncates_error() {
        let update = summary_failure_update("x".repeat(500).as_str(), "Qwen3-8B");
        assert_eq!(update.status, DiarizationSummaryStatus::Failed);
        assert_eq!(update.model_id.as_deref(), Some("Qwen3-8B"));
        assert!(update.text.is_none());
        let error = update.error.expect("error should be populated");
        assert_eq!(error.len(), 320);
    }

    #[test]
    fn diarization_model_id_validation_accepts_diarization_variants_and_none() {
        assert!(validate_diarization_model_id(Some("Nemotron-3.5-Transcribe-30B-A4B-FP8")).is_ok());
        assert!(validate_diarization_model_id(None).is_ok());
        assert!(validate_diarization_model_id(Some("Nemotron-3-Diarization")).is_ok());
        assert!(validate_diarization_model_id(Some("diar_streaming_sortformer_4spk-v2.1")).is_ok());
    }

    #[test]
    fn diarization_model_id_validation_rejects_non_diarization_and_unknown_ids() {
        let error = validate_diarization_model_id(Some("Qwen3.5-4B"))
            .expect_err("chat model id must be rejected");
        assert!(error.message.contains("not a diarization model"));
        let error = validate_diarization_model_id(Some("Not-A-Real-Model"))
            .expect_err("unknown id must be rejected");
        assert!(error.message.contains("Unknown diarization model id"));
    }
}
