use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use axum::{
    extract::{Extension, Multipart, Path, Request, State},
    http::{header, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json, RequestExt,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::api::asr_task::{split_keywords, validate_asr_task_request, KeywordsField};
use crate::api::audio_payload::{
    decode_base64_audio_payload, inspect_audio_payload_canonical_with_diagnostics,
    read_multipart_audio_base64_payload, read_multipart_audio_file_payload,
};
use crate::api::idempotency::{
    begin_durable_idempotency, extract_idempotency_key, release_durable_idempotency,
    replay_record_id, reservation_lost, DurableIdempotencyStart, DURABLE_IDEMPOTENCY_RETENTION_MS,
};
use crate::api::request_context::{InferenceCheck, InferenceUsage, RequestContext, UsageReporter};
use crate::api::transcript_alignment::align_transcript;
use crate::batch_runtime::{
    store::{
        canonical_request_digest, sha256_hex, BatchRuntimeStore, DurableIdempotencyRequest,
        DurableIdempotencyReservation, DurableJobAcceptanceOutcome, NewDurableJobAcceptance,
        NewDurableJobArtifact, NewDurableJobStage, NewRuntimeArtifact, NewRuntimeJob,
        NewStageOutputArtifact, NewTextAsset, DURABLE_IDEMPOTENCY_DIGEST_VERSION,
    },
    types::{
        ClaimedStage, QueueClass, RuntimeArtifactKind, RuntimeArtifactRole, RuntimeJob,
        RuntimeJobKind, RuntimeJobStatus, StageResourceHints,
    },
    worker::{StageExecutionContext, StageExecutionOutcome, StageExecutor},
};
use crate::entity::RuntimeProjectionAttempt;
use crate::error::{core_api_error, ApiError};
use crate::ids::new_uuid;
use crate::media_ingest::{
    AudioIngestPolicy, CanonicalAudioProfile, ExistingAudioIngestRequest, MediaIngestError,
};
use crate::persistence::tenant_media_metadata;
use crate::state::AppState;
use crate::tenancy::{self, RecordScope};
use crate::transcription_store::{
    CompleteTranscriptionRecord, NewTranscriptionRecord, SpeakerAttributedAsrStatus,
    SpeakerAttributedTurnRecord, TranscriptionProcessingStatus, TranscriptionRecord,
    TranscriptionRecordMode, TranscriptionSegmentRecord, TranscriptionSummaryStatus,
    TranscriptionWordRecord, UpdateTranscriptionSummary,
};
use crate::usage::{work_principal, PrincipalSnapshot};
use async_trait::async_trait;
use izwi_core::runtime::SpeakerAttributedAsrStatus as RuntimeSpeakerAttributedAsrStatus;
use izwi_core::{
    parse_chat_model_variant, parse_model_variant, AsrProgress, AsrProgressPhase, AsrTaskOptions,
    AsrTranscriptStyle, RuntimeRequestContext, RuntimeService, WindowedAlignment, WorkloadClass,
};
use izwi_hooks::{Principal, TenantScope};

use super::AUDIO_UPLOAD_LIMIT_BYTES;
use crate::api::speech_text_upload::{multipart_upload_error, resolve_source_audio_mime_type};
use crate::api::summary::{
    spawn_summary_generation, SummaryJob, SummaryKind, DEFAULT_SUMMARY_MODEL,
};

const DEFAULT_TRANSCRIPTION_ALIGNER_MODEL: &str = "Qwen3-ForcedAligner-0.6B";
const DEFAULT_SPEAKER_ATTRIBUTED_ASR_MODEL: &str = "Granite-Speech-4.1-2B-Plus";
const MAX_SEGMENT_WORDS: usize = 18;
const MAX_SEGMENT_DURATION_SECS: f32 = 9.0;
const MIN_SENTENCE_BREAK_WORDS: usize = 5;
const SEGMENT_GAP_BREAK_SECS: f32 = 0.85;
pub(crate) const BATCH_ASR_STAGE_KIND: &str = "asr_transcribe";
const LONG_FORM_ASR_THRESHOLD_SECS: f64 = 5.0 * 60.0;
const DURABLE_ASR_IDEMPOTENCY_OPERATION: &str = "transcription.create";
const TRANSCRIPTION_CANCELLED_ERROR: &str = "Cancelled by user.";
/// The upload is ingested and canonicalized while the key is reserved.
const DURABLE_ASR_IDEMPOTENCY_RESERVATION_TTL_MS: u64 = 5 * 60 * 1_000;
#[cfg(not(test))]
const TRANSCRIPTION_TERMINAL_SEND_TIMEOUT: Duration = Duration::from_secs(5);
#[cfg(test)]
const TRANSCRIPTION_TERMINAL_SEND_TIMEOUT: Duration = Duration::from_millis(100);

#[derive(Debug, Serialize)]
pub struct DeleteTranscriptionRecordResponse {
    pub id: String,
    pub deleted: bool,
}

#[derive(Debug, Default)]
struct ParsedTranscriptionCreateRequest {
    audio_bytes: Vec<u8>,
    audio_mime_type: Option<String>,
    audio_filename: Option<String>,
    duration_secs: Option<f64>,
    record_mode: TranscriptionRecordMode,
    model_id: Option<String>,
    aligner_model_id: Option<String>,
    language: Option<String>,
    /// Translate into this language (models with speech translation).
    target_language: Option<String>,
    /// Terms to bias recognition toward (models with keyword biasing).
    keywords: Vec<String>,
    /// How the transcript is written (models with style options).
    style: AsrTranscriptStyle,
    include_timestamps: bool,
    stream: bool,
    generate_summary: bool,
    min_speakers: Option<usize>,
    max_speakers: Option<usize>,
}

impl ParsedTranscriptionCreateRequest {
    fn task(&self) -> AsrTaskOptions {
        AsrTaskOptions::new(self.target_language.clone(), self.keywords.clone())
            .with_style(self.style)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BatchTranscriptionRequest {
    record_mode: TranscriptionRecordMode,
    model_id: Option<String>,
    aligner_model_id: Option<String>,
    language: Option<String>,
    // Omitted when unset, so the idempotency digest of a request without
    // them is the one it had before they existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_language: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "AsrTranscriptStyle::is_default")]
    style: AsrTranscriptStyle,
    include_timestamps: bool,
    generate_summary: bool,
    min_speakers: Option<usize>,
    max_speakers: Option<usize>,
    #[serde(default)]
    duration_secs: Option<f64>,
    /// The tenant the job runs for: the record's owner, as its scheduling
    /// key (`None` for the anonymous local principal). Server-authored, set
    /// only on the job, so it is never part of the idempotency digest; a
    /// job written before it existed belongs to the anonymous tenant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tenant_key: Option<[u8; 32]>,
    /// The principal that created the job, for the quota hook's usage
    /// commit. Server-authored like `tenant_key` and likewise never part
    /// of the idempotency digest; a job written before it existed commits
    /// for the background principal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    principal: Option<PrincipalSnapshot>,
}

impl BatchTranscriptionRequest {
    fn from_parsed(parsed: &ParsedTranscriptionCreateRequest) -> Self {
        Self {
            record_mode: parsed.record_mode,
            model_id: parsed.model_id.clone(),
            aligner_model_id: parsed.aligner_model_id.clone(),
            language: parsed.language.clone(),
            target_language: parsed.target_language.clone(),
            keywords: parsed.keywords.clone(),
            style: parsed.style,
            include_timestamps: parsed.include_timestamps,
            generate_summary: parsed.generate_summary,
            min_speakers: parsed.min_speakers,
            max_speakers: parsed.max_speakers,
            duration_secs: parsed.duration_secs,
            tenant_key: None,
            principal: None,
        }
    }

    fn into_parsed(self) -> ParsedTranscriptionCreateRequest {
        ParsedTranscriptionCreateRequest {
            audio_bytes: Vec::new(),
            audio_mime_type: None,
            audio_filename: None,
            duration_secs: self.duration_secs,
            record_mode: self.record_mode,
            model_id: self.model_id,
            aligner_model_id: self.aligner_model_id,
            language: self.language,
            target_language: self.target_language,
            keywords: self.keywords,
            style: self.style,
            include_timestamps: self.include_timestamps,
            stream: false,
            generate_summary: self.generate_summary,
            min_speakers: self.min_speakers,
            max_speakers: self.max_speakers,
        }
    }
}

#[derive(Debug, Deserialize)]
struct JsonCreateRequest {
    audio_base64: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default, alias = "aligner_model")]
    aligner_model_id: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    target_language: Option<String>,
    #[serde(default)]
    keywords: Option<KeywordsField>,
    #[serde(default)]
    digits: Option<bool>,
    #[serde(default)]
    filler: Option<bool>,
    #[serde(default)]
    verbatim: Option<bool>,
    #[serde(default)]
    include_timestamps: Option<bool>,
    #[serde(default)]
    word_timestamps: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    generate_summary: Option<bool>,
    #[serde(default)]
    min_speakers: Option<usize>,
    #[serde(default)]
    max_speakers: Option<usize>,
}

#[derive(Debug, Serialize)]
struct StreamStartEvent {
    event: &'static str,
}

#[derive(Debug, Serialize)]
struct StreamCreatedEvent {
    event: &'static str,
    record: TranscriptionRecord,
}

#[derive(Debug, Serialize)]
struct StreamDeltaEvent {
    event: &'static str,
    delta: String,
}

#[derive(Debug, Serialize)]
struct StreamProgressEvent {
    event: &'static str,
    progress: AsrProgress,
}

#[derive(Debug, Serialize)]
struct StreamFinalEvent {
    event: &'static str,
    record: TranscriptionRecord,
}

#[derive(Debug, Serialize)]
struct StreamErrorEvent {
    event: &'static str,
    error: String,
}

#[derive(Debug, Serialize)]
struct StreamDoneEvent {
    event: &'static str,
}

#[derive(Debug)]
struct GeneratedTranscriptionArtifacts {
    transcription_mode: TranscriptionRecordMode,
    text: String,
    language: Option<String>,
    duration_secs: f64,
    aligner_model_id: Option<String>,
    segments: Vec<TranscriptionSegmentRecord>,
    words: Vec<TranscriptionWordRecord>,
    speaker_attributed_text: Option<String>,
    speaker_turns: Vec<SpeakerAttributedTurnRecord>,
    saa_status: SpeakerAttributedAsrStatus,
    saa_warnings: Vec<String>,
    alignment_warnings: Vec<String>,
}

pub async fn delete_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Json<DeleteTranscriptionRecordResponse>, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    // Nothing is cancelled or aborted for a record outside the caller's reach.
    state
        .transcription_store
        .get_record(record_id.clone(), &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Transcription record not found"))?;
    cancel_active_transcription_job(
        &state,
        &record_id,
        "Cancelled because the transcription record was deleted",
    )
    .await?;
    state.transcription_tasks.abort(&record_id);
    let Some(audio_storage_path) = state
        .transcription_store
        .delete_record(record_id.clone(), &scope)
        .await
        .map_err(map_store_error)?
    else {
        return Err(ApiError::not_found("Transcription record not found"));
    };
    if let Some(audio_storage_path) = audio_storage_path.as_deref() {
        // The record is gone, so this only logs; the retention sweep
        // removes whatever is left later.
        if let Err(err) = delete_canonical_audio(&state, audio_storage_path).await {
            tracing::warn!(
                record_id,
                "Failed to delete a deleted transcription's canonical audio: {err:#}"
            );
        }
    }

    Ok(Json(DeleteTranscriptionRecordResponse {
        id: record_id,
        deleted: true,
    }))
}

/// Delete the canonical 16 kHz copy made of an upload at ingest, so no copy
/// of a deleted record's audio is kept until its job's retention runs out.
async fn delete_canonical_audio(state: &AppState, source_storage_key: &str) -> anyhow::Result<()> {
    let store = &state.batch_runtime_store;
    let Some(source) = store
        .get_media_asset_by_storage_key(source_storage_key, &RecordScope::All)
        .await?
    else {
        return Ok(());
    };
    let Some(canonical) = store
        .get_canonical_media_asset(
            &source.id,
            CanonicalAudioProfile::SpeechRecognition16KhzMonoWav.id(),
        )
        .await?
    else {
        return Ok(());
    };
    // Tombstone only once the object is gone: the retention sweep skips
    // tombstoned rows, so a row left live is retried there.
    state
        .media_ingest
        .delete_object(
            &canonical.storage_key,
            tenant_media_metadata(&canonical.tenant_scope),
        )
        .await?;
    store.tombstone_media_asset(&canonical.id).await?;
    Ok(())
}

/// Cancel the queued or running durable job behind a transcription record so
/// it does not keep using the model after the record is gone. Jobs are keyed
/// by the record's mode, so both transcription-backed modes are checked.
async fn cancel_active_transcription_job(
    state: &AppState,
    record_id: &str,
    reason: &str,
) -> Result<(), ApiError> {
    for mode in [
        TranscriptionRecordMode::Transcription,
        TranscriptionRecordMode::SpeakerAttributedAsr,
    ] {
        let Some(job) = state
            .batch_runtime_store
            .get_active_job_for_route_record(
                RuntimeJobKind::AsrTranscription,
                mode.as_db_value(),
                record_id,
            )
            .await
            .map_err(map_store_error)?
        else {
            continue;
        };
        state
            .batch_runtime_store
            .cancel_job(&job.id, Some(reason.to_string()))
            .await
            .map_err(map_store_error)?;
    }
    Ok(())
}

/// Stop a transcription or speaker-attributed job that is still pending or
/// processing. Its durable job is cancelled and the record fails with the
/// reason; a job that already finished is returned as it is.
pub async fn cancel_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Json<TranscriptionRecord>, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    let existing = state
        .transcription_store
        .get_record(record_id.clone(), &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Transcription record not found"))?;
    if !matches!(
        existing.processing_status,
        TranscriptionProcessingStatus::Pending | TranscriptionProcessingStatus::Processing
    ) {
        return Ok(Json(existing));
    }
    cancel_active_transcription_job(&state, &record_id, TRANSCRIPTION_CANCELLED_ERROR).await?;
    state.transcription_tasks.abort(&record_id);
    let record = state
        .transcription_store
        .cancel_record(record_id, TRANSCRIPTION_CANCELLED_ERROR.to_string(), &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Transcription record not found"))?;
    Ok(Json(record))
}

/// Run a finished transcription or speaker-attributed job again on its
/// stored audio, with the same model, language, timestamps and summary
/// choice, as a new record (as a diarization rerun does). The new record
/// and its job belong to the source record's owner, whoever reran it.
pub async fn retry_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Response, ApiError> {
    let scope = RecordScope::reachable(&ctx);
    let source = state
        .transcription_store
        .get_record(record_id.clone(), &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Transcription record not found"))?;
    if matches!(
        source.processing_status,
        TranscriptionProcessingStatus::Pending | TranscriptionProcessingStatus::Processing
    ) {
        return Err(ApiError::bad_request(
            "This job is still running. Cancel it before retrying.",
        ));
    }
    let audio = state
        .transcription_store
        .get_audio(record_id, &scope)
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("The job's audio is no longer stored"))?;
    let mut parsed = retry_create_request(&source, audio.audio_bytes);
    prepare_create_request(&mut parsed)?;
    crate::usage::govern_inference(&state, &ctx, stt_check(&parsed)).await?;
    let owner = stored_owner(&source.tenant_scope)?;
    let placeholder = create_pending_record(&state, &mut parsed, &owner).await?;
    if let Err(err) = enqueue_batch_transcription_job(
        &state,
        &placeholder,
        &parsed,
        &owner,
        PrincipalSnapshot::of(&ctx.principal),
        Some(ctx.correlation_id),
        None,
    )
    .await
    {
        let _ = state
            .transcription_store
            .update_processing_status(
                placeholder.id.clone(),
                TranscriptionProcessingStatus::Failed,
                Some(err.message.clone()),
                &RecordScope::Tenant(owner),
            )
            .await;
        return Err(err);
    }
    Ok((StatusCode::ACCEPTED, Json(placeholder)).into_response())
}

/// The owner a record stored: a rerun of it is the same tenant's.
fn stored_owner(tenant_scope: &str) -> Result<TenantScope, ApiError> {
    TenantScope::parse(tenant_scope)
        .ok_or_else(|| ApiError::internal("Transcription record has an invalid tenant scope"))
}

/// The create request a retry runs: the source record's settings and audio.
fn retry_create_request(
    source: &TranscriptionRecord,
    audio_bytes: Vec<u8>,
) -> ParsedTranscriptionCreateRequest {
    ParsedTranscriptionCreateRequest {
        audio_bytes,
        audio_mime_type: Some(source.audio_mime_type.clone()),
        audio_filename: source.audio_filename.clone(),
        duration_secs: source.duration_secs,
        record_mode: source.transcription_mode,
        model_id: source.model_id.clone(),
        aligner_model_id: source
            .aligner_model_id
            .as_deref()
            .map(|id| izwi_core::normalize_stored_model_id(id).into_owned()),
        language: source.language.clone(),
        target_language: source.target_language.clone(),
        keywords: source.keywords.clone(),
        style: source.transcript_style,
        // Timed by an aligner, or by the model itself (no aligner id).
        include_timestamps: source.aligner_model_id.is_some() || !source.words.is_empty(),
        stream: false,
        generate_summary: source.summary_status != TranscriptionSummaryStatus::NotRequested,
        min_speakers: None,
        max_speakers: None,
    }
}

/// Summarize a record again. The record must be in the caller's reach: the
/// pending state is written only to such a record, and only then does a
/// summary task start.
pub async fn regenerate_summary(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(record_id): Path<String>,
) -> Result<Json<TranscriptionRecord>, ApiError> {
    let record = state
        .transcription_store
        .update_summary(
            record_id,
            UpdateTranscriptionSummary {
                status: TranscriptionSummaryStatus::Pending,
                model_id: Some(DEFAULT_SUMMARY_MODEL.to_string()),
                text: None,
                error: None,
                updated_at: None,
            },
            &RecordScope::reachable(&ctx),
        )
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Transcription record not found"))?;

    let usage = ctx.usage_reporter(&state.enterprise_hooks);
    maybe_spawn_summary_generation(
        state.clone(),
        &record,
        Some(ctx.correlation_id),
        Some(usage),
    );

    Ok(Json(record))
}

pub async fn create_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    req: Request,
) -> Result<Response, ApiError> {
    create_record_for_mode(state, ctx, req, TranscriptionRecordMode::Transcription).await
}

pub async fn create_speaker_attributed_asr_record(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    req: Request,
) -> Result<Response, ApiError> {
    create_record_for_mode(
        state,
        ctx,
        req,
        TranscriptionRecordMode::SpeakerAttributedAsr,
    )
    .await
}

async fn create_record_for_mode(
    state: AppState,
    ctx: RequestContext,
    req: Request,
    record_mode: TranscriptionRecordMode,
) -> Result<Response, ApiError> {
    let idempotency_key = extract_idempotency_key(req.headers())?;
    let mut parsed = parse_create_request(req).await?;
    parsed.record_mode = record_mode;
    prepare_create_request(&mut parsed)?;
    crate::usage::govern_inference(&state, &ctx, stt_check(&parsed)).await?;
    let owner = tenancy::owner(&ctx);
    let reservation = match idempotency_key {
        Some(_) if parsed.stream => {
            return Err(ApiError::bad_request(
                "Idempotency-Key is not supported for streaming transcription requests",
            ));
        }
        Some(idempotency_key) => {
            match begin_durable_idempotency(
                &state.batch_runtime_store,
                DurableIdempotencyRequest {
                    tenant_scope: owner.to_string(),
                    operation: DURABLE_ASR_IDEMPOTENCY_OPERATION.to_string(),
                    idempotency_key,
                    digest_version: DURABLE_IDEMPOTENCY_DIGEST_VERSION,
                    request_digest: transcription_request_digest(&parsed)?,
                    reservation_ttl_ms: DURABLE_ASR_IDEMPOTENCY_RESERVATION_TTL_MS,
                },
                "transcription",
            )
            .await?
            {
                DurableIdempotencyStart::Reserved(reservation) => Some(reservation),
                DurableIdempotencyStart::Replay(replay) => {
                    let record = state
                        .transcription_store
                        .get_record(
                            replay_record_id(&replay)?,
                            &RecordScope::Tenant(owner.clone()),
                        )
                        .await
                        .map_err(map_store_error)?
                        .ok_or_else(|| {
                            ApiError::internal(
                                "Stored transcription idempotency record no longer exists",
                            )
                        })?;
                    return Ok((StatusCode::ACCEPTED, Json(record)).into_response());
                }
            }
        }
        None => None,
    };
    let placeholder = match create_pending_record(&state, &mut parsed, &owner).await {
        Ok(placeholder) => placeholder,
        Err(err) => {
            release_durable_idempotency(&state.batch_runtime_store, reservation.as_ref()).await;
            return Err(err);
        }
    };

    if parsed.stream {
        return create_record_stream(
            state,
            parsed,
            placeholder,
            ctx.correlation_id,
            ctx.principal,
            owner.key(),
        )
        .await;
    }

    if let Err(err) = enqueue_batch_transcription_job(
        &state,
        &placeholder,
        &parsed,
        &owner,
        PrincipalSnapshot::of(&ctx.principal),
        Some(ctx.correlation_id),
        reservation.clone(),
    )
    .await
    {
        release_durable_idempotency(&state.batch_runtime_store, reservation.as_ref()).await;
        let _ = state
            .transcription_store
            .update_processing_status(
                placeholder.id.clone(),
                TranscriptionProcessingStatus::Failed,
                Some(err.message.clone()),
                &RecordScope::Tenant(owner),
            )
            .await;
        return Err(err);
    }

    Ok((StatusCode::ACCEPTED, Json(placeholder)).into_response())
}

async fn create_record_stream(
    state: AppState,
    parsed: ParsedTranscriptionCreateRequest,
    placeholder: TranscriptionRecord,
    correlation_id: String,
    principal: Principal,
    tenant_key: Option<[u8; 32]>,
) -> Result<Response, ApiError> {
    const TRANSCRIPTION_EVENT_CAPACITY: usize = 64;
    let (event_tx, mut event_rx) = mpsc::channel::<String>(TRANSCRIPTION_EVENT_CAPACITY);
    let _ = event_tx.try_send(
        serde_json::to_string(&StreamCreatedEvent {
            event: "created",
            record: placeholder.clone(),
        })
        .unwrap_or_default(),
    );

    spawn_transcription_processing_task(
        state.clone(),
        placeholder.id.clone(),
        parsed,
        Some(correlation_id),
        principal,
        tenant_key,
        WorkloadClass::Streaming,
        Some(event_tx),
    );

    let stream = async_stream::stream! {
        while let Some(payload) = event_rx.recv().await {
            yield Ok::<_, Infallible>(Event::default().data(payload));
        }
    };

    let mut response = Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response();
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    response
        .headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    Ok(response)
}

async fn create_pending_record(
    state: &AppState,
    parsed: &mut ParsedTranscriptionCreateRequest,
    owner: &TenantScope,
) -> Result<TranscriptionRecord, ApiError> {
    let expiry = crate::tenant_data::retention::expiry_on_create(
        &state,
        owner,
        &crate::tenant_data::retention::TRANSCRIPTION,
    )
    .await?;
    let record = state
        .transcription_store
        .create_record(
            NewTranscriptionRecord {
                transcription_mode: parsed.record_mode,
                model_id: parsed.model_id.clone(),
                aligner_model_id: if parsed.record_mode
                    == TranscriptionRecordMode::SpeakerAttributedAsr
                {
                    None
                } else {
                    parsed.aligner_model_id.clone()
                },
                language: parsed.language.clone(),
                target_language: parsed.target_language.clone(),
                keywords: parsed.keywords.clone(),
                transcript_style: parsed.style,
                processing_status: TranscriptionProcessingStatus::Pending,
                processing_error: None,
                processing_progress: None,
                duration_secs: parsed.duration_secs,
                processing_time_ms: 0.0,
                rtf: None,
                audio_mime_type: resolve_source_audio_mime_type(
                    parsed.audio_mime_type.as_deref(),
                    parsed.audio_filename.as_deref(),
                ),
                audio_filename: parsed.audio_filename.clone(),
                audio_bytes: std::mem::take(&mut parsed.audio_bytes),
                transcription: String::new(),
                segments: Vec::new(),
                words: Vec::new(),
                speaker_attributed_text: None,
                speaker_turns: Vec::new(),
                saa_status: SpeakerAttributedAsrStatus::NotRequested,
                saa_warnings: Vec::new(),
                summary_status: TranscriptionSummaryStatus::NotRequested,
                summary_model_id: None,
                summary_text: None,
                summary_error: None,
                summary_updated_at: None,
            },
            owner,
        )
        .await
        .map_err(map_store_error)?;
    crate::tenant_data::retention::apply(
        &state,
        &crate::tenant_data::retention::TRANSCRIPTION,
        &record.id,
        expiry,
    )
    .await;
    Ok(record)
}

/// The keyed request's canonical digest: every field that changes the job,
/// with the upload identified by its content hash.
fn transcription_request_digest(
    parsed: &ParsedTranscriptionCreateRequest,
) -> Result<String, ApiError> {
    let semantic_request = serde_json::json!({
        "version": DURABLE_IDEMPOTENCY_DIGEST_VERSION,
        "operation": DURABLE_ASR_IDEMPOTENCY_OPERATION,
        "request": BatchTranscriptionRequest::from_parsed(parsed),
        "audio_sha256": sha256_hex(&parsed.audio_bytes),
        "audio_bytes": parsed.audio_bytes.len(),
        "audio_mime_type": parsed.audio_mime_type,
        "audio_filename": parsed.audio_filename,
    });
    canonical_request_digest(&semantic_request).map_err(|err| {
        ApiError::payload_too_large(format!(
            "Transcription idempotency request cannot be canonicalized: {err}"
        ))
    })
}

async fn enqueue_batch_transcription_job(
    state: &AppState,
    placeholder: &TranscriptionRecord,
    parsed: &ParsedTranscriptionCreateRequest,
    owner: &TenantScope,
    principal: PrincipalSnapshot,
    correlation_id: Option<String>,
    reservation: Option<DurableIdempotencyReservation>,
) -> Result<(), ApiError> {
    let audio = state
        .transcription_store
        .get_audio(placeholder.id.clone(), &RecordScope::Tenant(owner.clone()))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Transcription audio payload not found"))?;
    let mut request_snapshot = BatchTranscriptionRequest::from_parsed(parsed);
    // The job is the record owner's, so `/v1/jobs` shows it to that tenant.
    request_snapshot.tenant_key = owner.key();
    // What the job uses is committed for the caller that created it.
    request_snapshot.principal = Some(principal);
    let request_json = serde_json::to_value(&request_snapshot)
        .map_err(|err| ApiError::bad_request(err.to_string()))?;

    let ingested = state
        .media_ingest
        .ingest_existing_audio(
            ExistingAudioIngestRequest {
                bytes: audio.audio_bytes,
                storage_key: audio.audio_storage_path,
                storage_namespace: "transcription_upload".to_string(),
                content_type: audio.audio_mime_type,
                filename: audio.audio_filename,
                record_id: placeholder.id.clone(),
                route: "speech_to_text".to_string(),
                tenant_scope: owner.as_str().to_string(),
            },
            AudioIngestPolicy::media_upload(AUDIO_UPLOAD_LIMIT_BYTES),
            CanonicalAudioProfile::SpeechRecognition16KhzMonoWav,
        )
        .await
        .map_err(map_media_ingest_error)?;
    let source_asset = ingested
        .source_asset
        .ok_or_else(|| ApiError::internal("Audio ingest did not register its source asset"))?;
    let canonical = ingested
        .canonical
        .ok_or_else(|| ApiError::internal("Audio ingest did not create a canonical asset"))?;
    let duration_secs = source_asset.duration_secs.unwrap_or_default();

    let original_artifact_id = new_uuid();
    let canonical_artifact_id = new_uuid();
    let accepted = state
        .batch_runtime_store
        .accept_durable_job(NewDurableJobAcceptance {
            job: NewRuntimeJob {
                job_kind: RuntimeJobKind::AsrTranscription,
                status: RuntimeJobStatus::Queued,
                priority: 0,
                model_id: request_snapshot.model_id.clone(),
                capability: Some("asr".to_string()),
                route_record_kind: Some(request_snapshot.record_mode.as_db_value().to_string()),
                route_record_id: Some(placeholder.id.clone()),
                input_media_asset_id: Some(source_asset.id.clone()),
                input_text_asset_id: None,
                request_json: request_json.clone(),
                model_snapshot_json: serde_json::json!({}),
                retry_policy_json: serde_json::json!({"max_attempts": 2}),
                max_attempts: 2,
                idempotency_key: None,
                correlation_id,
            },
            text_input: None,
            artifacts: vec![
                NewDurableJobArtifact {
                    id: original_artifact_id.clone(),
                    artifact_kind: RuntimeArtifactKind::Media,
                    artifact_role: RuntimeArtifactRole::InputOriginal,
                    media_asset_id: Some(source_asset.id),
                    text_asset_id: None,
                    storage_key: Some(source_asset.storage_key),
                    content_type: Some(source_asset.content_type),
                    filename: source_asset.filename,
                    size_bytes: Some(source_asset.size_bytes),
                    sha256: source_asset.sha256,
                    metadata_json: serde_json::json!({
                        "route_record_id": placeholder.id,
                        "source_sample_rate_hz": source_asset.sample_rate_hz,
                        "canonical_profile": CanonicalAudioProfile::SpeechRecognition16KhzMonoWav.id()
                    }),
                    retention_policy: "default".to_string(),
                },
                NewDurableJobArtifact {
                    id: canonical_artifact_id.clone(),
                    artifact_kind: RuntimeArtifactKind::Media,
                    artifact_role: RuntimeArtifactRole::InputCanonical,
                    media_asset_id: Some(canonical.asset.id),
                    text_asset_id: None,
                    storage_key: Some(canonical.asset.storage_key),
                    content_type: Some(canonical.asset.content_type),
                    filename: canonical.asset.filename,
                    size_bytes: Some(canonical.asset.size_bytes),
                    sha256: canonical.asset.sha256,
                    metadata_json: serde_json::json!({
                        "route_record_id": placeholder.id,
                        "source_artifact_id": original_artifact_id,
                        "canonical_profile": CanonicalAudioProfile::SpeechRecognition16KhzMonoWav.id(),
                        "timebase": {
                            "source_sample_rate_hz": source_asset.sample_rate_hz,
                            "canonical_sample_rate_hz": canonical.asset.sample_rate_hz
                        }
                    }),
                    retention_policy: "default".to_string(),
                },
            ],
            stages: vec![NewDurableJobStage {
                sequence: 0,
                stage_kind: BATCH_ASR_STAGE_KIND.to_string(),
                capability: Some("asr".to_string()),
                model_id: request_snapshot.model_id,
                max_attempts: 2,
                input_artifact_ids: vec![canonical_artifact_id],
                queue_class: asr_queue_class(duration_secs),
                resource_hints: StageResourceHints {
                    estimated_duration_ms: Some((duration_secs.max(0.0) * 1_000.0) as u64),
                    ..StageResourceHints::default()
                },
            }],
            reservation,
            idempotency_response: serde_json::json!({"record_id": placeholder.id}),
            idempotency_retention_ms: DURABLE_IDEMPOTENCY_RETENTION_MS,
        })
        .await
        .map_err(map_store_error)?;
    if let DurableJobAcceptanceOutcome::ReservationLost = accepted {
        return Err(reservation_lost("Transcription"));
    }

    state.runtime.record_batch_asr_pipeline_job();

    Ok(())
}

fn asr_queue_class(duration_secs: f64) -> QueueClass {
    if duration_secs >= LONG_FORM_ASR_THRESHOLD_SECS {
        QueueClass::LongFormAsr
    } else {
        QueueClass::BatchAsr
    }
}

fn duration_secs_from_millis(duration_ms: Option<u64>) -> Option<f64> {
    duration_ms
        .filter(|duration_ms| *duration_ms > 0)
        .map(|duration_ms| duration_ms as f64 / 1_000.0)
}

pub(crate) fn batch_asr_stage_executor(state: AppState) -> Arc<dyn StageExecutor> {
    Arc::new(BatchAsrStageExecutor { state })
}

struct BatchAsrStageExecutor {
    state: AppState,
}

#[async_trait]
impl StageExecutor for BatchAsrStageExecutor {
    fn stage_kind(&self) -> &'static str {
        BATCH_ASR_STAGE_KIND
    }

    async fn execute(&self, claimed: ClaimedStage) -> anyhow::Result<StageExecutionOutcome> {
        execute_batch_asr_stage(&self.state, claimed, None).await
    }

    async fn execute_with_context(
        &self,
        context: StageExecutionContext,
    ) -> anyhow::Result<StageExecutionOutcome> {
        let claimed = context.claimed().clone();
        execute_batch_asr_stage(&self.state, claimed, Some(context)).await
    }
}

async fn execute_batch_asr_stage(
    state: &AppState,
    claimed: ClaimedStage,
    attempt: Option<StageExecutionContext>,
) -> anyhow::Result<StageExecutionOutcome> {
    if let Some(attempt) = attempt.as_ref() {
        attempt.ensure_active().await?;
    }
    let record_id = claimed
        .job
        .route_record_id
        .clone()
        .ok_or_else(|| anyhow::anyhow!("ASR batch job is missing route_record_id"))?;
    let projection_attempt = attempt
        .as_ref()
        .map(runtime_projection_attempt)
        .transpose()?;
    if let Some(projection_attempt) = projection_attempt.as_ref() {
        state
            .transcription_store
            .bind_runtime_attempt(record_id.clone(), projection_attempt)
            .await?
            .ok_or_else(|| anyhow::anyhow!("ASR attempt no longer owns its route projection"))?;
    }
    let request: BatchTranscriptionRequest =
        serde_json::from_value(claimed.job.request_json.clone())
            .context("Failed to decode ASR batch request")?;
    let owner = TenantScope::from_key(request.tenant_key);
    let principal = work_principal(request.principal.as_ref());
    let mut parsed = request.into_parsed();
    if parsed.duration_secs.is_none() {
        parsed.duration_secs =
            duration_secs_from_millis(claimed.stage.resource_hints.estimated_duration_ms);
    }
    let canonical_audio = resolve_batch_asr_audio(state, &claimed, &owner).await?;

    let (_record, output_artifact) = process_transcription_record(
        state.clone(),
        record_id.clone(),
        parsed,
        claimed.job.correlation_id.clone(),
        principal,
        owner.key(),
        WorkloadClass::Batch,
        None,
        Some(canonical_audio),
        attempt.as_ref(),
        projection_attempt.as_ref(),
        Some(&claimed),
    )
    .await
    .map_err(|err| anyhow::anyhow!(err.message))?;
    let output_artifact = output_artifact
        .ok_or_else(|| anyhow::anyhow!("ASR stage did not publish its primary transcript"))?;

    StageExecutionOutcome::try_new(vec![output_artifact.id])
}

fn runtime_projection_attempt(
    context: &StageExecutionContext,
) -> anyhow::Result<RuntimeProjectionAttempt> {
    let attempt_token = context
        .lease()
        .attempt_token
        .clone()
        .ok_or_else(|| anyhow::anyhow!("Stage attempt is missing its publication token"))?;
    Ok(RuntimeProjectionAttempt::new(
        context.lease().stage_id.clone(),
        attempt_token,
    ))
}

async fn create_transcript_runtime_artifact(
    batch_store: Arc<BatchRuntimeStore>,
    claimed: &ClaimedStage,
    record_id: &str,
    completion: &CompleteTranscriptionRecord,
    attempt: Option<&StageExecutionContext>,
) -> anyhow::Result<crate::batch_runtime::types::RuntimeArtifact> {
    let transcript_payload = serde_json::json!({
        "record_id": record_id,
        "text": completion.transcription.clone(),
        "segments": completion.segments.clone(),
        "words": completion.words.clone(),
        "speaker_attributed_text": completion.speaker_attributed_text.clone(),
        "speaker_turns": completion.speaker_turns.clone(),
        "summary_status": completion.summary_status,
    });
    let transcript_json = serde_json::to_string(&transcript_payload)?;
    let text_asset = batch_store
        .create_text_asset(NewTextAsset {
            raw_text: completion.transcription.clone(),
            normalized_text: Some(completion.transcription.clone()),
            language_hint: completion.language.clone(),
            sha256: Some(sha256_hex(completion.transcription.as_bytes())),
            safety_status: "unchecked".to_string(),
            retention_policy: "default".to_string(),
            structure_json: serde_json::json!({
                "source": "asr_transcript",
                "record_id": record_id
            }),
            // The transcript is the job's tenant's, like its record.
            tenant_scope: asr_job_owner(&claimed.job)?,
        })
        .await?;

    let artifact = NewRuntimeArtifact {
        job_id: claimed.job.id.clone(),
        stage_id: Some(claimed.stage.id.clone()),
        artifact_kind: RuntimeArtifactKind::Transcript,
        artifact_role: RuntimeArtifactRole::OutputPrimary,
        media_asset_id: None,
        text_asset_id: Some(text_asset.id),
        storage_key: None,
        content_type: Some("application/json".to_string()),
        filename: Some(format!("{record_id}.transcript.json")),
        size_bytes: Some(transcript_json.len() as u64),
        sha256: Some(sha256_hex(transcript_json.as_bytes())),
        metadata_json: transcript_payload,
        retention_policy: "default".to_string(),
    };
    if let Some(attempt) = attempt {
        return attempt
            .publish_output_artifact(NewStageOutputArtifact {
                publication_key: "primary_transcript".to_string(),
                artifact_kind: artifact.artifact_kind,
                artifact_role: artifact.artifact_role,
                media_asset_id: artifact.media_asset_id,
                text_asset_id: artifact.text_asset_id,
                storage_key: artifact.storage_key,
                content_type: artifact.content_type,
                filename: artifact.filename,
                size_bytes: artifact.size_bytes,
                sha256: artifact.sha256,
                metadata_json: artifact.metadata_json,
                retention_policy: artifact.retention_policy,
            })
            .await;
    }
    batch_store.create_artifact(artifact).await
}

/// The tenant an ASR job runs for: the record owner its request names.
fn asr_job_owner(job: &RuntimeJob) -> anyhow::Result<TenantScope> {
    let request: BatchTranscriptionRequest = serde_json::from_value(job.request_json.clone())
        .context("Failed to decode ASR batch request")?;
    Ok(TenantScope::from_key(request.tenant_key))
}

/// The audio an ASR stage transcribes, read as `owner`'s: the job's tenant,
/// who owns its record and the canonical copy made of the upload.
async fn resolve_batch_asr_audio(
    state: &AppState,
    claimed: &ClaimedStage,
    owner: &TenantScope,
) -> anyhow::Result<Vec<u8>> {
    let mut legacy_original_only = true;
    for artifact_id in &claimed.stage.input_artifact_ids {
        let artifact = state
            .batch_runtime_store
            .get_artifact(artifact_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("ASR input artifact `{artifact_id}` was not found"))?;
        if artifact.artifact_role != RuntimeArtifactRole::InputCanonical {
            legacy_original_only &= artifact.artifact_role == RuntimeArtifactRole::InputOriginal;
            continue;
        }
        let storage_key = artifact
            .storage_key
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Canonical ASR artifact is missing storage_key"))?;
        return state
            .media_ingest
            .read_object(storage_key, tenant_media_metadata(owner.as_str()))
            .await
            .map(|stored| stored.bytes)
            .context("Failed to read canonical ASR input artifact");
    }

    if !legacy_original_only {
        anyhow::bail!("ASR stage has explicit inputs but no canonical media artifact");
    }

    let record_id = claimed
        .job
        .route_record_id
        .clone()
        .ok_or_else(|| anyhow::anyhow!("ASR batch job is missing route_record_id"))?;
    state
        .transcription_store
        .get_audio(record_id, &RecordScope::Tenant(owner.clone()))
        .await?
        .map(|audio| audio.audio_bytes)
        .ok_or_else(|| anyhow::anyhow!("Legacy ASR route audio payload was not found"))
}

async fn send_transcription_terminal_events(
    event_tx: mpsc::Sender<String>,
    terminal_payload: String,
) {
    // Deltas and progress are intentionally lossy under backpressure, but the
    // terminal result and trailing `done` marker define the stream contract.
    // A connected client can stop polling forever. Preserve ordered terminal
    // delivery for a slow reader, but bound transport waiting so the producer
    // task cannot leak indefinitely.
    if matches!(
        tokio::time::timeout(
            TRANSCRIPTION_TERMINAL_SEND_TIMEOUT,
            event_tx.send(terminal_payload),
        )
        .await,
        Ok(Ok(()))
    ) {
        let _ = tokio::time::timeout(
            TRANSCRIPTION_TERMINAL_SEND_TIMEOUT,
            event_tx.send(
                serde_json::to_string(&StreamDoneEvent { event: "done" }).unwrap_or_default(),
            ),
        )
        .await;
    }
}

/// Deltas and progress are intentionally lossy under backpressure: a drop
/// never blocks the transcription job, but every drop is counted in the
/// `realtime.transcription_stream_backpressure_total` metric and the first
/// drop per stream is warn-logged so silent degradation stays visible.
fn send_stream_event_lossy(
    event_tx: &mpsc::Sender<String>,
    runtime: &RuntimeService,
    backpressure_warned: &std::cell::Cell<bool>,
    what: &'static str,
    payload: String,
) {
    if event_tx.try_send(payload).is_err() {
        runtime.record_transcription_stream_backpressure();
        if !backpressure_warned.replace(true) {
            tracing::warn!(
                what,
                "transcription stream event dropped under backpressure"
            );
        }
    }
}

/// Run a streamed transcription in this process. The job outlives its SSE
/// client: a reload or a closed window stops the events, not the job, and
/// the job page follows it by polling. Cancelling the record aborts the task
/// (`RecordTaskRegistry`), which drops the runtime call and with it
/// the engine request.
fn spawn_transcription_processing_task(
    state: AppState,
    record_id: String,
    parsed: ParsedTranscriptionCreateRequest,
    correlation_id: Option<String>,
    principal: Principal,
    tenant_key: Option<[u8; 32]>,
    workload_class: WorkloadClass,
    event_tx: Option<mpsc::Sender<String>>,
) {
    let tasks = state.transcription_tasks.clone();
    let task_record_id = record_id.clone();
    let task = tokio::spawn(async move {
        let result = process_transcription_record(
            state,
            task_record_id,
            parsed,
            correlation_id,
            principal,
            tenant_key,
            workload_class,
            event_tx.clone(),
            None,
            None,
            None,
            None,
        )
        .await;
        if let Some(tx) = event_tx {
            let payload = match result {
                Ok((record, _)) => serde_json::to_string(&StreamFinalEvent {
                    event: "final",
                    record,
                })
                .unwrap_or_default(),
                Err(err) => serde_json::to_string(&StreamErrorEvent {
                    event: "error",
                    error: err.message,
                })
                .unwrap_or_default(),
            };
            send_transcription_terminal_events(tx, payload).await;
        }
    });
    tasks.insert(&record_id, task.abort_handle());
}

async fn process_transcription_record(
    state: AppState,
    record_id: String,
    parsed: ParsedTranscriptionCreateRequest,
    correlation_id: Option<String>,
    principal: Principal,
    tenant_key: Option<[u8; 32]>,
    workload_class: WorkloadClass,
    event_tx: Option<mpsc::Sender<String>>,
    audio_override: Option<Vec<u8>>,
    attempt: Option<&StageExecutionContext>,
    projection_attempt: Option<&RuntimeProjectionAttempt>,
    batch_publication: Option<&ClaimedStage>,
) -> Result<
    (
        TranscriptionRecord,
        Option<crate::batch_runtime::types::RuntimeArtifact>,
    ),
    ApiError,
> {
    let transcription_store = state.transcription_store.clone();
    let result = process_transcription_record_inner(
        state,
        record_id.clone(),
        parsed,
        correlation_id,
        principal,
        tenant_key,
        workload_class,
        event_tx,
        audio_override,
        attempt,
        projection_attempt,
        batch_publication,
    )
    .await;
    if let Err(err) = &result {
        match projection_attempt {
            Some(projection_attempt) => {
                let _ = transcription_store
                    .fail_record_for_attempt(record_id, projection_attempt, err.message.clone())
                    .await;
            }
            None => {
                let _ = transcription_store
                    .update_processing_status(
                        record_id,
                        TranscriptionProcessingStatus::Failed,
                        Some(err.message.clone()),
                        &RecordScope::All,
                    )
                    .await;
            }
        }
    }
    result
}

/// What a speech-to-text job asks the quota hook for, when it is queued.
fn stt_check(parsed: &ParsedTranscriptionCreateRequest) -> InferenceCheck {
    InferenceCheck::audio(
        izwi_hooks::usage_keys::route_class::STT_JOB,
        izwi_core::resolve_asr_model_variant(parsed.model_id.as_deref()).dir_name(),
        parsed.duration_secs,
    )
}

/// Transcribe a record and complete it. What the transcription used is
/// committed to the quota hook for `principal`, the caller that created the
/// work, once the record is complete.
async fn process_transcription_record_inner(
    state: AppState,
    record_id: String,
    parsed: ParsedTranscriptionCreateRequest,
    correlation_id: Option<String>,
    principal: Principal,
    tenant_key: Option<[u8; 32]>,
    workload_class: WorkloadClass,
    event_tx: Option<mpsc::Sender<String>>,
    audio_override: Option<Vec<u8>>,
    attempt: Option<&StageExecutionContext>,
    projection_attempt: Option<&RuntimeProjectionAttempt>,
    batch_publication: Option<&ClaimedStage>,
) -> Result<
    (
        TranscriptionRecord,
        Option<crate::batch_runtime::types::RuntimeArtifact>,
    ),
    ApiError,
> {
    if let Some(attempt) = attempt {
        attempt
            .ensure_active()
            .await
            .map_err(|err| ApiError::internal(err.to_string()))?;
    }
    let runtime = state.runtime.clone();
    let transcription_store = state.transcription_store.clone();
    let send_event = |payload: String| {
        if let Some(tx) = &event_tx {
            let _ = tx.try_send(payload);
        }
    };
    let permit = state
        .acquire_owned_workload_permit(workload_class)
        .await
        .map_err(|_| ApiError::internal("Server is shutting down"))?;
    // The record owner's tenant: one tenant's jobs queue fairly against
    // another's in the engine.
    let mut runtime_context = permit.runtime_context();
    runtime_context.tenant_key = tenant_key;

    match projection_attempt {
        Some(projection_attempt) => transcription_store
            .update_processing_status_for_attempt(
                record_id.clone(),
                projection_attempt,
                TranscriptionProcessingStatus::Processing,
                None,
            )
            .await
            .map_err(map_store_error)?
            .ok_or_else(|| ApiError::internal("ASR attempt lost its route projection"))?,
        None => transcription_store
            .update_processing_status(
                record_id.clone(),
                TranscriptionProcessingStatus::Processing,
                None,
                &RecordScope::All,
            )
            .await
            .map_err(map_store_error)?
            .ok_or_else(|| ApiError::not_found("Transcription record not found"))?,
    };
    let initial_progress = transcription_processing_progress();
    match projection_attempt {
        Some(projection_attempt) => transcription_store
            .update_processing_progress_for_attempt(
                record_id.clone(),
                projection_attempt,
                Some(initial_progress.clone()),
            )
            .await
            .map_err(map_store_error)?,
        None => transcription_store
            .update_processing_progress(record_id.clone(), Some(initial_progress.clone()))
            .await
            .map_err(map_store_error)?,
    };
    send_event(progress_event_payload(initial_progress));
    send_event(serde_json::to_string(&StreamStartEvent { event: "start" }).unwrap_or_default());

    let audio_bytes = match audio_override {
        Some(audio_bytes) => audio_bytes,
        None => {
            transcription_store
                .get_audio(record_id.clone(), &RecordScope::All)
                .await
                .map_err(map_store_error)?
                .ok_or_else(|| ApiError::not_found("Transcription audio payload not found"))?
                .audio_bytes
        }
    };
    let delta_tx = event_tx.clone();
    let progress_tx = event_tx.clone();
    let delta_runtime = runtime.clone();
    let progress_runtime = runtime.clone();
    let delta_backpressure_warned = std::cell::Cell::new(false);
    let progress_backpressure_warned = std::cell::Cell::new(false);
    let progress_store = transcription_store.clone();
    let progress_record_id = record_id.clone();
    let progress_attempt = projection_attempt.cloned();
    let started = Instant::now();
    let model_id = parsed.model_id.clone();
    let aligner_model_id = parsed.aligner_model_id.clone();
    let requested_language = parsed.language.clone();
    let generate_summary = parsed.generate_summary;

    // Keep transcription processing unbounded by wall-clock timeout so valid
    // long jobs can finish and persist successfully.
    let input_duration_secs = parsed.duration_secs.unwrap_or_default();
    let artifacts = match parsed.record_mode {
        TranscriptionRecordMode::Transcription => {
            generate_transcription_artifacts(
                runtime.clone(),
                audio_bytes.as_slice(),
                model_id.as_deref(),
                aligner_model_id.as_deref(),
                requested_language.as_deref(),
                parsed.task(),
                parsed.include_timestamps,
                input_duration_secs,
                correlation_id.as_deref(),
                runtime_context,
                move |delta| {
                    if let Some(tx) = &delta_tx {
                        send_stream_event_lossy(
                            tx,
                            &delta_runtime,
                            &delta_backpressure_warned,
                            "delta",
                            serde_json::to_string(&StreamDeltaEvent {
                                event: "delta",
                                delta,
                            })
                            .unwrap_or_default(),
                        );
                    }
                },
                move |progress| {
                    if let Some(tx) = &progress_tx {
                        send_stream_event_lossy(
                            tx,
                            &progress_runtime,
                            &progress_backpressure_warned,
                            "progress",
                            progress_event_payload(progress.clone()),
                        );
                    }
                    let store = progress_store.clone();
                    let id = progress_record_id.clone();
                    let attempt = progress_attempt.clone();
                    tokio::spawn(async move {
                        let _ = match attempt.as_ref() {
                            Some(attempt) => {
                                store
                                    .update_processing_progress_for_attempt(
                                        id,
                                        attempt,
                                        Some(progress),
                                    )
                                    .await
                            }
                            None => store.update_processing_progress(id, Some(progress)).await,
                        };
                    });
                },
            )
            .await?
        }
        TranscriptionRecordMode::SpeakerAttributedAsr => {
            generate_speaker_attributed_asr_artifacts(
                runtime,
                audio_bytes.as_slice(),
                model_id.as_deref(),
                requested_language.as_deref(),
                parsed.min_speakers,
                parsed.max_speakers,
                input_duration_secs,
                move |progress| {
                    if let Some(tx) = &progress_tx {
                        send_stream_event_lossy(
                            tx,
                            &progress_runtime,
                            &progress_backpressure_warned,
                            "progress",
                            progress_event_payload(progress.clone()),
                        );
                    }
                    let store = progress_store.clone();
                    let id = progress_record_id.clone();
                    let attempt = progress_attempt.clone();
                    tokio::spawn(async move {
                        let _ = match attempt.as_ref() {
                            Some(attempt) => {
                                store
                                    .update_processing_progress_for_attempt(
                                        id,
                                        attempt,
                                        Some(progress),
                                    )
                                    .await
                            }
                            None => store.update_processing_progress(id, Some(progress)).await,
                        };
                    });
                },
            )
            .await?
        }
    };

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let rtf =
        (artifacts.duration_secs > 0.0).then_some((elapsed_ms / 1000.0) / artifacts.duration_secs);
    let (summary_status, summary_model_id) =
        initial_summary_state(artifacts.text.as_str(), generate_summary);
    if let Some(attempt) = attempt {
        attempt
            .ensure_active()
            .await
            .map_err(|err| ApiError::internal(err.to_string()))?;
    }
    let completion = CompleteTranscriptionRecord {
        transcription_mode: artifacts.transcription_mode,
        model_id,
        aligner_model_id: artifacts.aligner_model_id,
        language: artifacts.language,
        duration_secs: Some(artifacts.duration_secs),
        processing_time_ms: elapsed_ms,
        rtf,
        transcription: artifacts.text,
        segments: artifacts.segments,
        words: artifacts.words,
        speaker_attributed_text: artifacts.speaker_attributed_text,
        speaker_turns: artifacts.speaker_turns,
        saa_status: artifacts.saa_status,
        saa_warnings: artifacts.saa_warnings,
        alignment_warnings: artifacts.alignment_warnings,
        summary_status,
        summary_model_id,
        summary_text: None,
        summary_error: None,
        summary_updated_at: None,
    };
    let output_artifact = match batch_publication {
        Some(claimed) => Some(
            create_transcript_runtime_artifact(
                state.batch_runtime_store.clone(),
                claimed,
                &record_id,
                &completion,
                attempt,
            )
            .await
            .map_err(|err| ApiError::internal(err.to_string()))?,
        ),
        None => None,
    };
    if let Some(attempt) = attempt {
        attempt
            .ensure_active()
            .await
            .map_err(|err| ApiError::internal(err.to_string()))?;
    }
    let record = match projection_attempt {
        Some(projection_attempt) => {
            transcription_store
                .complete_record_for_attempt(record_id, projection_attempt, completion)
                .await
        }
        None => {
            transcription_store
                .complete_record(record_id, completion)
                .await
        }
    }
    .map_err(map_store_error)?
    .ok_or_else(|| ApiError::internal("ASR attempt lost its route projection"))?;
    let usage = UsageReporter::new(
        &state.enterprise_hooks,
        principal,
        correlation_id.clone().unwrap_or_else(|| record.id.clone()),
    );
    usage.commit(
        &InferenceUsage::untokenized(
            izwi_hooks::usage_keys::route_class::STT_JOB,
            izwi_core::resolve_asr_model_variant(record.model_id.as_deref()).dir_name(),
        )
        .with_audio_input(record.duration_secs.unwrap_or_default()),
    );
    maybe_spawn_summary_generation(state, &record, correlation_id, Some(usage));
    Ok((record, output_artifact))
}

async fn generate_transcription_artifacts<F, P>(
    runtime: std::sync::Arc<izwi_core::RuntimeService>,
    audio_bytes: &[u8],
    model_id: Option<&str>,
    aligner_model_id: Option<&str>,
    requested_language: Option<&str>,
    task: AsrTaskOptions,
    include_timestamps: bool,
    input_duration_secs: f64,
    correlation_id: Option<&str>,
    runtime_context: RuntimeRequestContext,
    on_delta: F,
    on_progress: P,
) -> Result<GeneratedTranscriptionArtifacts, ApiError>
where
    F: FnMut(String) + Send + 'static,
    P: FnMut(AsrProgress) + Send + 'static,
{
    let progress_callback = std::sync::Arc::new(std::sync::Mutex::new(on_progress));
    let runtime_progress_callback = progress_callback.clone();
    let translates = task.translate_to.is_some();
    // A model that times words itself (Nemotron 3.5 Transcribe's CTC head)
    // is asked to; its words replace the forced aligner's below.
    let native_word_timestamps = include_timestamps
        && izwi_core::resolve_asr_model_variant(model_id).supports_native_word_timestamps();
    let output = runtime
        .asr_transcribe_bytes_with_progress_and_runtime_context(
            audio_bytes,
            model_id,
            requested_language,
            task,
            correlation_id,
            runtime_context,
            native_word_timestamps,
            on_delta,
            move |progress| {
                if let Ok(mut callback) = runtime_progress_callback.lock() {
                    callback(progress);
                }
            },
        )
        .await
        .map_err(core_api_error)?;

    // A translation's record keeps the spoken language it named, so a retry
    // translates the same speech again; the target is stored on its own.
    let resolved_language = if translates {
        requested_language.map(str::to_string)
    } else {
        output
            .language
            .clone()
            .or_else(|| requested_language.map(|value| value.to_string()))
    };

    let model_words = if native_word_timestamps {
        crate::api::openai::audio::transcriptions::extract_model_timestamp_words(
            output.asr_diagnostics.as_ref(),
        )
        .into_iter()
        .map(|word| TranscriptionWordRecord {
            word: word.word,
            start: word.start,
            end: word.end,
        })
        .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let (aligner_model_id, words, segments, alignment_warnings) = if !model_words.is_empty() {
        let segments = build_segment_records(output.text.as_str(), &model_words);
        (None, model_words, segments, Vec::new())
    } else if include_timestamps && !output.text.trim().is_empty() {
        if let Ok(mut callback) = progress_callback.lock() {
            callback(transcription_aligning_progress(input_duration_secs));
        }
        let resolved_aligner_model_id =
            aligner_model_id.unwrap_or(DEFAULT_TRANSCRIPTION_ALIGNER_MODEL);
        // Each long-form chunk's text is aligned against its own range.
        // The transcript already succeeded: an aligner failure costs the
        // word timings and is reported as a warning, not a job failure.
        let alignment = align_transcript(
            output.text.as_str(),
            output.duration_secs,
            output.asr_diagnostics.as_ref(),
            |windows| {
                runtime.force_align_windows_bytes_with_model_and_language(
                    audio_bytes,
                    windows,
                    resolved_language.as_deref(),
                    Some(resolved_aligner_model_id),
                )
            },
        )
        .await;
        let (words, segments, warnings) =
            transcription_alignment_artifacts(output.text.as_str(), alignment);
        (
            Some(resolved_aligner_model_id.to_string()),
            words,
            segments,
            warnings,
        )
    } else {
        (None, Vec::new(), Vec::new(), Vec::new())
    };

    Ok(GeneratedTranscriptionArtifacts {
        transcription_mode: TranscriptionRecordMode::Transcription,
        text: output.text,
        language: resolved_language,
        duration_secs: input_duration_secs,
        aligner_model_id,
        segments,
        words,
        speaker_attributed_text: None,
        speaker_turns: Vec::new(),
        saa_status: SpeakerAttributedAsrStatus::NotRequested,
        saa_warnings: Vec::new(),
        alignment_warnings,
    })
}

/// Word and segment records from a windowed alignment, with one warning per
/// window that fell back to interval timings, or the failure that left the
/// transcript without word timestamps.
fn transcription_alignment_artifacts(
    text: &str,
    alignment: izwi_core::Result<WindowedAlignment>,
) -> (
    Vec<TranscriptionWordRecord>,
    Vec<TranscriptionSegmentRecord>,
    Vec<String>,
) {
    match alignment {
        Ok(alignment) => {
            let words = alignments_to_word_records(&alignment.words());
            let segments = build_segment_records(text, &words);
            (words, segments, alignment.warnings())
        }
        Err(err) => {
            tracing::warn!(
                "Forced alignment failed; transcript kept without word timestamps: {err}"
            );
            (
                Vec::new(),
                Vec::new(),
                vec![format!(
                    "Word timestamps unavailable: forced alignment failed: {err}"
                )],
            )
        }
    }
}

async fn generate_speaker_attributed_asr_artifacts<P>(
    runtime: std::sync::Arc<izwi_core::RuntimeService>,
    audio_bytes: &[u8],
    model_id: Option<&str>,
    requested_language: Option<&str>,
    min_speakers: Option<usize>,
    max_speakers: Option<usize>,
    input_duration_secs: f64,
    on_progress: P,
) -> Result<GeneratedTranscriptionArtifacts, ApiError>
where
    P: FnMut(AsrProgress) + Send + 'static,
{
    let output = runtime
        .speaker_attributed_asr_bytes_with_progress(
            audio_bytes,
            model_id,
            requested_language,
            min_speakers,
            max_speakers,
            on_progress,
        )
        .await
        .map_err(core_api_error)?;
    let resolved_language = output
        .language
        .clone()
        .or_else(|| requested_language.map(|value| value.to_string()));
    let saa_status = match output.status {
        RuntimeSpeakerAttributedAsrStatus::Ready => SpeakerAttributedAsrStatus::Ready,
        RuntimeSpeakerAttributedAsrStatus::Warning => SpeakerAttributedAsrStatus::Warning,
    };
    let speaker_turns = output
        .speaker_turns
        .into_iter()
        .map(|turn| SpeakerAttributedTurnRecord {
            speaker: turn.speaker,
            text: turn.text,
            start: turn.start_secs,
            end: turn.end_secs,
        })
        .collect::<Vec<_>>();

    Ok(GeneratedTranscriptionArtifacts {
        transcription_mode: TranscriptionRecordMode::SpeakerAttributedAsr,
        text: output.text.clone(),
        language: resolved_language,
        duration_secs: input_duration_secs,
        aligner_model_id: None,
        segments: Vec::new(),
        words: Vec::new(),
        speaker_attributed_text: Some(output.text),
        speaker_turns,
        saa_status,
        saa_warnings: output.warnings,
        alignment_warnings: Vec::new(),
    })
}

fn progress_event_payload(progress: AsrProgress) -> String {
    serde_json::to_string(&StreamProgressEvent {
        event: "progress",
        progress,
    })
    .unwrap_or_default()
}

fn transcription_processing_progress() -> AsrProgress {
    AsrProgress {
        phase: AsrProgressPhase::Processing,
        current_chunk: None,
        total_chunks: None,
        processed_audio_secs: None,
        total_audio_secs: None,
        percent: None,
    }
}

fn transcription_aligning_progress(duration_secs: f64) -> AsrProgress {
    let duration_secs = if duration_secs.is_finite() && duration_secs >= 0.0 {
        Some(duration_secs)
    } else {
        None
    };
    AsrProgress {
        phase: AsrProgressPhase::Aligning,
        current_chunk: None,
        total_chunks: None,
        processed_audio_secs: duration_secs,
        total_audio_secs: duration_secs,
        percent: Some(100.0),
    }
}

async fn parse_create_request(req: Request) -> Result<ParsedTranscriptionCreateRequest, ApiError> {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    if content_type.starts_with("application/json") {
        let Json(payload) = req
            .extract::<Json<JsonCreateRequest>, _>()
            .await
            .map_err(|e| ApiError::bad_request(format!("Invalid JSON payload: {e}")))?;

        let model_id = payload.model_id.or(payload.model);
        let audio_payload = decode_base64_audio_payload(payload.audio_base64.as_str())?;
        let inspection =
            inspect_audio_payload_canonical_with_diagnostics("transcription.create", &audio_payload)?;
        let audio_mime_type = audio_payload
            .content_type_hint()
            .map(str::to_string)
            .unwrap_or_else(|| "audio/wav".to_string());

        return Ok(ParsedTranscriptionCreateRequest {
            audio_bytes: audio_payload.bytes,
            audio_mime_type: Some(audio_mime_type),
            audio_filename: None,
            duration_secs: Some(f64::from(inspection.duration_secs)),
            record_mode: TranscriptionRecordMode::Transcription,
            model_id,
            aligner_model_id: sanitize_optional(payload.aligner_model_id),
            language: sanitize_optional(payload.language),
            target_language: sanitize_optional(payload.target_language),
            keywords: payload
                .keywords
                .map(KeywordsField::into_keywords)
                .unwrap_or_default(),
            style: AsrTranscriptStyle {
                digits: payload.digits,
                filler: payload.filler,
                verbatim: payload.verbatim,
            },
            include_timestamps: payload
                .include_timestamps
                .or(payload.word_timestamps)
                .unwrap_or(false),
            stream: payload.stream.unwrap_or(false),
            generate_summary: payload.generate_summary.unwrap_or(false),
            min_speakers: payload.min_speakers,
            max_speakers: payload.max_speakers,
        });
    }

    if content_type.starts_with("multipart/form-data") {
        let mut multipart = req
            .extract::<Multipart, _>()
            .await
            .map_err(|e| ApiError::bad_request(format!("Invalid multipart payload: {e}")))?;

        let mut out = ParsedTranscriptionCreateRequest::default();

        while let Some(field) = multipart.next_field().await.map_err(|err| {
            multipart_upload_error("Transcription", "field", AUDIO_UPLOAD_LIMIT_BYTES, err)
        })? {
            let name = field.name().unwrap_or_default().to_string();
            match name.as_str() {
                "file" | "audio" => {
                    if let Some(payload) = read_multipart_audio_file_payload(
                        field,
                        "Transcription",
                        &name,
                        AUDIO_UPLOAD_LIMIT_BYTES,
                    )
                    .await?
                    {
                        let inspection = inspect_audio_payload_canonical_with_diagnostics(
                            "transcription.create",
                            &payload,
                        )?;
                        out.audio_filename = payload.filename;
                        out.audio_mime_type = payload.source_mime_type;
                        out.audio_bytes = payload.bytes;
                        out.duration_secs = Some(f64::from(inspection.duration_secs));
                    }
                }
                "audio_base64" => {
                    if let Some(payload) = read_multipart_audio_base64_payload(
                        field,
                        "Transcription",
                        "audio_base64",
                        AUDIO_UPLOAD_LIMIT_BYTES,
                    )
                    .await?
                    {
                        let inspection = inspect_audio_payload_canonical_with_diagnostics(
                            "transcription.create",
                            &payload,
                        )?;
                        if out.audio_mime_type.is_none() {
                            out.audio_mime_type = payload.content_type_hint().map(str::to_string);
                        }
                        out.audio_bytes = payload.bytes;
                        out.duration_secs = Some(f64::from(inspection.duration_secs));
                    }
                }
                "model" | "model_id" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{name}' field: {e}"
                        ))
                    })?;
                    out.model_id = sanitize_optional(Some(text));
                }
                "aligner_model" | "aligner_model_id" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{name}' field: {e}"
                        ))
                    })?;
                    out.aligner_model_id = sanitize_optional(Some(text));
                }
                "language" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'language' field: {e}"
                        ))
                    })?;
                    out.language = sanitize_optional(Some(text));
                }
                "target_language" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'target_language' field: {e}"
                        ))
                    })?;
                    out.target_language = sanitize_optional(Some(text));
                }
                "keywords" | "keywords[]" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{name}' field: {e}"
                        ))
                    })?;
                    out.keywords.extend(split_keywords(&text));
                }
                "digits" | "filler" | "verbatim" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{name}' field: {e}"
                        ))
                    })?;
                    // An empty field leaves the model's default.
                    let value = (!text.trim().is_empty()).then(|| parse_bool(text.as_str()));
                    match name.as_str() {
                        "digits" => out.style.digits = value,
                        "filler" => out.style.filler = value,
                        _ => out.style.verbatim = value,
                    }
                }
                "include_timestamps" | "word_timestamps" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart '{name}' field: {e}"
                        ))
                    })?;
                    out.include_timestamps = parse_bool(text.as_str());
                }
                "stream" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'stream' field: {e}"
                        ))
                    })?;
                    out.stream = parse_bool(text.as_str());
                }
                "generate_summary" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'generate_summary' field: {e}"
                        ))
                    })?;
                    out.generate_summary = parse_bool(text.as_str());
                }
                "min_speakers" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'min_speakers' field: {e}"
                        ))
                    })?;
                    out.min_speakers = parse_optional_usize(text.as_str(), "min_speakers")?;
                }
                "max_speakers" => {
                    let text = field.text().await.map_err(|e| {
                        ApiError::bad_request(format!(
                            "Failed reading multipart 'max_speakers' field: {e}"
                        ))
                    })?;
                    out.max_speakers = parse_optional_usize(text.as_str(), "max_speakers")?;
                }
                _ => {}
            }
        }

        if out.audio_bytes.is_empty() {
            return Err(ApiError::bad_request(
                "Missing audio input (`file` or `audio_base64`)",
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

fn prepare_create_request(parsed: &mut ParsedTranscriptionCreateRequest) -> Result<(), ApiError> {
    if parsed.record_mode != TranscriptionRecordMode::SpeakerAttributedAsr {
        validate_batch_transcription_model(parsed.model_id.as_deref())?;
        validate_transcription_language(parsed.model_id.as_deref(), parsed.language.as_deref())?;
        validate_asr_task_request(
            parsed.model_id.as_deref(),
            parsed.language.as_deref(),
            None,
            &parsed.task(),
            parsed.include_timestamps,
        )?;
        crate::api::transcript_alignment::reject_removed_aligner(
            parsed.aligner_model_id.as_deref(),
        )?;
        return Ok(());
    }

    if parsed.stream {
        return Err(ApiError::bad_request(
            "Streaming speaker-attributed ASR jobs are not supported. Submit a non-streaming `job_kind=speaker_attributed_asr` request.",
        ));
    }
    validate_speaker_bounds(parsed.min_speakers, parsed.max_speakers)?;
    validate_speaker_attributed_asr_model(parsed.model_id.as_deref())?;
    let model_id = parsed
        .model_id
        .get_or_insert_with(|| DEFAULT_SPEAKER_ATTRIBUTED_ASR_MODEL.to_string());
    validate_transcription_language(Some(model_id), parsed.language.as_deref())?;
    validate_asr_task_request(
        Some(model_id),
        parsed.language.as_deref(),
        None,
        &AsrTaskOptions::new(parsed.target_language.clone(), parsed.keywords.clone())
            .with_style(parsed.style),
        false,
    )?;
    parsed.aligner_model_id = None;
    parsed.include_timestamps = false;
    Ok(())
}

/// Reject a language the routed model does not support (Granite Speech
/// publishes its list) when the job is created, not when it runs.
fn validate_transcription_language(
    model_id: Option<&str>,
    language: Option<&str>,
) -> Result<(), ApiError> {
    izwi_core::validate_asr_language(izwi_core::resolve_asr_model_variant(model_id), language)
        .map_err(|err| ApiError::bad_request(err.to_string()))
}

fn validate_batch_transcription_model(model_id: Option<&str>) -> Result<(), ApiError> {
    let Some(raw_model_id) = model_id else {
        return Ok(());
    };

    let variant = parse_model_variant(raw_model_id)
        .map_err(|err| ApiError::bad_request(format!("Invalid transcription model: {err}")))?;
    if !(variant.is_asr() || variant.is_voxtral() || variant.is_audio_chat()) {
        return Err(ApiError::bad_request(format!(
            "{variant} does not support batch transcription."
        )));
    }
    Ok(())
}

fn validate_speaker_attributed_asr_model(model_id: Option<&str>) -> Result<(), ApiError> {
    let Some(raw_model_id) = model_id else {
        return Ok(());
    };

    let variant = parse_model_variant(raw_model_id).map_err(|err| {
        ApiError::bad_request(format!("Invalid speaker-attributed ASR model: {err}"))
    })?;
    if !variant.supports_speaker_attributed_asr() {
        return Err(ApiError::bad_request(format!(
            "{variant} does not attribute speakers; use {DEFAULT_SPEAKER_ATTRIBUTED_ASR_MODEL} or Nemotron-3.5-Transcribe-30B-A4B-FP8.",
        )));
    }
    Ok(())
}

fn validate_speaker_bounds(
    min_speakers: Option<usize>,
    max_speakers: Option<usize>,
) -> Result<(), ApiError> {
    if let (Some(min), Some(max)) = (min_speakers, max_speakers) {
        if min > max {
            return Err(ApiError::bad_request(
                "`min_speakers` cannot be greater than `max_speakers`.",
            ));
        }
    }

    Ok(())
}

fn parse_optional_usize(raw: &str, field: &str) -> Result<Option<usize>, ApiError> {
    let value = raw.trim();
    if value.is_empty() {
        return Ok(None);
    }
    value
        .parse::<usize>()
        .map(Some)
        .map_err(|_| ApiError::bad_request(format!("`{field}` must be a non-negative integer.")))
}

fn parse_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn sanitize_optional(raw: Option<String>) -> Option<String> {
    raw.map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[cfg(test)]
fn multipart_field_api_error(
    field_name: &str,
    status: StatusCode,
    raw: impl AsRef<str>,
) -> ApiError {
    crate::api::speech_text_upload::multipart_upload_api_error(
        "Transcription",
        field_name,
        AUDIO_UPLOAD_LIMIT_BYTES,
        status,
        raw,
    )
}

fn alignments_to_word_records(alignments: &[(String, u32, u32)]) -> Vec<TranscriptionWordRecord> {
    alignments
        .iter()
        .filter_map(|(word, start_ms, end_ms)| {
            if end_ms <= start_ms {
                return None;
            }

            let token = word.trim();
            if token.is_empty() {
                return None;
            }

            Some(TranscriptionWordRecord {
                word: token.to_string(),
                start: *start_ms as f32 / 1000.0,
                end: *end_ms as f32 / 1000.0,
            })
        })
        .collect()
}

fn build_segment_records(
    transcription: &str,
    words: &[TranscriptionWordRecord],
) -> Vec<TranscriptionSegmentRecord> {
    if words.is_empty() {
        return Vec::new();
    }

    let original_tokens = transcription.split_whitespace().collect::<Vec<_>>();
    let use_original_tokens = original_tokens.len() == words.len();
    let mut segments = Vec::new();
    let mut segment_start = 0usize;

    for idx in 1..=words.len() {
        let should_break = if idx >= words.len() {
            true
        } else {
            should_break_segment(
                words,
                segment_start,
                idx,
                &original_tokens,
                use_original_tokens,
            )
        };

        if !should_break {
            continue;
        }

        let segment_end = idx.saturating_sub(1);
        let start = words[segment_start].start;
        let end = words[segment_end].end;
        let text = if use_original_tokens {
            original_tokens[segment_start..=segment_end].join(" ")
        } else {
            words[segment_start..=segment_end]
                .iter()
                .map(|word| word.word.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        };

        if !text.trim().is_empty() && end > start {
            segments.push(TranscriptionSegmentRecord {
                start,
                end,
                text,
                word_start: segment_start,
                word_end: segment_end,
            });
        }

        segment_start = idx;
    }

    segments
}

fn should_break_segment(
    words: &[TranscriptionWordRecord],
    segment_start: usize,
    next_index: usize,
    original_tokens: &[&str],
    use_original_tokens: bool,
) -> bool {
    let previous = &words[next_index - 1];
    let current = &words[next_index];
    let segment_duration = previous.end - words[segment_start].start;
    let segment_word_count = next_index - segment_start;
    let gap = current.start - previous.end;
    let previous_token = if use_original_tokens {
        original_tokens
            .get(next_index - 1)
            .copied()
            .unwrap_or(previous.word.as_str())
    } else {
        previous.word.as_str()
    };

    gap >= SEGMENT_GAP_BREAK_SECS
        || segment_word_count >= MAX_SEGMENT_WORDS
        || segment_duration >= MAX_SEGMENT_DURATION_SECS
        || (segment_word_count >= MIN_SENTENCE_BREAK_WORDS
            && previous_token.ends_with(['.', '!', '?']))
}

fn initial_summary_state(
    transcription: &str,
    generate_summary: bool,
) -> (TranscriptionSummaryStatus, Option<String>) {
    if !generate_summary || transcription.trim().is_empty() {
        (TranscriptionSummaryStatus::NotRequested, None)
    } else {
        (
            TranscriptionSummaryStatus::Pending,
            Some(DEFAULT_SUMMARY_MODEL.to_string()),
        )
    }
}

/// Summarize `record` when it asked for a summary, for `usage`'s principal.
fn maybe_spawn_summary_generation(
    state: AppState,
    record: &TranscriptionRecord,
    correlation_id: Option<String>,
    usage: Option<UsageReporter>,
) {
    if record.summary_status != TranscriptionSummaryStatus::Pending {
        return;
    }

    spawn_summary_generation_task(
        state,
        record.id.clone(),
        record.transcription.clone(),
        correlation_id,
        usage,
    );
}

fn spawn_summary_generation_task(
    state: AppState,
    record_id: String,
    transcription: String,
    correlation_id: Option<String>,
    usage: Option<UsageReporter>,
) {
    let transcription_store = state.transcription_store.clone();
    let job = match parse_chat_model_variant(Some(DEFAULT_SUMMARY_MODEL)) {
        Ok(variant) => SummaryJob {
            kind: SummaryKind::Transcript,
            variant,
            transcript: transcription,
            correlation_id,
            timeout_secs: state.request_timeout_secs,
            usage,
        },
        Err(err) => {
            tracing::error!("transcription summary model is invalid: {err}");
            return;
        }
    };
    spawn_summary_generation(state, job, move |result| async move {
        let summary_update = match result {
            Ok(summary_text) => UpdateTranscriptionSummary {
                status: TranscriptionSummaryStatus::Ready,
                model_id: Some(DEFAULT_SUMMARY_MODEL.to_string()),
                text: Some(summary_text),
                error: None,
                updated_at: None,
            },
            Err(err) => UpdateTranscriptionSummary {
                status: TranscriptionSummaryStatus::Failed,
                model_id: Some(DEFAULT_SUMMARY_MODEL.to_string()),
                text: None,
                error: Some(err),
                updated_at: None,
            },
        };
        if let Err(err) = transcription_store
            .update_summary(record_id.clone(), summary_update, &RecordScope::All)
            .await
        {
            tracing::warn!(
                "transcription summary persist failed: record_id={} error={}",
                record_id,
                err
            );
        }
    });
}

fn map_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Transcription storage error")
}

fn map_media_ingest_error(err: MediaIngestError) -> ApiError {
    if err.is_invalid_input() {
        ApiError::bad_request(err.to_string())
    } else {
        ApiError::internal(format!("Transcription media ingest error: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use axum::{
        body::Body,
        http::{header, StatusCode},
    };
    use base64::Engine as _;
    use izwi_core::audio::{AudioEncoder, AudioFormat};
    use izwi_core::{AsrProgress, AsrProgressPhase};

    use super::{
        alignments_to_word_records, asr_queue_class, build_segment_records,
        duration_secs_from_millis, initial_summary_state, multipart_field_api_error, parse_bool,
        parse_create_request, progress_event_payload, send_stream_event_lossy,
        send_transcription_terminal_events, validate_batch_transcription_model, QueueClass,
        TranscriptionSummaryStatus, TranscriptionWordRecord, TRANSCRIPTION_TERMINAL_SEND_TIMEOUT,
    };
    use super::{
        prepare_create_request, BatchTranscriptionRequest, ParsedTranscriptionCreateRequest,
        TranscriptionRecordMode,
    };
    use izwi_core::RuntimeService;
    use tokio::sync::mpsc;

    #[test]
    fn a_retry_keeps_timestamps_the_model_timed_itself() {
        let record = |aligner_model_id: Option<&str>, words: Vec<TranscriptionWordRecord>| {
            crate::transcription_store::TranscriptionRecord {
                id: "record".into(),
                created_at: 0,
                transcription_mode: TranscriptionRecordMode::Transcription,
                model_id: Some("Nemotron-3.5-Transcribe-30B-A4B-FP8".into()),
                aligner_model_id: aligner_model_id.map(str::to_string),
                language: None,
                target_language: None,
                keywords: Vec::new(),
                transcript_style: Default::default(),
                processing_status: Default::default(),
                processing_error: None,
                processing_progress: None,
                duration_secs: Some(1.0),
                processing_time_ms: 0.0,
                rtf: None,
                audio_mime_type: "audio/wav".into(),
                audio_filename: None,
                transcription: "hello".into(),
                segments: Vec::new(),
                words,
                speaker_attributed_text: None,
                speaker_turns: Vec::new(),
                saa_status: Default::default(),
                saa_warnings: Vec::new(),
                alignment_warnings: Vec::new(),
                summary_status: TranscriptionSummaryStatus::NotRequested,
                summary_model_id: None,
                summary_text: None,
                summary_error: None,
                summary_updated_at: None,
                tenant_scope: "anonymous".into(),
            }
        };
        let word = TranscriptionWordRecord {
            word: "hello".into(),
            start: 0.1,
            end: 0.4,
        };
        // Native word timestamps leave no aligner id on the record.
        assert!(
            super::retry_create_request(&record(None, vec![word.clone()]), Vec::new())
                .include_timestamps
        );
        assert!(
            super::retry_create_request(
                &record(Some("Qwen3-ForcedAligner-0.6B"), Vec::new()),
                Vec::new()
            )
            .include_timestamps
        );
        assert!(
            !super::retry_create_request(&record(None, Vec::new()), Vec::new()).include_timestamps
        );
    }

    #[tokio::test]
    async fn long_transcripts_get_timestamps_per_chunk_window() {
        use crate::api::transcript_alignment::align_transcript;
        use crate::api::transcript_alignment::tests::{
            chunked_diagnostics, stub_windowed_alignment,
        };

        let diagnostics = chunked_diagnostics(&[
            (0.0, 29.99, "first chunk words"),
            (27.0, 56.99, "second chunk words"),
            (54.0, 70.0, "third chunk"),
        ]);
        let text = "first chunk words second chunk words third chunk";
        let mut window_calls = 0;
        let alignment = align_transcript(text, 70.0, Some(&diagnostics), |windows| {
            window_calls = windows.len();
            let mut alignment = stub_windowed_alignment(&windows, 70.0);
            alignment.windows[2].source = izwi_core::AlignmentSource::Failed;
            alignment.windows[2].detail = Some("aligner rejected the window".into());
            async move { Ok(alignment) }
        })
        .await;
        let (words, segments, warnings) = super::transcription_alignment_artifacts(text, alignment);

        assert!(window_calls >= 2, "one aligner window per chunk");
        assert_eq!(words.len(), 8);
        assert!(words.iter().any(|word| word.start > 30.0), "{words:?}");
        assert!(words.windows(2).all(|pair| pair[1].start >= pair[0].end));
        assert!(!segments.is_empty());
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("54.00-70.00 s"), "{warnings:?}");
    }

    #[test]
    fn alignment_failure_is_a_warning_not_a_job_failure() {
        let (words, segments, warnings) = super::transcription_alignment_artifacts(
            "kept transcript",
            Err(izwi_core::Error::ModelNotFound(
                "Qwen3-ForcedAligner-0.6B".into(),
            )),
        );
        assert!(words.is_empty() && segments.is_empty());
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].contains("forced alignment failed"),
            "{warnings:?}"
        );
    }

    fn wav_bytes() -> Vec<u8> {
        AudioEncoder::new(16_000, 1)
            .encode(&[0.0, 0.1, -0.1, 0.0], AudioFormat::Wav)
            .expect("wav should encode")
    }

    fn wav_data_url(content_type: &str) -> String {
        let b64 = base64::engine::general_purpose::STANDARD.encode(wav_bytes());
        format!("data:{content_type};base64, {b64}\n")
    }

    /// A job whose language the routed Granite checkpoint does not support
    /// fails when it is created, not after it was queued.
    #[test]
    fn create_request_rejects_languages_the_granite_checkpoint_lacks() {
        let request = |record_mode, model_id: Option<&str>, language: &str| {
            ParsedTranscriptionCreateRequest {
                record_mode,
                model_id: model_id.map(str::to_string),
                language: Some(language.to_string()),
                ..ParsedTranscriptionCreateRequest::default()
            }
        };

        let mut base = request(
            TranscriptionRecordMode::Transcription,
            Some("Granite-Speech-4.1-2B"),
            "Japanese",
        );
        prepare_create_request(&mut base).unwrap();
        let mut unsupported = request(
            TranscriptionRecordMode::Transcription,
            Some("Granite-Speech-4.1-2B"),
            "Chinese",
        );
        assert_eq!(
            prepare_create_request(&mut unsupported).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        // Speaker attribution defaults to plus, which drops Japanese.
        let mut saa = request(TranscriptionRecordMode::SpeakerAttributedAsr, None, "ja");
        assert_eq!(
            prepare_create_request(&mut saa).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        let mut parakeet = request(TranscriptionRecordMode::Transcription, None, "Chinese");
        prepare_create_request(&mut parakeet).unwrap();

        // A removed aligner is refused when the job is made, its
        // replacement named; the supported aligner is accepted.
        let mut removed_aligner = request(TranscriptionRecordMode::Transcription, None, "English");
        removed_aligner.aligner_model_id = Some("Qwen3-ForcedAligner-0.6B-4bit".to_string());
        let error = prepare_create_request(&mut removed_aligner).unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(
            error.message.contains("Use Qwen3-ForcedAligner-0.6B instead"),
            "{}",
            error.message
        );
        removed_aligner.aligner_model_id = Some("Qwen3-ForcedAligner-0.6B".to_string());
        prepare_create_request(&mut removed_aligner).unwrap();
    }

    /// A translation or keyword list goes only to a model that takes it,
    /// and a translation has no word timestamps.
    #[test]
    fn create_request_checks_the_translation_target_and_keywords() {
        let request = |model_id: &str, target: Option<&str>, keywords: &[&str]| {
            ParsedTranscriptionCreateRequest {
                model_id: Some(model_id.to_string()),
                language: Some("fr".to_string()),
                target_language: target.map(str::to_string),
                keywords: keywords.iter().map(|keyword| keyword.to_string()).collect(),
                ..ParsedTranscriptionCreateRequest::default()
            }
        };

        prepare_create_request(&mut request("Granite-Speech-5.0-2B", Some("en"), &["Izwi"]))
            .unwrap();
        for mut rejected in [
            request("Granite-Speech-4.1-2B", Some("en"), &[]),
            request("Granite-Speech-4.1-2B", None, &["Izwi"]),
            // fr -> de is not one of 5.0's pairs.
            request("Granite-Speech-5.0-2B", Some("de"), &[]),
        ] {
            assert_eq!(
                prepare_create_request(&mut rejected).unwrap_err().status,
                StatusCode::BAD_REQUEST
            );
        }
        let mut timed = request("Granite-Speech-5.0-2B", Some("en"), &[]);
        timed.include_timestamps = true;
        assert_eq!(
            prepare_create_request(&mut timed).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        let mut saa = request("Granite-Speech-4.1-2B-Plus", Some("en"), &[]);
        saa.record_mode = TranscriptionRecordMode::SpeakerAttributedAsr;
        assert_eq!(
            prepare_create_request(&mut saa).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    /// The queued job carries the task, and a request without one keeps the
    /// snapshot (and so the idempotency digest) it had before.
    #[test]
    fn batch_request_snapshot_carries_the_task_only_when_set() {
        let plain = ParsedTranscriptionCreateRequest::default();
        let snapshot =
            serde_json::to_value(BatchTranscriptionRequest::from_parsed(&plain)).unwrap();
        assert!(snapshot.get("target_language").is_none());
        assert!(snapshot.get("keywords").is_none());
        assert!(snapshot.get("style").is_none());

        let styled = ParsedTranscriptionCreateRequest {
            style: izwi_core::AsrTranscriptStyle {
                digits: Some(false),
                ..Default::default()
            },
            ..ParsedTranscriptionCreateRequest::default()
        };
        let snapshot =
            serde_json::to_value(BatchTranscriptionRequest::from_parsed(&styled)).unwrap();
        assert_eq!(snapshot["style"], serde_json::json!({ "digits": false }));
        let restored: BatchTranscriptionRequest = serde_json::from_value(snapshot).unwrap();
        let restored = restored.into_parsed();
        assert_eq!(restored.style, styled.style);
        assert_eq!(restored.task().style.digits, Some(false));

        let translated = ParsedTranscriptionCreateRequest {
            target_language: Some("English".to_string()),
            keywords: vec!["Izwi".to_string()],
            ..ParsedTranscriptionCreateRequest::default()
        };
        let snapshot =
            serde_json::to_value(BatchTranscriptionRequest::from_parsed(&translated)).unwrap();
        let restored: BatchTranscriptionRequest = serde_json::from_value(snapshot).unwrap();
        let restored = restored.into_parsed();
        assert_eq!(restored.target_language.as_deref(), Some("English"));
        assert_eq!(restored.keywords, vec!["Izwi"]);
    }

    /// A queued job names the tenant it runs for; the snapshot the
    /// idempotency digest hashes never does, so a keyed request's digest is
    /// the one it had before jobs named their tenant.
    #[test]
    fn the_job_names_its_tenant_but_the_digest_snapshot_does_not() {
        let parsed = ParsedTranscriptionCreateRequest::default();
        let digested =
            serde_json::to_value(BatchTranscriptionRequest::from_parsed(&parsed)).unwrap();
        assert!(digested.get("tenant_key").is_none());
        assert!(digested.get("principal").is_none());

        let owner = izwi_hooks::TenantScope::for_tenant("acme");
        let mut job = BatchTranscriptionRequest::from_parsed(&parsed);
        job.tenant_key = owner.key();
        let mut creator = izwi_hooks::Principal::local_anonymous();
        creator.id = "acme-user".into();
        creator.tenant_id = Some("acme".into());
        job.principal = Some(crate::usage::PrincipalSnapshot::of(&creator));
        let restored: BatchTranscriptionRequest =
            serde_json::from_value(serde_json::to_value(&job).unwrap()).unwrap();
        assert_eq!(
            izwi_hooks::TenantScope::from_key(restored.tenant_key),
            owner
        );
        assert_eq!(
            crate::usage::work_principal(restored.principal.as_ref()).id,
            "acme-user"
        );
        // A job queued before jobs named a tenant is the anonymous tenant's,
        // and commits its usage for the background principal.
        let legacy: BatchTranscriptionRequest = serde_json::from_value(digested).unwrap();
        assert!(izwi_hooks::TenantScope::from_key(legacy.tenant_key).is_anonymous());
        assert_eq!(
            crate::usage::work_principal(legacy.principal.as_ref()),
            crate::api::request_context::background_principal()
        );
    }

    #[test]
    fn durable_asr_uses_a_separate_queue_for_long_form_audio() {
        assert_eq!(asr_queue_class(299.999), QueueClass::BatchAsr);
        assert_eq!(asr_queue_class(300.0), QueueClass::LongFormAsr);
    }

    #[test]
    fn durable_asr_recovers_input_duration_from_stage_hints() {
        assert_eq!(duration_secs_from_millis(Some(4_321)), Some(4.321));
        assert_eq!(duration_secs_from_millis(Some(0)), None);
        assert_eq!(duration_secs_from_millis(None), None);
    }

    #[tokio::test]
    async fn json_create_request_accepts_data_url_audio_and_uses_mime_hint() {
        let request = axum::http::Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url("audio/wav"),
                    "model": "Parakeet-TDT-0.6B-v3"
                })
                .to_string(),
            ))
            .expect("request should build");

        let parsed = parse_create_request(request)
            .await
            .expect("request should parse");

        assert!(!parsed.audio_bytes.is_empty());
        assert_eq!(parsed.audio_mime_type.as_deref(), Some("audio/wav"));
        assert_eq!(parsed.model_id.as_deref(), Some("Parakeet-TDT-0.6B-v3"));
        assert!(parsed.duration_secs.is_some_and(|duration| duration > 0.0));
        assert!(!parsed.generate_summary);
    }

    #[tokio::test]
    async fn json_create_request_accepts_generate_summary_true() {
        let request = axum::http::Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url("audio/wav"),
                    "model": "Parakeet-TDT-0.6B-v3",
                    "generate_summary": true
                })
                .to_string(),
            ))
            .expect("request should build");

        let parsed = parse_create_request(request)
            .await
            .expect("request should parse");

        assert!(parsed.generate_summary);
    }

    #[tokio::test]
    async fn multipart_create_request_accepts_generate_summary_true() {
        let boundary = "izwi-transcription-boundary";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav_bytes());
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"generate_summary\"\r\n\r\ntrue\r\n--{boundary}--\r\n"
            )
            .as_bytes(),
        );
        let request = axum::http::Request::builder()
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .expect("request should build");

        let parsed = parse_create_request(request)
            .await
            .expect("request should parse");

        assert!(parsed.generate_summary);
    }

    #[tokio::test]
    async fn create_requests_read_the_translation_target_and_keywords() {
        let request = axum::http::Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url("audio/wav"),
                    "model": "Granite-Speech-5.0-2B",
                    "target_language": "English",
                    "keywords": ["Izwi", "Granite"]
                })
                .to_string(),
            ))
            .expect("request should build");
        let parsed = parse_create_request(request)
            .await
            .expect("request should parse");
        assert_eq!(parsed.target_language.as_deref(), Some("English"));
        assert_eq!(parsed.keywords, vec!["Izwi", "Granite"]);

        let boundary = "izwi-transcription-boundary";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav_bytes());
        for (name, value) in [
            ("target_language", "de"),
            ("keywords", "Izwi, Granite"),
            ("keywords", "Agentic AI"),
        ] {
            body.extend_from_slice(
                format!(
                    "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let request = axum::http::Request::builder()
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .expect("request should build");
        let parsed = parse_create_request(request)
            .await
            .expect("request should parse");
        assert_eq!(parsed.target_language.as_deref(), Some("de"));
        assert_eq!(parsed.keywords, vec!["Izwi", "Granite", "Agentic AI"]);
    }

    #[tokio::test]
    async fn create_requests_read_the_transcript_style() {
        let request = axum::http::Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url("audio/wav"),
                    "model": "Rumble-2-Flash",
                    "digits": false,
                    "verbatim": false
                })
                .to_string(),
            ))
            .expect("request should build");
        let mut parsed = parse_create_request(request)
            .await
            .expect("request should parse");
        assert_eq!(parsed.style.digits, Some(false));
        assert_eq!(parsed.style.filler, None);
        assert_eq!(parsed.style.verbatim, Some(false));
        prepare_create_request(&mut parsed).expect("Rumble takes a transcript style");

        let boundary = "izwi-transcription-boundary";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav_bytes());
        for (name, value) in [
            ("model", "Parakeet-TDT-0.6B-v3"),
            ("filler", "true"),
            ("digits", ""),
        ] {
            body.extend_from_slice(
                format!(
                    "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let request = axum::http::Request::builder()
            .header(
                header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from(body))
            .expect("request should build");
        let mut parsed = parse_create_request(request)
            .await
            .expect("request should parse");
        assert_eq!(parsed.style.filler, Some(true));
        assert_eq!(parsed.style.digits, None);
        // A model without style options refuses a set field.
        assert_eq!(
            prepare_create_request(&mut parsed).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn json_create_request_rejects_undecodable_audio_before_queueing() {
        let request = axum::http::Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": "YXVkaW8=",
                    "model": "Parakeet-TDT-0.6B-v3"
                })
                .to_string(),
            ))
            .expect("request should build");

        let err = parse_create_request(request)
            .await
            .expect_err("undecodable audio should fail before queueing");

        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("failed to decode audio metadata"));
    }

    #[test]
    fn batch_transcription_model_admission_rejects_non_asr_models() {
        validate_batch_transcription_model(Some("Parakeet-TDT-0.6B-v3"))
            .expect("ASR model should be accepted");

        let err = validate_batch_transcription_model(Some("Qwen3-TTS-12Hz-1.7B-Base"))
            .expect_err("TTS model should not be accepted for batch ASR");

        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("does not support batch transcription"));
    }

    #[test]
    fn converts_alignment_millis_into_word_records() {
        let words = alignments_to_word_records(&[
            ("Hello".to_string(), 0, 450),
            ("there".to_string(), 500, 900),
            ("".to_string(), 950, 1200),
        ]);

        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "Hello");
        assert_eq!(words[0].start, 0.0);
        assert_eq!(words[1].end, 0.9);
    }

    #[test]
    fn builds_segments_from_word_timings() {
        let words = vec![
            TranscriptionWordRecord {
                word: "Hello".to_string(),
                start: 0.0,
                end: 0.4,
            },
            TranscriptionWordRecord {
                word: "there.".to_string(),
                start: 0.45,
                end: 0.9,
            },
            TranscriptionWordRecord {
                word: "General".to_string(),
                start: 1.9,
                end: 2.4,
            },
            TranscriptionWordRecord {
                word: "Kenobi.".to_string(),
                start: 2.45,
                end: 3.0,
            },
        ];

        let segments = build_segment_records("Hello there. General Kenobi.", &words);

        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Hello there.");
        assert_eq!(segments[0].word_start, 0);
        assert_eq!(segments[1].text, "General Kenobi.");
    }

    #[test]
    fn parses_truthy_boolean_values() {
        assert!(parse_bool("true"));
        assert!(parse_bool("YES"));
        assert!(parse_bool("1"));
        assert!(!parse_bool("false"));
    }

    #[test]
    fn progress_event_payload_uses_sse_contract_shape() {
        let payload = progress_event_payload(AsrProgress {
            phase: AsrProgressPhase::ChunkFinished,
            current_chunk: Some(1),
            total_chunks: Some(2),
            processed_audio_secs: Some(3.0),
            total_audio_secs: Some(6.0),
            percent: Some(50.0),
        });
        let value: serde_json::Value =
            serde_json::from_str(payload.as_str()).expect("valid progress payload");

        assert_eq!(value["event"], "progress");
        assert_eq!(value["progress"]["phase"], "chunk_finished");
        assert_eq!(value["progress"]["current_chunk"], 1);
        assert_eq!(value["progress"]["total_chunks"], 2);
        assert_eq!(value["progress"]["percent"], 50.0);
    }

    #[tokio::test]
    async fn lossy_stream_events_record_backpressure_for_every_drop() {
        let runtime = std::sync::Arc::new(RuntimeService::new(
            izwi_core::EngineConfig::default(),
        )
        .expect("runtime"));
        let before = runtime
            .telemetry_snapshot()
            .await
            .realtime
            .transcription_stream_backpressure_total;

        let (event_tx, mut event_rx) = mpsc::channel(1);
        event_tx
            .try_send("occupied".to_string())
            .expect("fill the bounded queue");
        let warned = std::cell::Cell::new(false);

        send_stream_event_lossy(
            &event_tx,
            &runtime,
            &warned,
            "delta",
            "delta-1".to_string(),
        );
        send_stream_event_lossy(
            &event_tx,
            &runtime,
            &warned,
            "delta",
            "delta-2".to_string(),
        );

        let after = runtime
            .telemetry_snapshot()
            .await
            .realtime
            .transcription_stream_backpressure_total;
        assert_eq!(
            after,
            before + 2,
            "every dropped stream event must be counted"
        );

        // The dropped payloads never reach the consumer, and the queued event
        // is untouched.
        assert_eq!(event_rx.recv().await.as_deref(), Some("occupied"));
        assert!(event_rx.try_recv().is_err());
    }

    /// A streamed job keeps running when its client goes; cancelling the
    /// record aborts the task, which drops the runtime call so its request
    /// guard cancels the engine request.
    #[tokio::test]
    async fn cancelling_aborts_a_registered_transcription_task() {
        struct DropFlag(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Release);
            }
        }

        let dropped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = DropFlag(dropped.clone());
        let tasks = crate::state::RecordTaskRegistry::default();
        let task = tokio::spawn(async move {
            let _flag = flag;
            std::future::pending::<()>().await;
        });
        tasks.insert("record-1", task.abort_handle());
        tokio::task::yield_now().await;
        assert!(!dropped.load(std::sync::atomic::Ordering::Acquire));
        assert!(!tasks.abort("other-record"));

        assert!(tasks.abort("record-1"));
        let _ = tokio::time::timeout(Duration::from_secs(1), task).await;
        assert!(
            dropped.load(std::sync::atomic::Ordering::Acquire),
            "the runtime call must be dropped so its request guard cancels"
        );
        assert!(
            !tasks.abort("record-1"),
            "a cancelled task leaves the registry"
        );
    }

    #[tokio::test]
    async fn terminal_events_wait_for_capacity_and_preserve_order() {
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(1);
        event_tx
            .try_send(serde_json::json!({ "event": "delta", "delta": "first" }).to_string())
            .expect("initial delta should fill the bounded queue");

        let sender = tokio::spawn(send_transcription_terminal_events(
            event_tx,
            serde_json::json!({ "event": "final", "record": { "id": "record-1" } }).to_string(),
        ));
        tokio::task::yield_now().await;
        assert!(
            !sender.is_finished(),
            "terminal sender must wait rather than drop a full-queue event"
        );

        let delta: serde_json::Value = serde_json::from_str(
            &event_rx
                .recv()
                .await
                .expect("queued delta should arrive first"),
        )
        .expect("delta JSON");
        let terminal: serde_json::Value =
            serde_json::from_str(&event_rx.recv().await.expect("final event must be retained"))
                .expect("terminal JSON");
        let done: serde_json::Value =
            serde_json::from_str(&event_rx.recv().await.expect("done event must follow final"))
                .expect("done JSON");

        assert_eq!(delta["event"], "delta");
        assert_eq!(terminal["event"], "final");
        assert_eq!(done["event"], "done");
        sender.await.expect("terminal sender should finish");
        assert!(event_rx.recv().await.is_none());
    }

    #[tokio::test]
    async fn terminal_events_stop_waiting_for_a_non_draining_consumer() {
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(1);
        event_tx.send("queued-delta".to_string()).await.unwrap();

        let sender = tokio::spawn(send_transcription_terminal_events(
            event_tx,
            serde_json::json!({ "event": "final" }).to_string(),
        ));
        tokio::time::timeout(
            TRANSCRIPTION_TERMINAL_SEND_TIMEOUT + Duration::from_millis(50),
            sender,
        )
        .await
        .expect("terminal sender must not wait forever")
        .expect("terminal sender should not panic");

        assert_eq!(event_rx.recv().await.as_deref(), Some("queued-delta"));
        assert!(event_rx.recv().await.is_none());
    }

    #[test]
    fn multipart_error_mentions_transcription_upload_limit() {
        let err = multipart_field_api_error(
            "file",
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body too large",
        );
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(err.message.contains("64 MiB"));
        assert!(err.message.contains("original compressed file"));
    }

    #[test]
    fn defaults_summary_state_to_not_requested_for_non_empty_transcriptions() {
        let (status, model_id) = initial_summary_state("hello world", false);
        assert_eq!(status, TranscriptionSummaryStatus::NotRequested);
        assert_eq!(model_id, None);

        let (status, model_id) = initial_summary_state("hello world", true);
        assert_eq!(status, TranscriptionSummaryStatus::Pending);
        assert_eq!(model_id.as_deref(), Some("Qwen3.5-4B"));

        let (status, model_id) = initial_summary_state("   ", true);
        assert_eq!(status, TranscriptionSummaryStatus::NotRequested);
        assert_eq!(model_id, None);
    }
}
