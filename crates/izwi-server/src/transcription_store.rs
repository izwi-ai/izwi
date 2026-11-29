//! Persistent transcription history storage backed by SQLite.
//!
//! Every record belongs to the tenant that created it ([`TenantScope`]):
//! request-facing reads, updates and deletes take a [`RecordScope`], and a
//! record outside it is reported as missing. The work a record's own job or
//! task does afterwards writes by record id.

use anyhow::{anyhow, Context};
use izwi_core::{AsrProgress, AsrTranscriptStyle};
use izwi_hooks::{MediaNamespace, MediaStorageProvider, TenantScope};
use sea_orm::sea_query::Expr;
use sea_orm::{
    ColumnTrait, ConnectionTrait, DbBackend, EntityTrait, QueryFilter, QueryResult, Set, Value,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::StoreError;
use crate::speech_text_list::SpeechTextListFilter;
use crate::{
    db::{raw, StoreDatabase},
    entity::{transcription_records, RuntimeProjectionAttempt},
    ids::new_uuid,
    node_identity::{NodeIdentity, RecoveryScope},
    persistence::{
        delete_media_object, persist_audio_object, read_media_object, tenant_media_metadata,
        LocalMediaStorageProvider,
    },
    storage_layout,
    tenancy::RecordScope,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum TranscriptionSummaryStatus {
    #[default]
    NotRequested,
    Pending,
    Ready,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum TranscriptionProcessingStatus {
    #[default]
    Pending,
    Processing,
    Ready,
    Failed,
}

impl TranscriptionProcessingStatus {
    fn as_db_value(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Processing => "processing",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum TranscriptionRecordMode {
    #[default]
    Transcription,
    SpeakerAttributedAsr,
}

impl TranscriptionRecordMode {
    pub const fn as_db_value(self) -> &'static str {
        match self {
            Self::Transcription => "transcription",
            Self::SpeakerAttributedAsr => "speaker_attributed_asr",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum SpeakerAttributedAsrStatus {
    #[default]
    NotRequested,
    Ready,
    Warning,
    Failed,
}

impl SpeakerAttributedAsrStatus {
    pub const fn as_db_value(self) -> &'static str {
        match self {
            Self::NotRequested => "not_requested",
            Self::Ready => "ready",
            Self::Warning => "warning",
            Self::Failed => "failed",
        }
    }
}

impl TranscriptionSummaryStatus {
    fn as_db_value(self) -> &'static str {
        match self {
            Self::NotRequested => "not_requested",
            Self::Pending => "pending",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionWordRecord {
    pub word: String,
    pub start: f32,
    pub end: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionSegmentRecord {
    pub start: f32,
    pub end: f32,
    pub text: String,
    pub word_start: usize,
    pub word_end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerAttributedTurnRecord {
    pub speaker: String,
    pub text: String,
    pub start: Option<f32>,
    pub end: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionRecordSummary {
    pub id: String,
    pub created_at: u64,
    pub transcription_mode: TranscriptionRecordMode,
    pub model_id: Option<String>,
    pub language: Option<String>,
    pub processing_status: TranscriptionProcessingStatus,
    pub processing_error: Option<String>,
    pub processing_progress: Option<AsrProgress>,
    pub duration_secs: Option<f64>,
    pub processing_time_ms: f64,
    pub rtf: Option<f64>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub transcription_preview: String,
    pub transcription_chars: usize,
    pub speaker_attributed_text_preview: Option<String>,
    pub speaker_attributed_text_chars: usize,
    pub speaker_turn_count: usize,
    pub saa_status: SpeakerAttributedAsrStatus,
    pub saa_warnings: Vec<String>,
    pub summary_status: TranscriptionSummaryStatus,
    pub summary_preview: Option<String>,
    pub summary_chars: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TranscriptionRecordListCursor {
    pub created_at: u64,
    pub id: String,
}

#[derive(Debug, Clone)]
pub struct TranscriptionRecordPage {
    pub records: Vec<TranscriptionRecordSummary>,
    pub next_cursor: Option<TranscriptionRecordListCursor>,
    /// Records matching the filter, ignoring paging.
    pub total: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionRecord {
    pub id: String,
    pub created_at: u64,
    pub transcription_mode: TranscriptionRecordMode,
    pub model_id: Option<String>,
    pub aligner_model_id: Option<String>,
    /// The spoken language the job named, or the transcript's language
    /// when the model reported it.
    pub language: Option<String>,
    /// The language the job translated the speech into, if it did.
    pub target_language: Option<String>,
    /// The keywords the job biased recognition toward.
    pub keywords: Vec<String>,
    /// The transcript style options the job set (models with
    /// `transcript_style`); empty when it set none.
    #[serde(default, skip_serializing_if = "AsrTranscriptStyle::is_default")]
    pub transcript_style: AsrTranscriptStyle,
    pub processing_status: TranscriptionProcessingStatus,
    pub processing_error: Option<String>,
    pub processing_progress: Option<AsrProgress>,
    pub duration_secs: Option<f64>,
    pub processing_time_ms: f64,
    pub rtf: Option<f64>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub transcription: String,
    pub segments: Vec<TranscriptionSegmentRecord>,
    pub words: Vec<TranscriptionWordRecord>,
    pub speaker_attributed_text: Option<String>,
    pub speaker_turns: Vec<SpeakerAttributedTurnRecord>,
    pub saa_status: SpeakerAttributedAsrStatus,
    pub saa_warnings: Vec<String>,
    /// Forced-alignment windows whose word timings are not the model's,
    /// or why word timestamps are missing.
    pub alignment_warnings: Vec<String>,
    pub summary_status: TranscriptionSummaryStatus,
    pub summary_model_id: Option<String>,
    pub summary_text: Option<String>,
    pub summary_error: Option<String>,
    pub summary_updated_at: Option<u64>,
    /// The tenant that owns the record; a rerun's record stays its.
    #[serde(skip)]
    pub tenant_scope: String,
}

#[derive(Debug, Clone)]
pub struct StoredTranscriptionAudio {
    pub audio_bytes: Vec<u8>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub audio_storage_path: String,
}

#[derive(Debug, Clone)]
pub struct NewTranscriptionRecord {
    pub transcription_mode: TranscriptionRecordMode,
    pub model_id: Option<String>,
    pub aligner_model_id: Option<String>,
    pub language: Option<String>,
    pub target_language: Option<String>,
    pub keywords: Vec<String>,
    pub transcript_style: AsrTranscriptStyle,
    pub processing_status: TranscriptionProcessingStatus,
    pub processing_error: Option<String>,
    pub processing_progress: Option<AsrProgress>,
    pub duration_secs: Option<f64>,
    pub processing_time_ms: f64,
    pub rtf: Option<f64>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub audio_bytes: Vec<u8>,
    pub transcription: String,
    pub segments: Vec<TranscriptionSegmentRecord>,
    pub words: Vec<TranscriptionWordRecord>,
    pub speaker_attributed_text: Option<String>,
    pub speaker_turns: Vec<SpeakerAttributedTurnRecord>,
    pub saa_status: SpeakerAttributedAsrStatus,
    pub saa_warnings: Vec<String>,
    pub summary_status: TranscriptionSummaryStatus,
    pub summary_model_id: Option<String>,
    pub summary_text: Option<String>,
    pub summary_error: Option<String>,
    pub summary_updated_at: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct UpdateTranscriptionSummary {
    pub status: TranscriptionSummaryStatus,
    pub model_id: Option<String>,
    pub text: Option<String>,
    pub error: Option<String>,
    pub updated_at: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct CompleteTranscriptionRecord {
    pub transcription_mode: TranscriptionRecordMode,
    pub model_id: Option<String>,
    pub aligner_model_id: Option<String>,
    pub language: Option<String>,
    pub duration_secs: Option<f64>,
    pub processing_time_ms: f64,
    pub rtf: Option<f64>,
    pub transcription: String,
    pub segments: Vec<TranscriptionSegmentRecord>,
    pub words: Vec<TranscriptionWordRecord>,
    pub speaker_attributed_text: Option<String>,
    pub speaker_turns: Vec<SpeakerAttributedTurnRecord>,
    pub saa_status: SpeakerAttributedAsrStatus,
    pub saa_warnings: Vec<String>,
    pub alignment_warnings: Vec<String>,
    pub summary_status: TranscriptionSummaryStatus,
    pub summary_model_id: Option<String>,
    pub summary_text: Option<String>,
    pub summary_error: Option<String>,
    pub summary_updated_at: Option<u64>,
}

#[derive(Clone)]
pub struct TranscriptionStore {
    db: StoreDatabase,
    media_storage: Arc<dyn MediaStorageProvider>,
    /// The node whose tasks stream the records this store creates.
    node: NodeIdentity,
}

impl TranscriptionStore {
    pub fn initialize() -> anyhow::Result<Self> {
        let db_path = storage_layout::resolve_db_path();
        let media_root = storage_layout::resolve_media_root();

        Self::initialize_at(db_path, media_root)
    }

    fn initialize_at(db_path: PathBuf, media_root: PathBuf) -> anyhow::Result<Self> {
        storage_layout::ensure_storage_dirs(&db_path, &media_root)
            .context("Failed to prepare transcription storage layout")?;

        Ok(Self {
            db: StoreDatabase::new(db_path),
            media_storage: Arc::new(LocalMediaStorageProvider::new(media_root)),
            node: NodeIdentity::local(),
        })
    }

    pub fn initialize_with_storage(
        db: StoreDatabase,
        media_storage: Arc<dyn MediaStorageProvider>,
    ) -> Self {
        Self {
            db,
            media_storage,
            node: NodeIdentity::local(),
        }
    }

    /// Records this store creates are owned by `node` (P1V-1).
    pub fn with_node_identity(mut self, node: NodeIdentity) -> Self {
        self.node = node;
        self
    }

    /// Unfiltered page; the API goes through `list_records_filtered`.
    #[cfg(test)]
    pub async fn list_records_page(
        &self,
        limit: usize,
        cursor: Option<TranscriptionRecordListCursor>,
    ) -> anyhow::Result<(
        Vec<TranscriptionRecordSummary>,
        Option<TranscriptionRecordListCursor>,
    )> {
        let page = self
            .list_records_filtered(
                None,
                limit,
                cursor,
                &SpeechTextListFilter::default(),
                &RecordScope::All,
            )
            .await?;
        Ok((page.records, page.next_cursor))
    }

    /// Unfiltered page; the API goes through `list_records_filtered`.
    #[cfg(test)]
    pub async fn list_records_page_for_mode(
        &self,
        mode: TranscriptionRecordMode,
        limit: usize,
        cursor: Option<TranscriptionRecordListCursor>,
    ) -> anyhow::Result<(
        Vec<TranscriptionRecordSummary>,
        Option<TranscriptionRecordListCursor>,
    )> {
        let page = self
            .list_records_filtered(
                Some(mode),
                limit,
                cursor,
                &SpeechTextListFilter::default(),
                &RecordScope::All,
            )
            .await?;
        Ok((page.records, page.next_cursor))
    }

    /// One page of `scope`'s records (optionally one mode) matching
    /// `filter`, newest first, with the total of `scope`'s that match.
    pub async fn list_records_filtered(
        &self,
        mode: Option<TranscriptionRecordMode>,
        limit: usize,
        cursor: Option<TranscriptionRecordListCursor>,
        filter: &SpeechTextListFilter,
        scope: &RecordScope,
    ) -> anyhow::Result<TranscriptionRecordPage> {
        let db = self.db.connection().await?;
        let page_limit = limit.clamp(1, 500);
        let mut filter_values: Vec<Value> = vec![
            mode.map(|mode| mode.as_db_value().to_string()).into(),
            filter.search_pattern().into(),
            filter.status_list().into(),
            filter.with_speakers.then_some(1_i64).into(),
        ];
        let mut values = filter_values.clone();
        values.push(
            cursor
                .as_ref()
                .map(|cursor| i64::try_from(cursor.created_at).unwrap_or(i64::MAX))
                .into(),
        );
        values.push(cursor.map(|cursor| cursor.id).into());
        values.push(i64::try_from(page_limit + 1).unwrap_or(501).into());
        // The scope binds after every other value, so their numbers stand.
        let page_in_scope = scope.and_condition("tenant_scope", &mut values);
        let count_in_scope = scope.and_condition("tenant_scope", &mut filter_values);
        let rows = db
            .query_all_raw(raw::statement(
                db,
                format!("{TRANSCRIPTION_PAGE_SQL}{page_in_scope}{TRANSCRIPTION_PAGE_ORDER_SQL}"),
                values,
            )?)
            .await
            .context("Failed to list transcription records")?;
        let mut records = rows
            .iter()
            .map(map_transcription_summary)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let next_cursor = if records.len() > page_limit {
            records.truncate(page_limit);
            records.last().map(|record| TranscriptionRecordListCursor {
                created_at: record.created_at,
                id: record.id.clone(),
            })
        } else {
            None
        };
        let total = db
            .query_one_raw(raw::statement(
                db,
                format!("{TRANSCRIPTION_COUNT_SQL}{count_in_scope}"),
                filter_values,
            )?)
            .await
            .context("Failed to count transcription records")?
            .map(|row| row.try_get_by_index::<i64>(0))
            .transpose()?
            .map(|count| usize::try_from(count).unwrap_or(0))
            .unwrap_or(0);
        Ok(TranscriptionRecordPage {
            records,
            next_cursor,
            total,
        })
    }

    /// The record `record_id`, if it is in `scope`.
    pub async fn get_record(
        &self,
        record_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        let db = self.db.connection().await?;
        fetch_record_without_audio(db, &record_id, scope).await
    }

    /// The upload of record `record_id`, if the record is in `scope`.
    pub async fn get_audio(
        &self,
        record_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<StoredTranscriptionAudio>> {
        let db = self.db.connection().await?;
        let mut values: Vec<Value> = vec![record_id.into()];
        let owned = scope.and_condition("tenant_scope", &mut values);
        let row = db
            .query_one_raw(raw::statement(
                db,
                format!(
                    "SELECT audio_storage_path, audio_mime_type, audio_filename, tenant_scope \
                     FROM transcription_records WHERE id = ?1{owned}"
                ),
                values,
            )?)
            .await
            .context("Failed to load transcription audio metadata")?;
        let Some(row) = row else {
            return Ok(None);
        };
        let audio_storage_path: String = row.try_get_by_index(0)?;
        let audio_mime_type: String = row.try_get_by_index(1)?;
        let audio_filename: Option<String> = row.try_get_by_index(2)?;
        let tenant_scope: String = row.try_get_by_index(3)?;
        let audio = read_media_object(
            &self.media_storage,
            audio_storage_path.as_str(),
            tenant_media_metadata(&tenant_scope),
        )
        .await
        .context("Failed to read transcription media")?;
        Ok(Some(StoredTranscriptionAudio {
            audio_bytes: audio.bytes,
            audio_mime_type,
            audio_filename,
            audio_storage_path,
        }))
    }

    /// Stores `record` and its upload, as `owner`'s.
    pub async fn create_record(
        &self,
        record: NewTranscriptionRecord,
        owner: &TenantScope,
    ) -> anyhow::Result<TranscriptionRecord> {
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        let record_id = new_uuid();
        let transcription_mode = record.transcription_mode;
        let model_id = sanitize_optional_text(record.model_id.as_deref(), 160);
        let aligner_model_id = sanitize_optional_text(record.aligner_model_id.as_deref(), 160);
        let language = sanitize_optional_text(record.language.as_deref(), 80);
        let target_language = sanitize_optional_text(record.target_language.as_deref(), 80);
        let keywords = sanitize_keywords(record.keywords);
        let processing_error = sanitize_optional_text(record.processing_error.as_deref(), 1_000);
        let processing_status =
            normalize_processing_status(record.processing_status, processing_error.as_deref());
        let processing_progress_json =
            serialize_processing_progress(record.processing_progress.as_ref())?;
        let duration_secs = record.duration_secs.filter(|v| v.is_finite() && *v >= 0.0);
        let processing_time_ms = if record.processing_time_ms.is_finite() {
            record.processing_time_ms.max(0.0)
        } else {
            0.0
        };
        let rtf = record.rtf.filter(|v| v.is_finite() && *v >= 0.0);
        let audio_mime_type = sanitize_audio_mime_type(record.audio_mime_type.as_str());
        let audio_filename = sanitize_optional_text(record.audio_filename.as_deref(), 260);
        let transcription = sanitize_required_text(record.transcription.as_str(), 100_000);
        let segments = sanitize_segments(record.segments);
        let words = sanitize_words(record.words);
        let speaker_attributed_text =
            sanitize_optional_text(record.speaker_attributed_text.as_deref(), 100_000);
        let speaker_turns = sanitize_speaker_turns(record.speaker_turns);
        let saa_warnings = sanitize_saa_warnings(record.saa_warnings);
        let saa_status = normalize_saa_status(
            record.saa_status,
            speaker_attributed_text.as_deref(),
            saa_warnings.as_slice(),
        );
        let summary_model_id = sanitize_optional_text(record.summary_model_id.as_deref(), 160);
        let summary_text = sanitize_optional_text(record.summary_text.as_deref(), 20_000);
        let summary_error = sanitize_optional_text(record.summary_error.as_deref(), 1_000);
        let summary_status = normalize_summary_status(
            record.summary_status,
            summary_text.as_deref(),
            summary_error.as_deref(),
        );
        let summary_updated_at = normalize_optional_timestamp_i64(record.summary_updated_at)
            .or_else(|| {
                if summary_status == TranscriptionSummaryStatus::NotRequested {
                    None
                } else {
                    Some(now)
                }
            });

        if record.audio_bytes.is_empty() {
            return Err(StoreError::invalid("Audio payload cannot be empty").into());
        }

        let audio_storage_path = persist_audio_object(
            &self.media_storage,
            MediaNamespace::TranscriptionUpload,
            &record_id,
            audio_filename.as_deref(),
            audio_mime_type.as_str(),
            &record.audio_bytes,
            tenant_media_metadata(owner.as_str()),
        )
        .await?;

        let segments_json =
            serde_json::to_string(&segments).context("Failed serializing segments")?;
        let words_json = serde_json::to_string(&words).context("Failed serializing words")?;
        let speaker_turns_json =
            serde_json::to_string(&speaker_turns).context("Failed serializing SAA turns")?;
        let saa_warnings_json =
            serde_json::to_string(&saa_warnings).context("Failed serializing SAA warnings")?;
        let keywords_json =
            serde_json::to_string(&keywords).context("Failed serializing keywords")?;
        let transcript_style_json = if record.transcript_style.is_default() {
            None
        } else {
            Some(
                serde_json::to_string(&record.transcript_style)
                    .context("Failed serializing the transcript style")?,
            )
        };

        if let Err(err) =
            transcription_records::Entity::insert(transcription_records::ActiveModel {
                id: Set(record_id.clone()),
                created_at: Set(now),
                transcription_mode: Set(transcription_mode.as_db_value().to_string()),
                model_id: Set(model_id),
                aligner_model_id: Set(aligner_model_id),
                language: Set(language),
                processing_status: Set(processing_status.as_db_value().to_string()),
                processing_error: Set(processing_error),
                processing_progress_json: Set(processing_progress_json),
                runtime_stage_id: Set(None),
                runtime_attempt_token: Set(None),
                duration_secs: Set(duration_secs),
                processing_time_ms: Set(processing_time_ms),
                rtf: Set(rtf),
                audio_mime_type: Set(audio_mime_type),
                audio_filename: Set(audio_filename),
                audio_storage_path: Set(audio_storage_path.clone()),
                transcription: Set(transcription),
                segments_json: Set(segments_json),
                words_json: Set(words_json),
                speaker_attributed_text: Set(speaker_attributed_text),
                speaker_turns_json: Set(speaker_turns_json),
                saa_status: Set(saa_status.as_db_value().to_string()),
                saa_warnings_json: Set(saa_warnings_json),
                alignment_warnings_json: Set("[]".to_string()),
                summary_status: Set(summary_status.as_db_value().to_string()),
                summary_model_id: Set(summary_model_id),
                summary_text: Set(summary_text),
                summary_error: Set(summary_error),
                summary_updated_at: Set(summary_updated_at),
                owner_node_id: Set(Some(self.node.id().to_string())),
                target_language: Set(target_language),
                keywords_json: Set(keywords_json),
                transcript_style_json: Set(transcript_style_json),
                tenant_scope: Set(owner.as_str().to_string()),
            })
            .exec(db)
            .await
        {
            let _ = delete_media_object(
                &self.media_storage,
                Some(&audio_storage_path),
                tenant_media_metadata(owner.as_str()),
            )
            .await;
            return Err(err).context("Failed to insert transcription record");
        }

        fetch_record_without_audio(db, &record_id, &RecordScope::Tenant(owner.clone()))
            .await?
            .ok_or_else(|| anyhow!("Failed to fetch created transcription record"))
    }

    /// Set the summary of record `record_id`, if it is in `scope`.
    pub async fn update_summary(
        &self,
        record_id: String,
        update: UpdateTranscriptionSummary,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        let summary_model_id = sanitize_optional_text(update.model_id.as_deref(), 160);
        let summary_text = sanitize_optional_text(update.text.as_deref(), 20_000);
        let summary_error = sanitize_optional_text(update.error.as_deref(), 1_000);
        let summary_status = normalize_summary_status(
            update.status,
            summary_text.as_deref(),
            summary_error.as_deref(),
        );
        let summary_updated_at =
            normalize_optional_timestamp_i64(update.updated_at).or_else(|| {
                if summary_status == TranscriptionSummaryStatus::NotRequested {
                    None
                } else {
                    Some(now)
                }
            });
        let update = transcription_records::Entity::update_many()
            .col_expr(
                transcription_records::Column::SummaryStatus,
                Expr::value(summary_status.as_db_value()),
            )
            .col_expr(
                transcription_records::Column::SummaryModelId,
                Expr::value(summary_model_id),
            )
            .col_expr(
                transcription_records::Column::SummaryText,
                Expr::value(summary_text),
            )
            .col_expr(
                transcription_records::Column::SummaryError,
                Expr::value(summary_error),
            )
            .col_expr(
                transcription_records::Column::SummaryUpdatedAt,
                Expr::value(summary_updated_at),
            )
            .filter(transcription_records::Column::Id.eq(record_id.clone()));
        let result = in_scope(update, scope)
            .exec(db)
            .await
            .context("Failed to update transcription summary")?;
        if result.rows_affected == 0 {
            return Ok(None);
        }
        fetch_record_without_audio(db, &record_id, scope).await
    }

    pub async fn bind_runtime_attempt(
        &self,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        validate_runtime_projection_attempt(attempt)?;
        let db = self.db.connection().await?;
        let result = transcription_records::Entity::update_many()
            .col_expr(
                transcription_records::Column::RuntimeStageId,
                Expr::value(attempt.stage_id.clone()),
            )
            .col_expr(
                transcription_records::Column::RuntimeAttemptToken,
                Expr::value(attempt.attempt_token.clone()),
            )
            .filter(transcription_records::Column::Id.eq(record_id.clone()))
            .filter(active_transcription_attempt_condition(
                db.get_database_backend(),
                attempt,
                now_unix_millis_i64(),
            ))
            .exec(db)
            .await
            .context("Failed to bind transcription record to runtime attempt")?;
        if result.rows_affected == 0 {
            return Ok(None);
        }
        fetch_record_without_audio(db, &record_id, &RecordScope::All).await
    }

    /// Fail the records a previous run of this node left pending or
    /// processing with no durable runtime job to finish them (P1V-1): a
    /// streamed transcription runs as a task of the node that accepted it, so
    /// after a restart nothing would ever complete it. Records backed by an
    /// active runtime job are left to the runtime's own lease recovery, and
    /// streamed records other nodes own on a shared database to those nodes.
    /// Returns the number of records failed, or `None` when this node cannot
    /// tell its records from another node's.
    pub async fn fail_interrupted_records(&self) -> anyhow::Result<Option<u64>> {
        let db = self.db.connection().await?;
        let Some(scope) = self.node.recovery_scope(db.get_database_backend()) else {
            return Ok(None);
        };
        self.fail_interrupted_records_in(&scope).await.map(Some)
    }

    async fn fail_interrupted_records_in(&self, scope: &RecoveryScope) -> anyhow::Result<u64> {
        let db = self.db.connection().await?;
        let unowned = if scope.include_unowned {
            "OR owner_node_id IS NULL"
        } else {
            ""
        };
        // A record a runtime job ran has no node-local task: once no job is
        // active, nothing will finish it, whichever node starts.
        let result = db
            .execute_raw(raw::statement(
                db,
                format!(
                    r#"
                UPDATE transcription_records
                SET
                    processing_status = 'failed',
                    processing_error = ?1,
                    runtime_stage_id = NULL,
                    runtime_attempt_token = NULL
                WHERE processing_status IN ('pending', 'processing')
                  AND NOT EXISTS (
                      SELECT 1
                      FROM runtime_jobs j
                      WHERE j.job_kind = 'asr_transcription'
                        AND j.route_record_id = transcription_records.id
                        AND j.status IN ('queued', 'running', 'retrying')
                  )
                  AND (
                      owner_node_id = ?2
                      {unowned}
                      OR EXISTS (
                          SELECT 1
                          FROM runtime_jobs j
                          WHERE j.job_kind = 'asr_transcription'
                            AND j.route_record_id = transcription_records.id
                      )
                  )
                "#
                ),
                vec![
                    crate::diarization_store::INTERRUPTED_BY_SHUTDOWN_ERROR.into(),
                    scope.owner.clone().into(),
                ],
            )?)
            .await
            .context("Failed to fail interrupted transcription records")?;
        // A summary runs as a task of the process that asked for it, so a
        // pending one has nothing left to finish it after a restart.
        db.execute_raw(raw::statement(
            db,
            format!(
                r#"
                UPDATE transcription_records
                SET
                    summary_status = 'failed',
                    summary_error = ?1
                WHERE summary_status = 'pending'
                  AND (owner_node_id = ?2 {unowned})
                "#
            ),
            vec![
                crate::diarization_store::SUMMARY_INTERRUPTED_ERROR.into(),
                scope.owner.clone().into(),
            ],
        )?)
        .await
        .context("Failed to fail interrupted transcription summaries")?;
        Ok(result.rows_affected())
    }

    /// Set the processing status of record `record_id`, if it is in `scope`.
    pub async fn update_processing_status(
        &self,
        record_id: String,
        status: TranscriptionProcessingStatus,
        error: Option<String>,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        self.update_processing_status_inner(record_id, None, status, error, scope)
            .await
    }

    pub async fn update_processing_status_for_attempt(
        &self,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
        status: TranscriptionProcessingStatus,
        error: Option<String>,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        validate_runtime_projection_attempt(attempt)?;
        self.update_processing_status_inner(
            record_id,
            Some(attempt),
            status,
            error,
            &RecordScope::All,
        )
        .await
    }

    pub async fn fail_record_for_attempt(
        &self,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
        error: String,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        let error = sanitize_optional_text(Some(error.as_str()), 1_000)
            .unwrap_or_else(|| "Runtime attempt failed".to_string());
        self.update_processing_status_for_attempt(
            record_id,
            attempt,
            TranscriptionProcessingStatus::Failed,
            Some(error),
        )
        .await
    }

    async fn update_processing_status_inner(
        &self,
        record_id: String,
        attempt: Option<&RuntimeProjectionAttempt>,
        status: TranscriptionProcessingStatus,
        error: Option<String>,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        let db = self.db.connection().await?;
        let processing_error = sanitize_optional_text(error.as_deref(), 1_000);
        let processing_status = normalize_processing_status(status, processing_error.as_deref());
        let mut update = transcription_records::Entity::update_many()
            .col_expr(
                transcription_records::Column::ProcessingStatus,
                Expr::value(processing_status.as_db_value()),
            )
            .col_expr(
                transcription_records::Column::ProcessingError,
                Expr::value(processing_error),
            )
            .filter(transcription_records::Column::Id.eq(record_id.clone()));
        if let Some(attempt) = attempt {
            update = update
                .filter(transcription_records::Column::RuntimeStageId.eq(attempt.stage_id.clone()))
                .filter(
                    transcription_records::Column::RuntimeAttemptToken
                        .eq(attempt.attempt_token.clone()),
                )
                .filter(active_transcription_attempt_condition(
                    db.get_database_backend(),
                    attempt,
                    now_unix_millis_i64(),
                ));
        }
        let result = in_scope(update, scope)
            .exec(db)
            .await
            .context("Failed to update transcription processing status")?;
        if result.rows_affected == 0 {
            return Ok(None);
        }
        fetch_record_without_audio(db, &record_id, scope).await
    }

    /// Fail a record that is still pending or processing, and drop its
    /// runtime attempt so a stage that is still running cannot write a
    /// result over the cancellation. Returns the record as it now is, or
    /// `None` when no record in `scope` has that id.
    pub async fn cancel_record(
        &self,
        record_id: String,
        reason: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        let db = self.db.connection().await?;
        let update = transcription_records::Entity::update_many()
            .col_expr(
                transcription_records::Column::ProcessingStatus,
                Expr::value(TranscriptionProcessingStatus::Failed.as_db_value()),
            )
            .col_expr(
                transcription_records::Column::ProcessingError,
                Expr::value(sanitize_optional_text(Some(reason.as_str()), 1_000)),
            )
            .col_expr(
                transcription_records::Column::RuntimeStageId,
                Expr::value(Option::<String>::None),
            )
            .col_expr(
                transcription_records::Column::RuntimeAttemptToken,
                Expr::value(Option::<String>::None),
            )
            .filter(transcription_records::Column::Id.eq(record_id.clone()))
            .filter(transcription_records::Column::ProcessingStatus.is_in([
                TranscriptionProcessingStatus::Pending.as_db_value(),
                TranscriptionProcessingStatus::Processing.as_db_value(),
            ]));
        in_scope(update, scope)
            .exec(db)
            .await
            .context("Failed to cancel transcription record")?;
        fetch_record_without_audio(db, &record_id, scope).await
    }

    pub async fn update_processing_progress(
        &self,
        record_id: String,
        progress: Option<AsrProgress>,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        self.update_processing_progress_inner(record_id, None, progress)
            .await
    }

    pub async fn update_processing_progress_for_attempt(
        &self,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
        progress: Option<AsrProgress>,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        validate_runtime_projection_attempt(attempt)?;
        self.update_processing_progress_inner(record_id, Some(attempt), progress)
            .await
    }

    async fn update_processing_progress_inner(
        &self,
        record_id: String,
        attempt: Option<&RuntimeProjectionAttempt>,
        progress: Option<AsrProgress>,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        let db = self.db.connection().await?;
        let processing_progress_json = serialize_processing_progress(progress.as_ref())?;
        let mut update = transcription_records::Entity::update_many()
            .col_expr(
                transcription_records::Column::ProcessingProgressJson,
                Expr::value(processing_progress_json),
            )
            .filter(transcription_records::Column::Id.eq(record_id.clone()))
            .filter(transcription_records::Column::ProcessingStatus.is_in([
                TranscriptionProcessingStatus::Pending.as_db_value(),
                TranscriptionProcessingStatus::Processing.as_db_value(),
            ]));
        if let Some(attempt) = attempt {
            update = update
                .filter(transcription_records::Column::RuntimeStageId.eq(attempt.stage_id.clone()))
                .filter(
                    transcription_records::Column::RuntimeAttemptToken
                        .eq(attempt.attempt_token.clone()),
                )
                .filter(active_transcription_attempt_condition(
                    db.get_database_backend(),
                    attempt,
                    now_unix_millis_i64(),
                ));
        }
        let result = update
            .exec(db)
            .await
            .context("Failed to update transcription processing progress")?;
        if result.rows_affected == 0 {
            return Ok(None);
        }
        fetch_record_without_audio(db, &record_id, &RecordScope::All).await
    }

    pub async fn complete_record(
        &self,
        record_id: String,
        record: CompleteTranscriptionRecord,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        self.complete_record_inner(record_id, None, record).await
    }

    pub async fn complete_record_for_attempt(
        &self,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
        record: CompleteTranscriptionRecord,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        validate_runtime_projection_attempt(attempt)?;
        self.complete_record_inner(record_id, Some(attempt), record)
            .await
    }

    async fn complete_record_inner(
        &self,
        record_id: String,
        attempt: Option<&RuntimeProjectionAttempt>,
        record: CompleteTranscriptionRecord,
    ) -> anyhow::Result<Option<TranscriptionRecord>> {
        let db = self.db.connection().await?;
        let transcription_mode = record.transcription_mode;
        let model_id = sanitize_optional_text(record.model_id.as_deref(), 160);
        let aligner_model_id = sanitize_optional_text(record.aligner_model_id.as_deref(), 160);
        let language = sanitize_optional_text(record.language.as_deref(), 80);
        let duration_secs = record.duration_secs.filter(|v| v.is_finite() && *v >= 0.0);
        let processing_time_ms = if record.processing_time_ms.is_finite() {
            record.processing_time_ms.max(0.0)
        } else {
            0.0
        };
        let rtf = record.rtf.filter(|v| v.is_finite() && *v >= 0.0);
        let transcription = sanitize_required_text(record.transcription.as_str(), 100_000);
        let segments = sanitize_segments(record.segments);
        let words = sanitize_words(record.words);
        let speaker_attributed_text =
            sanitize_optional_text(record.speaker_attributed_text.as_deref(), 100_000);
        let speaker_turns = sanitize_speaker_turns(record.speaker_turns);
        let saa_warnings = sanitize_saa_warnings(record.saa_warnings);
        let saa_status = normalize_saa_status(
            record.saa_status,
            speaker_attributed_text.as_deref(),
            saa_warnings.as_slice(),
        );
        let alignment_warnings = sanitize_saa_warnings(record.alignment_warnings);
        let summary_model_id = sanitize_optional_text(record.summary_model_id.as_deref(), 160);
        let summary_text = sanitize_optional_text(record.summary_text.as_deref(), 20_000);
        let summary_error = sanitize_optional_text(record.summary_error.as_deref(), 1_000);
        let summary_status = normalize_summary_status(
            record.summary_status,
            summary_text.as_deref(),
            summary_error.as_deref(),
        );
        let summary_updated_at = normalize_optional_timestamp_i64(record.summary_updated_at);
        let segments_json =
            serde_json::to_string(&segments).context("Failed serializing segments")?;
        let words_json = serde_json::to_string(&words).context("Failed serializing words")?;
        let speaker_turns_json =
            serde_json::to_string(&speaker_turns).context("Failed serializing SAA turns")?;
        let saa_warnings_json =
            serde_json::to_string(&saa_warnings).context("Failed serializing SAA warnings")?;
        let alignment_warnings_json = serde_json::to_string(&alignment_warnings)
            .context("Failed serializing alignment warnings")?;
        let mut update = transcription_records::Entity::update_many()
            .col_expr(
                transcription_records::Column::TranscriptionMode,
                Expr::value(transcription_mode.as_db_value()),
            )
            .col_expr(
                transcription_records::Column::ModelId,
                Expr::value(model_id),
            )
            .col_expr(
                transcription_records::Column::AlignerModelId,
                Expr::value(aligner_model_id),
            )
            .col_expr(
                transcription_records::Column::Language,
                Expr::value(language),
            )
            .col_expr(
                transcription_records::Column::ProcessingStatus,
                Expr::value(TranscriptionProcessingStatus::Ready.as_db_value()),
            )
            .col_expr(
                transcription_records::Column::ProcessingError,
                Expr::value(Option::<String>::None),
            )
            .col_expr(
                transcription_records::Column::ProcessingProgressJson,
                Expr::value(Option::<String>::None),
            )
            .col_expr(
                transcription_records::Column::DurationSecs,
                Expr::value(duration_secs),
            )
            .col_expr(
                transcription_records::Column::ProcessingTimeMs,
                Expr::value(processing_time_ms),
            )
            .col_expr(transcription_records::Column::Rtf, Expr::value(rtf))
            .col_expr(
                transcription_records::Column::Transcription,
                Expr::value(transcription),
            )
            .col_expr(
                transcription_records::Column::SegmentsJson,
                Expr::value(segments_json),
            )
            .col_expr(
                transcription_records::Column::WordsJson,
                Expr::value(words_json),
            )
            .col_expr(
                transcription_records::Column::SpeakerAttributedText,
                Expr::value(speaker_attributed_text),
            )
            .col_expr(
                transcription_records::Column::SpeakerTurnsJson,
                Expr::value(speaker_turns_json),
            )
            .col_expr(
                transcription_records::Column::SaaStatus,
                Expr::value(saa_status.as_db_value()),
            )
            .col_expr(
                transcription_records::Column::SaaWarningsJson,
                Expr::value(saa_warnings_json),
            )
            .col_expr(
                transcription_records::Column::AlignmentWarningsJson,
                Expr::value(alignment_warnings_json),
            )
            .col_expr(
                transcription_records::Column::SummaryStatus,
                Expr::value(summary_status.as_db_value()),
            )
            .col_expr(
                transcription_records::Column::SummaryModelId,
                Expr::value(summary_model_id),
            )
            .col_expr(
                transcription_records::Column::SummaryText,
                Expr::value(summary_text),
            )
            .col_expr(
                transcription_records::Column::SummaryError,
                Expr::value(summary_error),
            )
            .col_expr(
                transcription_records::Column::SummaryUpdatedAt,
                Expr::value(summary_updated_at),
            )
            .filter(transcription_records::Column::Id.eq(record_id.clone()));
        if let Some(attempt) = attempt {
            update = update
                .filter(transcription_records::Column::RuntimeStageId.eq(attempt.stage_id.clone()))
                .filter(
                    transcription_records::Column::RuntimeAttemptToken
                        .eq(attempt.attempt_token.clone()),
                )
                .filter(active_transcription_attempt_condition(
                    db.get_database_backend(),
                    attempt,
                    now_unix_millis_i64(),
                ));
        }
        let result = update
            .exec(db)
            .await
            .context("Failed to complete transcription record")?;
        if result.rows_affected == 0 {
            return Ok(None);
        }
        fetch_record_without_audio(db, &record_id, &RecordScope::All).await
    }

    /// Delete a record and its upload. `None` when no record in `scope` has
    /// that id, otherwise the deleted upload's storage key.
    pub async fn delete_record(
        &self,
        record_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<Option<String>>> {
        let db = self.db.connection().await?;
        let mut values: Vec<Value> = vec![record_id.clone().into()];
        let owned = scope.and_condition("tenant_scope", &mut values);
        let Some(row) = db
            .query_one_raw(raw::statement(
                db,
                format!(
                    "SELECT audio_storage_path, tenant_scope FROM transcription_records \
                     WHERE id = ?1{owned}"
                ),
                values,
            )?)
            .await
            .context("Failed to load transcription media path")?
        else {
            return Ok(None);
        };
        let audio_storage_path: Option<String> = row.try_get_by_index(0)?;
        let tenant_scope: String = row.try_get_by_index(1)?;
        let delete = transcription_records::Entity::delete_many()
            .filter(transcription_records::Column::Id.eq(record_id));
        let result = in_scope(delete, scope)
            .exec(db)
            .await
            .context("Failed to delete transcription record")?;
        if result.rows_affected == 0 {
            return Ok(None);
        }
        delete_media_object(
            &self.media_storage,
            audio_storage_path.as_deref(),
            tenant_media_metadata(&tenant_scope),
        )
        .await?;
        Ok(Some(audio_storage_path))
    }
}

/// `query` kept to the records in `scope`.
fn in_scope<Q: QueryFilter>(query: Q, scope: &RecordScope) -> Q {
    match scope.tenant() {
        Some(tenant) => {
            query.filter(transcription_records::Column::TenantScope.eq(tenant.as_str()))
        }
        None => query,
    }
}

/// ?1 mode (or NULL), ?2 search pattern, ?3 ",status,…," list, ?4 1 to keep
/// only speaker-attributed records (each NULL = no filter).
macro_rules! transcription_filter {
    () => {
        r#"
    WHERE (?1 IS NULL OR transcription_mode = ?1)
      AND (?2 IS NULL OR transcription LIKE ?2 ESCAPE '\'
           OR speaker_attributed_text LIKE ?2 ESCAPE '\'
           OR audio_filename LIKE ?2 ESCAPE '\')
      AND (?3 IS NULL OR instr(?3, ',' || processing_status || ',') > 0)
      AND (?4 IS NULL OR transcription_mode = 'speaker_attributed_asr')
        "#
    };
}

/// Filter ?1-?4, cursor ?5/?6 (or NULL); then the caller's scope condition,
/// then [`TRANSCRIPTION_PAGE_ORDER_SQL`].
const TRANSCRIPTION_PAGE_SQL: &str = concat!(
    r#"
    SELECT
        id,
        created_at,
        transcription_mode,
        model_id,
        language,
        processing_status,
        processing_error,
        processing_progress_json,
        duration_secs,
        processing_time_ms,
        rtf,
        audio_mime_type,
        audio_filename,
        transcription,
        speaker_attributed_text,
        speaker_turns_json,
        saa_status,
        saa_warnings_json,
        summary_status,
        summary_text
    FROM transcription_records"#,
    transcription_filter!(),
    r#"
      AND (?5 IS NULL OR created_at < ?5 OR (created_at = ?5 AND id < ?6))"#
);

/// Limit ?7.
const TRANSCRIPTION_PAGE_ORDER_SQL: &str = r#"
    ORDER BY created_at DESC, id DESC
    LIMIT ?7
"#;

/// Filter ?1-?4; then the caller's scope condition.
const TRANSCRIPTION_COUNT_SQL: &str = concat!(
    "SELECT COUNT(1) FROM transcription_records",
    transcription_filter!()
);

const TRANSCRIPTION_RECORD_COLUMNS: &str = r#"
    id,
    created_at,
    transcription_mode,
    model_id,
    aligner_model_id,
    language,
    processing_status,
    processing_error,
    processing_progress_json,
    duration_secs,
    processing_time_ms,
    rtf,
    audio_mime_type,
    audio_filename,
    transcription,
    segments_json,
    words_json,
    speaker_attributed_text,
    speaker_turns_json,
    saa_status,
    saa_warnings_json,
    summary_status,
    summary_model_id,
    summary_text,
    summary_error,
    summary_updated_at,
    alignment_warnings_json,
    target_language,
    keywords_json,
    transcript_style_json,
    tenant_scope
"#;

async fn fetch_record_without_audio(
    db: &sea_orm::DatabaseConnection,
    record_id: &str,
    scope: &RecordScope,
) -> anyhow::Result<Option<TranscriptionRecord>> {
    let mut values: Vec<Value> = vec![record_id.into()];
    let owned = scope.and_condition("tenant_scope", &mut values);
    let row = db
        .query_one_raw(raw::statement(
            db,
            format!(
                "SELECT {TRANSCRIPTION_RECORD_COLUMNS} FROM transcription_records \
                 WHERE id = ?1{owned}"
            ),
            values,
        )?)
        .await
        .context("Failed to load transcription record")?;
    row.as_ref().map(map_transcription_record).transpose()
}

fn map_transcription_summary(row: &QueryResult) -> anyhow::Result<TranscriptionRecordSummary> {
    let processing_status = parse_processing_status(row.try_get_by_index(5)?);
    let processing_error: Option<String> = row.try_get_by_index(6)?;
    let processing_progress = parse_processing_progress(row.try_get_by_index(7)?);
    let transcription: String = row.try_get_by_index(13)?;
    let speaker_attributed_text: Option<String> = row.try_get_by_index(14)?;
    let speaker_turns: Vec<SpeakerAttributedTurnRecord> = parse_json_vec(row.try_get_by_index(15)?);
    let saa_status = parse_saa_status(row.try_get_by_index(16)?);
    let saa_warnings: Vec<String> = parse_json_vec(row.try_get_by_index(17)?);
    let summary_status = parse_summary_status(row.try_get_by_index(18)?);
    let summary_text: Option<String> = row.try_get_by_index(19)?;
    Ok(TranscriptionRecordSummary {
        id: row.try_get_by_index(0)?,
        created_at: i64_to_u64(row.try_get_by_index(1)?),
        transcription_mode: parse_transcription_mode(row.try_get_by_index(2)?),
        model_id: row.try_get_by_index(3)?,
        language: row.try_get_by_index(4)?,
        processing_status,
        processing_error: processing_error.clone(),
        processing_progress,
        duration_secs: row.try_get_by_index(8)?,
        processing_time_ms: row.try_get_by_index(9)?,
        rtf: row.try_get_by_index(10)?,
        audio_mime_type: row.try_get_by_index(11)?,
        audio_filename: row.try_get_by_index(12)?,
        transcription_preview: transcription_preview(
            processing_status,
            processing_error.as_deref(),
            &transcription,
        ),
        transcription_chars: transcription.chars().count(),
        speaker_attributed_text_preview: speaker_attributed_text
            .as_deref()
            .and_then(non_empty_preview),
        speaker_attributed_text_chars: speaker_attributed_text
            .as_ref()
            .map(|text| text.chars().count())
            .unwrap_or(0),
        speaker_turn_count: speaker_turns.len(),
        saa_status,
        saa_warnings,
        summary_status,
        summary_preview: summary_preview(summary_text.as_deref()),
        summary_chars: summary_text
            .as_ref()
            .map(|text| text.chars().count())
            .unwrap_or(0),
    })
}

fn map_transcription_record(row: &QueryResult) -> anyhow::Result<TranscriptionRecord> {
    Ok(TranscriptionRecord {
        id: row.try_get_by_index(0)?,
        created_at: i64_to_u64(row.try_get_by_index(1)?),
        transcription_mode: parse_transcription_mode(row.try_get_by_index(2)?),
        model_id: row.try_get_by_index(3)?,
        aligner_model_id: row.try_get_by_index(4)?,
        language: row.try_get_by_index(5)?,
        target_language: row.try_get_by_index(27)?,
        keywords: parse_json_vec(row.try_get_by_index(28)?),
        transcript_style: parse_transcript_style(row.try_get_by_index(29)?),
        processing_status: parse_processing_status(row.try_get_by_index(6)?),
        processing_error: row.try_get_by_index(7)?,
        processing_progress: parse_processing_progress(row.try_get_by_index(8)?),
        duration_secs: row.try_get_by_index(9)?,
        processing_time_ms: row.try_get_by_index(10)?,
        rtf: row.try_get_by_index(11)?,
        audio_mime_type: row.try_get_by_index(12)?,
        audio_filename: row.try_get_by_index(13)?,
        transcription: row.try_get_by_index(14)?,
        segments: parse_json_vec(row.try_get_by_index(15)?),
        words: parse_json_vec(row.try_get_by_index(16)?),
        speaker_attributed_text: row.try_get_by_index(17)?,
        speaker_turns: parse_json_vec(row.try_get_by_index(18)?),
        saa_status: parse_saa_status(row.try_get_by_index(19)?),
        saa_warnings: parse_json_vec(row.try_get_by_index(20)?),
        summary_status: parse_summary_status(row.try_get_by_index(21)?),
        summary_model_id: row.try_get_by_index(22)?,
        summary_text: row.try_get_by_index(23)?,
        summary_error: row.try_get_by_index(24)?,
        summary_updated_at: row.try_get_by_index::<Option<i64>>(25)?.map(i64_to_u64),
        alignment_warnings: parse_json_vec(row.try_get_by_index(26)?),
        tenant_scope: row.try_get_by_index(30)?,
    })
}

fn parse_transcription_mode(raw: Option<String>) -> TranscriptionRecordMode {
    match raw
        .unwrap_or_else(|| "transcription".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "speaker_attributed_asr" | "saa" => TranscriptionRecordMode::SpeakerAttributedAsr,
        _ => TranscriptionRecordMode::Transcription,
    }
}

fn parse_processing_status(raw: Option<String>) -> TranscriptionProcessingStatus {
    match raw
        .unwrap_or_else(|| "ready".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "pending" => TranscriptionProcessingStatus::Pending,
        "processing" => TranscriptionProcessingStatus::Processing,
        "failed" => TranscriptionProcessingStatus::Failed,
        _ => TranscriptionProcessingStatus::Ready,
    }
}

fn parse_saa_status(raw: Option<String>) -> SpeakerAttributedAsrStatus {
    match raw
        .unwrap_or_else(|| "not_requested".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "ready" => SpeakerAttributedAsrStatus::Ready,
        "warning" => SpeakerAttributedAsrStatus::Warning,
        "failed" => SpeakerAttributedAsrStatus::Failed,
        _ => SpeakerAttributedAsrStatus::NotRequested,
    }
}

fn parse_summary_status(raw: Option<String>) -> TranscriptionSummaryStatus {
    match raw
        .unwrap_or_else(|| "not_requested".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "pending" => TranscriptionSummaryStatus::Pending,
        "ready" => TranscriptionSummaryStatus::Ready,
        "failed" => TranscriptionSummaryStatus::Failed,
        _ => TranscriptionSummaryStatus::NotRequested,
    }
}

fn parse_processing_progress(raw: Option<String>) -> Option<AsrProgress> {
    raw.and_then(|value| serde_json::from_str::<AsrProgress>(value.as_str()).ok())
        .map(sanitize_processing_progress)
}

fn serialize_processing_progress(progress: Option<&AsrProgress>) -> anyhow::Result<Option<String>> {
    progress
        .map(|value| {
            serde_json::to_string(&sanitize_processing_progress(value.clone()))
                .context("Failed serializing transcription processing progress")
        })
        .transpose()
}

fn sanitize_processing_progress(mut progress: AsrProgress) -> AsrProgress {
    progress.processed_audio_secs = progress
        .processed_audio_secs
        .filter(|value| value.is_finite() && *value >= 0.0);
    progress.total_audio_secs = progress
        .total_audio_secs
        .filter(|value| value.is_finite() && *value >= 0.0);
    progress.percent = progress
        .percent
        .filter(|value| value.is_finite())
        .map(|value| value.clamp(0.0, 100.0));
    progress
}

fn normalize_processing_status(
    requested: TranscriptionProcessingStatus,
    processing_error: Option<&str>,
) -> TranscriptionProcessingStatus {
    if processing_error.is_some() {
        return TranscriptionProcessingStatus::Failed;
    }

    match requested {
        TranscriptionProcessingStatus::Failed => TranscriptionProcessingStatus::Pending,
        other => other,
    }
}

fn normalize_summary_status(
    requested: TranscriptionSummaryStatus,
    summary_text: Option<&str>,
    summary_error: Option<&str>,
) -> TranscriptionSummaryStatus {
    if summary_text.is_some() {
        return TranscriptionSummaryStatus::Ready;
    }
    if summary_error.is_some() {
        return TranscriptionSummaryStatus::Failed;
    }
    match requested {
        TranscriptionSummaryStatus::Ready => TranscriptionSummaryStatus::NotRequested,
        TranscriptionSummaryStatus::Failed => TranscriptionSummaryStatus::NotRequested,
        other => other,
    }
}

fn normalize_saa_status(
    requested: SpeakerAttributedAsrStatus,
    speaker_attributed_text: Option<&str>,
    warnings: &[String],
) -> SpeakerAttributedAsrStatus {
    if requested == SpeakerAttributedAsrStatus::Failed {
        return requested;
    }
    if speaker_attributed_text.unwrap_or("").trim().is_empty() {
        return SpeakerAttributedAsrStatus::NotRequested;
    }
    if requested == SpeakerAttributedAsrStatus::Warning || !warnings.is_empty() {
        return SpeakerAttributedAsrStatus::Warning;
    }
    SpeakerAttributedAsrStatus::Ready
}

fn normalize_optional_timestamp_i64(value: Option<u64>) -> Option<i64> {
    value.and_then(|raw| i64::try_from(raw).ok())
}

fn transcription_preview(
    processing_status: TranscriptionProcessingStatus,
    processing_error: Option<&str>,
    content: &str,
) -> String {
    if processing_status == TranscriptionProcessingStatus::Pending {
        return "Queued for transcription".to_string();
    }
    if processing_status == TranscriptionProcessingStatus::Processing {
        return "Transcription in progress".to_string();
    }
    if processing_status == TranscriptionProcessingStatus::Failed {
        if let Some(error) = processing_error {
            let normalized = error.split_whitespace().collect::<Vec<_>>().join(" ");
            if !normalized.is_empty() {
                return truncate_string(&normalized, 160);
            }
        }
        return "Transcription failed".to_string();
    }

    let normalized = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return "No transcript".to_string();
    }
    truncate_string(&normalized, 160)
}

fn summary_preview(content: Option<&str>) -> Option<String> {
    let value = content.unwrap_or("").trim();
    if value.is_empty() {
        return None;
    }

    let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        None
    } else {
        Some(truncate_string(&normalized, 200))
    }
}

fn non_empty_preview(content: &str) -> Option<String> {
    let normalized = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        None
    } else {
        Some(truncate_string(&normalized, 160))
    }
}

fn sanitize_required_text(raw: &str, max_chars: usize) -> String {
    let normalized = raw.trim();
    if normalized.is_empty() {
        String::new()
    } else {
        truncate_string(normalized, max_chars)
    }
}

fn sanitize_optional_text(raw: Option<&str>, max_chars: usize) -> Option<String> {
    let normalized = raw
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if normalized.is_empty() {
        None
    } else {
        Some(truncate_string(&normalized, max_chars))
    }
}

fn sanitize_segments(segments: Vec<TranscriptionSegmentRecord>) -> Vec<TranscriptionSegmentRecord> {
    segments
        .into_iter()
        .filter_map(|segment| {
            let start = segment.start;
            let end = segment.end;
            let text = sanitize_required_text(segment.text.as_str(), 20_000);
            if !start.is_finite() || !end.is_finite() || end <= start || text.is_empty() {
                return None;
            }

            Some(TranscriptionSegmentRecord {
                start: start.max(0.0),
                end: end.max(start.max(0.0)),
                text,
                word_start: segment.word_start,
                word_end: segment.word_end,
            })
        })
        .collect()
}

fn sanitize_words(words: Vec<TranscriptionWordRecord>) -> Vec<TranscriptionWordRecord> {
    words
        .into_iter()
        .filter_map(|word| {
            let start = word.start;
            let end = word.end;
            let token = sanitize_required_text(word.word.as_str(), 160);
            if !start.is_finite() || !end.is_finite() || end <= start || token.is_empty() {
                return None;
            }

            Some(TranscriptionWordRecord {
                word: token,
                start: start.max(0.0),
                end: end.max(start.max(0.0)),
            })
        })
        .collect()
}

fn sanitize_speaker_turns(
    turns: Vec<SpeakerAttributedTurnRecord>,
) -> Vec<SpeakerAttributedTurnRecord> {
    turns
        .into_iter()
        .filter_map(|turn| {
            let speaker = sanitize_required_text(turn.speaker.as_str(), 120);
            let text = sanitize_required_text(turn.text.as_str(), 20_000);
            if speaker.is_empty() || text.is_empty() {
                return None;
            }
            let start = turn
                .start
                .filter(|value| value.is_finite() && *value >= 0.0);
            let end = turn.end.filter(|value| value.is_finite() && *value >= 0.0);
            let (start, end) = match (start, end) {
                (Some(start), Some(end)) if end <= start => (Some(start), None),
                values => values,
            };

            Some(SpeakerAttributedTurnRecord {
                speaker,
                text,
                start,
                end,
            })
        })
        .collect()
}

/// A stored transcript style; unreadable JSON reads as no style set.
fn parse_transcript_style(raw: Option<String>) -> AsrTranscriptStyle {
    raw.and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn sanitize_keywords(keywords: Vec<String>) -> Vec<String> {
    keywords
        .into_iter()
        .filter_map(|keyword| sanitize_optional_text(Some(keyword.as_str()), 128))
        .collect()
}

fn sanitize_saa_warnings(warnings: Vec<String>) -> Vec<String> {
    warnings
        .into_iter()
        .filter_map(|warning| sanitize_optional_text(Some(warning.as_str()), 500))
        .collect()
}

fn sanitize_audio_mime_type(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "audio/wav".to_string()
    } else {
        truncate_string(trimmed, 80)
    }
}

fn parse_json_vec<T>(raw: Option<String>) -> Vec<T>
where
    T: for<'de> Deserialize<'de>,
{
    raw.and_then(|value| serde_json::from_str(value.as_str()).ok())
        .unwrap_or_default()
}

fn truncate_string(input: &str, max_chars: usize) -> String {
    let mut result = String::new();
    for (idx, ch) in input.chars().enumerate() {
        if idx >= max_chars {
            break;
        }
        result.push(ch);
    }
    if input.chars().count() > max_chars {
        result.push_str("...");
    }
    result
}

fn validate_runtime_projection_attempt(attempt: &RuntimeProjectionAttempt) -> anyhow::Result<()> {
    if !attempt.is_valid() {
        return Err(anyhow!(
            "Runtime projection attempt requires a stage id and attempt token"
        ));
    }
    Ok(())
}

fn active_transcription_attempt_condition(
    backend: DbBackend,
    attempt: &RuntimeProjectionAttempt,
    now: i64,
) -> Expr {
    let (stage_placeholder, token_placeholder, now_placeholder) = match backend {
        DbBackend::Postgres => ("$1", "$2", "$3"),
        _ => ("?", "?", "?"),
    };
    Expr::cust_with_exprs(
        format!(
            r#"
        EXISTS (
            SELECT 1
            FROM job_stages s
            INNER JOIN runtime_jobs j ON j.id = s.job_id
            WHERE s.id = {stage_placeholder}
              AND s.attempt_token = {token_placeholder}
              AND s.status = 'running'
              AND s.cancellation_state IS NULL
              AND s.lease_expires_at IS NOT NULL
              AND s.lease_expires_at > {now_placeholder}
              AND j.status IN ('queued', 'running', 'retrying')
              AND j.cancellation_state IS NULL
              AND j.route_record_id = transcription_records.id
              AND j.route_record_kind IN ('transcription', 'speaker_attributed_asr')
        )
        "#
        ),
        [
            Expr::value(attempt.stage_id.clone()),
            Expr::value(attempt.attempt_token.clone()),
            Expr::value(now),
        ],
    )
}

fn now_unix_millis_i64() -> i64 {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    duration.as_millis() as i64
}

fn i64_to_u64(value: i64) -> u64 {
    if value.is_negative() {
        0
    } else {
        value as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch_runtime::{
        store::{BatchRuntimeStore, NewJobStage, NewRuntimeJob},
        types::{RuntimeJobKind, RuntimeJobStatus, RuntimeStageStatus},
    };

    fn build_test_store() -> (TranscriptionStore, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "izwi-transcription-store-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let store =
            TranscriptionStore::initialize_at(root.join("izwi.sqlite3"), root.join("media"))
                .expect("test store should initialize");
        (store, root)
    }

    fn sample_record() -> NewTranscriptionRecord {
        NewTranscriptionRecord {
            transcription_mode: TranscriptionRecordMode::Transcription,
            model_id: Some("Parakeet-TDT-0.6B-v3".to_string()),
            aligner_model_id: Some("Qwen3-ForcedAligner-0.6B".to_string()),
            language: Some("English".to_string()),
            target_language: None,
            keywords: Vec::new(),
            transcript_style: AsrTranscriptStyle::default(),
            processing_status: TranscriptionProcessingStatus::Ready,
            processing_error: None,
            processing_progress: None,
            duration_secs: Some(6.0),
            processing_time_ms: 120.0,
            rtf: Some(0.5),
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: Some("meeting.wav".to_string()),
            audio_bytes: vec![0_u8, 1_u8, 2_u8, 3_u8],
            transcription: "Hello there. General Kenobi.".to_string(),
            segments: vec![
                TranscriptionSegmentRecord {
                    start: 0.0,
                    end: 1.2,
                    text: "Hello there.".to_string(),
                    word_start: 0,
                    word_end: 1,
                },
                TranscriptionSegmentRecord {
                    start: 1.4,
                    end: 2.4,
                    text: "General Kenobi.".to_string(),
                    word_start: 2,
                    word_end: 3,
                },
            ],
            words: vec![
                TranscriptionWordRecord {
                    word: "Hello".to_string(),
                    start: 0.0,
                    end: 0.4,
                },
                TranscriptionWordRecord {
                    word: "there".to_string(),
                    start: 0.45,
                    end: 0.9,
                },
                TranscriptionWordRecord {
                    word: "General".to_string(),
                    start: 1.4,
                    end: 1.9,
                },
                TranscriptionWordRecord {
                    word: "Kenobi".to_string(),
                    start: 1.95,
                    end: 2.4,
                },
            ],
            speaker_attributed_text: None,
            speaker_turns: Vec::new(),
            saa_status: SpeakerAttributedAsrStatus::NotRequested,
            saa_warnings: Vec::new(),
            summary_status: TranscriptionSummaryStatus::Ready,
            summary_model_id: Some("Qwen3.5-4B".to_string()),
            summary_text: Some("A short summary of the transcript.".to_string()),
            summary_error: None,
            summary_updated_at: Some(1),
        }
    }

    fn completed_record() -> CompleteTranscriptionRecord {
        CompleteTranscriptionRecord {
            transcription_mode: TranscriptionRecordMode::Transcription,
            model_id: Some("Parakeet-TDT-0.6B-v3".to_string()),
            aligner_model_id: None,
            language: Some("English".to_string()),
            duration_secs: Some(1.0),
            processing_time_ms: 20.0,
            rtf: Some(0.02),
            transcription: "Attempt-fenced transcript".to_string(),
            segments: Vec::new(),
            words: Vec::new(),
            speaker_attributed_text: None,
            speaker_turns: Vec::new(),
            saa_status: SpeakerAttributedAsrStatus::NotRequested,
            saa_warnings: Vec::new(),
            alignment_warnings: Vec::new(),
            summary_status: TranscriptionSummaryStatus::NotRequested,
            summary_model_id: None,
            summary_text: None,
            summary_error: None,
            summary_updated_at: None,
        }
    }

    async fn claim_projection_attempt(
        store: &TranscriptionStore,
        route_record_kind: &str,
        route_record_id: &str,
    ) -> (BatchRuntimeStore, RuntimeProjectionAttempt) {
        let runtime = BatchRuntimeStore::initialize_with_database(store.db.clone());
        let job = runtime
            .create_job(NewRuntimeJob {
                job_kind: RuntimeJobKind::AsrTranscription,
                status: RuntimeJobStatus::Queued,
                priority: 0,
                model_id: Some("test-asr".to_string()),
                capability: Some("asr".to_string()),
                route_record_kind: Some(route_record_kind.to_string()),
                route_record_id: Some(route_record_id.to_string()),
                input_media_asset_id: None,
                input_text_asset_id: None,
                request_json: serde_json::json!({}),
                model_snapshot_json: serde_json::json!({}),
                retry_policy_json: serde_json::json!({"max_attempts": 2}),
                max_attempts: 2,
                idempotency_key: None,
                correlation_id: None,
            })
            .await
            .expect("runtime job");
        runtime
            .create_stage(NewJobStage {
                job_id: job.id,
                sequence: 0,
                stage_kind: "asr_decode".to_string(),
                status: RuntimeStageStatus::Queued,
                capability: Some("asr".to_string()),
                model_id: Some("test-asr".to_string()),
                max_attempts: 2,
                input_artifact_ids: Vec::new(),
            })
            .await
            .expect("runtime stage");
        let claimed = runtime
            .claim_next_stage("projection-test-worker", 60_000)
            .await
            .expect("stage claim")
            .expect("claimable stage");
        let attempt = RuntimeProjectionAttempt::new(
            claimed.stage.id,
            claimed.stage.attempt_token.expect("attempt token"),
        );
        (runtime, attempt)
    }

    #[tokio::test]
    async fn persists_alignment_metadata() {
        let (store, root) = build_test_store();

        let created = store
            .create_record(sample_record(), &TenantScope::anonymous())
            .await
            .expect("record should be created");

        assert_eq!(
            created.aligner_model_id.as_deref(),
            Some("Qwen3-ForcedAligner-0.6B")
        );
        assert_eq!(
            created.processing_status,
            TranscriptionProcessingStatus::Ready
        );
        assert_eq!(
            created.transcription_mode,
            TranscriptionRecordMode::Transcription
        );
        assert_eq!(created.words.len(), 4);
        assert_eq!(created.segments.len(), 2);
        assert_eq!(created.saa_status, SpeakerAttributedAsrStatus::NotRequested);
        assert!(created.speaker_attributed_text.is_none());
        assert!(created.speaker_turns.is_empty());
        assert_eq!(created.summary_status, TranscriptionSummaryStatus::Ready);
        assert_eq!(created.summary_model_id.as_deref(), Some("Qwen3.5-4B"));
        assert_eq!(
            created.summary_text.as_deref(),
            Some("A short summary of the transcript.")
        );

        let fetched = store
            .get_record(created.id.clone(), &RecordScope::All)
            .await
            .expect("fetch should succeed")
            .expect("record should exist");

        assert_eq!(fetched.words.len(), 4);
        assert_eq!(fetched.segments[0].text, "Hello there.");
        assert!(fetched.target_language.is_none());
        assert!(fetched.keywords.is_empty());

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn persists_the_transcript_style_a_job_set() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.model_id = Some("Rumble-2-Flash".to_string());
        record.transcript_style = AsrTranscriptStyle {
            digits: Some(false),
            filler: None,
            verbatim: Some(true),
        };
        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("record should be created");
        let fetched = store
            .get_record(created.id.clone(), &RecordScope::All)
            .await
            .expect("fetch should succeed")
            .expect("record should exist");
        for record in [&created, &fetched] {
            assert_eq!(record.transcript_style.digits, Some(false));
            assert_eq!(record.transcript_style.filler, None);
            assert_eq!(record.transcript_style.verbatim, Some(true));
        }
        let json = serde_json::to_value(&fetched).unwrap();
        assert_eq!(
            json["transcript_style"],
            serde_json::json!({ "digits": false, "verbatim": true })
        );

        // A job that set none stores nothing and reports nothing.
        let plain = store
            .create_record(sample_record(), &TenantScope::anonymous())
            .await
            .expect("record should be created");
        assert!(plain.transcript_style.is_default());
        assert!(serde_json::to_value(&plain)
            .unwrap()
            .get("transcript_style")
            .is_none());

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn persists_the_translation_target_and_keywords() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.model_id = Some("Granite-Speech-5.0-2B".to_string());
        record.language = Some("fr".to_string());
        record.target_language = Some(" English ".to_string());
        record.keywords = vec!["Izwi".to_string(), " ".to_string(), "Granite".to_string()];

        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("record should be created");
        let fetched = store
            .get_record(created.id.clone(), &RecordScope::All)
            .await
            .expect("fetch should succeed")
            .expect("record should exist");

        for record in [&created, &fetched] {
            assert_eq!(record.language.as_deref(), Some("fr"));
            assert_eq!(record.target_language.as_deref(), Some("English"));
            assert_eq!(record.keywords, vec!["Izwi", "Granite"]);
        }

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn persists_speaker_attributed_asr_metadata() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.transcription_mode = TranscriptionRecordMode::SpeakerAttributedAsr;
        record.model_id = Some("Granite-Speech-4.1-2B-Plus".to_string());
        record.transcription = "[Speaker 1]: hello\n[Speaker 2]: hi there".to_string();
        record.speaker_attributed_text = Some(record.transcription.clone());
        record.speaker_turns = vec![
            SpeakerAttributedTurnRecord {
                speaker: "Speaker 1".to_string(),
                text: "hello".to_string(),
                start: None,
                end: None,
            },
            SpeakerAttributedTurnRecord {
                speaker: "Speaker 2".to_string(),
                text: "hi there".to_string(),
                start: None,
                end: None,
            },
        ];
        record.saa_status = SpeakerAttributedAsrStatus::Warning;
        record.saa_warnings = vec!["Expected 3 speakers but Granite emitted 2.".to_string()];

        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("record should be created");

        assert_eq!(
            created.transcription_mode,
            TranscriptionRecordMode::SpeakerAttributedAsr
        );
        assert_eq!(
            created.speaker_attributed_text.as_deref(),
            Some("[Speaker 1]: hello [Speaker 2]: hi there")
        );
        assert_eq!(created.speaker_turns.len(), 2);
        assert_eq!(created.saa_status, SpeakerAttributedAsrStatus::Warning);
        assert_eq!(created.saa_warnings.len(), 1);

        let (summaries, _) = store
            .list_records_page(10, None)
            .await
            .expect("summary should load");
        assert_eq!(
            summaries[0].transcription_mode,
            TranscriptionRecordMode::SpeakerAttributedAsr
        );
        assert_eq!(summaries[0].speaker_turn_count, 2);
        assert_eq!(
            summaries[0].speaker_attributed_text_preview.as_deref(),
            Some("[Speaker 1]: hello [Speaker 2]: hi there")
        );

        let normal_record = store
            .create_record(sample_record(), &TenantScope::anonymous())
            .await
            .expect("normal record should be created");
        let (transcription_summaries, _) = store
            .list_records_page_for_mode(TranscriptionRecordMode::Transcription, 10, None)
            .await
            .expect("transcription summaries should load");
        assert_eq!(transcription_summaries.len(), 1);
        assert_eq!(transcription_summaries[0].id, normal_record.id);

        let (saa_summaries, _) = store
            .list_records_page_for_mode(TranscriptionRecordMode::SpeakerAttributedAsr, 10, None)
            .await
            .expect("SAA summaries should load");
        assert_eq!(saa_summaries.len(), 1);
        assert_eq!(saa_summaries[0].id, created.id);

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn stores_uploaded_source_audio_metadata_and_bytes() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.audio_mime_type = "audio/mpeg".to_string();
        record.audio_filename = Some("board-review.mp3".to_string());
        record.audio_bytes = vec![0x49, 0x44, 0x33, 0x04];

        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("record should be created");

        assert_eq!(created.audio_mime_type, "audio/mpeg");
        assert_eq!(created.audio_filename.as_deref(), Some("board-review.mp3"));

        let audio = store
            .get_audio(created.id.clone(), &RecordScope::All)
            .await
            .expect("audio should load")
            .expect("audio should exist");

        assert_eq!(audio.audio_mime_type, "audio/mpeg");
        assert_eq!(audio.audio_filename.as_deref(), Some("board-review.mp3"));
        assert_eq!(audio.audio_bytes, vec![0x49, 0x44, 0x33, 0x04]);

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn keeps_plain_transcriptions_without_timestamps() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.aligner_model_id = None;
        record.words = Vec::new();
        record.segments = Vec::new();
        record.processing_status = TranscriptionProcessingStatus::Ready;
        record.summary_status = TranscriptionSummaryStatus::NotRequested;
        record.summary_model_id = None;
        record.summary_text = None;
        record.summary_error = None;
        record.summary_updated_at = None;

        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("record should be created");

        assert!(created.aligner_model_id.is_none());
        assert!(created.words.is_empty());
        assert!(created.segments.is_empty());
        assert_eq!(
            created.summary_status,
            TranscriptionSummaryStatus::NotRequested
        );
        assert!(created.summary_text.is_none());

        let (summaries, next_cursor) = store
            .list_records_page(10, None)
            .await
            .expect("list should succeed");
        assert_eq!(summaries.len(), 1);
        assert!(next_cursor.is_none());
        assert!(summaries[0].transcription_preview.contains("Hello there."));
        assert_eq!(
            summaries[0].summary_status,
            TranscriptionSummaryStatus::NotRequested
        );

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn updates_pending_records_through_processing_and_completion() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.processing_status = TranscriptionProcessingStatus::Pending;
        record.duration_secs = None;
        record.processing_time_ms = 0.0;
        record.rtf = None;
        record.transcription = String::new();
        record.segments = Vec::new();
        record.words = Vec::new();
        record.summary_status = TranscriptionSummaryStatus::NotRequested;
        record.summary_model_id = None;
        record.summary_text = None;
        record.summary_error = None;
        record.summary_updated_at = None;

        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("pending record should be created");
        assert_eq!(
            created.processing_status,
            TranscriptionProcessingStatus::Pending
        );
        assert_eq!(created.transcription, "");
        assert!(created.processing_progress.is_none());

        let processing = store
            .update_processing_status(
                created.id.clone(),
                TranscriptionProcessingStatus::Processing,
                None,
                &RecordScope::All,
            )
            .await
            .expect("status update should succeed")
            .expect("record should exist");
        assert_eq!(
            processing.processing_status,
            TranscriptionProcessingStatus::Processing
        );
        assert!(processing.processing_progress.is_none());

        let progress = AsrProgress {
            phase: izwi_core::AsrProgressPhase::ChunkFinished,
            current_chunk: Some(1),
            total_chunks: Some(2),
            processed_audio_secs: Some(3.0),
            total_audio_secs: Some(6.0),
            percent: Some(50.0),
        };
        let with_progress = store
            .update_processing_progress(created.id.clone(), Some(progress.clone()))
            .await
            .expect("progress update should succeed")
            .expect("record should exist");
        assert_eq!(with_progress.processing_progress, Some(progress.clone()));

        let (summaries, _) = store
            .list_records_page(10, None)
            .await
            .expect("list should include progress");
        assert_eq!(summaries[0].processing_progress, Some(progress.clone()));

        let completed = store
            .complete_record(
                created.id.clone(),
                CompleteTranscriptionRecord {
                    transcription_mode: TranscriptionRecordMode::Transcription,
                    model_id: Some("Parakeet-TDT-0.6B-v3".to_string()),
                    aligner_model_id: Some("Qwen3-ForcedAligner-0.6B".to_string()),
                    language: Some("English".to_string()),
                    duration_secs: Some(6.0),
                    processing_time_ms: 120.0,
                    rtf: Some(0.5),
                    transcription: "Hello there. General Kenobi.".to_string(),
                    segments: vec![TranscriptionSegmentRecord {
                        start: 0.0,
                        end: 1.2,
                        text: "Hello there.".to_string(),
                        word_start: 0,
                        word_end: 1,
                    }],
                    words: vec![TranscriptionWordRecord {
                        word: "Hello".to_string(),
                        start: 0.0,
                        end: 0.4,
                    }],
                    speaker_attributed_text: None,
                    speaker_turns: Vec::new(),
                    saa_status: SpeakerAttributedAsrStatus::NotRequested,
                    saa_warnings: Vec::new(),
                    alignment_warnings: Vec::new(),
                    summary_status: TranscriptionSummaryStatus::Pending,
                    summary_model_id: Some("Qwen3.5-4B".to_string()),
                    summary_text: None,
                    summary_error: None,
                    summary_updated_at: None,
                },
            )
            .await
            .expect("completion should succeed")
            .expect("record should exist");

        assert_eq!(
            completed.processing_status,
            TranscriptionProcessingStatus::Ready
        );
        assert!(completed.processing_error.is_none());
        assert!(completed.processing_progress.is_none());
        assert_eq!(
            completed.summary_status,
            TranscriptionSummaryStatus::Pending
        );
        assert_eq!(completed.transcription, "Hello there. General Kenobi.");

        let ignored_late_progress = store
            .update_processing_progress(created.id.clone(), Some(progress.clone()))
            .await
            .expect("late progress update should not fail");
        assert!(
            ignored_late_progress.is_none(),
            "ready records should ignore stale progress writes"
        );
        let completed_after_late_progress = store
            .get_record(created.id.clone(), &RecordScope::All)
            .await
            .expect("record reload should succeed")
            .expect("record should still exist");
        assert!(completed_after_late_progress.processing_progress.is_none());

        let summarized = store
            .update_summary(
                created.id.clone(),
                UpdateTranscriptionSummary {
                    status: TranscriptionSummaryStatus::Ready,
                    model_id: Some("Qwen3.5-4B".to_string()),
                    text: Some("A concise summary.".to_string()),
                    error: None,
                    updated_at: None,
                },
                &RecordScope::All,
            )
            .await
            .expect("summary update should succeed")
            .expect("ready record should accept summary updates");
        assert_eq!(summarized.summary_status, TranscriptionSummaryStatus::Ready);
        assert_eq!(
            summarized.summary_text.as_deref(),
            Some("A concise summary.")
        );

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn stores_failed_processing_errors_on_records() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.processing_status = TranscriptionProcessingStatus::Pending;
        record.transcription = String::new();
        record.segments = Vec::new();
        record.words = Vec::new();
        record.summary_status = TranscriptionSummaryStatus::NotRequested;
        record.summary_model_id = None;
        record.summary_text = None;
        record.summary_error = None;
        record.summary_updated_at = None;

        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("pending record should be created");

        let failed = store
            .update_processing_status(
                created.id.clone(),
                TranscriptionProcessingStatus::Failed,
                Some("Runtime unavailable".to_string()),
                &RecordScope::All,
            )
            .await
            .expect("failed status update should succeed")
            .expect("record should exist");

        assert_eq!(
            failed.processing_status,
            TranscriptionProcessingStatus::Failed
        );
        assert_eq!(
            failed.processing_error.as_deref(),
            Some("Runtime unavailable")
        );

        let (summaries, next_cursor) = store
            .list_records_page(10, None)
            .await
            .expect("list should succeed");
        assert!(next_cursor.is_none());
        assert_eq!(
            summaries[0].processing_status,
            TranscriptionProcessingStatus::Failed
        );
        assert_eq!(summaries[0].transcription_preview, "Runtime unavailable");

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    /// A summary left pending by a previous process fails at startup with a
    /// reason, instead of staying pending (and polled) forever.
    #[tokio::test]
    async fn startup_fails_summaries_left_pending() {
        let (store, root) = build_test_store();
        let mut pending = sample_record();
        pending.summary_status = TranscriptionSummaryStatus::Pending;
        pending.summary_text = None;
        let pending = store
            .create_record(pending, &TenantScope::anonymous())
            .await
            .expect("pending summary");
        let ready = store
            .create_record(sample_record(), &TenantScope::anonymous())
            .await
            .expect("ready summary");

        store
            .fail_interrupted_records()
            .await
            .expect("startup recovery");

        let pending = store
            .get_record(pending.id, &RecordScope::All)
            .await
            .expect("lookup")
            .expect("record");
        assert_eq!(pending.summary_status, TranscriptionSummaryStatus::Failed);
        assert_eq!(
            pending.summary_error.as_deref(),
            Some(crate::diarization_store::SUMMARY_INTERRUPTED_ERROR)
        );
        let ready = store
            .get_record(ready.id, &RecordScope::All)
            .await
            .expect("lookup")
            .expect("record");
        assert_eq!(ready.summary_status, TranscriptionSummaryStatus::Ready);
        assert_eq!(
            ready.summary_text.as_deref(),
            Some("A short summary of the transcript.")
        );

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    /// P1V-1: a streamed transcription left processing by a previous process
    /// fails at startup; a record a queued runtime job will still run is left
    /// to the runtime.
    #[tokio::test]
    async fn startup_fails_only_records_without_an_active_runtime_job() {
        let (store, root) = build_test_store();
        let pending = |status| {
            let mut record = sample_record();
            record.processing_status = status;
            record.transcription = String::new();
            record.segments.clear();
            record.words.clear();
            record
        };
        let streamed = store
            .create_record(
                pending(TranscriptionProcessingStatus::Processing),
                &TenantScope::anonymous(),
            )
            .await
            .expect("streamed record");
        let queued = store
            .create_record(
                pending(TranscriptionProcessingStatus::Pending),
                &TenantScope::anonymous(),
            )
            .await
            .expect("queued record");
        let (_runtime, _attempt) = claim_projection_attempt(
            &store,
            TranscriptionRecordMode::Transcription.as_db_value(),
            &queued.id,
        )
        .await;

        assert_eq!(
            store
                .fail_interrupted_records()
                .await
                .expect("startup recovery"),
            Some(1)
        );
        let streamed = store
            .get_record(streamed.id, &RecordScope::All)
            .await
            .expect("lookup")
            .expect("record");
        assert_eq!(
            streamed.processing_status,
            TranscriptionProcessingStatus::Failed
        );
        assert_eq!(
            streamed.processing_error.as_deref(),
            Some(crate::diarization_store::INTERRUPTED_BY_SHUTDOWN_ERROR)
        );
        let queued = store
            .get_record(queued.id, &RecordScope::All)
            .await
            .expect("lookup")
            .expect("record");
        assert_eq!(
            queued.processing_status,
            TranscriptionProcessingStatus::Pending
        );

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    /// P1V-1 on a database several nodes share: node A's startup fails the
    /// streams A left running, leaves node B's, and fails a record whose
    /// runtime job ended (no node runs it). Unowned rows are recovered only
    /// where the database belongs to one node.
    #[tokio::test]
    async fn startup_recovery_leaves_other_nodes_streams_running() {
        let (store, root) = build_test_store();
        let node = |id| {
            store
                .clone()
                .with_node_identity(NodeIdentity::configured(id).expect("node id"))
        };
        let (node_a, node_b) = (node("node-a"), node("node-b"));
        let streaming = || {
            let mut record = sample_record();
            record.processing_status = TranscriptionProcessingStatus::Processing;
            record.transcription = String::new();
            record.segments.clear();
            record.words.clear();
            record
        };
        let a_stream = node_a
            .create_record(streaming(), &TenantScope::anonymous())
            .await
            .expect("A");
        let b_stream = node_b
            .create_record(streaming(), &TenantScope::anonymous())
            .await
            .expect("B");
        let b_durable = node_b
            .create_record(streaming(), &TenantScope::anonymous())
            .await
            .expect("B job");
        let legacy = node_a
            .create_record(streaming(), &TenantScope::anonymous())
            .await
            .expect("legacy");
        let (_runtime, _attempt) = claim_projection_attempt(
            &store,
            TranscriptionRecordMode::Transcription.as_db_value(),
            &b_durable.id,
        )
        .await;
        let db = store.db.connection().await.expect("db");
        for (sql, id) in [
            (
                "UPDATE runtime_jobs SET status = 'failed' WHERE route_record_id = ?1",
                &b_durable.id,
            ),
            (
                "UPDATE transcription_records SET owner_node_id = NULL WHERE id = ?1",
                &legacy.id,
            ),
        ] {
            db.execute_raw(raw::statement(db, sql, vec![id.clone().into()]).expect("sql"))
                .await
                .expect("fixture update");
        }
        let status = |id: &String| {
            let store = store.clone();
            let id = id.clone();
            async move {
                store
                    .get_record(id, &RecordScope::All)
                    .await
                    .expect("lookup")
                    .expect("record")
                    .processing_status
            }
        };
        use TranscriptionProcessingStatus::{Failed, Processing};

        let shared = RecoveryScope {
            owner: "node-a".to_string(),
            include_unowned: false,
        };
        assert_eq!(
            node_a
                .fail_interrupted_records_in(&shared)
                .await
                .expect("A recovery"),
            2
        );
        assert_eq!(status(&a_stream.id).await, Failed);
        assert_eq!(status(&b_durable.id).await, Failed);
        assert_eq!(status(&b_stream.id).await, Processing);
        assert_eq!(status(&legacy.id).await, Processing);

        assert_eq!(
            node_a.fail_interrupted_records().await.expect("A recovery"),
            Some(1)
        );
        assert_eq!(status(&legacy.id).await, Failed);
        assert_eq!(status(&b_stream.id).await, Processing);

        assert_eq!(
            node_b.fail_interrupted_records().await.expect("B recovery"),
            Some(1)
        );
        assert_eq!(status(&b_stream.id).await, Failed);

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn fences_projection_writes_to_the_bound_active_attempt() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.processing_status = TranscriptionProcessingStatus::Pending;
        record.transcription = String::new();
        record.segments.clear();
        record.words.clear();
        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("pending record");
        let (runtime, attempt) = claim_projection_attempt(
            &store,
            TranscriptionRecordMode::Transcription.as_db_value(),
            &created.id,
        )
        .await;

        store
            .bind_runtime_attempt(created.id.clone(), &attempt)
            .await
            .expect("attempt binding")
            .expect("active attempt should bind");
        let processing = store
            .update_processing_status_for_attempt(
                created.id.clone(),
                &attempt,
                TranscriptionProcessingStatus::Processing,
                None,
            )
            .await
            .expect("processing update")
            .expect("bound attempt should update");
        assert_eq!(
            processing.processing_status,
            TranscriptionProcessingStatus::Processing
        );

        let stale = RuntimeProjectionAttempt::new(attempt.stage_id.clone(), "stale-token");
        assert!(store
            .update_processing_progress_for_attempt(
                created.id.clone(),
                &stale,
                Some(AsrProgress {
                    phase: izwi_core::AsrProgressPhase::ChunkFinished,
                    current_chunk: Some(1),
                    total_chunks: Some(1),
                    processed_audio_secs: Some(1.0),
                    total_audio_secs: Some(1.0),
                    percent: Some(100.0),
                }),
            )
            .await
            .expect("stale progress should be ignored")
            .is_none());
        assert!(store
            .complete_record_for_attempt(created.id.clone(), &stale, completed_record())
            .await
            .expect("stale completion should be ignored")
            .is_none());

        let completed = store
            .complete_record_for_attempt(created.id.clone(), &attempt, completed_record())
            .await
            .expect("active completion")
            .expect("active attempt should complete");
        assert_eq!(
            completed.processing_status,
            TranscriptionProcessingStatus::Ready
        );
        assert_eq!(completed.transcription, "Attempt-fenced transcript");

        let db = runtime.connection().await.expect("runtime database");
        db.execute_raw(
            raw::statement(
                db,
                "UPDATE job_stages SET lease_expires_at = ?1 WHERE id = ?2",
                vec![
                    now_unix_millis_i64().saturating_sub(1).into(),
                    attempt.stage_id.clone().into(),
                ],
            )
            .expect("expiry statement"),
        )
        .await
        .expect("expire lease");
        assert!(store
            .fail_record_for_attempt(created.id.clone(), &attempt, "late failure".to_string(),)
            .await
            .expect("expired attempt should be ignored")
            .is_none());
        let unchanged = store
            .get_record(created.id, &RecordScope::All)
            .await
            .expect("record lookup")
            .expect("record");
        assert_eq!(
            unchanged.processing_status,
            TranscriptionProcessingStatus::Ready
        );

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }

    #[tokio::test]
    async fn cancellation_request_fences_attempt_transcript_completion() {
        let (store, root) = build_test_store();
        let mut record = sample_record();
        record.processing_status = TranscriptionProcessingStatus::Pending;
        record.transcription.clear();
        record.segments.clear();
        record.words.clear();
        let created = store
            .create_record(record, &TenantScope::anonymous())
            .await
            .expect("pending record");
        let (runtime, attempt) = claim_projection_attempt(
            &store,
            TranscriptionRecordMode::Transcription.as_db_value(),
            &created.id,
        )
        .await;
        store
            .bind_runtime_attempt(created.id.clone(), &attempt)
            .await
            .expect("attempt binding")
            .expect("active attempt should bind");
        let stage = runtime
            .get_stage(&attempt.stage_id)
            .await
            .expect("stage")
            .expect("stage exists");
        runtime
            .cancel_job(&stage.job_id, Some("cancel before publication".to_string()))
            .await
            .expect("cancellation request")
            .expect("job should accept cancellation");

        assert!(store
            .complete_record_for_attempt(created.id.clone(), &attempt, completed_record())
            .await
            .expect("cancelled completion should be ignored")
            .is_none());
        let unchanged = store
            .get_record(created.id, &RecordScope::All)
            .await
            .expect("record lookup")
            .expect("record");
        assert_ne!(
            unchanged.processing_status,
            TranscriptionProcessingStatus::Ready
        );

        std::fs::remove_dir_all(root).expect("test temp dir should be removable");
    }
}
