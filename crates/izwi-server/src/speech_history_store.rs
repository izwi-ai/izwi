//! Persistent speech generation history storage backed by SQLite.
//!
//! Every record belongs to the tenant that created it ([`TenantScope`]):
//! request-facing reads, updates and deletes take a [`RecordScope`], and a
//! record outside it is reported as missing. The work a record's own job,
//! stage or stream does afterwards writes by record id.

use anyhow::{anyhow, Context};
use izwi_hooks::{HookMetadata, MediaNamespace, MediaStorageProvider, TenantScope};
use sea_orm::sea_query::Expr;
use sea_orm::{
    ColumnTrait, ConnectionTrait, DbBackend, EntityTrait, QueryFilter, QueryResult, Set, Value,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{
    artifact_store::{ArtifactId, ArtifactRetention, ArtifactStore, ArtifactTenant},
    db::{raw, StoreDatabase},
    entity::{speech_history_records, RuntimeProjectionAttempt},
    ids::new_uuid,
    node_identity::{NodeIdentity, RecoveryScope},
    persistence::{
        delete_media_object, persist_audio_object, read_media_object, tenant_media_metadata,
    },
    tenancy::RecordScope,
};

/// Incremental mono PCM16 WAV spool. Drop removes partial output on any failure,
/// cancellation or disconnect. `finish_file` retains the file without an upload buffer.
pub(crate) struct SpeechWavSpool {
    file: tokio::fs::File,
    temporary: crate::speech_spool::SpeechTempFile,
    sample_rate: u32,
    pcm_bytes: usize,
    max_pcm_bytes: usize,
    reserved_pcm_bytes: Option<usize>,
    disk_reservation: crate::speech_resource_budget::ByteReservation,
}

impl SpeechWavSpool {
    pub(crate) fn new(sample_rate: u32, max_pcm_bytes: usize) -> anyhow::Result<Self> {
        let reservation = crate::speech_resource_budget::spool_budget().reserve(44)?;
        Self::with_reservation(sample_rate, max_pcm_bytes, None, reservation)
    }

    /// Finalization knows its entire PCM size from the durable journal. Reserve
    /// all disk credits before rebuilding, waiting for other finalizers to finish.
    pub(crate) async fn new_reserved(
        sample_rate: u32,
        max_pcm_bytes: usize,
        exact_pcm_bytes: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            sample_rate > 0 && sample_rate <= u32::MAX / 2,
            "Invalid WAV sample rate"
        );
        anyhow::ensure!(
            exact_pcm_bytes > 0 && exact_pcm_bytes.is_multiple_of(2),
            "Invalid finalized PCM byte count"
        );
        anyhow::ensure!(
            exact_pcm_bytes <= max_pcm_bytes.min(u32::MAX as usize - 44),
            "Streaming audio exceeds its WAV spool byte limit"
        );
        let total = exact_pcm_bytes
            .checked_add(44)
            .context("WAV spool size overflow")?;
        let reservation = crate::speech_resource_budget::spool_budget()
            .reserve_wait(total)
            .await?;
        Self::with_reservation(
            sample_rate,
            max_pcm_bytes,
            Some(exact_pcm_bytes),
            reservation,
        )
    }

    fn with_reservation(
        sample_rate: u32,
        max_pcm_bytes: usize,
        reserved_pcm_bytes: Option<usize>,
        disk_reservation: crate::speech_resource_budget::ByteReservation,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            sample_rate > 0 && sample_rate <= u32::MAX / 2,
            "Invalid WAV sample rate"
        );
        let temporary =
            crate::speech_spool::new_speech_tempfile().context("Create speech WAV spool")?;
        let mut file = temporary.reopen()?;
        std::io::Write::write_all(&mut file, &[0; 44])?;
        Ok(Self {
            file: tokio::fs::File::from_std(file),
            temporary,
            sample_rate,
            pcm_bytes: 0,
            max_pcm_bytes: max_pcm_bytes.min(u32::MAX as usize - 44),
            reserved_pcm_bytes,
            disk_reservation,
        })
    }

    pub(crate) async fn append_pcm(&mut self, pcm: &[u8]) -> anyhow::Result<()> {
        use tokio::io::AsyncWriteExt;
        anyhow::ensure!(
            pcm.len().is_multiple_of(2),
            "PCM16 chunk has an incomplete sample"
        );
        let next = self
            .pcm_bytes
            .checked_add(pcm.len())
            .context("WAV spool size overflow")?;
        anyhow::ensure!(
            next <= self.max_pcm_bytes,
            "Streaming audio exceeds its WAV spool byte limit"
        );
        if let Some(reserved) = self.reserved_pcm_bytes {
            anyhow::ensure!(
                next <= reserved,
                "Finalized PCM exceeds its reserved sample count"
            );
        } else {
            self.disk_reservation.grow(pcm.len())?;
        }
        self.file
            .write_all(pcm)
            .await
            .context("Write speech WAV spool")?;
        self.pcm_bytes = next;
        Ok(())
    }

    pub(crate) async fn finish_file(mut self) -> anyhow::Result<SpeechWavArtifact> {
        use tokio::io::{AsyncSeekExt, AsyncWriteExt};
        anyhow::ensure!(
            self.pcm_bytes > 0,
            "Streaming generation produced no PCM audio"
        );
        anyhow::ensure!(
            self.reserved_pcm_bytes
                .is_none_or(|expected| expected == self.pcm_bytes),
            "Finalized PCM does not match its reserved sample count"
        );
        let pcm_bytes = u32::try_from(self.pcm_bytes)?;
        let mut header = Vec::with_capacity(44);
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&(36 + pcm_bytes).to_le_bytes());
        header.extend_from_slice(b"WAVEfmt ");
        header.extend_from_slice(&16u32.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&self.sample_rate.to_le_bytes());
        header.extend_from_slice(&(self.sample_rate * 2).to_le_bytes());
        header.extend_from_slice(&2u16.to_le_bytes());
        header.extend_from_slice(&16u16.to_le_bytes());
        header.extend_from_slice(b"data");
        header.extend_from_slice(&pcm_bytes.to_le_bytes());
        self.file.seek(std::io::SeekFrom::Start(0)).await?;
        self.file.write_all(&header).await?;
        self.file.flush().await?;
        self.file.sync_all().await?;
        drop(self.file);
        Ok(SpeechWavArtifact {
            temporary: self.temporary,
            sample_rate: self.sample_rate,
            pcm_bytes: self.pcm_bytes,
            _disk_reservation: self.disk_reservation,
        })
    }

    /// Compatibility adapter for consumers explicitly requiring bounded bytes.
    pub(crate) async fn finish(self) -> anyhow::Result<SpeechWavUpload> {
        use tokio::io::AsyncReadExt;
        let artifact = self.finish_file().await?;
        let length = artifact.len() as usize;
        let reservation = crate::speech_resource_budget::upload_budget().reserve(length)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .context("Reserve bounded WAV upload buffer")?;
        bytes.resize(length, 0);
        artifact
            .open()
            .await?
            .read_exact(&mut bytes)
            .await
            .context("Read finalized WAV spool")?;
        // Keep the temporary owner until all asynchronous file work has finished.
        drop(artifact);
        Ok(SpeechWavUpload {
            bytes,
            _reservation: reservation,
        })
    }
}

/// Owns both the finalized file and its disk reservation through upload/response.
pub(crate) struct SpeechWavArtifact {
    temporary: crate::speech_spool::SpeechTempFile,
    sample_rate: u32,
    pcm_bytes: usize,
    _disk_reservation: crate::speech_resource_budget::ByteReservation,
}

impl SpeechWavArtifact {
    pub(crate) fn path(&self) -> &std::path::Path {
        self.temporary.path()
    }
    pub(crate) fn len(&self) -> u64 {
        self.pcm_bytes as u64 + 44
    }
    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    pub(crate) fn sample_count(&self) -> u64 {
        self.pcm_bytes as u64 / 2
    }
    pub(crate) async fn open(&self) -> anyhow::Result<tokio::fs::File> {
        Ok(tokio::fs::File::open(self.path()).await?)
    }
}

/// Keep this owner alive until media persistence finishes, including while its
/// byte vector has been moved into the provider request.
pub(crate) struct SpeechWavUpload {
    pub(crate) bytes: Vec<u8>,
    _reservation: crate::speech_resource_budget::ByteReservation,
}

impl std::ops::Deref for SpeechWavUpload {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl AsRef<[u8]> for SpeechWavUpload {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

pub struct StoredSpeechAudioStream {
    pub audio: izwi_hooks::StoredMediaStream,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpeechRouteKind {
    TextToSpeech,
    VoiceDesign,
    VoiceCloning,
    /// Studio paragraph renders. They belong to their project, so no
    /// history route lists, serves or deletes them.
    Studio,
}

impl SpeechRouteKind {
    pub const fn as_db_value(self) -> &'static str {
        match self {
            Self::TextToSpeech => "text_to_speech",
            Self::VoiceDesign => "voice_design",
            Self::VoiceCloning => "voice_cloning",
            Self::Studio => "studio",
        }
    }

    fn from_db_value(raw: &str) -> Option<Self> {
        match raw {
            "text_to_speech" => Some(Self::TextToSpeech),
            "voice_design" => Some(Self::VoiceDesign),
            "voice_cloning" => Some(Self::VoiceCloning),
            "studio" => Some(Self::Studio),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum SpeechHistoryProcessingStatus {
    Pending,
    Processing,
    #[default]
    Ready,
    Failed,
}

impl SpeechHistoryProcessingStatus {
    pub const fn as_db_value(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Processing => "processing",
            Self::Ready => "ready",
            Self::Failed => "failed",
        }
    }

    pub(crate) fn from_db_value(raw: &str) -> Option<Self> {
        match raw {
            "pending" => Some(Self::Pending),
            "processing" => Some(Self::Processing),
            "ready" => Some(Self::Ready),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SpeechHistoryRecordSummary {
    pub id: String,
    pub created_at: u64,
    pub route_kind: SpeechRouteKind,
    pub processing_status: SpeechHistoryProcessingStatus,
    pub processing_error: Option<String>,
    pub model_id: Option<String>,
    pub speaker: Option<String>,
    pub language: Option<String>,
    pub saved_voice_id: Option<String>,
    pub speed: Option<f64>,
    pub input_preview: String,
    pub input_chars: usize,
    pub generation_time_ms: f64,
    pub audio_duration_secs: Option<f64>,
    pub rtf: Option<f64>,
    pub tokens_generated: Option<usize>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    /// Why generation ended (`stop`, `length`, `context_length`), when the
    /// model reported it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpeechHistoryRecordListCursor {
    pub created_at: u64,
    pub id: String,
}

/// Which kind of voice a record used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechHistoryVoiceKind {
    /// A model's built-in speaker.
    BuiltIn,
    /// The user's own voice: a saved (cloned or designed) voice, or a take
    /// generated from a voice description.
    Saved,
}

/// Optional list filters; the default lists every record.
#[derive(Debug, Clone, Default)]
pub struct SpeechHistoryListFilter {
    /// Case-insensitive match on the input text or the speaker name.
    pub search: Option<String>,
    pub voice_kind: Option<SpeechHistoryVoiceKind>,
    /// Only these statuses; empty means all.
    pub statuses: Vec<SpeechHistoryProcessingStatus>,
    /// Only records created at or after this Unix millisecond time.
    pub created_after: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct SpeechHistoryPage {
    pub records: Vec<SpeechHistoryRecordSummary>,
    pub next_cursor: Option<SpeechHistoryRecordListCursor>,
    /// Records matching the filter, ignoring paging.
    pub total: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpeechHistoryRecord {
    pub id: String,
    pub created_at: u64,
    pub route_kind: SpeechRouteKind,
    pub processing_status: SpeechHistoryProcessingStatus,
    pub processing_error: Option<String>,
    pub model_id: Option<String>,
    pub speaker: Option<String>,
    pub language: Option<String>,
    pub saved_voice_id: Option<String>,
    pub speed: Option<f64>,
    pub input_text: String,
    pub voice_description: Option<String>,
    pub reference_text: Option<String>,
    pub generation_time_ms: f64,
    pub audio_duration_secs: Option<f64>,
    pub rtf: Option<f64>,
    pub tokens_generated: Option<usize>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    /// Why generation ended (`stop`, `length`, `context_length`), when the
    /// model reported it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    /// A failed attempt whose durable job will run again: the record reads
    /// "failed" with the attempt's error until the retry starts.
    #[serde(default)]
    pub retry_pending: bool,
    /// The take this one continues: the last of its request's
    /// `previous_take_ids` (Fish Audio Drama 3 take editing).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_take_id: Option<String>,
    /// The voices a take used, in its request's order: each reference's
    /// speaker, and its saved voice when it was one (an inline clip is not
    /// kept). Empty when every speaker spoke in a seeded voice; absent on
    /// records that keep none (other models, takes made before take
    /// editing).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub references: Option<Vec<SpeechTakeReference>>,
    /// The take's seed, when its request gave one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The take kept its generated codes, so `previous_take_ids` can name
    /// it; never the codes themselves.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub editable: bool,
    /// The tenant that owns the record.
    #[serde(skip)]
    pub tenant_scope: String,
}

/// One voice of a take, as its record keeps it: the speaker, and the saved
/// voice that voiced it (none for an inline clip, whose audio is not kept).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechTakeReference {
    pub speaker: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saved_voice_id: Option<String>,
}

/// What a new take keeps of its request (Fish Audio Drama 3 take editing):
/// its voices, its seed and the take it continues. Default (nothing) for
/// every other model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeechTakeInputs {
    pub references: Option<Vec<SpeechTakeReference>>,
    pub seed: Option<u64>,
    pub parent_take_id: Option<String>,
}

/// A record as a request that continues it reads it.
#[derive(Debug, Clone)]
pub struct StoredSpeechTake {
    pub model_id: Option<String>,
    pub processing_status: SpeechHistoryProcessingStatus,
    /// The kept codes (`SpeechTakeCodes` JSON), when the take kept them.
    pub generated_codes_json: Option<String>,
}

#[derive(Debug, Clone)]
pub struct StoredSpeechAudio {
    pub audio_bytes: Vec<u8>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
}

#[derive(Debug, Clone)]
pub struct NewSpeechHistoryRecord {
    pub route_kind: SpeechRouteKind,
    pub processing_status: SpeechHistoryProcessingStatus,
    pub processing_error: Option<String>,
    pub model_id: Option<String>,
    pub speaker: Option<String>,
    pub language: Option<String>,
    pub saved_voice_id: Option<String>,
    pub speed: Option<f64>,
    pub input_text: String,
    pub voice_description: Option<String>,
    pub reference_text: Option<String>,
    pub generation_time_ms: f64,
    pub audio_duration_secs: Option<f64>,
    pub rtf: Option<f64>,
    pub tokens_generated: Option<usize>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub audio_bytes: Vec<u8>,
    pub stop_reason: Option<String>,
    pub take: SpeechTakeInputs,
}

#[derive(Debug, Clone)]
pub struct CompleteSpeechHistoryRecord {
    pub model_id: Option<String>,
    pub speaker: Option<String>,
    pub language: Option<String>,
    pub saved_voice_id: Option<String>,
    pub speed: Option<f64>,
    pub input_text: String,
    pub voice_description: Option<String>,
    pub reference_text: Option<String>,
    pub generation_time_ms: f64,
    pub audio_duration_secs: Option<f64>,
    pub rtf: Option<f64>,
    pub tokens_generated: Option<usize>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub audio_bytes: Vec<u8>,
    /// Attempt-owned output already persisted before the route projection is made ready.
    pub preexisting_audio_storage_path: Option<String>,
    pub stop_reason: Option<String>,
    /// The codes a finished take keeps (`SpeechTakeCodes` JSON); none for
    /// any other model.
    pub generated_codes_json: Option<String>,
}

impl CompleteSpeechHistoryRecord {
    /// Point the record at audio already published under `storage_path`,
    /// dropping the in-memory copy: a completion carries one audio source.
    pub fn adopt_published_audio(&mut self, storage_path: String) {
        self.preexisting_audio_storage_path = Some(storage_path);
        self.audio_bytes = Vec::new();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SpeechAudioReference {
    LegacyPath(String),
    Opaque {
        id: ArtifactId,
        tenant: ArtifactTenant,
    },
}

#[derive(Debug, Clone)]
struct SpeechAudioLocation {
    reference: SpeechAudioReference,
    audio_mime_type: String,
    audio_filename: Option<String>,
    /// The record owner's scope, which its legacy media object is stored
    /// under.
    tenant_scope: String,
}

#[derive(Debug, Clone)]
struct SpeechAudioRow {
    raw_storage_path: String,
    reference: Option<SpeechAudioReference>,
    audio_mime_type: String,
    audio_filename: Option<String>,
    tenant_scope: String,
}

#[derive(Clone)]
pub struct SpeechHistoryStore {
    db: StoreDatabase,
    media_storage: Arc<dyn MediaStorageProvider>,
    artifact_store: Arc<ArtifactStore>,
    /// The node whose tasks stream the records this store creates.
    node: NodeIdentity,
}

impl SpeechHistoryStore {
    #[cfg(test)]
    pub fn initialize() -> anyhow::Result<Self> {
        use crate::{
            batch_runtime::store::BatchRuntimeStore, persistence::LocalMediaStorageProvider,
            storage_layout,
        };

        let db_path = storage_layout::resolve_db_path();
        let media_root = storage_layout::resolve_media_root();

        storage_layout::ensure_storage_dirs(&db_path, &media_root)
            .context("Failed to prepare speech history storage layout")?;

        let db = StoreDatabase::new(db_path);
        let media_storage =
            Arc::new(LocalMediaStorageProvider::new(media_root)) as Arc<dyn MediaStorageProvider>;
        let artifact_store = Arc::new(ArtifactStore::new(
            Arc::new(BatchRuntimeStore::initialize_with_database(db.clone())),
            media_storage.clone(),
            Default::default(),
        )?);
        Ok(Self {
            db,
            media_storage,
            artifact_store,
            node: NodeIdentity::local(),
        })
    }

    pub fn initialize_with_storage(
        db: StoreDatabase,
        media_storage: Arc<dyn MediaStorageProvider>,
        artifact_store: Arc<ArtifactStore>,
    ) -> Self {
        Self {
            db,
            media_storage,
            artifact_store,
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
        route_kind: SpeechRouteKind,
        limit: usize,
        cursor: Option<SpeechHistoryRecordListCursor>,
    ) -> anyhow::Result<(
        Vec<SpeechHistoryRecordSummary>,
        Option<SpeechHistoryRecordListCursor>,
    )> {
        let page = self
            .list_records_filtered(
                route_kind,
                limit,
                cursor,
                &SpeechHistoryListFilter::default(),
                &RecordScope::All,
            )
            .await?;
        Ok((page.records, page.next_cursor))
    }

    /// One page of `scope`'s records of `route_kind` matching `filter`,
    /// newest first, with the total of `scope`'s that match.
    pub async fn list_records_filtered(
        &self,
        route_kind: SpeechRouteKind,
        limit: usize,
        cursor: Option<SpeechHistoryRecordListCursor>,
        filter: &SpeechHistoryListFilter,
        scope: &RecordScope,
    ) -> anyhow::Result<SpeechHistoryPage> {
        let db = self.db.connection().await?;
        let page_limit = limit.clamp(1, 500);
        let fetch_limit = i64::try_from(page_limit + 1).unwrap_or(501);
        let mut filter_values = speech_history_filter_values(route_kind, filter);

        let mut values = filter_values.clone();
        values.push(
            cursor
                .as_ref()
                .map(|cursor| i64::try_from(cursor.created_at).unwrap_or(i64::MAX))
                .into(),
        );
        values.push(cursor.map(|cursor| cursor.id).into());
        values.push(fetch_limit.into());
        // The scope binds after every other value, so their numbers stand.
        let page_in_scope = scope.and_condition("tenant_scope", &mut values);
        let count_in_scope = scope.and_condition("tenant_scope", &mut filter_values);
        let rows = db
            .query_all_raw(raw::statement(
                db,
                format!("{SPEECH_HISTORY_PAGE_SQL}{page_in_scope}{SPEECH_HISTORY_PAGE_ORDER_SQL}"),
                values,
            )?)
            .await
            .context("Failed to list speech history records")?;

        let mut records = rows
            .iter()
            .map(map_speech_history_summary)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let next_cursor = if records.len() > page_limit {
            records.truncate(page_limit);
            records.last().map(|record| SpeechHistoryRecordListCursor {
                created_at: record.created_at,
                id: record.id.clone(),
            })
        } else {
            None
        };

        let total = db
            .query_one_raw(raw::statement(
                db,
                format!("{SPEECH_HISTORY_COUNT_SQL}{count_in_scope}"),
                filter_values,
            )?)
            .await
            .context("Failed to count speech history records")?
            .map(|row| row.try_get_by_index::<i64>(0))
            .transpose()?
            .map(|count| usize::try_from(count).unwrap_or(0))
            .unwrap_or(0);

        Ok(SpeechHistoryPage {
            records,
            next_cursor,
            total,
        })
    }

    /// The record `record_id` of `route_kind`, if it is in `scope`.
    pub async fn get_record(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        let db = self.db.connection().await?;
        fetch_record_without_audio(db, route_kind, &record_id, scope).await
    }

    /// The record `record_id` of `route_kind` as a take a request continues:
    /// its model, its status and its kept codes, if it is in `scope`.
    pub async fn get_take(
        &self,
        route_kind: SpeechRouteKind,
        record_id: &str,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<StoredSpeechTake>> {
        let db = self.db.connection().await?;
        let mut values: Vec<Value> = vec![route_kind.as_db_value().into(), record_id.into()];
        let owned = scope.and_condition("tenant_scope", &mut values);
        let row = db
            .query_one_raw(raw::statement(
                db,
                format!(
                    "SELECT model_id, processing_status, generated_codes_json \
                     FROM speech_history_records WHERE route_kind = ?1 AND id = ?2{owned}"
                ),
                values,
            )?)
            .await
            .context("Failed to load speech take")?;
        row.map(|row| {
            let status: String = row.try_get_by_index(1)?;
            Ok(StoredSpeechTake {
                model_id: row.try_get_by_index(0)?,
                processing_status: SpeechHistoryProcessingStatus::from_db_value(&status)
                    .unwrap_or_default(),
                generated_codes_json: row.try_get_by_index(2)?,
            })
        })
        .transpose()
    }

    /// The audio of record `record_id`, if the record is in `scope`.
    pub async fn get_audio(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<StoredSpeechAudio>> {
        let db = self.db.connection().await?;
        let Some(location) = fetch_audio_location(db, route_kind, &record_id, scope).await? else {
            return Ok(None);
        };
        let audio_bytes = match &location.reference {
            SpeechAudioReference::LegacyPath(path) => {
                read_media_object(
                    &self.media_storage,
                    path,
                    tenant_media_metadata(&location.tenant_scope),
                )
                .await
                .context("Failed to read speech history media")?
                .bytes
            }
            SpeechAudioReference::Opaque { id, tenant } => {
                let artifact = self
                    .artifact_store
                    .read(tenant, id)
                    .await
                    .context("Failed to read opaque speech history media")?;
                validate_speech_artifact_descriptor(
                    &artifact.descriptor,
                    &location.audio_mime_type,
                    location.audio_filename.as_deref(),
                )?;
                artifact.bytes
            }
        };

        Ok(Some(StoredSpeechAudio {
            audio_bytes,
            audio_mime_type: location.audio_mime_type,
            audio_filename: location.audio_filename,
        }))
    }

    /// The audio of record `record_id` as a stream, if the record is in
    /// `scope`.
    pub async fn get_audio_stream(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<StoredSpeechAudioStream>> {
        let db = self.db.connection().await?;
        let Some(location) = fetch_audio_location(db, route_kind, &record_id, scope).await? else {
            return Ok(None);
        };
        let audio = match &location.reference {
            SpeechAudioReference::LegacyPath(path) => crate::persistence::read_media_stream(
                &self.media_storage,
                path,
                tenant_media_metadata(&location.tenant_scope),
            )
            .await
            .context("Failed to read speech history media")?,
            SpeechAudioReference::Opaque { id, tenant } => {
                let artifact = self
                    .artifact_store
                    .read_stream(tenant, id)
                    .await
                    .context("Failed to stream opaque speech history media")?;
                validate_speech_artifact_descriptor(
                    &artifact.descriptor,
                    &location.audio_mime_type,
                    location.audio_filename.as_deref(),
                )?;
                izwi_hooks::StoredMediaStream {
                    reader: artifact.reader,
                    metadata: izwi_hooks::MediaObjectMetadata {
                        content_type: artifact.descriptor.content_type,
                        filename: artifact.descriptor.filename,
                        // Verification completes only after the provider reports EOF. Keep
                        // HTTP responses indeterminate-length so a terminal digest/length error
                        // cannot be mistaken for a successfully completed fixed-length body.
                        content_length: None,
                        sha256: Some(artifact.descriptor.sha256),
                        tenant_id: Some(tenant.as_str().to_string()),
                        attributes: HookMetadata::new(),
                    },
                }
            }
        };

        Ok(Some(StoredSpeechAudioStream {
            audio,
            audio_mime_type: location.audio_mime_type,
            audio_filename: location.audio_filename,
        }))
    }

    /// Stores `record` and its audio, as `owner`'s.
    pub async fn create_record(
        &self,
        record: NewSpeechHistoryRecord,
        owner: &TenantScope,
    ) -> anyhow::Result<SpeechHistoryRecord> {
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        let record_id = new_uuid();
        let route_kind = record.route_kind;
        let processing_status = record.processing_status;
        let processing_error = sanitize_optional_text(record.processing_error.as_deref(), 1_200);
        let model_id = sanitize_optional_text(record.model_id.as_deref(), 160);
        let speaker = sanitize_optional_text(record.speaker.as_deref(), 120);
        let language = sanitize_optional_text(record.language.as_deref(), 80);
        let saved_voice_id = sanitize_optional_text(record.saved_voice_id.as_deref(), 160);
        let speed = record
            .speed
            .filter(|value| value.is_finite() && *value > 0.0);
        let input_text = record.input_text.trim().to_string();
        let voice_description = sanitize_optional_text(record.voice_description.as_deref(), 2_000);
        let reference_text = sanitize_optional_text(record.reference_text.as_deref(), 2_000);
        let generation_time_ms = if record.generation_time_ms.is_finite() {
            record.generation_time_ms.max(0.0)
        } else {
            0.0
        };
        let audio_duration_secs = record
            .audio_duration_secs
            .filter(|value| value.is_finite() && *value >= 0.0);
        let rtf = record
            .rtf
            .filter(|value| value.is_finite() && *value >= 0.0);
        let tokens_generated = record
            .tokens_generated
            .filter(|value| *value > 0)
            .and_then(|value| i64::try_from(value).ok());
        let audio_mime_type = sanitize_audio_mime_type(record.audio_mime_type.as_str());
        let audio_filename = sanitize_optional_text(record.audio_filename.as_deref(), 260);

        let has_audio_payload = !record.audio_bytes.is_empty();
        if !has_audio_payload && processing_status == SpeechHistoryProcessingStatus::Ready {
            return Err(anyhow!(
                "Audio payload cannot be empty for ready speech history records",
            ));
        }

        let audio_storage_path = if has_audio_payload {
            let mut metadata = tenant_media_metadata(owner.as_str());
            metadata.insert(
                "route_kind".to_string(),
                route_kind.as_db_value().to_string(),
            );
            Some(
                persist_audio_object(
                    &self.media_storage,
                    MediaNamespace::GeneratedSpeech,
                    &record_id,
                    audio_filename.as_deref(),
                    audio_mime_type.as_str(),
                    &record.audio_bytes,
                    metadata,
                )
                .await?,
            )
        } else {
            None
        };

        if let Err(err) =
            speech_history_records::Entity::insert(speech_history_records::ActiveModel {
                id: Set(record_id.clone()),
                created_at: Set(now),
                route_kind: Set(route_kind.as_db_value().to_string()),
                processing_status: Set(processing_status.as_db_value().to_string()),
                processing_error: Set(processing_error),
                runtime_stage_id: Set(None),
                runtime_attempt_token: Set(None),
                model_id: Set(model_id),
                speaker: Set(speaker),
                language: Set(language),
                saved_voice_id: Set(saved_voice_id),
                speed: Set(speed),
                input_text: Set(input_text),
                voice_description: Set(voice_description),
                reference_text: Set(reference_text),
                generation_time_ms: Set(generation_time_ms),
                audio_duration_secs: Set(audio_duration_secs),
                rtf: Set(rtf),
                tokens_generated: Set(tokens_generated),
                audio_mime_type: Set(audio_mime_type),
                audio_filename: Set(audio_filename),
                audio_storage_path: Set(audio_storage_path.clone().unwrap_or_default()),
                audio_media_asset_id: Set(None),
                audio_artifact_tenant: Set(None),
                stop_reason: Set(record.stop_reason.clone()),
                owner_node_id: Set(Some(self.node.id().to_string())),
                generated_codes_json: Set(None),
                references_json: Set(take_references_json(&record.take)?),
                seed: Set(record.take.seed.map(seed_to_db)),
                parent_take_id: Set(record.take.parent_take_id.clone()),
                tenant_scope: Set(owner.as_str().to_string()),
            })
            .exec(db)
            .await
        {
            if let Some(path) = audio_storage_path.as_deref() {
                let _ = delete_media_object(
                    &self.media_storage,
                    Some(path),
                    tenant_media_metadata(owner.as_str()),
                )
                .await;
            }
            return Err(err).context("Failed to insert speech history record");
        }

        fetch_record_without_audio(
            db,
            route_kind,
            &record_id,
            &RecordScope::Tenant(owner.clone()),
        )
        .await?
        .ok_or_else(|| anyhow!("Failed to fetch created speech history record"))
    }

    pub async fn bind_runtime_attempt(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        validate_runtime_projection_attempt(attempt)?;
        let db = self.db.connection().await?;
        let result = speech_history_records::Entity::update_many()
            .col_expr(
                speech_history_records::Column::RuntimeStageId,
                Expr::value(attempt.stage_id.clone()),
            )
            .col_expr(
                speech_history_records::Column::RuntimeAttemptToken,
                Expr::value(attempt.attempt_token.clone()),
            )
            .filter(speech_history_records::Column::RouteKind.eq(route_kind.as_db_value()))
            .filter(speech_history_records::Column::Id.eq(record_id.clone()))
            .filter(active_speech_attempt_condition(
                db.get_database_backend(),
                route_kind,
                attempt,
                now_unix_millis_i64(),
            ))
            .exec(db)
            .await
            .context("Failed to bind speech history record to runtime attempt")?;
        if result.rows_affected == 0 {
            return Ok(None);
        }
        fetch_record_without_audio(db, route_kind, &record_id, &RecordScope::All).await
    }

    /// Set the processing status of record `record_id`, if it is in `scope`.
    pub async fn update_processing_status(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        status: SpeechHistoryProcessingStatus,
        processing_error: Option<String>,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        self.update_processing_status_inner(
            route_kind,
            record_id,
            None,
            status,
            processing_error,
            scope,
        )
        .await
    }

    /// Fail persisted speech projections that cannot be resumed after startup.
    /// A pending/processing projection remains live only while a matching
    /// durable TTS job is still in a non-terminal state. A streamed record
    /// with no runtime job runs as a task of the node that created it, so on
    /// a shared database only that node fails it (P1V-1). Returns the number
    /// of records failed, or `None` when this node cannot tell its records
    /// from another node's.
    pub async fn reconcile_stale_processing_records(&self) -> anyhow::Result<Option<u64>> {
        let db = self.db.connection().await?;
        let Some(scope) = self.node.recovery_scope(db.get_database_backend()) else {
            return Ok(None);
        };
        self.reconcile_stale_processing_records_in(&scope)
            .await
            .map(Some)
    }

    async fn reconcile_stale_processing_records_in(
        &self,
        scope: &RecoveryScope,
    ) -> anyhow::Result<u64> {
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
                UPDATE speech_history_records
                SET
                    processing_status = 'failed',
                    processing_error = COALESCE(
                        NULLIF(processing_error, ''),
                        'Speech generation was interrupted before server restart'
                    ),
                    runtime_stage_id = NULL,
                    runtime_attempt_token = NULL
                WHERE processing_status IN ('pending', 'processing')
                  AND NOT EXISTS (
                      SELECT 1
                      FROM runtime_jobs j
                      WHERE j.job_kind = 'tts_speech'
                        AND j.route_record_kind = speech_history_records.route_kind
                        AND j.route_record_id = speech_history_records.id
                        AND j.status IN ('queued', 'running', 'retrying')
                  )
                  AND (
                      owner_node_id = ?1
                      {unowned}
                      OR EXISTS (
                          SELECT 1
                          FROM runtime_jobs j
                          WHERE j.job_kind = 'tts_speech'
                            AND j.route_record_kind = speech_history_records.route_kind
                            AND j.route_record_id = speech_history_records.id
                      )
                  )
                "#
                ),
                vec![scope.owner.clone().into()],
            )?)
            .await
            .context("Failed to reconcile stale speech history processing records")?;
        Ok(result.rows_affected())
    }

    pub async fn update_processing_status_for_attempt(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
        status: SpeechHistoryProcessingStatus,
        processing_error: Option<String>,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        validate_runtime_projection_attempt(attempt)?;
        self.update_processing_status_inner(
            route_kind,
            record_id,
            Some(attempt),
            status,
            processing_error,
            &RecordScope::All,
        )
        .await
    }

    pub async fn fail_record_for_attempt(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
        error: String,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        let error = sanitize_optional_text(Some(error.as_str()), 1_200)
            .unwrap_or_else(|| "Speech generation attempt failed".to_string());
        self.update_processing_status_for_attempt(
            route_kind,
            record_id,
            attempt,
            SpeechHistoryProcessingStatus::Failed,
            Some(error),
        )
        .await
    }

    async fn update_processing_status_inner(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        attempt: Option<&RuntimeProjectionAttempt>,
        status: SpeechHistoryProcessingStatus,
        processing_error: Option<String>,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        let db = self.db.connection().await?;
        let sanitized_error = sanitize_optional_text(processing_error.as_deref(), 1_200);
        let mut update = speech_history_records::Entity::update_many()
            .col_expr(
                speech_history_records::Column::ProcessingStatus,
                Expr::value(status.as_db_value()),
            )
            .col_expr(
                speech_history_records::Column::ProcessingError,
                Expr::value(sanitized_error),
            )
            .filter(speech_history_records::Column::RouteKind.eq(route_kind.as_db_value()))
            .filter(speech_history_records::Column::Id.eq(record_id.clone()));
        if let Some(attempt) = attempt {
            update = update
                .filter(speech_history_records::Column::RuntimeStageId.eq(attempt.stage_id.clone()))
                .filter(
                    speech_history_records::Column::RuntimeAttemptToken
                        .eq(attempt.attempt_token.clone()),
                )
                .filter(active_speech_attempt_condition(
                    db.get_database_backend(),
                    route_kind,
                    attempt,
                    now_unix_millis_i64(),
                ));
        }
        let result = in_scope(update, scope)
            .exec(db)
            .await
            .context("Failed to update speech history processing status")?;

        if result.rows_affected == 0 {
            return Ok(None);
        }

        fetch_record_without_audio(db, route_kind, &record_id, scope).await
    }

    /// Completes `owner`'s record `record_id`; audio it stores is
    /// `owner`'s.
    pub async fn complete_record(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        record: CompleteSpeechHistoryRecord,
        owner: &TenantScope,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        self.complete_record_inner(route_kind, record_id, None, record, owner)
            .await
    }

    pub async fn complete_record_for_attempt(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        attempt: &RuntimeProjectionAttempt,
        record: CompleteSpeechHistoryRecord,
        owner: &TenantScope,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        validate_runtime_projection_attempt(attempt)?;
        self.complete_record_inner(route_kind, record_id, Some(attempt), record, owner)
            .await
    }

    async fn complete_record_inner(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        attempt: Option<&RuntimeProjectionAttempt>,
        record: CompleteSpeechHistoryRecord,
        owner: &TenantScope,
    ) -> anyhow::Result<Option<SpeechHistoryRecord>> {
        let db = self.db.connection().await?;
        let model_id = sanitize_optional_text(record.model_id.as_deref(), 160);
        let speaker = sanitize_optional_text(record.speaker.as_deref(), 120);
        let language = sanitize_optional_text(record.language.as_deref(), 80);
        let saved_voice_id = sanitize_optional_text(record.saved_voice_id.as_deref(), 160);
        let speed = record
            .speed
            .filter(|value| value.is_finite() && *value > 0.0);
        let input_text = record.input_text.trim().to_string();
        let voice_description = sanitize_optional_text(record.voice_description.as_deref(), 2_000);
        let reference_text = sanitize_optional_text(record.reference_text.as_deref(), 2_000);
        let generation_time_ms = if record.generation_time_ms.is_finite() {
            record.generation_time_ms.max(0.0)
        } else {
            0.0
        };
        let audio_duration_secs = record
            .audio_duration_secs
            .filter(|value| value.is_finite() && *value >= 0.0);
        let rtf = record
            .rtf
            .filter(|value| value.is_finite() && *value >= 0.0);
        let tokens_generated = record
            .tokens_generated
            .filter(|value| *value > 0)
            .and_then(|value| i64::try_from(value).ok());
        let audio_mime_type = sanitize_audio_mime_type(record.audio_mime_type.as_str());
        let audio_filename = sanitize_optional_text(record.audio_filename.as_deref(), 260);
        let preexisting_audio_storage_path =
            sanitize_media_path(record.preexisting_audio_storage_path.as_deref());
        let source_count = usize::from(!record.audio_bytes.is_empty())
            + usize::from(preexisting_audio_storage_path.is_some());
        anyhow::ensure!(
            source_count == 1,
            "Speech history completion requires exactly one audio source"
        );

        let mut metadata = tenant_media_metadata(owner.as_str());
        metadata.insert(
            "route_kind".to_string(),
            route_kind.as_db_value().to_string(),
        );
        let previous_audio_storage_path =
            match fetch_audio_location(db, route_kind, &record_id, &RecordScope::All)
                .await?
                .map(|location| location.reference)
            {
                Some(SpeechAudioReference::LegacyPath(path)) => Some(path),
                Some(SpeechAudioReference::Opaque { .. }) => anyhow::bail!(
                    "Opaque speech history audio replacement requires atomic artifact settlement"
                ),
                None => None,
            };
        let owns_next_audio_object = preexisting_audio_storage_path.is_none();
        let next_audio_storage_path = match preexisting_audio_storage_path {
            Some(path) => path,
            None => {
                let storage_record_id = if attempt.is_some() {
                    format!("{record_id}-attempt-{}", new_uuid())
                } else {
                    record_id.clone()
                };
                self.media_storage
                    .put(
                        izwi_hooks::MediaWriteRequest {
                            namespace: MediaNamespace::GeneratedSpeech,
                            record_id: storage_record_id,
                            preferred_filename: audio_filename.clone(),
                            content_type: audio_mime_type.clone(),
                            metadata,
                        },
                        record.audio_bytes,
                    )
                    .await
                    .map_err(|err| anyhow!("Media storage write failed: {err}"))?
                    .key
                    .key
            }
        };

        let mut update = speech_history_records::Entity::update_many()
            .col_expr(
                speech_history_records::Column::ProcessingStatus,
                Expr::value(SpeechHistoryProcessingStatus::Ready.as_db_value()),
            )
            .col_expr(
                speech_history_records::Column::ProcessingError,
                Expr::value(Option::<String>::None),
            )
            .col_expr(
                speech_history_records::Column::ModelId,
                Expr::value(model_id),
            )
            .col_expr(
                speech_history_records::Column::Speaker,
                Expr::value(speaker),
            )
            .col_expr(
                speech_history_records::Column::Language,
                Expr::value(language),
            )
            .col_expr(
                speech_history_records::Column::SavedVoiceId,
                Expr::value(saved_voice_id),
            )
            .col_expr(speech_history_records::Column::Speed, Expr::value(speed))
            .col_expr(
                speech_history_records::Column::InputText,
                Expr::value(input_text),
            )
            .col_expr(
                speech_history_records::Column::VoiceDescription,
                Expr::value(voice_description),
            )
            .col_expr(
                speech_history_records::Column::ReferenceText,
                Expr::value(reference_text),
            )
            .col_expr(
                speech_history_records::Column::GenerationTimeMs,
                Expr::value(generation_time_ms),
            )
            .col_expr(
                speech_history_records::Column::AudioDurationSecs,
                Expr::value(audio_duration_secs),
            )
            .col_expr(speech_history_records::Column::Rtf, Expr::value(rtf))
            .col_expr(
                speech_history_records::Column::TokensGenerated,
                Expr::value(tokens_generated),
            )
            .col_expr(
                speech_history_records::Column::StopReason,
                Expr::value(record.stop_reason.clone()),
            )
            .col_expr(
                speech_history_records::Column::AudioMimeType,
                Expr::value(audio_mime_type),
            )
            .col_expr(
                speech_history_records::Column::AudioFilename,
                Expr::value(audio_filename),
            )
            .col_expr(
                speech_history_records::Column::AudioStoragePath,
                Expr::value(next_audio_storage_path.clone()),
            )
            .col_expr(
                speech_history_records::Column::AudioMediaAssetId,
                Expr::value(Option::<String>::None),
            )
            .col_expr(
                speech_history_records::Column::AudioArtifactTenant,
                Expr::value(Option::<String>::None),
            )
            .filter(speech_history_records::Column::RouteKind.eq(route_kind.as_db_value()))
            .filter(speech_history_records::Column::Id.eq(record_id.clone()));
        if let Some(codes) = record.generated_codes_json {
            update = update.col_expr(
                speech_history_records::Column::GeneratedCodesJson,
                Expr::value(Some(codes)),
            );
        }
        if let Some(attempt) = attempt {
            update = update
                .filter(speech_history_records::Column::RuntimeStageId.eq(attempt.stage_id.clone()))
                .filter(
                    speech_history_records::Column::RuntimeAttemptToken
                        .eq(attempt.attempt_token.clone()),
                )
                .filter(active_speech_attempt_condition(
                    db.get_database_backend(),
                    route_kind,
                    attempt,
                    now_unix_millis_i64(),
                ));
        }
        let result = match update.exec(db).await {
            Ok(result) => result,
            Err(err) => {
                if owns_next_audio_object {
                    let _ = delete_media_object(
                        &self.media_storage,
                        Some(next_audio_storage_path.as_str()),
                        tenant_media_metadata(owner.as_str()),
                    )
                    .await;
                }
                return Err(err).context("Failed to complete speech history record");
            }
        };

        if result.rows_affected == 0 {
            if owns_next_audio_object {
                let _ = delete_media_object(
                    &self.media_storage,
                    Some(next_audio_storage_path.as_str()),
                    tenant_media_metadata(owner.as_str()),
                )
                .await;
            }
            return Ok(None);
        }

        if let Some(previous_path) = previous_audio_storage_path
            .filter(|previous_path| previous_path != &next_audio_storage_path)
        {
            let _ = delete_media_object(
                &self.media_storage,
                Some(previous_path.as_str()),
                tenant_media_metadata(owner.as_str()),
            )
            .await;
        }

        fetch_record_without_audio(db, route_kind, &record_id, &RecordScope::All).await
    }

    /// Delete record `record_id` and its audio. `false` when no record of
    /// `route_kind` in `scope` has that id.
    pub async fn delete_record(
        &self,
        route_kind: SpeechRouteKind,
        record_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<bool> {
        let db = self.db.connection().await?;
        let Some(audio_row) = fetch_audio_row(db, route_kind, &record_id, scope).await? else {
            return Ok(false);
        };
        let audio_storage_path = match audio_row.reference {
            Some(SpeechAudioReference::LegacyPath(path)) => Some(path),
            Some(SpeechAudioReference::Opaque { id, tenant }) => {
                return self
                    .artifact_store
                    .delete_speech_history_audio(route_kind.as_db_value(), &record_id, &tenant, &id)
                    .await
                    .context("Failed to atomically delete opaque speech history audio");
            }
            None => None,
        };
        let delete = speech_history_records::Entity::delete_many()
            .filter(speech_history_records::Column::RouteKind.eq(route_kind.as_db_value()))
            .filter(speech_history_records::Column::Id.eq(record_id))
            .filter(speech_history_records::Column::AudioStoragePath.eq(audio_row.raw_storage_path))
            .filter(speech_history_records::Column::AudioMediaAssetId.is_null())
            .filter(speech_history_records::Column::AudioArtifactTenant.is_null());
        let result = in_scope(delete, scope)
            .exec(db)
            .await
            .context("Failed to delete speech history record")?;

        if result.rows_affected > 0 {
            delete_media_object(
                &self.media_storage,
                audio_storage_path.as_deref(),
                tenant_media_metadata(&audio_row.tenant_scope),
            )
            .await?;
        }

        Ok(result.rows_affected > 0)
    }
}

/// `query` kept to the records in `scope`.
fn in_scope<Q: QueryFilter>(query: Q, scope: &RecordScope) -> Q {
    match scope.tenant() {
        Some(tenant) => {
            query.filter(speech_history_records::Column::TenantScope.eq(tenant.as_str()))
        }
        None => query,
    }
}

/// Bind values ?1-?5 for SPEECH_HISTORY_FILTER: route kind, search
/// pattern, voice kind, ",status,…," list and created-after time (NULL =
/// no filter).
fn speech_history_filter_values(
    route_kind: SpeechRouteKind,
    filter: &SpeechHistoryListFilter,
) -> Vec<sea_orm::Value> {
    let search = filter
        .search
        .as_deref()
        .map(str::trim)
        .filter(|search| !search.is_empty())
        .map(raw::like_contains_pattern);
    let voice_kind = filter.voice_kind.map(|kind| match kind {
        SpeechHistoryVoiceKind::BuiltIn => "built_in",
        SpeechHistoryVoiceKind::Saved => "saved",
    });
    let statuses = (!filter.statuses.is_empty()).then(|| {
        let joined = filter
            .statuses
            .iter()
            .map(|status| status.as_db_value())
            .collect::<Vec<_>>()
            .join(",");
        format!(",{joined},")
    });
    vec![
        route_kind.as_db_value().into(),
        search.into(),
        voice_kind.map(str::to_string).into(),
        statuses.into(),
        filter
            .created_after
            .map(|created_after| i64::try_from(created_after).unwrap_or(i64::MAX))
            .into(),
    ]
}

macro_rules! speech_history_filter {
    () => {
        r#"
    WHERE route_kind = ?1
        AND (
            ?2 IS NULL
            OR input_text LIKE ?2 ESCAPE '\'
            OR LOWER(REPLACE(speaker, '_', ' ')) LIKE LOWER(?2) ESCAPE '\'
            OR EXISTS (
                SELECT 1 FROM saved_voices v
                WHERE v.id = speech_history_records.saved_voice_id
                  AND (v.tenant_scope = speech_history_records.tenant_scope OR v.shared <> 0)
                  AND LOWER(v.name) LIKE LOWER(?2) ESCAPE '\'
            )
        )
        AND (
            ?3 IS NULL
            OR (?3 = 'saved' AND (saved_voice_id IS NOT NULL OR voice_description IS NOT NULL))
            OR (?3 = 'built_in' AND saved_voice_id IS NULL AND speaker IS NOT NULL)
        )
        AND (?4 IS NULL OR instr(?4, ',' || processing_status || ',') > 0)
        AND (?5 IS NULL OR created_at >= ?5)
        "#
    };
}

/// ?1-?5 filter (see speech_history_filter_values), ?6/?7 cursor (or NULL);
/// then the caller's scope condition, then [`SPEECH_HISTORY_PAGE_ORDER_SQL`].
const SPEECH_HISTORY_PAGE_SQL: &str = concat!(
    r#"
    SELECT
        id,
        created_at,
        route_kind,
        processing_status,
        processing_error,
        model_id,
        speaker,
        language,
        saved_voice_id,
        speed,
        input_text,
        generation_time_ms,
        audio_duration_secs,
        rtf,
        tokens_generated,
        audio_mime_type,
        audio_filename,
        stop_reason
    FROM speech_history_records"#,
    speech_history_filter!(),
    r#"
        AND (?6 IS NULL OR created_at < ?6 OR (created_at = ?6 AND id < ?7))"#
);

/// Limit ?8.
const SPEECH_HISTORY_PAGE_ORDER_SQL: &str = r#"
    ORDER BY created_at DESC, id DESC
    LIMIT ?8
"#;

/// Filter ?1-?5; then the caller's scope condition.
const SPEECH_HISTORY_COUNT_SQL: &str = concat!(
    "SELECT COUNT(1) FROM speech_history_records",
    speech_history_filter!()
);

const SPEECH_HISTORY_RECORD_COLUMNS: &str = r#"
    id,
    created_at,
    route_kind,
    processing_status,
    processing_error,
    model_id,
    speaker,
    language,
    saved_voice_id,
    speed,
    input_text,
    voice_description,
    reference_text,
    generation_time_ms,
    audio_duration_secs,
    rtf,
    tokens_generated,
    audio_mime_type,
    audio_filename,
    stop_reason,
    (processing_status = 'failed' AND EXISTS (
        SELECT 1
        FROM runtime_jobs j
        WHERE j.job_kind = 'tts_speech'
          AND j.route_record_kind = speech_history_records.route_kind
          AND j.route_record_id = speech_history_records.id
          AND j.status IN ('queued', 'running', 'retrying')
    )) AS retry_pending,
    parent_take_id,
    references_json,
    seed,
    (generated_codes_json IS NOT NULL) AS editable,
    tenant_scope
"#;

async fn fetch_record_without_audio(
    db: &sea_orm::DatabaseConnection,
    route_kind: SpeechRouteKind,
    record_id: &str,
    scope: &RecordScope,
) -> anyhow::Result<Option<SpeechHistoryRecord>> {
    let mut values: Vec<Value> = vec![route_kind.as_db_value().into(), record_id.into()];
    let owned = scope.and_condition("tenant_scope", &mut values);
    let row = db
        .query_one_raw(raw::statement(
            db,
            format!(
                "SELECT {SPEECH_HISTORY_RECORD_COLUMNS} FROM speech_history_records \
                 WHERE route_kind = ?1 AND id = ?2{owned}"
            ),
            values,
        )?)
        .await
        .context("Failed to load speech history record")?;
    row.as_ref().map(map_speech_history_record).transpose()
}

async fn fetch_audio_location(
    db: &sea_orm::DatabaseConnection,
    route_kind: SpeechRouteKind,
    record_id: &str,
    scope: &RecordScope,
) -> anyhow::Result<Option<SpeechAudioLocation>> {
    let row = fetch_audio_row(db, route_kind, record_id, scope).await?;
    Ok(row.and_then(|row| {
        row.reference.map(|reference| SpeechAudioLocation {
            reference,
            audio_mime_type: row.audio_mime_type,
            audio_filename: row.audio_filename,
            tenant_scope: row.tenant_scope,
        })
    }))
}

async fn fetch_audio_row(
    db: &sea_orm::DatabaseConnection,
    route_kind: SpeechRouteKind,
    record_id: &str,
    scope: &RecordScope,
) -> anyhow::Result<Option<SpeechAudioRow>> {
    let mut values: Vec<Value> = vec![route_kind.as_db_value().into(), record_id.into()];
    let owned = scope.and_condition("tenant_scope", &mut values);
    let row = db
        .query_one_raw(raw::statement(
            db,
            format!(
                r#"
            SELECT audio_storage_path, audio_media_asset_id, audio_artifact_tenant,
                   audio_mime_type, audio_filename, tenant_scope
            FROM speech_history_records
            WHERE route_kind = ?1 AND id = ?2{owned}
            "#
            ),
            values,
        )?)
        .await
        .context("Failed to load speech history media reference")?;
    let Some(row) = row else {
        return Ok(None);
    };
    let raw_storage_path = row.try_get_by_index::<String>(0)?;
    let legacy = sanitize_media_path(Some(raw_storage_path.as_str()));
    let media_asset_id: Option<String> = row.try_get_by_index(1)?;
    let artifact_tenant: Option<String> = row.try_get_by_index(2)?;
    let opaque = match (media_asset_id, artifact_tenant) {
        (None, None) => None,
        (Some(id), Some(tenant)) => Some(SpeechAudioReference::Opaque {
            id: ArtifactId::parse(id)?,
            tenant: ArtifactTenant::parse(tenant)?,
        }),
        _ => anyhow::bail!("Speech history opaque audio reference is incomplete"),
    };
    let reference = match (legacy, opaque) {
        (Some(_), Some(_)) => anyhow::bail!("Speech history audio reference is ambiguous"),
        (Some(path), None) => Some(SpeechAudioReference::LegacyPath(path)),
        (None, Some(reference)) => Some(reference),
        (None, None) => None,
    };
    let audio_mime_type: String = row.try_get_by_index(3)?;
    let audio_filename: Option<String> = row.try_get_by_index(4)?;
    let tenant_scope: String = row.try_get_by_index(5)?;
    Ok(Some(SpeechAudioRow {
        raw_storage_path,
        reference,
        audio_mime_type,
        audio_filename,
        tenant_scope,
    }))
}

fn validate_speech_artifact_descriptor(
    descriptor: &crate::artifact_store::ArtifactDescriptor,
    audio_mime_type: &str,
    audio_filename: Option<&str>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        descriptor.content_type == audio_mime_type
            && descriptor.filename.as_deref() == audio_filename
            && descriptor.retention == ArtifactRetention::Durable,
        "Opaque speech history audio metadata mismatch"
    );
    Ok(())
}

fn map_speech_history_summary(row: &QueryResult) -> anyhow::Result<SpeechHistoryRecordSummary> {
    let input_text: String = row.try_get_by_index(10)?;
    let route_raw: String = row.try_get_by_index(2)?;
    let route_kind =
        SpeechRouteKind::from_db_value(route_raw.as_str()).unwrap_or(SpeechRouteKind::TextToSpeech);
    let processing_status_raw: String = row.try_get_by_index(3)?;

    Ok(SpeechHistoryRecordSummary {
        id: row.try_get_by_index(0)?,
        created_at: i64_to_u64(row.try_get_by_index(1)?),
        route_kind,
        processing_status: SpeechHistoryProcessingStatus::from_db_value(
            processing_status_raw.as_str(),
        )
        .unwrap_or_default(),
        processing_error: row.try_get_by_index(4)?,
        model_id: row.try_get_by_index(5)?,
        speaker: row.try_get_by_index(6)?,
        language: row.try_get_by_index(7)?,
        saved_voice_id: row.try_get_by_index(8)?,
        speed: row.try_get_by_index(9)?,
        input_preview: input_preview(input_text.as_str()),
        input_chars: input_text.chars().count(),
        generation_time_ms: row.try_get_by_index(11)?,
        audio_duration_secs: row.try_get_by_index(12)?,
        rtf: row.try_get_by_index(13)?,
        tokens_generated: row
            .try_get_by_index::<Option<i64>>(14)?
            .and_then(i64_to_usize),
        audio_mime_type: row.try_get_by_index(15)?,
        audio_filename: row.try_get_by_index(16)?,
        stop_reason: row.try_get_by_index(17)?,
    })
}

fn map_speech_history_record(row: &QueryResult) -> anyhow::Result<SpeechHistoryRecord> {
    let route_raw: String = row.try_get_by_index(2)?;
    let route_kind =
        SpeechRouteKind::from_db_value(route_raw.as_str()).unwrap_or(SpeechRouteKind::TextToSpeech);
    let processing_status_raw: String = row.try_get_by_index(3)?;

    Ok(SpeechHistoryRecord {
        id: row.try_get_by_index(0)?,
        created_at: i64_to_u64(row.try_get_by_index(1)?),
        route_kind,
        processing_status: SpeechHistoryProcessingStatus::from_db_value(
            processing_status_raw.as_str(),
        )
        .unwrap_or_default(),
        processing_error: row.try_get_by_index(4)?,
        model_id: row.try_get_by_index(5)?,
        speaker: row.try_get_by_index(6)?,
        language: row.try_get_by_index(7)?,
        saved_voice_id: row.try_get_by_index(8)?,
        speed: row.try_get_by_index(9)?,
        input_text: row.try_get_by_index(10)?,
        voice_description: row.try_get_by_index(11)?,
        reference_text: row.try_get_by_index(12)?,
        generation_time_ms: row.try_get_by_index(13)?,
        audio_duration_secs: row.try_get_by_index(14)?,
        rtf: row.try_get_by_index(15)?,
        tokens_generated: row
            .try_get_by_index::<Option<i64>>(16)?
            .and_then(i64_to_usize),
        audio_mime_type: row.try_get_by_index(17)?,
        audio_filename: row.try_get_by_index(18)?,
        stop_reason: row.try_get_by_index(19)?,
        retry_pending: row.try_get_by_index::<Option<bool>>(20)?.unwrap_or(false),
        parent_take_id: row.try_get_by_index(21)?,
        references: row
            .try_get_by_index::<Option<String>>(22)?
            .map(|json| serde_json::from_str(&json))
            .transpose()
            .context("Invalid speech take references")?,
        seed: row.try_get_by_index::<Option<i64>>(23)?.map(seed_from_db),
        editable: row.try_get_by_index::<Option<bool>>(24)?.unwrap_or(false),
        tenant_scope: row.try_get_by_index(25)?,
    })
}

/// A seed's 64 bits as the signed integer column holds them.
pub(crate) fn seed_to_db(seed: u64) -> i64 {
    i64::from_ne_bytes(seed.to_ne_bytes())
}

fn seed_from_db(seed: i64) -> u64 {
    u64::from_ne_bytes(seed.to_ne_bytes())
}

/// A take's voices as `references_json` holds them.
pub(crate) fn take_references_json(take: &SpeechTakeInputs) -> anyhow::Result<Option<String>> {
    take.references
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("Failed to encode speech take references")
}

fn input_preview(content: &str) -> String {
    let normalized = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return "No text input".to_string();
    }
    truncate_string(&normalized, 180)
}

pub(crate) fn sanitize_optional_text(raw: Option<&str>, max_chars: usize) -> Option<String> {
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

pub(crate) fn sanitize_audio_mime_type(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "audio/wav".to_string()
    } else {
        truncate_string(trimmed, 80)
    }
}

fn sanitize_media_path(raw: Option<&str>) -> Option<String> {
    let value = raw.unwrap_or("").trim();
    if value.is_empty() {
        None
    } else {
        Some(value.to_string())
    }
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

fn active_speech_attempt_condition(
    backend: DbBackend,
    route_kind: SpeechRouteKind,
    attempt: &RuntimeProjectionAttempt,
    now: i64,
) -> Expr {
    let (stage_placeholder, token_placeholder, now_placeholder, route_placeholder) = match backend {
        DbBackend::Postgres => ("$1", "$2", "$3", "$4"),
        _ => ("?", "?", "?", "?"),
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
              AND j.route_record_id = speech_history_records.id
              AND j.route_record_kind = {route_placeholder}
        )
        "#
        ),
        [
            Expr::value(attempt.stage_id.clone()),
            Expr::value(attempt.attempt_token.clone()),
            Expr::value(now),
            Expr::value(route_kind.as_db_value()),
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

fn i64_to_usize(value: i64) -> Option<usize> {
    if value.is_negative() {
        None
    } else {
        usize::try_from(value).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact_store::{ArtifactStoreError, ArtifactWrite};
    use crate::batch_runtime::{
        store::{BatchRuntimeStore, NewJobStage, NewRuntimeJob},
        types::{RuntimeJobKind, RuntimeJobStatus, RuntimeStageStatus},
    };
    use crate::test_support::env_lock;

    fn setup_store() -> (tempfile::TempDir, SpeechHistoryStore) {
        let temp_dir = tempfile::tempdir().expect("temp dir");
        let db_path = temp_dir.path().join("speech-history.sqlite3");
        let media_dir = temp_dir.path().join("media");
        std::env::set_var("IZWI_DB_PATH", &db_path);
        std::env::set_var("IZWI_MEDIA_DIR", &media_dir);
        let store = SpeechHistoryStore::initialize().expect("store");
        (temp_dir, store)
    }

    #[tokio::test]
    async fn reserved_spool_accounts_once_and_requires_exact_pcm_length() {
        let budget = crate::speech_resource_budget::ByteBudget::new(48);
        let reservation = budget.reserve_wait(48).await.unwrap();
        let mut spool =
            SpeechWavSpool::with_reservation(44_100, 100, Some(4), reservation).unwrap();
        // No free credits remain: append succeeds only if it doesn't reserve twice.
        assert!(budget.reserve(1).is_err());
        spool.append_pcm(&[0, 1, 2, 3]).await.unwrap();
        assert!(spool.append_pcm(&[4, 5]).await.is_err());
        let file = spool.finish_file().await.unwrap();
        assert_eq!(file.len(), 48);
        drop(file);
        assert!(budget.reserve(48).is_ok());
        let reservation = budget.reserve_wait(48).await.unwrap();
        let mut short =
            SpeechWavSpool::with_reservation(44_100, 100, Some(4), reservation).unwrap();
        short.append_pcm(&[0, 1]).await.unwrap();
        assert!(short.finish_file().await.is_err());
        assert!(budget.reserve(48).is_ok());
    }

    #[tokio::test]
    async fn file_spool_finalization_keeps_disk_owner_and_pcm_metadata() {
        let mut spool = SpeechWavSpool::new(44_100, 8).unwrap();
        spool.append_pcm(&[0, 1, 2, 3, 4, 5, 6, 7]).await.unwrap();
        let artifact = spool.finish_file().await.unwrap();
        let path = artifact.path().to_path_buf();
        assert!(path.exists());
        assert_eq!(artifact.len(), 52);
        assert_eq!(artifact.sample_count(), 4);
        assert_eq!(artifact.sample_rate(), 44_100);
        let wav = tokio::fs::read(&path).await.unwrap();
        assert_eq!(&wav[44..], &[0, 1, 2, 3, 4, 5, 6, 7]);
        drop(artifact);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn file_spool_finalizes_above_legacy_upload_budget_without_materializing_bytes() {
        // A sparse fixture verifies >256MiB finalization without allocating or writing
        // hundreds of MiB. Production append_pcm reserves every actual disk byte.
        let mut spool = SpeechWavSpool::new(44_100, 300 * 1024 * 1024).unwrap();
        spool.pcm_bytes = 270 * 1024 * 1024;
        spool
            .file
            .set_len((spool.pcm_bytes + 44) as u64)
            .await
            .unwrap();
        let artifact = spool.finish_file().await.unwrap();
        assert_eq!(artifact.len(), 270 * 1024 * 1024 + 44);
        assert_eq!(
            artifact
                .open()
                .await
                .unwrap()
                .metadata()
                .await
                .unwrap()
                .len(),
            artifact.len()
        );
    }

    #[tokio::test]
    async fn stream_spool_persists_the_exact_emitted_pcm16_and_removes_tempfile() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let pending = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .unwrap();
        let emitted: Vec<u8> = [i16::MIN, -1, 0, 1, i16::MAX]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let mut spool = SpeechWavSpool::new(44_100, emitted.len()).unwrap();
        let path = spool.temporary.path().to_path_buf();
        spool.append_pcm(&emitted[..4]).await.unwrap();
        spool.append_pcm(&emitted[4..]).await.unwrap();
        assert!(store
            .get_audio(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All
            )
            .await
            .unwrap()
            .is_none());
        let wav = spool.finish().await.unwrap();
        assert!(!path.exists());
        assert_eq!(&wav[44..], emitted.as_slice());
        let reader = hound::WavReader::new(std::io::Cursor::new(&wav)).unwrap();
        assert_eq!(reader.spec().sample_rate, 44_100);
        assert_eq!(reader.spec().bits_per_sample, 16);
        store
            .complete_record(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                completed_record(wav.bytes),
                &TenantScope::anonymous(),
            )
            .await
            .unwrap()
            .unwrap();
        let audio = store
            .get_audio(SpeechRouteKind::TextToSpeech, pending.id, &RecordScope::All)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&audio.audio_bytes[44..], emitted.as_slice());
        clear_env();
    }

    #[tokio::test]
    async fn stream_spool_drop_and_limit_failure_clean_partial_audio() {
        let mut spool = SpeechWavSpool::new(24_000, 4).unwrap();
        let path = spool.temporary.path().to_path_buf();
        spool.append_pcm(&[1, 2, 3, 4]).await.unwrap();
        assert!(spool.append_pcm(&[5, 6]).await.is_err());
        assert_eq!(spool.pcm_bytes, 4);
        assert!(spool.append_pcm(&[5]).await.is_err());
        drop(spool);
        assert!(!path.exists());
        assert!(SpeechWavSpool::new(24_000, 4)
            .unwrap()
            .finish()
            .await
            .is_err());
    }

    #[tokio::test]
    async fn cancelling_spool_task_removes_partial_file() {
        let (send_path, receive_path) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            let mut spool = SpeechWavSpool::new(24_000, 4).unwrap();
            spool.append_pcm(&[1, 2]).await.unwrap();
            send_path
                .send(spool.temporary.path().to_path_buf())
                .unwrap();
            std::future::pending::<()>().await;
            drop(spool);
        });
        let path = receive_path.await.unwrap();
        assert!(path.exists());
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(!path.exists());
    }

    fn clear_env() {
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
    }

    async fn db_delete_designed(store: &SpeechHistoryStore) {
        let db = store.db.connection().await.expect("connection");
        db.execute_unprepared(
            "DELETE FROM speech_history_records WHERE input_text = 'Designed line'",
        )
        .await
        .expect("delete designed");
    }

    #[tokio::test]
    async fn filters_and_counts_history_records() {
        let _guard = env_lock();
        let (_temp_dir, store) = setup_store();
        let records = [
            NewSpeechHistoryRecord {
                input_text: "The quick brown fox".to_string(),
                ..ready_record()
            },
            NewSpeechHistoryRecord {
                input_text: "Saved voice line".to_string(),
                speaker: None,
                saved_voice_id: Some("sv_one".to_string()),
                ..ready_record()
            },
            NewSpeechHistoryRecord {
                input_text: "A failed take".to_string(),
                processing_status: SpeechHistoryProcessingStatus::Failed,
                processing_error: Some("boom".to_string()),
                audio_bytes: Vec::new(),
                audio_filename: None,
                ..ready_record()
            },
        ];
        for record in records {
            store
                .create_record(record, &TenantScope::anonymous())
                .await
                .expect("record");
        }
        let list = |filter: SpeechHistoryListFilter| {
            let store = store.clone();
            async move {
                store
                    .list_records_filtered(
                        SpeechRouteKind::TextToSpeech,
                        10,
                        None,
                        &filter,
                        &RecordScope::All,
                    )
                    .await
                    .expect("list")
            }
        };

        let all = list(SpeechHistoryListFilter::default()).await;
        assert_eq!((all.records.len(), all.total), (3, 3));

        let fox = list(SpeechHistoryListFilter {
            search: Some("BROWN".to_string()),
            ..Default::default()
        })
        .await;
        assert_eq!(fox.total, 1);
        assert_eq!(fox.records[0].input_preview, "The quick brown fox");

        let by_speaker = list(SpeechHistoryListFilter {
            search: Some("seren".to_string()),
            ..Default::default()
        })
        .await;
        assert_eq!(by_speaker.total, 2, "the two built-in Serena records");

        // A voice is found by the name the app shows for it: built-in ids
        // read with spaces ("casual_female" as "Casual Female"), saved
        // voices by their saved name.
        let db = store.db.connection().await.expect("connection");
        db.execute_unprepared(
            "UPDATE speech_history_records SET speaker = 'casual_female' WHERE input_text = 'The quick brown fox'",
        )
        .await
        .expect("speaker update");
        db.execute_unprepared(
            "INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, \
             audio_mime_type, audio_storage_path, source_route_kind) VALUES \
             ('sv_one', 1, 1, 'Andrej', 'hello', 'audio/wav', 'a.wav', 'voice_cloning')",
        )
        .await
        .expect("saved voice insert");
        for (search, expected) in [
            ("Casual Female", "The quick brown fox"),
            ("andrej", "Saved voice line"),
        ] {
            let found = list(SpeechHistoryListFilter {
                search: Some(search.to_string()),
                ..Default::default()
            })
            .await;
            assert_eq!(found.total, 1, "{search}");
            assert_eq!(found.records[0].input_preview, expected, "{search}");
        }

        let saved = list(SpeechHistoryListFilter {
            voice_kind: Some(SpeechHistoryVoiceKind::Saved),
            ..Default::default()
        })
        .await;
        assert_eq!(saved.total, 1);
        let built_in = list(SpeechHistoryListFilter {
            voice_kind: Some(SpeechHistoryVoiceKind::BuiltIn),
            ..Default::default()
        })
        .await;
        assert_eq!(built_in.total, 2);
        // A take from a voice description is one of the user's own voices.
        store
            .create_record(
                NewSpeechHistoryRecord {
                    input_text: "Designed line".to_string(),
                    speaker: None,
                    voice_description: Some("A warm, low narrator".to_string()),
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("designed record");
        let mine = list(SpeechHistoryListFilter {
            voice_kind: Some(SpeechHistoryVoiceKind::Saved),
            ..Default::default()
        })
        .await;
        assert_eq!(mine.total, 2);
        db_delete_designed(&store).await;

        let failed = list(SpeechHistoryListFilter {
            statuses: vec![SpeechHistoryProcessingStatus::Failed],
            ..Default::default()
        })
        .await;
        assert_eq!(failed.total, 1);
        let active = list(SpeechHistoryListFilter {
            statuses: vec![
                SpeechHistoryProcessingStatus::Pending,
                SpeechHistoryProcessingStatus::Processing,
            ],
            ..Default::default()
        })
        .await;
        assert_eq!(active.total, 0);

        let future = list(SpeechHistoryListFilter {
            created_after: Some(u64::MAX / 2),
            ..Default::default()
        })
        .await;
        assert_eq!(future.total, 0);

        let paged = store
            .list_records_filtered(
                SpeechRouteKind::TextToSpeech,
                2,
                None,
                &SpeechHistoryListFilter::default(),
                &RecordScope::All,
            )
            .await
            .expect("page");
        assert_eq!((paged.records.len(), paged.total), (2, 3));
        assert!(paged.next_cursor.is_some());
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
    }

    fn ready_record() -> NewSpeechHistoryRecord {
        NewSpeechHistoryRecord {
            stop_reason: None,
            route_kind: SpeechRouteKind::TextToSpeech,
            processing_status: SpeechHistoryProcessingStatus::Ready,
            processing_error: None,
            model_id: Some("model-a".to_string()),
            speaker: Some("Serena".to_string()),
            language: Some("en".to_string()),
            saved_voice_id: None,
            speed: Some(1.0),
            input_text: "Hello world".to_string(),
            voice_description: None,
            reference_text: None,
            generation_time_ms: 20.0,
            audio_duration_secs: Some(1.5),
            rtf: Some(0.2),
            tokens_generated: Some(12),
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: Some("hello.wav".to_string()),
            audio_bytes: vec![5, 6, 7],
            take: Default::default(),
        }
    }

    fn completed_record(audio_bytes: Vec<u8>) -> CompleteSpeechHistoryRecord {
        CompleteSpeechHistoryRecord {
            stop_reason: None,
            model_id: Some("model-b".to_string()),
            speaker: Some("Alex".to_string()),
            language: Some("en".to_string()),
            saved_voice_id: None,
            speed: Some(1.0),
            input_text: "Attempt-fenced speech".to_string(),
            voice_description: None,
            reference_text: None,
            generation_time_ms: 30.0,
            audio_duration_secs: Some(2.0),
            rtf: Some(0.3),
            tokens_generated: Some(18),
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: Some("attempt.wav".to_string()),
            audio_bytes,
            preexisting_audio_storage_path: None,
            generated_codes_json: None,
        }
    }

    async fn claim_projection_attempt(
        store: &SpeechHistoryStore,
        route_kind: SpeechRouteKind,
        route_record_id: &str,
    ) -> (BatchRuntimeStore, RuntimeProjectionAttempt) {
        let runtime = BatchRuntimeStore::initialize_with_database(store.db.clone());
        let job = runtime
            .create_job(NewRuntimeJob {
                job_kind: RuntimeJobKind::TtsSpeech,
                status: RuntimeJobStatus::Queued,
                priority: 0,
                model_id: Some("test-tts".to_string()),
                capability: Some("tts".to_string()),
                route_record_kind: Some(route_kind.as_db_value().to_string()),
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
                stage_kind: "tts_synthesize".to_string(),
                status: RuntimeStageStatus::Queued,
                capability: Some("tts".to_string()),
                model_id: Some("test-tts".to_string()),
                max_attempts: 2,
                input_artifact_ids: Vec::new(),
            })
            .await
            .expect("runtime stage");
        let claimed = runtime
            .claim_next_stage("speech-projection-test-worker", 60_000)
            .await
            .expect("stage claim")
            .expect("claimable stage");
        let attempt = RuntimeProjectionAttempt::new(
            claimed.stage.id,
            claimed.stage.attempt_token.expect("attempt token"),
        );
        (runtime, attempt)
    }

    fn regular_file_count(path: &std::path::Path) -> usize {
        let Ok(entries) = std::fs::read_dir(path) else {
            return 0;
        };
        entries
            .filter_map(Result::ok)
            .map(|entry| {
                let path = entry.path();
                if path.is_dir() {
                    regular_file_count(&path)
                } else {
                    usize::from(path.is_file())
                }
            })
            .sum()
    }

    /// The stop reason a synchronous or durable record was generated with
    /// is persisted and read back on every listing.
    #[tokio::test]
    async fn records_keep_their_stop_reason() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let created = store
            .create_record(
                NewSpeechHistoryRecord {
                    stop_reason: Some("length".to_string()),
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("record should create");
        assert_eq!(created.stop_reason.as_deref(), Some("length"));
        let (records, _) = store
            .list_records_page(SpeechRouteKind::TextToSpeech, 10, None)
            .await
            .expect("records should list");
        assert_eq!(records[0].stop_reason.as_deref(), Some("length"));
        let serialized = serde_json::to_value(&created).unwrap();
        assert_eq!(serialized["stop_reason"], "length");
    }

    /// A take's voices, seed (all 64 bits) and parent are stored with it,
    /// its codes with its completion; `GET` says it is editable and never
    /// shows the codes, and the take reads back for a request that continues
    /// it. A record without them serializes as before.
    #[tokio::test]
    async fn takes_keep_their_voices_seed_parent_and_codes() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let plain = store
            .create_record(ready_record(), &TenantScope::anonymous())
            .await
            .expect("record should create");
        let plain_json = serde_json::to_value(&plain).unwrap();
        for field in [
            "parent_take_id",
            "references",
            "seed",
            "editable",
            "generated_codes_json",
        ] {
            assert!(plain_json.get(field).is_none(), "{field}: {plain_json}");
        }

        let references = vec![
            SpeechTakeReference {
                speaker: 0,
                saved_voice_id: Some("voice-a".into()),
            },
            SpeechTakeReference {
                speaker: 1,
                saved_voice_id: None,
            },
        ];
        let pending = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    take: SpeechTakeInputs {
                        references: Some(references.clone()),
                        seed: Some(u64::MAX),
                        parent_take_id: Some(plain.id.clone()),
                    },
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("pending take should create");
        assert_eq!(pending.references.as_ref(), Some(&references));
        assert_eq!(pending.seed, Some(u64::MAX));
        assert_eq!(pending.parent_take_id.as_deref(), Some(plain.id.as_str()));
        assert!(!pending.editable);
        let unfinished = store
            .get_take(
                SpeechRouteKind::TextToSpeech,
                &pending.id,
                &RecordScope::All,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            unfinished.processing_status,
            SpeechHistoryProcessingStatus::Pending
        );
        assert_eq!(unfinished.generated_codes_json, None);

        let completed = store
            .complete_record(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                CompleteSpeechHistoryRecord {
                    generated_codes_json: Some(r#"{"version":1}"#.into()),
                    ..completed_record(vec![1, 2, 3])
                },
                &TenantScope::anonymous(),
            )
            .await
            .unwrap()
            .unwrap();
        assert!(completed.editable);
        assert_eq!(completed.seed, Some(u64::MAX));
        let json = serde_json::to_value(&completed).unwrap();
        assert_eq!(json["editable"], true);
        assert_eq!(json["seed"], u64::MAX);
        assert_eq!(
            json["references"],
            serde_json::json!([{"speaker": 0, "saved_voice_id": "voice-a"}, {"speaker": 1}])
        );
        assert_eq!(json["parent_take_id"], plain.id.as_str());
        assert!(json.get("generated_codes_json").is_none());
        let take = store
            .get_take(
                SpeechRouteKind::TextToSpeech,
                &pending.id,
                &RecordScope::All,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(take.processing_status, SpeechHistoryProcessingStatus::Ready);
        assert_eq!(take.model_id, completed.model_id);
        assert_eq!(
            take.generated_codes_json.as_deref(),
            Some(r#"{"version":1}"#)
        );
        // Another route's records are not this route's takes.
        assert!(store
            .get_take(
                SpeechRouteKind::VoiceCloning,
                &pending.id,
                &RecordScope::All
            )
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn creates_lists_reads_audio_updates_status_and_deletes_record() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();

        let created = store
            .create_record(ready_record(), &TenantScope::anonymous())
            .await
            .expect("record should create");
        assert_eq!(
            created.processing_status,
            SpeechHistoryProcessingStatus::Ready
        );

        let audio = store
            .get_audio(
                SpeechRouteKind::TextToSpeech,
                created.id.clone(),
                &RecordScope::All,
            )
            .await
            .expect("audio should load")
            .expect("audio should exist");
        assert_eq!(audio.audio_bytes, vec![5, 6, 7]);

        let (records, cursor) = store
            .list_records_page(SpeechRouteKind::TextToSpeech, 10, None)
            .await
            .expect("records should list");
        assert!(cursor.is_none());
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].input_preview, "Hello world");

        let failed = store
            .update_processing_status(
                SpeechRouteKind::TextToSpeech,
                created.id.clone(),
                SpeechHistoryProcessingStatus::Failed,
                Some("boom".to_string()),
                &RecordScope::All,
            )
            .await
            .expect("status should update")
            .expect("record should exist");
        assert_eq!(
            failed.processing_status,
            SpeechHistoryProcessingStatus::Failed
        );
        assert_eq!(failed.processing_error.as_deref(), Some("boom"));

        assert!(store
            .delete_record(
                SpeechRouteKind::TextToSpeech,
                created.id.clone(),
                &RecordScope::All
            )
            .await
            .expect("record should delete"));
        assert!(store
            .get_record(SpeechRouteKind::TextToSpeech, created.id, &RecordScope::All)
            .await
            .expect("record lookup should succeed")
            .is_none());

        clear_env();
    }

    #[tokio::test]
    async fn completes_pending_record_with_audio() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();

        let pending = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("pending record should create");
        assert!(store
            .get_audio(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All
            )
            .await
            .expect("audio lookup should succeed")
            .is_none());

        let completed = store
            .complete_record(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                CompleteSpeechHistoryRecord {
                    stop_reason: None,
                    model_id: Some("model-b".to_string()),
                    speaker: Some("Alex".to_string()),
                    language: Some("en".to_string()),
                    saved_voice_id: Some("voice-1".to_string()),
                    speed: Some(0.9),
                    input_text: "Completed text".to_string(),
                    voice_description: None,
                    reference_text: None,
                    generation_time_ms: 30.0,
                    audio_duration_secs: Some(2.0),
                    rtf: Some(0.3),
                    tokens_generated: Some(18),
                    audio_mime_type: "audio/wav".to_string(),
                    audio_filename: Some("completed.wav".to_string()),
                    audio_bytes: vec![8, 9],
                    preexisting_audio_storage_path: None,
                    generated_codes_json: None,
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("record should complete")
            .expect("record should exist");
        assert_eq!(
            completed.processing_status,
            SpeechHistoryProcessingStatus::Ready
        );
        assert_eq!(completed.input_text, "Completed text");

        let audio = store
            .get_audio(SpeechRouteKind::TextToSpeech, pending.id, &RecordScope::All)
            .await
            .expect("audio should load")
            .expect("audio should exist");
        assert_eq!(audio.audio_bytes, vec![8, 9]);

        clear_env();
    }

    #[tokio::test]
    async fn completion_reuses_preexisting_attempt_audio() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();

        let pending = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("pending record should create");
        let audio_bytes = vec![8, 9, 10];
        let storage_path = persist_audio_object(
            &store.media_storage,
            MediaNamespace::GeneratedSpeech,
            format!("{}-published", pending.id),
            Some("published.wav"),
            "audio/wav",
            &audio_bytes,
            HookMetadata::new(),
        )
        .await
        .expect("published audio should persist");
        // As the batch route builds it: encoded bytes, then the published
        // object they were persisted as.
        let mut completion = completed_record(audio_bytes.clone());
        completion.adopt_published_audio(storage_path.clone());

        store
            .complete_record(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                completion,
                &TenantScope::anonymous(),
            )
            .await
            .expect("record completion should succeed")
            .expect("record should exist");

        let db = store.db.connection().await.expect("database should open");
        let persisted = fetch_audio_location(
            db,
            SpeechRouteKind::TextToSpeech,
            pending.id.as_str(),
            &RecordScope::All,
        )
        .await
        .expect("storage reference lookup should succeed")
        .expect("storage reference should exist");
        assert_eq!(
            persisted.reference,
            SpeechAudioReference::LegacyPath(storage_path.clone())
        );

        let stored = store
            .get_audio(SpeechRouteKind::TextToSpeech, pending.id, &RecordScope::All)
            .await
            .expect("stored audio should load")
            .expect("stored audio should exist");
        assert_eq!(stored.audio_bytes, audio_bytes);

        clear_env();
    }

    #[tokio::test]
    async fn opaque_audio_reopens_streams_deletes_atomically_and_fences_replacement() {
        use tokio::io::AsyncReadExt;

        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let pending = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .unwrap();
        let tenant = ArtifactTenant::parse("tenant-opaque-history").unwrap();
        let bytes = b"opaque wav fixture".to_vec();
        let descriptor = store
            .artifact_store
            .put(
                &tenant,
                ArtifactWrite {
                    content_type: "audio/wav".into(),
                    filename: Some("attempt.wav".into()),
                    bytes: bytes.clone(),
                    retention: ArtifactRetention::Durable,
                },
            )
            .await
            .unwrap();
        let db = store.db.connection().await.unwrap();
        db.execute_raw(
            raw::statement(
                db,
                r#"
                UPDATE speech_history_records
                SET processing_status = 'ready', audio_storage_path = '',
                    audio_media_asset_id = ?1, audio_artifact_tenant = ?2,
                    audio_mime_type = 'audio/wav', audio_filename = 'attempt.wav'
                WHERE id = ?3
                "#,
                vec![
                    descriptor.id.as_str().into(),
                    tenant.as_str().into(),
                    pending.id.clone().into(),
                ],
            )
            .unwrap(),
        )
        .await
        .unwrap();
        let second = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .unwrap();
        assert!(db
            .execute_raw(
                raw::statement(
                    db,
                    r#"
                    UPDATE speech_history_records
                    SET audio_storage_path = '', audio_media_asset_id = ?1,
                        audio_artifact_tenant = ?2
                    WHERE id = ?3
                    "#,
                    vec![
                        descriptor.id.as_str().into(),
                        tenant.as_str().into(),
                        second.id.into(),
                    ],
                )
                .unwrap(),
            )
            .await
            .is_err());

        drop(store);
        let reopened = SpeechHistoryStore::initialize().unwrap();
        let loaded = reopened
            .get_audio(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.audio_bytes, bytes);
        let mut streamed = reopened
            .get_audio_stream(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(streamed.audio.metadata.content_length, None);
        let mut stream_bytes = Vec::new();
        streamed
            .audio
            .reader
            .read_to_end(&mut stream_bytes)
            .await
            .unwrap();
        assert_eq!(stream_bytes, bytes);

        let db = reopened.db.connection().await.unwrap();
        db.execute_raw(
            raw::statement(
                db,
                "UPDATE speech_history_records SET audio_artifact_tenant = 'wrong' WHERE id = ?1",
                vec![pending.id.clone().into()],
            )
            .unwrap(),
        )
        .await
        .unwrap();
        assert!(reopened
            .get_audio(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All
            )
            .await
            .is_err());
        db.execute_raw(
            raw::statement(
                db,
                "UPDATE speech_history_records SET audio_artifact_tenant = NULL WHERE id = ?1",
                vec![pending.id.clone().into()],
            )
            .unwrap(),
        )
        .await
        .unwrap();
        assert!(reopened
            .get_audio_stream(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All
            )
            .await
            .is_err());
        db.execute_raw(
            raw::statement(
                db,
                "UPDATE speech_history_records SET audio_artifact_tenant = ?1, audio_storage_path = 'legacy.wav' WHERE id = ?2",
                vec![tenant.as_str().into(), pending.id.clone().into()],
            )
            .unwrap(),
        )
        .await
        .unwrap();
        assert!(reopened
            .get_audio_stream(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All
            )
            .await
            .is_err());
        db.execute_raw(
            raw::statement(
                db,
                "UPDATE speech_history_records SET audio_storage_path = '' WHERE id = ?1",
                vec![pending.id.clone().into()],
            )
            .unwrap(),
        )
        .await
        .unwrap();

        assert!(reopened
            .complete_record(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                completed_record(vec![1, 2, 3]),
                &TenantScope::anonymous(),
            )
            .await
            .is_err());
        assert!(reopened
            .delete_record(SpeechRouteKind::TextToSpeech, pending.id, &RecordScope::All)
            .await
            .unwrap());
        assert!(matches!(
            reopened.artifact_store.stat(&tenant, &descriptor.id).await,
            Err(ArtifactStoreError::NotFound)
        ));
        clear_env();
    }

    #[tokio::test]
    async fn fences_completion_and_compensates_stale_attempt_audio() {
        let _guard = env_lock();
        let (temp, store) = setup_store();
        let media_dir = temp.path().join("media");
        let pending = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("pending record");
        let (runtime, attempt) =
            claim_projection_attempt(&store, SpeechRouteKind::TextToSpeech, pending.id.as_str())
                .await;
        store
            .bind_runtime_attempt(SpeechRouteKind::TextToSpeech, pending.id.clone(), &attempt)
            .await
            .expect("attempt binding")
            .expect("active attempt should bind");

        let stale = RuntimeProjectionAttempt::new(attempt.stage_id.clone(), "stale-token");
        assert!(store
            .complete_record_for_attempt(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &stale,
                completed_record(vec![1, 2, 3]),
                &TenantScope::anonymous(),
            )
            .await
            .expect("stale completion should be ignored")
            .is_none());
        assert_eq!(
            regular_file_count(&media_dir),
            0,
            "stale completion audio should be deleted"
        );
        assert!(store
            .get_audio(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &RecordScope::All
            )
            .await
            .expect("audio lookup")
            .is_none());

        let completed = store
            .complete_record_for_attempt(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &attempt,
                completed_record(vec![8, 9]),
                &TenantScope::anonymous(),
            )
            .await
            .expect("active completion")
            .expect("active attempt should complete");
        assert_eq!(
            completed.processing_status,
            SpeechHistoryProcessingStatus::Ready
        );
        assert_eq!(regular_file_count(&media_dir), 1);
        assert_eq!(
            store
                .get_audio(
                    SpeechRouteKind::TextToSpeech,
                    pending.id.clone(),
                    &RecordScope::All
                )
                .await
                .expect("audio lookup")
                .expect("completed audio")
                .audio_bytes,
            vec![8, 9]
        );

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
            .fail_record_for_attempt(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &attempt,
                "late failure".to_string(),
            )
            .await
            .expect("expired failure should be ignored")
            .is_none());
        let unchanged = store
            .get_record(SpeechRouteKind::TextToSpeech, pending.id, &RecordScope::All)
            .await
            .expect("record lookup")
            .expect("record");
        assert_eq!(
            unchanged.processing_status,
            SpeechHistoryProcessingStatus::Ready
        );

        clear_env();
    }

    #[tokio::test]
    async fn cancellation_request_fences_attempt_audio_completion() {
        let _guard = env_lock();
        let (temp, store) = setup_store();
        let media_dir = temp.path().join("media");
        let pending = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("pending record");
        let (runtime, attempt) =
            claim_projection_attempt(&store, SpeechRouteKind::TextToSpeech, pending.id.as_str())
                .await;
        store
            .bind_runtime_attempt(SpeechRouteKind::TextToSpeech, pending.id.clone(), &attempt)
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
            .complete_record_for_attempt(
                SpeechRouteKind::TextToSpeech,
                pending.id.clone(),
                &attempt,
                completed_record(vec![4, 5, 6]),
                &TenantScope::anonymous(),
            )
            .await
            .expect("cancelled completion should be ignored")
            .is_none());
        assert_eq!(regular_file_count(&media_dir), 0);
        let unchanged = store
            .get_record(SpeechRouteKind::TextToSpeech, pending.id, &RecordScope::All)
            .await
            .expect("record lookup")
            .expect("record");
        assert_ne!(
            unchanged.processing_status,
            SpeechHistoryProcessingStatus::Ready
        );

        clear_env();
    }

    /// P1V-1 on a database several nodes share: node A's startup fails the
    /// speech streams A left running and leaves node B's. Unowned rows are
    /// recovered only where the database belongs to one node.
    #[tokio::test]
    async fn startup_reconciliation_leaves_other_nodes_streams_running() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let node = |id| {
            store
                .clone()
                .with_node_identity(NodeIdentity::configured(id).expect("node id"))
        };
        let (node_a, node_b) = (node("node-a"), node("node-b"));
        let streaming = || NewSpeechHistoryRecord {
            processing_status: SpeechHistoryProcessingStatus::Processing,
            audio_bytes: Vec::new(),
            audio_filename: None,
            ..ready_record()
        };
        let a_stream = node_a
            .create_record(streaming(), &TenantScope::anonymous())
            .await
            .expect("A");
        let b_stream = node_b
            .create_record(streaming(), &TenantScope::anonymous())
            .await
            .expect("B");
        let legacy = node_a
            .create_record(streaming(), &TenantScope::anonymous())
            .await
            .expect("legacy");
        let db = store.db.connection().await.expect("db");
        db.execute_raw(
            raw::statement(
                db,
                "UPDATE speech_history_records SET owner_node_id = NULL WHERE id = ?1",
                vec![legacy.id.clone().into()],
            )
            .expect("sql"),
        )
        .await
        .expect("unown legacy row");
        let status = |id: &String| {
            let store = store.clone();
            let id = id.clone();
            async move {
                store
                    .get_record(SpeechRouteKind::TextToSpeech, id, &RecordScope::All)
                    .await
                    .expect("lookup")
                    .expect("record")
                    .processing_status
            }
        };
        use SpeechHistoryProcessingStatus::{Failed, Processing};

        let shared = RecoveryScope {
            owner: "node-a".to_string(),
            include_unowned: false,
        };
        assert_eq!(
            node_a
                .reconcile_stale_processing_records_in(&shared)
                .await
                .expect("A recovery"),
            1
        );
        assert_eq!(status(&a_stream.id).await, Failed);
        assert_eq!(status(&b_stream.id).await, Processing);
        assert_eq!(status(&legacy.id).await, Processing);

        assert_eq!(
            node_a
                .reconcile_stale_processing_records()
                .await
                .expect("A recovery"),
            Some(1)
        );
        assert_eq!(status(&legacy.id).await, Failed);
        assert_eq!(status(&b_stream.id).await, Processing);

        assert_eq!(
            node_b
                .reconcile_stale_processing_records()
                .await
                .expect("B recovery"),
            Some(1)
        );
        assert_eq!(status(&b_stream.id).await, Failed);

        clear_env();
    }

    #[tokio::test]
    async fn startup_reconciliation_fails_only_processing_records_without_active_jobs() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let stale = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Processing,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("stale processing record");
        let resumable = store
            .create_record(
                NewSpeechHistoryRecord {
                    processing_status: SpeechHistoryProcessingStatus::Pending,
                    audio_bytes: Vec::new(),
                    audio_filename: None,
                    ..ready_record()
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("resumable pending record");
        let (runtime, _attempt) =
            claim_projection_attempt(&store, SpeechRouteKind::TextToSpeech, resumable.id.as_str())
                .await;

        assert_eq!(
            store
                .reconcile_stale_processing_records()
                .await
                .expect("startup reconciliation"),
            Some(1)
        );
        let stale = store
            .get_record(SpeechRouteKind::TextToSpeech, stale.id, &RecordScope::All)
            .await
            .expect("stale lookup")
            .expect("stale record");
        assert_eq!(
            stale.processing_status,
            SpeechHistoryProcessingStatus::Failed
        );
        assert!(stale
            .processing_error
            .as_deref()
            .is_some_and(|message| message.contains("server restart")));
        let resumable = store
            .get_record(
                SpeechRouteKind::TextToSpeech,
                resumable.id.clone(),
                &RecordScope::All,
            )
            .await
            .expect("resumable lookup")
            .expect("resumable record");
        assert_eq!(
            resumable.processing_status,
            SpeechHistoryProcessingStatus::Pending
        );

        let active_job = runtime
            .get_active_job_for_route_record(
                RuntimeJobKind::TtsSpeech,
                SpeechRouteKind::TextToSpeech.as_db_value(),
                &resumable.id,
            )
            .await
            .expect("active job lookup")
            .expect("active job");
        let cancelled = runtime
            .cancel_job(&active_job.id, Some("test cancellation".to_string()))
            .await
            .expect("cancel runtime job")
            .expect("cancelled runtime job");
        assert_eq!(cancelled.status, RuntimeJobStatus::Running);
        assert_eq!(
            cancelled.cancellation_state,
            Some(crate::batch_runtime::types::RuntimeCancellationState::Requested)
        );
        let cancelling = store
            .get_record(
                SpeechRouteKind::TextToSpeech,
                resumable.id.clone(),
                &RecordScope::All,
            )
            .await
            .expect("cancelling projection lookup")
            .expect("cancelling projection");
        assert_eq!(
            cancelling.processing_status,
            SpeechHistoryProcessingStatus::Pending
        );
        assert_eq!(
            store
                .reconcile_stale_processing_records()
                .await
                .expect("cancelling reconciliation"),
            Some(0)
        );
        let still_cancelling = store
            .get_record(
                SpeechRouteKind::TextToSpeech,
                resumable.id,
                &RecordScope::All,
            )
            .await
            .expect("post-reconciliation lookup")
            .expect("post-reconciliation record");
        assert_eq!(
            still_cancelling.processing_status,
            SpeechHistoryProcessingStatus::Pending
        );

        clear_env();
    }
}
