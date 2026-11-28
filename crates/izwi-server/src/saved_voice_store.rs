//! Persistent saved voice storage backed by SQLite.
//!
//! Voices and consents belong to the tenant that made them. A tenant lists
//! and names its own voices plus the shared ones (an admin's voices every
//! tenant may use, `saved_voices.shared`); by id it reaches its own, the
//! shared ones, and every tenant's for an admin ([`RecordScope::All`]). Only
//! the owner (or an admin) deletes a voice, shared or not.

use anyhow::{anyhow, Context};
use izwi_hooks::{MediaNamespace, MediaStorageProvider, TenantScope};
use sea_orm::{ConnectionTrait, EntityTrait, QueryResult, Set, SqlErr, Value};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::StoreError;
use crate::tenancy::RecordScope;
use crate::{
    db::{raw, StoreDatabase},
    entity::saved_voices,
    ids::new_uuid,
    persistence::{
        delete_media_object, persist_audio_object, read_media_object, tenant_media_metadata,
        LocalMediaStorageProvider,
    },
    storage_layout,
};

const DEFAULT_PERMISSION_SCOPE: &str = "local_owner";
const DEFAULT_CONSENT_STATUS: &str = "granted";
const LOCAL_TTS_ALLOWED_USE: &str = "local_tts";
const DEFAULT_ALLOWED_USES_JSON: &str = r#"["local_tts","voice_clone_reference"]"#;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SavedVoiceSourceRouteKind {
    VoiceDesign,
    VoiceCloning,
}

impl SavedVoiceSourceRouteKind {
    pub const fn as_db_value(self) -> &'static str {
        match self {
            Self::VoiceDesign => "voice_design",
            Self::VoiceCloning => "voice_cloning",
        }
    }

    fn from_db_value(raw: &str) -> Option<Self> {
        match raw {
            "voice_design" => Some(Self::VoiceDesign),
            "voice_cloning" => Some(Self::VoiceCloning),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SavedVoiceSummary {
    pub id: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub name: String,
    pub reference_text_preview: String,
    pub reference_text_chars: usize,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub source_route_kind: Option<SavedVoiceSourceRouteKind>,
    pub source_record_id: Option<String>,
    pub permission_scope: String,
    pub consent_status: String,
    pub allowed_uses: Vec<String>,
    pub permission_provenance: Option<String>,
    pub permission_revoked_at: Option<u64>,
    /// The language the reference is spoken in, for models that clone
    /// across languages (Maya 2 Native); absent, they read it from the
    /// transcript.
    pub reference_language: Option<String>,
    /// An admin's voice every tenant may use (`true` only).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub shared: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SavedVoice {
    pub id: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub name: String,
    /// What the reference says; a voice for a model that clones from audio
    /// alone (Chatterbox) may have none.
    pub reference_text: Option<String>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub source_route_kind: Option<SavedVoiceSourceRouteKind>,
    pub source_record_id: Option<String>,
    pub permission_scope: String,
    pub consent_status: String,
    pub allowed_uses: Vec<String>,
    pub permission_provenance: Option<String>,
    pub permission_revoked_at: Option<u64>,
    /// The language the reference is spoken in, for models that clone
    /// across languages (Maya 2 Native); absent, they read it from the
    /// transcript.
    pub reference_language: Option<String>,
    /// The consent recording the voice was made with, if any.
    pub consent_id: Option<String>,
    /// An admin's voice every tenant may use (`true` only).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub shared: bool,
}

impl SavedVoice {
    pub fn allows_local_tts_use(&self) -> bool {
        self.permission_revoked_at.is_none()
            && self.consent_status == DEFAULT_CONSENT_STATUS
            && self
                .allowed_uses
                .iter()
                .any(|use_case| use_case == LOCAL_TTS_ALLOWED_USE)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SavedVoiceListCursor {
    pub updated_at: u64,
    pub created_at: u64,
    pub id: String,
}

#[derive(Debug, Clone)]
pub struct StoredSavedVoiceAudio {
    pub audio_bytes: Vec<u8>,
    pub audio_storage_path: String,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    /// The scope of the voice's owner, whose object the recording is.
    pub tenant_scope: String,
}

#[derive(Debug, Clone)]
pub struct NewSavedVoice {
    pub name: String,
    /// The consent recording (`/v1/audio/voice_consents`) the voice was made
    /// with; deleting that consent revokes the voice.
    pub consent_id: Option<String>,
    /// Where the permission came from when the creator states it (an
    /// attestation or a consent id); otherwise the source record or
    /// `local_upload`.
    pub permission_provenance: Option<String>,
    pub reference_text: Option<String>,
    pub reference_language: Option<String>,
    pub audio_mime_type: String,
    pub audio_filename: Option<String>,
    pub audio_bytes: Vec<u8>,
    pub source_route_kind: Option<SavedVoiceSourceRouteKind>,
    pub source_record_id: Option<String>,
    /// Offer the voice to every tenant (an admin's choice).
    pub shared: bool,
}

#[derive(Clone)]
pub struct SavedVoiceStore {
    db: StoreDatabase,
    media_storage: Arc<dyn MediaStorageProvider>,
}

impl SavedVoiceStore {
    pub fn initialize() -> anyhow::Result<Self> {
        let db_path = storage_layout::resolve_db_path();
        let media_root = storage_layout::resolve_media_root();

        storage_layout::ensure_storage_dirs(&db_path, &media_root)
            .context("Failed to prepare saved voice storage layout")?;

        Ok(Self {
            db: StoreDatabase::new(db_path),
            media_storage: Arc::new(LocalMediaStorageProvider::new(media_root)),
        })
    }

    pub fn initialize_with_storage(
        db: StoreDatabase,
        media_storage: Arc<dyn MediaStorageProvider>,
    ) -> Self {
        Self { db, media_storage }
    }

    /// A page of the saved voices `scope` may use (its own and the shared
    /// ones), newest first; `search` matches the name or the reference text,
    /// ignoring case.
    pub async fn list_voices_page(
        &self,
        limit: usize,
        cursor: Option<SavedVoiceListCursor>,
        search: Option<&str>,
        scope: &RecordScope,
    ) -> anyhow::Result<(Vec<SavedVoiceSummary>, Option<SavedVoiceListCursor>)> {
        let db = self.db.connection().await?;
        let list_limit = i64::try_from(limit.clamp(1, 2000).max(1)).unwrap_or(500);
        let page_size = usize::try_from(list_limit).unwrap_or(500);
        let fetch_limit = list_limit.saturating_add(1);

        let (cursor_updated_at, cursor_created_at, cursor_id) = match cursor {
            Some(cursor) => (
                Some(i64::try_from(cursor.updated_at).unwrap_or(i64::MAX)),
                Some(i64::try_from(cursor.created_at).unwrap_or(i64::MAX)),
                Some(cursor.id),
            ),
            None => (None, None, None),
        };
        let search = search
            .map(str::trim)
            .filter(|search| !search.is_empty())
            .map(raw::like_contains_pattern);
        let mut values: Vec<Value> = vec![
            search.into(),
            cursor_updated_at.into(),
            cursor_created_at.into(),
            cursor_id.into(),
            fetch_limit.into(),
        ];
        let usable = usable_by(scope, &mut values);
        let rows = db
            .query_all_raw(raw::statement(
                db,
                format!("{SAVED_VOICE_PAGE_SQL}{usable}{SAVED_VOICE_PAGE_ORDER_SQL}"),
                values,
            )?)
            .await
            .context("Failed to list saved voices")?;

        let mut records = rows
            .iter()
            .map(map_saved_voice_summary)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let has_more = records.len() > page_size;
        if has_more {
            records.truncate(page_size);
        }

        let next_cursor = if has_more {
            records.last().map(|record| SavedVoiceListCursor {
                updated_at: record.updated_at,
                created_at: record.created_at,
                id: record.id.clone(),
            })
        } else {
            None
        };

        Ok((records, next_cursor))
    }

    /// The voice `voice_id`, if `scope` may use it (its own or a shared one).
    pub async fn get_voice(
        &self,
        voice_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<SavedVoice>> {
        let db = self.db.connection().await?;
        fetch_voice_without_audio(db, &voice_id, scope).await
    }

    /// The recording of voice `voice_id`, if `scope` may use the voice.
    pub async fn get_audio(
        &self,
        voice_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<StoredSavedVoiceAudio>> {
        let db = self.db.connection().await?;
        let mut values: Vec<Value> = vec![voice_id.into()];
        let usable = usable_by(scope, &mut values);
        let audio = db
            .query_one_raw(raw::statement(
                db,
                format!(
                    "SELECT audio_storage_path, audio_mime_type, audio_filename, tenant_scope \
                     FROM saved_voices WHERE id = ?1{usable}"
                ),
                values,
            )?)
            .await
            .context("Failed to load saved voice audio metadata")?;

        let Some(row) = audio else {
            return Ok(None);
        };

        let audio_storage_path: String = row.try_get_by_index(0)?;
        let audio_mime_type: String = row.try_get_by_index(1)?;
        let audio_filename: Option<String> = row.try_get_by_index(2)?;
        let tenant_scope: String = row.try_get_by_index(3)?;
        // A voice whose recording is gone (deleted or moved by hand) has no
        // audio: callers answer "not found", not a server error.
        let audio = match read_media_object(
            &self.media_storage,
            audio_storage_path.as_str(),
            tenant_media_metadata(&tenant_scope),
        )
        .await
        {
            Ok(audio) => audio,
            Err(err) if err.is_not_found() => {
                tracing::warn!(path = %audio_storage_path, "saved voice audio is missing");
                return Ok(None);
            }
            Err(err) => {
                return Err(anyhow::Error::new(err).context("Failed to read saved voice media"))
            }
        };

        Ok(Some(StoredSavedVoiceAudio {
            audio_bytes: audio.bytes,
            audio_storage_path,
            audio_mime_type,
            audio_filename,
            tenant_scope,
        }))
    }

    /// Stores `voice` as `owner`'s. Its name must be new among the owner's
    /// voices (ignoring case); another tenant may use the same name.
    pub async fn create_voice(
        &self,
        voice: NewSavedVoice,
        owner: &TenantScope,
    ) -> anyhow::Result<SavedVoice> {
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        let voice_id = new_uuid();
        let name = sanitize_required_text(voice.name.as_str(), 120, "name")?;
        let reference_text = voice
            .reference_text
            .as_deref()
            .filter(|text| !text.trim().is_empty())
            .map(|text| sanitize_required_text(text, 4_000, "reference_text"))
            .transpose()?;
        let reference_language = sanitize_optional_text(voice.reference_language.as_deref(), 16);
        let audio_mime_type = sanitize_audio_mime_type(voice.audio_mime_type.as_str());
        let audio_filename = sanitize_optional_text(voice.audio_filename.as_deref(), 260);
        let source_route_kind = voice
            .source_route_kind
            .map(|kind| kind.as_db_value().to_string());
        let source_record_id = sanitize_optional_text(voice.source_record_id.as_deref(), 200);
        let permission_provenance =
            sanitize_optional_text(voice.permission_provenance.as_deref(), 500)
                .or_else(|| {
                    source_route_kind
                        .as_ref()
                        .zip(source_record_id.as_ref())
                        .map(|(kind, record_id)| format!("{kind}:{record_id}"))
                })
                .or_else(|| Some("local_upload".to_string()));
        let consent_id = sanitize_optional_text(voice.consent_id.as_deref(), 200);

        if voice.audio_bytes.is_empty() {
            return Err(StoreError::invalid("Audio payload cannot be empty").into());
        }

        let audio_storage_path = persist_audio_object(
            &self.media_storage,
            MediaNamespace::SavedVoice,
            &voice_id,
            audio_filename.as_deref(),
            audio_mime_type.as_str(),
            &voice.audio_bytes,
            tenant_media_metadata(owner.as_str()),
        )
        .await?;

        if let Err(err) = saved_voices::Entity::insert(saved_voices::ActiveModel {
            id: Set(voice_id.clone()),
            created_at: Set(now),
            updated_at: Set(now),
            name: Set(name),
            reference_text: Set(reference_text),
            audio_mime_type: Set(audio_mime_type),
            audio_filename: Set(audio_filename),
            audio_storage_path: Set(audio_storage_path.clone()),
            source_route_kind: Set(source_route_kind),
            source_record_id: Set(source_record_id),
            permission_scope: Set(DEFAULT_PERMISSION_SCOPE.to_string()),
            consent_status: Set(DEFAULT_CONSENT_STATUS.to_string()),
            allowed_uses_json: Set(DEFAULT_ALLOWED_USES_JSON.to_string()),
            permission_provenance: Set(permission_provenance),
            permission_revoked_at: Set(None),
            reference_language: Set(reference_language),
            tenant_scope: Set(owner.as_str().to_string()),
            shared: Set(i64::from(voice.shared)),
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
            // The id is new, so the name is the only unique value that can
            // clash, and only with one of the owner's own voices: the
            // message names nothing of another tenant's.
            if matches!(err.sql_err(), Some(SqlErr::UniqueConstraintViolation(_))) {
                return Err(StoreError::invalid(
                    "A saved voice with this name already exists. Choose a different name.",
                )
                .into());
            }
            return Err(err).context("Failed to insert saved voice");
        }
        if let Some(consent_id) = consent_id {
            db.execute_raw(raw::statement(
                db,
                "UPDATE saved_voices SET consent_id = ?1 WHERE id = ?2",
                vec![consent_id.into(), voice_id.clone().into()],
            )?)
            .await
            .context("Failed to link the saved voice to its consent")?;
        }

        fetch_voice_without_audio(db, &voice_id, &RecordScope::Tenant(owner.clone()))
            .await?
            .ok_or_else(|| anyhow!("Failed to fetch created saved voice"))
    }

    /// Deletes voice `voice_id` and its recording if `scope` owns it (a
    /// shared voice is deleted only by its owner or an admin). Returns
    /// whether it did.
    pub async fn delete_voice(
        &self,
        voice_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<bool> {
        let db = self.db.connection().await?;
        let mut values: Vec<Value> = vec![voice_id.into()];
        let owned = scope.and_condition("tenant_scope", &mut values);
        let stored = db
            .query_one_raw(raw::statement(
                db,
                format!(
                    "SELECT audio_storage_path, tenant_scope FROM saved_voices WHERE id = ?1{owned}"
                ),
                values.clone(),
            )?)
            .await
            .context("Failed to load saved voice media path")?;
        let (audio_storage_path, tenant_scope) = match stored {
            Some(row) => (
                row.try_get_by_index::<Option<String>>(0)?,
                row.try_get_by_index::<String>(1)?,
            ),
            None => (None, String::new()),
        };

        let result = db
            .execute_raw(raw::statement(
                db,
                format!("DELETE FROM saved_voices WHERE id = ?1{owned}"),
                values,
            )?)
            .await
            .context("Failed to delete saved voice")?;

        if result.rows_affected() > 0 {
            delete_media_object(
                &self.media_storage,
                audio_storage_path.as_deref(),
                tenant_media_metadata(&tenant_scope),
            )
            .await?;
        }

        Ok(result.rows_affected() > 0)
    }
}

/// `AND …` keeping a saved-voice query to the voices `scope` may use: its
/// own and every shared one. Binds the scope after `values`.
fn usable_by(scope: &RecordScope, values: &mut Vec<Value>) -> String {
    match scope.condition("tenant_scope", values.len() + 1) {
        Some((condition, value)) => {
            values.push(value);
            format!(" AND ({condition} OR shared <> 0)")
        }
        None => String::new(),
    }
}

/// The media metadata naming the tenant a recording belongs to.

/// A consent recording (`/v1/audio/voice_consents`): someone saying, in their
/// own voice, that a copy of it may be made. `status` is `recorded` until a
/// transcript check marks it `verified` or `rejected`.
#[derive(Debug, Clone, Serialize)]
pub struct VoiceConsent {
    pub id: String,
    /// Epoch milliseconds.
    pub created_at: u64,
    pub updated_at: u64,
    pub name: String,
    pub language: String,
    pub recording_mime_type: String,
    pub status: String,
    pub verification: Option<serde_json::Value>,
    #[serde(skip)]
    pub recording_storage_path: String,
    /// The tenant that owns the consent and the voices made with it.
    #[serde(skip)]
    pub tenant_scope: String,
}

#[derive(Debug, Clone)]
pub struct NewVoiceConsent {
    pub name: String,
    pub language: String,
    pub recording_bytes: Vec<u8>,
    pub recording_mime_type: String,
    pub recording_filename: Option<String>,
}

/// The id prefix consent recordings get, as OpenAI's do.
pub const VOICE_CONSENT_ID_PREFIX: &str = "cons_";

const VOICE_CONSENT_COLUMNS: &str = "id, created_at, updated_at, name, language, \
    recording_storage_path, recording_mime_type, status, verification_json, tenant_scope";

fn map_voice_consent(row: &QueryResult) -> anyhow::Result<VoiceConsent> {
    let verification: Option<String> = row.try_get_by_index(8)?;
    Ok(VoiceConsent {
        tenant_scope: row.try_get_by_index(9)?,
        id: row.try_get_by_index(0)?,
        created_at: i64_to_u64(row.try_get_by_index(1)?),
        updated_at: i64_to_u64(row.try_get_by_index(2)?),
        name: row.try_get_by_index(3)?,
        language: row.try_get_by_index(4)?,
        recording_storage_path: row.try_get_by_index(5)?,
        recording_mime_type: row.try_get_by_index(6)?,
        status: row.try_get_by_index(7)?,
        verification: verification.and_then(|raw| serde_json::from_str(&raw).ok()),
    })
}

impl SavedVoiceStore {
    /// The saved voice named `name` (ignoring case) that tenant `own` may
    /// use: its own voice of that name (names are unique within a tenant),
    /// else the most recent shared one.
    pub async fn find_voice_by_name(
        &self,
        name: &str,
        own: &TenantScope,
    ) -> anyhow::Result<Option<SavedVoice>> {
        let db = self.db.connection().await?;
        let row = db
            .query_one_raw(raw::statement(
                db,
                format!(
                    "SELECT {SAVED_VOICE_COLUMNS} FROM saved_voices \
                     WHERE LOWER(name) = LOWER(?1) AND (tenant_scope = ?2 OR shared <> 0) \
                     ORDER BY CASE WHEN tenant_scope = ?2 THEN 0 ELSE 1 END, \
                     updated_at DESC, created_at DESC, id DESC LIMIT 1"
                ),
                vec![name.trim().into(), own.as_str().into()],
            )?)
            .await
            .context("Failed to look up saved voice by name")?;
        row.as_ref().map(map_saved_voice).transpose()
    }

    /// Stores `consent` as `owner`'s.
    pub async fn create_consent(
        &self,
        consent: NewVoiceConsent,
        owner: &TenantScope,
    ) -> anyhow::Result<VoiceConsent> {
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        let id = format!("{VOICE_CONSENT_ID_PREFIX}{}", new_uuid().replace('-', ""));
        let name = sanitize_required_text(consent.name.as_str(), 256, "name")?;
        let language = sanitize_required_text(consent.language.as_str(), 35, "language")?;
        if consent.recording_bytes.is_empty() {
            return Err(StoreError::invalid("The consent recording is empty").into());
        }
        let mime_type = sanitize_audio_mime_type(consent.recording_mime_type.as_str());
        let storage_path = persist_audio_object(
            &self.media_storage,
            MediaNamespace::SavedVoice,
            &id,
            consent.recording_filename.as_deref(),
            mime_type.as_str(),
            &consent.recording_bytes,
            tenant_media_metadata(owner.as_str()),
        )
        .await?;
        if let Err(err) = db
            .execute_raw(raw::statement(
                db,
                "INSERT INTO voice_consents (id, created_at, updated_at, name, language, \
                 recording_storage_path, recording_mime_type, status, verification_json, \
                 tenant_scope) \
                 VALUES (?1, ?2, ?2, ?3, ?4, ?5, ?6, 'recorded', NULL, ?7)",
                vec![
                    id.clone().into(),
                    now.into(),
                    name.into(),
                    language.into(),
                    storage_path.clone().into(),
                    mime_type.into(),
                    owner.as_str().into(),
                ],
            )?)
            .await
        {
            let _ = delete_media_object(
                &self.media_storage,
                Some(&storage_path),
                tenant_media_metadata(owner.as_str()),
            )
            .await;
            return Err(err).context("Failed to insert voice consent");
        }
        self.get_consent(&id, &RecordScope::Tenant(owner.clone()))
            .await?
            .ok_or_else(|| anyhow!("Failed to fetch created voice consent"))
    }

    /// The consent `id`, if it is in `scope`.
    pub async fn get_consent(
        &self,
        id: &str,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<VoiceConsent>> {
        let db = self.db.connection().await?;
        let mut values: Vec<Value> = vec![id.trim().into()];
        let in_scope = scope.and_condition("tenant_scope", &mut values);
        let row = db
            .query_one_raw(raw::statement(
                db,
                format!(
                    "SELECT {VOICE_CONSENT_COLUMNS} FROM voice_consents WHERE id = ?1{in_scope}"
                ),
                values,
            )?)
            .await
            .context("Failed to load voice consent")?;
        row.as_ref().map(map_voice_consent).transpose()
    }

    /// Up to `limit` of the consents in `scope`, newest first, after the
    /// consent `after`. Returns whether more follow.
    pub async fn list_consents(
        &self,
        after: Option<&str>,
        limit: usize,
        scope: &RecordScope,
    ) -> anyhow::Result<(Vec<VoiceConsent>, bool)> {
        let db = self.db.connection().await?;
        let cursor = match after {
            Some(after) => Some(
                self.get_consent(after, scope)
                    .await?
                    .ok_or_else(|| StoreError::invalid(format!("Unknown cursor `{after}`")))?,
            ),
            None => None,
        };
        let limit = limit.clamp(1, 100);
        let mut values: Vec<Value> = vec![
            cursor
                .as_ref()
                .map(|consent| i64::try_from(consent.created_at).unwrap_or(i64::MAX))
                .into(),
            cursor.map(|consent| consent.id).into(),
            i64::try_from(limit + 1).unwrap_or(101).into(),
        ];
        let in_scope = scope.and_condition("tenant_scope", &mut values);
        let rows = db
            .query_all_raw(raw::statement(
                db,
                format!(
                    "SELECT {VOICE_CONSENT_COLUMNS} FROM voice_consents \
                     WHERE (?1 IS NULL OR created_at < ?1 OR (created_at = ?1 AND id < ?2)){in_scope} \
                     ORDER BY created_at DESC, id DESC LIMIT ?3"
                ),
                values,
            )?)
            .await
            .context("Failed to list voice consents")?;
        let mut consents = rows
            .iter()
            .map(map_voice_consent)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let has_more = consents.len() > limit;
        consents.truncate(limit);
        Ok((consents, has_more))
    }

    /// Renames the consent `id` if it is in `scope`.
    pub async fn rename_consent(
        &self,
        id: &str,
        name: &str,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<VoiceConsent>> {
        let db = self.db.connection().await?;
        let name = sanitize_required_text(name, 256, "name")?;
        let mut values: Vec<Value> =
            vec![name.into(), now_unix_millis_i64().into(), id.trim().into()];
        let in_scope = scope.and_condition("tenant_scope", &mut values);
        db.execute_raw(raw::statement(
            db,
            format!("UPDATE voice_consents SET name = ?1, updated_at = ?2 WHERE id = ?3{in_scope}"),
            values,
        )?)
        .await
        .context("Failed to rename voice consent")?;
        self.get_consent(id, scope).await
    }

    /// Records the transcript check of the consent `id` if it is in `scope`.
    pub async fn set_consent_verification(
        &self,
        id: &str,
        status: &str,
        verification: &serde_json::Value,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<VoiceConsent>> {
        let db = self.db.connection().await?;
        let mut values: Vec<Value> = vec![
            status.into(),
            verification.to_string().into(),
            now_unix_millis_i64().into(),
            id.trim().into(),
        ];
        let in_scope = scope.and_condition("tenant_scope", &mut values);
        db.execute_raw(raw::statement(
            db,
            format!(
                "UPDATE voice_consents SET status = ?1, verification_json = ?2, updated_at = ?3 \
                 WHERE id = ?4{in_scope}"
            ),
            values,
        )?)
        .await
        .context("Failed to record voice consent verification")?;
        self.get_consent(id, scope).await
    }

    /// Deletes a consent in `scope` and its recording, and revokes every
    /// voice its tenant made with it (they stay listed, but `/v1/audio/speech`
    /// and Realtime refuse them). Returns whether the consent existed.
    pub async fn delete_consent(&self, id: &str, scope: &RecordScope) -> anyhow::Result<bool> {
        let Some(consent) = self.get_consent(id, scope).await? else {
            return Ok(false);
        };
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        // A voice is made only with a consent of its own tenant's, so the
        // revocation stays in the consent's scope.
        db.execute_raw(raw::statement(
            db,
            "UPDATE saved_voices SET permission_revoked_at = ?1, consent_status = 'revoked', \
             updated_at = ?1 WHERE consent_id = ?2 AND permission_revoked_at IS NULL \
             AND tenant_scope = ?3",
            vec![
                now.into(),
                consent.id.clone().into(),
                consent.tenant_scope.clone().into(),
            ],
        )?)
        .await
        .context("Failed to revoke the consent's voices")?;
        db.execute_raw(raw::statement(
            db,
            "DELETE FROM voice_consents WHERE id = ?1",
            vec![consent.id.into()],
        )?)
        .await
        .context("Failed to delete voice consent")?;
        delete_media_object(
            &self.media_storage,
            Some(&consent.recording_storage_path),
            tenant_media_metadata(&consent.tenant_scope),
        )
        .await?;
        Ok(true)
    }
}

const SAVED_VOICE_COLUMNS: &str = r#"
    id,
    created_at,
    updated_at,
    name,
    reference_text,
    audio_mime_type,
    audio_filename,
    source_route_kind,
    source_record_id,
    permission_scope,
    consent_status,
    allowed_uses_json,
    permission_provenance,
    permission_revoked_at,
    reference_language,
    consent_id,
    shared
"#;

/// ?1 search pattern (or NULL), ?2-?4 cursor (or NULL), ?5 limit
/// ([`SAVED_VOICE_PAGE_ORDER_SQL`]); a scope condition follows, binding ?6.
const SAVED_VOICE_PAGE_SQL: &str = r#"
    SELECT
        id,
        created_at,
        updated_at,
        name,
        reference_text,
        audio_mime_type,
        audio_filename,
        source_route_kind,
        source_record_id,
        permission_scope,
        consent_status,
        allowed_uses_json,
        permission_provenance,
        permission_revoked_at,
        reference_language,
        shared
    FROM saved_voices
    WHERE (
        ?1 IS NULL
        OR LOWER(name) LIKE LOWER(?1) ESCAPE '\'
        OR LOWER(reference_text) LIKE LOWER(?1) ESCAPE '\'
    )
    AND (
        ?2 IS NULL
        OR updated_at < ?2
        OR (
            updated_at = ?2
            AND (
                created_at < ?3
                OR (created_at = ?3 AND id < ?4)
            )
        )
    )
"#;

const SAVED_VOICE_PAGE_ORDER_SQL: &str = r#"
    ORDER BY updated_at DESC, created_at DESC, id DESC
    LIMIT ?5
"#;

async fn fetch_voice_without_audio(
    db: &sea_orm::DatabaseConnection,
    voice_id: &str,
    scope: &RecordScope,
) -> anyhow::Result<Option<SavedVoice>> {
    let mut values: Vec<Value> = vec![voice_id.into()];
    let usable = usable_by(scope, &mut values);
    let row = db
        .query_one_raw(raw::statement(
            db,
            format!("SELECT {SAVED_VOICE_COLUMNS} FROM saved_voices WHERE id = ?1{usable}"),
            values,
        )?)
        .await
        .context("Failed to load saved voice")?;
    row.as_ref().map(map_saved_voice).transpose()
}

fn map_saved_voice(row: &QueryResult) -> anyhow::Result<SavedVoice> {
    let source_route_raw: Option<String> = row.try_get_by_index(7)?;
    let allowed_uses_raw: String = row.try_get_by_index(11)?;
    Ok(SavedVoice {
        id: row.try_get_by_index(0)?,
        created_at: i64_to_u64(row.try_get_by_index(1)?),
        updated_at: i64_to_u64(row.try_get_by_index(2)?),
        name: row.try_get_by_index(3)?,
        reference_text: row.try_get_by_index(4)?,
        audio_mime_type: row.try_get_by_index(5)?,
        audio_filename: row.try_get_by_index(6)?,
        source_route_kind: source_route_raw
            .as_deref()
            .and_then(SavedVoiceSourceRouteKind::from_db_value),
        source_record_id: row.try_get_by_index(8)?,
        permission_scope: row.try_get_by_index(9)?,
        consent_status: row.try_get_by_index(10)?,
        allowed_uses: parse_allowed_uses(allowed_uses_raw.as_str()),
        permission_provenance: row.try_get_by_index(12)?,
        permission_revoked_at: row.try_get_by_index::<Option<i64>>(13)?.map(i64_to_u64),
        reference_language: row.try_get_by_index(14)?,
        consent_id: row.try_get_by_index(15)?,
        shared: row.try_get_by_index::<i64>(16)? != 0,
    })
}

fn map_saved_voice_summary(row: &QueryResult) -> anyhow::Result<SavedVoiceSummary> {
    let reference_text: String = row
        .try_get_by_index::<Option<String>>(4)?
        .unwrap_or_default();
    let source_route_raw: Option<String> = row.try_get_by_index(7)?;
    let allowed_uses_raw: String = row.try_get_by_index(11)?;

    Ok(SavedVoiceSummary {
        id: row.try_get_by_index(0)?,
        created_at: i64_to_u64(row.try_get_by_index(1)?),
        updated_at: i64_to_u64(row.try_get_by_index(2)?),
        name: row.try_get_by_index(3)?,
        reference_text_preview: reference_text_preview(reference_text.as_str()),
        reference_text_chars: reference_text.chars().count(),
        audio_mime_type: row.try_get_by_index(5)?,
        audio_filename: row.try_get_by_index(6)?,
        source_route_kind: source_route_raw
            .as_deref()
            .and_then(SavedVoiceSourceRouteKind::from_db_value),
        source_record_id: row.try_get_by_index(8)?,
        permission_scope: row.try_get_by_index(9)?,
        consent_status: row.try_get_by_index(10)?,
        allowed_uses: parse_allowed_uses(allowed_uses_raw.as_str()),
        permission_provenance: row.try_get_by_index(12)?,
        permission_revoked_at: row.try_get_by_index::<Option<i64>>(13)?.map(i64_to_u64),
        reference_language: row.try_get_by_index(14)?,
        shared: row.try_get_by_index::<i64>(15)? != 0,
    })
}

fn parse_allowed_uses(raw: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

fn sanitize_required_text(raw: &str, max_chars: usize, field_name: &str) -> anyhow::Result<String> {
    let normalized = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return Err(StoreError::invalid(format!("{field_name} cannot be empty")).into());
    }
    Ok(truncate_string(&normalized, max_chars))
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

fn sanitize_audio_mime_type(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "audio/wav".to_string()
    } else {
        truncate_string(trimmed, 80)
    }
}

fn reference_text_preview(content: &str) -> String {
    let normalized = content.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return "No reference text".to_string();
    }
    truncate_string(&normalized, 140)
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
    use crate::test_support::env_lock;
    use sea_orm::ConnectionTrait;

    fn setup_store() -> (tempfile::TempDir, SavedVoiceStore) {
        let temp_dir = tempfile::tempdir().expect("temp dir");
        let db_path = temp_dir.path().join("saved-voices.sqlite3");
        let media_dir = temp_dir.path().join("media");
        std::env::set_var("IZWI_DB_PATH", &db_path);
        std::env::set_var("IZWI_MEDIA_DIR", &media_dir);
        let store = SavedVoiceStore::initialize().expect("store");
        (temp_dir, store)
    }

    fn clear_env() {
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
    }

    /// DUR-F13: a duplicate name is a typed client error, found by the
    /// database's constraint kind rather than by its message text. Runs on
    /// PostgreSQL too when `IZWI_TEST_STORE_PG_URL` is set.
    #[tokio::test]
    async fn duplicate_name_is_a_typed_invalid_request() {
        let database = crate::db::test_database::TestDatabase::new().await;
        let media = tempfile::tempdir().expect("temp dir");
        let store = SavedVoiceStore::initialize_with_storage(
            database.database(),
            Arc::new(LocalMediaStorageProvider::new(media.path().to_path_buf())),
        );
        let local = TenantScope::anonymous();
        let voice = |name: &str| NewSavedVoice {
            name: name.to_string(),
            consent_id: None,
            permission_provenance: None,
            reference_text: Some("A calm reference sample".to_string()),
            reference_language: None,
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: None,
            audio_bytes: vec![1, 2, 3, 4],
            source_route_kind: None,
            source_record_id: None,
            shared: false,
        };
        store
            .create_voice(voice("Demo"), &local)
            .await
            .expect("first voice");
        let error = store
            .create_voice(voice("demo"), &local)
            .await
            .expect_err("names are unique regardless of case");
        assert!(
            crate::error::StoreError::find(&error).is_some(),
            "{error:#}"
        );
        let api = crate::error::store_api_error(error, "Saved voice storage error");
        assert_eq!(api.status, axum::http::StatusCode::BAD_REQUEST);
        assert!(api.message.contains("already exists"), "{}", api.message);
    }

    #[tokio::test]
    async fn a_voice_may_omit_its_transcript() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let local = TenantScope::anonymous();
        let voice = |name: &str, transcript: Option<&str>| NewSavedVoice {
            name: name.to_string(),
            consent_id: None,
            permission_provenance: None,
            reference_text: transcript.map(str::to_string),
            reference_language: None,
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: None,
            audio_bytes: vec![1, 2, 3, 4],
            source_route_kind: None,
            source_record_id: None,
            shared: false,
        };
        let without = store
            .create_voice(voice("Audio only", None), &local)
            .await
            .expect("a voice without a transcript");
        assert_eq!(without.reference_text, None);
        let blank = store
            .create_voice(voice("Blank", Some("   ")), &local)
            .await
            .expect("a blank transcript is none");
        assert_eq!(blank.reference_text, None);
        let read = store
            .get_voice(without.id.clone(), &RecordScope::anonymous())
            .await
            .expect("voice reads")
            .expect("voice exists");
        assert_eq!(read.reference_text, None);
        let (voices, _) = store
            .list_voices_page(10, None, None, &RecordScope::anonymous())
            .await
            .expect("voices list");
        let listed = voices
            .iter()
            .find(|voice| voice.id == without.id)
            .expect("listed");
        assert_eq!(listed.reference_text_preview, "No reference text");
        assert_eq!(listed.reference_text_chars, 0);
    }

    #[tokio::test]
    async fn creates_lists_reads_audio_and_deletes_voice() {
        let _guard = env_lock();
        let (_temp, store) = setup_store();
        let local = TenantScope::anonymous();

        let created = store
            .create_voice(
                NewSavedVoice {
                    name: "  Demo Voice ".to_string(),
                    consent_id: None,
                    permission_provenance: None,
                    reference_text: Some(" A calm reference sample ".to_string()),
                    reference_language: Some("hi".to_string()),
                    audio_mime_type: "audio/wav".to_string(),
                    audio_filename: Some("demo.wav".to_string()),
                    audio_bytes: vec![1, 2, 3, 4],
                    source_route_kind: Some(SavedVoiceSourceRouteKind::VoiceCloning),
                    source_record_id: Some("speech-1".to_string()),
                    shared: false,
                },
                &local,
            )
            .await
            .expect("voice should create");

        assert_eq!(created.name, "Demo Voice");
        assert_eq!(created.reference_language.as_deref(), Some("hi"));
        assert_eq!(
            created.source_route_kind,
            Some(SavedVoiceSourceRouteKind::VoiceCloning)
        );
        assert_eq!(created.permission_scope, "local_owner");
        assert_eq!(created.consent_status, "granted");
        assert_eq!(
            created.allowed_uses,
            vec!["local_tts".to_string(), "voice_clone_reference".to_string()]
        );
        assert_eq!(
            created.permission_provenance.as_deref(),
            Some("voice_cloning:speech-1")
        );
        assert!(created.permission_revoked_at.is_none());
        assert!(created.allows_local_tts_use());

        let audio = store
            .get_audio(created.id.clone(), &RecordScope::anonymous())
            .await
            .expect("audio should load")
            .expect("audio should exist");
        assert_eq!(audio.audio_bytes, vec![1, 2, 3, 4]);

        let (voices, cursor) = store
            .list_voices_page(10, None, None, &RecordScope::anonymous())
            .await
            .expect("voices should list");
        assert!(cursor.is_none());
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].name, "Demo Voice");
        assert_eq!(voices[0].reference_language.as_deref(), Some("hi"));
        assert_eq!(voices[0].permission_scope, "local_owner");
        assert!(voices[0]
            .allowed_uses
            .iter()
            .any(|allowed_use| allowed_use == "local_tts"));

        let db = store.db.connection().await.expect("db connection");
        let revoke_statement = raw::statement(
            db,
            "UPDATE saved_voices SET permission_revoked_at = 1 WHERE id = ?1",
            vec![created.id.clone().into()],
        )
        .expect("revoke statement");
        db.execute_raw(revoke_statement)
            .await
            .expect("voice permission should update");
        let revoked = store
            .get_voice(created.id.clone(), &RecordScope::anonymous())
            .await
            .expect("voice lookup should succeed")
            .expect("voice should exist");
        assert!(!revoked.allows_local_tts_use());
        assert_eq!(revoked.reference_language.as_deref(), Some("hi"));

        assert!(store
            .delete_voice(created.id.clone(), &RecordScope::anonymous())
            .await
            .expect("voice should delete"));
        assert!(store
            .get_voice(created.id, &RecordScope::anonymous())
            .await
            .expect("voice lookup should succeed")
            .is_none());

        clear_env();
    }

    fn store_on(
        database: &crate::db::test_database::TestDatabase,
        media: &std::path::Path,
    ) -> SavedVoiceStore {
        SavedVoiceStore::initialize_with_storage(
            database.database(),
            Arc::new(LocalMediaStorageProvider::new(media.to_path_buf())),
        )
    }

    fn new_voice(name: &str, shared: bool, consent_id: Option<&str>) -> NewSavedVoice {
        NewSavedVoice {
            name: name.to_string(),
            consent_id: consent_id.map(str::to_string),
            permission_provenance: None,
            reference_text: Some("A calm reference sample".to_string()),
            reference_language: None,
            audio_mime_type: "audio/wav".to_string(),
            audio_filename: None,
            audio_bytes: vec![1, 2, 3, 4],
            source_route_kind: None,
            source_record_id: None,
            shared,
        }
    }

    /// A voice's name is unique within its tenant only, a tenant reaches
    /// its own voices and the shared ones (its own name first), and only
    /// the owner deletes a voice. Runs on PostgreSQL too when
    /// `IZWI_TEST_STORE_PG_URL` is set.
    #[tokio::test]
    async fn voices_are_kept_per_tenant_and_shared_ones_reach_every_tenant() {
        let database = crate::db::test_database::TestDatabase::new().await;
        let media = tempfile::tempdir().expect("temp dir");
        let store = store_on(&database, media.path());
        let (a, b) = (TenantScope::for_tenant("a"), TenantScope::for_tenant("b"));
        let (in_a, in_b) = (
            RecordScope::Tenant(a.clone()),
            RecordScope::Tenant(b.clone()),
        );
        let admin = TenantScope::anonymous();

        let a_voice = store
            .create_voice(new_voice("Narrator", false, None), &a)
            .await
            .expect("a's voice");
        let b_voice = store
            .create_voice(new_voice("narrator", false, None), &b)
            .await
            .expect("another tenant may reuse the name");
        let error = store
            .create_voice(new_voice("NARRATOR", false, None), &a)
            .await
            .expect_err("a's name is taken within a");
        let api = crate::error::store_api_error(error, "Saved voice storage error");
        assert_eq!(api.status, axum::http::StatusCode::BAD_REQUEST);
        assert!(api.message.contains("already exists"), "{}", api.message);

        // By id, b reaches nothing of a's; an admin reaches it.
        assert!(store
            .get_voice(a_voice.id.clone(), &in_b)
            .await
            .unwrap()
            .is_none());
        assert!(store
            .get_audio(a_voice.id.clone(), &in_b)
            .await
            .unwrap()
            .is_none());
        assert!(!store.delete_voice(a_voice.id.clone(), &in_b).await.unwrap());
        assert!(store
            .get_voice(a_voice.id.clone(), &RecordScope::All)
            .await
            .unwrap()
            .is_some());
        assert!(store
            .get_audio(a_voice.id.clone(), &in_a)
            .await
            .unwrap()
            .is_some());
        // By name, each tenant finds its own.
        let found = |name: &'static str, own: TenantScope| {
            let store = store.clone();
            async move {
                store
                    .find_voice_by_name(name, &own)
                    .await
                    .unwrap()
                    .map(|voice| voice.id)
            }
        };
        assert_eq!(found("NARRATOR", b.clone()).await, Some(b_voice.id.clone()));
        assert_eq!(found("narrator", a.clone()).await, Some(a_voice.id.clone()));
        assert_eq!(found("narrator", TenantScope::for_tenant("c")).await, None);

        // A shared voice is listed to and usable by every tenant.
        let shared = store
            .create_voice(new_voice("Host", true, None), &admin)
            .await
            .expect("a shared voice");
        assert!(shared.shared);
        let (listed, _) = store.list_voices_page(10, None, None, &in_b).await.unwrap();
        let mut listed: Vec<_> = listed
            .iter()
            .map(|voice| (voice.id.clone(), voice.shared))
            .collect();
        listed.sort();
        let mut expected = vec![(shared.id.clone(), true), (b_voice.id.clone(), false)];
        expected.sort();
        assert_eq!(listed, expected);
        assert!(store
            .get_voice(shared.id.clone(), &in_b)
            .await
            .unwrap()
            .is_some());
        assert!(store
            .get_audio(shared.id.clone(), &in_b)
            .await
            .unwrap()
            .is_some());
        assert_eq!(found("host", b.clone()).await, Some(shared.id.clone()));
        // A tenant's own name wins over a shared one.
        let b_host = store
            .create_voice(new_voice("host", false, None), &b)
            .await
            .expect("b's own Host");
        assert_eq!(found("Host", b.clone()).await, Some(b_host.id.clone()));
        assert_eq!(found("Host", a.clone()).await, Some(shared.id.clone()));
        // Only its owner deletes a shared voice.
        assert!(!store.delete_voice(shared.id.clone(), &in_b).await.unwrap());
        assert!(store
            .get_voice(shared.id.clone(), &in_a)
            .await
            .unwrap()
            .is_some());
        assert!(store
            .delete_voice(shared.id.clone(), &RecordScope::Tenant(admin))
            .await
            .unwrap());
        assert!(store.get_voice(shared.id, &in_a).await.unwrap().is_none());
    }

    /// A consent belongs to its tenant, and deleting it revokes only that
    /// tenant's voices. Runs on PostgreSQL too when `IZWI_TEST_STORE_PG_URL`
    /// is set.
    #[tokio::test]
    async fn consents_are_kept_per_tenant() {
        let database = crate::db::test_database::TestDatabase::new().await;
        let media = tempfile::tempdir().expect("temp dir");
        let store = store_on(&database, media.path());
        let (a, b) = (TenantScope::for_tenant("a"), TenantScope::for_tenant("b"));
        let (in_a, in_b) = (
            RecordScope::Tenant(a.clone()),
            RecordScope::Tenant(b.clone()),
        );
        let consent = store
            .create_consent(
                NewVoiceConsent {
                    name: "Sam".to_string(),
                    language: "en".to_string(),
                    recording_bytes: vec![1, 2, 3, 4],
                    recording_mime_type: "audio/wav".to_string(),
                    recording_filename: None,
                },
                &a,
            )
            .await
            .expect("a's consent");
        assert_eq!(consent.tenant_scope, a.as_str());

        assert!(store
            .get_consent(&consent.id, &in_b)
            .await
            .unwrap()
            .is_none());
        assert!(store
            .get_consent(&consent.id, &RecordScope::All)
            .await
            .unwrap()
            .is_some());
        assert!(store
            .list_consents(None, 10, &in_b)
            .await
            .unwrap()
            .0
            .is_empty());
        assert_eq!(
            store.list_consents(None, 10, &in_a).await.unwrap().0.len(),
            1
        );
        assert!(store
            .list_consents(Some(&consent.id), 10, &in_b)
            .await
            .is_err());
        assert!(store
            .rename_consent(&consent.id, "Other", &in_b)
            .await
            .unwrap()
            .is_none());
        assert!(store
            .set_consent_verification(&consent.id, "verified", &serde_json::json!({}), &in_b)
            .await
            .unwrap()
            .is_none());
        assert!(!store.delete_consent(&consent.id, &in_b).await.unwrap());
        let kept = store
            .get_consent(&consent.id, &in_a)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (kept.name.as_str(), kept.status.as_str()),
            ("Sam", "recorded")
        );

        // A voice of b's that carries a's consent id (as an older release
        // allowed) is not a's to revoke.
        let a_voice = store
            .create_voice(new_voice("Sam", false, Some(&consent.id)), &a)
            .await
            .expect("a's voice");
        let b_voice = store
            .create_voice(new_voice("Sam", false, Some(&consent.id)), &b)
            .await
            .expect("b's voice");
        assert!(store.delete_consent(&consent.id, &in_a).await.unwrap());
        let a_voice = store.get_voice(a_voice.id, &in_a).await.unwrap().unwrap();
        assert!(!a_voice.allows_local_tts_use());
        let b_voice = store.get_voice(b_voice.id, &in_b).await.unwrap().unwrap();
        assert!(b_voice.allows_local_tts_use());
    }
}
