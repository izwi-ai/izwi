use crate::voice_defaults::{
    DEFAULT_VOICE_AGENT_SYSTEM_PROMPT, DEFAULT_VOICE_PROFILE_ID, DEFAULT_VOICE_PROFILE_NAME,
};
use crate::{current_timestamp_millis, raw, write_transaction_options};
use anyhow::Context;
use sea_orm::{ConnectionTrait, DatabaseConnection, DbBackend, Statement, TransactionTrait};
use std::collections::{BTreeMap, BTreeSet};

pub struct Migrator;

/// A database's schema: the application's, or the fleet coordination
/// store's claims table. Each has its own numbered migrations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schema {
    App,
    Fleet,
}

impl Schema {
    fn component(self) -> &'static str {
        match self {
            Self::App => "app",
            Self::Fleet => "fleet",
        }
    }

    /// Every migration, in the order it applies. A schema change is a new
    /// entry here; an applied migration's statements never change.
    fn migrations(self) -> &'static [(i64, &'static str)] {
        match self {
            // Version 1 is the schema every earlier unversioned release
            // created. Its statements are idempotent, so a database those
            // releases left behind upgrades by running it once.
            Self::App => &[
                (1, "baseline"),
                (2, "stage claim columns"),
                (3, "artifact cleanup quota"),
                (4, "media reference indexes"),
                (5, "diarization alignment and node ownership"),
                (6, "byte-ordered artifact publication keys"),
                (7, "chat message model and finish reason"),
                (8, "chat message reasoning time"),
                (9, "studio segment render state"),
                (
                    10,
                    "repair reasoning stored as summaries, titles and memories",
                ),
                (11, "voice session chat threads"),
                (12, "transcription translation target and keywords"),
                (13, "saved voices without a transcript"),
                (14, "saved voice reference language"),
                (15, "speech take codes, voices and parent"),
                (16, "voice consent recordings"),
                (17, "uploaded and server-written files"),
                (18, "batches and their finished lines"),
                (19, "transcription transcript style"),
                (20, "durable tenant scopes as digests"),
                (21, "record tenant scopes"),
                (22, "principals of deferred work"),
                (23, "record expiry and tenant operations"),
            ],
            Self::Fleet => &[
                (1, "fleet coordination"),
                (2, "drop the write-only worker observations"),
            ],
        }
    }
}

/// Which migrations have been applied, per schema component.
const SCHEMA_MIGRATIONS_DDL: &str = r#"
    CREATE TABLE IF NOT EXISTS schema_migrations (
        component TEXT NOT NULL,
        version INTEGER NOT NULL,
        name TEXT NOT NULL,
        applied_at INTEGER NOT NULL,
        PRIMARY KEY(component, version)
    );
"#;

impl Migrator {
    /// Bring the application schema up to date.
    pub async fn up(db: &DatabaseConnection) -> anyhow::Result<()> {
        Self::up_schema(db, Schema::App).await
    }

    /// Apply `schema`'s pending migrations in one transaction. PostgreSQL
    /// migrators on several nodes serialize on an advisory lock held to
    /// commit, and SQLite's immediate transaction holds the writer lock, so
    /// concurrent boots apply each migration exactly once.
    pub async fn up_schema(db: &DatabaseConnection, schema: Schema) -> anyhow::Result<()> {
        let backend = db.get_database_backend();
        let tx = db
            .begin_with_options(write_transaction_options())
            .await
            .context("Failed to start the migration transaction")?;
        if backend == DbBackend::Postgres {
            tx.execute_unprepared(
                "SELECT pg_advisory_xact_lock(hashtextextended('izwi.schema_migrations', 0))",
            )
            .await
            .context("Failed to take the migration lock")?;
        }
        tx.execute_unprepared(&dialect_ddl(backend, SCHEMA_MIGRATIONS_DDL))
            .await?;
        let applied = tx
            .query_all_raw(raw::statement(
                &tx,
                "SELECT version FROM schema_migrations WHERE component = ?1",
                vec![schema.component().into()],
            )?)
            .await?
            .iter()
            .map(|row| row.try_get_by_index::<i64>(0))
            .collect::<Result<BTreeSet<_>, _>>()?;
        for &(version, name) in schema.migrations() {
            if applied.contains(&version) {
                continue;
            }
            apply_migration(&tx, schema, version)
                .await
                .with_context(|| {
                    format!("{} migration {version} ({name}) failed", schema.component())
                })?;
            tx.execute_raw(raw::statement(
                &tx,
                "INSERT INTO schema_migrations (component, version, name, applied_at) VALUES (?1, ?2, ?3, ?4)",
                vec![
                    schema.component().into(),
                    version.into(),
                    name.into(),
                    current_timestamp_millis().into(),
                ],
            )?)
            .await?;
        }
        if schema == Schema::App {
            ensure_default_voice_profile(&tx).await?;
        }
        tx.commit()
            .await
            .context("Failed to commit the migration transaction")?;
        Ok(())
    }
}

async fn apply_migration<C: ConnectionTrait>(
    db: &C,
    schema: Schema,
    version: i64,
) -> anyhow::Result<()> {
    let backend = db.get_database_backend();
    match (schema, version) {
        (Schema::App, 1) => {
            let quota_usage_existed = table_has_column(db, "runtime_quota_usage", "used").await?;
            for statement in BASELINE_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
            for column in COMPATIBILITY_COLUMNS {
                ensure_column(db, column).await?;
            }
            for statement in POST_COMPATIBILITY_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
            if !quota_usage_existed {
                backfill_quota_usage(db).await?;
            }
        }
        (Schema::App, 2) => {
            for column in STAGE_CLAIM_COLUMNS {
                ensure_column(db, column).await?;
            }
            for statement in STAGE_CLAIM_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
        }
        (Schema::App, 3) => {
            for statement in ARTIFACT_CLEANUP_QUOTA_BACKFILL {
                db.execute_unprepared(statement).await?;
            }
        }
        (Schema::App, 4) => {
            for statement in MEDIA_REFERENCE_INDEXES {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
        }
        (Schema::App, 5) => {
            for column in ALIGNMENT_AND_OWNERSHIP_COLUMNS {
                ensure_column(db, column).await?;
            }
        }
        // SQLite already compares TEXT byte by byte (BINARY).
        (Schema::App, 6) => {
            if backend == DbBackend::Postgres {
                db.execute_unprepared(PUBLICATION_KEY_BYTE_ORDER).await?;
            }
        }
        (Schema::App, 7) => {
            for column in CHAT_MESSAGE_PROVENANCE_COLUMNS {
                ensure_column(db, column).await?;
            }
        }
        (Schema::App, 8) => {
            ensure_column(db, &CHAT_MESSAGE_REASONING_COLUMN).await?;
        }
        (Schema::App, 9) => {
            for column in STUDIO_SEGMENT_RENDER_COLUMNS {
                ensure_column(db, column).await?;
            }
        }
        (Schema::App, 10) => {
            for statement in REASONING_DATA_REPAIR {
                db.execute_unprepared(statement).await?;
            }
        }
        (Schema::App, 11) => {
            ensure_column(db, &CHAT_THREAD_VOICE_SESSION_COLUMN).await?;
            db.execute_unprepared(HIDE_LEGACY_VOICE_THREADS).await?;
        }
        (Schema::App, 12) => {
            for column in TRANSCRIPTION_TASK_COLUMNS {
                ensure_column(db, column).await?;
            }
        }
        (Schema::App, 14) => {
            ensure_column(db, &SAVED_VOICE_REFERENCE_LANGUAGE_COLUMN).await?;
        }
        (Schema::App, 15) => {
            for column in SPEECH_TAKE_COLUMNS {
                ensure_column(db, column).await?;
            }
        }
        (Schema::App, 16) => {
            for statement in VOICE_CONSENT_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
            ensure_column(db, &SAVED_VOICE_CONSENT_COLUMN).await?;
        }
        (Schema::App, 17) => {
            for statement in FILES_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
        }
        (Schema::App, 18) => {
            for statement in BATCHES_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
        }
        (Schema::App, 19) => {
            ensure_column(db, &TRANSCRIPTION_STYLE_COLUMN).await?;
        }
        (Schema::App, 20) => {
            rekey_durable_tenant_scopes(db).await?;
        }
        (Schema::App, 21) => {
            for table in RECORD_TENANT_SCOPE_TABLES {
                ensure_column(db, &record_tenant_scope_column(table)).await?;
            }
            ensure_column(db, &SAVED_VOICE_SHARED_COLUMN).await?;
            // Rows that already name their tenant keep it.
            repair_record_tenant_scopes(db).await?;
            fold_local_principal_singletons(db).await?;
            for statement in RECORD_TENANT_SCOPE_INDEXES {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
        }
        (Schema::App, 22) => {
            for column in DEFERRED_WORK_PRINCIPAL_COLUMNS {
                ensure_column(db, column).await?;
            }
        }
        (Schema::App, 23) => {
            for table in RECORD_TENANT_SCOPE_TABLES {
                ensure_column(db, &record_expiry_column(table)).await?;
                db.execute_unprepared(&record_expiry_index(table)).await?;
            }
            for statement in TENANT_OPERATIONS_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
        }
        (Schema::App, 13) => {
            if backend == DbBackend::Postgres {
                db.execute_unprepared(SAVED_VOICE_TRANSCRIPT_OPTIONAL)
                    .await?;
            } else {
                for statement in SQLITE_SAVED_VOICE_TRANSCRIPT_OPTIONAL {
                    db.execute_unprepared(statement).await?;
                }
            }
        }
        (Schema::Fleet, 1) => {
            for statement in FLEET_SCHEMA {
                db.execute_unprepared(&dialect_ddl(backend, statement))
                    .await?;
            }
        }
        // Gateways wrote every polled status here and nothing ever read it.
        (Schema::Fleet, 2) => {
            db.execute_unprepared("DROP TABLE IF EXISTS fleet_worker_observations")
                .await?;
        }
        _ => anyhow::bail!("Unknown {} migration {version}", schema.component()),
    }
    Ok(())
}

/// Translate the shared SQLite-flavored DDL into the target backend's
/// dialect. The schema is deliberately portable (TEXT/INTEGER/REAL, no
/// stored procedures); only three constructs need translation:
///
/// - `INTEGER` holds epoch-milli timestamps and counters, which overflow a
///   4-byte server INTEGER: promote to BIGINT.
/// - `REAL` maps to a 4-byte float on PostgreSQL: promote to DOUBLE
///   PRECISION so f64 values round-trip exactly.
/// - `COLLATE NOCASE` is a SQLite-only collation. The case-insensitive
///   uniqueness contract on `saved_voices.name` becomes a LOWER(name)
///   functional unique index on PostgreSQL; remaining occurrences are
///   dropped (server default collations are case-sensitive on PostgreSQL).
pub fn dialect_ddl(backend: DbBackend, sql: &str) -> String {
    match backend {
        DbBackend::Sqlite => sql.to_string(),
        DbBackend::Postgres => {
            let sql = sql
                .replace(
                    "ON saved_voices(name COLLATE NOCASE)",
                    "ON saved_voices(LOWER(name))",
                )
                .replace(
                    "ON saved_voices(tenant_scope, name COLLATE NOCASE)",
                    "ON saved_voices(tenant_scope, LOWER(name))",
                );
            let sql = replace_word(&sql, "COLLATE NOCASE", "");
            let sql = replace_word(&sql, "INTEGER", "BIGINT");
            replace_word(&sql, "REAL", "DOUBLE PRECISION")
        }
        _ => sql.to_string(),
    }
}

/// Replace whole-word occurrences of `word` with `replacement`, leaving
/// identifier substrings (for example `max_words`) and single-quoted SQL
/// string literals untouched.
fn replace_word(haystack: &str, word: &str, replacement: &str) -> String {
    let boundary = |byte: Option<&u8>| {
        byte.is_none_or(|candidate| !candidate.is_ascii_alphanumeric() && *candidate != b'_')
    };
    let bytes = haystack.as_bytes();
    let mut result = String::with_capacity(haystack.len());
    let mut segment_start = 0;
    let mut cursor = 0;
    let mut in_single_quote = false;
    while cursor < bytes.len() {
        if bytes[cursor] == b'\'' {
            let is_escaped_quote = in_single_quote && bytes.get(cursor + 1) == Some(&b'\'');
            in_single_quote = if is_escaped_quote {
                in_single_quote
            } else {
                !in_single_quote
            };
            cursor += if is_escaped_quote { 2 } else { 1 };
            continue;
        }
        if in_single_quote || bytes[cursor] >= 0x80 {
            cursor += 1;
            continue;
        }
        if haystack[cursor..].starts_with(word) {
            let end = cursor + word.len();
            let before = if cursor == 0 {
                None
            } else {
                Some(&bytes[cursor - 1])
            };
            let after = bytes.get(end);
            if boundary(before) && boundary(after) {
                result.push_str(&haystack[segment_start..cursor]);
                result.push_str(replacement);
                segment_start = end;
            }
            cursor = end;
            continue;
        }
        cursor += 1;
    }
    result.push_str(&haystack[segment_start..]);
    result
}

struct CompatibilityColumn {
    table: &'static str,
    column: &'static str,
    definition: &'static str,
}

const BASELINE_SCHEMA: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS runtime_admission_locks (id TEXT PRIMARY KEY, lock_value INTEGER NOT NULL DEFAULT 1);",
    r#"
    CREATE TABLE IF NOT EXISTS chat_threads (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        model_id TEXT NULL,
        system_prompt TEXT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS chat_messages (
        id TEXT PRIMARY KEY,
        thread_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('system', 'user', 'assistant')),
        content TEXT NOT NULL,
        content_parts TEXT NULL,
        created_at INTEGER NOT NULL,
        tokens_generated INTEGER NULL,
        generation_time_ms REAL NULL,
        FOREIGN KEY(thread_id) REFERENCES chat_threads(id) ON DELETE CASCADE
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_chat_threads_updated_at ON chat_threads(updated_at DESC, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_thread_created_at ON chat_messages(thread_id, created_at, id);",
    r#"
    CREATE TABLE IF NOT EXISTS voice_profiles (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        system_prompt TEXT NOT NULL,
        observational_memory_enabled INTEGER NOT NULL DEFAULT 1,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS voice_sessions (
        id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL,
        mode TEXT NOT NULL CHECK(mode IN ('modular', 'unified')),
        system_prompt TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        ended_at INTEGER NULL,
        FOREIGN KEY(profile_id) REFERENCES voice_profiles(id) ON DELETE CASCADE
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS voice_turns (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        utterance_id TEXT NOT NULL,
        utterance_seq INTEGER NOT NULL,
        mode TEXT NOT NULL CHECK(mode IN ('modular', 'unified')),
        status TEXT NOT NULL CHECK(status IN ('processing', 'ok', 'error', 'timeout', 'interrupted', 'no_input')),
        status_reason TEXT NULL,
        vad_end_reason TEXT NULL,
        user_text TEXT NULL,
        assistant_text TEXT NULL,
        assistant_raw_text TEXT NULL,
        language TEXT NULL,
        audio_duration_secs REAL NULL,
        asr_model_id TEXT NULL,
        text_model_id TEXT NULL,
        tts_model_id TEXT NULL,
        s2s_model_id TEXT NULL,
        speaker TEXT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        FOREIGN KEY(session_id) REFERENCES voice_sessions(id) ON DELETE CASCADE
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_voice_sessions_updated_at ON voice_sessions(updated_at DESC, created_at DESC);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_voice_turns_session_utterance ON voice_turns(session_id, utterance_seq);",
    "CREATE INDEX IF NOT EXISTS idx_voice_turns_session_created_at ON voice_turns(session_id, created_at ASC, id ASC);",
    r#"
    CREATE TABLE IF NOT EXISTS voice_observations (
        id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL,
        category TEXT NOT NULL,
        summary TEXT NOT NULL,
        canonical_summary TEXT NOT NULL,
        confidence REAL NOT NULL,
        source_turn_id TEXT NULL,
        source_user_text TEXT NULL,
        source_assistant_text TEXT NULL,
        times_seen INTEGER NOT NULL DEFAULT 1,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        forgotten_at INTEGER NULL,
        FOREIGN KEY(profile_id) REFERENCES voice_profiles(id) ON DELETE CASCADE
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_voice_observations_profile_updated_at ON voice_observations(profile_id, updated_at DESC, created_at DESC);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_voice_observations_profile_canonical_active ON voice_observations(profile_id, canonical_summary) WHERE forgotten_at IS NULL;",
    r#"
    CREATE TABLE IF NOT EXISTS onboarding_state (
        id TEXT PRIMARY KEY,
        completed_at INTEGER NULL,
        analytics_opt_in INTEGER NOT NULL DEFAULT 0
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS transcription_records (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        transcription_mode TEXT NOT NULL DEFAULT 'transcription',
        model_id TEXT NULL,
        aligner_model_id TEXT NULL,
        language TEXT NULL,
        processing_status TEXT NOT NULL DEFAULT 'ready',
        processing_error TEXT NULL,
        processing_progress_json TEXT NULL,
        runtime_stage_id TEXT NULL,
        runtime_attempt_token TEXT NULL,
        duration_secs REAL NULL,
        processing_time_ms REAL NOT NULL,
        rtf REAL NULL,
        audio_mime_type TEXT NOT NULL,
        audio_filename TEXT NULL,
        audio_storage_path TEXT NOT NULL,
        transcription TEXT NOT NULL,
        segments_json TEXT NOT NULL DEFAULT '[]',
        words_json TEXT NOT NULL DEFAULT '[]',
        speaker_attributed_text TEXT NULL,
        speaker_turns_json TEXT NOT NULL DEFAULT '[]',
        saa_status TEXT NOT NULL DEFAULT 'not_requested',
        saa_warnings_json TEXT NOT NULL DEFAULT '[]',
        summary_status TEXT NOT NULL DEFAULT 'not_requested',
        summary_model_id TEXT NULL,
        summary_text TEXT NULL,
        summary_error TEXT NULL,
        summary_updated_at INTEGER NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_transcription_records_created_at ON transcription_records(created_at DESC);",
    r#"
    CREATE TABLE IF NOT EXISTS diarization_records (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        model_id TEXT NULL,
        asr_model_id TEXT NULL,
        aligner_model_id TEXT NULL,
        llm_model_id TEXT NULL,
        processing_status TEXT NOT NULL DEFAULT 'ready',
        processing_error TEXT NULL,
        min_speakers INTEGER NULL,
        max_speakers INTEGER NULL,
        min_speech_duration_ms REAL NULL,
        min_silence_duration_ms REAL NULL,
        enable_llm_refinement INTEGER NOT NULL,
        processing_time_ms REAL NOT NULL,
        duration_secs REAL NULL,
        rtf REAL NULL,
        speaker_count INTEGER NOT NULL,
        alignment_coverage REAL NULL,
        unattributed_words INTEGER NOT NULL,
        llm_refined INTEGER NOT NULL,
        asr_text TEXT NOT NULL,
        raw_transcript TEXT NOT NULL,
        transcript TEXT NOT NULL,
        summary_status TEXT NOT NULL DEFAULT 'not_requested',
        summary_model_id TEXT NULL,
        summary_text TEXT NULL,
        summary_error TEXT NULL,
        summary_updated_at INTEGER NULL,
        segments_json TEXT NOT NULL,
        words_json TEXT NOT NULL,
        utterances_json TEXT NOT NULL,
        speaker_name_overrides_json TEXT NOT NULL DEFAULT '{}',
        audio_mime_type TEXT NOT NULL,
        audio_filename TEXT NULL,
        audio_storage_path TEXT NOT NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_diarization_records_created_at ON diarization_records(created_at DESC);",
    r#"
    CREATE TABLE IF NOT EXISTS speech_history_records (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        route_kind TEXT NOT NULL,
        processing_status TEXT NOT NULL DEFAULT 'ready',
        processing_error TEXT NULL,
        runtime_stage_id TEXT NULL,
        runtime_attempt_token TEXT NULL,
        model_id TEXT NULL,
        speaker TEXT NULL,
        language TEXT NULL,
        saved_voice_id TEXT NULL,
        speed REAL NULL,
        input_text TEXT NOT NULL,
        voice_description TEXT NULL,
        reference_text TEXT NULL,
        generation_time_ms REAL NOT NULL,
        audio_duration_secs REAL NULL,
        rtf REAL NULL,
        tokens_generated INTEGER NULL,
        audio_mime_type TEXT NOT NULL,
        audio_filename TEXT NULL,
        audio_storage_path TEXT NOT NULL,
        audio_media_asset_id TEXT NULL,
        audio_artifact_tenant TEXT NULL,
        stop_reason TEXT NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_speech_history_route_created_at ON speech_history_records(route_kind, created_at DESC);",
    r#"
    CREATE TABLE IF NOT EXISTS saved_voices (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        name TEXT NOT NULL COLLATE NOCASE,
        reference_text TEXT NOT NULL,
        audio_mime_type TEXT NOT NULL,
        audio_filename TEXT NULL,
        audio_storage_path TEXT NOT NULL,
        source_route_kind TEXT NULL,
        source_record_id TEXT NULL,
        permission_scope TEXT NOT NULL DEFAULT 'legacy_local',
        consent_status TEXT NOT NULL DEFAULT 'granted',
        allowed_uses_json TEXT NOT NULL DEFAULT '["local_tts","voice_clone_reference"]',
        permission_provenance TEXT NULL,
        permission_revoked_at INTEGER NULL
    );
    "#,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_saved_voices_name_nocase ON saved_voices(name COLLATE NOCASE);",
    "CREATE INDEX IF NOT EXISTS idx_saved_voices_updated_at ON saved_voices(updated_at DESC, created_at DESC);",
    r#"
    CREATE TABLE IF NOT EXISTS studio_projects (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        name TEXT NOT NULL,
        source_filename TEXT NULL,
        source_text TEXT NOT NULL,
        model_id TEXT NULL,
        voice_mode TEXT NOT NULL,
        speaker TEXT NULL,
        saved_voice_id TEXT NULL,
        speed REAL NULL
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS studio_project_segments (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        text TEXT NOT NULL,
        model_id TEXT NULL,
        voice_mode TEXT NULL,
        speaker TEXT NULL,
        saved_voice_id TEXT NULL,
        speech_record_id TEXT NULL,
        updated_at INTEGER NOT NULL,
        FOREIGN KEY(project_id) REFERENCES studio_projects(id) ON DELETE CASCADE
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS studio_project_folders (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        name TEXT NOT NULL,
        parent_id TEXT NULL,
        sort_order INTEGER NOT NULL DEFAULT 0
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS studio_project_meta (
        project_id TEXT PRIMARY KEY,
        folder_id TEXT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        default_export_format TEXT NOT NULL DEFAULT 'wav',
        last_render_job_id TEXT NULL,
        last_rendered_at INTEGER NULL,
        FOREIGN KEY(project_id) REFERENCES studio_projects(id) ON DELETE CASCADE,
        FOREIGN KEY(folder_id) REFERENCES studio_project_folders(id) ON DELETE SET NULL
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS studio_project_pronunciations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        source_text TEXT NOT NULL,
        replacement_text TEXT NOT NULL,
        locale TEXT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        FOREIGN KEY(project_id) REFERENCES studio_projects(id) ON DELETE CASCADE
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS studio_project_snapshots (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        label TEXT NULL,
        project_json TEXT NOT NULL,
        FOREIGN KEY(project_id) REFERENCES studio_projects(id) ON DELETE CASCADE
    );
    "#,
    r#"
    CREATE TABLE IF NOT EXISTS studio_project_render_jobs (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        status TEXT NOT NULL,
        error_message TEXT NULL,
        queued_segment_ids_json TEXT NOT NULL DEFAULT '[]',
        FOREIGN KEY(project_id) REFERENCES studio_projects(id) ON DELETE CASCADE
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_studio_projects_updated_at ON studio_projects(updated_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_segments_project_position ON studio_project_segments(project_id, position ASC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_folders_parent ON studio_project_folders(parent_id, sort_order ASC, updated_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_pronunciations_project ON studio_project_pronunciations(project_id, updated_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_snapshots_project ON studio_project_snapshots(project_id, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_render_jobs_project ON studio_project_render_jobs(project_id, created_at DESC, id DESC);",
    r#"
    CREATE TABLE IF NOT EXISTS media_assets (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        asset_kind TEXT NOT NULL,
        storage_namespace TEXT NOT NULL,
        storage_key TEXT NOT NULL,
        content_type TEXT NOT NULL,
        filename TEXT NULL,
        size_bytes INTEGER NOT NULL,
        sha256 TEXT NULL,
        duration_secs REAL NULL,
        sample_rate_hz INTEGER NULL,
        channel_count INTEGER NULL,
        peak_amplitude REAL NULL,
        rms_amplitude REAL NULL,
        source_asset_id TEXT NULL,
        canonical_profile_version TEXT NULL,
        scan_status TEXT NOT NULL DEFAULT 'not_scanned',
        retention_policy TEXT NOT NULL DEFAULT 'default',
        deleted_at INTEGER NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        FOREIGN KEY(source_asset_id) REFERENCES media_assets(id) ON DELETE RESTRICT
    );
    "#,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_media_assets_storage_key ON media_assets(storage_key);",
    "CREATE INDEX IF NOT EXISTS idx_media_assets_created_at ON media_assets(created_at DESC, id DESC);",
    r#"
    CREATE TABLE IF NOT EXISTS artifact_cleanup_intents (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        available_at INTEGER NOT NULL,
        storage_key TEXT NOT NULL UNIQUE,
        tenant_scope TEXT NOT NULL,
        reason TEXT NOT NULL CHECK(reason = 'artifact_deleted'),
        attempt_count INTEGER NOT NULL DEFAULT 0,
        last_error TEXT NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_artifact_cleanup_due ON artifact_cleanup_intents(available_at ASC, created_at ASC, id ASC);",
    r#"
    CREATE TABLE IF NOT EXISTS provider_write_reservations (
        write_id TEXT PRIMARY KEY,
        reservation_token TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        available_at INTEGER NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('reserved', 'stored', 'cleanup_pending', 'cleanup_claimed')),
        tenant_scope TEXT NOT NULL,
        storage_namespace TEXT NOT NULL,
        content_type TEXT NOT NULL,
        filename TEXT NULL,
        expected_size_bytes INTEGER NOT NULL,
        expected_sha256 TEXT NOT NULL,
        provider_request_json TEXT NULL,
        storage_key TEXT NULL,
        cleanup_claim_token TEXT NULL,
        cleanup_claim_expires_at INTEGER NULL,
        cleanup_attempt_count INTEGER NOT NULL DEFAULT 0,
        last_error TEXT NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_provider_write_cleanup_due ON provider_write_reservations(state, available_at ASC, expires_at ASC, created_at ASC, write_id ASC);",
    r#"
    CREATE TABLE IF NOT EXISTS text_assets (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        raw_text TEXT NOT NULL,
        normalized_text TEXT NOT NULL,
        language_hint TEXT NULL,
        character_count INTEGER NOT NULL,
        sha256 TEXT NULL,
        safety_status TEXT NOT NULL DEFAULT 'unchecked',
        retention_policy TEXT NOT NULL DEFAULT 'default',
        structure_json TEXT NOT NULL DEFAULT '{}'
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_text_assets_created_at ON text_assets(created_at DESC, id DESC);",
    r#"
    CREATE TABLE IF NOT EXISTS runtime_jobs (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        queued_at INTEGER NULL,
        started_at INTEGER NULL,
        finished_at INTEGER NULL,
        job_kind TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('created', 'queued', 'running', 'paused', 'retrying', 'postprocessing', 'completed', 'failed', 'cancelled', 'expired')),
        priority INTEGER NOT NULL DEFAULT 0,
        model_id TEXT NULL,
        capability TEXT NULL,
        route_record_kind TEXT NULL,
        route_record_id TEXT NULL,
        input_media_asset_id TEXT NULL,
        input_text_asset_id TEXT NULL,
        request_json TEXT NOT NULL DEFAULT '{}',
        model_snapshot_json TEXT NOT NULL DEFAULT '{}',
        progress_json TEXT NULL,
        error_code TEXT NULL,
        error_message TEXT NULL,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 1,
        retry_policy_json TEXT NOT NULL DEFAULT '{}',
        idempotency_key TEXT NULL,
        correlation_id TEXT NULL,
        cancellation_reason TEXT NULL,
        cancellation_state TEXT NULL,
        FOREIGN KEY(input_media_asset_id) REFERENCES media_assets(id) ON DELETE SET NULL,
        FOREIGN KEY(input_text_asset_id) REFERENCES text_assets(id) ON DELETE SET NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_runtime_jobs_status_priority ON runtime_jobs(status, priority DESC, created_at ASC);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_jobs_route_record ON runtime_jobs(route_record_kind, route_record_id);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_jobs_idempotency_key ON runtime_jobs(idempotency_key);",
    r#"
    CREATE TABLE IF NOT EXISTS job_stages (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        sequence INTEGER NOT NULL,
        stage_kind TEXT NOT NULL,
        queue_class TEXT NOT NULL DEFAULT 'batch',
        resource_hints_json TEXT NOT NULL DEFAULT '{"version":1}',
        resource_target TEXT NOT NULL DEFAULT 'any',
        required_backend TEXT NULL,
        required_device_class TEXT NULL,
        min_resource_memory_bytes INTEGER NULL,
        resource_concurrency_weight INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL CHECK(status IN ('created', 'queued', 'running', 'paused', 'retrying', 'postprocessing', 'completed', 'failed', 'cancelled', 'expired', 'skipped')),
        capability TEXT NULL,
        model_id TEXT NULL,
        worker_id TEXT NULL,
        lease_expires_at INTEGER NULL,
        available_at INTEGER NULL,
        attempt_token TEXT NULL,
        attempt_count INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 1,
        input_artifact_ids_json TEXT NOT NULL DEFAULT '[]',
        output_artifact_ids_json TEXT NOT NULL DEFAULT '[]',
        progress_json TEXT NULL,
        started_at INTEGER NULL,
        finished_at INTEGER NULL,
        error_code TEXT NULL,
        error_message TEXT NULL,
        cancellation_state TEXT NULL,
        FOREIGN KEY(job_id) REFERENCES runtime_jobs(id) ON DELETE CASCADE
    );
    "#,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_job_stages_job_sequence ON job_stages(job_id, sequence);",
    "CREATE INDEX IF NOT EXISTS idx_job_stages_status_lease ON job_stages(status, lease_expires_at, sequence);",
    r#"
    CREATE TABLE IF NOT EXISTS runtime_artifacts (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        stage_id TEXT NULL,
        producer_attempt_count INTEGER NULL,
        producer_attempt_token TEXT NULL,
        publication_key TEXT NULL,
        created_at INTEGER NOT NULL,
        artifact_kind TEXT NOT NULL,
        artifact_role TEXT NOT NULL,
        media_asset_id TEXT NULL,
        text_asset_id TEXT NULL,
        storage_key TEXT NULL,
        content_type TEXT NULL,
        filename TEXT NULL,
        size_bytes INTEGER NULL,
        sha256 TEXT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        retention_policy TEXT NOT NULL DEFAULT 'default',
        FOREIGN KEY(job_id) REFERENCES runtime_jobs(id) ON DELETE CASCADE,
        FOREIGN KEY(stage_id) REFERENCES job_stages(id) ON DELETE SET NULL,
        FOREIGN KEY(media_asset_id) REFERENCES media_assets(id) ON DELETE SET NULL,
        FOREIGN KEY(text_asset_id) REFERENCES text_assets(id) ON DELETE SET NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_runtime_artifacts_job_role ON runtime_artifacts(job_id, artifact_role, created_at ASC);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_artifacts_stage ON runtime_artifacts(stage_id);",
    r#"
    CREATE TABLE IF NOT EXISTS idempotency_keys (
        operation TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NULL,
        request_hash TEXT NOT NULL,
        response_json TEXT NULL,
        runtime_job_id TEXT NULL,
        conflict_message TEXT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY(operation, idempotency_key),
        FOREIGN KEY(runtime_job_id) REFERENCES runtime_jobs(id) ON DELETE SET NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_idempotency_keys_runtime_job ON idempotency_keys(runtime_job_id);",
    // Version two deliberately uses a new table instead of rewriting the legacy
    // primary key in place. Existing installations retain their local-only
    // records while new callers get tenant-scoped reservation semantics.
    r#"
    CREATE TABLE IF NOT EXISTS durable_idempotency_keys_v2 (
        tenant_scope TEXT NOT NULL,
        operation TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        digest_version INTEGER NOT NULL,
        request_digest TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('reserved', 'committed')),
        reservation_token TEXT NOT NULL,
        runtime_job_id TEXT NULL,
        response_json TEXT NULL,
        PRIMARY KEY(tenant_scope, operation, idempotency_key),
        FOREIGN KEY(runtime_job_id) REFERENCES runtime_jobs(id) ON DELETE SET NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_durable_idempotency_v2_expiry ON durable_idempotency_keys_v2(expires_at ASC, created_at ASC, tenant_scope ASC, operation ASC, idempotency_key ASC);",
    "CREATE INDEX IF NOT EXISTS idx_durable_idempotency_v2_runtime_job ON durable_idempotency_keys_v2(runtime_job_id);",
    r#"
    CREATE TABLE IF NOT EXISTS runtime_worker_heartbeats (
        worker_id TEXT PRIMARY KEY,
        started_at INTEGER NOT NULL,
        last_heartbeat_at INTEGER NOT NULL,
        status TEXT NOT NULL,
        queue_names_json TEXT NOT NULL DEFAULT '[]',
        instance_id TEXT NOT NULL DEFAULT '',
        registration_version INTEGER NOT NULL DEFAULT 1,
        registration_json TEXT NOT NULL DEFAULT '{}',
        heartbeat_version INTEGER NOT NULL DEFAULT 1,
        available_slots INTEGER NOT NULL DEFAULT 0,
        heartbeat_details_json TEXT NOT NULL DEFAULT '{}',
        current_job_id TEXT NULL,
        current_stage_id TEXT NULL,
        diagnostic_json TEXT NOT NULL DEFAULT '{}',
        FOREIGN KEY(current_job_id) REFERENCES runtime_jobs(id) ON DELETE SET NULL,
        FOREIGN KEY(current_stage_id) REFERENCES job_stages(id) ON DELETE SET NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_runtime_worker_heartbeats_last ON runtime_worker_heartbeats(last_heartbeat_at DESC);",
    // DS0.5 scoped credentials: only salted HMAC digests of gateway API keys
    // are persisted here; key material lives exclusively in env:/file: refs.
    r#"
    CREATE TABLE IF NOT EXISTS gateway_principal_keys (
        principal_id TEXT PRIMARY KEY,
        roles_json TEXT NOT NULL,
        tenant_id TEXT NULL,
        key_salt TEXT NOT NULL,
        key_hash TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    "#,
];

const POST_COMPATIBILITY_SCHEMA: &[&str] = &[
    "CREATE INDEX IF NOT EXISTS idx_job_stages_claim_ready ON job_stages(status, available_at, lease_expires_at, sequence);",
    "UPDATE job_stages SET queue_class = CASE WHEN stage_kind IN ('asr_transcribe', 'asr_infer') THEN 'batch_asr' WHEN stage_kind IN ('tts_synthesize', 'tts_generate') THEN 'batch_tts' WHEN stage_kind IN ('diarization', 'diarization_segment') THEN 'diarization' WHEN stage_kind IN ('export', 'encode', 'notify') THEN 'export' WHEN stage_kind IN ('evaluation', 'evaluate') THEN 'evaluation' ELSE queue_class END WHERE queue_class = 'batch';",
    "CREATE INDEX IF NOT EXISTS idx_job_stages_queue_claim_ready ON job_stages(queue_class, status, available_at, lease_expires_at, sequence);",
    "CREATE INDEX IF NOT EXISTS idx_job_stages_queue_resources ON job_stages(queue_class, resource_target, required_backend, required_device_class, min_resource_memory_bytes, resource_concurrency_weight, status);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_runtime_artifacts_attempt_publication ON runtime_artifacts(stage_id, producer_attempt_token, publication_key);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_media_assets_source_profile ON media_assets(source_asset_id, canonical_profile_version);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_speech_history_audio_media_asset ON speech_history_records(audio_media_asset_id);",
    // Per-tenant and global (`scope = ''`) record counts for bounded tables,
    // kept by the transactions that insert and delete those records.
    r#"
    CREATE TABLE IF NOT EXISTS runtime_quota_usage (
        quota_kind TEXT NOT NULL,
        scope TEXT NOT NULL,
        used INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(quota_kind, scope)
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_durable_idempotency_v2_tenant_expiry ON durable_idempotency_keys_v2(tenant_scope, expires_at ASC);",
    // Bounded scans for retention, replay GC and reconciliation.
    "CREATE INDEX IF NOT EXISTS idx_runtime_jobs_status_updated ON runtime_jobs(status, updated_at ASC);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_jobs_replay_sweep ON runtime_jobs(replay_swept_at, updated_at ASC);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_artifacts_job_publication ON runtime_artifacts(job_id, publication_key);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_artifacts_media_asset ON runtime_artifacts(media_asset_id);",
    "CREATE INDEX IF NOT EXISTS idx_media_assets_retention ON media_assets(retention_policy, deleted_at, created_at ASC);",
    "CREATE INDEX IF NOT EXISTS idx_media_assets_deleted ON media_assets(deleted_at ASC);",
    "CREATE INDEX IF NOT EXISTS idx_idempotency_keys_created ON idempotency_keys(created_at ASC);",
];

/// The fleet coordination store as migration 1 created it: worker
/// observations (dropped by migration 2) and capacity claims shared by the
/// gateways of one fleet. Releases before versioned migrations created
/// these tables in every application database too.
const FLEET_SCHEMA: &[&str] = &[
    r#"
    CREATE TABLE IF NOT EXISTS fleet_worker_observations (
        worker_id TEXT PRIMARY KEY,
        node_id TEXT NOT NULL,
        incarnation_id TEXT NOT NULL,
        status_sequence INTEGER NOT NULL,
        process_state TEXT NOT NULL,
        available_admission_credits INTEGER NOT NULL,
        active_invocations INTEGER NOT NULL,
        deployments_json TEXT NOT NULL,
        observed_at INTEGER NOT NULL,
        observer_gateway_id TEXT NOT NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_fleet_worker_observations_observed ON fleet_worker_observations(observed_at ASC);",
    r#"
    CREATE TABLE IF NOT EXISTS fleet_capacity_claims (
        claim_id TEXT PRIMARY KEY,
        worker_id TEXT NOT NULL,
        incarnation_id TEXT NOT NULL,
        gateway_id TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_fleet_capacity_claims_worker ON fleet_capacity_claims(worker_id ASC, expires_at ASC);",
];

/// App migration 2: the claim filters on the stage's resource-hints version
/// in SQL (every stage written before it is version 1), and a partial index
/// keeps the claim scan to claimable stages rather than the history.
const STAGE_CLAIM_COLUMNS: &[CompatibilityColumn] = &[CompatibilityColumn {
    table: "job_stages",
    column: "resource_hints_version",
    definition: "INTEGER NOT NULL DEFAULT 1",
}];

const STAGE_CLAIM_SCHEMA: &[&str] = &[
    "CREATE INDEX IF NOT EXISTS idx_job_stages_claimable ON job_stages(queue_class, available_at) WHERE status IN ('queued', 'retrying');",
];

/// Seed quota usage from the records that exist when the usage table is
/// first created. Later changes are counted in the record transactions.
const QUOTA_USAGE_BACKFILL: &[&str] = &[
    "INSERT INTO runtime_quota_usage (quota_kind, scope, used) SELECT 'durable_idempotency', tenant_scope, COUNT(*) FROM durable_idempotency_keys_v2 WHERE 1 = 1 GROUP BY tenant_scope ON CONFLICT (quota_kind, scope) DO NOTHING",
    "INSERT INTO runtime_quota_usage (quota_kind, scope, used) SELECT 'durable_idempotency', '', COUNT(*) FROM durable_idempotency_keys_v2 WHERE 1 = 1 ON CONFLICT (quota_kind, scope) DO NOTHING",
    "INSERT INTO runtime_quota_usage (quota_kind, scope, used) SELECT 'provider_write', tenant_scope, COUNT(*) FROM provider_write_reservations WHERE 1 = 1 GROUP BY tenant_scope ON CONFLICT (quota_kind, scope) DO NOTHING",
    "INSERT INTO runtime_quota_usage (quota_kind, scope, used) SELECT 'provider_write', '', COUNT(*) FROM provider_write_reservations WHERE 1 = 1 ON CONFLICT (quota_kind, scope) DO NOTHING",
];

/// Migration 20: durable idempotency keys and their per-tenant counts move
/// from the readable principal namespace (`tenant:<id>`,
/// `principal:local-anonymous`) to the digest every other durable store keys
/// a tenant by ([`izwi_hooks::TenantScope`]). Only values with a `:` change,
/// so running it again changes nothing. Where two old scopes name one tenant
/// (its direct scope and a gateway's nested one) and both hold the same key,
/// the row already moved wins; the counts are recounted from the rows.
async fn rekey_durable_tenant_scopes<C: ConnectionTrait>(db: &C) -> anyhow::Result<()> {
    let rows = db
        .query_all_raw(raw::statement(
            db,
            "SELECT DISTINCT tenant_scope FROM durable_idempotency_keys_v2 WHERE tenant_scope LIKE ?1",
            vec!["%:%".into()],
        )?)
        .await?;
    for row in rows {
        let old: String = row.try_get("", "tenant_scope")?;
        let new = rekeyed_tenant_scope(&old);
        db.execute_raw(raw::statement(
            db,
            "UPDATE durable_idempotency_keys_v2 SET tenant_scope = ?1 WHERE tenant_scope = ?2 \
             AND NOT EXISTS (SELECT 1 FROM durable_idempotency_keys_v2 AS kept \
             WHERE kept.tenant_scope = ?1 AND kept.operation = durable_idempotency_keys_v2.operation \
             AND kept.idempotency_key = durable_idempotency_keys_v2.idempotency_key)",
            vec![new.as_str().into(), old.as_str().into()],
        )?)
        .await?;
        db.execute_raw(raw::statement(
            db,
            "DELETE FROM durable_idempotency_keys_v2 WHERE tenant_scope = ?1",
            vec![old.as_str().into()],
        )?)
        .await?;
    }
    db.execute_unprepared(
        "DELETE FROM runtime_quota_usage WHERE quota_kind = 'durable_idempotency'",
    )
    .await?;
    for statement in &QUOTA_USAGE_BACKFILL[..2] {
        db.execute_unprepared(statement).await?;
    }
    Ok(())
}

/// Migration 21: every table of first-party records gains the scope of the
/// tenant that owns each row ([`izwi_hooks::TenantScope`]). Rows written
/// before records had an owner belong to the local anonymous principal, so a
/// single-user install keeps seeing all of them.
pub const RECORD_TENANT_SCOPE_TABLES: &[&str] = &[
    "chat_threads",
    "chat_messages",
    "voice_profiles",
    "voice_sessions",
    "voice_turns",
    "voice_observations",
    "onboarding_state",
    "transcription_records",
    "diarization_records",
    "speech_history_records",
    "saved_voices",
    "voice_consents",
    "studio_projects",
    "studio_project_segments",
    "studio_project_folders",
    "studio_project_meta",
    "studio_project_pronunciations",
    "studio_project_snapshots",
    "studio_project_render_jobs",
    "media_assets",
    "text_assets",
    "runtime_jobs",
];

fn record_tenant_scope_column(table: &'static str) -> CompatibilityColumn {
    CompatibilityColumn {
        table,
        column: "tenant_scope",
        definition: "TEXT NOT NULL DEFAULT 'anonymous'",
    }
}

/// Migration 21: an operator's voice every tenant may use.
const SAVED_VOICE_SHARED_COLUMN: CompatibilityColumn = CompatibilityColumn {
    table: "saved_voices",
    column: "shared",
    definition: "INTEGER NOT NULL DEFAULT 0",
};

/// Migration 22: who created work that runs later (`{id, tenant_id,
/// roles}` as JSON), so what it uses is reported for them. Rows written
/// before it have none.
const DEFERRED_WORK_PRINCIPAL_COLUMNS: &[CompatibilityColumn] = &[
    CompatibilityColumn {
        table: "api_batches",
        column: "principal_json",
        definition: "TEXT",
    },
    CompatibilityColumn {
        table: "studio_project_render_jobs",
        column: "principal_json",
        definition: "TEXT",
    },
];

/// Migration 23: when a record expires, as epoch milliseconds; `NULL`
/// (every row before it, and every row the data governance hook gives no
/// retention days) never expires.
fn record_expiry_column(table: &'static str) -> CompatibilityColumn {
    CompatibilityColumn {
        table,
        column: "expires_at",
        definition: "INTEGER NULL",
    }
}

/// Migration 23: the retention sweep finds expired rows without scanning
/// the rows that never expire.
fn record_expiry_index(table: &str) -> String {
    format!(
        "CREATE INDEX IF NOT EXISTS idx_{table}_expires_at ON {table}(expires_at) WHERE expires_at IS NOT NULL"
    )
}

/// Migration 23: an admin's purge, export or reassignment of one tenant's
/// records, which a worker runs family by family under a lease
/// (`owner_node_id` until `lease_expires_at`). `counts_json` holds each
/// family's progress, saved after every batch, so a crash resumes where it
/// stopped. An export's archive (`archive_key`, a media object) and the
/// operation expire at `expires_at`. Its own table rather than a durable job
/// kind: an older binary fails to map a job kind it does not know.
const TENANT_OPERATIONS_SCHEMA: &[&str] = &[
    r#"
    CREATE TABLE IF NOT EXISTS tenant_operations (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        tenant_scope TEXT NOT NULL,
        target_scope TEXT NULL,
        tenant_id TEXT NULL,
        families_json TEXT NOT NULL,
        dry_run INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        counts_json TEXT NOT NULL DEFAULT '{}',
        archive_key TEXT NULL,
        error TEXT NULL,
        requested_by_json TEXT NULL,
        owner_node_id TEXT NULL,
        lease_expires_at INTEGER NULL,
        cancel_requested_at INTEGER NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        finished_at INTEGER NULL,
        expires_at INTEGER NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_tenant_operations_status ON tenant_operations(status, created_at);",
    "CREATE INDEX IF NOT EXISTS idx_tenant_operations_tenant ON tenant_operations(tenant_scope, kind, status);",
    "CREATE INDEX IF NOT EXISTS idx_tenant_operations_expires_at ON tenant_operations(expires_at) WHERE expires_at IS NOT NULL;",
];

/// Migration 21: lists filter by tenant first, in the order each lists in;
/// child rows are found through their parent and need the scope only to be
/// purged. A saved voice's name is unique within its tenant, and a tenant
/// has one voice profile and one onboarding state.
const RECORD_TENANT_SCOPE_INDEXES: &[&str] = &[
    "CREATE INDEX IF NOT EXISTS idx_chat_threads_tenant_updated ON chat_threads(tenant_scope, updated_at DESC, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_tenant ON chat_messages(tenant_scope);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_voice_profiles_tenant ON voice_profiles(tenant_scope);",
    "CREATE INDEX IF NOT EXISTS idx_voice_sessions_tenant_updated ON voice_sessions(tenant_scope, updated_at DESC, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_voice_turns_tenant ON voice_turns(tenant_scope);",
    "CREATE INDEX IF NOT EXISTS idx_voice_observations_tenant ON voice_observations(tenant_scope);",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_onboarding_state_tenant ON onboarding_state(tenant_scope);",
    "CREATE INDEX IF NOT EXISTS idx_transcription_records_tenant_created ON transcription_records(tenant_scope, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_diarization_records_tenant_created ON diarization_records(tenant_scope, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_speech_history_tenant_route_created ON speech_history_records(tenant_scope, route_kind, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_saved_voices_tenant_updated ON saved_voices(tenant_scope, updated_at DESC, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_saved_voices_shared ON saved_voices(shared, updated_at DESC);",
    "DROP INDEX IF EXISTS idx_saved_voices_name_nocase;",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_saved_voices_tenant_name_nocase ON saved_voices(tenant_scope, name COLLATE NOCASE);",
    "CREATE INDEX IF NOT EXISTS idx_voice_consents_tenant_created ON voice_consents(tenant_scope, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_projects_tenant_updated ON studio_projects(tenant_scope, updated_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_segments_tenant ON studio_project_segments(tenant_scope);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_folders_tenant ON studio_project_folders(tenant_scope, parent_id, sort_order);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_meta_tenant ON studio_project_meta(tenant_scope);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_pronunciations_tenant ON studio_project_pronunciations(tenant_scope);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_snapshots_tenant ON studio_project_snapshots(tenant_scope);",
    "CREATE INDEX IF NOT EXISTS idx_studio_project_render_jobs_tenant ON studio_project_render_jobs(tenant_scope, status, created_at);",
    "CREATE INDEX IF NOT EXISTS idx_media_assets_tenant_created ON media_assets(tenant_scope, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_text_assets_tenant_created ON text_assets(tenant_scope, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_runtime_jobs_tenant ON runtime_jobs(tenant_scope, created_at DESC);",
];

/// Migration 21: a tenant has one voice profile and one onboarding state,
/// but a database from before records had an owner can hold rows besides
/// the ones the stores read (`voice_profile_default` and `default`), left by
/// development builds. Every such row lands in `anonymous`, so the local
/// principal keeps the rows it always used. Sessions of another profile were
/// listed beside its own and move to its profile; the other rows, which
/// nothing read, are removed, with that profile's observations.
async fn fold_local_principal_singletons<C: ConnectionTrait>(db: &C) -> anyhow::Result<()> {
    use izwi_hooks::ANONYMOUS_TENANT_SCOPE;

    // The profile sessions move to, on a database that never seeded it.
    ensure_default_voice_profile(db).await?;
    let other_profiles = "SELECT id FROM voice_profiles WHERE tenant_scope = ?1 AND id <> ?2";
    for sql in [
        format!("UPDATE voice_sessions SET profile_id = ?2 WHERE profile_id IN ({other_profiles})"),
        format!("DELETE FROM voice_observations WHERE profile_id IN ({other_profiles})"),
        "DELETE FROM voice_profiles WHERE tenant_scope = ?1 AND id <> ?2".to_string(),
    ] {
        db.execute_raw(raw::statement(
            db,
            sql,
            vec![
                ANONYMOUS_TENANT_SCOPE.into(),
                DEFAULT_VOICE_PROFILE_ID.into(),
            ],
        )?)
        .await?;
    }
    db.execute_raw(raw::statement(
        db,
        "DELETE FROM onboarding_state WHERE tenant_scope = ?1 AND id <> 'default'",
        vec![ANONYMOUS_TENANT_SCOPE.into()],
    )?)
    .await?;
    Ok(())
}

/// Rows a tenant-scope repair moved out of `anonymous`, by table.
pub type RecordTenantScopeRepair = BTreeMap<&'static str, u64>;

/// Give each row still in `anonymous` the tenant it already names, and
/// count the rows each table moved. Durable jobs take the tenant their
/// request's `tenant_key` names (or a speech job's admission tenant),
/// artifacts the tenant in their metadata, and the speech records,
/// transcriptions, text and input media a durable job wrote take that
/// job's. A value that is not a scope leaves its row with the local
/// principal, so one malformed row fails nothing. Only `anonymous` rows
/// change, so running it again moves nothing.
///
/// Migration 21 runs it once, when it adds the column. A node of an earlier
/// release that writes to the same database afterwards stores every row in
/// `anonymous`; run it again (`POST /v1/admin/tenant-scopes/repair`) to
/// place the rows such a node wrote that name their tenant.
pub async fn repair_record_tenant_scopes<C: ConnectionTrait>(
    db: &C,
) -> anyhow::Result<RecordTenantScopeRepair> {
    use izwi_hooks::{TenantScope, ANONYMOUS_TENANT_SCOPE};

    let mut moved = RecordTenantScopeRepair::new();
    moved.insert("runtime_jobs", 0);
    for (table, _) in RECORD_TENANT_SCOPE_BACKFILL {
        moved.insert(*table, 0);
    }

    // Durable jobs: `request_json.tenant_key` (32 bytes) or the admission
    // tenant of a speech job.
    let jobs = db
        .query_all_raw(raw::statement(
            db,
            "SELECT id, request_json, admission_tenant FROM runtime_jobs WHERE tenant_scope = ?1",
            vec![ANONYMOUS_TENANT_SCOPE.into()],
        )?)
        .await?;
    for job in jobs {
        let id: String = job.try_get("", "id")?;
        let request: Option<String> = job.try_get("", "request_json").ok();
        let admission: Option<String> = job.try_get("", "admission_tenant").ok().flatten();
        let scope = request
            .as_deref()
            .and_then(tenant_key_scope)
            .or_else(|| admission.as_deref().and_then(TenantScope::parse));
        if let Some(scope) = scope.filter(|scope| !scope.is_anonymous()) {
            let result = db
                .execute_raw(raw::statement(
                    db,
                    "UPDATE runtime_jobs SET tenant_scope = ?1 WHERE id = ?2 AND tenant_scope = ?3",
                    vec![
                        scope.as_str().into(),
                        id.into(),
                        ANONYMOUS_TENANT_SCOPE.into(),
                    ],
                )?)
                .await?;
            *moved.entry("runtime_jobs").or_default() += result.rows_affected();
        }
    }

    // Artifacts: `metadata_json.artifact_store.tenant_id`.
    let artifacts = db
        .query_all_raw(raw::statement(
            db,
            "SELECT id, metadata_json FROM media_assets WHERE asset_kind = ?1 AND tenant_scope = ?2",
            vec!["opaque_artifact".into(), ANONYMOUS_TENANT_SCOPE.into()],
        )?)
        .await?;
    for artifact in artifacts {
        let id: String = artifact.try_get("", "id")?;
        let metadata: Option<String> = artifact.try_get("", "metadata_json").ok();
        let scope = metadata.as_deref().and_then(|metadata| {
            let value: serde_json::Value = serde_json::from_str(metadata).ok()?;
            TenantScope::parse(value.pointer("/artifact_store/tenant_id")?.as_str()?)
        });
        if let Some(scope) = scope.filter(|scope| !scope.is_anonymous()) {
            let result = db
                .execute_raw(raw::statement(
                    db,
                    "UPDATE media_assets SET tenant_scope = ?1 WHERE id = ?2 AND tenant_scope = ?3",
                    vec![
                        scope.as_str().into(),
                        id.into(),
                        ANONYMOUS_TENANT_SCOPE.into(),
                    ],
                )?)
                .await?;
            *moved.entry("media_assets").or_default() += result.rows_affected();
        }
    }

    for (table, statement) in RECORD_TENANT_SCOPE_BACKFILL {
        let result = db.execute_unprepared(statement).await?;
        *moved.entry(*table).or_default() += result.rows_affected();
    }
    Ok(moved)
}

/// The scope a durable request's `tenant_key` (32 bytes, as a JSON array or
/// hex string) names; `None` when it names none.
fn tenant_key_scope(request_json: &str) -> Option<izwi_hooks::TenantScope> {
    let request: serde_json::Value = serde_json::from_str(request_json).ok()?;
    let key = request.get("tenant_key")?;
    if let Some(hex_key) = key.as_str() {
        return izwi_hooks::TenantScope::parse(hex_key);
    }
    let bytes = key
        .as_array()?
        .iter()
        .map(|byte| byte.as_u64().and_then(|byte| u8::try_from(byte).ok()))
        .collect::<Option<Vec<u8>>>()?;
    let key: [u8; 32] = bytes.try_into().ok()?;
    Some(izwi_hooks::TenantScope::from_key(Some(key)))
}

/// Migration 21: speech records with artifact audio, and what a durable job
/// wrote, take the tenant those already name; each with the table it moves.
const RECORD_TENANT_SCOPE_BACKFILL: &[(&str, &str)] = &[
    (
        "speech_history_records",
        "UPDATE speech_history_records SET tenant_scope = audio_artifact_tenant WHERE tenant_scope = 'anonymous' AND audio_artifact_tenant IS NOT NULL AND audio_artifact_tenant <> '' AND audio_artifact_tenant <> 'anonymous' AND LENGTH(audio_artifact_tenant) = 64",
    ),
    (
        "speech_history_records",
        "UPDATE speech_history_records SET tenant_scope = (SELECT MIN(jobs.tenant_scope) FROM runtime_jobs AS jobs WHERE jobs.route_record_id = speech_history_records.id AND jobs.tenant_scope <> 'anonymous') WHERE tenant_scope = 'anonymous' AND EXISTS (SELECT 1 FROM runtime_jobs AS jobs WHERE jobs.route_record_id = speech_history_records.id AND jobs.tenant_scope <> 'anonymous')",
    ),
    (
        "transcription_records",
        "UPDATE transcription_records SET tenant_scope = (SELECT MIN(jobs.tenant_scope) FROM runtime_jobs AS jobs WHERE jobs.route_record_id = transcription_records.id AND jobs.tenant_scope <> 'anonymous') WHERE tenant_scope = 'anonymous' AND EXISTS (SELECT 1 FROM runtime_jobs AS jobs WHERE jobs.route_record_id = transcription_records.id AND jobs.tenant_scope <> 'anonymous')",
    ),
    (
        "text_assets",
        "UPDATE text_assets SET tenant_scope = (SELECT MIN(jobs.tenant_scope) FROM runtime_jobs AS jobs WHERE jobs.input_text_asset_id = text_assets.id AND jobs.tenant_scope <> 'anonymous') WHERE tenant_scope = 'anonymous' AND EXISTS (SELECT 1 FROM runtime_jobs AS jobs WHERE jobs.input_text_asset_id = text_assets.id AND jobs.tenant_scope <> 'anonymous')",
    ),
    (
        "media_assets",
        "UPDATE media_assets SET tenant_scope = (SELECT MIN(jobs.tenant_scope) FROM runtime_jobs AS jobs WHERE jobs.input_media_asset_id = media_assets.id AND jobs.tenant_scope <> 'anonymous') WHERE tenant_scope = 'anonymous' AND EXISTS (SELECT 1 FROM runtime_jobs AS jobs WHERE jobs.input_media_asset_id = media_assets.id AND jobs.tenant_scope <> 'anonymous')",
    ),
];

/// The digest scope of a readable one. A gateway's nested scope
/// (`tenant:<upstream>/gateway:<digest>`) already embeds the digest the
/// tenant now has.
fn rekeyed_tenant_scope(old: &str) -> String {
    if old == "principal:local-anonymous" {
        return izwi_hooks::ANONYMOUS_TENANT_SCOPE.to_string();
    }
    if let Some(embedded) = old
        .rsplit_once("/gateway:")
        .and_then(|(_, digest)| izwi_hooks::TenantScope::parse(digest))
    {
        return embedded.as_str().to_string();
    }
    izwi_hooks::TenantScope::for_namespace(old)
        .as_str()
        .to_string()
}

/// Migration 3: pending artifact cleanup intents are counted in
/// `runtime_quota_usage` from now on; seed the counts from the intents that
/// exist when it runs.
const ARTIFACT_CLEANUP_QUOTA_BACKFILL: &[&str] = &[
    "INSERT INTO runtime_quota_usage (quota_kind, scope, used) SELECT 'artifact_cleanup', tenant_scope, COUNT(*) FROM artifact_cleanup_intents WHERE 1 = 1 GROUP BY tenant_scope ON CONFLICT (quota_kind, scope) DO NOTHING",
    "INSERT INTO runtime_quota_usage (quota_kind, scope, used) SELECT 'artifact_cleanup', '', COUNT(*) FROM artifact_cleanup_intents WHERE 1 = 1 ON CONFLICT (quota_kind, scope) DO NOTHING",
];

/// Migration 4: the lookups that decide whether `default`-labelled input
/// media is still used, which the retention sweeper runs for every
/// candidate.
const MEDIA_REFERENCE_INDEXES: &[&str] = &[
    "CREATE INDEX IF NOT EXISTS idx_runtime_jobs_input_media ON runtime_jobs(input_media_asset_id);",
    "CREATE INDEX IF NOT EXISTS idx_transcription_records_audio_path ON transcription_records(audio_storage_path);",
    "CREATE INDEX IF NOT EXISTS idx_diarization_records_audio_path ON diarization_records(audio_storage_path);",
    "CREATE INDEX IF NOT EXISTS idx_speech_history_audio_path ON speech_history_records(audio_storage_path);",
    "CREATE INDEX IF NOT EXISTS idx_saved_voices_audio_path ON saved_voices(audio_storage_path);",
];

/// Migration 5: forced-alignment warnings on transcriptions; the warnings,
/// ASR language and VAD gate of a diarization job; and the node that runs a
/// record's in-process task, so a restart fails only its own interrupted
/// records on a shared database. Existing rows keep no owner.
const ALIGNMENT_AND_OWNERSHIP_COLUMNS: &[CompatibilityColumn] = &[
    CompatibilityColumn {
        table: "transcription_records",
        column: "alignment_warnings_json",
        definition: "TEXT NOT NULL DEFAULT '[]'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "owner_node_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "warnings_json",
        definition: "TEXT NOT NULL DEFAULT '[]'",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "language",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "vad_gate",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "owner_node_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "owner_node_id",
        definition: "TEXT NULL",
    },
];

/// Migration 6 (PostgreSQL): publication keys are machine identifiers that
/// the speech replay and PCM entry-limit queries select by byte range
/// (`>= 'speech-pcm/' AND < 'speech-pcm0'`). Under a database's default
/// linguistic collation (`en_US.utf8` in the official image) glibc ignores
/// punctuation, so `speech-pcm/…01` sorts after `speech-pcm0` and the range
/// matched nothing. The `"C"` collation keeps the range and its index exact.
pub(crate) const PUBLICATION_KEY_BYTE_ORDER: &str =
    r#"ALTER TABLE runtime_artifacts ALTER COLUMN publication_key TYPE TEXT COLLATE "C""#;

async fn backfill_quota_usage<C: ConnectionTrait>(db: &C) -> anyhow::Result<()> {
    for statement in QUOTA_USAGE_BACKFILL {
        db.execute_unprepared(statement).await?;
    }
    Ok(())
}

/// Migration 7: which model wrote each assistant reply and why it stopped.
/// Migration 1's compatibility columns only run on databases that have not
/// applied it, so columns added after a release must get their own version.
const CHAT_MESSAGE_PROVENANCE_COLUMNS: &[CompatibilityColumn] = &[
    CompatibilityColumn {
        table: "chat_messages",
        column: "model_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "chat_messages",
        column: "finish_reason",
        definition: "TEXT NULL",
    },
];

/// Migration 8: how long an assistant reply spent reasoning before its
/// answer began, in milliseconds.
const CHAT_MESSAGE_REASONING_COLUMN: CompatibilityColumn = CompatibilityColumn {
    table: "chat_messages",
    column: "reasoning_ms",
    definition: "INTEGER NULL",
};

/// Migration 9: what each Studio segment's audio was rendered from, and
/// where the server's render queue has it.
const STUDIO_SEGMENT_RENDER_COLUMNS: &[CompatibilityColumn] = &[
    CompatibilityColumn {
        table: "studio_project_segments",
        column: "render_fingerprint",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "studio_project_segments",
        column: "render_status",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "studio_project_segments",
        column: "render_error",
        definition: "TEXT NULL",
    },
];

/// Migration 10: text thinking models stored before the server's own
/// generations ran with thinking off (0.1.0-beta-18). Summaries that are reasoning
/// traces become failed, so the app offers to regenerate them; thread titles
/// that are reasoning become the first message's opening words; voice
/// memories, all extracted with thinking on, are cleared. Portable SQL, and
/// a no-op on an empty database.
const REASONING_DATA_REPAIR: &[&str] = &[
    r#"
    UPDATE transcription_records
    SET summary_status = 'failed',
        summary_text = NULL,
        summary_error = 'This summary held the model''s reasoning instead of a summary. Regenerate it.'
    WHERE summary_status = 'ready'
      AND (summary_text LIKE '%Thinking Process%'
        OR summary_text LIKE '%**Analy%'
        OR summary_text LIKE '%**Draft%'
        OR summary_text LIKE '%<think>%'
        OR summary_text LIKE '%</think>%')
    "#,
    r#"
    UPDATE diarization_records
    SET summary_status = 'failed',
        summary_text = NULL,
        summary_error = 'This summary held the model''s reasoning instead of a summary. Regenerate it.'
    WHERE summary_status = 'ready'
      AND (summary_text LIKE '%Thinking Process%'
        OR summary_text LIKE '%**Analy%'
        OR summary_text LIKE '%**Draft%'
        OR summary_text LIKE '%<think>%'
        OR summary_text LIKE '%</think>%')
    "#,
    r#"
    UPDATE chat_threads
    SET title = COALESCE(
        (SELECT NULLIF(substr(trim(m.content), 1, 80), '')
         FROM chat_messages m
         WHERE m.thread_id = chat_threads.id AND m.role = 'user'
         ORDER BY m.created_at, m.id
         LIMIT 1),
        'New chat')
    WHERE title LIKE 'Thinking Process%'
       OR title LIKE 'We need to output%'
       OR title LIKE '%<think>%'
       OR title LIKE '%</think>%'
    "#,
    "DELETE FROM voice_observations",
];

/// Migration 11: the voice session a chat thread holds the agent memory of.
/// Chat lists only threads without one, and deleting the voice session
/// deletes its thread.
const CHAT_THREAD_VOICE_SESSION_COLUMN: CompatibilityColumn = CompatibilityColumn {
    table: "chat_threads",
    column: "voice_session_id",
    definition: "TEXT NULL",
};

/// Voice threads created before migration 11 name no session; the voice
/// agent titled them "Voice Session". They leave Chat and stay stored.
const HIDE_LEGACY_VOICE_THREADS: &str = "UPDATE chat_threads SET voice_session_id = 'legacy' \
     WHERE voice_session_id IS NULL AND title = 'Voice Session'";

/// Migration 12: what a transcription job asked of the model besides its
/// language, so a retry asks the same: the language it translates into
/// and the keywords it biases recognition toward.
const TRANSCRIPTION_TASK_COLUMNS: &[CompatibilityColumn] = &[
    CompatibilityColumn {
        table: "transcription_records",
        column: "target_language",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "keywords_json",
        definition: "TEXT NOT NULL DEFAULT '[]'",
    },
];

/// Migration 19: how a transcription job asked its transcript to be written
/// (numbers as digits or words, fillers, repeated words), so a retry asks
/// the same. JSON of the options the request set; null when it set none.
const TRANSCRIPTION_STYLE_COLUMN: CompatibilityColumn = CompatibilityColumn {
    table: "transcription_records",
    column: "transcript_style_json",
    definition: "TEXT NULL",
};

/// Migration 14: the language a saved voice's reference audio is spoken in,
/// for models that clone across languages (Maya 2 Native); null for voices
/// saved before, which those models infer from the transcript.
const SAVED_VOICE_REFERENCE_LANGUAGE_COLUMN: CompatibilityColumn = CompatibilityColumn {
    table: "saved_voices",
    column: "reference_language",
    definition: "TEXT NULL",
};

/// Migration 16: consent recordings for `/v1/audio/voice_consents`, and the
/// consent a saved voice was made with. A consent's recording lives in
/// media storage; `status` is `recorded` until a transcript check marks it
/// `verified` or `rejected` (`verification_json` keeps that check). Voices
/// made before carry no consent id.
const VOICE_CONSENT_SCHEMA: &[&str] = &[
    r#"
    CREATE TABLE IF NOT EXISTS voice_consents (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        name TEXT NOT NULL,
        language TEXT NOT NULL,
        recording_storage_path TEXT NOT NULL,
        recording_mime_type TEXT NOT NULL,
        status TEXT NOT NULL,
        verification_json TEXT NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_voice_consents_created_at ON voice_consents(created_at DESC, id DESC);",
];

/// Migration 17: the files of `/v1/files`. A file's bytes are an opaque
/// artifact of its tenant (the id is the artifact's, prefixed `file-`); this
/// row is what the Files API lists: purpose, name, size and, for a
/// server-written `batch_output` file, when it expires.
const FILES_SCHEMA: &[&str] = &[
    r#"
    CREATE TABLE IF NOT EXISTS api_files (
        id TEXT PRIMARY KEY,
        tenant_scope TEXT NOT NULL,
        purpose TEXT NOT NULL,
        filename TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_api_files_tenant_created_at ON api_files(tenant_scope, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_api_files_expires_at ON api_files(expires_at) WHERE expires_at IS NOT NULL;",
];

/// Migration 18: the batches of `/v1/batches`. A batch names its input file
/// and holds its status, counts, output files and the lease of the executor
/// running it. `api_batch_requests` holds one row per finished line (its
/// response) until the batch ends and the rows are written to its files.
const BATCHES_SCHEMA: &[&str] = &[
    r#"
    CREATE TABLE IF NOT EXISTS api_batches (
        id TEXT PRIMARY KEY,
        tenant_scope TEXT NOT NULL,
        endpoint TEXT NOT NULL,
        input_file_id TEXT NOT NULL,
        status TEXT NOT NULL,
        metadata_json TEXT NULL,
        errors_json TEXT NULL,
        output_file_id TEXT NULL,
        error_file_id TEXT NULL,
        request_total INTEGER NOT NULL DEFAULT 0,
        request_completed INTEGER NOT NULL DEFAULT 0,
        request_failed INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        in_progress_at INTEGER NULL,
        finalizing_at INTEGER NULL,
        completed_at INTEGER NULL,
        failed_at INTEGER NULL,
        expired_at INTEGER NULL,
        cancelling_at INTEGER NULL,
        cancelled_at INTEGER NULL,
        lease_owner TEXT NULL,
        lease_expires_at INTEGER NULL
    );
    "#,
    "CREATE INDEX IF NOT EXISTS idx_api_batches_tenant_created_at ON api_batches(tenant_scope, created_at DESC, id DESC);",
    "CREATE INDEX IF NOT EXISTS idx_api_batches_active ON api_batches(created_at) WHERE status IN ('validating', 'in_progress', 'finalizing', 'cancelling');",
    r#"
    CREATE TABLE IF NOT EXISTS api_batch_requests (
        batch_id TEXT NOT NULL,
        line_index INTEGER NOT NULL,
        custom_id TEXT NOT NULL,
        request_id TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        body_json TEXT NOT NULL,
        PRIMARY KEY(batch_id, line_index)
    );
    "#,
];

const SAVED_VOICE_CONSENT_COLUMN: CompatibilityColumn = CompatibilityColumn {
    table: "saved_voices",
    column: "consent_id",
    definition: "TEXT NULL",
};

/// Migration 15: what a speech take keeps so a later take can continue it
/// (Fish Audio Drama 3 take editing): its generated codes, the voices it
/// used and its seed, and the take it continued. Null on every other
/// model's records and on takes made before.
///
/// - `generated_codes_json`: the codes of the take's first and last chunks
///   with each chunk's text, versioned JSON (`speech_takes.rs` in the
///   server); written only when the take completes.
/// - `references_json`: `[{"speaker": N, "saved_voice_id": "…"}]`, one per
///   reference; an inline clip is speaker-only.
/// - `seed`: the request's seed, its 64 bits stored as a signed integer.
/// - `parent_take_id`: the last of the request's `previous_take_ids`.
const SPEECH_TAKE_COLUMNS: &[CompatibilityColumn] = &[
    CompatibilityColumn {
        table: "speech_history_records",
        column: "generated_codes_json",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "references_json",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "seed",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "parent_take_id",
        definition: "TEXT NULL",
    },
];

/// Migration 13: a saved voice may omit its transcript, as a model that
/// clones from audio alone (Chatterbox) needs none. PostgreSQL drops the
/// constraint in place.
const SAVED_VOICE_TRANSCRIPT_OPTIONAL: &str =
    "ALTER TABLE saved_voices ALTER COLUMN reference_text DROP NOT NULL";

/// Migration 13 on SQLite, which cannot drop a constraint: the table rebuilt
/// with the same columns, defaults and indexes, `reference_text` nullable.
const SQLITE_SAVED_VOICE_TRANSCRIPT_OPTIONAL: &[&str] = &[
    r#"
    CREATE TABLE saved_voices_m13 (
        id TEXT PRIMARY KEY,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        name TEXT NOT NULL COLLATE NOCASE,
        reference_text TEXT NULL,
        audio_mime_type TEXT NOT NULL,
        audio_filename TEXT NULL,
        audio_storage_path TEXT NOT NULL,
        source_route_kind TEXT NULL,
        source_record_id TEXT NULL,
        permission_scope TEXT NOT NULL DEFAULT 'legacy_local',
        consent_status TEXT NOT NULL DEFAULT 'granted',
        allowed_uses_json TEXT NOT NULL DEFAULT '["local_tts","voice_clone_reference"]',
        permission_provenance TEXT NULL,
        permission_revoked_at INTEGER NULL
    )
    "#,
    "INSERT INTO saved_voices_m13 (id, created_at, updated_at, name, reference_text, \
     audio_mime_type, audio_filename, audio_storage_path, source_route_kind, source_record_id, \
     permission_scope, consent_status, allowed_uses_json, permission_provenance, \
     permission_revoked_at) \
     SELECT id, created_at, updated_at, name, reference_text, audio_mime_type, audio_filename, \
     audio_storage_path, source_route_kind, source_record_id, permission_scope, consent_status, \
     allowed_uses_json, permission_provenance, permission_revoked_at FROM saved_voices",
    "DROP TABLE saved_voices",
    "ALTER TABLE saved_voices_m13 RENAME TO saved_voices",
    "CREATE UNIQUE INDEX idx_saved_voices_name_nocase ON saved_voices(name COLLATE NOCASE)",
    "CREATE INDEX idx_saved_voices_updated_at ON saved_voices(updated_at DESC, created_at DESC)",
    "CREATE INDEX idx_saved_voices_audio_path ON saved_voices(audio_storage_path)",
];

const COMPATIBILITY_COLUMNS: &[CompatibilityColumn] = &[
    CompatibilityColumn {
        table: "provider_write_reservations",
        column: "provider_request_json",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "runtime_jobs",
        column: "cancellation_state",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "cancellation_state",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "runtime_jobs",
        column: "admission_tenant",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "runtime_jobs",
        column: "replay_swept_at",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "chat_threads",
        column: "system_prompt",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "media_assets",
        column: "source_asset_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "media_assets",
        column: "canonical_profile_version",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "queue_class",
        definition: "TEXT NOT NULL DEFAULT 'batch'",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "resource_hints_json",
        definition: "TEXT NOT NULL DEFAULT '{\"version\":1}'",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "resource_target",
        definition: "TEXT NOT NULL DEFAULT 'any'",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "required_backend",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "required_device_class",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "min_resource_memory_bytes",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "resource_concurrency_weight",
        definition: "INTEGER NOT NULL DEFAULT 1",
    },
    CompatibilityColumn {
        table: "runtime_worker_heartbeats",
        column: "instance_id",
        definition: "TEXT NOT NULL DEFAULT ''",
    },
    CompatibilityColumn {
        table: "runtime_worker_heartbeats",
        column: "registration_version",
        definition: "INTEGER NOT NULL DEFAULT 1",
    },
    CompatibilityColumn {
        table: "runtime_worker_heartbeats",
        column: "registration_json",
        definition: "TEXT NOT NULL DEFAULT '{}'",
    },
    CompatibilityColumn {
        table: "runtime_worker_heartbeats",
        column: "heartbeat_version",
        definition: "INTEGER NOT NULL DEFAULT 1",
    },
    CompatibilityColumn {
        table: "runtime_worker_heartbeats",
        column: "available_slots",
        definition: "INTEGER NOT NULL DEFAULT 0",
    },
    CompatibilityColumn {
        table: "runtime_worker_heartbeats",
        column: "heartbeat_details_json",
        definition: "TEXT NOT NULL DEFAULT '{}'",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "available_at",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "job_stages",
        column: "attempt_token",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "runtime_artifacts",
        column: "producer_attempt_count",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "runtime_artifacts",
        column: "producer_attempt_token",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "runtime_artifacts",
        column: "publication_key",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "chat_messages",
        column: "content_parts",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "onboarding_state",
        column: "analytics_opt_in",
        definition: "INTEGER NOT NULL DEFAULT 0",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "transcription_mode",
        definition: "TEXT NOT NULL DEFAULT 'transcription'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "aligner_model_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "processing_status",
        definition: "TEXT NOT NULL DEFAULT 'ready'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "processing_error",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "processing_progress_json",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "runtime_stage_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "runtime_attempt_token",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "segments_json",
        definition: "TEXT NOT NULL DEFAULT '[]'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "words_json",
        definition: "TEXT NOT NULL DEFAULT '[]'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "speaker_attributed_text",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "speaker_turns_json",
        definition: "TEXT NOT NULL DEFAULT '[]'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "saa_status",
        definition: "TEXT NOT NULL DEFAULT 'not_requested'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "saa_warnings_json",
        definition: "TEXT NOT NULL DEFAULT '[]'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "summary_status",
        definition: "TEXT NOT NULL DEFAULT 'not_requested'",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "summary_model_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "summary_text",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "summary_error",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "transcription_records",
        column: "summary_updated_at",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "saved_voice_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "speed",
        definition: "REAL NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "processing_status",
        definition: "TEXT NOT NULL DEFAULT 'ready'",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "processing_error",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "runtime_stage_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "runtime_attempt_token",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "audio_media_asset_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "audio_artifact_tenant",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "speech_history_records",
        column: "stop_reason",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "saved_voices",
        column: "permission_scope",
        definition: "TEXT NOT NULL DEFAULT 'legacy_local'",
    },
    CompatibilityColumn {
        table: "saved_voices",
        column: "consent_status",
        definition: "TEXT NOT NULL DEFAULT 'granted'",
    },
    CompatibilityColumn {
        table: "saved_voices",
        column: "allowed_uses_json",
        definition: "TEXT NOT NULL DEFAULT '[\"local_tts\",\"voice_clone_reference\"]'",
    },
    CompatibilityColumn {
        table: "saved_voices",
        column: "permission_provenance",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "saved_voices",
        column: "permission_revoked_at",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "speaker_name_overrides_json",
        definition: "TEXT NOT NULL DEFAULT '{}'",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "processing_status",
        definition: "TEXT NOT NULL DEFAULT 'ready'",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "processing_error",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "summary_status",
        definition: "TEXT NOT NULL DEFAULT 'not_requested'",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "summary_model_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "summary_text",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "summary_error",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "diarization_records",
        column: "summary_updated_at",
        definition: "INTEGER NULL",
    },
    CompatibilityColumn {
        table: "studio_project_segments",
        column: "model_id",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "studio_project_segments",
        column: "voice_mode",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "studio_project_segments",
        column: "speaker",
        definition: "TEXT NULL",
    },
    CompatibilityColumn {
        table: "studio_project_segments",
        column: "saved_voice_id",
        definition: "TEXT NULL",
    },
];

async fn ensure_column<C: ConnectionTrait>(
    db: &C,
    column: &CompatibilityColumn,
) -> anyhow::Result<()> {
    if table_has_column(db, column.table, column.column).await? {
        return Ok(());
    }
    let definition = dialect_ddl(db.get_database_backend(), column.definition);
    db.execute_unprepared(&format!(
        "ALTER TABLE {} ADD COLUMN {} {}",
        column.table, column.column, definition
    ))
    .await?;
    Ok(())
}

async fn table_has_column<C: ConnectionTrait>(
    db: &C,
    table: &str,
    target: &str,
) -> anyhow::Result<bool> {
    match db.get_database_backend() {
        DbBackend::Sqlite => {
            let rows = db
                .query_all_raw(Statement::from_string(
                    DbBackend::Sqlite,
                    format!("PRAGMA table_info({table})"),
                ))
                .await?;
            for row in rows {
                let name: String = row.try_get_by_index(1)?;
                if name == target {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        backend => {
            let sql = match backend {
                DbBackend::Postgres => {
                    "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = ?1 AND column_name = ?2 LIMIT 1"
                }
                other => anyhow::bail!("Unsupported migration backend: {other:?}"),
            };
            let statement = raw::statement(db, sql, vec![table.into(), target.into()])?;
            Ok(db.query_one_raw(statement).await?.is_some())
        }
    }
}

async fn ensure_default_voice_profile<C: ConnectionTrait>(db: &C) -> anyhow::Result<()> {
    let exists = db
        .query_one_raw(raw::statement(
            db,
            "SELECT 1 FROM voice_profiles WHERE id = ?1 LIMIT 1",
            vec![DEFAULT_VOICE_PROFILE_ID.into()],
        )?)
        .await?
        .is_some();
    if exists {
        return Ok(());
    }

    let now = current_timestamp_millis();
    db.execute_raw(raw::statement(
        db,
        r#"
        INSERT INTO voice_profiles (
            id,
            name,
            system_prompt,
            observational_memory_enabled,
            created_at,
            updated_at
        )
        VALUES (?1, ?2, ?3, 1, ?4, ?4)
        "#,
        vec![
            DEFAULT_VOICE_PROFILE_ID.into(),
            DEFAULT_VOICE_PROFILE_NAME.into(),
            DEFAULT_VOICE_AGENT_SYSTEM_PROMPT.into(),
            now.into(),
        ],
    )?)
    .await?;

    Ok(())
}

/// The application schema as one PostgreSQL script, for operators who
/// manage the schema themselves: every app migration's statements on an
/// empty database, the versions they record, and the seed data. The shipped
/// copy is docs/dev/postgres-schema.sql; a test keeps it equal to this.
#[cfg(test)]
pub(crate) fn postgres_schema_sql() -> String {
    let mut sql = String::from(
        "-- Izwi application schema for PostgreSQL (provider-managed migrations).\n\
         -- Generated from crates/izwi-db/src/migrator.rs: do not edit. Regenerate with\n\
         --   IZWI_WRITE_POSTGRES_SCHEMA=1 cargo test -p izwi-db --lib postgres_schema\n\
         -- Apply it to an empty schema. It records the migrations it contains in\n\
         -- schema_migrations, so Izwi applies nothing further when it starts.\n\n\
         BEGIN;\n\n",
    );
    let mut push = |statement: &str| {
        let statement = dialect_ddl(DbBackend::Postgres, statement);
        let statement = statement.trim().trim_end_matches(';');
        // The constants are indented for the Rust source; dedent their body.
        let mut lines = statement.lines();
        sql.push_str(lines.next().unwrap_or_default());
        let body = lines.collect::<Vec<_>>();
        let indent = body
            .iter()
            .filter(|line| !line.trim().is_empty())
            .map(|line| line.len() - line.trim_start().len())
            .min()
            .unwrap_or(0);
        for line in body {
            sql.push('\n');
            sql.push_str(line.get(indent..).unwrap_or_else(|| line.trim_start()));
        }
        sql.push_str(";\n\n");
    };
    let add_column = |column: &CompatibilityColumn| {
        format!(
            "ALTER TABLE {} ADD COLUMN IF NOT EXISTS {} {}",
            column.table, column.column, column.definition
        )
    };
    // Migration 1, as `apply_migration` runs it on an empty database.
    for statement in BASELINE_SCHEMA {
        push(statement);
    }
    for column in COMPATIBILITY_COLUMNS {
        push(&add_column(column));
    }
    for statement in POST_COMPATIBILITY_SCHEMA.iter().chain(QUOTA_USAGE_BACKFILL) {
        push(statement);
    }
    // Migration 2.
    for column in STAGE_CLAIM_COLUMNS {
        push(&add_column(column));
    }
    for statement in STAGE_CLAIM_SCHEMA {
        push(statement);
    }
    // Migration 3.
    for statement in ARTIFACT_CLEANUP_QUOTA_BACKFILL {
        push(statement);
    }
    // Migration 4.
    for statement in MEDIA_REFERENCE_INDEXES {
        push(statement);
    }
    // Migration 5.
    for column in ALIGNMENT_AND_OWNERSHIP_COLUMNS {
        push(&add_column(column));
    }
    // Migration 6.
    push(PUBLICATION_KEY_BYTE_ORDER);
    // Migration 7.
    for column in CHAT_MESSAGE_PROVENANCE_COLUMNS {
        push(&add_column(column));
    }
    // Migration 8.
    push(&add_column(&CHAT_MESSAGE_REASONING_COLUMN));
    // Migration 9.
    for column in STUDIO_SEGMENT_RENDER_COLUMNS {
        push(&add_column(column));
    }
    // Migration 10 repairs stored data: an empty schema has none.
    // Migration 11.
    push(&add_column(&CHAT_THREAD_VOICE_SESSION_COLUMN));
    // Migration 12.
    for column in TRANSCRIPTION_TASK_COLUMNS {
        push(&add_column(column));
    }
    // Migration 13.
    push(SAVED_VOICE_TRANSCRIPT_OPTIONAL);
    // Migration 14.
    push(&add_column(&SAVED_VOICE_REFERENCE_LANGUAGE_COLUMN));
    // Migration 15.
    for column in SPEECH_TAKE_COLUMNS {
        push(&add_column(column));
    }
    // Migration 16.
    for statement in VOICE_CONSENT_SCHEMA {
        push(statement);
    }
    push(&add_column(&SAVED_VOICE_CONSENT_COLUMN));
    // Migration 17.
    for statement in FILES_SCHEMA {
        push(statement);
    }
    // Migration 18.
    for statement in BATCHES_SCHEMA {
        push(statement);
    }
    // Migration 19.
    push(&add_column(&TRANSCRIPTION_STYLE_COLUMN));
    // Migration 20 only re-keys rows; an empty schema has none.
    // Migration 21.
    for table in RECORD_TENANT_SCOPE_TABLES {
        push(&add_column(&record_tenant_scope_column(table)));
    }
    push(&add_column(&SAVED_VOICE_SHARED_COLUMN));
    for statement in RECORD_TENANT_SCOPE_INDEXES {
        push(statement);
    }
    // Migration 22.
    for column in DEFERRED_WORK_PRINCIPAL_COLUMNS {
        push(&add_column(column));
    }
    // Migration 23.
    for table in RECORD_TENANT_SCOPE_TABLES {
        push(&add_column(&record_expiry_column(table)));
        push(&record_expiry_index(table));
    }
    for statement in TENANT_OPERATIONS_SCHEMA {
        push(statement);
    }
    push(SCHEMA_MIGRATIONS_DDL);
    for (version, name) in Schema::App.migrations() {
        push(&format!(
            "INSERT INTO schema_migrations (component, version, name, applied_at) VALUES ('app', {version}, '{name}', 0) ON CONFLICT DO NOTHING"
        ));
    }
    let quote = |value: &str| format!("'{}'", value.replace('\'', "''"));
    sql.push_str(&format!(
        "INSERT INTO voice_profiles (id, name, system_prompt, observational_memory_enabled, created_at, updated_at) VALUES ({}, {}, {}, 1, 0, 0) ON CONFLICT (id) DO NOTHING;\n\n",
        quote(DEFAULT_VOICE_PROFILE_ID),
        quote(DEFAULT_VOICE_PROFILE_NAME),
        quote(DEFAULT_VOICE_AGENT_SYSTEM_PROMPT),
    ));
    sql.push_str("COMMIT;\n");
    sql
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_database::TestDatabase;

    async fn count(db: &DatabaseConnection, sql: &str) -> i64 {
        db.query_one_raw(Statement::from_string(db.get_database_backend(), sql))
            .await
            .expect("count query")
            .expect("count row")
            .try_get_by_index::<i64>(0)
            .expect("count value")
    }

    async fn has_table(db: &DatabaseConnection, table: &str) -> bool {
        db.query_one_raw(Statement::from_string(
            db.get_database_backend(),
            format!("SELECT 1 FROM {table} LIMIT 1"),
        ))
        .await
        .is_ok()
    }

    #[tokio::test]
    async fn migrations_apply_once_per_schema_and_record_their_versions() {
        let database = TestDatabase::new().await;
        let app = database.database();
        let db = app.connection().await.expect("app schema migrates");
        Migrator::up(db).await.expect("a second run is a no-op");
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM schema_migrations WHERE component = 'app'").await,
            Schema::App.migrations().len() as i64
        );
        assert!(has_table(db, "runtime_jobs").await);
        assert!(
            !has_table(db, "fleet_capacity_claims").await,
            "the application schema no longer carries fleet tables"
        );

        let fleet_database = TestDatabase::new().await;
        let fleet = fleet_database.database().for_fleet();
        let db = fleet.connection().await.expect("fleet schema migrates");
        assert!(has_table(db, "fleet_capacity_claims").await);
        assert!(
            !has_table(db, "fleet_worker_observations").await,
            "migration 2 drops the write-only observation table"
        );
        assert!(!has_table(db, "runtime_jobs").await);
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM schema_migrations WHERE component = 'fleet'").await,
            2
        );
    }

    #[tokio::test]
    async fn publication_keys_compare_byte_by_byte_on_postgres() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("app schema migrates");
        if db.get_database_backend() != DbBackend::Postgres {
            return;
        }
        let row = db
            .query_one_raw(raw::statement_without_values(
                db,
                "SELECT collation_name FROM information_schema.columns \
                 WHERE table_schema = ANY (current_schemas(false)) \
                 AND table_name = 'runtime_artifacts' AND column_name = 'publication_key'",
            ))
            .await
            .unwrap()
            .expect("publication_key exists");
        assert_eq!(
            row.try_get_by_index::<Option<String>>(0)
                .unwrap()
                .as_deref(),
            Some("C")
        );
        crate::schema_contract::validate_provider_managed_schema(db)
            .await
            .expect("the migrated schema meets the provider contract");

        // A provider-managed schema left on the database's linguistic
        // collation would select no speech replay entries, so it is refused.
        db.execute_unprepared(
            r#"ALTER TABLE runtime_artifacts ALTER COLUMN publication_key TYPE TEXT COLLATE "default""#,
        )
        .await
        .unwrap();
        let error = crate::schema_contract::validate_provider_managed_schema(db)
            .await
            .expect_err("a linguistic publication-key collation is refused");
        assert!(
            error
                .to_string()
                .contains("runtime_artifacts.publication_key"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn an_unversioned_database_upgrades_in_place() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        // A database an unversioned release created: the schema without the
        // version table, holding data, and missing a later index.
        db.execute_unprepared("DROP TABLE schema_migrations")
            .await
            .expect("version table drops");
        db.execute_unprepared("DROP INDEX idx_runtime_jobs_status_updated")
            .await
            .expect("index drops");
        db.execute_unprepared(
            "INSERT INTO chat_threads (id, title, created_at, updated_at) VALUES ('kept', 'kept', 1, 1)",
        )
        .await
        .expect("row inserts");

        Migrator::up(db).await.expect("unversioned database upgrades");
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM schema_migrations WHERE component = 'app'").await,
            Schema::App.migrations().len() as i64
        );
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM chat_threads WHERE id = 'kept'").await,
            1
        );
        db.execute_unprepared("DROP INDEX idx_runtime_jobs_status_updated")
            .await
            .expect("the baseline recreated the index");
    }

    #[tokio::test]
    async fn a_database_from_an_earlier_release_gains_the_chat_message_columns() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        // A database a release before migration 7 created: migration 1 had
        // already run, so its compatibility columns never added these.
        for column in CHAT_MESSAGE_PROVENANCE_COLUMNS {
            db.execute_unprepared(&format!(
                "ALTER TABLE {} DROP COLUMN {}",
                column.table, column.column
            ))
            .await
            .expect("column drops");
        }
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 7",
        )
        .await
        .expect("version row deletes");
        assert!(!table_has_column(db, "chat_messages", "model_id")
            .await
            .unwrap());

        Migrator::up(db).await.expect("the database upgrades");
        for column in CHAT_MESSAGE_PROVENANCE_COLUMNS {
            assert!(
                table_has_column(db, column.table, column.column)
                    .await
                    .unwrap(),
                "{}.{} exists after the upgrade",
                column.table,
                column.column
            );
        }
    }

    #[tokio::test]
    async fn a_database_at_migration_7_gains_the_reasoning_time_column() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        let column = &CHAT_MESSAGE_REASONING_COLUMN;
        db.execute_unprepared(&format!(
            "ALTER TABLE {} DROP COLUMN {}",
            column.table, column.column
        ))
        .await
        .expect("column drops");
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 8",
        )
        .await
        .expect("version row deletes");
        assert!(!table_has_column(db, column.table, column.column)
            .await
            .unwrap());

        Migrator::up(db).await.expect("the database upgrades");
        assert!(table_has_column(db, column.table, column.column)
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn a_database_at_migration_8_gains_the_studio_render_columns() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        for column in STUDIO_SEGMENT_RENDER_COLUMNS {
            db.execute_unprepared(&format!(
                "ALTER TABLE {} DROP COLUMN {}",
                column.table, column.column
            ))
            .await
            .expect("column drops");
        }
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 9",
        )
        .await
        .expect("version row deletes");

        Migrator::up(db).await.expect("the database upgrades");
        for column in STUDIO_SEGMENT_RENDER_COLUMNS {
            assert!(table_has_column(db, column.table, column.column)
                .await
                .unwrap());
        }
    }

    #[tokio::test]
    async fn a_database_at_migration_11_gains_the_transcription_task_columns() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        for column in TRANSCRIPTION_TASK_COLUMNS {
            db.execute_unprepared(&format!(
                "ALTER TABLE {} DROP COLUMN {}",
                column.table, column.column
            ))
            .await
            .expect("column drops");
        }
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 12",
        )
        .await
        .expect("version row deletes");

        Migrator::up(db).await.expect("the database upgrades");
        for column in TRANSCRIPTION_TASK_COLUMNS {
            assert!(table_has_column(db, column.table, column.column)
                .await
                .unwrap());
        }
    }

    #[tokio::test]
    async fn a_database_at_migration_19_moves_idempotency_keys_to_digest_scopes() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        let acme = izwi_hooks::TenantScope::for_tenant("acme");
        let nested = format!("tenant:principal:local-anonymous/gateway:{acme}");
        for (scope, key) in [
            ("principal:local-anonymous", "local"),
            ("tenant:acme", "direct"),
            (nested.as_str(), "relayed"),
            // The same key reached the server directly and through the
            // gateway: one row survives.
            (nested.as_str(), "direct"),
            (acme.as_str(), "already-moved"),
            ("principal:ops", "ops"),
        ] {
            db.execute_unprepared(&format!(
                "INSERT INTO durable_idempotency_keys_v2 (tenant_scope, operation, \
                 idempotency_key, created_at, updated_at, expires_at, digest_version, \
                 request_digest, state, reservation_token) VALUES ('{scope}', 'speech', \
                 '{key}', 1, 1, 9999999999999, 1, 'digest', 'committed', 'token')"
            ))
            .await
            .expect("legacy idempotency row inserts");
        }
        db.execute_unprepared(
            "INSERT INTO runtime_quota_usage (quota_kind, scope, used) VALUES \
             ('durable_idempotency', 'tenant:acme', 1), \
             ('provider_write', 'tenant:acme', 7) \
             ON CONFLICT (quota_kind, scope) DO NOTHING",
        )
        .await
        .expect("legacy counts insert");

        for _ in 0..2 {
            db.execute_unprepared(
                "DELETE FROM schema_migrations WHERE component = 'app' AND version = 20",
            )
            .await
            .expect("version row deletes");
            Migrator::up(db).await.expect("the database upgrades");

            assert_eq!(
                count(
                    db,
                    "SELECT COUNT(*) FROM durable_idempotency_keys_v2 WHERE tenant_scope LIKE '%:%'"
                )
                .await,
                0,
                "no readable scope is left"
            );
            assert_eq!(
                count(
                    db,
                    "SELECT COUNT(*) FROM durable_idempotency_keys_v2 WHERE tenant_scope = 'anonymous'"
                )
                .await,
                1
            );
            assert_eq!(
                count(
                    db,
                    &format!(
                        "SELECT COUNT(*) FROM durable_idempotency_keys_v2 WHERE tenant_scope = '{acme}'"
                    )
                )
                .await,
                3,
                "the direct, relayed and already-moved keys share the tenant's scope"
            );
            let ops = izwi_hooks::TenantScope::for_namespace("principal:ops");
            assert_eq!(
                count(
                    db,
                    &format!(
                        "SELECT COUNT(*) FROM durable_idempotency_keys_v2 WHERE tenant_scope = '{ops}'"
                    )
                )
                .await,
                1
            );
            assert_eq!(
                count(
                    db,
                    &format!(
                        "SELECT used FROM runtime_quota_usage WHERE quota_kind = 'durable_idempotency' AND scope = '{acme}'"
                    )
                )
                .await,
                3,
                "counts are recounted from the rows"
            );
            assert_eq!(
                count(
                    db,
                    "SELECT used FROM runtime_quota_usage WHERE quota_kind = 'durable_idempotency' AND scope = ''"
                )
                .await,
                5
            );
            assert_eq!(
                count(
                    db,
                    "SELECT used FROM runtime_quota_usage WHERE quota_kind = 'provider_write' AND scope = 'tenant:acme'"
                )
                .await,
                7,
                "other quota kinds are left alone"
            );
        }
    }

    /// Undo migration 21 as an existing database would have it: no scope
    /// columns, the global voice name index and no version row.
    async fn undo_migration_21(db: &DatabaseConnection) {
        for statement in RECORD_TENANT_SCOPE_INDEXES {
            if let Some(name) = statement
                .strip_prefix("CREATE INDEX IF NOT EXISTS ")
                .or_else(|| statement.strip_prefix("CREATE UNIQUE INDEX IF NOT EXISTS "))
                .and_then(|rest| rest.split_whitespace().next())
            {
                db.execute_unprepared(&format!("DROP INDEX IF EXISTS {name}"))
                    .await
                    .expect("index drops");
            }
        }
        for table in RECORD_TENANT_SCOPE_TABLES {
            db.execute_unprepared(&format!("ALTER TABLE {table} DROP COLUMN tenant_scope"))
                .await
                .expect("column drops");
        }
        db.execute_unprepared("ALTER TABLE saved_voices DROP COLUMN shared")
            .await
            .expect("column drops");
        db.execute_unprepared(&dialect_ddl(
            db.get_database_backend(),
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_saved_voices_name_nocase ON saved_voices(name COLLATE NOCASE);",
        ))
        .await
        .expect("global name index");
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 21",
        )
        .await
        .expect("version row deletes");
    }

    #[tokio::test]
    async fn a_database_at_migration_20_gives_every_record_a_tenant_scope() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        let acme = izwi_hooks::TenantScope::for_tenant("acme");
        let key: Vec<u8> = acme.key().expect("digest").to_vec();
        undo_migration_21(db).await;
        // Rows from before records had an owner: a chat thread, a durable TTS
        // job of tenant acme with its speech record and input text, and an
        // artifact acme stored.
        for statement in [
            "INSERT INTO chat_threads (id, title, created_at, updated_at) VALUES ('thread-1', 'Old chat', 1, 1)".to_string(),
            "INSERT INTO text_assets (id, created_at, updated_at, raw_text, normalized_text, character_count) VALUES ('text-1', 1, 1, 'hello', 'hello', 5)".to_string(),
            "INSERT INTO speech_history_records (id, created_at, route_kind, input_text, generation_time_ms, audio_mime_type, audio_storage_path) VALUES ('speech-1', 1, 'text_to_speech', 'hello', 1.0, 'audio/wav', '')".to_string(),
            format!(
                "INSERT INTO runtime_jobs (id, created_at, updated_at, job_kind, status, route_record_kind, route_record_id, input_text_asset_id, request_json) VALUES ('job-1', 1, 1, 'tts_speech', 'completed', 'speech_history', 'speech-1', 'text-1', '{{\"tenant_key\":{key:?}}}')"
            ),
            format!(
                "INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, metadata_json) VALUES ('asset-1', 1, 1, 'opaque_artifact', 'artifact_store_v1', 'k/1', 'application/octet-stream', 1, '{{\"artifact_store\":{{\"tenant_id\":\"{acme}\"}}}}')"
            ),
            "INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, metadata_json) VALUES ('asset-2', 1, 1, 'opaque_artifact', 'artifact_store_v1', 'k/2', 'application/octet-stream', 1, 'not json')".to_string(),
        ] {
            db.execute_unprepared(&statement)
                .await
                .unwrap_or_else(|error| panic!("{statement}: {error}"));
        }

        Migrator::up(db).await.expect("the database upgrades");

        let scope_of = |table: &str, id: &str| {
            format!("SELECT COUNT(*) FROM {table} WHERE id = '{id}' AND tenant_scope = '{acme}'")
        };
        assert_eq!(
            count(
                db,
                "SELECT COUNT(*) FROM chat_threads WHERE tenant_scope = 'anonymous'"
            )
            .await,
            1,
            "a record from before owners belongs to the local principal"
        );
        assert_eq!(
            count(
                db,
                "SELECT COUNT(*) FROM voice_profiles WHERE tenant_scope = 'anonymous'"
            )
            .await,
            1,
            "the seeded voice profile is the local principal's"
        );
        for (table, id) in [
            ("runtime_jobs", "job-1"),
            ("speech_history_records", "speech-1"),
            ("text_assets", "text-1"),
            ("media_assets", "asset-1"),
        ] {
            assert_eq!(
                count(db, &scope_of(table, id)).await,
                1,
                "{table} keeps acme"
            );
        }
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM media_assets WHERE id = 'asset-2' AND tenant_scope = 'anonymous'").await,
            1,
            "a malformed row stays with the local principal"
        );

        // A name is unique within a tenant only, ignoring case.
        let voice = |id: &str, scope: &str, name: &str| {
            format!(
                "INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, audio_mime_type, audio_storage_path, tenant_scope) VALUES ('{id}', 1, 1, '{name}', 't', 'audio/wav', 'p-{id}', '{scope}')"
            )
        };
        db.execute_unprepared(&voice("v1", "anonymous", "Narrator"))
            .await
            .expect("first voice");
        db.execute_unprepared(&voice("v2", acme.as_str(), "Narrator"))
            .await
            .expect("another tenant may reuse a name");
        assert!(db
            .execute_unprepared(&voice("v3", acme.as_str(), "narrator"))
            .await
            .is_err());
    }

    /// A database from before records had an owner can hold voice profiles
    /// and onboarding rows the stores never read. Migration 21 keeps the
    /// local principal's, moves the other profile's sessions to it and
    /// removes the rest, whether or not the default profile was ever seeded.
    #[tokio::test]
    async fn migration_21_folds_leftover_voice_profiles_and_onboarding_rows() {
        for seeded in [true, false] {
            let database = TestDatabase::new().await;
            let store = database.database();
            let db = store.connection().await.expect("connection");
            undo_migration_21(db).await;
            if !seeded {
                db.execute_unprepared(&format!(
                    "DELETE FROM voice_profiles WHERE id = '{DEFAULT_VOICE_PROFILE_ID}'"
                ))
                .await
                .expect("default profile deletes");
            }
            for statement in [
                "INSERT INTO voice_profiles (id, name, system_prompt, created_at, updated_at) VALUES ('legacy-profile', 'Old', 'Old prompt', 1, 1)",
                "INSERT INTO voice_sessions (id, profile_id, mode, system_prompt, created_at, updated_at) VALUES ('session-1', 'legacy-profile', 'modular', 'Old prompt', 1, 1)",
                "INSERT INTO voice_observations (id, profile_id, category, summary, canonical_summary, confidence, created_at, updated_at) VALUES ('observation-1', 'legacy-profile', 'preference', 'Likes tea', 'likes tea', 0.9, 1, 1)",
                "INSERT INTO onboarding_state (id, completed_at) VALUES ('legacy-onboarding', 1)",
                "INSERT INTO onboarding_state (id, completed_at) VALUES ('default', 2)",
            ] {
                db.execute_unprepared(statement)
                    .await
                    .unwrap_or_else(|error| panic!("{statement}: {error}"));
            }

            Migrator::up(db)
                .await
                .unwrap_or_else(|error| panic!("seeded={seeded}: {error:#}"));

            assert_eq!(
                count(
                    db,
                    &format!(
                        "SELECT COUNT(*) FROM voice_profiles WHERE id = '{DEFAULT_VOICE_PROFILE_ID}' AND tenant_scope = 'anonymous'"
                    )
                )
                .await,
                1,
                "seeded={seeded}: the local principal has its profile"
            );
            assert_eq!(
                count(db, "SELECT COUNT(*) FROM voice_profiles").await,
                1,
                "seeded={seeded}: the leftover profile is removed"
            );
            assert_eq!(
                count(
                    db,
                    &format!(
                        "SELECT COUNT(*) FROM voice_sessions WHERE id = 'session-1' AND profile_id = '{DEFAULT_VOICE_PROFILE_ID}'"
                    )
                )
                .await,
                1,
                "seeded={seeded}: its session is kept on the local principal's profile"
            );
            assert_eq!(
                count(db, "SELECT COUNT(*) FROM voice_observations").await,
                0,
                "seeded={seeded}: its observations go with it"
            );
            assert_eq!(
                count(
                    db,
                    "SELECT COUNT(*) FROM onboarding_state WHERE id = 'default' AND completed_at = 2"
                )
                .await,
                1,
                "seeded={seeded}: the local principal keeps its setup state"
            );
            assert_eq!(
                count(db, "SELECT COUNT(*) FROM onboarding_state").await,
                1,
                "seeded={seeded}: the leftover setup row is removed"
            );
        }
    }

    /// Migration 23 gives every record table a nullable `expires_at` (rows
    /// from before never expire) and adds `tenant_operations`; a second run
    /// changes nothing.
    #[tokio::test]
    async fn a_database_at_migration_22_gains_record_expiry_and_tenant_operations() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        for table in RECORD_TENANT_SCOPE_TABLES {
            db.execute_unprepared(&format!("DROP INDEX IF EXISTS idx_{table}_expires_at"))
                .await
                .expect("index drops");
            db.execute_unprepared(&format!("ALTER TABLE {table} DROP COLUMN expires_at"))
                .await
                .expect("column drops");
        }
        db.execute_unprepared("DROP TABLE tenant_operations")
            .await
            .expect("table drops");
        db.execute_unprepared(
            "INSERT INTO chat_threads (id, title, created_at, updated_at) VALUES ('thread-1', 'Old chat', 1, 1)",
        )
        .await
        .expect("an older record");
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 23",
        )
        .await
        .expect("version row deletes");

        Migrator::up(db).await.expect("the database upgrades");
        Migrator::up(db)
            .await
            .expect("a second run changes nothing");

        for table in RECORD_TENANT_SCOPE_TABLES {
            assert!(
                table_has_column(db, table, "expires_at").await.unwrap(),
                "{table} has expires_at"
            );
        }
        assert_eq!(
            count(
                db,
                "SELECT COUNT(*) FROM chat_threads WHERE id = 'thread-1' AND expires_at IS NULL"
            )
            .await,
            1,
            "a record from before never expires"
        );
        assert!(has_table(db, "tenant_operations").await);
        db.execute_unprepared(
            "INSERT INTO tenant_operations (id, kind, tenant_scope, families_json, status, created_at, updated_at) VALUES ('op-1', 'purge', 'anonymous', '[]', 'queued', 1, 1)",
        )
        .await
        .expect("an operation");
        assert_eq!(
            count(
                db,
                "SELECT COUNT(*) FROM tenant_operations WHERE id = 'op-1' AND dry_run = 0 AND counts_json = '{}'"
            )
            .await,
            1
        );
    }

    /// A node of an earlier release on a migrated database stores every row
    /// in `anonymous`. The repair gives the rows that name their tenant that
    /// tenant, counts them per table, leaves the rest with the local
    /// principal, and moves nothing when it runs again.
    #[tokio::test]
    async fn the_tenant_scope_repair_places_rows_an_older_node_wrote() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        let acme = izwi_hooks::TenantScope::for_tenant("acme");
        let key: Vec<u8> = acme.key().expect("digest").to_vec();
        // acme's durable TTS job with its speech record and input text, its
        // ASR job with its transcription and input media, and an artifact
        // it stored; a job and a chat thread of the local principal's.
        for statement in [
            "INSERT INTO text_assets (id, created_at, updated_at, raw_text, normalized_text, character_count) VALUES ('text-1', 1, 1, 'hello', 'hello', 5)".to_string(),
            "INSERT INTO speech_history_records (id, created_at, route_kind, input_text, generation_time_ms, audio_mime_type, audio_storage_path) VALUES ('speech-1', 1, 'text_to_speech', 'hello', 1.0, 'audio/wav', '')".to_string(),
            "INSERT INTO transcription_records (id, created_at, processing_time_ms, audio_mime_type, audio_storage_path, transcription) VALUES ('transcript-1', 1, 1.0, 'audio/wav', 'uploads/t.wav', 'hello')".to_string(),
            "INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes) VALUES ('input-1', 1, 1, 'original', 'media', 'k/in', 'audio/wav', 1)".to_string(),
            format!(
                "INSERT INTO runtime_jobs (id, created_at, updated_at, job_kind, status, route_record_kind, route_record_id, input_text_asset_id, request_json) VALUES ('job-1', 1, 1, 'tts_speech', 'completed', 'text_to_speech', 'speech-1', 'text-1', '{{\"tenant_key\":{key:?}}}')"
            ),
            format!(
                "INSERT INTO runtime_jobs (id, created_at, updated_at, job_kind, status, route_record_kind, route_record_id, input_media_asset_id, request_json) VALUES ('job-2', 1, 1, 'asr_transcription', 'completed', 'transcription', 'transcript-1', 'input-1', '{{\"tenant_key\":{key:?}}}')"
            ),
            format!(
                "INSERT INTO media_assets (id, created_at, updated_at, asset_kind, storage_namespace, storage_key, content_type, size_bytes, metadata_json) VALUES ('artifact-1', 1, 1, 'opaque_artifact', 'artifact_store_v1', 'k/1', 'application/octet-stream', 1, '{{\"artifact_store\":{{\"tenant_id\":\"{acme}\"}}}}')"
            ),
            "INSERT INTO runtime_jobs (id, created_at, updated_at, job_kind, status, request_json) VALUES ('job-3', 1, 1, 'tts_speech', 'completed', '{\"tenant_key\":null}')".to_string(),
            "INSERT INTO chat_threads (id, title, created_at, updated_at) VALUES ('thread-1', 'Chat', 1, 1)".to_string(),
        ] {
            db.execute_unprepared(&statement)
                .await
                .unwrap_or_else(|error| panic!("{statement}: {error}"));
        }

        let moved = repair_record_tenant_scopes(db).await.expect("repair");
        assert_eq!(
            moved,
            RecordTenantScopeRepair::from([
                ("media_assets", 2),
                ("runtime_jobs", 2),
                ("speech_history_records", 1),
                ("text_assets", 1),
                ("transcription_records", 1),
            ])
        );
        for (table, id) in [
            ("runtime_jobs", "job-1"),
            ("runtime_jobs", "job-2"),
            ("speech_history_records", "speech-1"),
            ("transcription_records", "transcript-1"),
            ("text_assets", "text-1"),
            ("media_assets", "input-1"),
            ("media_assets", "artifact-1"),
        ] {
            let sql = format!(
                "SELECT COUNT(*) FROM {table} WHERE id = '{id}' AND tenant_scope = '{acme}'"
            );
            assert_eq!(count(db, &sql).await, 1, "{table} {id} is acme's");
        }
        for (table, id) in [("runtime_jobs", "job-3"), ("chat_threads", "thread-1")] {
            let sql = format!(
                "SELECT COUNT(*) FROM {table} WHERE id = '{id}' AND tenant_scope = 'anonymous'"
            );
            assert_eq!(count(db, &sql).await, 1, "{table} {id} stays local");
        }

        let again = repair_record_tenant_scopes(db)
            .await
            .expect("second repair");
        assert!(again.values().all(|moved| *moved == 0), "{again:?}");
        assert_eq!(again.len(), moved.len(), "every table is reported");
    }

    #[tokio::test]
    async fn a_database_at_migration_18_gains_the_transcript_style_column() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        let column = &TRANSCRIPTION_STYLE_COLUMN;
        db.execute_unprepared(&format!(
            "ALTER TABLE {} DROP COLUMN {}",
            column.table, column.column
        ))
        .await
        .expect("column drops");
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 19",
        )
        .await
        .expect("version row deletes");
        assert!(!table_has_column(db, column.table, column.column)
            .await
            .unwrap());

        Migrator::up(db).await.expect("the database upgrades");
        assert!(table_has_column(db, column.table, column.column)
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn a_database_at_migration_12_keeps_its_voices_and_lets_new_ones_omit_transcripts() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        let backend = db.get_database_backend();
        // Back to migration 12: the table as the baseline created it.
        db.execute_unprepared("DROP TABLE saved_voices")
            .await
            .expect("table drops");
        for statement in BASELINE_SCHEMA
            .iter()
            .chain(MEDIA_REFERENCE_INDEXES)
            .filter(|statement| statement.contains("saved_voices"))
        {
            db.execute_unprepared(&dialect_ddl(backend, statement))
                .await
                .expect("migration 12 table");
        }
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 13",
        )
        .await
        .expect("version row deletes");
        let insert = |id: &str, name: &str, transcript: &str| {
            format!(
                "INSERT INTO saved_voices (id, created_at, updated_at, name, reference_text, \
                 audio_mime_type, audio_storage_path) \
                 VALUES ('{id}', 1, 1, '{name}', {transcript}, 'audio/wav', '{id}.wav')"
            )
        };
        db.execute_unprepared(&insert("v1", "Narrator", "'spoken words'"))
            .await
            .expect("a voice with its transcript");
        assert!(
            db.execute_unprepared(&insert("v2", "Clone", "NULL"))
                .await
                .is_err(),
            "migration 12 requires a transcript"
        );

        Migrator::up(db).await.expect("the database upgrades");
        assert_eq!(
            text(
                db,
                "SELECT reference_text FROM saved_voices WHERE id = 'v1'"
            )
            .await
            .as_deref(),
            Some("spoken words")
        );
        db.execute_unprepared(&insert("v2", "Clone", "NULL"))
            .await
            .expect("a voice without a transcript");
        assert!(
            db.execute_unprepared(&insert("v3", "narrator", "NULL"))
                .await
                .is_err(),
            "names stay unique regardless of case"
        );
    }

    /// Migration 15 adds the take columns; records made before keep their
    /// fields and read null in each, so they are not editable.
    #[tokio::test]
    async fn a_database_at_migration_14_keeps_its_speech_records_without_take_codes() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        for column in SPEECH_TAKE_COLUMNS {
            db.execute_unprepared(&format!(
                "ALTER TABLE {} DROP COLUMN {}",
                column.table, column.column
            ))
            .await
            .expect("column drops");
        }
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 15",
        )
        .await
        .expect("version row deletes");
        db.execute_unprepared(
            "INSERT INTO speech_history_records (id, created_at, route_kind, model_id, \
             input_text, generation_time_ms, audio_mime_type, audio_storage_path) \
             VALUES ('take', 1, 'text_to_speech', 'FishAudio-Drama-3', 'Hello.', 0.0, \
             'audio/wav', 'take.wav')",
        )
        .await
        .expect("a take made before migration 15");

        Migrator::up(db).await.expect("the database upgrades");
        for column in SPEECH_TAKE_COLUMNS {
            assert!(table_has_column(db, column.table, column.column)
                .await
                .unwrap());
        }
        assert_eq!(
            text(
                db,
                "SELECT input_text FROM speech_history_records WHERE id = 'take'"
            )
            .await
            .as_deref(),
            Some("Hello.")
        );
        assert_eq!(
            count(
                db,
                "SELECT COUNT(*) FROM speech_history_records WHERE id = 'take' \
                 AND generated_codes_json IS NULL AND references_json IS NULL \
                 AND seed IS NULL AND parent_take_id IS NULL"
            )
            .await,
            1
        );
        // A seed keeps all 64 bits as a signed integer.
        db.execute_unprepared(&format!(
            "UPDATE speech_history_records SET seed = {} WHERE id = 'take'",
            u64::MAX as i64
        ))
        .await
        .expect("a 64-bit seed");
        assert_eq!(
            count(
                db,
                "SELECT seed FROM speech_history_records WHERE id = 'take'"
            )
            .await as u64,
            u64::MAX
        );
    }

    async fn text(db: &DatabaseConnection, sql: &str) -> Option<String> {
        db.query_one_raw(Statement::from_string(db.get_database_backend(), sql))
            .await
            .expect("text query")
            .expect("text row")
            .try_get_by_index::<Option<String>>(0)
            .expect("text value")
    }

    #[tokio::test]
    async fn a_database_at_migration_9_loses_reasoning_stored_as_text() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 10",
        )
        .await
        .expect("version row deletes");
        let reasoning = "Thinking Process: 1. **Analyze the Request:** * Task: Summarize.";
        for (id, summary) in [
            ("t-reasoning", reasoning),
            (
                "t-cut",
                "` or thinking content. * Goal: Concise. 3. **Drafting the Summary:**",
            ),
            ("t-clean", "Erin is struggling to review for an exam."),
        ] {
            db.execute_unprepared(&format!(
                "INSERT INTO transcription_records (id, created_at, processing_time_ms, \
                 audio_mime_type, audio_storage_path, transcription, summary_status, summary_text) \
                 VALUES ('{id}', 1, 0, 'audio/wav', 'a.wav', 'text', 'ready', '{summary}')"
            ))
            .await
            .expect("transcription inserts");
        }
        for (id, summary) in [
            ("d-reasoning", reasoning),
            ("d-clean", "Two speakers agree."),
        ] {
            db.execute_unprepared(&format!(
                "INSERT INTO diarization_records (id, created_at, enable_llm_refinement, \
                 processing_time_ms, speaker_count, unattributed_words, llm_refined, asr_text, \
                 raw_transcript, transcript, segments_json, words_json, utterances_json, \
                 audio_mime_type, audio_storage_path, summary_status, summary_text) VALUES \
                 ('{id}', 1, 0, 0, 2, 0, 0, '', '', 't', '[]', '[]', '[]', 'audio/wav', 'a.wav', \
                 'ready', '{summary}')"
            ))
            .await
            .expect("diarization inserts");
        }
        for (id, title) in [
            (
                "c-reasoning",
                "Thinking Process: 1. **Analyze the Request:** * Task: Generate",
            ),
            (
                "c-image",
                "We need to output a concise chat title max 8 words",
            ),
            ("c-clean", "Winter houseplant care"),
        ] {
            db.execute_unprepared(&format!(
                "INSERT INTO chat_threads (id, title, created_at, updated_at) \
                 VALUES ('{id}', '{title}', 1, 1)"
            ))
            .await
            .expect("thread inserts");
        }
        for (id, thread, role, content, at) in [
            ("m1", "c-reasoning", "user", "  Name one planet  ", 1),
            ("m2", "c-reasoning", "assistant", "Mars.", 2),
            ("m3", "c-reasoning", "user", "Another one", 3),
            ("m4", "c-image", "user", "", 1),
        ] {
            db.execute_unprepared(&format!(
                "INSERT INTO chat_messages (id, thread_id, role, content, created_at) \
                 VALUES ('{id}', '{thread}', '{role}', '{content}', {at})"
            ))
            .await
            .expect("message inserts");
        }
        db.execute_unprepared(&format!(
            "INSERT INTO voice_observations (id, profile_id, category, summary, \
             canonical_summary, confidence, created_at, updated_at) VALUES \
             ('o1', '{DEFAULT_VOICE_PROFILE_ID}', 'fact', 'Plants need light', \
             'plants need light', 1.0, 1, 1)"
        ))
        .await
        .expect("observation inserts");

        Migrator::up(db).await.expect("the database upgrades");

        let status =
            |table: &str, id: &str| format!("SELECT summary_status FROM {table} WHERE id = '{id}'");
        for (table, id) in [
            ("transcription_records", "t-reasoning"),
            ("transcription_records", "t-cut"),
            ("diarization_records", "d-reasoning"),
        ] {
            assert_eq!(
                text(db, &status(table, id)).await.as_deref(),
                Some("failed"),
                "{id}"
            );
            assert_eq!(
                text(
                    db,
                    &format!("SELECT summary_text FROM {table} WHERE id = '{id}'")
                )
                .await,
                None
            );
            assert!(text(
                db,
                &format!("SELECT summary_error FROM {table} WHERE id = '{id}'")
            )
            .await
            .is_some_and(|error| error.contains("Regenerate")));
        }
        assert_eq!(
            text(db, &status("transcription_records", "t-clean"))
                .await
                .as_deref(),
            Some("ready")
        );
        assert_eq!(
            text(db, &status("diarization_records", "d-clean"))
                .await
                .as_deref(),
            Some("ready")
        );
        let title = |id: &str| format!("SELECT title FROM chat_threads WHERE id = '{id}'");
        assert_eq!(
            text(db, &title("c-reasoning")).await.as_deref(),
            Some("Name one planet")
        );
        assert_eq!(
            text(db, &title("c-image")).await.as_deref(),
            Some("New chat")
        );
        assert_eq!(
            text(db, &title("c-clean")).await.as_deref(),
            Some("Winter houseplant care")
        );
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM voice_observations").await,
            0
        );
    }

    #[tokio::test]
    async fn a_database_at_migration_10_hides_its_voice_threads_from_chat() {
        let database = TestDatabase::new().await;
        let store = database.database();
        let db = store.connection().await.expect("connection");
        let column = &CHAT_THREAD_VOICE_SESSION_COLUMN;
        db.execute_unprepared(&format!(
            "ALTER TABLE {} DROP COLUMN {}",
            column.table, column.column
        ))
        .await
        .expect("column drops");
        db.execute_unprepared(
            "DELETE FROM schema_migrations WHERE component = 'app' AND version = 11",
        )
        .await
        .expect("version row deletes");
        for (id, title) in [("voice", "Voice Session"), ("chat", "Planets")] {
            db.execute_unprepared(&format!(
                "INSERT INTO chat_threads (id, title, created_at, updated_at) \
                 VALUES ('{id}', '{title}', 1, 1)"
            ))
            .await
            .expect("thread inserts");
        }

        Migrator::up(db).await.expect("the database upgrades");
        assert!(table_has_column(db, column.table, column.column)
            .await
            .unwrap());
        let session =
            |id: &str| format!("SELECT voice_session_id FROM chat_threads WHERE id = '{id}'");
        assert_eq!(text(db, &session("voice")).await.as_deref(), Some("legacy"));
        assert_eq!(text(db, &session("chat")).await, None);
    }

    fn shipped_postgres_schema_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/dev/postgres-schema.sql")
    }

    #[test]
    fn shipped_postgres_schema_is_generated_from_the_migrator() {
        let generated = postgres_schema_sql();
        let path = shipped_postgres_schema_path();
        if std::env::var_os("IZWI_WRITE_POSTGRES_SCHEMA").is_some() {
            std::fs::write(&path, &generated).expect("schema file is written");
        }
        let shipped = std::fs::read_to_string(&path).expect("schema file is readable");
        assert!(
            shipped == generated,
            "docs/dev/postgres-schema.sql is stale; regenerate it with \
             IZWI_WRITE_POSTGRES_SCHEMA=1 cargo test -p izwi-db --lib postgres_schema"
        );
    }

    async fn postgres_columns_and_indexes(db: &DatabaseConnection) -> Vec<String> {
        let schema: String = db
            .query_one_raw(Statement::from_string(
                DbBackend::Postgres,
                "SELECT current_schema()",
            ))
            .await
            .expect("schema query")
            .expect("schema row")
            .try_get_by_index(0)
            .expect("schema name");
        let mut rows = Vec::new();
        for sql in [
            "SELECT table_name || '.' || column_name || ' ' || data_type || ' ' || is_nullable || ' ' || COALESCE(column_default, '') FROM information_schema.columns WHERE table_schema = current_schema()",
            "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema()",
        ] {
            for row in db
                .query_all_raw(Statement::from_string(DbBackend::Postgres, sql))
                .await
                .expect("catalog query")
            {
                let line: String = row.try_get_by_index(0).expect("catalog value");
                rows.push(line.replace(&format!("{schema}."), ""));
            }
        }
        rows.sort();
        rows
    }

    /// The shipped script builds exactly the schema the migrator builds, and
    /// the migrator then finds nothing to apply.
    #[tokio::test]
    async fn postgres_schema_script_builds_the_migrated_schema() {
        let migrated = TestDatabase::new().await;
        let migrated_store = migrated.database();
        let migrated_db = migrated_store.connection().await.expect("migrator runs");
        if migrated_db.get_database_backend() != DbBackend::Postgres {
            return;
        }
        let scripted = TestDatabase::new().await;
        let scripted_db = scripted.connect_unmigrated().await;
        let script = std::fs::read_to_string(shipped_postgres_schema_path())
            .expect("schema file is readable");
        scripted_db
            .execute_unprepared(&script)
            .await
            .expect("the shipped script applies to an empty schema");
        Migrator::up(&scripted_db)
            .await
            .expect("the migrator accepts the scripted schema");
        assert_eq!(
            count(
                &scripted_db,
                "SELECT COUNT(*) FROM schema_migrations WHERE applied_at <> 0"
            )
            .await,
            0,
            "the migrator applied nothing beyond the script"
        );
        assert_eq!(
            postgres_columns_and_indexes(&scripted_db).await,
            postgres_columns_and_indexes(migrated_db).await
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_migrators_apply_each_migration_once() {
        let database = TestDatabase::new().await;
        let mut connections = Vec::new();
        for _ in 0..8 {
            connections.push(database.connect_unmigrated().await);
        }
        let handles = connections
            .iter()
            .cloned()
            .map(|db| tokio::spawn(async move { Migrator::up(&db).await }))
            .collect::<Vec<_>>();
        for handle in handles {
            handle
                .await
                .expect("migrator joins")
                .expect("every concurrent migrator succeeds");
        }
        let db = &connections[0];
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM schema_migrations").await,
            Schema::App.migrations().len() as i64
        );
        assert_eq!(
            count(db, "SELECT COUNT(*) FROM voice_profiles").await,
            1,
            "the default voice profile is seeded once"
        );
    }


    #[test]
    fn sqlite_ddl_passes_through_unchanged() {
        let sql =
            "CREATE TABLE t (id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, score REAL NULL);";
        assert_eq!(dialect_ddl(DbBackend::Sqlite, sql), sql);
    }

    #[test]
    fn postgres_ddl_promotes_integer_and_real_and_drops_nocase() {
        let sql = "CREATE TABLE t (id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, score REAL NOT NULL);";
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, sql),
            "CREATE TABLE t (id TEXT PRIMARY KEY, created_at BIGINT NOT NULL, score DOUBLE PRECISION NOT NULL);"
        );
    }

    #[test]
    fn postgres_ddl_does_not_rewrite_word_fragments() {
        let sql = "INSERT INTO t (message) VALUES ('INTEGER REAL'); -- general_max_words";
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, sql),
            "INSERT INTO t (message) VALUES ('INTEGER REAL'); -- general_max_words"
        );
    }

    #[test]
    fn postgres_ddl_respects_escaped_quotes_and_multibyte_literals() {
        let sql = "INSERT INTO t (message) VALUES ('it''s INTEGER wide — résumé REAL');";
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, sql),
            "INSERT INTO t (message) VALUES ('it''s INTEGER wide — résumé REAL');"
        );
        let sql = "ALTER TABLE résumé ADD COLUMN count INTEGER NULL";
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, sql),
            "ALTER TABLE résumé ADD COLUMN count BIGINT NULL"
        );
    }

    #[test]
    fn postgres_saved_voices_nocase_index_becomes_lower_functional_index() {
        let sql = "CREATE UNIQUE INDEX IF NOT EXISTS idx_saved_voices_name_nocase ON saved_voices(name COLLATE NOCASE);";
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, sql),
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_saved_voices_name_nocase ON saved_voices(LOWER(name));"
        );
    }

    #[test]
    fn postgres_saved_voices_column_drops_nocase_collation() {
        let sql = "name TEXT NOT NULL COLLATE NOCASE,";
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, sql),
            "name TEXT NOT NULL ,"
        );
    }

    #[test]
    fn compatibility_column_definitions_are_promoted_for_postgres() {
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, "INTEGER NOT NULL DEFAULT 0"),
            "BIGINT NOT NULL DEFAULT 0"
        );
        assert_eq!(
            dialect_ddl(DbBackend::Postgres, "REAL NULL"),
            "DOUBLE PRECISION NULL"
        );
    }
}
