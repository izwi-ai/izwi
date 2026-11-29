//! A tenant's export archive: a `tar.gz` holding `manifest.json`, one
//! `<family>.jsonl` per family (a JSON value per line, in the shape the API
//! returns the record in, or the stored row where no route returns it),
//! and the media the records name under `media/<key>`. It is written to a
//! temporary file, then stored with the media provider (namespace
//! `Export`, as `application/octet-stream`, which the local provider
//! requires), and it expires with its operation
//! (`IZWI_TENANT_EXPORT_RETENTION_HOURS`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use izwi_hooks::{MediaNamespace, MediaWriteRequest, TenantScope};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;

use super::worker::{Outcome, Run};
use super::{TenantFamily, TenantOperationStatus};
use crate::artifact_store::ArtifactTenant;
use crate::batch_runtime::store::{
    BatchRuntimeStore, TenantExportRow, TenantMediaObject, TenantOperationEnd,
};
use crate::speech_history_store::SpeechRouteKind;
use crate::state::AppState;
use crate::tenancy::RecordScope;

/// The content type an archive is stored and served with.
pub(crate) const ARCHIVE_CONTENT_TYPE: &str = "application/octet-stream";

/// One file of the archive.
enum Entry {
    Bytes { name: String, bytes: Vec<u8> },
    File { name: String, path: PathBuf },
}

/// Write the archive: a blocking task takes entries from `entries` until
/// the sender is dropped.
fn write_archive(path: &Path, mut entries: mpsc::Receiver<Entry>) -> anyhow::Result<()> {
    let file = std::fs::File::create(path).context("Failed to create the export archive")?;
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
        file,
        flate2::Compression::default(),
    ));
    let mtime = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    while let Some(entry) = entries.blocking_recv() {
        match entry {
            Entry::Bytes { name, bytes } => {
                let mut header = tar::Header::new_gnu();
                header.set_size(bytes.len() as u64);
                header.set_mode(0o644);
                header.set_mtime(mtime);
                header.set_cksum();
                tar.append_data(&mut header, &name, bytes.as_slice())?;
            }
            Entry::File { name, path } => {
                let mut file = std::fs::File::open(&path)?;
                let mut header = tar::Header::new_gnu();
                header.set_size(file.metadata()?.len());
                header.set_mode(0o644);
                header.set_mtime(mtime);
                header.set_cksum();
                tar.append_data(&mut header, &name, &mut file)?;
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    tar.into_inner()?.finish()?;
    Ok(())
}

/// An object key as a path inside the archive: no empty, `.` or `..`
/// segments.
fn archive_media_path(key: &str) -> String {
    let segments = key
        .split(['/', '\\'])
        .filter(|segment| !segment.is_empty() && *segment != "." && *segment != "..")
        .collect::<Vec<_>>();
    format!("media/{}", segments.join("/"))
}

/// Run an export: write the archive, store it, and end the operation with
/// its key. It starts again from nothing after a crash.
pub(crate) async fn run(run: &mut Run<'_>) -> anyhow::Result<Outcome> {
    run.counts.clear();
    let scope = run.scope().to_string();
    let tenant = TenantScope::parse(&scope).context("Invalid tenant scope")?;
    let dir = tempfile::tempdir().context("Failed to create the export directory")?;
    let archive = dir.path().join("export.tar.gz");
    let (entries, receiver) = mpsc::channel(4);
    let writer = tokio::task::spawn_blocking({
        let archive = archive.clone();
        move || write_archive(&archive, receiver)
    });
    let filled = fill(run, &tenant, dir.path(), &entries).await;
    drop(entries);
    let written = writer.await.context("The export archive writer stopped")?;
    if let Some(outcome) = filled? {
        return Ok(outcome);
    }
    written?;

    let length = tokio::fs::metadata(&archive).await?.len();
    let stored = run
        .state
        .media_storage
        .put_file(
            MediaWriteRequest {
                namespace: MediaNamespace::Export,
                record_id: run.operation.id.clone(),
                preferred_filename: Some(format!("{}.tar.gz", run.operation.id)),
                content_type: ARCHIVE_CONTENT_TYPE.to_string(),
                metadata: crate::persistence::tenant_media_metadata(&scope),
            },
            archive,
            length,
        )
        .await
        .map_err(|error| anyhow::anyhow!("Failed to store the export archive: {error}"))?;
    let retention = crate::env_config::tuning().tenant_export_retention;
    let expires_at = run
        .state
        .batch_runtime_store
        .now_millis()
        .saturating_add(i64::try_from(retention.as_millis()).unwrap_or(i64::MAX));
    let Outcome::Finished(end) = run.finished() else {
        unreachable!("finished() always finishes");
    };
    Ok(Outcome::Finished(TenantOperationEnd {
        archive_key: Some(stored.key.key),
        expires_at: Some(expires_at),
        ..end
    }))
}

/// Send every family's records and their media to the archive writer;
/// `Some` when the run must stop.
async fn fill(
    run: &mut Run<'_>,
    tenant: &TenantScope,
    dir: &Path,
    entries: &mpsc::Sender<Entry>,
) -> anyhow::Result<Option<Outcome>> {
    let scope = tenant.as_str().to_string();
    let store = run.state.batch_runtime_store.clone();
    let mut objects: BTreeMap<String, TenantMediaObject> = BTreeMap::new();
    for family in run.families() {
        if let Err(reason) = run.govern(family).await {
            if let Some(outcome) = run.skip(family, reason).await? {
                return Ok(Some(outcome));
            }
            continue;
        }
        let name = format!("{}.jsonl", family.as_str());
        let path = dir.join(&name);
        let mut file = tokio::io::BufWriter::new(tokio::fs::File::create(&path).await?);
        let mut rows = 0u64;
        let mut media = 0u64;
        match family {
            TenantFamily::Idempotency | TenantFamily::QuotaUsage => {
                for row in store.tenant_counter_rows(family, &scope).await? {
                    write_line(&mut file, &row).await?;
                    rows += 1;
                }
            }
            TenantFamily::Responses => {
                let responses = run
                    .state
                    .response_store
                    .read()
                    .await
                    .values()
                    .filter(|response| response.tenant_scope == scope)
                    .map(serde_json::to_value)
                    .collect::<Result<Vec<_>, _>>()?;
                for response in responses {
                    write_line(&mut file, &response).await?;
                    rows += 1;
                }
            }
            _ => {
                let mut after: Option<(usize, String)> = None;
                while let Some((step, page)) = store
                    .tenant_export_page(
                        family,
                        &scope,
                        after.as_ref().map(|(step, id)| (*step, id.as_str())),
                        run.config.batch,
                    )
                    .await?
                {
                    let table = BatchRuntimeStore::tenant_family_table(family, step)
                        .context("Unknown family step")?;
                    for value in export_values(run.state, family, table, tenant, &page).await? {
                        write_line(&mut file, &value).await?;
                        rows += 1;
                    }
                    for row in &page {
                        for object in &row.objects {
                            if objects.insert(object.key.clone(), object.clone()).is_none() {
                                media += 1;
                            }
                        }
                    }
                    after = page.last().map(|row| (step, row.id.clone()));
                    let progress = run.progress(family);
                    progress.rows = rows;
                    progress.media = media;
                    if let Some(outcome) = run.checkpoint().await? {
                        return Ok(Some(outcome));
                    }
                }
            }
        }
        file.flush().await?;
        drop(file);
        send(entries, Entry::File { name, path }).await?;
        let progress = run.progress(family);
        progress.rows = rows;
        progress.media = media;
        progress.done = true;
        if let Some(outcome) = run.checkpoint().await? {
            return Ok(Some(outcome));
        }
    }

    let mut missing = Vec::new();
    for (index, (key, object)) in objects.iter().enumerate() {
        let path = dir.join(format!("media-{index}"));
        match copy_object(run.state, object, &path).await {
            Ok(()) => {
                send(
                    entries,
                    Entry::File {
                        name: archive_media_path(key),
                        path,
                    },
                )
                .await?
            }
            Err(error) if error.is_not_found() => missing.push(key.clone()),
            Err(error) => {
                return Err(anyhow::anyhow!(
                    "Failed to read media object {key}: {error}"
                ))
            }
        }
    }

    let manifest = json!({
        "object": "tenant_export",
        "operation_id": run.operation.id,
        "tenant_scope": scope,
        "tenant_id": run.operation.tenant_id,
        "families": run.families().iter().map(|family| family.as_str()).collect::<Vec<_>>(),
        "counts": run.counts,
        "missing_media": missing,
        "created_at": run.state.batch_runtime_store.now_millis(),
        "izwi_version": env!("CARGO_PKG_VERSION"),
    });
    send(
        entries,
        Entry::Bytes {
            name: "manifest.json".to_string(),
            bytes: serde_json::to_vec_pretty(&manifest)?,
        },
    )
    .await?;
    Ok(None)
}

async fn write_line(
    file: &mut tokio::io::BufWriter<tokio::fs::File>,
    value: &Value,
) -> anyhow::Result<()> {
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    file.write_all(&line).await?;
    Ok(())
}

async fn send(entries: &mpsc::Sender<Entry>, entry: Entry) -> anyhow::Result<()> {
    entries
        .send(entry)
        .await
        .map_err(|_| anyhow::anyhow!("The export archive writer stopped"))
}

/// Copy a media object to `path`.
async fn copy_object(
    state: &AppState,
    object: &TenantMediaObject,
    path: &Path,
) -> Result<(), crate::persistence::MediaStorageError> {
    let mut stream = crate::persistence::read_media_stream(
        &state.media_storage,
        &object.key,
        crate::persistence::tenant_media_metadata(&object.tenant_scope),
    )
    .await?;
    let copied = async {
        let mut file = tokio::fs::File::create(path).await?;
        tokio::io::copy(&mut stream.reader, &mut file).await?;
        file.flush().await
    }
    .await;
    copied.map_err(|error| {
        crate::persistence::MediaStorageError::ReadFailed(izwi_hooks::HookError::Failed(
            error.to_string(),
        ))
    })
}

/// A page of rows of `table` as the API returns them, or as stored where
/// no route returns them (voice profiles and observations, first-run
/// state, Studio folders, media and text).
async fn export_values(
    state: &AppState,
    family: TenantFamily,
    table: &str,
    tenant: &TenantScope,
    page: &[TenantExportRow],
) -> anyhow::Result<Vec<Value>> {
    let scope = RecordScope::Tenant(tenant.clone());
    let artifacts = || {
        ArtifactTenant::parse(tenant.as_str().to_string())
            .map_err(|error| anyhow::anyhow!("{error}"))
    };
    let mut values = Vec::with_capacity(page.len());
    for row in page {
        let id = row.id.clone();
        let value = match table {
            "saved_voices" => {
                serde_json::to_value(state.saved_voice_store.get_voice(id, &scope).await?)?
            }
            "voice_consents" => {
                serde_json::to_value(state.saved_voice_store.get_consent(&id, &scope).await?)?
            }
            "transcription_records" => {
                serde_json::to_value(state.transcription_store.get_record(id, &scope).await?)?
            }
            "diarization_records" => {
                serde_json::to_value(state.diarization_store.get_record(id, &scope).await?)?
            }
            "speech_history_records" => {
                let kinds: &[SpeechRouteKind] = if family == TenantFamily::Studio {
                    &[SpeechRouteKind::Studio]
                } else {
                    &[
                        SpeechRouteKind::TextToSpeech,
                        SpeechRouteKind::VoiceDesign,
                        SpeechRouteKind::VoiceCloning,
                    ]
                };
                let mut found = Value::Null;
                for kind in kinds {
                    if let Some(record) = state
                        .speech_history_store
                        .get_record(*kind, id.clone(), &scope)
                        .await?
                    {
                        found = serde_json::to_value(record)?;
                        break;
                    }
                }
                found
            }
            "chat_threads" => match state.chat_store.get_thread(id.clone(), &scope).await? {
                Some(thread) => json!({
                    "thread": thread,
                    "messages": state.chat_store.list_messages(id, &scope).await?,
                }),
                None => Value::Null,
            },
            "voice_sessions" => {
                serde_json::to_value(state.voice_store.get_session(id, &scope).await?)?
            }
            "studio_projects" => {
                serde_json::to_value(state.studio_store.get_project(id, &scope).await?)?
            }
            "api_files" => match state.file_store.get(&artifacts()?, &id).await? {
                Some(file) => {
                    serde_json::to_value(crate::api::openai::files::FileObject::from(file))?
                }
                None => Value::Null,
            },
            "api_batches" => match state.batch_api_store.get(&artifacts()?, &id).await? {
                Some(batch) => {
                    serde_json::to_value(crate::api::openai::batches::BatchObject::from(batch))?
                }
                None => Value::Null,
            },
            "runtime_jobs" => match state.batch_runtime_store.get_job(&id).await? {
                Some(job) => json!({
                    "job": job,
                    "stages": state.batch_runtime_store.list_stages_for_job(&id).await?,
                    "artifacts": state.batch_runtime_store.list_artifacts_for_job(&id).await?,
                }),
                None => Value::Null,
            },
            _ => {
                values.extend(
                    state
                        .batch_runtime_store
                        .tenant_rows_json(table, std::slice::from_ref(&id))
                        .await?,
                );
                continue;
            }
        };
        if !value.is_null() {
            values.push(value);
        }
    }
    Ok(values)
}

/// Whether an operation's export archive may be downloaded.
pub(crate) fn archive_ready(status: TenantOperationStatus, archive_key: Option<&str>) -> bool {
    matches!(
        status,
        TenantOperationStatus::Completed | TenantOperationStatus::CompletedWithSkips
    ) && archive_key.is_some()
}
