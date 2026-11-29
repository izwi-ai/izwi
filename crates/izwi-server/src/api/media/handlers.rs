use axum::{
    body::Body,
    extract::{Extension, Path, Query, State},
    http::{header, StatusCode},
    response::Response,
    Json,
};
use izwi_hooks::HookMetadata;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path as FsPath, PathBuf},
    time::UNIX_EPOCH,
};

use crate::api::audio_payload::decode_base64_media_payload;
use crate::api::openai::audio::resolve_audio_upload_limit_bytes;
use crate::api::request_context::RequestContext;
use crate::batch_runtime::types::MediaAsset;
use crate::error::{ApiError, ApiJson};
use crate::media_ingest::{
    AudioIngestPolicy, CanonicalAudioProfile, MediaIngestError, MediaIngestRequest,
    MEDIA_UPLOAD_ROUTE,
};
use crate::persistence::{tenant_media_metadata, MediaStorageError};
use crate::state::AppState;
use crate::storage_layout;
use crate::tenancy::{self, RecordScope};

#[derive(Debug, Deserialize)]
pub struct ListMediaQuery {
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct UploadMediaRequest {
    #[serde(default, alias = "audio_base64")]
    data_base64: Option<String>,
    #[serde(default, alias = "mime_type")]
    content_type: Option<String>,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct MediaObjectSummary {
    pub path: String,
    pub url: String,
    pub content_type: String,
    pub size_bytes: u64,
    pub modified_at: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ListMediaResponse {
    pub media: Vec<MediaObjectSummary>,
}

#[derive(Debug, Serialize)]
pub struct UploadMediaResponse {
    pub path: String,
    pub url: String,
    pub content_type: String,
    pub filename: Option<String>,
    pub size_bytes: u64,
    pub media_asset_id: Option<String>,
    pub canonical_media_asset_id: Option<String>,
    pub canonical_path: Option<String>,
    pub canonical_url: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct DeleteMediaResponse {
    pub path: String,
    pub deleted: bool,
}

/// An admin lists every object under the local media root. Anyone else
/// lists their own `/v1/media` uploads, from the database, whatever the
/// media provider.
pub async fn list_media(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Query(query): Query<ListMediaQuery>,
) -> Result<Json<ListMediaResponse>, ApiError> {
    let limit = query.limit.unwrap_or(100).clamp(1, 500);
    if !ctx.is_admin() {
        let uploads = state
            .batch_runtime_store
            .list_media_assets_by_route(&ctx.tenant_scope(), MEDIA_UPLOAD_ROUTE, limit)
            .await
            .map_err(|err| ApiError::internal(format!("Failed listing media: {err}")))?;
        let media = uploads
            .into_iter()
            .map(|upload| MediaObjectSummary {
                url: media_url(&upload.storage_key),
                path: upload.storage_key,
                content_type: upload.content_type,
                size_bytes: upload.size_bytes,
                modified_at: Some(upload.created_at),
            })
            .collect();
        return Ok(Json(ListMediaResponse { media }));
    }
    let media_root = listable_media_root(&state)?;
    let media = list_local_media_files(&media_root, limit)
        .map_err(|err| ApiError::internal(format!("Failed listing media files: {err}")))?;
    Ok(Json(ListMediaResponse { media }))
}

/// The root the server's local media provider stores under; a provider that
/// is not local has none to walk.
fn listable_media_root(state: &AppState) -> Result<PathBuf, ApiError> {
    state.local_media_root.clone().ok_or_else(|| ApiError {
        status: StatusCode::NOT_IMPLEMENTED,
        message: "GET /v1/media listing is only available for local media storage providers"
            .to_string(),
        detail: None,
    })
}

pub async fn create_media(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    ApiJson(req): ApiJson<UploadMediaRequest>,
) -> Result<Json<UploadMediaResponse>, ApiError> {
    let raw_data = req
        .data_base64
        .as_deref()
        .ok_or_else(|| ApiError::bad_request("Missing data_base64 media payload"))?;
    let payload = decode_base64_media_payload(raw_data)?;
    let data_url_content_type = payload.data_url_mime_type.clone();
    let bytes = payload.bytes;

    let content_type = normalize_content_type(
        req.content_type
            .or(data_url_content_type)
            .as_deref()
            .unwrap_or_else(|| {
                req.filename
                    .as_deref()
                    .map(content_type_from_path)
                    .unwrap_or("application/octet-stream")
            }),
    )
    .ok_or_else(|| ApiError::bad_request("Invalid content_type"))?;
    let namespace = sanitize_media_namespace(req.namespace.as_deref());
    let record_id = uuid::Uuid::new_v4().to_string();
    let filename = req.filename.as_deref().and_then(normalize_filename);
    let expiry = crate::tenant_data::retention::expiry_on_create(
        &state,
        &tenancy::owner(&ctx),
        &crate::tenant_data::retention::MEDIA,
    )
    .await?;
    let ingested = state
        .media_ingest
        .ingest(
            MediaIngestRequest {
                bytes,
                content_type: content_type.clone(),
                filename: filename.clone(),
                namespace,
                record_id,
                route: MEDIA_UPLOAD_ROUTE.to_string(),
                tenant: tenancy::owner(&ctx),
            },
            AudioIngestPolicy::media_upload(resolve_audio_upload_limit_bytes()),
            CanonicalAudioProfile::SpeechRecognition16KhzMonoWav,
        )
        .await
        .map_err(map_media_ingest_error)?;
    let path = ingested.original_storage_key;
    let media_asset_id = ingested.source_asset.map(|asset| asset.id);
    let (canonical_media_asset_id, canonical_path, canonical_url) = ingested
        .canonical
        .map(|canonical| {
            let url = media_url(&canonical.storage_key);
            (
                Some(canonical.asset.id),
                Some(canonical.storage_key),
                Some(url),
            )
        })
        .unwrap_or((None, None, None));
    for id in media_asset_id.iter().chain(&canonical_media_asset_id) {
        crate::tenant_data::retention::apply(
            &state,
            &crate::tenant_data::retention::MEDIA,
            id,
            expiry,
        )
        .await;
    }

    Ok(Json(UploadMediaResponse {
        url: media_url(&path),
        path,
        content_type,
        filename,
        size_bytes: ingested.source_size_bytes,
        media_asset_id,
        canonical_media_asset_id,
        canonical_path,
        canonical_url,
    }))
}

pub async fn get_media(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(path): Path<String>,
) -> Result<Response, ApiError> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request("Media path cannot be empty"));
    }

    let metadata = match reachable_media(&state, &ctx, trimmed).await? {
        Reach::Upload(upload) | Reach::Admin(Some(upload)) => {
            tenant_media_metadata(&upload.tenant_scope)
        }
        Reach::Admin(None) => HookMetadata::new(),
    };
    let stored = state
        .media_ingest
        .read_object(trimmed, metadata)
        .await
        .map_err(map_media_error)?;
    let content_type = normalize_content_type(&stored.metadata.content_type)
        .unwrap_or_else(|| content_type_from_path(trimmed).to_string());
    let bytes = stored.bytes;

    // The content type comes from the uploader, and the response shares the
    // web UI's origin: anything that could run script (HTML, SVG, XML, ...)
    // downloads instead of rendering, and the sandbox CSP covers a page
    // opened directly. Media needs a key, so shared caches must not keep it.
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type.as_str())
        .header(
            header::CACHE_CONTROL,
            "private, max-age=31536000, immutable",
        )
        .header(
            header::CONTENT_SECURITY_POLICY,
            "default-src 'none'; sandbox",
        )
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff");
    if !renders_inline(&content_type) {
        response = response.header(header::CONTENT_DISPOSITION, "attachment");
    }
    response
        .body(Body::from(bytes))
        .map_err(|err| ApiError::internal(format!("Failed building media response: {err}")))
}

/// Audio, video and raster images, which browsers never run script from.
fn renders_inline(content_type: &str) -> bool {
    let essence = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    essence.starts_with("audio/")
        || essence.starts_with("video/")
        || matches!(
            essence.as_str(),
            "image/png"
                | "image/jpeg"
                | "image/gif"
                | "image/webp"
                | "image/avif"
                | "image/bmp"
                | "image/heic"
                | "image/heif"
        )
}

pub async fn delete_media(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(path): Path<String>,
) -> Result<Json<DeleteMediaResponse>, ApiError> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request("Media path cannot be empty"));
    }

    match reachable_media(&state, &ctx, trimmed).await? {
        // An upload goes with its row, so its owner no longer lists it.
        // The row is hidden only once the object is gone; a failed delete
        // leaves both for a retry.
        Reach::Upload(upload) => {
            state
                .media_ingest
                .delete_object(trimmed, tenant_media_metadata(&upload.tenant_scope))
                .await
                .map_err(map_media_error)?;
            state
                .batch_runtime_store
                .tombstone_media_asset(&upload.id)
                .await
                .map_err(|err| ApiError::internal(format!("Failed deleting media: {err}")))?;
        }
        Reach::Admin(row) => {
            let metadata = row
                .map(|row| tenant_media_metadata(&row.tenant_scope))
                .unwrap_or_default();
            state
                .media_ingest
                .read_object(trimmed, metadata.clone())
                .await
                .map_err(map_media_error)?;
            state
                .media_ingest
                .delete_object(trimmed, metadata)
                .await
                .map_err(map_media_error)?;
        }
    }

    Ok(Json(DeleteMediaResponse {
        path: trimmed.to_string(),
        deleted: true,
    }))
}

/// What a caller may do with the object at a `/v1/media` key.
enum Reach {
    /// A `/v1/media` upload in the caller's reach (its own, or anyone's for
    /// an admin).
    Upload(MediaAsset),
    /// Any other key, which only an admin reaches, with the object's media
    /// row if it has one.
    Admin(Option<MediaAsset>),
}

/// Whether the caller reaches the object at `key`. A non-admin reaches
/// only its own `/v1/media` uploads: every other key (another tenant's
/// upload, a `/v1/files` artifact, a record's audio, which has its own
/// route) answers the same `404` as a missing object.
async fn reachable_media(
    state: &AppState,
    ctx: &RequestContext,
    key: &str,
) -> Result<Reach, ApiError> {
    let row = state
        .batch_runtime_store
        .get_media_asset_by_storage_key(key, &RecordScope::reachable(ctx))
        .await
        .map_err(|err| ApiError::internal(format!("Failed reading media: {err}")))?;
    match row {
        Some(row) if is_media_upload(&row) => Ok(Reach::Upload(row)),
        row if ctx.is_admin() => Ok(Reach::Admin(row)),
        _ => Err(ApiError::not_found("Media file not found")),
    }
}

/// Whether `asset` is the row of a `/v1/media` upload (its original or its
/// canonical copy).
fn is_media_upload(asset: &MediaAsset) -> bool {
    asset
        .metadata_json
        .get("route")
        .and_then(|route| route.as_str())
        == Some(MEDIA_UPLOAD_ROUTE)
}

fn map_media_error(err: impl Into<anyhow::Error>) -> ApiError {
    let err = err.into();
    if err.chain().any(|cause| {
        cause
            .downcast_ref::<MediaStorageError>()
            .is_some_and(MediaStorageError::is_not_found)
    }) {
        return ApiError::not_found("Media file not found");
    }

    if err.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
    }) {
        return ApiError::not_found("Media file not found");
    }

    if err.to_string().contains("Audio payload cannot be empty") {
        return ApiError::bad_request("Media payload cannot be empty");
    }

    let message = err.to_string();
    if message.contains("Unsafe media path component")
        || message.contains("Absolute media paths are not allowed")
    {
        return ApiError::bad_request("Invalid media path");
    }

    let lowered = message.to_ascii_lowercase();
    if lowered.contains("no such file")
        || lowered.contains("cannot find the file")
        || lowered.contains("os error 2")
    {
        return ApiError::not_found("Media file not found");
    }

    ApiError::internal(format!("Failed reading media file: {err}"))
}

fn map_media_ingest_error(err: MediaIngestError) -> ApiError {
    if err.is_invalid_input() {
        ApiError::bad_request(err.to_string())
    } else {
        ApiError::internal(format!("Media ingest failed: {err}"))
    }
}

fn list_local_media_files(
    media_root: &FsPath,
    limit: usize,
) -> anyhow::Result<Vec<MediaObjectSummary>> {
    if !media_root.exists() {
        return Ok(Vec::new());
    }

    let mut paths = Vec::new();
    collect_media_paths(media_root, media_root, &mut paths)?;
    paths.sort_by_key(|path| std::cmp::Reverse(path.modified_at));
    paths.truncate(limit);
    Ok(paths)
}

fn collect_media_paths(
    media_root: &FsPath,
    dir: &FsPath,
    out: &mut Vec<MediaObjectSummary>,
) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let metadata = entry.metadata()?;
        if metadata.is_dir() {
            collect_media_paths(media_root, &path, out)?;
            continue;
        }
        if !metadata.is_file() {
            continue;
        }

        let relative = path
            .strip_prefix(media_root)
            .unwrap_or(path.as_path())
            .to_string_lossy()
            .replace('\\', "/");
        let modified_at = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|duration| duration.as_millis() as u64);
        out.push(MediaObjectSummary {
            url: media_url(&relative),
            content_type: content_type_from_path(&relative).to_string(),
            path: relative,
            size_bytes: metadata.len(),
            modified_at,
        });
    }
    Ok(())
}

fn media_url(path: &str) -> String {
    format!("/v1/media/{path}")
}

fn normalize_content_type(content_type: &str) -> Option<String> {
    if content_type.contains(['\r', '\n']) {
        return None;
    }

    let trimmed = content_type.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn normalize_filename(filename: &str) -> Option<String> {
    let trimmed = filename.trim();
    if trimmed.is_empty()
        || trimmed.contains(['\r', '\n'])
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed == "."
        || trimmed == ".."
    {
        return None;
    }
    Some(trimmed.chars().take(180).collect())
}

fn sanitize_media_namespace(namespace: Option<&str>) -> String {
    let cleaned = namespace
        .unwrap_or("api")
        .split('/')
        .filter(|segment| {
            !segment.is_empty()
                && segment.len() <= 80
                && segment
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
        })
        .collect::<Vec<_>>()
        .join("/");

    if cleaned.is_empty() {
        "api".to_string()
    } else {
        cleaned
    }
}

fn content_type_from_path(path: &str) -> &'static str {
    storage_layout::content_type_from_media_path(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context as _;

    #[test]
    fn provider_content_type_is_normalized_for_http_header() {
        assert_eq!(
            normalize_content_type(" audio/custom-codec "),
            Some("audio/custom-codec".to_string())
        );
        assert_eq!(normalize_content_type("\ntext/plain"), None);
        assert_eq!(normalize_content_type(""), None);
    }

    #[test]
    fn media_upload_helpers_sanitize_untrusted_fields() {
        assert_eq!(
            crate::api::audio_payload::split_data_url_base64("data:audio/wav;base64,YXVkaW8="),
            (Some("audio/wav".to_string()), "YXVkaW8=")
        );
        assert_eq!(normalize_filename("../secret.wav"), None);
        assert_eq!(
            sanitize_media_namespace(Some("tenant-1/session_a")),
            "tenant-1/session_a"
        );
        assert_eq!(sanitize_media_namespace(Some("../bad")), "bad");
    }

    #[test]
    fn media_storage_not_found_maps_to_404() {
        let error = MediaStorageError::NotFound {
            key: "opaque-key".to_string(),
            message: "missing".to_string(),
        };

        let api_error = map_media_error(error);

        assert_eq!(api_error.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn nested_io_not_found_maps_to_404() {
        let error = Err::<(), _>(std::io::Error::from(std::io::ErrorKind::NotFound))
            .context("Failed to read media file")
            .unwrap_err();

        let api_error = map_media_error(error);

        assert_eq!(api_error.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn only_media_that_cannot_run_script_renders_inline() {
        for content_type in [
            "audio/wav",
            "audio/mpeg; codecs=mp3",
            "video/mp4",
            "image/PNG",
            "image/webp",
        ] {
            assert!(renders_inline(content_type), "{content_type}");
        }
        for content_type in [
            "image/svg+xml",
            "text/html",
            "text/html; charset=utf-8",
            "application/xhtml+xml",
            "application/xml",
            "application/pdf",
            "application/octet-stream",
            "",
        ] {
            assert!(!renders_inline(content_type), "{content_type}");
        }
    }
}
