use axum::{
    body::Body,
    extract::{Extension, Json, Path, Query, State},
    http::{header, HeaderValue, StatusCode},
    response::Response,
};
use serde::{Deserialize, Serialize};

use crate::api::audio_payload::{
    decode_base64_audio_payload, inspect_audio_payload_with_diagnostics,
};
use crate::api::pagination::{encode_cursor, CursorPagination, CursorPaginationQuery};
use crate::api::request_context::RequestContext;
use crate::enterprise_actions::{authorize_voice_clone, VoiceCloneConsent};
use crate::error::{ApiError, ApiJson};
use crate::saved_voice_store::{
    NewSavedVoice, SavedVoice, SavedVoiceListCursor, SavedVoiceSourceRouteKind, SavedVoiceSummary,
    StoredSavedVoiceAudio,
};
use crate::state::AppState;
use crate::tenancy::{self, RecordScope};
use izwi_hooks::HookMetadata;

const SAVED_VOICE_LIST_LIMIT: usize = 500;

#[derive(Debug, Deserialize, Default)]
pub(crate) struct SavedVoiceAudioQuery {
    #[serde(default)]
    download: bool,
}

#[derive(Debug, Serialize)]
pub struct SavedVoiceListResponse {
    pub voices: Vec<SavedVoiceSummary>,
    pub pagination: CursorPagination,
}

#[derive(Debug, Serialize)]
pub struct DeleteSavedVoiceResponse {
    pub id: String,
    pub deleted: bool,
}

#[derive(Debug, Deserialize, Clone)]
pub struct CreateSavedVoiceRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    /// The language the reference is spoken in, one Maya 2 Native knows;
    /// models that clone across languages use it.
    #[serde(default)]
    pub reference_language: Option<String>,
    #[serde(default)]
    pub audio_base64: Option<String>,
    #[serde(default)]
    pub audio_mime_type: Option<String>,
    #[serde(default)]
    pub audio_filename: Option<String>,
    #[serde(default)]
    pub source_route_kind: Option<SavedVoiceSourceRouteKind>,
    #[serde(default)]
    pub source_record_id: Option<String>,
    /// The caller confirms it may clone this voice: it is theirs, or its
    /// owner agreed. Required for every voice that is not designed.
    #[serde(default)]
    pub consent: Option<bool>,
    /// Offer the voice to every tenant; only an admin may.
    #[serde(default)]
    pub shared: Option<bool>,
}

/// Refuses a voice shared with every tenant unless an admin creates it.
pub(crate) fn check_shared_voice(ctx: &RequestContext, shared: bool) -> Result<(), ApiError> {
    if shared && !ctx.is_admin() {
        return Err(ApiError::forbidden(
            "Only an admin can share a voice with every tenant; leave `shared` unset.",
        ));
    }
    Ok(())
}

/// Fields spelled out: `serde(flatten)` breaks numbers in query strings.
#[derive(Debug, Default, Deserialize)]
pub struct SavedVoiceListQuery {
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub cursor: Option<String>,
    /// Case-insensitive search over names and reference text.
    #[serde(default)]
    pub q: Option<String>,
}

pub async fn list_saved_voices(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Query(query): Query<SavedVoiceListQuery>,
    Query(listing): Query<crate::tenancy::TenantScopeFilter>,
) -> Result<axum::response::Response, ApiError> {
    let listing = crate::tenancy::list_scope(&ctx, listing.tenant_scope.as_deref())?;
    let page = CursorPaginationQuery {
        limit: query.limit,
        cursor: query.cursor,
    };
    let limit = page.resolved_limit(SAVED_VOICE_LIST_LIMIT, 1000);
    let cursor = page.decode_cursor::<SavedVoiceListCursor>()?;
    let (voices, next_cursor) = state
        .saved_voice_store
        .list_voices_page(limit, cursor, query.q.as_deref(), &listing.scope)
        .await
        .map_err(map_store_error)?;

    let has_more = next_cursor.is_some();
    crate::tenancy::list_response(
        &state,
        &listing,
        &["saved_voices"],
        "voices",
        SavedVoiceListResponse {
            voices,
            pagination: CursorPagination {
                next_cursor: next_cursor.map(|value| encode_cursor(&value)),
                has_more,
                limit,
            },
        },
    )
    .await
}

pub async fn get_saved_voice(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(voice_id): Path<String>,
) -> Result<Json<SavedVoice>, ApiError> {
    let voice = state
        .saved_voice_store
        .get_voice(voice_id, &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Saved voice not found"))?;

    Ok(Json(voice))
}

pub async fn get_saved_voice_audio(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(voice_id): Path<String>,
    Query(query): Query<SavedVoiceAudioQuery>,
) -> Result<Response, ApiError> {
    let audio = state
        .saved_voice_store
        .get_audio(voice_id, &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?
        .ok_or_else(|| ApiError::not_found("Saved voice audio not found"))?;

    Ok(audio_response(audio, query.download))
}

/// A saved voice is a voice-clone reference, so it is held to the reference
/// limit at upload: a longer clip was accepted and then failed every use
/// (TPIPE-23).
pub(crate) fn validate_saved_voice_reference(duration_secs: f32) -> Result<(), ApiError> {
    let limit = izwi_core::catalog::SpeechModelCapabilities::MAX_REFERENCE_AUDIO_SECS;
    if duration_secs > limit as f32 {
        return Err(ApiError::bad_request(format!(
            "Reference audio is {duration_secs:.1} s; voice references are limited to {limit} s. Trim it to the clearest {limit} s or less."
        )));
    }
    Ok(())
}

/// A saved voice's language, stored as the catalog's code: a voice outlives
/// any one model, so it names a language a cross-lingual cloner knows.
pub(crate) fn saved_voice_reference_language(
    raw: Option<&str>,
) -> Result<Option<String>, ApiError> {
    let Some(raw) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    izwi_core::catalog::maya2_language(raw)
        .map(|language| Some(language.code.to_string()))
        .ok_or_else(|| {
            ApiError::bad_request(format!(
                "Unsupported `reference_language` '{raw}'; use one of: {}.",
                izwi_core::catalog::MAYA2_LANGUAGES
                    .iter()
                    .map(|language| language.code)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })
}

pub async fn create_saved_voice(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    ApiJson(req): ApiJson<CreateSavedVoiceRequest>,
) -> Result<Json<SavedVoice>, ApiError> {
    let name = required_trimmed(req.name.as_deref(), "name")?;
    let shared = req.shared.unwrap_or(false);
    check_shared_voice(&ctx, shared)?;
    // Optional: a voice for a model that clones from audio alone needs no
    // transcript; a model that conditions on one refuses the voice at use.
    let reference_text = req.reference_text.filter(|text| !text.trim().is_empty());
    let reference_language = saved_voice_reference_language(req.reference_language.as_deref())?;
    // A designed voice is synthetic; any other is someone's real voice.
    if req.source_route_kind != Some(SavedVoiceSourceRouteKind::VoiceDesign)
        && req.consent != Some(true)
    {
        return Err(ApiError::bad_request(
            "Confirm you have permission to clone this voice (`consent: true`): it is yours, or its owner agreed.",
        ));
    }

    let audio_payload = req
        .audio_base64
        .as_deref()
        .ok_or_else(|| ApiError::bad_request("Missing required `audio_base64` field."))?;
    let audio_payload = decode_base64_audio_payload(audio_payload)?;
    let inspection = inspect_audio_payload_with_diagnostics("saved_voices.create", &audio_payload)?;
    validate_saved_voice_reference(inspection.duration_secs)?;
    let audio_mime_type = req
        .audio_mime_type
        .or_else(|| audio_payload.content_type_hint().map(str::to_string))
        .unwrap_or_else(|| "audio/wav".to_string());

    // Storing someone's voice is a voice clone the hooks decide on; a
    // designed voice is not a clone.
    let authorized = if req.source_route_kind == Some(SavedVoiceSourceRouteKind::VoiceDesign) {
        None
    } else {
        Some(
            authorize_voice_clone(
                &state.enterprise_hooks,
                "saved_voice",
                VoiceCloneConsent {
                    given: true,
                    mode: "attestation",
                    consent_id: None,
                },
                HookMetadata::from([("voice_name".to_string(), name.clone())]),
            )
            .await?,
        )
    };

    let expiry = crate::tenant_data::retention::expiry_on_create(
        &state,
        &tenancy::owner(&ctx),
        &crate::tenant_data::retention::SAVED_VOICE,
    )
    .await?;
    let created = state
        .saved_voice_store
        .create_voice(
            NewSavedVoice {
                name,
                consent_id: None,
                permission_provenance: None,
                reference_text,
                reference_language,
                audio_mime_type,
                audio_filename: req.audio_filename,
                audio_bytes: audio_payload.bytes,
                source_route_kind: req.source_route_kind,
                source_record_id: req.source_record_id,
                shared,
            },
            &tenancy::owner(&ctx),
        )
        .await;
    if let Ok(created) = &created {
        crate::tenant_data::retention::apply(
            &state,
            &crate::tenant_data::retention::SAVED_VOICE,
            &created.id,
            expiry,
        )
        .await;
    }
    if let Some(mut authorized) = authorized {
        if let Ok(voice) = &created {
            authorized.set_resource_id(voice.id.clone());
        }
        authorized.finish(&created);
    }
    let voice = created.map_err(map_store_error)?;

    Ok(Json(voice))
}

/// Deletes a voice its caller owns (an admin, any voice); another tenant's
/// voice, shared or not, answers `404`.
pub async fn delete_saved_voice(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(voice_id): Path<String>,
) -> Result<Json<DeleteSavedVoiceResponse>, ApiError> {
    let deleted = state
        .saved_voice_store
        .delete_voice(voice_id.clone(), &RecordScope::reachable(&ctx))
        .await
        .map_err(map_store_error)?;

    if !deleted {
        return Err(ApiError::not_found("Saved voice not found"));
    }

    Ok(Json(DeleteSavedVoiceResponse {
        id: voice_id,
        deleted: true,
    }))
}

fn required_trimmed(raw: Option<&str>, field_name: &str) -> Result<String, ApiError> {
    let trimmed = raw.unwrap_or("").trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!(
            "Missing required `{field_name}` field."
        )));
    }
    Ok(trimmed.to_string())
}

fn audio_response(audio: StoredSavedVoiceAudio, as_attachment: bool) -> Response {
    let mut response = Response::builder().status(StatusCode::OK);

    if let Ok(content_type) = HeaderValue::from_str(audio.audio_mime_type.as_str()) {
        response = response.header(header::CONTENT_TYPE, content_type);
    }

    let disposition = if as_attachment {
        audio
            .audio_filename
            .as_deref()
            .map(|filename| format!("attachment; filename=\"{}\"", filename.replace('"', "")))
            .unwrap_or_else(|| "attachment".to_string())
    } else if let Some(filename) = audio.audio_filename.as_deref() {
        format!("inline; filename=\"{}\"", filename.replace('"', ""))
    } else {
        "inline".to_string()
    };

    if let Ok(value) = HeaderValue::from_str(disposition.as_str()) {
        response = response.header(header::CONTENT_DISPOSITION, value);
    }

    response
        .body(Body::from(audio.audio_bytes))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn map_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Saved voice storage error")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// TPIPE-23: saved voices and synthesis share the 30 s reference limit.
    #[test]
    fn saved_voice_languages_are_catalog_codes() {
        assert_eq!(saved_voice_reference_language(None).unwrap(), None);
        assert_eq!(saved_voice_reference_language(Some("  ")).unwrap(), None);
        assert_eq!(
            saved_voice_reference_language(Some(" HI "))
                .unwrap()
                .as_deref(),
            Some("hi")
        );
        let error = saved_voice_reference_language(Some("xx")).unwrap_err();
        assert_eq!(error.status, axum::http::StatusCode::BAD_REQUEST);
    }

    #[test]
    fn saved_voices_are_held_to_the_reference_limit_at_upload() {
        assert!(validate_saved_voice_reference(12.0).is_ok());
        assert!(validate_saved_voice_reference(30.0).is_ok());
        let error = validate_saved_voice_reference(45.2).unwrap_err();
        assert_eq!(error.status, axum::http::StatusCode::BAD_REQUEST);
        assert!(error.message.contains("45.2 s") && error.message.contains("30 s"));
    }
}
