//! Persistent saved voice routes for reusable voice cloning references.

pub(crate) mod handlers;
#[cfg(test)]
pub(crate) mod tenancy_tests;

use axum::{extract::DefaultBodyLimit, routing::get, Router};
use base64::Engine;
use izwi_hooks::TenantScope;

use crate::api::request_context::RequestContext;
use crate::error::ApiError;
use crate::state::AppState;
use crate::tenancy::{self, RecordScope};

#[derive(Debug, Clone)]
pub(crate) struct SavedVoiceReference {
    pub voice_id: String,
    pub reference_text: Option<String>,
    pub reference_language: Option<String>,
    pub reference_audio_base64: String,
}

/// The saved voices a request may speak: by id, those `reach` reaches (its
/// own, or every tenant's for an admin) and every shared voice; by name, its
/// own voice of that name, else a shared one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VoiceScope {
    /// The caller's own scope, where its voice names live.
    pub own: TenantScope,
    /// Whose voices an id reaches, besides the shared ones.
    pub reach: RecordScope,
}

impl VoiceScope {
    /// The voices the caller of `ctx` may speak.
    pub(crate) fn of(ctx: &RequestContext) -> Self {
        Self {
            own: tenancy::owner(ctx),
            reach: RecordScope::reachable(ctx),
        }
    }

    /// The voices of tenant `scope` (and the shared ones), for work done
    /// for it with no request behind it.
    pub(crate) fn tenant(scope: TenantScope) -> Self {
        Self {
            reach: RecordScope::Tenant(scope.clone()),
            own: scope,
        }
    }
}

pub fn router() -> Router<AppState> {
    const AUDIO_UPLOAD_LIMIT_BYTES: usize = 64 * 1024 * 1024;

    Router::new()
        .route(
            "/voices",
            get(handlers::list_saved_voices)
                .post(handlers::create_saved_voice)
                .layer(DefaultBodyLimit::max(AUDIO_UPLOAD_LIMIT_BYTES)),
        )
        .route(
            "/voices/{voice_id}",
            get(handlers::get_saved_voice).delete(handlers::delete_saved_voice),
        )
        .route(
            "/voices/{voice_id}/audio",
            get(handlers::get_saved_voice_audio),
        )
}

/// The clip and transcript saved voice `voice_id` gives a model, if `scope`
/// reaches the voice. A voice out of reach answers `404` like a missing one,
/// before its permission is checked.
pub(crate) async fn resolve_saved_voice_reference(
    state: &AppState,
    scope: &RecordScope,
    voice_id: &str,
) -> Result<SavedVoiceReference, ApiError> {
    let saved_voice = state
        .saved_voice_store
        .get_voice(voice_id.to_string(), scope)
        .await
        .map_err(map_saved_voice_store_error)?
        .ok_or_else(|| ApiError::not_found("Saved voice not found"))?;
    if !saved_voice.allows_local_tts_use() {
        return Err(ApiError::forbidden(
            "Saved voice permission does not allow local TTS reuse",
        ));
    }
    let audio = state
        .saved_voice_store
        .get_audio(voice_id.to_string(), scope)
        .await
        .map_err(map_saved_voice_store_error)?
        .ok_or_else(|| ApiError::not_found("Saved voice audio not found"))?;

    Ok(SavedVoiceReference {
        voice_id: saved_voice.id,
        reference_text: saved_voice.reference_text,
        reference_language: saved_voice.reference_language,
        reference_audio_base64: base64::engine::general_purpose::STANDARD.encode(audio.audio_bytes),
    })
}

fn map_saved_voice_store_error(err: anyhow::Error) -> ApiError {
    crate::error::store_api_error(err, "Saved voice storage error")
}
