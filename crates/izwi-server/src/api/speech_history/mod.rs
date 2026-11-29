//! First-party persisted speech resource routes for Text-to-Speech, Voice
//! Design, and Voice Cloning.

mod handlers;
#[cfg(test)]
pub(crate) mod tenancy_tests;
pub(crate) use handlers::durable::DurableSpeechProgress;

use axum::{extract::DefaultBodyLimit, routing::get, Router};

use crate::state::AppState;

pub(crate) use handlers::{
    batch_tts_stage_executor, commit_speech_record_usage, synthesize_record,
    CreateSpeechHistoryRecordRequest, BATCH_TTS_STAGE_KIND,
};

pub fn router() -> Router<AppState> {
    const AUDIO_UPLOAD_LIMIT_BYTES: usize = 64 * 1024 * 1024;
    const CANONICAL_TTS_COLLECTION: &str = "/text-to-speech";
    const CANONICAL_TTS_MEMBER: &str = "/text-to-speech/{record_id}";
    const CANONICAL_TTS_AUDIO: &str = "/text-to-speech/{record_id}/audio";
    const CANONICAL_TTS_CANCEL: &str = "/text-to-speech/{record_id}/cancel";
    const CANONICAL_VOICE_DESIGN_COLLECTION: &str = "/voice-designs";
    const CANONICAL_VOICE_DESIGN_MEMBER: &str = "/voice-designs/{record_id}";
    const CANONICAL_VOICE_DESIGN_AUDIO: &str = "/voice-designs/{record_id}/audio";
    const CANONICAL_VOICE_CLONE_COLLECTION: &str = "/voice-clones";
    const CANONICAL_VOICE_CLONE_MEMBER: &str = "/voice-clones/{record_id}";
    const CANONICAL_VOICE_CLONE_AUDIO: &str = "/voice-clones/{record_id}/audio";

    Router::new()
        .route(
            CANONICAL_TTS_COLLECTION,
            get(handlers::list_text_to_speech_records)
                .post(handlers::create_text_to_speech_record)
                .layer(DefaultBodyLimit::max(AUDIO_UPLOAD_LIMIT_BYTES)),
        )
        .route(
            CANONICAL_TTS_MEMBER,
            get(handlers::get_text_to_speech_record).delete(handlers::delete_text_to_speech_record),
        )
        .route(
            CANONICAL_TTS_AUDIO,
            get(handlers::get_text_to_speech_record_audio),
        )
        .route(
            "/text-to-speech/{record_id}/events",
            get(handlers::durable::replay_text_to_speech),
        )
        .route(
            CANONICAL_TTS_CANCEL,
            axum::routing::post(handlers::cancel_text_to_speech_record),
        )
        .route(
            CANONICAL_VOICE_DESIGN_COLLECTION,
            get(handlers::list_voice_design_records)
                .post(handlers::create_voice_design_record)
                .layer(DefaultBodyLimit::max(AUDIO_UPLOAD_LIMIT_BYTES)),
        )
        .route(
            CANONICAL_VOICE_DESIGN_MEMBER,
            get(handlers::get_voice_design_record).delete(handlers::delete_voice_design_record),
        )
        .route(
            CANONICAL_VOICE_DESIGN_AUDIO,
            get(handlers::get_voice_design_record_audio),
        )
        .route(
            CANONICAL_VOICE_CLONE_COLLECTION,
            get(handlers::list_voice_cloning_records)
                .post(handlers::create_voice_cloning_record)
                .layer(DefaultBodyLimit::max(AUDIO_UPLOAD_LIMIT_BYTES)),
        )
        .route(
            CANONICAL_VOICE_CLONE_MEMBER,
            get(handlers::get_voice_cloning_record).delete(handlers::delete_voice_cloning_record),
        )
        .route(
            CANONICAL_VOICE_CLONE_AUDIO,
            get(handlers::get_voice_cloning_record_audio),
        )
}
