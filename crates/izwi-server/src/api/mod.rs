//! API routes and handlers

pub mod admin;
pub(crate) mod asr_task;
pub(crate) mod audio_payload;
pub mod chat;
pub mod diarization;
#[cfg(test)]
mod fish_drama3_speech_tests;
pub(crate) mod remote_audio;
pub use izwi_gateway::api::docs;
pub(crate) mod idempotency;
pub mod internal;
pub mod jobs;
pub mod media;
#[cfg(test)]
mod model_check_tests;
pub mod onboarding;
pub mod openai;
pub mod openapi;
pub mod pagination;
pub mod preferences;
pub mod request_context;
mod router;
pub mod saved_voices;
pub(crate) mod speech_dialogue;
pub mod speech_history;
pub(crate) mod speech_takes;
pub(crate) mod speech_text_upload;
pub mod studio;
pub(crate) mod summary;
#[cfg(test)]
mod tenancy_acceptance_tests;
pub(crate) mod transcript_alignment;
pub mod transcription;
pub(crate) mod tts_long_form;
pub(crate) mod tts_policy;
#[cfg(test)]
mod usage_tests;
pub mod voice;
pub mod voice_realtime;
mod web_ui;

pub use router::create_router;
pub(crate) use router::DESKTOP_CORS_ORIGINS;
