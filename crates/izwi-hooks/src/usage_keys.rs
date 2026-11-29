//! The metadata keys of [`QuotaRequest`](crate::QuotaRequest) and
//! [`QuotaUsage`](crate::QuotaUsage), and the values Izwi gives them.
//!
//! Every value is a string: integers in decimal, seconds as a decimal with
//! three places (`12.345`). A key that does not apply to a request (audio
//! seconds on a chat request) is absent. An implementation must ignore keys
//! and values it does not know: the contract only grows.

/// The request's correlation id (`x-request-id`), or a job's.
pub const CORRELATION_ID: &str = "correlation_id";
/// The canonical model id, the same value as `resource.model_id`.
pub const MODEL: &str = "model";
/// What kind of inference this is: one of [`route_class`].
pub const ROUTE_CLASS: &str = "route_class";
/// Seconds of audio the inference heard.
pub const AUDIO_INPUT_SECONDS: &str = "audio_input_seconds";
/// Seconds of audio the inference produced.
pub const AUDIO_OUTPUT_SECONDS: &str = "audio_output_seconds";
/// Unicode scalar values of text spoken by text-to-speech.
pub const CHARACTERS: &str = "characters";
/// How the inference ended: one of [`outcome`]. Commits only.
pub const OUTCOME: &str = "outcome";
/// What `input_units` and `output_units` count: one of [`units_kind`].
pub const UNITS_KIND: &str = "units_kind";
/// How long a realtime session was open, in milliseconds. Commits made at
/// the end of a session only.
pub const DURATION_MS: &str = "duration_ms";

/// Values of [`ROUTE_CLASS`].
pub mod route_class {
    /// `POST /v1/chat/completions`.
    pub const CHAT: &str = "chat";
    /// `POST /v1/responses`.
    pub const RESPONSES: &str = "responses";
    /// A chat thread's message or regenerated reply.
    pub const CHAT_THREAD: &str = "chat_thread";
    /// `POST /v1/audio/speech`.
    pub const SPEECH: &str = "speech";
    /// `POST /v1/audio/speech/batch`: one commit for the whole batch.
    pub const SPEECH_BATCH: &str = "speech_batch";
    /// One utterance of the `/v1/audio/speech/stream` socket.
    pub const SPEECH_STREAM: &str = "speech_stream";
    /// `POST /v1/audio/transcriptions`.
    pub const TRANSCRIPTION: &str = "transcription";
    /// `POST /v1/audio/translations`.
    pub const TRANSLATION: &str = "translation";
    /// `POST /v1/audio/align`.
    pub const ALIGN: &str = "align";
    /// A diarization record.
    pub const DIARIZATION: &str = "diarization";
    /// A first-party speech-to-text job.
    pub const STT_JOB: &str = "stt_job";
    /// A first-party text-to-speech record (text-to-speech, voice design,
    /// voice clone).
    pub const TTS_JOB: &str = "tts_job";
    /// One rendered Studio segment.
    pub const STUDIO_RENDER: &str = "studio_render";
    /// One response of a `/v1/realtime` session (or a relayed realtime
    /// session on the gateway).
    pub const REALTIME: &str = "realtime";
    /// One transcription in a realtime session, or a speech-to-text
    /// realtime session.
    pub const REALTIME_TRANSCRIPTION: &str = "realtime_transcription";
    /// A `/v1/voice/realtime/ws` session.
    pub const VOICE_AGENT: &str = "voice_agent";
    /// One line of a `/v1/batches` batch.
    pub const BATCH_LINE: &str = "batch_line";
    /// Work the server does for a record on its own: summaries and chat
    /// titles.
    pub const AUXILIARY: &str = "auxiliary";
}

/// Values of [`OUTCOME`].
pub mod outcome {
    pub const COMPLETED: &str = "completed";
    /// It stopped on an error; the units are what it produced before.
    pub const FAILED: &str = "failed";
    /// The client went away or cancelled; the units are what it produced
    /// before.
    pub const CANCELLED: &str = "cancelled";
}

/// Values of [`UNITS_KIND`].
pub mod units_kind {
    /// Prompt tokens in, generated tokens out.
    pub const TOKENS: &str = "tokens";
    /// No token counts (speech-to-text): both units are 0, and the audio
    /// keys say what was used.
    pub const NONE: &str = "none";
}
