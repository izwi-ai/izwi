//! Forced alignment audio endpoint.

use axum::{
    body::Body,
    extract::{Extension, Multipart, Request, State},
    http::{header, StatusCode},
    response::Response,
    Json, RequestExt,
};
use serde::Serialize;
use std::time::Instant;
use utoipa::ToSchema;

use super::resolve_audio_upload_limit_bytes;
use crate::api::audio_payload::{
    decode_base64_audio_payload, inspect_audio_payload_canonical_with_diagnostics,
    read_multipart_audio_base64_payload, read_multipart_audio_file_payload, AudioPayload,
};
use crate::api::request_context::{InferenceCheck, InferenceUsage, RequestContext};
use crate::api::speech_text_upload::multipart_upload_api_error;
use crate::error::{core_api_error, ApiError};
use crate::state::AppState;
use izwi_core::{AlignmentSource, ModelVariant, WindowedAlignment, WorkloadClass};

#[derive(Debug, Default)]
struct AlignmentRequest {
    audio: Option<AudioPayload>,
    text: Option<String>,
    model: Option<String>,
    language: Option<String>,
    response_format: Option<String>,
}

#[derive(Debug, serde::Deserialize, ToSchema)]
pub struct AlignmentJsonRequest {
    pub audio_base64: String,
    pub text: String,
    pub model: Option<String>,
    pub language: Option<String>,
    pub response_format: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct AlignmentMultipartRequest {
    #[schema(value_type = String, format = Binary)]
    pub file: Option<String>,
    pub audio_base64: Option<String>,
    pub text: String,
    pub model: Option<String>,
    pub language: Option<String>,
    pub response_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct AlignmentWord {
    pub word: String,
    pub start: f32,
    pub end: f32,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct AlignmentResponse {
    pub alignments: Vec<AlignmentWord>,
    /// Duration of the aligned audio in seconds.
    pub duration: f32,
    /// `model` when every word was timed by the aligner; `heuristic` when
    /// some windows fell back to evenly spaced timings (see `warnings`).
    #[schema(value_type = String, example = "model")]
    pub alignment_source: AlignmentSource,
    /// One entry per alignment window whose timings are not the model's.
    pub warnings: Vec<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct VerboseAlignmentResponse {
    pub alignments: Vec<AlignmentWord>,
    /// Duration of the aligned audio in seconds.
    pub duration: f32,
    pub model: Option<String>,
    pub language: Option<String>,
    pub word_count: usize,
    pub processing_time_ms: f64,
    #[schema(value_type = String, example = "model")]
    pub alignment_source: AlignmentSource,
    pub warnings: Vec<String>,
    /// Aligner windows the audio was split into (each at most the aligner's
    /// audio limit).
    pub alignment_windows: usize,
}

pub async fn align(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    req: Request,
) -> Result<Response<Body>, ApiError> {
    let mut req = parse_alignment_request(req).await?;
    let audio = req
        .audio
        .take()
        .ok_or_else(|| ApiError::bad_request("Missing audio input (`file` or `audio_base64`)"))?;
    let text = req
        .text
        .take()
        .ok_or_else(|| ApiError::bad_request("Missing reference text (`text`)"))?;
    validate_alignment_text(text.as_str())?;

    let response_format = req
        .response_format
        .as_deref()
        .unwrap_or("json")
        .to_ascii_lowercase();
    if !matches!(response_format.as_str(), "json" | "verbose_json" | "text") {
        return Err(ApiError::bad_request(format!(
            "Unsupported response_format: {}. Supported: json, verbose_json, text",
            response_format
        )));
    }

    crate::usage::govern_inference(
        &state,
        &ctx,
        InferenceCheck::audio(
            izwi_hooks::usage_keys::route_class::ALIGN,
            aligner_model(req.model.as_deref()).dir_name(),
            None,
        ),
    )
    .await?;
    let _permit = state.admit_request(WorkloadClass::Interactive).await?;
    let started = Instant::now();
    // Audio longer than the aligner's window is aligned in sub-windows,
    // never as one forward.
    let alignment = state
        .runtime
        .force_align_bytes_windowed_with_model_and_language(
            audio.bytes.as_slice(),
            text.as_str(),
            req.language.as_deref(),
            req.model.as_deref(),
        )
        .await
        .map_err(core_api_error)?;
    let processing_time_ms = started.elapsed().as_secs_f64() * 1000.0;
    let AlignmentOutcome {
        alignments,
        duration,
        alignment_source,
        warnings,
        windows,
    } = alignment_outcome(alignment).map_err(core_api_error)?;
    ctx.usage().record(
        InferenceUsage::untokenized(
            izwi_hooks::usage_keys::route_class::ALIGN,
            aligner_model(req.model.as_deref()).dir_name(),
        )
        .with_audio_input(duration as f64),
    );

    match response_format.as_str() {
        "json" => json_response(&AlignmentResponse {
            alignments,
            duration,
            alignment_source,
            warnings,
        }),
        "verbose_json" => json_response(&VerboseAlignmentResponse {
            word_count: alignments.len(),
            alignments,
            duration,
            model: req.model,
            language: req.language,
            processing_time_ms,
            alignment_source,
            warnings,
            alignment_windows: windows,
        }),
        "text" => Ok(Response::builder()
            .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
            .body(Body::from(format_alignment_text(&alignments)))
            .unwrap()),
        _ => unreachable!("response format validated above"),
    }
}

/// The aligner a request ran: the one it named, else the default.
fn aligner_model(model: Option<&str>) -> ModelVariant {
    model
        .and_then(|model| izwi_core::parse_model_variant(model).ok())
        .unwrap_or(ModelVariant::Qwen3ForcedAligner06B)
}

fn json_response<T: Serialize>(body: &T) -> Result<Response<Body>, ApiError> {
    Ok(Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(serde_json::to_string(body).unwrap()))
        .unwrap())
}

async fn parse_alignment_request(req: Request) -> Result<AlignmentRequest, ApiError> {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();

    if content_type.starts_with("application/json") {
        let Json(payload) = req
            .extract::<Json<AlignmentJsonRequest>, _>()
            .await
            .map_err(|e| ApiError::bad_request(format!("Invalid JSON payload: {e}")))?;
        let audio_payload = decode_base64_audio_payload(payload.audio_base64.as_str())?;
        inspect_audio_payload_canonical_with_diagnostics("openai.audio.align", &audio_payload)?;

        return Ok(AlignmentRequest {
            audio: Some(audio_payload),
            text: Some(payload.text),
            model: payload.model,
            language: payload.language,
            response_format: payload.response_format,
        });
    }

    if content_type.starts_with("multipart/form-data") {
        let mut multipart = req
            .extract::<Multipart, _>()
            .await
            .map_err(|e| ApiError::bad_request(format!("Invalid multipart payload: {e}")))?;
        let mut out = AlignmentRequest::default();

        while let Some(field) = multipart
            .next_field()
            .await
            .map_err(|e| multipart_field_error("field", e))?
        {
            let name = field.name().unwrap_or_default().to_string();
            match name.as_str() {
                "file" | "audio" => {
                    if let Some(payload) = read_multipart_audio_file_payload(
                        field,
                        "OpenAI-compatible audio",
                        &name,
                        resolve_audio_upload_limit_bytes(),
                    )
                    .await?
                    {
                        inspect_audio_payload_canonical_with_diagnostics("openai.audio.align", &payload)?;
                        out.audio = Some(payload);
                    }
                }
                "audio_base64" => {
                    if let Some(payload) = read_multipart_audio_base64_payload(
                        field,
                        "OpenAI-compatible audio",
                        "audio_base64",
                        resolve_audio_upload_limit_bytes(),
                    )
                    .await?
                    {
                        inspect_audio_payload_canonical_with_diagnostics("openai.audio.align", &payload)?;
                        out.audio = Some(payload);
                    }
                }
                "text" | "reference_text" => {
                    let text = read_multipart_text(field, &name).await?;
                    if !text.trim().is_empty() {
                        out.text = Some(text.trim().to_string());
                    }
                }
                "model" => {
                    let text = read_multipart_text(field, "model").await?;
                    if !text.trim().is_empty() {
                        out.model = Some(text.trim().to_string());
                    }
                }
                "language" => {
                    let text = read_multipart_text(field, "language").await?;
                    if !text.trim().is_empty() {
                        out.language = Some(text.trim().to_string());
                    }
                }
                "response_format" => {
                    let text = read_multipart_text(field, "response_format").await?;
                    if !text.trim().is_empty() {
                        out.response_format = Some(text.trim().to_string());
                    }
                }
                _ => {}
            }
        }

        return Ok(out);
    }

    Err(ApiError {
        status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
        message: "Expected `Content-Type: application/json` or `multipart/form-data`".to_string(),
        detail: None,
    })
}

async fn read_multipart_text(
    field: axum::extract::multipart::Field<'_>,
    name: &str,
) -> Result<String, ApiError> {
    field
        .text()
        .await
        .map_err(|e| ApiError::bad_request(format!("Failed reading multipart '{name}' field: {e}")))
}

fn multipart_field_error(
    field_name: &str,
    err: axum::extract::multipart::MultipartError,
) -> ApiError {
    multipart_field_api_error(field_name, err.status(), err.body_text())
}

fn multipart_field_api_error(
    field_name: &str,
    status: StatusCode,
    raw: impl AsRef<str>,
) -> ApiError {
    multipart_upload_api_error(
        "OpenAI-compatible audio",
        field_name,
        resolve_audio_upload_limit_bytes(),
        status,
        raw,
    )
}

fn validate_alignment_text(text: &str) -> Result<(), ApiError> {
    if text.trim().is_empty() {
        Err(ApiError::bad_request("Reference text cannot be empty"))
    } else {
        Ok(())
    }
}

fn alignment_words(raw: Vec<(String, u32, u32)>) -> Vec<AlignmentWord> {
    raw.into_iter()
        .map(|(word, start_ms, end_ms)| AlignmentWord {
            word,
            start: millis_to_secs(start_ms),
            end: millis_to_secs(end_ms),
        })
        .collect()
}

fn millis_to_secs(ms: u32) -> f32 {
    (ms as f32) / 1000.0
}

struct AlignmentOutcome {
    alignments: Vec<AlignmentWord>,
    duration: f32,
    alignment_source: AlignmentSource,
    warnings: Vec<String>,
    windows: usize,
}

/// The response view of a windowed alignment. When no window could be
/// aligned every timing would be invented, so the first window error is
/// returned instead.
fn alignment_outcome(alignment: WindowedAlignment) -> izwi_core::Result<AlignmentOutcome> {
    let alignment_source = alignment.source();
    if alignment_source == AlignmentSource::Failed {
        return Err(alignment
            .windows
            .into_iter()
            .find_map(|window| window.error)
            .unwrap_or_else(|| {
                izwi_core::Error::InferenceError("forced alignment failed".into())
            }));
    }
    Ok(AlignmentOutcome {
        alignments: alignment_words(alignment.words()),
        duration: millis_to_secs(alignment.duration_ms),
        alignment_source,
        warnings: alignment.warnings(),
        windows: alignment.windows.len(),
    })
}

fn format_alignment_text(words: &[AlignmentWord]) -> String {
    let mut out = String::new();
    for word in words {
        out.push_str(&format!(
            "{:<24} {:.2} - {:.2}\n",
            word.word, word.start, word.end
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use izwi_core::audio::{AudioEncoder, AudioFormat};

    fn wav_data_url() -> String {
        let wav = AudioEncoder::new(16_000, 1)
            .encode(&[0.0, 0.1, -0.1, 0.0], AudioFormat::Wav)
            .expect("wav should encode");
        let b64 = base64::engine::general_purpose::STANDARD.encode(wav);
        format!("data:audio/wav;base64, {b64}\n")
    }

    #[tokio::test]
    async fn parse_json_request_canonicalizes_data_url_audio() {
        let request = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": wav_data_url(),
                    "text": "audio"
                })
                .to_string(),
            ))
            .expect("request should build");

        let parsed = parse_alignment_request(request)
            .await
            .expect("request should parse");

        let audio = parsed.audio.expect("audio payload should parse");
        assert!(audio.bytes.starts_with(b"RIFF"));
        assert_eq!(audio.data_url_mime_type.as_deref(), Some("audio/wav"));
        assert_eq!(parsed.text.as_deref(), Some("audio"));
    }

    #[tokio::test]
    async fn parse_json_request_rejects_undecodable_audio() {
        let request = Request::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "audio_base64": "data:audio/wav;base64, YXVk\naW8=",
                    "text": "audio"
                })
                .to_string(),
            ))
            .expect("request should build");

        let err = parse_alignment_request(request)
            .await
            .expect_err("invalid audio should fail");

        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert!(err.message.contains("Invalid audio payload"));
    }

    #[test]
    fn alignment_words_convert_millis_to_seconds() {
        let words = alignment_words(vec![("hello".to_string(), 120, 980)]);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].word, "hello");
        assert!((words[0].start - 0.12).abs() < f32::EPSILON);
        assert!((words[0].end - 0.98).abs() < f32::EPSILON);
    }

    fn window(
        start_ms: u32,
        end_ms: u32,
        source: AlignmentSource,
        words: &[(&str, u32, u32)],
    ) -> izwi_core::AlignedWindow {
        izwi_core::AlignedWindow {
            start_ms,
            end_ms,
            source,
            words: words
                .iter()
                .map(|(word, start, end)| (word.to_string(), *start, *end))
                .collect(),
            detail: (source != AlignmentSource::Model).then(|| "rejected".to_string()),
            error: (source == AlignmentSource::Failed)
                .then(|| izwi_core::Error::InvalidInput("window too long".into())),
        }
    }

    #[test]
    fn long_alignment_reports_audio_duration_source_and_window_warnings() {
        let outcome = alignment_outcome(WindowedAlignment {
            windows: vec![
                window(0, 29_000, AlignmentSource::Model, &[("one", 100, 400)]),
                window(
                    29_000,
                    58_000,
                    AlignmentSource::Heuristic,
                    &[("two", 29_000, 58_000)],
                ),
                window(
                    58_000,
                    61_000,
                    AlignmentSource::Model,
                    &[("three", 58_500, 58_900)],
                ),
            ],
            duration_ms: 62_500,
        })
        .expect("mixed windows still answer");
        assert_eq!(
            outcome.duration, 62.5,
            "duration is the audio, not the last word"
        );
        assert_eq!(outcome.alignment_source, AlignmentSource::Heuristic);
        assert_eq!(outcome.windows, 3);
        assert_eq!(outcome.warnings.len(), 1);
        assert!(
            outcome.warnings[0].contains("29.00-58.00 s"),
            "{:?}",
            outcome.warnings
        );
        assert_eq!(outcome.alignments.len(), 3);
        let json = serde_json::to_value(AlignmentResponse {
            alignments: outcome.alignments,
            duration: outcome.duration,
            alignment_source: outcome.alignment_source,
            warnings: outcome.warnings,
        })
        .unwrap();
        assert_eq!(json["alignment_source"], "heuristic");
    }

    #[test]
    fn alignment_with_no_aligned_window_is_an_error() {
        let result = alignment_outcome(WindowedAlignment {
            windows: vec![window(
                0,
                30_000,
                AlignmentSource::Failed,
                &[("one", 0, 30_000)],
            )],
            duration_ms: 30_000,
        });
        assert!(
            matches!(result, Err(izwi_core::Error::InvalidInput(message)) if message == "window too long")
        );
    }

    #[test]
    fn formats_text_alignment_for_cli() {
        let text = format_alignment_text(&[AlignmentWord {
            word: "hello".to_string(),
            start: 0.0,
            end: 0.45,
        }]);
        assert!(text.contains("hello"));
        assert!(text.contains("0.00 - 0.45"));
    }

    #[test]
    fn rejects_blank_reference_text() {
        let err = validate_alignment_text("  ").expect_err("blank text should be rejected");
        assert!(err.message.contains("Reference text cannot be empty"));
    }

    #[test]
    fn multipart_error_mentions_configured_limit() {
        let expected_limit = resolve_audio_upload_limit_bytes() / (1024 * 1024);
        let err = multipart_field_api_error(
            "file",
            StatusCode::BAD_REQUEST,
            "multipart/form-data field parse failed",
        );
        assert!(err.message.contains(&format!("{expected_limit} MiB")));
    }

    #[test]
    fn multipart_error_preserves_payload_too_large_status() {
        let err = multipart_field_api_error(
            "file",
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body too large",
        );
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(err.message.contains("original compressed file"));
    }
}
