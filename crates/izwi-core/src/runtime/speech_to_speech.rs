//! Speech-to-speech runtime methods routed through the unified core engine.

use crate::catalog::{parse_model_variant, ModelFamily};
use crate::engine::{AsrTaskOptions, GenerationParams, ResourceVector, StreamingOutput, TaskType};
use crate::error::{Error, Result};
use crate::model::ModelVariant;
use crate::models::shared::chat::ChatMessage;
use crate::runtime::audio_io::{
    validate_base64_audio_retained_size, validate_base64_audio_source_size, MAX_AUDIO_SOURCE_BYTES,
};
use crate::runtime::coordinator::{JobLease, JobResourceObservation};
use crate::runtime::request::AudioChatRuntimeRequest;
use crate::runtime::service::{
    copy_optional_preparation_string, copy_preparation_bytes, copy_preparation_string,
    retained_speech_to_speech_preparation_input_bytes, AdmittedEngineRequest, RuntimeService,
};
use crate::runtime::types::{RuntimeRequestContext, SpeechToSpeechGeneration};

enum SpeechAudioInput<'a> {
    Base64(&'a str),
    Bytes(&'a [u8]),
}

enum OwnedSpeechAudioInput {
    Base64(String),
    Bytes(Vec<u8>),
}

impl SpeechAudioInput<'_> {
    fn validate_retained_size(&self) -> Result<()> {
        match self {
            Self::Base64(audio) => {
                validate_base64_audio_retained_size(audio.len(), MAX_AUDIO_SOURCE_BYTES)
            }
            Self::Bytes(audio) if audio.len() > MAX_AUDIO_SOURCE_BYTES => {
                Err(Error::InvalidInput(format!(
                    "speech-to-speech encoded audio is {} bytes, exceeding the {MAX_AUDIO_SOURCE_BYTES}-byte source limit",
                    audio.len()
                )))
            }
            Self::Bytes(_) => Ok(()),
        }
    }

    async fn into_owned_for_job(self, job: &JobLease) -> Result<OwnedSpeechAudioInput> {
        match self {
            Self::Base64(audio) => Ok(OwnedSpeechAudioInput::Base64(
                copy_preparation_string(job, audio, "speech-to-speech base64 audio").await?,
            )),
            Self::Bytes(audio) => Ok(OwnedSpeechAudioInput::Bytes(
                copy_preparation_bytes(job, audio, "speech-to-speech encoded audio").await?,
            )),
        }
    }
}

impl OwnedSpeechAudioInput {
    fn retained_bytes(&self) -> usize {
        match self {
            Self::Base64(audio) => audio.capacity(),
            Self::Bytes(audio) => audio.capacity(),
        }
    }

    fn validate_source_size(&self) -> Result<()> {
        match self {
            Self::Base64(audio) => {
                validate_base64_audio_source_size(audio, MAX_AUDIO_SOURCE_BYTES)
            }
            Self::Bytes(audio) if audio.len() > MAX_AUDIO_SOURCE_BYTES => {
                Err(Error::InvalidInput(format!(
                    "speech-to-speech encoded audio is {} bytes, exceeding the {MAX_AUDIO_SOURCE_BYTES}-byte source limit",
                    audio.len()
                )))
            }
            Self::Bytes(_) => Ok(()),
        }
    }
}

fn resolve_audio_chat_variant(model_id: Option<&str>) -> Result<ModelVariant> {
    match model_id {
        Some(raw) => {
            let variant =
                parse_model_variant(raw).map_err(|err| Error::InvalidInput(err.to_string()))?;
            if variant.is_audio_chat() {
                Ok(variant)
            } else {
                Err(Error::InvalidInput(format!(
                    "Model `{raw}` is not an audio-chat model"
                )))
            }
        }
        None => Ok(ModelVariant::Lfm3Audio2BGguf),
    }
}

impl RuntimeService {
    /// The transcript of the spoken turn an LFM3-Audio reply answers. The
    /// reply's row hears the turn but never transcribes it, so the turn
    /// transcribes as a row of its own beside the reply. Other audio-chat
    /// models report the transcript with their reply.
    async fn lfm3_audio_turn_transcript(
        &self,
        variant: ModelVariant,
        audio_input: SpeechAudioInput<'_>,
        correlation_id: Option<&str>,
        runtime_context: RuntimeRequestContext,
    ) -> Result<Option<String>> {
        if variant.family() != ModelFamily::Lfm3Audio {
            return Ok(None);
        }
        let transcription = match audio_input {
            SpeechAudioInput::Bytes(audio) => {
                self.asr_transcribe_bytes_with_variant_and_prompt_options_and_runtime_context(
                    variant,
                    audio.into(),
                    None,
                    None,
                    AsrTaskOptions::default(),
                    None,
                    correlation_id,
                    runtime_context,
                    false,
                )
                .await?
            }
            SpeechAudioInput::Base64(audio) => {
                self.asr_transcribe_with_variant_and_prompt_options(
                    variant,
                    audio,
                    None,
                    None,
                    None,
                    correlation_id,
                )
                .await?
            }
        };
        Ok(Some(transcription.text))
    }

    async fn build_speech_to_speech_request(
        &self,
        variant: ModelVariant,
        audio_input: SpeechAudioInput<'_>,
        messages: Vec<ChatMessage>,
        tools: Vec<serde_json::Value>,
        mut params: GenerationParams,
        system_prompt: Option<&str>,
        correlation_id: Option<&str>,
        runtime_context: RuntimeRequestContext,
        streaming: bool,
    ) -> Result<AdmittedEngineRequest> {
        let audio_bytes = match audio_input {
            SpeechAudioInput::Base64("") => {
                return Err(Error::InvalidInput(
                    "speech-to-speech request missing audio input".to_string(),
                ));
            }
            SpeechAudioInput::Bytes([]) => {
                return Err(Error::InvalidInput(
                    "speech-to-speech request missing audio bytes".to_string(),
                ));
            }
            SpeechAudioInput::Base64(audio) => audio.len(),
            SpeechAudioInput::Bytes(audio) => audio.len(),
        };
        audio_input.validate_retained_size()?;
        let input_bytes = retained_speech_to_speech_preparation_input_bytes(
            audio_bytes,
            &messages,
            messages.capacity(),
            &tools,
            &params,
            system_prompt,
            correlation_id,
        )?;
        self.prepare_engine_request_blocking_with_input(
            variant,
            TaskType::SpeechToSpeech,
            streaming,
            runtime_context,
            input_bytes,
            false,
            ResourceVector::zero(),
            move |job| async move {
                let audio_input = audio_input.into_owned_for_job(&job).await?;
                let system_prompt = copy_optional_preparation_string(
                    &job,
                    system_prompt,
                    "speech-to-speech system prompt",
                )
                .await?;
                let correlation_id = copy_optional_preparation_string(
                    &job,
                    correlation_id,
                    "speech-to-speech correlation metadata",
                )
                .await?;
                let retained_metadata_bytes = system_prompt
                    .as_ref()
                    .map_or(0, String::capacity)
                    .checked_add(correlation_id.as_ref().map_or(0, String::capacity))
                    .ok_or_else(|| {
                        Error::Overloaded(
                            "speech-to-speech retained metadata overflowed".to_string(),
                        )
                    })?;
                let retained_bytes = input_bytes
                    .checked_add(audio_input.retained_bytes())
                    .and_then(|bytes| bytes.checked_add(retained_metadata_bytes))
                    .ok_or_else(|| {
                        Error::Overloaded("speech-to-speech retained input overflowed".to_string())
                    })?;
                job.record_materialized_usage(JobResourceObservation::host(
                    u64::try_from(retained_bytes).map_err(|_| {
                        Error::Overloaded("speech-to-speech retained input exceeds u64".to_string())
                    })?,
                ))?;
                Ok((audio_input, system_prompt, correlation_id))
            },
            move |_registry, (audio_input, system_prompt, correlation_id)| {
                audio_input.validate_source_size()?;
                params.max_tokens = params.max_tokens.max(1);
                let runtime_request = match audio_input {
                    OwnedSpeechAudioInput::Base64(audio_base64) => {
                        AudioChatRuntimeRequest::speech_to_speech_base64(
                            variant,
                            audio_base64,
                            messages,
                            params,
                            system_prompt,
                            correlation_id,
                            runtime_context,
                        )?
                    }
                    OwnedSpeechAudioInput::Bytes(audio_bytes) => {
                        AudioChatRuntimeRequest::speech_to_speech_bytes(
                            variant,
                            audio_bytes,
                            messages,
                            params,
                            system_prompt,
                            correlation_id,
                            runtime_context,
                        )?
                    }
                };
                Ok(runtime_request.with_tools(tools).into_engine_request())
            },
        )
        .await
    }

    pub async fn speech_to_speech_generate_bytes_with_variant(
        &self,
        variant: ModelVariant,
        audio_bytes: &[u8],
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        system_prompt: Option<&str>,
        correlation_id: Option<&str>,
    ) -> Result<SpeechToSpeechGeneration> {
        let reply = async {
            let admitted = self
                .build_speech_to_speech_request(
                    variant,
                    SpeechAudioInput::Bytes(audio_bytes),
                    messages,
                    Vec::new(),
                    params,
                    system_prompt,
                    correlation_id,
                    RuntimeRequestContext::default(),
                    false,
                )
                .await?;
            self.run_admitted_request(admitted).await
        };
        let (output, transcript) = tokio::try_join!(
            reply,
            self.lfm3_audio_turn_transcript(
                variant,
                SpeechAudioInput::Bytes(audio_bytes),
                correlation_id,
                RuntimeRequestContext::default(),
            )
        )?;
        Ok(SpeechToSpeechGeneration {
            text: output.text.unwrap_or_default(),
            samples: output.audio.samples,
            sample_rate: output.audio.sample_rate,
            input_transcription: transcript.or(output.input_transcription),
            generation_time_ms: output.generation_time.as_secs_f64() * 1000.0,
        })
    }

    pub async fn speech_to_speech_generate_with_variant(
        &self,
        variant: ModelVariant,
        audio_base64: &str,
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        system_prompt: Option<&str>,
        correlation_id: Option<&str>,
    ) -> Result<SpeechToSpeechGeneration> {
        let reply = async {
            let admitted = self
                .build_speech_to_speech_request(
                    variant,
                    SpeechAudioInput::Base64(audio_base64),
                    messages,
                    Vec::new(),
                    params,
                    system_prompt,
                    correlation_id,
                    RuntimeRequestContext::default(),
                    false,
                )
                .await?;
            self.run_admitted_request(admitted).await
        };
        let (output, transcript) = tokio::try_join!(
            reply,
            self.lfm3_audio_turn_transcript(
                variant,
                SpeechAudioInput::Base64(audio_base64),
                correlation_id,
                RuntimeRequestContext::default(),
            )
        )?;
        Ok(SpeechToSpeechGeneration {
            text: output.text.unwrap_or_default(),
            samples: output.audio.samples,
            sample_rate: output.audio.sample_rate,
            input_transcription: transcript.or(output.input_transcription),
            generation_time_ms: output.generation_time.as_secs_f64() * 1000.0,
        })
    }

    pub async fn speech_to_speech_generate_streaming_bytes_with_variant<F>(
        &self,
        variant: ModelVariant,
        audio_bytes: &[u8],
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        system_prompt: Option<&str>,
        correlation_id: Option<&str>,
        mut on_chunk: F,
    ) -> Result<SpeechToSpeechGeneration>
    where
        F: FnMut(StreamingOutput) + Send + 'static,
    {
        self.speech_to_speech_generate_streaming_bytes_with_variant_and_runtime_context(
            variant,
            audio_bytes,
            messages,
            params,
            system_prompt,
            correlation_id,
            RuntimeRequestContext::default(),
            move |chunk| {
                on_chunk(chunk);
                std::future::ready(Ok(()))
            },
        )
        .await
    }

    /// Stream a speech-to-speech reply into `on_chunk`, awaiting each chunk
    /// before the next is taken: a consumer that waits for its client (a
    /// voice session's audio credit) holds generation back, and an error
    /// from it cancels the reply at its next token (SPK-F5).
    #[allow(clippy::too_many_arguments)]
    pub async fn speech_to_speech_generate_streaming_bytes_with_variant_and_runtime_context<
        F,
        Fut,
    >(
        &self,
        variant: ModelVariant,
        audio_bytes: &[u8],
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        system_prompt: Option<&str>,
        correlation_id: Option<&str>,
        runtime_context: RuntimeRequestContext,
        on_chunk: F,
    ) -> Result<SpeechToSpeechGeneration>
    where
        F: FnMut(StreamingOutput) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Result<()>> + Send,
    {
        self.speech_to_speech_round_streaming_bytes(
            variant,
            audio_bytes,
            messages,
            Vec::new(),
            true,
            params,
            system_prompt,
            correlation_id,
            runtime_context,
            |_: &str| {},
            on_chunk,
        )
        .await
    }

    /// One model round of a spoken turn: the reply to `audio_bytes` after
    /// `messages`, with the `tools` it may call (LFM3-Audio), streamed to
    /// `on_chunk`. A tool round's continuation passes the round so far in
    /// `messages` (the spoken turn as its `<|audio|>` user turn, then the
    /// calls and their results) and `transcribe: false`, as the first round
    /// already transcribed the turn.
    ///
    /// LFM3-Audio transcribes the turn beside the reply; `on_transcript`
    /// gets that transcript the moment it is ready, usually while the reply
    /// still streams. A model that reports its transcript with the reply
    /// leaves it to the result's `input_transcription`.
    #[allow(clippy::too_many_arguments)]
    pub async fn speech_to_speech_round_streaming_bytes<F, Fut, T>(
        &self,
        variant: ModelVariant,
        audio_bytes: &[u8],
        messages: Vec<ChatMessage>,
        tools: Vec<serde_json::Value>,
        transcribe: bool,
        params: GenerationParams,
        system_prompt: Option<&str>,
        correlation_id: Option<&str>,
        runtime_context: RuntimeRequestContext,
        on_transcript: T,
        mut on_chunk: F,
    ) -> Result<SpeechToSpeechGeneration>
    where
        F: FnMut(StreamingOutput) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Result<()>> + Send,
        T: FnOnce(&str) + Send,
    {
        if !tools.is_empty() && variant.family() != ModelFamily::Lfm3Audio {
            return Err(Error::InvalidInput(format!(
                "{variant} cannot call tools in a spoken turn; LFM3-Audio can"
            )));
        }
        let reply = async {
            let admitted = self
                .build_speech_to_speech_request(
                    variant,
                    SpeechAudioInput::Bytes(audio_bytes),
                    messages,
                    tools,
                    params,
                    system_prompt,
                    correlation_id,
                    runtime_context,
                    true,
                )
                .await?;
            let mut streamed_text = String::new();
            let mut streamed_samples = Vec::new();
            let mut streamed_sample_rate = 24_000u32;
            let output = self
                .run_admitted_streaming_request(admitted, |chunk| {
                    if let Some(delta) = chunk.text.as_ref() {
                        streamed_text.push_str(delta);
                    }
                    if !chunk.samples.is_empty() {
                        streamed_sample_rate = chunk.sample_rate.max(1);
                        streamed_samples.extend_from_slice(&chunk.samples);
                    }
                    on_chunk(chunk)
                })
                .await?;
            Ok((
                output,
                streamed_text,
                streamed_samples,
                streamed_sample_rate,
            ))
        };
        let transcript = async {
            if !transcribe {
                return Ok(None);
            }
            let transcript = self
                .lfm3_audio_turn_transcript(
                    variant,
                    SpeechAudioInput::Bytes(audio_bytes),
                    correlation_id,
                    runtime_context,
                )
                .await?;
            if let Some(text) = transcript.as_deref() {
                on_transcript(text);
            }
            Ok::<_, Error>(transcript)
        };
        let ((output, streamed_text, streamed_samples, streamed_sample_rate), transcript) =
            tokio::try_join!(reply, transcript)?;

        Ok(SpeechToSpeechGeneration {
            text: output.text.unwrap_or(streamed_text),
            samples: if output.audio.samples.is_empty() {
                streamed_samples
            } else {
                output.audio.samples
            },
            sample_rate: if output.audio.sample_rate > 0 {
                output.audio.sample_rate
            } else {
                streamed_sample_rate
            },
            input_transcription: transcript
                .or(output.input_transcription)
                .filter(|_| transcribe),
            generation_time_ms: output.generation_time.as_secs_f64() * 1000.0,
        })
    }

    pub async fn speech_to_speech_generate_streaming_bytes<F>(
        &self,
        audio_bytes: &[u8],
        model_id: Option<&str>,
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        system_prompt: Option<&str>,
        on_chunk: F,
    ) -> Result<SpeechToSpeechGeneration>
    where
        F: FnMut(StreamingOutput) + Send + 'static,
    {
        let variant = resolve_audio_chat_variant(model_id)?;
        self.speech_to_speech_generate_streaming_bytes_with_variant(
            variant,
            audio_bytes,
            messages,
            params,
            system_prompt,
            None,
            on_chunk,
        )
        .await
    }

    pub async fn speech_to_speech_generate_bytes(
        &self,
        audio_bytes: &[u8],
        model_id: Option<&str>,
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        system_prompt: Option<&str>,
    ) -> Result<SpeechToSpeechGeneration> {
        let variant = resolve_audio_chat_variant(model_id)?;
        self.speech_to_speech_generate_bytes_with_variant(
            variant,
            audio_bytes,
            messages,
            params,
            system_prompt,
            None,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_audio_chat_variant_defaults_to_lfm3_audio() {
        let variant = resolve_audio_chat_variant(None).expect("default variant");
        assert_eq!(variant, ModelVariant::Lfm3Audio2BGguf);
    }

    #[test]
    fn resolve_audio_chat_variant_rejects_non_audio_chat_models() {
        let err =
            resolve_audio_chat_variant(Some("Qwen3.5-4B")).expect_err("expected rejection");
        assert!(err.to_string().contains("not an audio-chat model"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn speech_to_speech_preparation_honors_deadline_before_model_lookup() {
        let runtime = RuntimeService::new(crate::config::EngineConfig::default()).expect("runtime");
        let deadline = std::time::Instant::now() - std::time::Duration::from_millis(1);
        let context = RuntimeRequestContext::default().with_deadline(deadline);

        let result = runtime
            .build_speech_to_speech_request(
                ModelVariant::Lfm25Audio15BGguf,
                SpeechAudioInput::Base64("AAAA"),
                Vec::new(),
                Vec::new(),
                GenerationParams::default(),
                None,
                None,
                context,
                false,
            )
            .await;

        assert!(matches!(result, Err(Error::Timeout(_))));
    }

    /// SPK-F5 live: a consumer that gives up at the reply's first audio
    /// stops it at the next token. The model used to run the reply to its
    /// end on the device, so the next turn queued behind the abandoned one.
    /// The device is now free again well within the time the reply took to
    /// reach its first audio.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_cancelled_reply_stops_generating_at_once_if_env_set() {
        use std::io::Write;
        use std::time::{Duration, Instant};
        let Some(models_dir) = std::env::var_os("IZWI_LFM25_AUDIO_MODELS_DIR") else {
            let _ = writeln!(
                std::io::stderr(),
                "IZWI_LFM25_AUDIO_MODELS_DIR unset; not run"
            );
            return;
        };
        let runtime = RuntimeService::new(crate::config::EngineConfig {
            models_dir: models_dir.into(),
            ..Default::default()
        })
        .expect("runtime");
        let variant = ModelVariant::Lfm25Audio15BGguf;
        runtime.load_model(variant).await.expect("load LFM2.5 Audio");
        let audio = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/fox.wav"),
        )
        .expect("fixture");
        let started = Instant::now();
        let first_audio = std::sync::Arc::new(std::sync::Mutex::new(None::<Instant>));
        let result = runtime
            .speech_to_speech_generate_streaming_bytes_with_variant_and_runtime_context(
                variant,
                &audio,
                Vec::new(),
                GenerationParams {
                    max_tokens: 1024,
                    ..Default::default()
                },
                Some("Retell what you heard as a long, detailed story."),
                None,
                RuntimeRequestContext::default(),
                {
                    let first_audio = first_audio.clone();
                    move |chunk| {
                        if chunk.samples.is_empty() {
                            return std::future::ready(Ok(()));
                        }
                        first_audio.lock().unwrap().get_or_insert_with(Instant::now);
                        std::future::ready(Err(Error::Cancelled("client went away".into())))
                    }
                },
            )
            .await;
        assert!(result.is_err(), "the reply was cancelled");
        let to_first_audio = first_audio
            .lock()
            .unwrap()
            .expect("the reply produced audio")
            .duration_since(started);
        let cancelled_at = Instant::now();
        while runtime.coordinator_snapshot().active_executions > 0 {
            assert!(
                cancelled_at.elapsed() < to_first_audio * 4,
                "still generating {:?} after the cancel (first audio after {to_first_audio:?})",
                cancelled_at.elapsed()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let stopped_after = cancelled_at.elapsed();
        let _ = writeln!(
            std::io::stderr(),
            "first audio after {to_first_audio:?}; device free {stopped_after:?} after the cancel"
        );
        assert!(
            stopped_after < to_first_audio,
            "device busy {stopped_after:?} after the cancel (first audio after {to_first_audio:?})"
        );
    }
}
