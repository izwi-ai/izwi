//! ASR execution preparation: loaded models, prepared audio and encoder
//! artifacts, and stage costs.

use super::*;
use crate::backends::DeviceOwned;
use crate::models::architectures::voxtral::realtime::VoxtralOfflinePreparedAudio;
use crate::models::registry::VoxtralModelLease;

impl EngineCoreRequest {
    pub(crate) fn install_asr_execution_model(
        &mut self,
        model_variant: ModelVariant,
        model: AsrModelLease,
    ) -> Result<()> {
        if self.task_type != TaskType::ASR || self.model_variant != Some(model_variant) {
            return Err(Error::InvalidInput(format!(
                "ASR request {} model preparation does not match its routed task/model",
                self.id
            )));
        }
        let prepared_continuous_cost = self
            .uses_asr_retained_sequence()
            .then(|| {
                Self::continuous_asr_stage_cost(self.execution_adapter_binding.as_ref(), &model)
            })
            .transpose()?
            .flatten();
        self.prepared_stage_costs.clear();
        self.incremental_model_execution_ready = Some(IncrementalModelExecutionReady {
            model_variant,
            model: PreparedIncrementalModel::Asr(model),
            qwen_tts: None,
            lfm25_audio_tts: None,
            vibevoice_tts: None,
            vibevoice_tts_params: None,
            fish_s2_tts: None,
            fish_s2_tts_params: None,
            audio8_tts: None,
            audio8_tts_params: None,
            fish_drama3_tts: None,
            fish_drama3_tts_params: None,
            voxtral_tts: None,
            voxtral_tts_params: None,
            chatterbox_tts: None,
            chatterbox_tts_params: None,
            maya1_tts: None,
            maya1_tts_params: None,
            ming_tts: None,
            ming_tts_params: None,
            maya2_tts: None,
            maya2_tts_params: None,
            lfm3_audio: None,
            nemotron_transcribe: None,
            sov_transcribe: None,
            kokoro_tts: None,
        });
        if let Some((stage_id, cost)) = prepared_continuous_cost {
            self.install_prepared_stage_cost(stage_id, cost)?;
        }
        Ok(())
    }

    /// A Nemotron 3.5 Transcribe request becomes a retained row: its prompt
    /// (text around the audio positions) prefills in resumable spans and
    /// its decode budget is the prepared one, bounded by the row's context.
    pub(crate) fn install_nemotron_transcribe_execution_model(
        &mut self,
        model_variant: ModelVariant,
        model: AsrModelLease,
        artifact: Arc<crate::models::architectures::nemotron_transcribe::NemotronPreparedArtifact>,
        max_sequence_tokens: usize,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::NemotronTranscribeAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
        {
            return Err(Error::InvalidInput(format!(
                "Nemotron 3.5 Transcribe request {} preparation does not match its routed model",
                self.id
            )));
        }
        let prompt = artifact.prompt_tokens();
        if prompt == 0 || prompt >= max_sequence_tokens {
            return Err(Error::ContextLengthExceeded(format!(
                "Nemotron 3.5 Transcribe request {}: a {prompt}-token prompt does not fit a {max_sequence_tokens}-token row",
                self.id
            )));
        }
        self.prepared_sequence_input_tokens = Some(prompt);
        self.params.max_tokens = artifact
            .max_new_tokens
            .min(max_sequence_tokens - prompt)
            .max(1);
        self.prepared_asr_execution_shape = Some(PreparedAsrExecutionShape::RetainedSequence {
            input_tokens: prompt,
        });
        self.prepared_stage_costs.clear();
        self.incremental_model_execution_ready = Some(IncrementalModelExecutionReady {
            model_variant,
            model: PreparedIncrementalModel::Asr(model),
            qwen_tts: None,
            lfm25_audio_tts: None,
            vibevoice_tts: None,
            vibevoice_tts_params: None,
            fish_s2_tts: None,
            fish_s2_tts_params: None,
            audio8_tts: None,
            audio8_tts_params: None,
            fish_drama3_tts: None,
            fish_drama3_tts_params: None,
            voxtral_tts: None,
            voxtral_tts_params: None,
            chatterbox_tts: None,
            chatterbox_tts_params: None,
            maya1_tts: None,
            maya1_tts_params: None,
            ming_tts: None,
            ming_tts_params: None,
            maya2_tts: None,
            maya2_tts_params: None,
            lfm3_audio: None,
            nemotron_transcribe: Some(artifact),
            sov_transcribe: None,
            kokoro_tts: None,
        });
        Ok(())
    }

    /// Prepares a Nemotron 3.5 Transcribe row on the host: the decoded and
    /// resampled audio's log-mel and statistics, the window plan, the prompt
    /// (instruction from the request's language, prompt, context terms and
    /// translation target) and the decode budget; then installs it. No device
    /// work: the perception windows encode inside the prefill spans.
    pub(crate) fn prepare_nemotron_transcribe_row(
        &mut self,
        model_variant: ModelVariant,
        model: AsrModelLease,
        max_sequence_tokens: usize,
    ) -> Result<()> {
        use crate::models::architectures::nemotron_transcribe::{
            NemotronPromptOptions, NemotronTranscribeRequest,
        };
        let (samples, sample_rate) = super::super::executor::decode_request_audio_with_rate(self)?;
        // Admission claims the row's pages for `max_tokens` in full: narrow
        // an omitted budget to the decode this audio's duration plans, so
        // concurrent rows share the retained pool instead of each claiming
        // the card's 16,384 tokens.
        self.params.max_tokens = crate::runtime::nemotron_transcribe_asr_planned_max_tokens(
            self,
            samples.len() as f32 / sample_rate.max(1) as f32,
        );
        let language = self
            .asr_language_for_execution()
            .map(str::trim)
            .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
            .map(str::to_string);
        let request = NemotronTranscribeRequest {
            prompt: NemotronPromptOptions {
                language,
                context_terms: self.asr_task.keywords.clone(),
                translate_to: self.asr_task.translate_to.clone(),
                speaker_attribution: self.asr_task.speaker_attribution,
                verbatim: false,
                instruction_override: self
                    .asr_prompt_for_execution()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string),
            },
            max_new_tokens: Some(self.params.max_tokens.max(1)),
            word_timestamps: self.asr_native_word_timestamps,
        };
        let artifact = Arc::new(model.nemotron_transcribe()?.prepare_audio(
            &samples,
            sample_rate,
            request,
        )?);
        // The row keeps its decoded audio as the other ASR families do, so
        // the request's materialized host usage only grows.
        self.install_prepared_asr_audio(model_variant, samples, sample_rate)?;
        self.install_nemotron_transcribe_execution_model(
            model_variant,
            model,
            artifact,
            max_sequence_tokens,
        )
    }

    pub(crate) fn prepared_nemotron_transcribe_artifact_for_executor(
        &self,
    ) -> Result<
        Option<Arc<crate::models::architectures::nemotron_transcribe::NemotronPreparedArtifact>>,
    > {
        self.validate_incremental_model_execution_preparation()?;
        Ok(self
            .incremental_model_execution_ready
            .as_ref()
            .and_then(|ready| ready.nemotron_transcribe.clone()))
    }

    /// A SOV-Transcribe request becomes a retained row: its prompt (text
    /// around the audio positions) prefills in resumable spans and its
    /// decode budget is the prepared one, bounded by the row's context.
    pub(crate) fn install_sov_transcribe_execution_model(
        &mut self,
        model_variant: ModelVariant,
        model: AsrModelLease,
        artifact: Arc<crate::models::architectures::sov_transcribe::SovPreparedArtifact>,
        max_sequence_tokens: usize,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::SovTranscribeAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
        {
            return Err(Error::InvalidInput(format!(
                "SOV-Transcribe request {} preparation does not match its routed model",
                self.id
            )));
        }
        let prompt = artifact.prompt_tokens();
        if prompt == 0 || prompt >= max_sequence_tokens {
            return Err(Error::ContextLengthExceeded(format!(
                "SOV-Transcribe request {}: a {prompt}-token prompt does not fit a {max_sequence_tokens}-token row",
                self.id
            )));
        }
        self.prepared_sequence_input_tokens = Some(prompt);
        self.params.max_tokens = artifact
            .max_new_tokens
            .min(max_sequence_tokens - prompt)
            .max(1);
        self.prepared_asr_execution_shape = Some(PreparedAsrExecutionShape::RetainedSequence {
            input_tokens: prompt,
        });
        self.prepared_stage_costs.clear();
        self.incremental_model_execution_ready = Some(IncrementalModelExecutionReady {
            model_variant,
            model: PreparedIncrementalModel::Asr(model),
            qwen_tts: None,
            lfm25_audio_tts: None,
            vibevoice_tts: None,
            vibevoice_tts_params: None,
            fish_s2_tts: None,
            fish_s2_tts_params: None,
            audio8_tts: None,
            audio8_tts_params: None,
            fish_drama3_tts: None,
            fish_drama3_tts_params: None,
            voxtral_tts: None,
            voxtral_tts_params: None,
            chatterbox_tts: None,
            chatterbox_tts_params: None,
            maya1_tts: None,
            maya1_tts_params: None,
            ming_tts: None,
            ming_tts_params: None,
            maya2_tts: None,
            maya2_tts_params: None,
            lfm3_audio: None,
            nemotron_transcribe: None,
            sov_transcribe: Some(artifact),
            kokoro_tts: None,
        });
        Ok(())
    }

    /// Prepares a SOV-Transcribe row on the host: the decoded and resampled
    /// audio's whole-clip log-mel and window plan, the prompt (instruction
    /// from the request's prompt, language and keywords) and the decode
    /// budget; then installs it. No device work: the windows encode inside
    /// the row's first prefill span.
    pub(crate) fn prepare_sov_transcribe_row(
        &mut self,
        model_variant: ModelVariant,
        model: AsrModelLease,
        max_sequence_tokens: usize,
    ) -> Result<()> {
        use crate::models::architectures::sov_transcribe::SovTranscribeRequest;
        let (samples, sample_rate) = super::super::executor::decode_request_audio_with_rate(self)?;
        // Admission claims the row's pages for `max_tokens` in full: narrow
        // an omitted budget to the decode this audio's duration plans, so
        // concurrent rows share the retained pool.
        self.params.max_tokens = crate::runtime::sov_transcribe_asr_planned_max_tokens(
            self,
            samples.len() as f32 / sample_rate.max(1) as f32,
        );
        let request = SovTranscribeRequest {
            prompt: crate::runtime::sov_transcribe_prompt_options(
                self.asr_language_for_execution(),
                self.asr_prompt_for_execution(),
                &self.asr_task,
            ),
            max_new_tokens: Some(self.params.max_tokens.max(1)),
        };
        let artifact = Arc::new(model.sov_transcribe()?.prepare_audio(
            &samples,
            sample_rate,
            request,
        )?);
        self.install_prepared_asr_audio(model_variant, samples, sample_rate)?;
        self.install_sov_transcribe_execution_model(
            model_variant,
            model,
            artifact,
            max_sequence_tokens,
        )
    }

    pub(crate) fn prepared_sov_transcribe_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<crate::models::architectures::sov_transcribe::SovPreparedArtifact>>>
    {
        self.validate_incremental_model_execution_preparation()?;
        Ok(self
            .incremental_model_execution_ready
            .as_ref()
            .and_then(|ready| ready.sov_transcribe.clone()))
    }

    pub(crate) fn install_lfm25_audio_asr_execution_model(
        &mut self,
        model_variant: ModelVariant,
        model: Lfm25AudioModelLease,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::Lfm25Audio
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
        {
            return Err(Error::InvalidInput(format!(
                "LFM2.5 Audio ASR request {} model preparation does not match its routed task/model",
                self.id
            )));
        }
        // The service path installs the encoder artifact before the model
        // lease, when the stage costs cannot be priced yet; price them here
        // from the artifact's prompt so the stages are never admitted as free
        // (LFA-2).
        let prepared_costs = match self.prepared_lfm25_audio_asr_artifact_for_executor()? {
            Some(artifact) => Self::lfm25_audio_asr_stage_costs(
                self.execution_adapter_binding.as_ref(),
                &model,
                artifact.prompt_tokens,
                self.params.max_tokens,
            )?,
            None => Vec::new(),
        };
        self.prepared_stage_costs.clear();
        self.incremental_model_execution_ready = Some(IncrementalModelExecutionReady {
            model_variant,
            model: PreparedIncrementalModel::Lfm25AudioAsr(model),
            qwen_tts: None,
            lfm25_audio_tts: None,
            vibevoice_tts: None,
            vibevoice_tts_params: None,
            fish_s2_tts: None,
            fish_s2_tts_params: None,
            audio8_tts: None,
            audio8_tts_params: None,
            fish_drama3_tts: None,
            fish_drama3_tts_params: None,
            voxtral_tts: None,
            voxtral_tts_params: None,
            chatterbox_tts: None,
            chatterbox_tts_params: None,
            maya1_tts: None,
            maya1_tts_params: None,
            ming_tts: None,
            ming_tts_params: None,
            maya2_tts: None,
            maya2_tts_params: None,
            lfm3_audio: None,
            nemotron_transcribe: None,
            sov_transcribe: None,
            kokoro_tts: None,
        });
        for (stage_id, cost) in prepared_costs {
            self.install_prepared_stage_cost(stage_id, cost)?;
        }
        Ok(())
    }

    pub(super) fn continuous_asr_stage_cost(
        binding: Option<&super::super::ExecutionAdapterBinding>,
        model: &NativeAsrModel,
    ) -> Result<Option<(StageId, WorkCost)>> {
        let Some(stage) = binding.and_then(|binding| {
            binding
                .stages
                .iter()
                .find(|stage| stage.batch_mode == super::super::NativeBatchMode::Continuous)
        }) else {
            return Ok(None);
        };
        if matches!(model, NativeAsrModel::Parakeet(_)) {
            let cost = WorkCost::new(
                1,
                1,
                crate::models::architectures::parakeet::asr::PARAKEET_RETAINED_WORKSPACE_PER_ROW_BYTES,
            );
            if !cost
                .workspace
                .workspace_bytes()
                .is_ok_and(|bytes| bytes <= stage.max_workspace_bytes)
            {
                return Err(Error::Overloaded(
                    "Parakeet retained decode workspace exceeds its loaded adapter budget"
                        .to_string(),
                ));
            }
            return Ok(Some((stage.id, cost)));
        }
        if matches!(model, NativeAsrModel::Nemotron(_)) {
            let cost = WorkCost::new(
                1,
                1,
                crate::models::architectures::nemotron::asr::NEMOTRON_RETAINED_WORKSPACE_PER_ROW_BYTES,
            );
            if !cost
                .workspace
                .workspace_bytes()
                .is_ok_and(|bytes| bytes <= stage.max_workspace_bytes)
            {
                return Err(Error::Overloaded(
                    "Nemotron retained decode workspace exceeds its loaded adapter budget"
                        .to_string(),
                ));
            }
            return Ok(Some((stage.id, cost)));
        }
        if !model.supports_continuous_decode_batch() {
            return Err(Error::InvalidInput(
                "loaded adapter selected continuous decode for an incompatible ASR model"
                    .to_string(),
            ));
        }
        let accelerator_bytes = model.continuous_decode_batch_workspace_per_row_bytes()?;
        let host_bytes = super::super::continuous_asr_host_workspace_per_row_bytes()?;
        let cost = WorkCost::with_workspace(
            1,
            1,
            ResourceVector {
                host_bytes: ResourceAmount::Known(host_bytes),
                temporary_bytes: ResourceAmount::Known(accelerator_bytes),
                ..ResourceVector::zero()
            },
        );
        if super::super::continuous_asr_workspace_per_row_bytes(accelerator_bytes)?
            > stage.max_workspace_bytes
        {
            return Err(Error::Overloaded(
                "continuous ASR decode workspace exceeds its loaded adapter budget".to_string(),
            ));
        }
        Ok(Some((stage.id, cost)))
    }

    pub(super) fn lfm25_audio_asr_stage_costs(
        binding: Option<&super::super::ExecutionAdapterBinding>,
        model: &crate::models::registry::NativeAudioChatModel,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<Vec<(StageId, WorkCost)>> {
        Self::lfm25_audio_asr_stage_costs_from_envelopes(binding, |selector| {
            // Reserve a complete prompt span even when the scheduler divides
            // it into smaller quanta. This also bounds singleton span prefill;
            // the per-row cost is aggregated once by physical batch admission.
            if selector == super::super::StageWorkSelector::SequencePrefill {
                model.lfm25_audio_asr_prefill_resource_envelope(0, prompt_tokens, prompt_tokens)
            } else {
                let position = prompt_tokens
                    .checked_add(max_new_tokens.max(1))
                    .and_then(|value| value.checked_sub(1))
                    .ok_or_else(|| {
                        Error::Overloaded("LFM2.5 Audio ASR decode position overflowed".into())
                    })?;
                model.lfm25_audio_asr_decode_resource_envelope(position)
            }
        })
    }

    pub(super) fn lfm25_audio_asr_stage_costs_from_envelopes(
        binding: Option<&super::super::ExecutionAdapterBinding>,
        mut envelope_for: impl FnMut(
            super::super::StageWorkSelector,
        ) -> Result<
            crate::models::architectures::lfm25_audio::model::Lfm25AudioAsrStepResourceEnvelope,
        >,
    ) -> Result<Vec<(StageId, WorkCost)>> {
        let Some(binding) = binding else {
            return Ok(Vec::new());
        };
        let mut costs = Vec::new();
        for stage in binding.stages.iter().filter(|stage| {
            matches!(
                stage.selector,
                super::super::StageWorkSelector::SequencePrefill
                    | super::super::StageWorkSelector::SequenceDecode
            )
        }) {
            let envelope = envelope_for(stage.selector)?;
            let cost = WorkCost::with_workspace(
                envelope.work_units,
                envelope.materialized_tensor_elements,
                ResourceVector {
                    host_bytes: ResourceAmount::Known(envelope.host_workspace_bytes),
                    device_bytes: ResourceAmount::Known(envelope.device_workspace_bytes),
                    unified_bytes: ResourceAmount::Known(envelope.unified_workspace_bytes),
                    ..ResourceVector::zero()
                },
            );
            if !cost
                .workspace
                .workspace_bytes()
                .is_ok_and(|bytes| bytes <= stage.max_workspace_bytes)
            {
                return Err(Error::Overloaded(
                    "LFM2.5 Audio ASR workspace exceeds its loaded adapter budget".into(),
                ));
            }
            costs.push((stage.id, cost));
        }
        Ok(costs)
    }

    pub(crate) fn install_prepared_asr_audio(
        &mut self,
        model_variant: ModelVariant,
        samples: Vec<f32>,
        sample_rate: u32,
    ) -> Result<()> {
        if sample_rate == 0 || samples.is_empty() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} decoded to an empty or zero-rate audio artifact",
                self.id
            )));
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "ASR request {} decoded to non-finite audio samples",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if let Some(current) = self.prepared_asr_audio.as_ref() {
            if current.model_variant == model_variant
                && current.sample_rate == sample_rate
                && current.source_fingerprint == source_fingerprint
                && current.samples.as_ref() == samples.as_slice()
            {
                return Ok(());
            }
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed its prepared decoded-audio artifact",
                self.id
            )));
        }
        self.prepared_asr_audio = Some(PreparedAsrAudio {
            model_variant,
            samples: Arc::from(samples.into_boxed_slice()),
            sample_rate,
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_asr_audio_for_executor(&self) -> Result<Option<(Arc<[f32]>, u32)>> {
        let Some(prepared) = self.prepared_asr_audio.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after decoded-audio preparation",
                self.id
            )));
        }
        Ok(Some((prepared.samples.clone(), prepared.sample_rate)))
    }

    /// Duration of the canonical input audio decoded at preparation. ASR
    /// executors report generated audio, which is empty for transcription, so
    /// this is the request's record of how much audio it transcribes.
    pub(crate) fn prepared_asr_input_duration_secs(&self) -> Option<f32> {
        self.prepared_asr_audio
            .as_ref()
            .map(|prepared| (prepared.samples.len() as f64 / prepared.sample_rate as f64) as f32)
    }

    pub(crate) fn prepared_asr_audio_retained_bytes(&self) -> Result<usize> {
        self.prepared_asr_audio.as_ref().map_or(Ok(0), |prepared| {
            prepared
                .samples
                .len()
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| {
                    Error::Overloaded("prepared ASR decoded-audio storage overflowed".to_string())
                })
        })
    }

    pub(crate) fn install_prepared_asr_encoder_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<Qwen3AsrPreparedAudio>,
    ) -> Result<()> {
        if self.task_type != TaskType::ASR || self.model_variant != Some(model_variant) {
            return Err(Error::InvalidInput(format!(
                "ASR request {} encoder artifact does not match its routed task/model",
                self.id
            )));
        }
        if self.uses_asr_long_form_atomic() {
            return Err(Error::InvalidInput(format!(
                "long-form ASR request {} cannot retain a normal-route encoder artifact",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if let Some(current) = self.prepared_asr_encoder_artifact.as_ref() {
            if current.model_variant == model_variant
                && current.source_fingerprint == source_fingerprint
                && matches!(&*current.artifact, PreparedAsrEncoderArtifactValue::Qwen3(value) if Arc::ptr_eq(value, &artifact))
            {
                return Ok(());
            }
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed its prepared encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::Qwen3(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_asr_encoder_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<Qwen3AsrPreparedAudio>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after encoder preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::Qwen3(value) => Ok(Some(value.clone())),
            PreparedAsrEncoderArtifactValue::Whisper(_)
            | PreparedAsrEncoderArtifactValue::CohereTranscribe2(_)
            | PreparedAsrEncoderArtifactValue::VibeVoice(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech5(_)
            | PreparedAsrEncoderArtifactValue::Rumble(_)
            | PreparedAsrEncoderArtifactValue::Lfm25Audio(_)
            | PreparedAsrEncoderArtifactValue::Parakeet(_)
            | PreparedAsrEncoderArtifactValue::Nemotron(_)
            | PreparedAsrEncoderArtifactValue::Voxtral(_) => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Qwen3 accessor".into(),
            )),
        }
    }

    pub(crate) fn install_prepared_whisper_window(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<WhisperPreparedWindow>,
    ) -> Result<()> {
        if model_variant.family() != crate::catalog::ModelFamily::WhisperAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Whisper artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::Whisper(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_whisper_window_for_executor(
        &self,
    ) -> Result<Option<Arc<WhisperPreparedWindow>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Whisper encoder preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::Whisper(value) => Ok(Some(value.clone())),
            PreparedAsrEncoderArtifactValue::Qwen3(_)
            | PreparedAsrEncoderArtifactValue::CohereTranscribe2(_)
            | PreparedAsrEncoderArtifactValue::VibeVoice(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech5(_)
            | PreparedAsrEncoderArtifactValue::Rumble(_)
            | PreparedAsrEncoderArtifactValue::Lfm25Audio(_)
            | PreparedAsrEncoderArtifactValue::Parakeet(_)
            | PreparedAsrEncoderArtifactValue::Nemotron(_)
            | PreparedAsrEncoderArtifactValue::Voxtral(_) => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Whisper accessor".into(),
            )),
        }
    }

    pub(crate) fn install_prepared_cohere_transcribe2_window(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<CohereTranscribe2PreparedWindow>,
    ) -> Result<()> {
        if model_variant.family() != crate::catalog::ModelFamily::CohereTranscribe2Asr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Cohere Transcribe 2 artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::CohereTranscribe2(
                artifact,
            )),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_cohere_transcribe2_window_for_executor(
        &self,
    ) -> Result<Option<Arc<CohereTranscribe2PreparedWindow>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Cohere Transcribe 2 encoder preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::CohereTranscribe2(value) => Ok(Some(value.clone())),
            _ => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Cohere Transcribe 2 accessor"
                    .into(),
            )),
        }
    }

    pub(crate) fn install_prepared_vibevoice_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<VibeVoiceAsrPreparedArtifact>,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::VibeVoiceAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} VibeVoice artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::VibeVoice(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_vibevoice_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<VibeVoiceAsrPreparedArtifact>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after VibeVoice encoder preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::VibeVoice(value) => Ok(Some(value.clone())),
            PreparedAsrEncoderArtifactValue::Qwen3(_)
            | PreparedAsrEncoderArtifactValue::Whisper(_)
            | PreparedAsrEncoderArtifactValue::CohereTranscribe2(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech5(_)
            | PreparedAsrEncoderArtifactValue::Rumble(_)
            | PreparedAsrEncoderArtifactValue::Lfm25Audio(_)
            | PreparedAsrEncoderArtifactValue::Parakeet(_)
            | PreparedAsrEncoderArtifactValue::Nemotron(_)
            | PreparedAsrEncoderArtifactValue::Voxtral(_) => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the VibeVoice accessor".into(),
            )),
        }
    }

    pub(crate) fn install_prepared_granite_speech_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<GraniteSpeechPreparedPromptArtifact>,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::GraniteSpeechAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Granite Speech artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::GraniteSpeech(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn install_prepared_granite_speech5_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<GraniteSpeech5PreparedPromptArtifact>,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::GraniteSpeech5Asr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Granite Speech 5.0 artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::GraniteSpeech5(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_granite_speech5_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<GraniteSpeech5PreparedPromptArtifact>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Granite Speech 5.0 preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::GraniteSpeech5(value) => Ok(Some(value.clone())),
            _ => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Granite Speech 5.0 accessor"
                    .into(),
            )),
        }
    }

    pub(crate) fn install_prepared_rumble_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<RumblePreparedPromptArtifact>,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::RumbleAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Rumble artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::Rumble(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_rumble_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<RumblePreparedPromptArtifact>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Rumble preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::Rumble(value) => Ok(Some(value.clone())),
            _ => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Rumble accessor".into(),
            )),
        }
    }

    pub(crate) fn prepared_granite_speech_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<GraniteSpeechPreparedPromptArtifact>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Granite Speech preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::GraniteSpeech(value) => Ok(Some(value.clone())),
            PreparedAsrEncoderArtifactValue::Qwen3(_)
            | PreparedAsrEncoderArtifactValue::Whisper(_)
            | PreparedAsrEncoderArtifactValue::CohereTranscribe2(_)
            | PreparedAsrEncoderArtifactValue::VibeVoice(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech5(_)
            | PreparedAsrEncoderArtifactValue::Rumble(_)
            | PreparedAsrEncoderArtifactValue::Lfm25Audio(_)
            | PreparedAsrEncoderArtifactValue::Parakeet(_)
            | PreparedAsrEncoderArtifactValue::Nemotron(_)
            | PreparedAsrEncoderArtifactValue::Voxtral(_) => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Granite Speech accessor".into(),
            )),
        }
    }

    pub(crate) fn install_prepared_lfm25_audio_asr_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<Lfm25AudioPreparedAsrArtifact>,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::Lfm25Audio
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} LFM2.5 Audio artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        let prepared_costs = self
            .incremental_model_execution_ready
            .as_ref()
            .and_then(|ready| match &ready.model {
                PreparedIncrementalModel::Lfm25AudioAsr(model) => Some(model),
                _ => None,
            })
            .map(|model| {
                Self::lfm25_audio_asr_stage_costs(
                    self.execution_adapter_binding.as_ref(),
                    model,
                    artifact.prompt_tokens,
                    self.params.max_tokens,
                )
            })
            .transpose()?
            .unwrap_or_default();
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::Lfm25Audio(artifact)),
            source_fingerprint,
        });
        for (stage_id, cost) in prepared_costs {
            self.install_prepared_stage_cost(stage_id, cost)?;
        }
        Ok(())
    }

    pub(crate) fn prepared_lfm25_audio_asr_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<Lfm25AudioPreparedAsrArtifact>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after LFM2.5 Audio preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::Lfm25Audio(value) => Ok(Some(value.clone())),
            PreparedAsrEncoderArtifactValue::Qwen3(_)
            | PreparedAsrEncoderArtifactValue::Whisper(_)
            | PreparedAsrEncoderArtifactValue::CohereTranscribe2(_)
            | PreparedAsrEncoderArtifactValue::VibeVoice(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech(_)
            | PreparedAsrEncoderArtifactValue::GraniteSpeech5(_)
            | PreparedAsrEncoderArtifactValue::Rumble(_)
            | PreparedAsrEncoderArtifactValue::Parakeet(_)
            | PreparedAsrEncoderArtifactValue::Nemotron(_)
            | PreparedAsrEncoderArtifactValue::Voxtral(_) => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the LFM2.5 Audio accessor".into(),
            )),
        }
    }

    pub(crate) fn install_prepared_parakeet_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<ParakeetPreparedEncoderArtifact>,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::ParakeetAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Parakeet artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::Parakeet(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_parakeet_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<ParakeetPreparedEncoderArtifact>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Parakeet preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::Parakeet(value) => Ok(Some(value.clone())),
            _ => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Parakeet accessor".into(),
            )),
        }
    }

    pub(crate) fn install_prepared_nemotron_artifact(
        &mut self,
        model_variant: ModelVariant,
        artifact: Arc<NemotronPreparedEncoderArtifact>,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::NemotronAsr
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Nemotron artifact does not match its normal routed model",
                self.id
            )));
        }
        let source_fingerprint = self.refresh_asr_execution_source_fingerprint(model_variant)?;
        if self.prepared_asr_encoder_artifact.is_some() {
            return Err(Error::InvalidInput(format!(
                "ASR request {} already owns an encoder artifact",
                self.id
            )));
        }
        self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
            model_variant,
            artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::Nemotron(artifact)),
            source_fingerprint,
        });
        Ok(())
    }

    pub(crate) fn prepared_nemotron_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<NemotronPreparedEncoderArtifact>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Nemotron preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::Nemotron(value) => Ok(Some(value.clone())),
            _ => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Nemotron accessor".into(),
            )),
        }
    }

    /// A Voxtral offline request's execution model. Audio the realtime
    /// ceiling covers becomes a retained row over its prepared audio (a
    /// prompt prefill, then one decode step per remaining audio frame, the
    /// last one finishing the row); other audio runs the atomic route
    /// (`artifact` `None`, after `install_prepared_asr_long_form_atomic`).
    pub(crate) fn install_voxtral_asr_execution_model(
        &mut self,
        model_variant: ModelVariant,
        model: VoxtralModelLease,
        artifact: Option<Arc<VoxtralOfflinePreparedAudio>>,
        prompt_tokens: usize,
    ) -> Result<()> {
        if model_variant.family() != ModelFamily::Voxtral
            || self.task_type != TaskType::ASR
            || self.model_variant != Some(model_variant)
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} Voxtral preparation does not match its routed model",
                self.id
            )));
        }
        match artifact {
            Some(artifact) => {
                let frames = artifact.prepared_frames();
                if self.uses_asr_long_form_atomic()
                    || prompt_tokens == 0
                    || frames < prompt_tokens
                    || self.prepared_asr_encoder_artifact.is_some()
                    || self
                        .prepared_sequence_input_tokens
                        .is_some_and(|tokens| tokens != prompt_tokens)
                {
                    return Err(Error::InvalidInput(format!(
                        "ASR request {} Voxtral row does not match its prepared audio",
                        self.id
                    )));
                }
                let source_fingerprint =
                    self.refresh_asr_execution_source_fingerprint(model_variant)?;
                self.prepared_asr_encoder_artifact = Some(PreparedAsrEncoderArtifact {
                    model_variant,
                    artifact: DeviceOwned::new(PreparedAsrEncoderArtifactValue::Voxtral(artifact)),
                    source_fingerprint,
                });
                // The prefill predicts one token and every remaining audio
                // frame one more; the decode stops when the audio runs out,
                // as the atomic route's does, never at a caller's budget.
                self.params.max_tokens = frames - prompt_tokens + 1;
                self.prepared_sequence_input_tokens = Some(prompt_tokens);
                self.prepared_asr_execution_shape =
                    Some(PreparedAsrExecutionShape::RetainedSequence {
                        input_tokens: prompt_tokens,
                    });
            }
            None if self.uses_asr_long_form_atomic() => {}
            None => {
                return Err(Error::InvalidInput(format!(
                    "ASR request {} Voxtral atomic route has no prepared long-form shape",
                    self.id
                )));
            }
        }
        self.prepared_stage_costs.clear();
        self.incremental_model_execution_ready = Some(IncrementalModelExecutionReady {
            model_variant,
            model: PreparedIncrementalModel::Voxtral(model),
            qwen_tts: None,
            lfm25_audio_tts: None,
            vibevoice_tts: None,
            vibevoice_tts_params: None,
            fish_s2_tts: None,
            fish_s2_tts_params: None,
            audio8_tts: None,
            audio8_tts_params: None,
            fish_drama3_tts: None,
            fish_drama3_tts_params: None,
            voxtral_tts: None,
            voxtral_tts_params: None,
            chatterbox_tts: None,
            chatterbox_tts_params: None,
            maya1_tts: None,
            maya1_tts_params: None,
            ming_tts: None,
            ming_tts_params: None,
            maya2_tts: None,
            maya2_tts_params: None,
            lfm3_audio: None,
            nemotron_transcribe: None,
            sov_transcribe: None,
            kokoro_tts: None,
        });
        Ok(())
    }

    pub(crate) fn prepared_voxtral_model_lease_for_executor(
        &self,
    ) -> Result<Option<VoxtralModelLease>> {
        self.validate_incremental_model_execution_preparation()?;
        Ok(self
            .incremental_model_execution_ready
            .as_ref()
            .and_then(|ready| match &ready.model {
                PreparedIncrementalModel::Voxtral(model) => Some(model.clone()),
                _ => None,
            }))
    }

    pub(crate) fn prepared_voxtral_artifact_for_executor(
        &self,
    ) -> Result<Option<Arc<VoxtralOfflinePreparedAudio>>> {
        let Some(prepared) = self.prepared_asr_encoder_artifact.as_ref() else {
            return Ok(None);
        };
        if self.model_variant != Some(prepared.model_variant)
            || self.asr_execution_source_fingerprint(prepared.model_variant)?
                != prepared.source_fingerprint
            || self.uses_asr_long_form_atomic()
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} changed after Voxtral preparation",
                self.id
            )));
        }
        match &*prepared.artifact {
            PreparedAsrEncoderArtifactValue::Voxtral(value) => Ok(Some(value.clone())),
            _ => Err(Error::InvalidInput(
                "foreign encoder artifact was requested through the Voxtral accessor".into(),
            )),
        }
    }

    #[cfg(test)]
    pub(crate) fn prepared_asr_encoder_artifact_retained_bytes(&self) -> Result<u64> {
        self.prepared_asr_encoder_artifact
            .as_ref()
            .map_or(Ok(0), |prepared| {
                prepared
                    .artifact
                    .resident_resources()
                    .map(|(_, device)| device)
            })
    }

    pub(crate) fn prepared_asr_encoder_artifact_retained_resources(&self) -> Result<(u64, u64)> {
        self.prepared_asr_encoder_artifact
            .as_ref()
            .map_or(Ok((0, 0)), |prepared| {
                prepared.artifact.resident_resources()
            })
    }

    /// Route the request to the long-form atomic executor, which runs `plan`
    /// as planned here.
    pub(crate) fn install_prepared_asr_long_form_atomic(
        &mut self,
        plan: PlannedAsrChunks,
    ) -> Result<()> {
        if self.task_type != TaskType::ASR {
            return Err(Error::InvalidInput(format!(
                "Request {} cannot install an ASR long-form route for {:?}",
                self.id, self.task_type
            )));
        }
        if self.prepared_sequence_input_tokens.is_some()
            || matches!(
                self.prepared_asr_execution_shape,
                Some(PreparedAsrExecutionShape::RetainedSequence { .. })
            )
        {
            return Err(Error::InvalidInput(format!(
                "ASR request {} cannot change its prepared retained sequence route to long-form execution",
                self.id
            )));
        }
        self.prepared_asr_execution_shape = Some(PreparedAsrExecutionShape::LongFormAtomic);
        self.prepared_asr_route_plan = Some(Arc::new(plan));
        Ok(())
    }

    /// The segmentation preparation planned for a long-form row.
    pub(crate) fn prepared_asr_route_plan(&self) -> Option<Arc<PlannedAsrChunks>> {
        self.prepared_asr_route_plan.clone()
    }

    pub(crate) fn prepared_asr_execution_shape(&self) -> Option<PreparedAsrExecutionShape> {
        self.prepared_asr_execution_shape
    }

    pub(crate) fn uses_asr_retained_sequence(&self) -> bool {
        matches!(
            self.prepared_asr_execution_shape,
            Some(PreparedAsrExecutionShape::RetainedSequence { .. })
        )
    }

    pub(crate) fn uses_asr_long_form_atomic(&self) -> bool {
        self.prepared_asr_execution_shape == Some(PreparedAsrExecutionShape::LongFormAtomic)
    }

    pub(crate) fn prepared_asr_model_for_executor(&self) -> Result<Option<Arc<NativeAsrModel>>> {
        self.validate_incremental_model_execution_preparation()?;
        Ok(self
            .incremental_model_execution_ready
            .as_ref()
            .and_then(|ready| match &ready.model {
                PreparedIncrementalModel::Asr(model) => Some(model.model_arc()),
                PreparedIncrementalModel::Lfm25AudioAsr(_)
                | PreparedIncrementalModel::Lfm25AudioTts(_)
                | PreparedIncrementalModel::QwenTts(_) => None,
                PreparedIncrementalModel::VibeVoiceTts(_)
                | PreparedIncrementalModel::FishS2Tts(_)
                | PreparedIncrementalModel::Audio8Tts(_)
                | PreparedIncrementalModel::FishDrama3Tts(_)
                | PreparedIncrementalModel::VoxtralTts(_)
                | PreparedIncrementalModel::ChatterboxTts(_)
                | PreparedIncrementalModel::MingTts(_)
                | PreparedIncrementalModel::Maya1Tts(_)
                | PreparedIncrementalModel::Maya2Tts(_)
                | PreparedIncrementalModel::Lfm3Audio(_)
                | PreparedIncrementalModel::KokoroTts(_)
                | PreparedIncrementalModel::Voxtral(_) => None,
            }))
    }

    pub(crate) fn prepared_asr_model_lease_for_executor(&self) -> Result<Option<AsrModelLease>> {
        self.validate_incremental_model_execution_preparation()?;
        Ok(self
            .incremental_model_execution_ready
            .as_ref()
            .and_then(|ready| match &ready.model {
                PreparedIncrementalModel::Asr(model) => Some(model.clone()),
                PreparedIncrementalModel::Lfm25AudioAsr(_)
                | PreparedIncrementalModel::Lfm25AudioTts(_)
                | PreparedIncrementalModel::QwenTts(_) => None,
                PreparedIncrementalModel::VibeVoiceTts(_)
                | PreparedIncrementalModel::FishS2Tts(_)
                | PreparedIncrementalModel::Audio8Tts(_)
                | PreparedIncrementalModel::FishDrama3Tts(_)
                | PreparedIncrementalModel::VoxtralTts(_)
                | PreparedIncrementalModel::ChatterboxTts(_)
                | PreparedIncrementalModel::MingTts(_)
                | PreparedIncrementalModel::Maya1Tts(_)
                | PreparedIncrementalModel::Maya2Tts(_)
                | PreparedIncrementalModel::Lfm3Audio(_)
                | PreparedIncrementalModel::KokoroTts(_)
                | PreparedIncrementalModel::Voxtral(_) => None,
            }))
    }

    /// The language an LFM3-Audio transcription names in its prompt: none
    /// for `auto`, so the model picks.
    pub(crate) fn lfm3_audio_asr_language(&self) -> Option<&str> {
        self.asr_language_for_execution()
            .map(str::trim)
            .filter(|language| !language.is_empty() && !language.eq_ignore_ascii_case("auto"))
    }

    /// The text tokens an LFM3-Audio clip may decode: the caller's limit, or
    /// `None` when the caller left it to the clip's length.
    pub(crate) fn lfm3_audio_asr_token_limit(&self) -> Option<usize> {
        (!self.asr_auto_max_tokens).then_some(self.params.max_tokens)
    }

    pub(crate) fn prepared_lfm25_audio_asr_model_lease_for_executor(
        &self,
    ) -> Result<Option<Lfm25AudioModelLease>> {
        self.validate_incremental_model_execution_preparation()?;
        Ok(self
            .incremental_model_execution_ready
            .as_ref()
            .and_then(|ready| match &ready.model {
                PreparedIncrementalModel::Lfm25AudioAsr(model) => Some(model.clone()),
                PreparedIncrementalModel::Asr(_)
                | PreparedIncrementalModel::Lfm25AudioTts(_)
                | PreparedIncrementalModel::QwenTts(_) => None,
                PreparedIncrementalModel::VibeVoiceTts(_)
                | PreparedIncrementalModel::FishS2Tts(_)
                | PreparedIncrementalModel::Audio8Tts(_)
                | PreparedIncrementalModel::FishDrama3Tts(_)
                | PreparedIncrementalModel::VoxtralTts(_)
                | PreparedIncrementalModel::ChatterboxTts(_)
                | PreparedIncrementalModel::MingTts(_)
                | PreparedIncrementalModel::Maya1Tts(_)
                | PreparedIncrementalModel::Maya2Tts(_)
                | PreparedIncrementalModel::Lfm3Audio(_)
                | PreparedIncrementalModel::KokoroTts(_)
                | PreparedIncrementalModel::Voxtral(_) => None,
            }))
    }
}
