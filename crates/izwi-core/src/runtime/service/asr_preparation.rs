//! ASR request preparation: decoding, encoder batching and the exact execution
//! shape each ASR family binds before admission.

use super::*;

pub(super) fn asr_encoder_retained_resources(
    backend: BackendKind,
    host_bytes: u64,
    accelerator_bytes: u64,
) -> Result<ResourceVector> {
    retained_artifact_resources(backend, host_bytes, accelerator_bytes)
}

/// Parakeet's decode budget is the input's emittable-label bound, not the
/// portable token context: its recurrent predictor keeps no per-token state,
/// so the context limits nothing, while long dense audio exceeds 4096 labels.
/// A caller's `max_tokens` is kept below the bound by the sequence clamp.
pub(super) fn install_parakeet_decode_budget(
    request: &mut EngineCoreRequest,
    max_emittable_tokens: usize,
) -> Result<()> {
    if request.asr_auto_max_tokens {
        request.params.max_tokens = max_emittable_tokens;
    }
    let sequence_tokens = max_emittable_tokens
        .checked_add(1)
        .ok_or_else(|| Error::Overloaded("Parakeet decode budget overflowed".into()))?;
    request.install_prepared_sequence_input_tokens(1, sequence_tokens)
}

/// Nemotron's decode budget is a short clip's emittable-label bound
/// (`E × max_symbols`), not the portable token context: its recurrent
/// predictor keeps no per-token state. A caller's `max_tokens` is kept below
/// the bound by the sequence clamp.
pub(super) fn install_nemotron_decode_budget(
    request: &mut EngineCoreRequest,
    max_emittable_tokens: usize,
) -> Result<()> {
    if request.asr_auto_max_tokens {
        request.params.max_tokens = max_emittable_tokens;
    }
    let sequence_tokens = max_emittable_tokens
        .checked_add(1)
        .ok_or_else(|| Error::Overloaded("Nemotron decode budget overflowed".into()))?;
    request.install_prepared_sequence_input_tokens(1, sequence_tokens)
}

/// Whether a Nemotron request decodes as a retained row: audio one pass
/// covers (at most the 30 s chunk hint) without speaker attribution. Longer
/// audio, chunked streams and speaker attribution keep the atomic graph.
pub(super) fn nemotron_decodes_as_row(
    plan: &crate::engine::PlannedAsrChunks,
    request: &EngineCoreRequest,
) -> bool {
    !plan.requires_chunk_path() && !request.asr_task.speaker_attribution
}

/// Whether a Granite Speech 5.0 request of `prompt_tokens` and a
/// `planned_budget` runs as a retained row: its KV claim (prompt and budget)
/// must fit one retained sequence, which the retained pool always holds, so
/// no row can wait on KV admission for good. Its prompt must also leave room
/// in the context. Otherwise it runs as one atomic invocation.
pub(super) fn granite_speech5_decodes_as_row(
    prompt_tokens: usize,
    planned_budget: usize,
    context_limit: usize,
) -> bool {
    GraniteSpeech5AsrModel::retained_sequence_fits(prompt_tokens, planned_budget)
        && prompt_tokens < context_limit
}

/// The decode budget a Rumble request of `prompt_tokens` runs a retained row
/// with, or `None` when it runs as one atomic invocation instead. The
/// automatic budget is the checkpoint's generation default; any budget is
/// narrowed to the room the retained sequence leaves after the prompt, as
/// the atomic route narrows it to its invocation. The row's KV claim (prompt
/// and budget) then fits one retained sequence, which the retained pool
/// always holds, so no row can wait on KV admission for good.
pub(super) fn rumble_row_budget(
    request: &EngineCoreRequest,
    prompt_tokens: usize,
    context_limit: usize,
) -> Option<usize> {
    let room = RUMBLE_SEQUENCE_TOKENS
        .min(context_limit)
        .checked_sub(prompt_tokens)
        .filter(|room| *room > 0)?;
    let requested = request.params.max_tokens.max(1);
    let budget = if request.asr_auto_max_tokens {
        requested.min(RUMBLE_DEFAULT_MAX_NEW_TOKENS)
    } else {
        requested
    }
    .min(room);
    RumbleAsrModel::retained_sequence_fits(prompt_tokens, budget).then_some(budget)
}

/// Decodes a request's audio on the host worker, recording the time as its
/// model's `decode_audio` phase.
fn decode_asr_request_audio(request: &EngineCoreRequest) -> Result<(Vec<f32>, u32)> {
    let started = Instant::now();
    let decoded = crate::engine::decode_request_audio_with_rate(request)?;
    if let Some(variant) = request.model_variant {
        crate::engine::metrics::record_asr_phase(
            variant.dir_name(),
            crate::engine::metrics::AsrPhase::DecodeAudio,
            started.elapsed(),
        );
    }
    Ok(decoded)
}

/// Records `started`'s elapsed time as `variant`'s host `features` phase.
fn record_host_features(variant: ModelVariant, started: Instant) {
    crate::engine::metrics::record_asr_phase(
        variant.dir_name(),
        crate::engine::metrics::AsrPhase::Features,
        started.elapsed(),
    );
}

impl RuntimeService {
    pub(super) async fn prepare_qwen3_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::Qwen3Asr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request.model_variant.expect("validated Qwen3 ASR variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let residency_lease = residency_lease.ok_or_else(|| {
            Error::InferenceError(
                "Qwen3 ASR preparation requires authoritative model residency".to_string(),
            )
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency_lease.variant());
        let encoder_contract = loaded_contract_for_residency(
            residency_lease,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Qwen3 ASR model {variant} has no load-sealed effective context"
                ))
            })?;
        let model_for_shape = model.clone();
        let (prepared, geometry, features) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                    &model_for_shape,
                    variant,
                    &request,
                    Some(context_limit),
                )?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &capabilities,
                    request.streaming,
                );
                let long_form = plan.requires_chunk_path();
                let geometry = (!long_form)
                    .then(|| {
                        model_for_shape.audio_preparation_row_geometry(samples.len(), sample_rate)
                    })
                    .transpose()?;
                // The resample and log-mel run here, on a host worker, so the
                // device job runs only the upload and the audio tower.
                let features = (!long_form)
                    .then(|| {
                        let started = Instant::now();
                        let features =
                            model_for_shape.prepare_qwen3_host_features(&samples, sample_rate);
                        record_host_features(variant, started);
                        features
                    })
                    .transpose()?;
                let input_tokens = (!long_form)
                    .then(|| {
                        model_for_shape.incremental_prompt_token_count(
                            &samples,
                            sample_rate,
                            request.asr_language_for_execution(),
                            request.asr_prompt_for_execution(),
                        )
                    })
                    .transpose()?;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                if long_form {
                    request.install_prepared_asr_long_form_atomic(plan)?;
                } else {
                    request.install_prepared_sequence_input_tokens(
                        input_tokens.expect("normal Qwen3 ASR shape"),
                        context_limit,
                    )?;
                }
                Ok((request, geometry, features))
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| Error::Overloaded("Qwen3 ASR retained host input exceeds u64".into()))?;
        // The features are held beside the request until the encode drops
        // them.
        let prepared_host_bytes = features
            .as_ref()
            .map(Qwen3AsrHostFeatures::host_bytes)
            .transpose()?
            .unwrap_or(0)
            .checked_add(retained_host_bytes)
            .ok_or_else(|| Error::Overloaded("Qwen3 ASR prepared host bytes overflow".into()))?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let initial_bridge = self.coordinator.bridge_preparation_admission(job)?;

        if prepared.uses_asr_long_form_atomic() {
            let (execution, observation) = self.coordinator_job_for_request(&prepared)?;
            let execution_job = match self
                .coordinator
                .admit_observed_from_preparation(initial_bridge, execution, observation)
                .await
            {
                Ok(job) => job,
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    return Err(error);
                }
            };
            return Ok((prepared, execution_job));
        }

        let geometry = geometry.ok_or_else(|| {
            Error::InferenceError("normal Qwen3 ASR route lost encoder geometry".to_string())
        })?;
        let encoder_resources = asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            prepared_host_bytes,
            geometry.retained_artifact_bytes,
        )?;
        let encoder_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources: encoder_resources,
        };
        let encoder_job = match self
            .coordinator
            .admit_observed_from_preparation(
                initial_bridge,
                encoder_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let features = features.ok_or_else(|| {
            Error::InferenceError("normal Qwen3 ASR route lost its host features".to_string())
        })?;
        let outcome = self
            .qwen_asr_encoder_batcher
            .submit(QwenAsrEncoderPending {
                job: encoder_job,
                contract: encoder_contract,
                model,
                model_label: variant.dir_name(),
                features,
                geometry,
                retained_host_bytes,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        let artifact_audio_tokens = match artifact.audio_tokens() {
            Ok(tokens) => tokens,
            Err(error) => {
                drop(artifact);
                drop(bridge);
                return Err(error);
            }
        };
        if artifact_audio_tokens != geometry.audio_tokens {
            drop(artifact);
            drop(bridge);
            return Err(Error::InferenceError(
                "Qwen3 ASR encoder artifact token geometry drifted after admission".to_string(),
            ));
        }
        let accelerator_bytes = match artifact.resident_tensor_bytes() {
            Ok(bytes) => bytes,
            Err(error) => {
                drop(artifact);
                drop(bridge);
                return Err(error);
            }
        };
        let artifact = Arc::new(artifact);
        let mut prepared = prepared;
        if let Err(error) =
            prepared.install_prepared_asr_encoder_artifact(variant, artifact.clone())
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(error);
        }
        let execution = match self.coordinator_job_for_request(&prepared) {
            Ok((execution, _)) => execution,
            Err(error) => {
                drop(artifact);
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let observation = JobResourceObservation {
            host_bytes: retained_host_bytes,
            accelerator_bytes,
        };
        let execution_job = match self
            .coordinator
            .admit_observed_from_preparation(bridge, execution, observation)
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(artifact);
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        Ok((prepared, execution_job))
    }

    pub(super) async fn prepare_whisper_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::WhisperAsr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request.model_variant.expect("validated Whisper variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Whisper preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let encoder_contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!("Whisper model {variant} has no effective context"))
            })?;
        let model_for_shape = model.clone();
        let (prepared, geometry, features) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                    &model_for_shape,
                    variant,
                    &request,
                    Some(context_limit),
                )?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &capabilities,
                    request.streaming,
                );
                let long_form = plan.requires_chunk_path();
                let geometry = (!long_form)
                    .then(|| {
                        model_for_shape.whisper_window_preparation_geometry(&samples, sample_rate)
                    })
                    .transpose()?;
                // The resample and log-mel run here, on a host worker, so the
                // device job runs only the upload and the encoder.
                let features = (!long_form)
                    .then(|| {
                        let started = Instant::now();
                        let features =
                            model_for_shape.prepare_whisper_host_features(&samples, sample_rate);
                        record_host_features(variant, started);
                        features
                    })
                    .transpose()?;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                if long_form {
                    request.install_prepared_asr_long_form_atomic(plan)?;
                }
                Ok((request, geometry, features))
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| Error::Overloaded("Whisper retained input exceeds u64".into()))?;
        // The features are held beside the request until the encode drops
        // them.
        let prepared_host_bytes = features
            .as_ref()
            .map(WhisperHostFeatures::host_bytes)
            .transpose()?
            .unwrap_or(0)
            .checked_add(retained_host_bytes)
            .ok_or_else(|| Error::Overloaded("Whisper prepared host bytes overflow".into()))?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        if prepared.uses_asr_long_form_atomic() {
            let (spec, observation) = match self.coordinator_job_for_request(&prepared) {
                Ok(value) => value,
                Err(error) => {
                    drop(prepared);
                    drop(bridge);
                    return Err(error);
                }
            };
            return match self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
            {
                Ok(job) => Ok((prepared, job)),
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    Err(error)
                }
            };
        }
        let geometry = match geometry {
            Some(geometry) => geometry,
            None => {
                drop(prepared);
                drop(bridge);
                return Err(Error::InferenceError("Whisper geometry was lost".into()));
            }
        };
        let resources = match asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            prepared_host_bytes,
            geometry.retained_artifact_bytes,
        ) {
            Ok(resources) => resources,
            Err(error) => {
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let prep_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources,
        };
        let prep_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                prep_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let features = features.ok_or_else(|| {
            Error::InferenceError("Whisper normal route lost its host features".into())
        })?;
        let (outcome, encoder_binding) = self
            .whisper_encoder_batcher
            .submit(WhisperEncoderPending {
                job: prep_job,
                contract: encoder_contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                features,
                geometry,
                retained_host_bytes,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        let accelerator_bytes = match artifact.resident_tensor_bytes() {
            Ok(bytes) => bytes,
            Err(error) => {
                drop(artifact);
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        if artifact.cross_memory_tokens() != geometry.cross_memory_tokens
            || accelerator_bytes != geometry.retained_artifact_bytes
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "Whisper encoder artifact geometry drifted after admission".into(),
            ));
        }
        let input_tokens = match model.whisper_incremental_prompt_token_count(
            &artifact,
            prepared.asr_language_for_execution(),
            prepared.asr_prompt_for_execution(),
        ) {
            Ok(tokens) => tokens,
            Err(error) => {
                drop(artifact);
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let mut prepared = prepared;
        if let Err(error) =
            prepared.install_prepared_sequence_input_tokens(input_tokens, context_limit)
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(error);
        }
        let artifact = Arc::new(artifact);
        // The request holds the window until it finishes; the encoder's
        // pacing counts it as decoding until then.
        self.whisper_encoder_batcher.pacer.track(
            &encoder_binding,
            prepared.workload_class,
            &artifact,
        );
        if let Err(error) = prepared.install_prepared_whisper_window(variant, artifact) {
            drop(prepared);
            drop(bridge);
            return Err(error);
        }
        let (execution, _) = match self.coordinator_job_for_request(&prepared) {
            Ok(value) => value,
            Err(error) => {
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let observation = JobResourceObservation {
            host_bytes: retained_host_bytes,
            accelerator_bytes,
        };
        match self
            .coordinator
            .admit_observed_from_preparation(bridge, execution, observation)
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    pub(super) async fn prepare_cohere_transcribe2_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::CohereTranscribe2Asr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request
            .model_variant
            .expect("validated Cohere Transcribe 2 variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Cohere Transcribe 2 preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let encoder_contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Cohere Transcribe 2 model {variant} has no effective context"
                ))
            })?;
        let model_for_shape = model.clone();
        let (prepared, geometry, features) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                    &model_for_shape,
                    variant,
                    &request,
                    Some(context_limit),
                )?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &capabilities,
                    request.streaming,
                );
                let long_form = plan.requires_chunk_path();
                let word_timestamps = request.asr_native_word_timestamps;
                let geometry = (!long_form)
                    .then(|| {
                        model_for_shape.cohere_transcribe2_window_preparation_geometry(
                            samples.len(),
                            sample_rate,
                            word_timestamps,
                        )
                    })
                    .transpose()?;
                // The resample and log-mel run here, on a host worker, so the
                // device job runs only the upload and the encoder.
                let features = (!long_form)
                    .then(|| {
                        let started = Instant::now();
                        let features = model_for_shape.prepare_cohere_transcribe2_host_features(
                            &samples,
                            sample_rate,
                            word_timestamps,
                        );
                        record_host_features(variant, started);
                        features
                    })
                    .transpose()?;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                if long_form {
                    request.install_prepared_asr_long_form_atomic(plan)?;
                }
                Ok((request, geometry, features))
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| {
                Error::Overloaded("Cohere Transcribe 2 retained input exceeds u64".into())
            })?;
        // The features are held beside the request until the encode drops
        // them.
        let prepared_host_bytes = features
            .as_ref()
            .map(CohereTranscribe2HostFeatures::host_bytes)
            .transpose()?
            .unwrap_or(0)
            .checked_add(retained_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("Cohere Transcribe 2 prepared host bytes overflow".into())
            })?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        if prepared.uses_asr_long_form_atomic() {
            let (spec, observation) = match self.coordinator_job_for_request(&prepared) {
                Ok(value) => value,
                Err(error) => {
                    drop(prepared);
                    drop(bridge);
                    return Err(error);
                }
            };
            return match self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
            {
                Ok(job) => Ok((prepared, job)),
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    Err(error)
                }
            };
        }
        let geometry = match geometry {
            Some(geometry) => geometry,
            None => {
                drop(prepared);
                drop(bridge);
                return Err(Error::InferenceError(
                    "Cohere Transcribe 2 geometry was lost".into(),
                ));
            }
        };
        let resources = match asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            prepared_host_bytes,
            geometry.retained_artifact_bytes,
        ) {
            Ok(resources) => resources,
            Err(error) => {
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let prep_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources,
        };
        let prep_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                prep_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let features = features.ok_or_else(|| {
            Error::InferenceError("Cohere Transcribe 2 normal route lost its host features".into())
        })?;
        let (outcome, encoder_binding) = self
            .cohere_transcribe2_encoder_batcher
            .submit(CohereTranscribe2EncoderPending {
                job: prep_job,
                contract: encoder_contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                features,
                geometry,
                retained_host_bytes,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        let accelerator_bytes = match artifact.resident_tensor_bytes() {
            Ok(bytes) => bytes,
            Err(error) => {
                drop(artifact);
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        if artifact.cross_memory_tokens() != geometry.cross_memory_tokens
            || accelerator_bytes != geometry.retained_artifact_bytes
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 encoder artifact geometry drifted after admission".into(),
            ));
        }
        let input_tokens = match CohereTranscribe2RequestOptions::from_request(
            prepared.asr_language_for_execution(),
            &prepared.asr_task.style,
        )
        .and_then(|options| {
            model.cohere_transcribe2_incremental_prompt_token_count(&artifact, &options)
        }) {
            Ok(tokens) => tokens,
            Err(error) => {
                drop(artifact);
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let mut prepared = prepared;
        if let Err(error) =
            prepared.install_prepared_sequence_input_tokens(input_tokens, context_limit)
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(error);
        }
        let artifact = Arc::new(artifact);
        // The request holds the window until it finishes; the encoder's
        // pacing counts it as decoding until then.
        self.cohere_transcribe2_encoder_batcher.pacer.track(
            &encoder_binding,
            prepared.workload_class,
            &artifact,
        );
        if let Err(error) =
            prepared.install_prepared_cohere_transcribe2_window(variant, artifact)
        {
            drop(prepared);
            drop(bridge);
            return Err(error);
        }
        let (execution, _) = match self.coordinator_job_for_request(&prepared) {
            Ok(value) => value,
            Err(error) => {
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let observation = JobResourceObservation {
            host_bytes: retained_host_bytes,
            accelerator_bytes,
        };
        match self
            .coordinator
            .admit_observed_from_preparation(bridge, execution, observation)
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    pub(super) async fn prepare_vibevoice_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::VibeVoiceAsr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request.model_variant.expect("validated VibeVoice variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("VibeVoice preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let preparation_contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "VibeVoice ASR model {variant} has no effective context"
                ))
            })?;
        let model_for_shape = model.clone();
        let (prepared, geometry, host_audio) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let decision = model_for_shape.vibevoice_retained_preparation_decision(
                    samples.len(),
                    sample_rate,
                    request.asr_language_for_execution(),
                    request.asr_prompt_for_execution(),
                )?;
                // The resample, normalization and padding run here, on a host
                // worker, so the device job runs only the upload.
                let host_audio = matches!(decision, VibeVoiceAsrPreparationDecision::Retained(_))
                    .then(|| {
                        let started = Instant::now();
                        let host_audio = model_for_shape.prepare_vibevoice_retained_host_audio(
                            &samples,
                            sample_rate,
                            request.asr_language_for_execution(),
                            request.asr_prompt_for_execution(),
                        );
                        record_host_features(variant, started);
                        host_audio
                    })
                    .transpose()?;
                let audio_seconds = samples.len() as f32 / sample_rate.max(1) as f32;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                match decision {
                    VibeVoiceAsrPreparationDecision::Retained(geometry) => {
                        // Admission prices `max_tokens`: narrow an omitted
                        // budget to this audio's duration first.
                        request.params.max_tokens =
                            crate::runtime::asr::vibevoice_asr_planned_max_tokens(
                                &request,
                                audio_seconds,
                            );
                        request.install_prepared_sequence_input_tokens(
                            geometry.prompt_tokens,
                            context_limit,
                        )?;
                        Ok((request, Some(geometry), host_audio))
                    }
                    VibeVoiceAsrPreparationDecision::LegacyInvocation => {
                        let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                            &model_for_shape,
                            variant,
                            &request,
                            Some(context_limit),
                        )?;
                        let (samples, sample_rate) =
                            request.prepared_asr_audio_for_executor()?.ok_or_else(|| {
                                Error::InferenceError(
                                    "VibeVoice ASR preparation lost its decoded audio".into(),
                                )
                            })?;
                        let plan = crate::engine::asr_route_plan(
                            &samples,
                            sample_rate,
                            &capabilities,
                            request.streaming,
                        );
                        request.install_prepared_asr_long_form_atomic(plan)?;
                        Ok((request, None, None))
                    }
                }
            })
            .await?;
        let retained_request_host_bytes =
            u64::try_from(retained_engine_request_input_bytes(&prepared)?).map_err(|_| {
                Error::Overloaded("VibeVoice ASR retained input exceeds u64".into())
            })?;
        // The host audio is held beside the request until the upload drops
        // it.
        let host_audio_bytes = host_audio
            .as_ref()
            .map(VibeVoiceAsrHostAudio::host_bytes)
            .transpose()?
            .unwrap_or(0);
        let prepared_host_bytes = retained_request_host_bytes
            .checked_add(host_audio_bytes)
            .ok_or_else(|| Error::Overloaded("VibeVoice prepared host bytes overflow".into()))?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        if prepared.uses_asr_long_form_atomic() {
            let (spec, observation) = match self.coordinator_job_for_request(&prepared) {
                Ok(value) => value,
                Err(error) => {
                    drop(prepared);
                    drop(bridge);
                    return Err(error);
                }
            };
            return match self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
            {
                Ok(job) => Ok((prepared, job)),
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    Err(error)
                }
            };
        }
        let geometry = geometry.ok_or_else(|| {
            Error::InferenceError("VibeVoice normal route lost preparation geometry".into())
        })?;
        let retained_host_bytes = retained_request_host_bytes
            .checked_add(geometry.retained_host_bytes)
            .ok_or_else(|| Error::Overloaded("VibeVoice retained host bytes overflow".into()))?;
        let resources = asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            retained_host_bytes
                .checked_add(host_audio_bytes)
                .ok_or_else(|| {
                    Error::Overloaded("VibeVoice prepared host bytes overflow".into())
                })?,
            geometry.retained_device_bytes,
        )?;
        let preparation_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources,
        };
        let preparation_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                preparation_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let host_audio = host_audio.ok_or_else(|| {
            Error::InferenceError("VibeVoice normal route lost its host audio".into())
        })?;
        let outcome = self
            .vibevoice_encoder_batcher
            .submit(VibeVoiceEncoderPending {
                job: preparation_job,
                contract: preparation_contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                host_audio,
                language: prepared.asr_language_for_execution().map(str::to_owned),
                prompt: prepared.asr_prompt_for_execution().map(str::to_owned),
                geometry,
                retained_request_host_bytes,
                cancellation: PreparationCancellation::default(),
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        if artifact.geometry() != geometry
            || artifact.resident_host_bytes() != geometry.retained_host_bytes
            || artifact.resident_tensor_bytes() != geometry.retained_device_bytes
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "VibeVoice ASR preparation artifact drifted from admitted geometry".into(),
            ));
        }
        let mut prepared = prepared;
        if let Err(error) =
            prepared.install_prepared_vibevoice_artifact(variant, Arc::new(artifact))
        {
            drop(prepared);
            drop(bridge);
            return Err(error);
        }
        let (execution, _) = match self.coordinator_job_for_request(&prepared) {
            Ok(value) => value,
            Err(error) => {
                drop(prepared);
                drop(bridge);
                return Err(error);
            }
        };
        let observation = JobResourceObservation {
            host_bytes: retained_host_bytes,
            accelerator_bytes: geometry.retained_device_bytes,
        };
        match self
            .coordinator
            .admit_observed_from_preparation(bridge, execution, observation)
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    pub(super) async fn prepare_granite_speech_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::GraniteSpeechAsr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request
            .model_variant
            .expect("validated Granite Speech variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Granite Speech preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let preparation_contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Granite Speech model {variant} has no effective context"
                ))
            })?;
        let model_for_shape = model.clone();
        let (prepared, shaped) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                    &model_for_shape,
                    variant,
                    &request,
                    Some(context_limit),
                )?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &capabilities,
                    request.streaming,
                );
                let long_form = plan.requires_chunk_path();
                // A single-segment request runs on the retained route when
                // the loaded model offers it (`IZWI_GRANITE_SPEECH_RETAINED_DECODE`):
                // the route emits the atomic route's tokens on the real
                // checkpoint, and neither route recovers a single segment
                // from a loop or truncation, which only the chunk route
                // (always atomic) does. A native-timestamp request needs the
                // atomic route, which selects the timestamp task; retained
                // preparation is ASR-only.
                let retained = !long_form
                    && !request.asr_native_word_timestamps
                    && model_for_shape.supports_resumable_prefill();
                // The log-mel runs here, on a host worker, and travels with
                // the request, so the device job runs only the encoder.
                let shaped = retained
                    .then(|| {
                        let started = Instant::now();
                        let shaped = model_for_shape.granite_speech_retained_preparation_features(
                            &samples,
                            sample_rate,
                            request.asr_language_for_execution(),
                            request.asr_prompt_for_execution(),
                        );
                        record_host_features(variant, started);
                        shaped
                    })
                    .transpose()?;
                let audio_seconds = samples.len() as f32 / sample_rate.max(1) as f32;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                if let Some((features, geometry)) = shaped {
                    // Admission claims the sequence's pages for `max_tokens`
                    // in full: narrow an omitted budget to the one the
                    // decode uses for this audio's duration, so concurrent
                    // rows share the retained pool instead of one row
                    // claiming the automatic 2,048 tokens.
                    request.params.max_tokens =
                        crate::runtime::asr::granite_asr_planned_max_tokens(
                            &request,
                            audio_seconds,
                        );
                    request.install_prepared_sequence_input_tokens(
                        geometry.prompt_tokens,
                        context_limit,
                    )?;
                    Ok((request, Some((features, geometry))))
                } else {
                    request.install_prepared_asr_long_form_atomic(plan)?;
                    Ok((request, None))
                }
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| Error::Overloaded("Granite Speech retained input exceeds u64".into()))?;
        // The features are held beside the request until the encode drops
        // them.
        let features_host_bytes = match &shaped {
            Some((features, _)) => features
                .host_bytes()
                .ok_or_else(|| Error::Overloaded("Granite Speech feature bytes overflow".into()))?,
            None => 0,
        };
        let prepared_host_bytes = retained_host_bytes
            .checked_add(features_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("Granite Speech prepared host bytes overflow".into())
            })?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        if prepared.uses_asr_long_form_atomic() {
            let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
            return match self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
            {
                Ok(job) => Ok((prepared, job)),
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    Err(error)
                }
            };
        }
        let (features, geometry) = shaped.ok_or_else(|| {
            Error::InferenceError("Granite Speech normal route lost preparation geometry".into())
        })?;
        let artifact_host_bytes = u64::try_from(
            prepared.asr_language_for_execution().map_or(0, str::len),
        )
        .map_err(|_| Error::Overloaded("Granite Speech language bytes exceed u64".into()))?;
        let total_retained_host_bytes = retained_host_bytes
            .checked_add(artifact_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("Granite Speech retained host bytes overflow".into())
            })?;
        let resources = asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            total_retained_host_bytes
                .checked_add(features_host_bytes)
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech prepared host bytes overflow".into())
                })?,
            geometry.retained_device_bytes,
        )?;
        let prep_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources,
        };
        let prep_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                prep_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let outcome = self
            .granite_speech_encoder_batcher
            .submit(GraniteSpeechEncoderPending {
                job: prep_job,
                contract: preparation_contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                features,
                language: prepared.asr_language_for_execution().map(str::to_owned),
                prompt: prepared.asr_prompt_for_execution().map(str::to_owned),
                geometry,
                retained_host_bytes: total_retained_host_bytes,
                artifact_host_bytes,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        if artifact.prompt_tokens() != geometry.prompt_tokens
            || artifact.audio_tokens() != geometry.audio_tokens
            || artifact.resident_host_bytes() != artifact_host_bytes
            || artifact.resident_tensor_bytes()? != geometry.retained_device_bytes
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "Granite Speech artifact drifted from admitted geometry".into(),
            ));
        }
        let mut prepared = prepared;
        prepared.install_prepared_granite_speech_artifact(variant, artifact)?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                execution,
                JobResourceObservation {
                    host_bytes: total_retained_host_bytes,
                    accelerator_bytes: geometry.retained_device_bytes,
                },
            )
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    pub(super) async fn prepare_lfm25_audio_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::Lfm25Audio)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request
            .model_variant
            .expect("validated LFM2.5 Audio variant");
        let model = self
            .model_registry
            .get_lfm25_audio_lease(variant)
            .await
            .ok_or_else(|| {
                Error::ModelNotFound(format!("LFM2.5 Audio model {variant} is not loaded"))
            })?;
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("LFM2.5 Audio ASR preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let preparation_contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "LFM2.5 Audio model {variant} has no effective context"
                ))
            })?;
        let model_for_shape = model.clone();
        let (prepared, envelope) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &model_for_shape.asr_route_capabilities(),
                    request.streaming,
                );
                let long_form = plan.requires_chunk_path();
                let envelope = (!long_form)
                    .then(|| {
                        model_for_shape.lfm25_audio_asr_preparation_resource_envelope(
                            samples.len(),
                            sample_rate,
                        )
                    })
                    .transpose()?;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                if let Some(envelope) = envelope {
                    request.install_prepared_sequence_input_tokens(
                        envelope.geometry.prompt_tokens,
                        context_limit,
                    )?;
                    Ok((request, Some(envelope)))
                } else {
                    request.install_prepared_asr_long_form_atomic(plan)?;
                    Ok((request, None))
                }
            })
            .await?;
        let retained_request_host_bytes =
            u64::try_from(retained_engine_request_input_bytes(&prepared)?).map_err(|_| {
                Error::Overloaded("LFM2.5 Audio ASR retained input exceeds u64".into())
            })?;
        job.record_materialized_usage(JobResourceObservation::host(retained_request_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        if prepared.uses_asr_long_form_atomic() {
            let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
            return match self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
            {
                Ok(job) => Ok((prepared, job)),
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    Err(error)
                }
            };
        }
        let envelope = envelope.ok_or_else(|| {
            Error::InferenceError("LFM2.5 Audio normal route lost preparation envelope".into())
        })?;
        if envelope.backend != self.backend_router.context().backend_kind {
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "LFM2.5 Audio preparation envelope used the wrong backend domain".into(),
            ));
        }
        let preparation_resources = asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            retained_request_host_bytes,
            envelope.max_retained_resident_bytes,
        )?;
        let preparation_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources: preparation_resources,
        };
        let preparation_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                preparation_spec,
                JobResourceObservation::host(retained_request_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let (samples, sample_rate) = prepared
            .prepared_asr_audio_for_executor()?
            .ok_or_else(|| Error::InferenceError("LFM2.5 Audio decoded audio was lost".into()))?;
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.lfm25_audio".into(),
        };
        let cost = crate::engine::WorkCost::with_workspace(
            envelope.max_work_units,
            envelope.max_materialized_tensor_elements,
            ResourceVector {
                host_bytes: ResourceAmount::Known(envelope.max_host_workspace_bytes),
                device_bytes: ResourceAmount::Known(envelope.max_device_workspace_bytes),
                unified_bytes: ResourceAmount::Known(envelope.max_unified_workspace_bytes),
                ..ResourceVector::zero()
            },
        );
        let cancellation = PreparationCancellation::default();
        let row = self.coordinator.seal_preparation_row(
            preparation_job,
            &preparation_contract,
            &work,
            cost,
            envelope.max_materialized_tensor_elements,
            cancellation.clone(),
        )?;
        let model_for_preparation = model.clone();
        let mut cancellation_guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let mut outcomes = self
            .coordinator
            .run_loaded_native_preparation_batch(
                vec![row],
                preparation_contract,
                work,
                move |live| {
                    if live != [0] {
                        return Err(Error::InferenceError(
                            "LFM2.5 Audio scalar preparation received a non-scalar live set".into(),
                        ));
                    }
                    let artifact = model_for_preparation
                        .prepare_lfm25_audio_asr_artifact(samples.as_ref(), sample_rate)?;
                    let retained_host_bytes = retained_request_host_bytes
                        .checked_add(artifact.retained_host_bytes)
                        .ok_or_else(|| {
                            Error::Overloaded(
                                "LFM2.5 Audio ASR retained host accounting overflow".into(),
                            )
                        })?;
                    Ok(vec![Ok(PreparationArtifact {
                        retained: JobResourceObservation {
                            host_bytes: retained_host_bytes,
                            accelerator_bytes: artifact.retained_resident_bytes,
                        },
                        value: artifact,
                    })])
                },
            )
            .await?;
        cancellation_guard.armed = false;
        let outcome = outcomes.pop().ok_or_else(|| {
            Error::InferenceError("LFM2.5 Audio scalar preparation returned no outcome".into())
        })?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        if artifact.source_samples != envelope.geometry.source_samples
            || artifact.source_sample_rate != envelope.geometry.source_sample_rate
            || artifact.resampled_samples != envelope.geometry.resampled_samples
            || artifact.mel_frames != envelope.geometry.total_mel_frames
            || artifact.effective_feature_frames != envelope.geometry.effective_feature_frames
            || artifact.audio_tokens != envelope.geometry.encoder_frames
            || artifact.prompt_tokens != envelope.geometry.prompt_tokens
            || artifact.materialized_tensor_elements
                != envelope.geometry.materialized_tensor_elements
            || artifact.retained_resident_bytes != envelope.geometry.retained_resident_bytes
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "LFM2.5 Audio ASR artifact drifted from admitted geometry".into(),
            ));
        }
        let retained_host_bytes = retained_request_host_bytes
            .checked_add(artifact.retained_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("LFM2.5 Audio ASR retained host accounting overflow".into())
            })?;
        let accelerator_bytes = artifact.retained_resident_bytes;
        let mut prepared = prepared;
        prepared.install_prepared_lfm25_audio_asr_artifact(variant, artifact)?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                execution,
                JobResourceObservation {
                    host_bytes: retained_host_bytes,
                    accelerator_bytes,
                },
            )
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    /// Seal an LFM3-Audio transcription: audio of one clip (at most 30 s)
    /// becomes a retained row whose prompt holds the clip's encoder
    /// embeddings, and longer audio the long-form route, which chunks it.
    pub(super) async fn prepare_lfm3_audio_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::Lfm3Audio)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request.model_variant.expect("validated LFM3-Audio variant");
        let model = self
            .model_registry
            .get_lfm25_audio_lease(variant)
            .await
            .ok_or_else(|| {
                Error::ModelNotFound(format!("LFM3-Audio model {variant} is not loaded"))
            })?;
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("LFM3-Audio ASR preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let context_limit = model.lfm3_audio()?.row_context(Lfm3AudioWorkload::Asr);
        let model_for_plan = model.clone();
        let prepared = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &model_for_plan.asr_route_capabilities(),
                    request.streaming,
                );
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                if plan.requires_chunk_path() {
                    request.install_prepared_asr_long_form_atomic(plan)?;
                }
                Ok(request)
            })
            .await?;
        let retained_request_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| Error::Overloaded("LFM3-Audio ASR retained input exceeds u64".into()))?;
        job.record_materialized_usage(JobResourceObservation::host(retained_request_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        if prepared.uses_asr_long_form_atomic() {
            let mut prepared = prepared;
            prepared.install_lfm3_audio_execution_model(variant, model, None, context_limit)?;
            let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
            return self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
                .map(|job| (prepared, job))
                .map_err(|failure| failure.error);
        }
        // Mel features and the encoder over at most 30 s of audio.
        let workspace = 512 * 1024 * 1024;
        let backend = self.backend_router.context().backend_kind;
        let preparation_job = self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                JobSpec {
                    request_id: prepared.id.clone(),
                    lane: CoordinatorLane::Atomic,
                    priority: prepared.priority,
                    workload_class: prepared.workload_class,
                    deadline: prepared.deadline,
                    resources: asr_encoder_retained_resources(
                        backend,
                        retained_request_bytes,
                        workspace,
                    )?,
                },
                JobResourceObservation::host(retained_request_bytes),
            )
            .await
            .map_err(|failure| failure.error)?;
        let (samples, sample_rate) = prepared
            .prepared_asr_audio_for_executor()?
            .ok_or_else(|| Error::InferenceError("LFM3-Audio decoded audio was lost".into()))?;
        let language = prepared.lfm3_audio_asr_language().map(str::to_string);
        let token_limit = prepared.lfm3_audio_asr_token_limit();
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.lfm3_audio".into(),
        };
        let cost = crate::engine::WorkCost::with_workspace(
            context_limit as u64,
            context_limit as u64,
            super::tts_preparation::lfm25_audio_tts_preparation_workspace(backend, workspace),
        );
        let cancellation = PreparationCancellation::default();
        let row = self.coordinator.seal_preparation_row(
            preparation_job,
            &contract,
            &work,
            cost,
            context_limit as u64,
            cancellation.clone(),
        )?;
        let model_for_preparation = model.clone();
        let mut cancellation_guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let mut outcomes = self
            .coordinator
            .run_loaded_native_preparation_batch(vec![row], contract, work, move |live| {
                if live != [0] {
                    return Err(Error::InferenceError(
                        "LFM3-Audio ASR preparation must remain scalar".into(),
                    ));
                }
                let artifact = model_for_preparation.lfm3_audio()?.prepare_asr_row(
                    &samples,
                    sample_rate,
                    language.as_deref(),
                    token_limit,
                )?;
                Ok(vec![Ok(PreparationArtifact {
                    retained: JobResourceObservation {
                        host_bytes: retained_request_bytes,
                        accelerator_bytes: 0,
                    },
                    value: artifact,
                })])
            })
            .await?;
        cancellation_guard.armed = false;
        let (artifact, bridge) = match outcomes.pop().ok_or_else(|| {
            Error::InferenceError("LFM3-Audio ASR preparation returned no outcome".into())
        })? {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        let retained = artifact.retained;
        let mut prepared = prepared;
        prepared.install_lfm3_audio_execution_model(
            variant,
            model,
            Some(artifact.value),
            context_limit,
        )?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        self.coordinator
            .admit_observed_from_preparation(bridge, execution, retained)
            .await
            .map(|job| (prepared, job))
            .map_err(|failure| failure.error)
    }

    /// Voxtral Mini 4B Realtime offline transcription. Audio within the
    /// realtime session ceiling runs as a closed realtime stream: it is
    /// decoded on a host worker and encoded once, alone (the ragged encoder
    /// batch attends with an eager quadratic softmax, and the decode
    /// dominates anyway); its prompt then prefills alone and its frames
    /// decode batched across rows. Longer audio and speaker attribution keep
    /// the atomic route, which chunks long audio inside its dispatch.
    pub(super) async fn prepare_voxtral_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::Voxtral)
            || request.prepared_asr_execution_shape().is_some()
            || request.is_realtime_asr_session()
        {
            return Ok((request, job));
        }
        let variant = request.model_variant.expect("validated Voxtral variant");
        let model = self
            .model_registry
            .get_voxtral_lease(variant)
            .await
            .ok_or_else(|| {
                Error::ModelNotFound(format!("Voxtral model {variant} is not loaded"))
            })?;
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Voxtral ASR preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let prompt_tokens = model.offline_prompt_tokens()?;
        let model_for_plan = model.clone();
        let (prepared, row_frames, features) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &model_for_plan
                        .asr_route_capabilities()
                        .for_request(&request),
                    request.streaming,
                );
                let row_frames =
                    if plan.requires_chunk_path() || request.asr_task.speaker_attribution {
                        None
                    } else {
                        model_for_plan.offline_row_frames(samples.len(), sample_rate)?
                    };
                // The resample and log-mel run here, on a host worker, so the
                // device job runs only the encoder.
                let features = row_frames
                    .is_some()
                    .then(|| {
                        let started = Instant::now();
                        let features =
                            model_for_plan.prepare_offline_features(&samples, sample_rate);
                        record_host_features(variant, started);
                        features
                    })
                    .transpose()?;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                if row_frames.is_none() {
                    request.install_prepared_asr_long_form_atomic(plan)?;
                }
                Ok((request, row_frames, features))
            })
            .await?;
        let retained_request_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| Error::Overloaded("Voxtral ASR retained input exceeds u64".into()))?;
        // The decoded audio joins the request, and the features are held
        // beside it until the encode drops them: usage only rises here.
        let features_host_bytes = features
            .as_ref()
            .map(VoxtralOfflineFeatures::host_bytes)
            .transpose()?
            .unwrap_or(0);
        let prepared_host_bytes = retained_request_bytes
            .checked_add(features_host_bytes)
            .ok_or_else(|| Error::Overloaded("Voxtral ASR prepared host bytes overflow".into()))?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        let Some(frames) = row_frames else {
            let mut prepared = prepared;
            prepared.install_voxtral_asr_execution_model(variant, model, None, prompt_tokens)?;
            let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
            return self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
                .map(|job| (prepared, job))
                .map_err(|failure| failure.error);
        };
        let (samples, sample_rate) = prepared
            .prepared_asr_audio_for_executor()?
            .ok_or_else(|| Error::InferenceError("Voxtral decoded audio was lost".into()))?;
        let (workspace, embedding_bytes) =
            model.offline_preparation_bytes(samples.len(), sample_rate)?;
        let backend = self.backend_router.context().backend_kind;
        // The preparation job holds the request and, once the encode
        // commits, the prepared embeddings; the encoder's working set is the
        // stage row's own workspace.
        let preparation_job = self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                JobSpec {
                    request_id: prepared.id.clone(),
                    lane: CoordinatorLane::Atomic,
                    priority: prepared.priority,
                    workload_class: prepared.workload_class,
                    deadline: prepared.deadline,
                    resources: asr_encoder_retained_resources(
                        backend,
                        prepared_host_bytes,
                        embedding_bytes,
                    )?,
                },
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
            .map_err(|failure| failure.error)?;
        let work = WorkUnit::PreSequencePreparation {
            kind: crate::models::architectures::voxtral::VOXTRAL_OFFLINE_PREPARATION_STAGE.into(),
        };
        let units = u64::try_from(frames)
            .map_err(|_| Error::Overloaded("Voxtral preparation frames exceed u64".into()))?;
        let cost =
            crate::runtime::adapters::voxtral_offline_preparation_cost(backend, frames, workspace)?;
        let features = features.ok_or_else(|| {
            Error::InferenceError("Voxtral offline row lost its host features".into())
        })?;
        // The encode consumes the features and the row commits only the
        // request and its embeddings. Restore the features' claim to pending
        // first: usage may only rise through an observation, and the
        // reservation still covers the features until the encode ends.
        preparation_job
            .prepare_materialized_release(JobResourceObservation::host(retained_request_bytes))?;
        let cancellation = PreparationCancellation::default();
        let row = self.coordinator.seal_preparation_row(
            preparation_job,
            &contract,
            &work,
            cost,
            units,
            cancellation.clone(),
        )?;
        let model_for_preparation = model.clone();
        let model_label = variant.dir_name();
        let mut cancellation_guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let mut outcomes = self
            .coordinator
            .run_loaded_native_preparation_batch(vec![row], contract, work, move |live| {
                if live != [0] {
                    return Err(Error::InferenceError(
                        "Voxtral ASR preparation must remain scalar".into(),
                    ));
                }
                let encode_started = Instant::now();
                let artifact =
                    model_for_preparation.prepare_offline_audio_from_features(features)?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                // What the row keeps: the request and its prepared
                // embeddings, a rise over the request alone.
                let retained = JobResourceObservation {
                    host_bytes: retained_request_bytes,
                    accelerator_bytes: artifact.tensor_bytes()?,
                };
                Ok(vec![Ok(PreparationArtifact {
                    retained,
                    value: Arc::new(artifact),
                })])
            })
            .await?;
        cancellation_guard.armed = false;
        let (artifact, bridge) = match outcomes.pop().ok_or_else(|| {
            Error::InferenceError("Voxtral ASR preparation returned no outcome".into())
        })? {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        let retained = artifact.retained;
        let mut prepared = prepared;
        prepared.install_voxtral_asr_execution_model(
            variant,
            model,
            Some(artifact.value),
            prompt_tokens,
        )?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        self.coordinator
            .admit_observed_from_preparation(bridge, execution, retained)
            .await
            .map(|job| (prepared, job))
            .map_err(|failure| failure.error)
    }

    pub(super) async fn prepare_parakeet_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::ParakeetAsr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request.model_variant.expect("validated Parakeet variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let model_arc = model.model_arc();
        let crate::models::registry::NativeAsrModel::Parakeet(parakeet) = model_arc.as_ref() else {
            return Err(Error::ModelLoadError(
                "Parakeet registry lease crossed model family".into(),
            ));
        };
        let max_symbols = parakeet.max_symbols_per_frame();
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Parakeet preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let model_for_features = model.clone();
        let (prepared, features) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let max_emittable_tokens =
                    crate::models::architectures::parakeet::asr::parakeet_max_emittable_tokens(
                        samples.len(),
                        sample_rate,
                        max_symbols,
                    )?;
                // The resample and log-mel run here, on a host worker, so the
                // device job runs only the encoder.
                let features_started = Instant::now();
                let features =
                    model_for_features.prepare_parakeet_host_features(&samples, sample_rate)?;
                record_host_features(variant, features_started);
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                install_parakeet_decode_budget(&mut request, max_emittable_tokens)?;
                Ok((request, features))
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| Error::Overloaded("Parakeet retained input exceeds u64".into()))?;
        // The log-mel features are held beside the request until the encode
        // drops them.
        let prepared_host_bytes = retained_host_bytes
            .checked_add(features.host_bytes()?)
            .ok_or_else(|| Error::Overloaded("Parakeet prepared host bytes overflowed".into()))?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let (samples, sample_rate) = prepared
            .prepared_asr_audio_for_executor()?
            .ok_or_else(|| Error::InferenceError("Parakeet decoded audio was lost".into()))?;
        if sample_rate == 0 {
            return Err(Error::InvalidInput(
                "Parakeet sample rate must be greater than zero".into(),
            ));
        }
        let resampled = samples
            .len()
            .checked_mul(16_000)
            .and_then(|value| value.checked_add(sample_rate as usize - 1))
            .map(|value| value / sample_rate as usize)
            .ok_or_else(|| Error::Overloaded("Parakeet resampled length overflowed".into()))?;
        let feature_frames = resampled.div_ceil(160).max(1);
        let encoded_frames = feature_frames.div_ceil(8).max(1);
        let retained_device_ceiling = u64::try_from(encoded_frames)
            .ok()
            .and_then(|frames| frames.checked_mul(1024 * 4))
            .ok_or_else(|| {
                Error::Overloaded("Parakeet retained tensor estimate overflowed".into())
            })?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        let prep_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources: asr_encoder_retained_resources(
                self.backend_router.context().backend_kind,
                prepared_host_bytes,
                retained_device_ceiling,
            )?,
        };
        let prep_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                prep_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => return Err(failure.error),
        };
        // Concurrent clips of one window encode as one padded batch.
        let outcome = self
            .parakeet_encoder_batcher
            .submit(ParakeetEncoderPending {
                job: prep_job,
                contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                backend: self.backend_router.context().backend_kind,
                features,
                language: prepared.asr_language_for_execution().map(str::to_owned),
                retained_host_bytes,
                retained_device_ceiling,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        let mut prepared = prepared;
        prepared.install_prepared_parakeet_artifact(variant, artifact.value)?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        match self
            .coordinator
            .admit_observed_from_preparation(bridge, execution, artifact.retained)
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => Err(failure.error),
        }
    }

    /// Nemotron 3.5 ASR Streaming, offline: a clip one pass covers decodes
    /// as a retained row. Its audio is decoded, resampled and turned into
    /// its log-mel on a host worker, concurrent clips encode as one padded
    /// batch, and the decode batches across rows. Longer audio and speaker
    /// attribution keep the atomic graph, whose single dispatch encodes and
    /// decodes the whole file in 30 s chunks.
    pub(super) async fn prepare_nemotron_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::NemotronAsr)
            || request.prepared_asr_execution_shape().is_some()
            || request.is_realtime_asr_session()
        {
            return Ok((request, job));
        }
        let variant = request.model_variant.expect("validated Nemotron variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let max_symbols = match model.model_arc().as_ref() {
            crate::models::registry::NativeAsrModel::Nemotron(nemotron) => {
                nemotron.max_symbols_per_frame()
            }
            _ => {
                return Err(Error::ModelLoadError(
                    "Nemotron registry lease crossed model family".into(),
                ))
            }
        };
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Nemotron preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let effective_context = self.model_registry.effective_context(variant);
        let model_for_features = model.clone();
        let (prepared, features) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                    &model_for_features,
                    variant,
                    &request,
                    effective_context,
                )?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &capabilities,
                    request.streaming,
                );
                if !nemotron_decodes_as_row(&plan, &request) {
                    request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                    request.install_prepared_asr_long_form_atomic(plan)?;
                    return Ok((request, None));
                }
                // The resample and log-mel run here, on a host worker, so the
                // device job runs only the encoder.
                let features_started = Instant::now();
                let features = model_for_features.prepare_nemotron_host_features(
                    &samples,
                    sample_rate,
                    request.asr_language_for_execution(),
                    request.asr_prompt_for_execution(),
                )?;
                record_host_features(variant, features_started);
                let max_emittable_tokens =
                    crate::models::architectures::nemotron::asr::nemotron_max_emittable_tokens(
                        features.encoded_len(),
                        max_symbols,
                    )?;
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                install_nemotron_decode_budget(&mut request, max_emittable_tokens)?;
                Ok((request, Some(features)))
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| Error::Overloaded("Nemotron retained input exceeds u64".into()))?;
        let Some(features) = features else {
            job.record_materialized_usage(JobResourceObservation::host(retained_host_bytes))?;
            let bridge = self.coordinator.bridge_preparation_admission(job)?;
            let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
            return self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
                .map(|job| (prepared, job))
                .map_err(|failure| failure.error);
        };
        // The log-mel features are held beside the request until the encode
        // drops them.
        let prepared_host_bytes = retained_host_bytes
            .checked_add(features.host_bytes()?)
            .ok_or_else(|| Error::Overloaded("Nemotron prepared host bytes overflowed".into()))?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let backend = self.backend_router.context().backend_kind;
        let retained_device_ceiling =
            crate::models::architectures::nemotron::asr::nemotron_encoder_projection_bytes(
                features.encoded_len(),
                backend == BackendKind::Metal,
            )?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        let prep_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources: asr_encoder_retained_resources(
                backend,
                prepared_host_bytes,
                retained_device_ceiling,
            )?,
        };
        let prep_job = self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                prep_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
            .map_err(|failure| failure.error)?;
        // Concurrent clips encode as one padded batch.
        let outcome = self
            .nemotron_encoder_batcher
            .submit(NemotronEncoderPending {
                job: prep_job,
                contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                backend,
                features,
                retained_host_bytes,
                retained_device_ceiling,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        let mut prepared = prepared;
        prepared.install_prepared_nemotron_artifact(variant, artifact.value)?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        self.coordinator
            .admit_observed_from_preparation(bridge, execution, artifact.retained)
            .await
            .map(|job| (prepared, job))
            .map_err(|failure| failure.error)
    }

    /// Granite Speech 5.0: decode the audio and plan its route on a host
    /// worker. A single segment whose prompt and budget fit one retained
    /// sequence is encoded (beside other requests' audio, through
    /// `GraniteSpeech5EncoderBatcher`) into a prompt artifact and runs as a
    /// retained row; longer audio dispatches the chunked atomic stage one
    /// chunk at a time, so a long file no longer holds the device for its
    /// whole length and the upload is never decoded on the device thread.
    pub(super) async fn prepare_granite_speech5_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::GraniteSpeech5Asr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request
            .model_variant
            .expect("validated Granite Speech 5.0 variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Granite Speech 5.0 model {variant} has no effective context"
                ))
            })?;
        let model_for_shape = model.clone();
        let (prepared, row) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                    &model_for_shape,
                    variant,
                    &request,
                    Some(context_limit),
                )?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &capabilities,
                    request.streaming,
                );
                let options = GraniteSpeech5RequestOptions {
                    language: request.asr_language_for_execution().map(str::to_string),
                    prompt: request.asr_prompt_for_execution().map(str::to_string),
                    translate_to: request.asr_task.translate_to.clone(),
                    keywords: request.asr_task.keywords.clone(),
                };
                // A single segment runs on the retained route when the loaded
                // model offers it (`IZWI_GRANITE_SPEECH5_RETAINED_DECODE`) and
                // its prompt and decode budget fit one retained sequence;
                // neither route recovers a single segment from a loop or
                // truncation, which only the chunk route (always atomic)
                // does.
                let audio_seconds = samples.len() as f32 / sample_rate.max(1) as f32;
                let budget =
                    crate::runtime::granite_speech5_asr_planned_max_tokens(&request, audio_seconds);
                // The log-mel runs here, on a host worker, and travels with
                // the request, so the device job runs only the encoder.
                let shaped = (!plan.requires_chunk_path()
                    && model_for_shape.supports_resumable_prefill())
                .then(|| {
                    let started = Instant::now();
                    let shaped = model_for_shape.granite_speech5_retained_preparation_features(
                        &samples,
                        sample_rate,
                        &options,
                    );
                    record_host_features(variant, started);
                    shaped
                })
                .transpose()?
                .filter(|(_, geometry)| {
                    granite_speech5_decodes_as_row(geometry.prompt_tokens, budget, context_limit)
                });
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                match shaped {
                    Some((features, geometry)) => {
                        // Admission claims the sequence's pages for
                        // `max_tokens` in full: narrow an omitted budget to
                        // the one the decode uses for this audio's duration,
                        // so concurrent rows share the retained pool.
                        request.params.max_tokens = budget;
                        request.install_prepared_sequence_input_tokens(
                            geometry.prompt_tokens,
                            context_limit,
                        )?;
                        Ok((request, Some((geometry, options, features))))
                    }
                    None => {
                        request.install_prepared_asr_long_form_atomic(plan)?;
                        Ok((request, None))
                    }
                }
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| {
                Error::Overloaded("Granite Speech 5.0 retained input exceeds u64".into())
            })?;
        // The features are held beside the request until the encode drops
        // them.
        let features_host_bytes = match &row {
            Some((_, _, features)) => features.host_bytes().ok_or_else(|| {
                Error::Overloaded("Granite Speech 5.0 feature bytes overflow".into())
            })?,
            None => 0,
        };
        let prepared_host_bytes = retained_host_bytes
            .checked_add(features_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("Granite Speech 5.0 prepared host bytes overflow".into())
            })?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        let Some((geometry, options, features)) = row else {
            let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
            return match self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
            {
                Ok(job) => Ok((prepared, job)),
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    Err(error)
                }
            };
        };
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Granite Speech 5.0 preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let preparation_contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let artifact_host_bytes = geometry.language_bytes;
        let total_retained_host_bytes = retained_host_bytes
            .checked_add(artifact_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("Granite Speech 5.0 retained host bytes overflow".into())
            })?;
        let resources = asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            total_retained_host_bytes
                .checked_add(features_host_bytes)
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech 5.0 prepared host bytes overflow".into())
                })?,
            geometry.retained_device_bytes,
        )?;
        let prep_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources,
        };
        let prep_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                prep_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let outcome = self
            .granite_speech5_encoder_batcher
            .submit(GraniteSpeech5EncoderPending {
                job: prep_job,
                contract: preparation_contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                features,
                request: options,
                geometry,
                retained_host_bytes: total_retained_host_bytes,
                artifact_host_bytes,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        if artifact.prompt_tokens() != geometry.prompt_tokens
            || artifact.audio_tokens() != geometry.audio_tokens
            || artifact.resident_host_bytes() != artifact_host_bytes
            || artifact.resident_tensor_bytes()? != geometry.retained_device_bytes
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "Granite Speech 5.0 artifact drifted from admitted geometry".into(),
            ));
        }
        let mut prepared = prepared;
        prepared.install_prepared_granite_speech5_artifact(variant, artifact)?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                execution,
                JobResourceObservation {
                    host_bytes: total_retained_host_bytes,
                    accelerator_bytes: geometry.retained_device_bytes,
                },
            )
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    /// Rumble: decode the audio and plan its route on a host worker. Audio
    /// of up to 30 s is encoded (through `RumbleEncoderBatcher`) into a
    /// prompt artifact and runs as a retained row beside other requests;
    /// longer audio runs on the atomic stage, which chunks it.
    pub(super) async fn prepare_rumble_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::RumbleAsr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request
            .model_variant
            .expect("validated Rumble variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Rumble model {variant} has no effective context"
                ))
            })?;
        let model_for_shape = model.clone();
        let (prepared, row) = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let (samples, sample_rate) = decode_asr_request_audio(&request)?;
                let capabilities = crate::engine::AsrRouteCapabilities::for_native_model(
                    &model_for_shape,
                    variant,
                    &request,
                    Some(context_limit),
                )?;
                let plan = crate::engine::asr_route_plan(
                    &samples,
                    sample_rate,
                    &capabilities,
                    request.streaming,
                );
                let options = RumbleRequestOptions {
                    language: request.asr_language_for_execution().map(str::to_string),
                    prompt: request.asr_prompt_for_execution().map(str::to_string),
                    style: RumbleTranscriptStyle::from_request(&request.asr_task.style),
                };
                // The log-mel runs here, on a host worker, and travels with
                // the request, so the device job runs only the encoder. A
                // single segment runs on the retained route when the loaded
                // model offers it (`IZWI_RUMBLE_RETAINED_DECODE`).
                let shaped = (!plan.requires_chunk_path()
                    && model_for_shape.supports_resumable_prefill())
                .then(|| {
                    let started = Instant::now();
                    let shaped = model_for_shape.rumble_retained_preparation_features(
                        &samples,
                        sample_rate,
                        &options,
                    );
                    record_host_features(variant, started);
                    shaped
                })
                .transpose()?
                .and_then(|(features, geometry)| {
                    rumble_row_budget(&request, geometry.prompt_tokens, context_limit)
                        .map(|budget| (features, geometry, budget))
                });
                request.install_prepared_asr_audio(variant, samples, sample_rate)?;
                match shaped {
                    Some((features, geometry, budget)) => {
                        // Admission claims the sequence's pages for
                        // `max_tokens` in full: narrow the budget to the one
                        // the decode uses, so concurrent rows share the
                        // retained pool.
                        request.params.max_tokens = budget;
                        request.install_prepared_sequence_input_tokens(
                            geometry.prompt_tokens,
                            context_limit,
                        )?;
                        Ok((request, Some((geometry, options, features))))
                    }
                    None => {
                        request.install_prepared_asr_long_form_atomic(plan)?;
                        Ok((request, None))
                    }
                }
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| {
                Error::Overloaded("Rumble retained input exceeds u64".into())
            })?;
        // The features are held beside the request until the encode drops
        // them.
        let features_host_bytes = match &row {
            Some((_, _, features)) => u64::try_from(std::mem::size_of_val(features.flat.as_slice()))
                .map_err(|_| Error::Overloaded("Rumble feature bytes overflow".into()))?,
            None => 0,
        };
        let prepared_host_bytes = retained_host_bytes
            .checked_add(features_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("Rumble prepared host bytes overflow".into())
            })?;
        job.record_materialized_usage(JobResourceObservation::host(prepared_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        let Some((geometry, options, features)) = row else {
            let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
            return match self
                .coordinator
                .admit_observed_from_preparation(bridge, spec, observation)
                .await
            {
                Ok(job) => Ok((prepared, job)),
                Err(failure) => {
                    drop(prepared);
                    let error = failure.error;
                    drop(failure.bridge);
                    Err(error)
                }
            };
        };
        let residency = residency_lease.ok_or_else(|| {
            Error::InferenceError("Rumble preparation requires model residency".into())
        })?;
        let loaded_bundle = self
            .model_lifecycle
            .try_get_ready_bundle(residency.variant());
        let preparation_contract = loaded_contract_for_residency(
            residency,
            loaded_bundle.as_deref(),
            CapabilityKind::Asr,
            false,
            false,
            self.coordinator.execution_group_id(),
            self.backend_router.context().backend_kind,
            Some(ExecutionTargetKind::TokenEngine),
        )?;
        let artifact_host_bytes = geometry.language_bytes;
        let total_retained_host_bytes = retained_host_bytes
            .checked_add(artifact_host_bytes)
            .ok_or_else(|| {
                Error::Overloaded("Rumble retained host bytes overflow".into())
            })?;
        let resources = asr_encoder_retained_resources(
            self.backend_router.context().backend_kind,
            total_retained_host_bytes
                .checked_add(features_host_bytes)
                .ok_or_else(|| {
                    Error::Overloaded("Rumble prepared host bytes overflow".into())
                })?,
            geometry.retained_device_bytes,
        )?;
        let prep_spec = JobSpec {
            request_id: prepared.id.clone(),
            lane: CoordinatorLane::Atomic,
            priority: prepared.priority,
            workload_class: prepared.workload_class,
            deadline: prepared.deadline,
            resources,
        };
        let prep_job = match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                prep_spec,
                JobResourceObservation::host(prepared_host_bytes),
            )
            .await
        {
            Ok(job) => job,
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                return Err(error);
            }
        };
        let outcome = self
            .rumble_encoder_batcher
            .submit(RumbleEncoderPending {
                job: prep_job,
                contract: preparation_contract,
                model: model.clone(),
                model_label: variant.dir_name(),
                features,
                request: options,
                geometry,
                retained_host_bytes: total_retained_host_bytes,
                artifact_host_bytes,
                cancellation: PreparationCancellation::default(),
                response: None,
            })
            .await?;
        let (artifact, bridge) = match outcome {
            PreparationRowOutcome::Committed { artifact, bridge } => (artifact.value, bridge),
            PreparationRowOutcome::Cancelled => return Err(Error::Cancelled(prepared.id.clone())),
            PreparationRowOutcome::TimedOut => return Err(Error::Timeout(prepared.id.clone())),
            PreparationRowOutcome::Failed(error) => return Err(error),
        };
        if artifact.prompt_tokens() != geometry.prompt_tokens
            || artifact.audio_tokens() != geometry.audio_tokens
            || artifact.resident_host_bytes() != artifact_host_bytes
            || artifact.resident_tensor_bytes()? != geometry.retained_device_bytes
        {
            drop(artifact);
            drop(prepared);
            drop(bridge);
            return Err(Error::InferenceError(
                "Rumble artifact drifted from admitted geometry".into(),
            ));
        }
        let mut prepared = prepared;
        prepared.install_prepared_rumble_artifact(variant, artifact)?;
        let (execution, _) = self.coordinator_job_for_request(&prepared)?;
        match self
            .coordinator
            .admit_observed_from_preparation(
                bridge,
                execution,
                JobResourceObservation {
                    host_bytes: total_retained_host_bytes,
                    accelerator_bytes: geometry.retained_device_bytes,
                },
            )
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    /// Whisper and Cohere Transcribe 2 (a batched encoder, then a retained
    /// decode row) as one boxed step of the pipeline. Each step of
    /// `prepare_asr_shape_for_binding` keeps its own copies of the request
    /// in that future's poll frame in a debug build, so a family added there
    /// deepens the stack of every request; chosen here it does not. Each
    /// stage passes another family's request through untouched, so only the
    /// request's own family's stage runs.
    fn prepare_encoder_row_asr_shape_for_binding<'a>(
        &'a self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&'a ModelResidencyLease>,
    ) -> futures::future::BoxFuture<'a, Result<(EngineCoreRequest, JobLease)>> {
        let cohere = request
            .model_variant
            .is_some_and(|variant| variant.family() == ModelFamily::CohereTranscribe2Asr);
        if cohere {
            Box::pin(self.prepare_cohere_transcribe2_asr_shape_for_binding(
                request,
                job,
                residency_lease,
            ))
        } else {
            Box::pin(self.prepare_whisper_asr_shape_for_binding(request, job, residency_lease))
        }
    }

    pub(super) async fn prepare_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
        residency_lease: Option<&ModelResidencyLease>,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        let (request, job) = self
            .prepare_qwen3_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_encoder_row_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_vibevoice_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_granite_speech_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_granite_speech5_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_rumble_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_parakeet_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_nemotron_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_lfm25_audio_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_lfm3_audio_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_voxtral_asr_shape_for_binding(request, job, residency_lease)
            .await?;
        let (request, job) = self
            .prepare_nemotron_transcribe_asr_shape_for_binding(request, job)
            .await?;
        self.prepare_sov_transcribe_asr_shape_for_binding(request, job)
            .await
    }

    /// Seal a Nemotron 3.5 Transcribe request as a retained row: its audio
    /// (up to an hour, one pass) is decoded, resampled and turned into the
    /// family's log-mel, window plan and prompt on the host; the perception
    /// windows encode inside the row's prefill spans.
    pub(super) async fn prepare_nemotron_transcribe_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::NemotronTranscribeAsr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request
            .model_variant
            .expect("validated Nemotron 3.5 Transcribe variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .unwrap_or(crate::models::architectures::nemotron_transcribe::MAX_CONTEXT_TOKENS);
        let prepared = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let features_started = Instant::now();
                request.prepare_nemotron_transcribe_row(variant, model, context_limit)?;
                record_host_features(variant, features_started);
                Ok(request)
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| {
                Error::Overloaded("Nemotron 3.5 Transcribe retained input exceeds u64".into())
            })?;
        job.record_materialized_usage(JobResourceObservation::host(retained_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
        match self
            .coordinator
            .admit_observed_from_preparation(bridge, spec, observation)
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    /// Seal a SOV-Transcribe request as a retained row: its audio is
    /// decoded, resampled and turned into the family's whole-clip log-mel,
    /// window plan and prompt on the host; the windows encode inside the
    /// row's first prefill span.
    pub(super) async fn prepare_sov_transcribe_asr_shape_for_binding(
        &self,
        request: EngineCoreRequest,
        job: JobLease,
    ) -> Result<(EngineCoreRequest, JobLease)> {
        if request.task_type != TaskType::ASR
            || request
                .model_variant
                .is_none_or(|variant| variant.family() != ModelFamily::SovTranscribeAsr)
            || request.prepared_asr_execution_shape().is_some()
        {
            return Ok((request, job));
        }
        let variant = request
            .model_variant
            .expect("validated SOV-Transcribe variant");
        let model = self
            .model_registry
            .get_asr_lease(variant)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("ASR model {variant} is not loaded")))?;
        let context_limit = self
            .model_registry
            .effective_context(variant)
            .unwrap_or(crate::models::architectures::sov_transcribe::MAX_CONTEXT_TOKENS);
        let prepared = self
            .coordinator
            .run_host_blocking_stage(&job, move || {
                let mut request = request;
                let features_started = Instant::now();
                request.prepare_sov_transcribe_row(variant, model, context_limit)?;
                record_host_features(variant, features_started);
                Ok(request)
            })
            .await?;
        let retained_host_bytes = u64::try_from(retained_engine_request_input_bytes(&prepared)?)
            .map_err(|_| {
                Error::Overloaded("SOV-Transcribe retained input exceeds u64".into())
            })?;
        job.record_materialized_usage(JobResourceObservation::host(retained_host_bytes))?;
        let bridge = self.coordinator.bridge_preparation_admission(job)?;
        let (spec, observation) = self.coordinator_job_for_request(&prepared)?;
        match self
            .coordinator
            .admit_observed_from_preparation(bridge, spec, observation)
            .await
        {
            Ok(job) => Ok((prepared, job)),
            Err(failure) => {
                drop(prepared);
                let error = failure.error;
                drop(failure.bridge);
                Err(error)
            }
        }
    }

    /// Decide from the canonical decoded audio, before the request's route is
    /// prepared, whether the whole input holds no speech for a model family
    /// that hallucinates on non-speech (PIPE-18). The decode is transient:
    /// route preparation decodes its own copy, because families without a
    /// preparer must not carry prepared audio.
    pub(super) async fn asr_no_speech_gate(
        &self,
        request: EngineCoreRequest,
        job: &JobLease,
    ) -> Result<(EngineCoreRequest, Option<AsrNoSpeechGate>)> {
        if !asr_no_speech_gate_applies(&request) {
            return Ok((request, None));
        }
        let (request, gate) = self
            .coordinator
            .run_host_blocking_stage(job, move || {
                let (samples, sample_rate) =
                    crate::engine::decode_request_audio_with_rate(&request)?;
                let gate = AsrNoSpeechGate::evaluate(&samples, sample_rate);
                Ok((request, gate))
            })
            .await?;
        if gate.is_some() {
            self.telemetry.record_asr_no_speech_gated();
        }
        Ok((request, gate))
    }
}
