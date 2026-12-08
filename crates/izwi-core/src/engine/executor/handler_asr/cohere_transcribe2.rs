//! Cohere Transcribe 2: the retained row path. A piece of up to 35 s is one
//! row: its six prompt tokens prefill through the sequence handler here (one
//! row per dispatch on the scalar stage, or every row of a batched prefill
//! dispatch in turn), and its decode steps run with every other live row in
//! one batched model call. The long-form atomic route stays in
//! `handler_asr.rs`.

use super::*;

/// The step a prefill span reports: prefill completion is a scheduling
/// boundary and never consumes the first decode token.
fn prefill_boundary_step(last_tokens_generated: usize) -> NativeAsrDecodeStep {
    NativeAsrDecodeStep {
        delta: String::new(),
        text: String::new(),
        tokens_generated: last_tokens_generated,
        finished: false,
    }
}

impl NativeExecutor {
    pub(super) fn cohere_transcribe2_asr_sequence_request(
        &self,
        request: &EngineCoreRequest,
        scheduled: &ScheduledRequest,
        mut managed_state: Option<super::super::RetainedRowManagedState>,
    ) -> Result<ModelSessionResult> {
        let variant = Self::resolve_variant(request)?;
        let model = request.prepared_asr_model_for_executor()?.ok_or_else(|| {
            Error::InferenceError(
                "Cohere Transcribe 2 sequence request lost its model identity".into(),
            )
        })?;
        let mut retained = managed_state.take().ok_or_else(|| {
            Error::InferenceError(
                "Cohere Transcribe 2 sequence request lost retained paged state".into(),
            )
        })?;
        if retained.tensor_state.is_some() {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 retained sequence unexpectedly received tensor state".into(),
            ));
        }
        let cache = retained.take_only_paged()?;
        let cross_runtime = request
            .v2_state_runtime()
            .and_then(|runtime| runtime.retained_static_attention_runtime())
            .ok_or_else(|| {
                Error::InferenceError(
                    "Cohere Transcribe 2 sequence request lost retained cross-attention state"
                        .into(),
                )
            })?;
        let prompt_tokens = request.num_prompt_tokens();
        let resumable_span = scheduled
            .is_prefill
            .then(|| resumable_asr_prefill_span(scheduled, prompt_tokens))
            .transpose()?;
        let session = scheduled.session_key();
        let mut state_lease = ExecutorStateLease::checkout(
            &self.asr_decode_states,
            session,
            variant,
            "Cohere Transcribe 2 decode",
        )?;
        if state_lease
            .state()
            .is_some_and(|state| state.variant != variant || !Arc::ptr_eq(&state.model, &model))
        {
            state_lease.discard_state();
        }
        let mut checkpoint = None;
        let mut fresh = false;
        if state_lease.state().is_some() {
            let state = &mut state_lease.require_state_mut()?.state;
            checkpoint = Some(state.begin_managed_quantum(cache)?);
            state_lease.mark_dirty();
        } else {
            if !scheduled.is_prefill || scheduled.num_computed_tokens != 0 {
                return Err(Error::InferenceError(
                    "Cohere Transcribe 2 sequence lost its state before initial prefill".into(),
                ));
            }
            let prepared = request
                .prepared_cohere_transcribe2_window_for_executor()?
                .ok_or_else(|| {
                    Error::InferenceError(
                        "Cohere Transcribe 2 sequence lost its prepared window".into(),
                    )
                })?;
            let (samples, sample_rate) =
                request.prepared_asr_audio_for_executor()?.ok_or_else(|| {
                    Error::InferenceError("Cohere Transcribe 2 sequence lost decoded audio".into())
                })?;
            let options = CohereTranscribe2RequestOptions::from_request(
                request.asr_language_for_execution(),
                &request.asr_task.style,
            )?;
            // The budget the atomic route gives the same piece.
            let max_new_tokens = Self::asr_chunk_generation_options(
                request,
                variant.family(),
                samples.len(),
                sample_rate,
                &Self::asr_generation_options(request),
                self.asr_effective_context(variant)
                    .zip(model.audio_token_rate()),
            )
            .max_new_tokens;
            let Some(decode_state) = run_asr_model_call(request, || {
                Self::run_blocking(|| {
                    // Registration and model ownership transfer are one synchronous
                    // boundary: after registration succeeds, the model call owns release
                    // on both success and failure.
                    let cross_sequence = cross_runtime.register_sequence()?;
                    model.start_cohere_transcribe2_resumable_prefill(
                        prepared.as_ref(),
                        &options,
                        Some(max_new_tokens),
                        cache,
                        cross_runtime,
                        cross_sequence,
                    )
                })
            })?
            else {
                state_lease.release()?;
                return Ok(ModelSessionResult::cancelled(ExecutorOutput::cancelled(
                    request.id.clone(),
                )));
            };
            if decode_state.prefill_token_count() != Some(prompt_tokens) {
                return Err(Error::InferenceError(
                    "Cohere Transcribe 2 prompt geometry differs from scheduler admission".into(),
                ));
            }
            let model_lease = request
                .prepared_asr_model_lease_for_executor()?
                .ok_or_else(|| {
                    Error::InferenceError(
                        "Cohere Transcribe 2 sequence lost model residency".into(),
                    )
                })?;
            state_lease.install_state(ActiveAsrDecode {
                variant,
                model: model.clone(),
                _model_lease: model_lease,
                state: decode_state,
                last_tokens_generated: 0,
                stream_sequence: 0,
                input_sample_rate: sample_rate,
                input_sample_count: samples.len(),
                clock: Default::default(),
            })?;
            fresh = true;
        }

        if request.is_cancelled() {
            if let Some(checkpoint) = checkpoint.take() {
                state_lease
                    .require_state_mut()?
                    .state
                    .rollback_managed_quantum(checkpoint)?;
                state_lease.mark_clean();
            } else if fresh {
                state_lease.discard_state();
            }
            state_lease.release()?;
            return Ok(ModelSessionResult::cancelled(ExecutorOutput::cancelled(
                request.id.clone(),
            )));
        }

        state_lease.mark_dirty();
        let execution = (|| {
            let active = state_lease.require_state_mut()?;
            let iterations = if scheduled.is_prefill {
                1
            } else {
                scheduled.num_tokens.max(1)
            };
            let positions_before = active
                .model
                .cohere_transcribe2_retained_positions(&active.state)
                .unwrap_or(0);
            let mut generated = 0usize;
            let mut text = String::new();
            let mut finished = false;
            let mut cancelled = false;
            let mut diagnostics = None;
            let mut events = Vec::new();
            for _ in 0..iterations {
                if request.is_cancelled() {
                    cancelled = true;
                    break;
                }
                let step = if let Some((start, end)) = resumable_span {
                    let Some(_complete) = run_asr_model_call(request, || {
                        Self::run_blocking(|| {
                            active.model.continue_cohere_transcribe2_resumable_prefill(
                                &mut active.state,
                                start,
                                end,
                            )
                        })
                    })?
                    else {
                        cancelled = true;
                        break;
                    };
                    // Prefill completion is a scheduling boundary. Never consume the first
                    // decode token in the final prefill quantum: it needs its own reservation
                    // and cancellation/transaction fence.
                    prefill_boundary_step(active.last_tokens_generated)
                } else {
                    let Some(step) = run_asr_model_call(request, || {
                        Self::run_blocking(|| {
                            active
                                .model
                                .decode_cohere_transcribe2_retained_step(&mut active.state)
                        })
                    })?
                    else {
                        cancelled = true;
                        break;
                    };
                    step
                };
                if step.finished {
                    // Word timing runs on the device, once, as the row ends.
                    let Some(published) = run_asr_model_call(request, || {
                        Self::run_blocking(|| {
                            active
                                .model
                                .cohere_transcribe2_terminal_diagnostics(&active.state)
                        })
                    })?
                    else {
                        cancelled = true;
                        break;
                    };
                    diagnostics = published;
                }
                if request.is_cancelled() {
                    cancelled = true;
                    break;
                }
                generated = generated.saturating_add(
                    step.tokens_generated
                        .saturating_sub(active.last_tokens_generated),
                );
                active.last_tokens_generated = step.tokens_generated;
                text = step.text.clone();
                events.push((step.delta, step.finished));
                if step.finished {
                    finished = true;
                    break;
                }
            }
            if !cancelled {
                if let Some(tx) = Self::stream_sender(request) {
                    for (delta, event_finished) in events {
                        if request.is_cancelled() {
                            cancelled = true;
                            break;
                        }
                        if !delta.is_empty() {
                            Self::stream_text_with_policy(
                                &tx,
                                request.stream_policy,
                                &request.id,
                                &mut active.stream_sequence,
                                delta,
                            )?;
                        }
                        if event_finished {
                            Self::stream_final_marker_with_policy(
                                &tx,
                                request.stream_policy,
                                &request.id,
                                &mut active.stream_sequence,
                            )?;
                        }
                    }
                }
                cancelled |= request.is_cancelled();
            }
            if cancelled {
                let _ = request.take_staged_stream_outputs()?;
            }
            let completions = if cancelled {
                Vec::new()
            } else {
                active.state.take_managed_write_completions()
            };
            // Positions appended, not tokens: the budget's last token is
            // emitted without a forward.
            let appended = active
                .model
                .cohere_transcribe2_retained_positions(&active.state)
                .unwrap_or(0)
                .saturating_sub(positions_before);
            Ok((
                generated,
                appended,
                text,
                finished,
                cancelled,
                active.input_sample_rate,
                active.input_sample_count,
                completions,
                diagnostics,
            ))
        })();
        let (
            generated,
            appended,
            text,
            finished,
            cancelled,
            sample_rate,
            sample_count,
            completions,
            diagnostics,
        ) = match execution {
            Ok(value) => value,
            Err(error) => {
                let _ = request.take_staged_stream_outputs()?;
                if let Some(checkpoint) = checkpoint.take() {
                    state_lease
                        .require_state_mut()?
                        .state
                        .rollback_managed_quantum(checkpoint)?;
                    state_lease.mark_clean();
                } else if fresh {
                    state_lease.discard_state();
                }
                return Err(error);
            }
        };
        if cancelled {
            if let Some(checkpoint) = checkpoint.take() {
                state_lease
                    .require_state_mut()?
                    .state
                    .rollback_managed_quantum(checkpoint)?;
                state_lease.mark_clean();
            } else if fresh {
                state_lease.discard_state();
            }
            state_lease.release()?;
            return Ok(ModelSessionResult::cancelled(ExecutorOutput::cancelled(
                request.id.clone(),
            )));
        }
        if let Some(checkpoint) = checkpoint.take() {
            state_lease
                .require_state_mut()?
                .state
                .commit_managed_quantum(checkpoint)?;
        }
        let tokens_processed = if scheduled.is_prefill {
            scheduled.num_tokens
        } else {
            appended
        };
        if finished {
            state_lease.release()?;
        } else {
            state_lease.restore()?;
        }
        Ok(ModelSessionResult::sequence(ExecutorOutput {
            request_id: request.id.clone(),
            audio: Some(AudioOutput {
                streamed_samples: None,
                samples: Vec::new(),
                sample_rate,
                duration_secs: if sample_rate == 0 {
                    0.0
                } else {
                    sample_count as f32 / sample_rate as f32
                },
            }),
            text: Some(text),
            input_transcription: None,
            tokens_processed,
            tokens_generated: generated,
            finished,
            phase_timing_override: None,
            asr_diagnostics: diagnostics,
            error: None,
            logprobs: Vec::new(),
        })
        .with_managed_cache_completions(completions))
    }
}

impl NativeExecutor {
    /// One continuous decode step of retained Cohere Transcribe 2 rows: every
    /// live row decodes one token in one batched model call, then settles
    /// alone. A finished row times its words when the request asked for
    /// them, publishes its transcript and releases its state; a cancelled
    /// row rolls back to its checkpoint. Rows never fail each other once
    /// the model call succeeded.
    pub(super) fn cohere_transcribe2_asr_decode_batch_with_managed(
        &self,
        ordered_requests: &[&EngineCoreRequest],
        scheduled: &[ScheduledRequest],
        mut managed_caches: Vec<Option<super::super::RetainedRowManagedState>>,
    ) -> Result<Vec<ModelSessionResult>> {
        let mut outputs = (0..scheduled.len())
            .map(|_| None)
            .collect::<Vec<Option<ModelSessionResult>>>();
        let mut live_indices = Vec::with_capacity(scheduled.len());
        for (index, request) in ordered_requests.iter().enumerate() {
            if request.is_cancelled() {
                outputs[index] = Some(ModelSessionResult::cancelled_before_dispatch(
                    ExecutorOutput::cancelled(request.id.clone()),
                ));
            } else {
                live_indices.push(index);
            }
        }
        let Some(&first) = live_indices.first() else {
            return collect_batch_outputs(outputs);
        };
        let model = ordered_requests[first]
            .prepared_asr_model_for_executor()?
            .ok_or_else(|| {
                Error::InferenceError(
                    "continuous Cohere Transcribe 2 row lost its model identity".into(),
                )
            })?;
        let mut checked_out = Vec::with_capacity(live_indices.len());
        for index in live_indices.iter().copied() {
            let request = ordered_requests[index];
            let variant = Self::resolve_variant(request)?;
            let row_model = request.prepared_asr_model_for_executor()?.ok_or_else(|| {
                Error::InferenceError(
                    "continuous Cohere Transcribe 2 row lost its model identity".into(),
                )
            })?;
            if variant.family() != ModelFamily::CohereTranscribe2Asr
                || !Arc::ptr_eq(&model, &row_model)
            {
                return Err(Error::InferenceError(
                    "continuous Cohere Transcribe 2 batch spans different loaded models".into(),
                ));
            }
            let session = scheduled[index].session_key();
            let lease = ExecutorStateLease::checkout(
                &self.asr_decode_states,
                session.clone(),
                variant,
                "continuous Cohere Transcribe 2 decode",
            )?;
            let state = lease.state().ok_or_else(|| {
                Error::InferenceError(format!(
                    "continuous Cohere Transcribe 2 session {}:{} has no active decode state",
                    session.request_id, session.epoch
                ))
            })?;
            if state.variant != variant || !Arc::ptr_eq(&state.model, &model) {
                return Err(Error::InferenceError(
                    "continuous Cohere Transcribe 2 state identity does not match its request"
                        .into(),
                ));
            }
            checked_out.push((index, session, lease));
        }

        let mut active_states = super::continuous::ContinuousAsrStateBatch::new(checked_out);
        for (index, _, lease, checkpoint) in &mut active_states.rows {
            let mut views = managed_caches[*index].take().ok_or_else(|| {
                Error::InferenceError(
                    "continuous Cohere Transcribe 2 decode requires retained physical KV".into(),
                )
            })?;
            if views.tensor_state.is_some() {
                return Err(Error::InferenceError(
                    "continuous Cohere Transcribe 2 row unexpectedly received tensor state".into(),
                ));
            }
            let cache = views.take_only_paged()?;
            let state = lease.require_state_mut()?;
            let restore = (state.last_tokens_generated, state.stream_sequence);
            *checkpoint = Some((
                state.state.begin_managed_quantum(cache)?,
                restore.0,
                restore.1,
            ));
            lease.mark_dirty();
        }

        // Cancellation after the reservations rebound: roll those rows back
        // and leave them out of the model call.
        for row in 0..active_states.rows.len() {
            let index = active_states.rows[row].0;
            if ordered_requests[index].is_cancelled() {
                cancel_batch_row(&mut active_states, row, ordered_requests, &mut outputs)?;
            }
        }
        let call_rows = (0..active_states.rows.len())
            .filter(|row| outputs[active_states.rows[*row].0].is_none())
            .collect::<Vec<_>>();
        let positions = |active_states: &mut super::continuous::ContinuousAsrStateBatch<'_>,
                         row: usize|
         -> Result<usize> {
            let active = active_states.rows[row].2.require_state_mut()?;
            active
                .model
                .cohere_transcribe2_retained_positions(&active.state)
                .ok_or_else(|| {
                    Error::InferenceError(
                        "continuous Cohere Transcribe 2 row holds a foreign state".into(),
                    )
                })
        };
        let positions_before = call_rows
            .iter()
            .map(|row| positions(&mut active_states, *row))
            .collect::<Result<Vec<_>>>()?;
        let steps = if call_rows.is_empty() {
            Vec::new()
        } else {
            // A quantum may grant a row several steps while nothing waits.
            let granted = call_rows
                .iter()
                .map(|row| scheduled[active_states.rows[*row].0].num_tokens.max(1))
                .collect::<Vec<_>>();
            let mut state_refs = active_states
                .rows
                .iter_mut()
                .filter(|(index, _, _, _)| outputs[*index].is_none())
                .map(|(_, _, lease, _)| lease.require_state_mut().map(|state| &mut state.state))
                .collect::<Result<Vec<_>>>()?;
            let steps = Self::run_blocking(|| {
                model.decode_cohere_transcribe2_retained_step_batch(&mut state_refs, &granted)
            })?;
            if let Some(call) = retained_asr_batch_model_call(
                crate::engine::NativeBatchMode::Continuous,
                state_refs.len(),
            ) {
                crate::engine::metrics::record_engine_model_call(call);
            }
            steps
        };
        if steps.len() != call_rows.len() {
            return Err(Error::InferenceError(
                "continuous Cohere Transcribe 2 model returned the wrong number of rows".into(),
            ));
        }

        let mut continuing = vec![false; scheduled.len()];
        for ((row, step), before) in call_rows.into_iter().zip(steps).zip(positions_before) {
            let index = active_states.rows[row].0;
            // The positions the quantum appended: one per token the row
            // went on from. A finishing step (EOT or budget) appends none.
            let appended = positions(&mut active_states, row)?.saturating_sub(before);
            let request = ordered_requests[index];
            if request.is_cancelled() {
                cancel_batch_row(&mut active_states, row, ordered_requests, &mut outputs)?;
                continue;
            }
            let active = active_states.rows[row].2.require_state_mut()?;
            let diagnostics = if step.finished {
                // Word timing runs on the device, once, as the row ends.
                match Self::run_blocking(|| {
                    active
                        .model
                        .cohere_transcribe2_terminal_diagnostics(&active.state)
                }) {
                    Ok(diagnostics) => diagnostics,
                    Err(error) => {
                        let _ = request.take_staged_stream_outputs();
                        active_states.rollback_row(row)?;
                        outputs[index] = Some(ModelSessionResult::sequence(ExecutorOutput::error(
                            request.id.clone(),
                            format!(
                                "continuous Cohere Transcribe 2 row diagnostics failed: {error}"
                            ),
                        )));
                        continue;
                    }
                }
            } else {
                None
            };
            let generated = step
                .tokens_generated
                .saturating_sub(active.last_tokens_generated);
            active.last_tokens_generated = step.tokens_generated;
            let streamed = (|| -> Result<()> {
                let Some(tx) = Self::stream_sender(request) else {
                    return Ok(());
                };
                if !step.delta.is_empty() {
                    Self::stream_text_with_policy(
                        &tx,
                        request.stream_policy,
                        &request.id,
                        &mut active.stream_sequence,
                        step.delta.clone(),
                    )?;
                }
                if step.finished {
                    Self::stream_final_marker_with_policy(
                        &tx,
                        request.stream_policy,
                        &request.id,
                        &mut active.stream_sequence,
                    )?;
                }
                Ok(())
            })();
            if let Err(error) = streamed {
                let _ = request.take_staged_stream_outputs();
                active_states.rollback_row(row)?;
                outputs[index] = Some(ModelSessionResult::sequence(ExecutorOutput::error(
                    request.id.clone(),
                    format!("continuous Cohere Transcribe 2 stream staging failed: {error}"),
                )));
                continue;
            }
            let (sample_rate, sample_count) = (active.input_sample_rate, active.input_sample_count);
            let completions = active.state.take_managed_write_completions();
            continuing[index] = !step.finished;
            outputs[index] = Some(
                ModelSessionResult::sequence(ExecutorOutput {
                    request_id: request.id.clone(),
                    audio: Some(AudioOutput {
                        streamed_samples: None,
                        samples: Vec::new(),
                        sample_rate,
                        duration_secs: if sample_rate == 0 {
                            0.0
                        } else {
                            sample_count as f32 / sample_rate as f32
                        },
                    }),
                    text: Some(step.text),
                    input_transcription: None,
                    tokens_processed: appended,
                    tokens_generated: generated,
                    finished: step.finished,
                    phase_timing_override: None,
                    asr_diagnostics: diagnostics,
                    error: None,
                    logprobs: Vec::new(),
                })
                .with_managed_cache_completions(completions),
            );
        }

        // Rows cancelled while later rows settled roll back with their
        // private outputs and detached completions.
        for row in 0..active_states.rows.len() {
            let index = active_states.rows[row].0;
            if late_cancelled_batch_row(
                ordered_requests[index].is_cancelled(),
                active_states.rows[row].3.is_some(),
            ) {
                continuing[index] = false;
                cancel_batch_row(&mut active_states, row, ordered_requests, &mut outputs)?;
            }
        }

        let committed = match active_states.commit() {
            Ok(states) => states,
            Err(error) => {
                for index in live_indices {
                    let _ = ordered_requests[index].take_staged_stream_outputs();
                }
                return Err(error);
            }
        };
        for (index, _, lease) in committed {
            let request = ordered_requests[index];
            let transition = if continuing[index] {
                lease.restore()
            } else {
                lease.release()
            };
            if let Err(error) = transition {
                outputs[index] = Some(ModelSessionResult::sequence(ExecutorOutput::error(
                    request.id.clone(),
                    format!("continuous Cohere Transcribe 2 state transition failed: {error}"),
                )));
            }
        }
        collect_batch_outputs(outputs)
    }
}

/// Roll `row` back to its checkpoint and answer it as cancelled.
fn cancel_batch_row(
    states: &mut super::continuous::ContinuousAsrStateBatch<'_>,
    row: usize,
    requests: &[&EngineCoreRequest],
    outputs: &mut [Option<ModelSessionResult>],
) -> Result<()> {
    let index = states.rollback_row(row)?;
    let request = requests[index];
    let _ = request.take_staged_stream_outputs()?;
    outputs[index] = Some(ModelSessionResult::cancelled(ExecutorOutput::cancelled(
        request.id.clone(),
    )));
    Ok(())
}

fn collect_batch_outputs(
    outputs: Vec<Option<ModelSessionResult>>,
) -> Result<Vec<ModelSessionResult>> {
    outputs
        .into_iter()
        .map(|output| {
            output.ok_or_else(|| {
                Error::InferenceError(
                    "continuous Cohere Transcribe 2 row produced no result".into(),
                )
            })
        })
        .collect()
}
