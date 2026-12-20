//! Sequence ASR execution adapters: Granite Speech 4.1 and 5.0, VibeVoice
//! and Whisper.

use super::*;

#[derive(Debug)]
pub(super) struct GraniteSpeechAsrExecutionSeal {
    pub(super) preparation:
        crate::models::architectures::granite_speech::asr::GraniteSpeechAsrPreparationStageSeal,
    pub(super) preparation_max_batch_work_units: u64,
    pub(super) preparation_max_batch_materialized_tensor_elements: u64,
    pub(super) preparation_max_batch_workspace_bytes: u64,
    pub(super) decode_workspace_per_row_bytes: u64,
}

#[derive(Debug)]
pub(super) struct GraniteSpeechAsrExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    /// The encoder preparation's width: the engine rows.
    pub(super) max_batch_size: usize,
    /// The continuous decode's width, at least `max_batch_size`.
    pub(super) decode_batch_size: usize,
    /// Whether the capability offers its retained sequence graph. Request
    /// preparation routes ASR there only for a model with resumable prefill,
    /// so without it every requirement resolves to the atomic graph and the
    /// load authors, fits and holds no retained decoder state (GRN-8).
    pub(super) retained_route: bool,
    pub(super) seal: OnceLock<GraniteSpeechAsrExecutionSeal>,
}

impl GraniteSpeechAsrExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
        max_batch_size: usize,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            max_batch_size: max_batch_size.max(1),
            decode_batch_size: max_batch_size.max(1),
            retained_route:
                crate::models::architectures::granite_speech::asr::granite_speech_retained_decode_enabled(),
            seal: OnceLock::new(),
        }
    }

    /// Decode up to `rows` rows per step; the encoder preparation keeps the
    /// width the adapter was built with.
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }

    pub(super) fn install_preparation_seal(&self, seal: GraniteSpeechAsrExecutionSeal) -> Result<()> {
        if let Some(existing) = self.seal.get() {
            return if existing.preparation == seal.preparation
                && existing.preparation_max_batch_work_units
                    == seal.preparation_max_batch_work_units
                && existing.preparation_max_batch_materialized_tensor_elements
                    == seal.preparation_max_batch_materialized_tensor_elements
                && existing.preparation_max_batch_workspace_bytes
                    == seal.preparation_max_batch_workspace_bytes
                && existing.decode_workspace_per_row_bytes == seal.decode_workspace_per_row_bytes
            {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Granite Speech ASR preparation was resealed with different geometry".into(),
                ))
            };
        }
        self.seal.set(seal).map_err(|_| {
            Error::ModelLoadError("Granite Speech ASR preparation seal raced publication".into())
        })
    }
}

impl LoadedExecutionAdapter for GraniteSpeechAsrExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        GRANITE_SPEECH_ASR_ADAPTER_ABI
    }

    fn seal_granite_speech_asr_preparation(
        &self,
        model: &crate::models::architectures::granite_speech::asr::GraniteSpeechAsrModel,
    ) -> Result<()> {
        let preparation = model.scalar_preparation_stage_seal(self.backend_kind)?;
        let width = u64::try_from(self.max_batch_size)
            .map_err(|_| Error::Overloaded("Granite Speech batch width exceeds u64".into()))?;
        self.install_preparation_seal(GraniteSpeechAsrExecutionSeal {
            preparation_max_batch_work_units: preparation
                .max_work_units
                .checked_mul(width)
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech batch work ceiling overflow".into())
                })?,
            preparation_max_batch_materialized_tensor_elements: preparation
                .max_materialized_tensor_elements_per_row
                .checked_mul(width)
                .ok_or_else(|| {
                    Error::Overloaded(
                        "Granite Speech batch materialization ceiling overflow".into(),
                    )
                })?,
            preparation_max_batch_workspace_bytes: preparation
                .max_workspace_bytes
                .checked_mul(width)
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech batch workspace ceiling overflow".into())
                })?,
            preparation,
            decode_workspace_per_row_bytes: model.continuous_decode_workspace_per_row_bytes()?,
        })
    }

    #[cfg(test)]
    fn install_test_preparation_seal(
        &self,
        backend: BackendKind,
        max_batch_size: usize,
    ) -> Result<()> {
        if max_batch_size.max(1) != self.max_batch_size {
            return Err(Error::ModelLoadError(
                "test Granite Speech preparation width does not match its adapter".into(),
            ));
        }
        let width = u64::try_from(self.max_batch_size)
            .map_err(|_| Error::Overloaded("test Granite Speech batch width exceeds u64".into()))?;
        self.install_preparation_seal(GraniteSpeechAsrExecutionSeal {
            preparation:
                crate::models::architectures::granite_speech::asr::GraniteSpeechAsrPreparationStageSeal {
                backend,
                dtype: "f32".into(),
                max_work_units: 10_000,
                max_materialized_tensor_elements_per_row: 2_000_000,
                max_workspace_bytes: 1024 * 1024 * 1024,
            },
            preparation_max_batch_work_units: 10_000_u64
                .checked_mul(width)
                .ok_or_else(|| {
                    Error::Overloaded("test Granite Speech work ceiling overflow".into())
                })?,
            preparation_max_batch_materialized_tensor_elements: 2_000_000_u64
                .checked_mul(width)
                .ok_or_else(|| {
                    Error::Overloaded("test Granite Speech materialization ceiling overflow".into())
                })?,
            preparation_max_batch_workspace_bytes: (1024_u64 * 1024 * 1024)
                .checked_mul(width)
                .ok_or_else(|| {
                    Error::Overloaded("test Granite Speech workspace ceiling overflow".into())
                })?,
            decode_workspace_per_row_bytes: 8_192,
        })
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let metadata = self.metadata();
        if streaming.model_native {
            return Err(Error::InvalidInput(format!(
                "Model {} has no model-native streaming ASR contract",
                metadata.model_variant
            )));
        }
        // Without its retained route the atomic graph is the capability's
        // only graph, so every requirement re-seals it (identical identities).
        if streaming.asr_long_form || !self.retained_route {
            let mut profile = scalar_execution_profile(metadata, self.backend_kind);
            profile.mode = ExecutionMode::Atomic;
            profile.prefill = PrefillMode::None;
            profile.incremental_decode = false;
            profile.prefill_batch = NativeBatchMode::None;
            profile.decode_batch = NativeBatchMode::None;
            profile.cache_mode = CacheMode::None;
            profile.cache_namespace = None;
            profile.kv_dtype = "none".into();
            profile.cancellation = CancellationGranularity::OperationBoundary;
            profile.concurrency = ConcurrencyClass::Exclusive;
            profile.recompute_safe = false;
            profile.cache_release_safe = false;
            profile.prefix_reuse_safe = false;
            profile.max_batch_size = 1;
            profile.resolved_from_loaded_model = true;
            let mut stage = StageDescriptor::from_execution_profile(
                StageId::new(0),
                "asr.granite.long_form.atomic",
                &profile,
                NativeBatchMode::None,
            );
            stage.selector = StageWorkSelector::Atomic;
            stage.shape_policy = StageShapePolicy::Exact;
            stage.output_visibility = output_visibility_for(
                streaming.transport_output,
                profile.mode,
                NativeBatchMode::None,
            );
            dispatch_long_form_asr_by_chunk(&mut stage, &metadata, "asr.granite.long_form.chunked");
            stage.validate()?;
            return Ok(LoadedExecutionContract {
                execution_group_id: self.execution_group_id,
                model_instance_id: self.model_instance_id,
                adapter_instance_id: self.adapter_instance_id(),
                adapter_abi_revision: self.adapter_abi_revision(),
                metadata,
                execution_profile: profile,
                stages: Arc::from([stage]),
            });
        }

        let seal = self.seal.get().ok_or_else(|| {
            Error::ModelLoadError(
                "Granite Speech ASR normal execution graph is unavailable before preparation is sealed"
                    .into(),
            )
        })?;
        let width = u64::try_from(self.max_batch_size)
            .map_err(|_| Error::Overloaded("Granite Speech batch width exceeds u64".into()))?;
        let valid_batch_ceilings = seal
            .preparation
            .max_work_units
            .checked_mul(width)
            .is_some_and(|value| value == seal.preparation_max_batch_work_units)
            && seal
                .preparation
                .max_materialized_tensor_elements_per_row
                .checked_mul(width)
                .is_some_and(|value| {
                    value == seal.preparation_max_batch_materialized_tensor_elements
                })
            && seal
                .preparation
                .max_workspace_bytes
                .checked_mul(width)
                .is_some_and(|value| value == seal.preparation_max_batch_workspace_bytes);
        if seal.preparation.backend != self.backend_kind
            || seal.preparation.dtype.is_empty()
            || seal.decode_workspace_per_row_bytes == 0
            || seal.preparation.max_materialized_tensor_elements_per_row == 0
            || seal.preparation_max_batch_work_units == 0
            || seal.preparation_max_batch_materialized_tensor_elements == 0
            || seal.preparation_max_batch_workspace_bytes == 0
            || !valid_batch_ceilings
        {
            return Err(Error::ModelLoadError(
                "Granite Speech ASR preparation seal does not match its loaded adapter identity"
                    .into(),
            ));
        }

        let mut profile = scalar_execution_profile(metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::None;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:{}:state-v2",
            metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.prefix_reuse_safe = false;
        // The encoder batches at the engine rows and the decode at its own
        // width; the prompt prefill stays scalar.
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        let native_preparation = self.max_batch_size > 1;
        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "asr.encoder.granite_speech",
            &profile,
            if native_preparation {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.membership_safe_point = MembershipSafePoint::OperationBoundary;
        if native_preparation {
            preparation.max_batch_size = self.max_batch_size;
            preparation.max_work_units = seal.preparation_max_batch_work_units;
            preparation.max_workspace_bytes = seal.preparation_max_batch_workspace_bytes;
        } else {
            preparation.max_batch_size = 1;
            preparation.max_work_units = seal.preparation.max_work_units;
            preparation.max_workspace_bytes = seal.preparation.max_workspace_bytes;
            preparation.concurrency = ConcurrencyClass::Exclusive;
            preparation.shape_policy = StageShapePolicy::Exact;
        }
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "asr.granite.prefill.scalar",
            &profile,
            NativeBatchMode::None,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.max_batch_size = 1;
        prefill.concurrency = ConcurrencyClass::Exclusive;
        prefill.shape_policy = StageShapePolicy::Exact;

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "asr.granite.decode.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.max_work_units = u64::try_from(decode.max_batch_size).map_err(|_| {
            Error::Overloaded("Granite Speech ASR batch width exceeds work accounting".into())
        })?;
        let decode_workspace_per_row =
            continuous_asr_workspace_per_row_bytes(seal.decode_workspace_per_row_bytes)?;
        decode.workspace_per_row_bytes = decode_workspace_per_row;
        decode.max_workspace_bytes = decode_workspace_per_row
            .checked_mul(u64::try_from(self.decode_batch_size).map_err(|_| {
                Error::Overloaded("Granite Speech ASR batch width exceeds u64".into())
            })?)
            .ok_or_else(|| {
                Error::Overloaded("Granite Speech ASR decode workspace overflow".into())
            })?;
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}

#[derive(Debug)]
pub(super) struct GraniteSpeech5AsrExecutionSeal {
    pub(super) preparation:
        crate::models::architectures::granite_speech5::asr::GraniteSpeech5AsrPreparationStageSeal,
    pub(super) decode_workspace_per_row_bytes: u64,
}

/// Granite Speech 5.0's ASR graphs: a retained sequence graph (encoder
/// preparation, scalar exact prefill, continuous decode) for single-segment
/// requests, and the chunked atomic graph for long audio. With the retained
/// route off (`IZWI_GRANITE_SPEECH5_RETAINED_DECODE`) the atomic graph is
/// the only graph and the load fits no retained state (GRN-8).
#[derive(Debug)]
pub(super) struct GraniteSpeech5AsrExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    /// The encoder preparation's width: the engine rows.
    pub(super) max_batch_size: usize,
    /// The continuous decode's width, at least `max_batch_size`.
    pub(super) decode_batch_size: usize,
    pub(super) retained_route: bool,
    pub(super) seal: OnceLock<GraniteSpeech5AsrExecutionSeal>,
}

impl GraniteSpeech5AsrExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
        max_batch_size: usize,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            max_batch_size: max_batch_size.max(1),
            decode_batch_size: max_batch_size.max(1),
            retained_route:
                crate::models::architectures::granite_speech5::asr::granite_speech5_retained_decode_enabled(),
            seal: OnceLock::new(),
        }
    }

    /// Decode up to `rows` rows per step; the encoder preparation keeps the
    /// width the adapter was built with.
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }

    pub(super) fn install_preparation_seal(
        &self,
        seal: GraniteSpeech5AsrExecutionSeal,
    ) -> Result<()> {
        if let Some(existing) = self.seal.get() {
            return if existing.preparation == seal.preparation
                && existing.decode_workspace_per_row_bytes == seal.decode_workspace_per_row_bytes
            {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Granite Speech 5.0 ASR preparation was resealed with different geometry"
                        .into(),
                ))
            };
        }
        self.seal.set(seal).map_err(|_| {
            Error::ModelLoadError(
                "Granite Speech 5.0 ASR preparation seal raced publication".into(),
            )
        })
    }

    /// The chunked atomic graph: every long file, and every request with the
    /// retained route off.
    fn atomic_contract(
        &self,
        metadata: AdapterMetadata,
        streaming: StreamingRequirements,
    ) -> Result<LoadedExecutionContract> {
        let mut profile = scalar_execution_profile(metadata, self.backend_kind);
        profile.mode = ExecutionMode::Atomic;
        profile.prefill = PrefillMode::None;
        profile.incremental_decode = false;
        profile.prefill_batch = NativeBatchMode::None;
        profile.decode_batch = NativeBatchMode::None;
        profile.cache_mode = CacheMode::None;
        profile.cache_namespace = None;
        profile.kv_dtype = "none".into();
        profile.cancellation = CancellationGranularity::OperationBoundary;
        profile.concurrency = ConcurrencyClass::Exclusive;
        profile.recompute_safe = false;
        profile.cache_release_safe = false;
        profile.prefix_reuse_safe = false;
        profile.max_batch_size = 1;
        profile.resolved_from_loaded_model = true;
        let mut stage = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "asr.granite_speech5.long_form.atomic",
            &profile,
            NativeBatchMode::None,
        );
        stage.selector = StageWorkSelector::Atomic;
        stage.shape_policy = StageShapePolicy::Exact;
        stage.output_visibility = output_visibility_for(
            streaming.transport_output,
            profile.mode,
            NativeBatchMode::None,
        );
        dispatch_long_form_asr_by_chunk(
            &mut stage,
            &metadata,
            "asr.granite_speech5.long_form.chunked",
        );
        stage.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile: profile,
            stages: Arc::from([stage]),
        })
    }
}

impl LoadedExecutionAdapter for GraniteSpeech5AsrExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        GRANITE_SPEECH5_ASR_ADAPTER_ABI
    }

    fn seal_granite_speech5_asr_preparation(
        &self,
        model: &crate::models::architectures::granite_speech5::asr::GraniteSpeech5AsrModel,
    ) -> Result<()> {
        self.install_preparation_seal(GraniteSpeech5AsrExecutionSeal {
            preparation: model.scalar_preparation_stage_seal(self.backend_kind)?,
            decode_workspace_per_row_bytes: model.continuous_decode_workspace_per_row_bytes()?,
        })
    }

    #[cfg(test)]
    fn install_test_preparation_seal(
        &self,
        backend: BackendKind,
        _max_batch_size: usize,
    ) -> Result<()> {
        self.install_preparation_seal(GraniteSpeech5AsrExecutionSeal {
            preparation:
                crate::models::architectures::granite_speech5::asr::GraniteSpeech5AsrPreparationStageSeal {
                    backend,
                    dtype: "f32".into(),
                    max_work_units: 10_000,
                    max_materialized_tensor_elements_per_row: 2_000_000,
                    max_workspace_bytes: 1024 * 1024 * 1024,
                },
            decode_workspace_per_row_bytes: 8_192,
        })
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let metadata = self.metadata();
        // Both graphs stream text as they decode: the atomic graph per
        // token, the retained graph per committed quantum.
        if streaming.model_native && metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no streaming ASR contract",
                metadata.model_variant
            )));
        }
        // Without its retained route the atomic graph is the capability's
        // only graph, so every requirement re-seals it (identical identities).
        if streaming.asr_long_form || !self.retained_route {
            return self.atomic_contract(metadata, streaming);
        }
        let seal = self.seal.get().ok_or_else(|| {
            Error::ModelLoadError(
                "Granite Speech 5.0 ASR retained graph is unavailable before preparation is sealed"
                    .into(),
            )
        })?;
        if seal.preparation.backend != self.backend_kind
            || seal.preparation.dtype.is_empty()
            || seal.decode_workspace_per_row_bytes == 0
            || seal.preparation.max_work_units == 0
            || seal.preparation.max_materialized_tensor_elements_per_row == 0
            || seal.preparation.max_workspace_bytes == 0
        {
            return Err(Error::ModelLoadError(
                "Granite Speech 5.0 ASR preparation seal does not match its loaded adapter identity"
                    .into(),
            ));
        }
        let mut profile = scalar_execution_profile(metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::None;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:{}:state-v2",
            metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.prefix_reuse_safe = false;
        // The encoder batches at the engine rows and the decode at its own
        // width; the prompt prefill stays scalar.
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        // Concurrent requests' audio encodes as one padded batch at the
        // engine rows, each row priced at the batch's padded geometry.
        let native_preparation = self.max_batch_size > 1;
        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "asr.encoder.granite_speech5",
            &profile,
            if native_preparation {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.membership_safe_point = MembershipSafePoint::OperationBoundary;
        if native_preparation {
            let width = u64::try_from(self.max_batch_size).map_err(|_| {
                Error::Overloaded("Granite Speech 5.0 batch width exceeds u64".into())
            })?;
            let ceiling = |value: u64, what: &str| {
                value.checked_mul(width).ok_or_else(|| {
                    Error::Overloaded(format!("Granite Speech 5.0 batch {what} ceiling overflow"))
                })
            };
            preparation.max_batch_size = self.max_batch_size;
            preparation.max_work_units = ceiling(seal.preparation.max_work_units, "work")?;
            preparation.max_workspace_bytes =
                ceiling(seal.preparation.max_workspace_bytes, "workspace")?;
        } else {
            preparation.max_batch_size = 1;
            preparation.max_work_units = seal.preparation.max_work_units;
            preparation.max_workspace_bytes = seal.preparation.max_workspace_bytes;
            preparation.concurrency = ConcurrencyClass::Exclusive;
            preparation.shape_policy = StageShapePolicy::Exact;
        }
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "asr.granite_speech5.prefill.scalar",
            &profile,
            NativeBatchMode::None,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.max_batch_size = 1;
        prefill.concurrency = ConcurrencyClass::Exclusive;
        prefill.shape_policy = StageShapePolicy::Exact;

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "asr.granite_speech5.decode.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.max_work_units = u64::try_from(decode.max_batch_size).map_err(|_| {
            Error::Overloaded("Granite Speech 5.0 ASR batch width exceeds work accounting".into())
        })?;
        let decode_workspace_per_row =
            continuous_asr_workspace_per_row_bytes(seal.decode_workspace_per_row_bytes)?;
        decode.workspace_per_row_bytes = decode_workspace_per_row;
        decode.max_workspace_bytes = decode_workspace_per_row
            .checked_mul(u64::try_from(self.decode_batch_size).map_err(|_| {
                Error::Overloaded("Granite Speech 5.0 ASR batch width exceeds u64".into())
            })?)
            .ok_or_else(|| {
                Error::Overloaded("Granite Speech 5.0 ASR decode workspace overflow".into())
            })?;
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}

#[derive(Debug)]
pub(super) struct RumbleAsrExecutionSeal {
    pub(super) preparation:
        crate::models::architectures::rumble::RumbleAsrPreparationStageSeal,
    pub(super) decode_workspace_per_row_bytes: u64,
}

/// Rumble's ASR graphs: a retained sequence graph (encoder preparation
/// batched at the engine rows, scalar exact prefill, continuous decode) for
/// audio of up to
/// 30 s, and the chunked atomic graph for longer audio. With the retained
/// route off (`IZWI_RUMBLE_RETAINED_DECODE`, the default on CPU and Metal)
/// the atomic graph is the only graph and the load fits no retained state.
#[derive(Debug)]
pub(super) struct RumbleAsrExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    /// The engine rows.
    pub(super) max_batch_size: usize,
    /// The continuous decode's width, at least `max_batch_size`.
    pub(super) decode_batch_size: usize,
    /// The encoder preparation's width: on CUDA the decode width up to
    /// [`RUMBLE_CUDA_ENCODER_MAX_WIDTH`] (a wide tower pass costs little
    /// more than a narrow one there), elsewhere the engine rows.
    pub(super) encoder_batch_size: usize,
    pub(super) retained_route: bool,
    pub(super) seal: OnceLock<RumbleAsrExecutionSeal>,
}

/// The widest Rumble encoder pass on CUDA.
pub(super) const RUMBLE_CUDA_ENCODER_MAX_WIDTH: usize = 32;

impl RumbleAsrExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
        max_batch_size: usize,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            max_batch_size: max_batch_size.max(1),
            decode_batch_size: max_batch_size.max(1),
            encoder_batch_size: max_batch_size.max(1),
            retained_route: crate::models::architectures::rumble::rumble_retained_decode_enabled(
                backend_kind,
            ),
            seal: OnceLock::new(),
        }
    }

    /// Decode up to `rows` rows per step. On CUDA the encoder preparation
    /// widens with it, up to [`RUMBLE_CUDA_ENCODER_MAX_WIDTH`]; elsewhere it
    /// keeps the width the adapter was built with.
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self.encoder_batch_size = if self.backend_kind == BackendKind::Cuda {
            rows.min(RUMBLE_CUDA_ENCODER_MAX_WIDTH).max(self.max_batch_size)
        } else {
            self.max_batch_size
        };
        self
    }

    /// Whether the retained graph prefills rows together: on CUDA, once an
    /// encoder pass can hand over more than one row.
    fn static_prefill(&self) -> bool {
        self.backend_kind == BackendKind::Cuda && self.encoder_batch_size > 1
    }

    pub(super) fn install_preparation_seal(
        &self,
        seal: RumbleAsrExecutionSeal,
    ) -> Result<()> {
        if let Some(existing) = self.seal.get() {
            return if existing.preparation == seal.preparation
                && existing.decode_workspace_per_row_bytes == seal.decode_workspace_per_row_bytes
            {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Rumble ASR preparation was resealed with different geometry"
                        .into(),
                ))
            };
        }
        self.seal.set(seal).map_err(|_| {
            Error::ModelLoadError(
                "Rumble ASR preparation seal raced publication".into(),
            )
        })
    }

    /// The chunked atomic graph: every long file, and every request with the
    /// retained route off.
    fn atomic_contract(
        &self,
        metadata: AdapterMetadata,
        streaming: StreamingRequirements,
    ) -> Result<LoadedExecutionContract> {
        let mut profile = scalar_execution_profile(metadata, self.backend_kind);
        profile.mode = ExecutionMode::Atomic;
        profile.prefill = PrefillMode::None;
        profile.incremental_decode = false;
        profile.prefill_batch = NativeBatchMode::None;
        profile.decode_batch = NativeBatchMode::None;
        profile.cache_mode = CacheMode::None;
        profile.cache_namespace = None;
        profile.kv_dtype = "none".into();
        profile.cancellation = CancellationGranularity::OperationBoundary;
        profile.concurrency = ConcurrencyClass::Exclusive;
        profile.recompute_safe = false;
        profile.cache_release_safe = false;
        profile.prefix_reuse_safe = false;
        profile.max_batch_size = 1;
        profile.resolved_from_loaded_model = true;
        let mut stage = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "asr.rumble.long_form.atomic",
            &profile,
            NativeBatchMode::None,
        );
        stage.selector = StageWorkSelector::Atomic;
        stage.shape_policy = StageShapePolicy::Exact;
        stage.output_visibility = output_visibility_for(
            streaming.transport_output,
            profile.mode,
            NativeBatchMode::None,
        );
        dispatch_long_form_asr_by_chunk(
            &mut stage,
            &metadata,
            "asr.rumble.long_form.chunked",
        );
        stage.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile: profile,
            stages: Arc::from([stage]),
        })
    }
}

impl LoadedExecutionAdapter for RumbleAsrExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        RUMBLE_ASR_ADAPTER_ABI
    }

    fn seal_rumble_asr_preparation(
        &self,
        model: &crate::models::architectures::rumble::RumbleAsrModel,
    ) -> Result<()> {
        self.install_preparation_seal(RumbleAsrExecutionSeal {
            preparation: model.scalar_preparation_stage_seal(self.backend_kind)?,
            decode_workspace_per_row_bytes: model.continuous_decode_workspace_per_row_bytes()?,
        })
    }

    #[cfg(test)]
    fn install_test_preparation_seal(
        &self,
        backend: BackendKind,
        _max_batch_size: usize,
    ) -> Result<()> {
        self.install_preparation_seal(RumbleAsrExecutionSeal {
            preparation:
                crate::models::architectures::rumble::RumbleAsrPreparationStageSeal {
                    backend,
                    dtype: "f32".into(),
                    max_work_units: 10_000,
                    max_materialized_tensor_elements_per_row: 2_000_000,
                    max_workspace_bytes: 1024 * 1024 * 1024,
                    workspace_base_bytes: 0,
                },
            decode_workspace_per_row_bytes: 8_192,
        })
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let metadata = self.metadata();
        // Both graphs stream text as they decode: the atomic graph per
        // token, the retained graph per committed quantum.
        if streaming.model_native && metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no streaming ASR contract",
                metadata.model_variant
            )));
        }
        // Without its retained route the atomic graph is the capability's
        // only graph, so every requirement re-seals it (identical identities).
        if streaming.asr_long_form || !self.retained_route {
            return self.atomic_contract(metadata, streaming);
        }
        let seal = self.seal.get().ok_or_else(|| {
            Error::ModelLoadError(
                "Rumble ASR retained graph is unavailable before preparation is sealed"
                    .into(),
            )
        })?;
        if seal.preparation.backend != self.backend_kind
            || seal.preparation.dtype.is_empty()
            || seal.decode_workspace_per_row_bytes == 0
            || seal.preparation.max_work_units == 0
            || seal.preparation.max_materialized_tensor_elements_per_row == 0
            || seal.preparation.max_workspace_bytes == 0
        {
            return Err(Error::ModelLoadError(
                "Rumble ASR preparation seal does not match its loaded adapter identity"
                    .into(),
            ));
        }
        let mut profile = scalar_execution_profile(metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = if self.static_prefill() {
            NativeBatchMode::Static
        } else {
            NativeBatchMode::None
        };
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:{}:state-v2",
            metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.prefix_reuse_safe = false;
        // The decode batches at its own width; the encoder preparation and
        // (on CUDA) the prompt prefill at the encoder's.
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        // Concurrent requests' audio encodes in one tower pass at the
        // encoder width. The tower packs every row's conv chunks and attends
        // inside each row's own windows, so rows of any length share a pass
        // with no padding: a ragged batch, each row priced at its own
        // geometry beside the pass's base.
        let native_preparation = self.encoder_batch_size > 1;
        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "asr.encoder.rumble",
            &profile,
            if native_preparation {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.membership_safe_point = MembershipSafePoint::OperationBoundary;
        let base_workspace = seal.preparation.workspace_base_bytes;
        let with_base = |rows: u64| {
            rows.checked_add(base_workspace)
                .ok_or_else(|| Error::Overloaded("Rumble ASR workspace ceiling overflow".into()))
        };
        preparation.workspace_base_bytes = base_workspace;
        if native_preparation {
            let width = u64::try_from(self.encoder_batch_size)
                .map_err(|_| Error::Overloaded("Rumble ASR batch width exceeds u64".into()))?;
            let ceiling = |value: u64, what: &str| {
                value.checked_mul(width).ok_or_else(|| {
                    Error::Overloaded(format!("Rumble ASR batch {what} ceiling overflow"))
                })
            };
            preparation.max_batch_size = self.encoder_batch_size;
            preparation.max_work_units = ceiling(seal.preparation.max_work_units, "work")?;
            preparation.max_workspace_bytes =
                with_base(ceiling(seal.preparation.max_workspace_bytes, "workspace")?)?;
            preparation.shape_policy = StageShapePolicy::Ragged;
            preparation.max_padding_basis_points = 0;
        } else {
            preparation.max_batch_size = 1;
            preparation.max_work_units = seal.preparation.max_work_units;
            preparation.max_workspace_bytes = with_base(seal.preparation.max_workspace_bytes)?;
            preparation.concurrency = ConcurrencyClass::Exclusive;
            preparation.shape_policy = StageShapePolicy::Exact;
        }
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;

        // On CUDA the rows a step prefills run as one mixed trunk step, as
        // wide as an encoder pass hands over; elsewhere prefill stays scalar.
        let prefill = if self.static_prefill() {
            let mut prefill = StageDescriptor::from_execution_profile(
                StageId::new(1),
                crate::models::architectures::rumble::RUMBLE_STATIC_PREFILL_STAGE,
                &profile,
                NativeBatchMode::Static,
            );
            prefill.selector = StageWorkSelector::SequencePrefill;
            prefill.max_batch_size = self.encoder_batch_size;
            prefill.concurrency = ConcurrencyClass::Batchable;
            prefill.shape_policy = StageShapePolicy::Ragged;
            prefill.max_padding_basis_points = 0;
            prefill
        } else {
            let mut prefill = StageDescriptor::from_execution_profile(
                StageId::new(1),
                "asr.rumble.prefill.scalar",
                &profile,
                NativeBatchMode::None,
            );
            prefill.selector = StageWorkSelector::SequencePrefill;
            prefill.max_batch_size = 1;
            prefill.concurrency = ConcurrencyClass::Exclusive;
            prefill.shape_policy = StageShapePolicy::Exact;
            prefill
        };

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "asr.rumble.decode.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.max_work_units = u64::try_from(decode.max_batch_size).map_err(|_| {
            Error::Overloaded("Rumble ASR batch width exceeds work accounting".into())
        })?;
        let decode_workspace_per_row =
            continuous_asr_workspace_per_row_bytes(seal.decode_workspace_per_row_bytes)?;
        decode.workspace_per_row_bytes = decode_workspace_per_row;
        decode.max_workspace_bytes = decode_workspace_per_row
            .checked_mul(u64::try_from(self.decode_batch_size).map_err(|_| {
                Error::Overloaded("Rumble ASR batch width exceeds u64".into())
            })?)
            .ok_or_else(|| {
                Error::Overloaded("Rumble ASR decode workspace overflow".into())
            })?;
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}

#[derive(Debug)]
pub(super) struct VibeVoiceAsrExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    /// The native prefill's width: the engine rows.
    pub(super) max_batch_size: usize,
    /// The continuous decode's width, at least `max_batch_size`.
    pub(super) decode_batch_size: usize,
    pub(super) seal: OnceLock<VibeVoiceAsrExecutionSeal>,
}

impl VibeVoiceAsrExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
        max_batch_size: usize,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            max_batch_size: max_batch_size.max(1),
            decode_batch_size: max_batch_size.max(1),
            seal: OnceLock::new(),
        }
    }

    /// Decode up to `rows` rows per step; the prefill keeps the width the
    /// adapter was built with.
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }
}

impl LoadedExecutionAdapter for VibeVoiceAsrExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        VIBEVOICE_ASR_ADAPTER_ABI
    }

    fn seal_vibevoice_asr_preparation(
        &self,
        model: &crate::models::architectures::vibevoice::asr::VibeVoiceAsrModel,
    ) -> Result<()> {
        let preparation = model.scalar_preparation_stage_seal(self.backend_kind)?;
        let width = u64::try_from(self.max_batch_size)
            .map_err(|_| Error::Overloaded("VibeVoice ASR batch width exceeds u64".into()))?;
        let seal = VibeVoiceAsrExecutionSeal {
            prefill_max_batch_work_units: preparation
                .max_work_units
                .checked_mul(width)
                .ok_or_else(|| {
                    Error::Overloaded("VibeVoice ASR prefill work ceiling overflow".into())
                })?,
            prefill_max_batch_workspace_bytes: preparation
                .max_workspace_bytes
                .checked_mul(width)
                .ok_or_else(|| {
                Error::Overloaded("VibeVoice ASR prefill workspace ceiling overflow".into())
            })?,
            preparation,
            decode_workspace_per_row_bytes: model.continuous_decode_workspace_per_row_bytes()?,
            legacy_workspace_bytes: model.legacy_invocation_workspace_bytes()?,
        };
        if let Some(existing) = self.seal.get() {
            return if existing == &seal {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "VibeVoice ASR execution was resealed with different geometry".into(),
                ))
            };
        }
        self.seal.set(seal).map_err(|_| {
            Error::ModelLoadError("VibeVoice ASR execution seal raced publication".into())
        })
    }

    #[cfg(test)]
    fn install_test_preparation_seal(
        &self,
        backend: BackendKind,
        max_batch_size: usize,
    ) -> Result<()> {
        let width = u64::try_from(max_batch_size)
            .map_err(|_| Error::Overloaded("VibeVoice ASR test batch width exceeds u64".into()))?;
        self.seal
            .set(VibeVoiceAsrExecutionSeal {
                preparation:
                    crate::models::architectures::vibevoice::asr::VibeVoiceAsrPreparationStageSeal {
                        backend,
                        dtype: "f32".into(),
                        max_work_units: 1_500,
                        max_workspace_bytes: 64 * 1024 * 1024,
                    },
                prefill_max_batch_work_units: 1_500_u64.checked_mul(width).ok_or_else(|| {
                    Error::Overloaded("VibeVoice ASR test prefill work ceiling overflow".into())
                })?,
                prefill_max_batch_workspace_bytes: (64_u64 * 1024 * 1024)
                    .checked_mul(width)
                    .ok_or_else(|| {
                        Error::Overloaded(
                            "VibeVoice ASR test prefill workspace ceiling overflow".into(),
                        )
                    })?,
                decode_workspace_per_row_bytes: 8_192,
                legacy_workspace_bytes: 96 * 1024 * 1024,
            })
            .map_err(|_| Error::ModelLoadError("test VibeVoice seal was already installed".into()))
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        use crate::models::architectures::vibevoice::{
            VIBEVOICE_ASR_DECODE_STAGE, VIBEVOICE_ASR_LEGACY_STAGE, VIBEVOICE_ASR_PREFILL_STAGE,
            VIBEVOICE_ASR_PREPARATION_STAGE, VIBEVOICE_ASR_TOKENIZER_GROUP,
        };

        let metadata = self.metadata();
        if streaming.model_native {
            return Err(Error::InvalidInput(format!(
                "Model {} has no model-native streaming ASR contract",
                metadata.model_variant
            )));
        }
        if streaming.asr_long_form {
            let mut profile = scalar_execution_profile(metadata, self.backend_kind);
            profile.mode = ExecutionMode::Atomic;
            profile.prefill = PrefillMode::None;
            profile.incremental_decode = false;
            profile.prefill_batch = NativeBatchMode::None;
            profile.decode_batch = NativeBatchMode::None;
            profile.cache_mode = CacheMode::None;
            profile.cache_namespace = None;
            profile.kv_dtype = "none".into();
            profile.cancellation = CancellationGranularity::OperationBoundary;
            profile.concurrency = ConcurrencyClass::Exclusive;
            profile.recompute_safe = false;
            profile.cache_release_safe = false;
            profile.prefix_reuse_safe = false;
            profile.max_batch_size = 1;
            profile.resolved_from_loaded_model = true;
            let mut stage = StageDescriptor::from_execution_profile(
                StageId::new(0),
                VIBEVOICE_ASR_LEGACY_STAGE,
                &profile,
                NativeBatchMode::None,
            );
            stage.selector = StageWorkSelector::Atomic;
            stage.shape_policy = StageShapePolicy::Exact;
            stage.output_visibility = output_visibility_for(
                streaming.transport_output,
                profile.mode,
                NativeBatchMode::None,
            );
            // One exclusive pass over the whole file reserves its sealed
            // workspace when it dispatches, so a file the device cannot hold
            // waits or is refused instead of failing mid-pass. Only the
            // weight-free route probe reads this graph before a load seals it.
            if let Some(seal) = self.seal.get() {
                stage.workspace_per_row_bytes = seal.legacy_workspace_bytes;
                stage.max_workspace_bytes = seal.legacy_workspace_bytes;
            }
            stage.validate()?;
            return Ok(LoadedExecutionContract {
                execution_group_id: self.execution_group_id,
                model_instance_id: self.model_instance_id,
                adapter_instance_id: self.adapter_instance_id(),
                adapter_abi_revision: self.adapter_abi_revision(),
                metadata,
                execution_profile: profile,
                stages: Arc::from([stage]),
            });
        }

        let seal = self.seal.get().ok_or_else(|| {
            Error::ModelLoadError(
                "VibeVoice ASR normal graph is unavailable before model geometry is sealed".into(),
            )
        })?;
        if seal.preparation.backend != self.backend_kind
            || seal.preparation.dtype.is_empty()
            || seal.preparation.max_work_units == 0
            || seal.preparation.max_workspace_bytes == 0
            || seal.prefill_max_batch_work_units == 0
            || seal.prefill_max_batch_workspace_bytes == 0
            || seal.decode_workspace_per_row_bytes == 0
            || seal.legacy_workspace_bytes == 0
        {
            return Err(Error::ModelLoadError(
                "VibeVoice ASR execution seal does not match its loaded adapter".into(),
            ));
        }
        let decode_workspace_per_row =
            continuous_asr_workspace_per_row_bytes(seal.decode_workspace_per_row_bytes)?;
        let decode_workspace = decode_workspace_per_row
            .checked_mul(
                u64::try_from(self.decode_batch_size).map_err(|_| {
                    Error::Overloaded("VibeVoice ASR batch width exceeds u64".into())
                })?,
            )
            .ok_or_else(|| Error::Overloaded("VibeVoice ASR decode workspace overflow".into()))?;
        let mut profile = scalar_execution_profile(metadata, self.backend_kind);
        let native_prefill = self.max_batch_size > 1;
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = if native_prefill {
            NativeBatchMode::Static
        } else {
            NativeBatchMode::None
        };
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:{}:state-v2",
            metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.prefix_reuse_safe = false;
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            VIBEVOICE_ASR_PREPARATION_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.membership_safe_point = MembershipSafePoint::OperationBoundary;
        preparation.max_batch_size = 1;
        preparation.max_work_units = seal.preparation.max_work_units;
        preparation.max_workspace_bytes = seal.preparation.max_workspace_bytes;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            VIBEVOICE_ASR_PREFILL_STAGE,
            &profile,
            profile.prefill_batch,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        if native_prefill {
            prefill.max_batch_size = self.max_batch_size;
            prefill.max_work_units = seal.prefill_max_batch_work_units;
            // The largest loaded preparation envelope is a conservative upper
            // bound for one causal tokenizer row plus its two connectors. The
            // checked width product seals the padded native batch envelope while
            // Core charges this per-row ceiling before model entry.
            prefill.workspace_per_row_bytes = seal.preparation.max_workspace_bytes;
            prefill.max_workspace_bytes = seal.prefill_max_batch_workspace_bytes;
        } else {
            prefill.max_batch_size = 1;
            prefill.max_work_units = seal.preparation.max_work_units;
            prefill.max_workspace_bytes = seal.preparation.max_workspace_bytes;
            prefill.concurrency = ConcurrencyClass::Exclusive;
            prefill.shape_policy = StageShapePolicy::Exact;
        }
        prefill.retained_state_selections = Some(vec![ClockedStateSelection::new(
            VIBEVOICE_ASR_TOKENIZER_GROUP,
            StateClock::AudioSamples,
        )?]);
        prefill.output_visibility = output_visibility_for(
            streaming.transport_output,
            profile.mode,
            profile.prefill_batch,
        );

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            VIBEVOICE_ASR_DECODE_STAGE,
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.max_work_units = u64::try_from(decode.max_batch_size).map_err(|_| {
            Error::Overloaded("VibeVoice ASR batch width exceeds work accounting".into())
        })?;
        decode.max_workspace_bytes = decode_workspace;
        decode.workspace_per_row_bytes = decode_workspace_per_row;
        decode.retained_state_selections = Some(vec![]);
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}

#[derive(Debug)]
pub(super) struct WhisperAsrExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    /// The encoder preparation's width: the engine rows.
    pub(super) max_batch_size: usize,
    /// The continuous decode's width, at least `max_batch_size`.
    pub(super) decode_batch_size: usize,
    pub(super) audio_preparation:
        OnceLock<crate::models::architectures::whisper::asr::WhisperAudioPreparationStageSeal>,
}

impl WhisperAsrExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
        max_batch_size: usize,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            max_batch_size: max_batch_size.max(1),
            decode_batch_size: max_batch_size.max(1),
            audio_preparation: OnceLock::new(),
        }
    }

    /// Decode up to `rows` rows per step; the encoder keeps the width the
    /// adapter was built with.
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }
}

impl LoadedExecutionAdapter for WhisperAsrExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        WHISPER_ASR_ADAPTER_ABI
    }

    fn seal_whisper_audio_preparation(
        &self,
        model: &crate::models::architectures::whisper::asr::WhisperTurboAsrModel,
    ) -> Result<()> {
        let seal = model.window_preparation_stage_seal(self.backend_kind, self.max_batch_size)?;
        if let Some(existing) = self.audio_preparation.get() {
            return if existing == &seal {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Whisper audio preparation was resealed with different geometry".into(),
                ))
            };
        }
        self.audio_preparation.set(seal).map_err(|_| {
            Error::ModelLoadError("Whisper audio preparation seal raced publication".into())
        })
    }

    #[cfg(test)]
    fn install_test_preparation_seal(
        &self,
        backend: BackendKind,
        max_batch_size: usize,
    ) -> Result<()> {
        self.audio_preparation
            .set(
                crate::models::architectures::whisper::asr::WhisperAudioPreparationStageSeal {
                    backend,
                    dtype: "f32".into(),
                    max_batch_size,
                    max_workspace_bytes: 64 * 1024 * 1024,
                    decode_workspace_per_row_bytes: 8_192,
                },
            )
            .map_err(|_| Error::ModelLoadError("test Whisper seal was already installed".into()))
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let metadata = self.metadata();
        if streaming.model_native {
            return Err(Error::InvalidInput(format!(
                "Model {} has no model-native streaming ASR contract",
                metadata.model_variant
            )));
        }
        if streaming.asr_long_form {
            let mut execution_profile = scalar_execution_profile(metadata, self.backend_kind);
            execution_profile.mode = ExecutionMode::Atomic;
            execution_profile.prefill = PrefillMode::None;
            execution_profile.incremental_decode = false;
            execution_profile.cache_mode = CacheMode::None;
            execution_profile.cache_namespace = None;
            execution_profile.kv_dtype = "none".to_string();
            execution_profile.concurrency = ConcurrencyClass::Exclusive;
            execution_profile.max_batch_size = 1;
            execution_profile.resolved_from_loaded_model = true;
            let mut stage = StageDescriptor::from_execution_profile(
                StageId::new(3),
                "asr.long_form.atomic",
                &execution_profile,
                NativeBatchMode::None,
            );
            stage.selector = StageWorkSelector::Atomic;
            stage.shape_policy = StageShapePolicy::Exact;
            stage.output_visibility = output_visibility_for(
                streaming.transport_output,
                execution_profile.mode,
                NativeBatchMode::None,
            );
            dispatch_long_form_asr_by_chunk(&mut stage, &metadata, "asr.long_form.chunked");
            stage.validate()?;
            return Ok(LoadedExecutionContract {
                execution_group_id: self.execution_group_id,
                model_instance_id: self.model_instance_id,
                adapter_instance_id: self.adapter_instance_id(),
                adapter_abi_revision: self.adapter_abi_revision(),
                metadata,
                execution_profile,
                stages: Arc::from([stage]),
            });
        }

        let seal = self.audio_preparation.get().ok_or_else(|| {
            Error::ModelLoadError(
                "Whisper normal execution graph is unavailable before audio preparation is sealed"
                    .into(),
            )
        })?;
        if seal.backend != self.backend_kind
            || seal.max_batch_size != self.max_batch_size
            || seal.dtype.is_empty()
            || seal.decode_workspace_per_row_bytes == 0
        {
            return Err(Error::ModelLoadError(
                "Whisper audio preparation seal does not match its loaded adapter identity".into(),
            ));
        }
        let mut execution_profile = scalar_execution_profile(metadata, self.backend_kind);
        execution_profile.mode = ExecutionMode::Sequence;
        execution_profile.prefill = PrefillMode::Incremental;
        execution_profile.incremental_decode = true;
        // Where the load declares it (CUDA) and the engine serves several
        // rows, one prefill dispatch admits every encoded request that
        // waits; otherwise the prompt prefill is a scalar stage.
        let static_prefill = self.max_batch_size > 1
            && crate::models::architectures::whisper::asr::whisper_static_prefill(
                self.backend_kind,
            );
        execution_profile.prefill_batch = if static_prefill {
            NativeBatchMode::Static
        } else {
            NativeBatchMode::None
        };
        execution_profile.decode_batch = NativeBatchMode::Continuous;
        execution_profile.cache_mode = CacheMode::ExternalPaged;
        execution_profile.cache_namespace = Some(format!(
            "{}:{}:state-v2",
            metadata.model_variant,
            self.backend_kind.as_str()
        ));
        execution_profile.kv_dtype = "state_v2_resolved".to_string();
        execution_profile.cancellation = CancellationGranularity::SequenceStep;
        execution_profile.concurrency = ConcurrencyClass::Batchable;
        execution_profile.recompute_safe = true;
        execution_profile.cache_release_safe = true;
        execution_profile.prefix_reuse_safe = false;
        // The encoder batches at the engine rows and the decode at its own
        // width.
        execution_profile.max_batch_size = self.decode_batch_size;
        execution_profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "asr.encoder.whisper",
            &execution_profile,
            NativeBatchMode::Static,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.membership_safe_point = MembershipSafePoint::OperationBoundary;
        preparation.shape_policy = StageShapePolicy::Padded;
        preparation.concurrency = ConcurrencyClass::Batchable;
        preparation.max_batch_size = seal.max_batch_size;
        preparation.max_workspace_bytes = seal.max_workspace_bytes;
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;

        // A batch of prefill rows is never padded: each row runs its own
        // prompt through the scalar handler. The scalar stage bounds neither
        // work units nor workspace, and so neither does a batch of its rows.
        let prefill = if static_prefill {
            let mut prefill = StageDescriptor::from_execution_profile(
                StageId::new(1),
                crate::models::architectures::whisper::asr::WHISPER_STATIC_PREFILL_STAGE,
                &execution_profile,
                NativeBatchMode::Static,
            );
            prefill.selector = StageWorkSelector::SequencePrefill;
            prefill.max_batch_size = self.max_batch_size;
            prefill.concurrency = ConcurrencyClass::Batchable;
            prefill.shape_policy = StageShapePolicy::Ragged;
            prefill.max_padding_basis_points = 0;
            prefill
        } else {
            let mut prefill = StageDescriptor::from_execution_profile(
                StageId::new(1),
                "asr.prefill.scalar",
                &execution_profile,
                NativeBatchMode::None,
            );
            prefill.selector = StageWorkSelector::SequencePrefill;
            prefill.max_batch_size = 1;
            prefill.concurrency = ConcurrencyClass::Exclusive;
            prefill.shape_policy = StageShapePolicy::Exact;
            prefill
        };

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "asr.decode.whisper.tensor_continuous",
            &execution_profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.max_work_units = u64::try_from(decode.max_batch_size).map_err(|_| {
            Error::Overloaded("Whisper decode width exceeds work accounting".into())
        })?;
        let decode_workspace_per_row =
            continuous_asr_workspace_per_row_bytes(seal.decode_workspace_per_row_bytes)?;
        decode.workspace_per_row_bytes = decode_workspace_per_row;
        decode.max_workspace_bytes = decode_workspace_per_row
            .checked_mul(
                u64::try_from(self.decode_batch_size)
                    .map_err(|_| Error::Overloaded("Whisper decode width exceeds u64".into()))?,
            )
            .ok_or_else(|| Error::Overloaded("Whisper decode workspace overflow".into()))?;
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;

        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}

/// Overrides the most rows one Cohere Transcribe 2 encoder pass carries on
/// CUDA ([`crate::catalog::asr_encoder_pass_rows`]).
const COHERE_TRANSCRIBE2_ENCODER_PASS_ROWS_ENV: &str = "IZWI_COHERE_TRANSCRIBE2_ENCODER_PASS_ROWS";

/// The most rows one encoder pass carries: the catalog's width for the
/// backend, or on CUDA an operator's own between the encoder width (the
/// width before passes widened) and the CUDA ceiling.
fn cohere_transcribe2_encoder_pass_rows(backend: BackendKind, encoder_width: usize) -> usize {
    let automatic = crate::catalog::asr_encoder_pass_rows(
        crate::catalog::ModelFamily::CohereTranscribe2Asr,
        backend,
        encoder_width,
    );
    if backend != BackendKind::Cuda {
        return automatic;
    }
    crate::env::value(COHERE_TRANSCRIBE2_ENCODER_PASS_ROWS_ENV)
        .and_then(|raw| raw.parse::<usize>().ok())
        .map_or(automatic, |rows| {
            rows.clamp(
                encoder_width,
                crate::catalog::EXPLICIT_WIDTH_CEILING.max(encoder_width),
            )
        })
}

#[derive(Debug)]
pub(super) struct CohereTranscribe2AsrExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    /// The encoder preparation's width: the engine rows, one on the CPU.
    /// The stage's workspace is priced for this many rows of the longest
    /// window, and the prefill admits this many rows a dispatch.
    pub(super) max_batch_size: usize,
    /// The most rows one encoder pass carries
    /// ([`crate::catalog::asr_encoder_pass_rows`]): more rows of shorter
    /// clips in the same workspace.
    pub(super) encoder_pass_rows: usize,
    /// The continuous decode's width, at least `max_batch_size`.
    pub(super) decode_batch_size: usize,
    pub(super) audio_preparation:
        OnceLock<crate::models::architectures::cohere_transcribe2::CohereTranscribe2AudioPreparationStageSeal>,
}

impl CohereTranscribe2AsrExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
        max_batch_size: usize,
    ) -> Self {
        // One row on the CPU, where the encoder alone fills the cores.
        let max_batch_size = crate::catalog::asr_encoder_width(
            crate::catalog::ModelFamily::CohereTranscribe2Asr,
            backend_kind,
            max_batch_size.max(1),
        );
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            max_batch_size,
            encoder_pass_rows: cohere_transcribe2_encoder_pass_rows(backend_kind, max_batch_size),
            decode_batch_size: max_batch_size,
            audio_preparation: OnceLock::new(),
        }
    }

    /// Decode up to `rows` rows per step; the encoder keeps the width the
    /// adapter was built with.
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }

    /// Whether the retained graph prefills rows together: wherever the
    /// engine serves more than one row (not the CPU).
    fn static_prefill(&self) -> bool {
        self.max_batch_size > 1
    }
}

impl LoadedExecutionAdapter for CohereTranscribe2AsrExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        COHERE_TRANSCRIBE2_ASR_ADAPTER_ABI
    }

    fn seal_cohere_transcribe2_audio_preparation(
        &self,
        model: &crate::models::architectures::cohere_transcribe2::CohereTranscribe2AsrModel,
    ) -> Result<()> {
        let seal = model.window_preparation_stage_seal(
            self.backend_kind,
            self.max_batch_size,
            self.encoder_pass_rows,
        )?;
        if let Some(existing) = self.audio_preparation.get() {
            return if existing == &seal {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Cohere Transcribe 2 audio preparation was resealed with different geometry"
                        .into(),
                ))
            };
        }
        self.audio_preparation.set(seal).map_err(|_| {
            Error::ModelLoadError(
                "Cohere Transcribe 2 audio preparation seal raced publication".into(),
            )
        })
    }

    #[cfg(test)]
    fn install_test_preparation_seal(
        &self,
        backend: BackendKind,
        max_batch_size: usize,
    ) -> Result<()> {
        self.audio_preparation
            .set(
                crate::models::architectures::cohere_transcribe2::CohereTranscribe2AudioPreparationStageSeal {
                    backend,
                    dtype: "f32".into(),
                    // The adapter's own pass width: one row on the CPU.
                    max_batch_size: if max_batch_size >= self.max_batch_size {
                        self.encoder_pass_rows
                    } else {
                        max_batch_size
                    },
                    max_workspace_bytes: 64 * 1024 * 1024,
                    decode_workspace_per_row_bytes: 8_192,
                },
            )
            .map_err(|_| Error::ModelLoadError("test Cohere Transcribe 2 seal was already installed".into()))
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let metadata = self.metadata();
        // Both graphs stream text as they decode: the atomic graph per
        // token, the retained graph per committed step.
        if streaming.model_native && metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no streaming ASR contract",
                metadata.model_variant
            )));
        }
        if streaming.asr_long_form {
            let mut execution_profile = scalar_execution_profile(metadata, self.backend_kind);
            execution_profile.mode = ExecutionMode::Atomic;
            execution_profile.prefill = PrefillMode::None;
            execution_profile.incremental_decode = false;
            execution_profile.cache_mode = CacheMode::None;
            execution_profile.cache_namespace = None;
            execution_profile.kv_dtype = "none".to_string();
            execution_profile.concurrency = ConcurrencyClass::Exclusive;
            execution_profile.max_batch_size = 1;
            execution_profile.resolved_from_loaded_model = true;
            let mut stage = StageDescriptor::from_execution_profile(
                StageId::new(3),
                "asr.long_form.atomic",
                &execution_profile,
                NativeBatchMode::None,
            );
            stage.selector = StageWorkSelector::Atomic;
            stage.shape_policy = StageShapePolicy::Exact;
            stage.output_visibility = output_visibility_for(
                streaming.transport_output,
                execution_profile.mode,
                NativeBatchMode::None,
            );
            dispatch_long_form_asr_by_chunk(&mut stage, &metadata, "asr.long_form.chunked");
            stage.validate()?;
            return Ok(LoadedExecutionContract {
                execution_group_id: self.execution_group_id,
                model_instance_id: self.model_instance_id,
                adapter_instance_id: self.adapter_instance_id(),
                adapter_abi_revision: self.adapter_abi_revision(),
                metadata,
                execution_profile,
                stages: Arc::from([stage]),
            });
        }

        let seal = self.audio_preparation.get().ok_or_else(|| {
            Error::ModelLoadError(
                "Cohere Transcribe 2 normal execution graph is unavailable before audio preparation is sealed"
                    .into(),
            )
        })?;
        if seal.backend != self.backend_kind
            || seal.max_batch_size != self.encoder_pass_rows
            || seal.dtype.is_empty()
            || seal.decode_workspace_per_row_bytes == 0
        {
            return Err(Error::ModelLoadError(
                "Cohere Transcribe 2 audio preparation seal does not match its loaded adapter identity".into(),
            ));
        }
        let mut execution_profile = scalar_execution_profile(metadata, self.backend_kind);
        execution_profile.mode = ExecutionMode::Sequence;
        execution_profile.prefill = PrefillMode::Incremental;
        execution_profile.incremental_decode = true;
        execution_profile.prefill_batch = if self.static_prefill() {
            NativeBatchMode::Static
        } else {
            NativeBatchMode::None
        };
        execution_profile.decode_batch = NativeBatchMode::Continuous;
        execution_profile.cache_mode = CacheMode::ExternalPaged;
        execution_profile.cache_namespace = Some(format!(
            "{}:{}:state-v2",
            metadata.model_variant,
            self.backend_kind.as_str()
        ));
        execution_profile.kv_dtype = "state_v2_resolved".to_string();
        execution_profile.cancellation = CancellationGranularity::SequenceStep;
        execution_profile.concurrency = ConcurrencyClass::Batchable;
        execution_profile.recompute_safe = true;
        execution_profile.cache_release_safe = true;
        execution_profile.prefix_reuse_safe = false;
        // The encoder and the prompt prefill batch at the engine rows and
        // the decode at its own width.
        execution_profile.max_batch_size = self.decode_batch_size;
        execution_profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "asr.encoder.cohere_transcribe2",
            &execution_profile,
            NativeBatchMode::Static,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.membership_safe_point = MembershipSafePoint::OperationBoundary;
        preparation.shape_policy = StageShapePolicy::Padded;
        preparation.concurrency = ConcurrencyClass::Batchable;
        preparation.max_batch_size = seal.max_batch_size;
        preparation.max_workspace_bytes = seal.max_workspace_bytes;
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;

        // Where the engine serves several rows, one prefill dispatch admits
        // as many rows as an encoder pass hands over, so rows reach the
        // decode as fast as they are encoded; one row (the CPU) keeps the
        // scalar stage. Every row prefills the same six prompt tokens, so
        // the batch is never padded. The scalar stage bounds neither work
        // units nor workspace, and so neither does a batch of its rows.
        let prefill = if self.static_prefill() {
            let mut prefill = StageDescriptor::from_execution_profile(
                StageId::new(1),
                crate::models::architectures::cohere_transcribe2::COHERE_TRANSCRIBE2_STATIC_PREFILL_STAGE,
                &execution_profile,
                NativeBatchMode::Static,
            );
            prefill.selector = StageWorkSelector::SequencePrefill;
            prefill.max_batch_size = self.max_batch_size;
            prefill.concurrency = ConcurrencyClass::Batchable;
            prefill.shape_policy = StageShapePolicy::Ragged;
            prefill.max_padding_basis_points = 0;
            prefill
        } else {
            let mut prefill = StageDescriptor::from_execution_profile(
                StageId::new(1),
                "asr.prefill.scalar",
                &execution_profile,
                NativeBatchMode::None,
            );
            prefill.selector = StageWorkSelector::SequencePrefill;
            prefill.max_batch_size = 1;
            prefill.concurrency = ConcurrencyClass::Exclusive;
            prefill.shape_policy = StageShapePolicy::Exact;
            prefill
        };

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "asr.decode.cohere_transcribe2.tensor_continuous",
            &execution_profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        // A row's work is the steps its quantum grants it (up to 64), so a
        // full width of rows fits whatever each was granted.
        decode.max_work_units = u64::try_from(decode.max_batch_size)
            .ok()
            .and_then(|rows| rows.checked_mul(64))
            .ok_or_else(|| {
                Error::Overloaded("Cohere Transcribe 2 decode width exceeds work accounting".into())
            })?;
        let decode_workspace_per_row =
            continuous_asr_workspace_per_row_bytes(seal.decode_workspace_per_row_bytes)?;
        decode.workspace_per_row_bytes = decode_workspace_per_row;
        decode.max_workspace_bytes = decode_workspace_per_row
            .checked_mul(u64::try_from(self.decode_batch_size).map_err(|_| {
                Error::Overloaded("Cohere Transcribe 2 decode width exceeds u64".into())
            })?)
            .ok_or_else(|| {
                Error::Overloaded("Cohere Transcribe 2 decode workspace overflow".into())
            })?;
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;

        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}
