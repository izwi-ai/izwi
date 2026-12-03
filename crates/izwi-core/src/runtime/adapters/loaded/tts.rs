//! TTS execution adapters: Qwen3-TTS, static Kokoro, Voxtral, Chatterbox, Maya1,
//! Maya 2 Native, Ming 3.0 TTS, Fish S2, VibeVoice and LFM2.5-Audio.

use super::*;

#[derive(Debug)]
pub(super) struct PhysicalQwenTtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    /// Rows of the continuous decode stage: `max_batch_size`, or the wider
    /// width the family is certified for (`catalog::tts_decode_width`).
    pub(super) decode_batch_size: usize,
    /// Whether requests decode their audio in the audio stage
    /// (`IZWI_QWEN3_TTS_AUDIO_STAGE`) rather than on their decode steps.
    pub(super) audio_stage: bool,
}

impl PhysicalQwenTtsExecutionAdapter {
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
            audio_stage: crate::models::architectures::qwen3::tts::qwen3_tts_audio_stage_enabled(),
        }
    }

    /// Decode `rows` per continuous step (never fewer than the other
    /// stages' rows).
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }

    /// With or without the audio stage, whatever the kill switch says.
    #[cfg(test)]
    pub(super) fn with_audio_stage(mut self, audio_stage: bool) -> Self {
        self.audio_stage = audio_stage;
        self
    }
}

impl LoadedExecutionAdapter for PhysicalQwenTtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        CONTINUOUS_TTS_ADAPTER_ABI
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let metadata = self.metadata();
        if streaming.model_native && metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no native streaming TTS contract",
                metadata.model_variant
            )));
        }
        let mut execution_profile = scalar_execution_profile(metadata, self.backend_kind);
        execution_profile.mode = ExecutionMode::Sequence;
        execution_profile.prefill = PrefillMode::Incremental;
        execution_profile.incremental_decode = true;
        execution_profile.prefill_batch = NativeBatchMode::None;
        execution_profile.decode_batch = NativeBatchMode::Continuous;
        execution_profile.cache_mode = CacheMode::ExternalPaged;
        execution_profile.cache_namespace = Some(format!(
            "{}:{}:{}:state-v2",
            metadata.model_variant,
            metadata.capability.as_str(),
            self.backend_kind.as_str()
        ));
        execution_profile.kv_dtype = "state_v2_resolved".to_string();
        execution_profile.cancellation = CancellationGranularity::SequenceStep;
        execution_profile.concurrency = ConcurrencyClass::Batchable;
        execution_profile.recompute_safe = true;
        execution_profile.cache_release_safe = true;
        execution_profile.prefix_reuse_safe = false;
        execution_profile.max_batch_size = self.decode_batch_size;
        execution_profile.resolved_from_loaded_model = true;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "tts.prefill.physical",
            &execution_profile,
            NativeBatchMode::None,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.max_batch_size = 1;
        prefill.concurrency = ConcurrencyClass::Exclusive;
        prefill.shape_policy = StageShapePolicy::Exact;
        prefill.max_workspace_bytes = STATIC_TTS_MAX_BATCH_WORKSPACE_BYTES;
        prefill.output_visibility = output_visibility_for(
            streaming.transport_output,
            execution_profile.mode,
            NativeBatchMode::None,
        );
        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "tts.decode.physical",
            &execution_profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        // Predictor KV is load-owned typed invocation state, not scheduler
        // scratch. Its physical pool is authorized and charged by lifecycle.
        decode.max_work_units = u64::try_from(decode.max_batch_size).map_err(|_| {
            Error::Overloaded("continuous TTS batch width exceeds work accounting".to_string())
        })?;
        decode.max_workspace_bytes = STATIC_TTS_MAX_BATCH_WORKSPACE_BYTES;
        decode.output_visibility = prefill.output_visibility;
        prefill.validate()?;
        decode.validate()?;
        let mut stages = vec![prefill, decode];
        if self.audio_stage {
            stages.extend(self.audio_stages(&execution_profile)?);
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile,
            stages: Arc::from(stages),
        })
    }
}

impl PhysicalQwenTtsExecutionAdapter {
    /// The audio stage and finalization. A decode step whose request has
    /// codec frames due (a streamed window, or a finished request's audio)
    /// yields its row; one audio quantum then decodes the due frames of up
    /// to the decode rows' requests together (fixed-shape codec calls on
    /// CUDA, `qwen3::tts::speech_tokenizer::CODEC_CALL_SLOTS` windows each),
    /// and a finished request hands its audio over in a finalization
    /// quantum. Priced for the published codec decoder: the shared work of
    /// a quantum (one request's frame-rate stages at a time and one vocoder
    /// call) once, plus what each request holds through it.
    fn audio_stages(&self, profile: &ExecutionProfile) -> Result<[StageDescriptor; 2]> {
        let (shared, per_row) =
            crate::models::architectures::qwen3::tts::qwen3_tts_audio_stage_workspace(
                self.backend_kind,
            )?;
        let rows = self.decode_batch_size;
        let batched = rows > 1;
        let mut audio = StageDescriptor::from_execution_profile(
            StageId::new(3),
            if batched {
                "tts.audio_decode.qwen3.tensor_static"
            } else {
                "tts.audio_decode.qwen3.scalar"
            },
            profile,
            if batched {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        audio.selector = StageWorkSelector::SequenceAudioDecode;
        audio.progress = StageProgressKind::Iterative;
        audio.shape_policy = StageShapePolicy::Exact;
        audio.max_padding_basis_points = 0;
        audio.max_batch_size = rows;
        audio.concurrency = if batched {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        audio.max_work_units = u64::try_from(rows).map_err(|_| {
            Error::Overloaded("Qwen3-TTS audio stage width exceeds work accounting".into())
        })?;
        audio.workspace_base_bytes = shared;
        audio.workspace_per_row_bytes = per_row;
        audio.max_workspace_bytes = per_row
            .checked_mul(audio.max_work_units)
            .and_then(|rows| rows.checked_add(shared))
            .ok_or_else(|| Error::Overloaded("Qwen3-TTS audio stage workspace overflow".into()))?;
        audio.output_visibility = OutputVisibility::AfterQuantumCommit;

        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(4),
            "tts.finalize.qwen3",
            profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        finalize.output_visibility = OutputVisibility::AfterQuantumCommit;
        audio.validate()?;
        finalize.validate()?;
        Ok([audio, finalize])
    }
}

#[derive(Debug)]
pub(super) struct StaticTtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    pub(super) request_parallelism: usize,
}

impl StaticTtsExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
        max_batch_size: usize,
        request_parallelism: usize,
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
            request_parallelism: scalar_request_parallelism(backend_kind, request_parallelism),
        }
    }
}

impl LoadedExecutionAdapter for StaticTtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        STATIC_TENSOR_ADAPTER_ABI
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        if streaming.model_native {
            return scalar_contract(
                self.execution_group_id,
                self.model_instance_id,
                self.adapter_instance_id(),
                self.adapter_abi_revision(),
                self.metadata(),
                self.backend_kind,
                self.request_parallelism,
                streaming,
            );
        }

        let metadata = self.metadata();
        let mut execution_profile = scalar_execution_profile(metadata, self.backend_kind);
        execution_profile.mode = ExecutionMode::Atomic;
        execution_profile.prefill = PrefillMode::None;
        execution_profile.incremental_decode = false;
        execution_profile.prefill_batch = NativeBatchMode::Static;
        execution_profile.decode_batch = NativeBatchMode::None;
        execution_profile.cache_mode = CacheMode::None;
        execution_profile.cancellation = CancellationGranularity::OperationBoundary;
        execution_profile.concurrency = ConcurrencyClass::Batchable;
        execution_profile.recompute_safe = false;
        execution_profile.cache_release_safe = false;
        execution_profile.prefix_reuse_safe = false;
        execution_profile.max_batch_size = self.max_batch_size;
        execution_profile.resolved_from_loaded_model = true;
        execution_profile.kv_dtype = "none".to_string();
        execution_profile.cache_namespace = None;

        let kokoro = self.metadata.model_variant.family() == crate::catalog::ModelFamily::KokoroTts;
        let mut stage = StageDescriptor::from_execution_profile(
            StageId::new(1),
            if kokoro {
                "tts.generate.kokoro.tensor_static"
            } else {
                "tts.generate.tensor_static"
            },
            &execution_profile,
            NativeBatchMode::Static,
        );
        stage.selector = StageWorkSelector::Atomic;
        stage.shape_policy = if kokoro {
            crate::engine::StageShapePolicy::Ragged
        } else {
            crate::engine::StageShapePolicy::Exact
        };
        stage.max_padding_basis_points = 0;
        stage.max_work_units = u64::try_from(stage.max_batch_size).map_err(|_| {
            Error::Overloaded("static TTS batch width exceeds work accounting".to_string())
        })?;
        // Kokoro is architecturally stateless/cacheless. Its request-shaped
        // synthesis workspace is admitted by RuntimeService and must not be
        // relabelled as load-owned invocation state by this stage contract.
        stage.max_workspace_bytes = if kokoro {
            0
        } else {
            STATIC_TTS_MAX_BATCH_WORKSPACE_BYTES
        };
        let mut scalar = StageDescriptor::from_execution_profile(
            StageId::new(0),
            if kokoro {
                "tts.generate.kokoro.scalar"
            } else {
                "tts.generate.scalar"
            },
            &execution_profile,
            NativeBatchMode::None,
        );
        scalar.selector = StageWorkSelector::Any;
        // The static tensor certificate applies to the single native B>1 call,
        // not to overlapping scalar fallbacks into the same loaded model.
        scalar.max_batch_size = 1;
        scalar.concurrency = ConcurrencyClass::Exclusive;
        scalar.shape_policy = crate::engine::StageShapePolicy::Exact;
        scalar.output_visibility = output_visibility_for(
            streaming.transport_output,
            execution_profile.mode,
            NativeBatchMode::None,
        );
        stage.validate()?;
        scalar.validate()?;

        if kokoro {
            let mut preparation = StageDescriptor::from_execution_profile(
                StageId::new(2),
                "tts.prepare.kokoro",
                &execution_profile,
                NativeBatchMode::None,
            );
            preparation.selector = StageWorkSelector::PreSequencePreparation;
            preparation.max_batch_size = 1;
            preparation.max_work_units = 1;
            preparation.max_workspace_bytes = 0;
            preparation.concurrency = ConcurrencyClass::Exclusive;
            preparation.shape_policy = StageShapePolicy::Exact;
            preparation.validate()?;
            return Ok(LoadedExecutionContract {
                execution_group_id: self.execution_group_id,
                model_instance_id: self.model_instance_id,
                adapter_instance_id: self.adapter_instance_id(),
                adapter_abi_revision: self.adapter_abi_revision(),
                metadata,
                execution_profile,
                stages: Arc::from([preparation, stage, scalar]),
            });
        }

        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id(),
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata,
            execution_profile,
            stages: Arc::from([stage, scalar]),
        })
    }
}

#[derive(Debug)]
pub(super) struct VoxtralTtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    /// Rows of the continuous decode stage: `max_batch_size`, or the wider
    /// width the family is certified for (`catalog::tts_decode_width`).
    pub(super) decode_batch_size: usize,
}

impl VoxtralTtsExecutionAdapter {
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
        }
    }

    /// Decode `rows` per continuous step (never fewer than the other
    /// stages' rows).
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }
}

impl LoadedExecutionAdapter for VoxtralTtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        VOXTRAL_TTS_ADAPTER_ABI
    }

    fn contract(&self, _streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::Static;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:voxtral-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "tts.prepare.voxtral",
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units = 16_384;
        preparation.max_workspace_bytes = 512 * 1024 * 1024;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "tts.prefill.voxtral.tensor_static",
            &profile,
            NativeBatchMode::Static,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        // Prefill stays at the engine rows; only decode widens.
        prefill.max_batch_size = self.max_batch_size;
        prefill.progress = StageProgressKind::Iterative;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_padding_basis_points = 0;
        prefill.max_work_units = 16_384_u64.saturating_mul(self.max_batch_size as u64);
        prefill.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.max_batch_size as u64);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "tts.decode.voxtral.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.progress = StageProgressKind::Iterative;
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = 64_u64.saturating_mul(self.decode_batch_size as u64);
        decode.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.decode_batch_size as u64);
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(3),
            "tts.codec.voxtral.scalar",
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 512 * 1024 * 1024;
        for stage in [&mut preparation, &mut prefill, &mut decode, &mut finalize] {
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, finalize]),
        })
    }
}

#[derive(Debug)]
pub(super) struct ChatterboxTtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    /// Rows of the continuous decode stage: `max_batch_size`, or the wider
    /// width the family is certified for (`catalog::tts_decode_width`).
    pub(super) decode_batch_size: usize,
}

impl ChatterboxTtsExecutionAdapter {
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
        }
    }

    /// Decode `rows` per continuous step (never fewer than the other
    /// stages' rows).
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }
}

impl LoadedExecutionAdapter for ChatterboxTtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        CHATTERBOX_TTS_ADAPTER_ABI
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        // One graph serves both: a streamed request's acoustic quanta render
        // windows while T3 runs and stage each window's samples.
        if streaming.model_native && self.metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no native streaming TTS contract",
                self.metadata.model_variant
            )));
        }
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::Static;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:chatterbox-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "tts.prepare.chatterbox",
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units = 16_384;
        preparation.max_workspace_bytes = 512 * 1024 * 1024;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "tts.prefill.chatterbox.tensor_static",
            &profile,
            NativeBatchMode::Static,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        // Prefill stays at the engine rows; only decode widens.
        prefill.max_batch_size = self.max_batch_size;
        prefill.progress = StageProgressKind::Iterative;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_padding_basis_points = 0;
        prefill.max_work_units = 16_384_u64.saturating_mul(self.max_batch_size as u64);
        prefill.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.max_batch_size as u64);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "tts.decode.chatterbox.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.progress = StageProgressKind::Iterative;
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = 64_u64.saturating_mul(self.decode_batch_size as u64);
        decode.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.decode_batch_size as u64);
        // Hands over the rendered waveform.
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(3),
            "tts.finalize.chatterbox.scalar",
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        // One acoustic unit per quantum: the S3Gen encoder, an Euler step,
        // or HiFT (of the whole utterance or of a streamed window), so other
        // requests' quanta run between them.
        let mut acoustic = StageDescriptor::from_execution_profile(
            StageId::new(4),
            "tts.acoustic.chatterbox.scalar",
            &profile,
            NativeBatchMode::None,
        );
        acoustic.selector = StageWorkSelector::SequenceAudioDecode;
        acoustic.progress = StageProgressKind::Iterative;
        acoustic.shape_policy = StageShapePolicy::Exact;
        acoustic.max_batch_size = 1;
        acoustic.concurrency = ConcurrencyClass::Exclusive;
        acoustic.max_work_units = 1;
        // S3Gen's flow attention over up to 2 × 1,250 tokens of frames, both
        // CFG rows, plus the vocoder's upsampled activations.
        acoustic.max_workspace_bytes = 1024 * 1024 * 1024;
        for stage in [
            &mut preparation,
            &mut prefill,
            &mut decode,
            &mut finalize,
            &mut acoustic,
        ] {
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, finalize, acoustic]),
        })
    }
}

#[derive(Debug)]
pub(super) struct Maya1TtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    /// Rows of the continuous decode stage: `max_batch_size`, or the wider
    /// width the family is certified for (`catalog::tts_decode_width`).
    pub(super) decode_batch_size: usize,
}

#[derive(Debug)]
pub(super) struct MingTtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    /// Rows of the continuous decode stage: `max_batch_size`, or the wider
    /// width the family is certified for (`catalog::tts_decode_width`).
    pub(super) decode_batch_size: usize,
}

impl Maya1TtsExecutionAdapter {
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
        }
    }

    /// Decode `rows` per continuous step (never fewer than the other
    /// stages' rows).
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }
}

impl MingTtsExecutionAdapter {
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
        }
    }

    /// Decode `rows` per continuous step (never fewer than the other
    /// stages' rows).
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }
}

impl LoadedExecutionAdapter for Maya1TtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        MAYA1_TTS_ADAPTER_ABI
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        // One graph serves both: every request's audio quanta decode SNAC
        // windows while the decoder runs; a stream sends each one.
        if streaming.model_native && self.metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no native streaming TTS contract",
                self.metadata.model_variant
            )));
        }
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::Static;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:maya1-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "tts.prepare.maya1",
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units = 16_384;
        // Normalising and tokenizing the prompt on the host.
        preparation.max_workspace_bytes = 64 * 1024 * 1024;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "tts.prefill.maya1.tensor_static",
            &profile,
            NativeBatchMode::Static,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        // Prefill stays at the engine rows; only decode widens.
        prefill.max_batch_size = self.max_batch_size;
        prefill.progress = StageProgressKind::Iterative;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_padding_basis_points = 0;
        prefill.max_work_units = 16_384_u64.saturating_mul(self.max_batch_size as u64);
        prefill.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.max_batch_size as u64);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "tts.decode.maya1.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.progress = StageProgressKind::Iterative;
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = 64_u64.saturating_mul(self.decode_batch_size as u64);
        decode.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.decode_batch_size as u64);
        // Hands over the audio (a stream's end-of-stream marker).
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(3),
            "tts.finalize.maya1.scalar",
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        // One SNAC window per request and quantum, so other requests' quanta
        // run between them. On CUDA the due windows of up to the engine rows
        // decode in one quantum, sharing fixed-row SNAC calls
        // (`maya1::snac::SNAC_CUDA_CALL_ROWS`).
        let batched_audio = self.backend_kind == BackendKind::Cuda
            && self.max_batch_size > 1
            && crate::models::architectures::maya1::snac::snac_batching_enabled();
        let mut acoustic = StageDescriptor::from_execution_profile(
            StageId::new(4),
            if batched_audio {
                "tts.audio.maya1.tensor_static"
            } else {
                "tts.audio.maya1.scalar"
            },
            &profile,
            if batched_audio {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        acoustic.selector = StageWorkSelector::SequenceAudioDecode;
        acoustic.progress = StageProgressKind::Iterative;
        acoustic.shape_policy = StageShapePolicy::Exact;
        acoustic.max_padding_basis_points = 0;
        let rows = if batched_audio {
            self.max_batch_size
        } else {
            1
        };
        acoustic.max_batch_size = rows;
        acoustic.concurrency = if batched_audio {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        acoustic.max_work_units = rows as u64;
        // SNAC's activations over a window of up to 22 frames (45,056
        // samples), the widest 12 MB a tensor, a window a row.
        acoustic.max_workspace_bytes = (256 * 1024 * 1024_u64).saturating_mul(rows as u64);
        for stage in [
            &mut preparation,
            &mut prefill,
            &mut decode,
            &mut finalize,
            &mut acoustic,
        ] {
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, finalize, acoustic]),
        })
    }
}

impl LoadedExecutionAdapter for MingTtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        MING_TTS_ADAPTER_ABI
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        // One graph serves both: every request's audio quanta decode VAE
        // windows while the language model runs; a stream sends each one.
        if streaming.model_native && self.metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no native streaming TTS contract",
                self.metadata.model_variant
            )));
        }
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::Static;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:ming_tts-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "tts.prepare.ming_tts",
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units = 16_384;
        // Tokenizing the prompt on the host; a new reference clip also runs
        // the VAE encoder (in 256-frame attention chunks) and CAM++ over up
        // to 20 s.
        preparation.max_workspace_bytes = 768 * 1024 * 1024;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "tts.prefill.ming_tts.tensor_static",
            &profile,
            NativeBatchMode::Static,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        // Prefill stays at the engine rows; only decode widens.
        prefill.max_batch_size = self.max_batch_size;
        prefill.progress = StageProgressKind::Iterative;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_padding_basis_points = 0;
        prefill.max_work_units = 16_384_u64.saturating_mul(self.max_batch_size as u64);
        prefill.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.max_batch_size as u64);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "tts.decode.ming_tts.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.progress = StageProgressKind::Iterative;
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = 64_u64.saturating_mul(self.decode_batch_size as u64);
        decode.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.decode_batch_size as u64);
        // Hands over the audio (a stream's end-of-stream marker).
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(3),
            "tts.finalize.ming_tts.scalar",
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        // One VAE window per request and quantum, so other requests' quanta
        // run between them: each request's decode keeps its own attention
        // state, so windows do not share calls. On CUDA the due windows of
        // up to the engine rows decode in one quantum: each is its own
        // fixed-shape graph launch, all queued before any is read back, so
        // the host's inverse STFT of one overlaps the device's next window.
        let batched_audio = self.backend_kind == BackendKind::Cuda
            && self.max_batch_size > 1
            && crate::models::architectures::ming_tts::ming_audio_batching_enabled();
        let mut acoustic = StageDescriptor::from_execution_profile(
            StageId::new(4),
            if batched_audio {
                "tts.audio.ming_tts.tensor_static"
            } else {
                "tts.audio.ming_tts.scalar"
            },
            &profile,
            if batched_audio {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        acoustic.selector = StageWorkSelector::SequenceAudioDecode;
        acoustic.progress = StageProgressKind::Iterative;
        acoustic.shape_policy = StageShapePolicy::Exact;
        acoustic.max_padding_basis_points = 0;
        if batched_audio {
            let rows = self.max_batch_size;
            acoustic.max_batch_size = rows;
            acoustic.concurrency = ConcurrencyClass::Batchable;
            acoustic.max_work_units = rows as u64;
            // One window's stack runs at a time (34 frames at width 896
            // through 24 layers, its widest [34, 4864] F32, a few megabytes
            // a layer); each queued row holds its head output (0.5 MB),
            // its kept keys in and out (1.5 MB each) and its inputs until
            // it is read back.
            // Ming's invocation workspace is leased per row (the state
            // descriptor requires the per-row amount times the rows to equal
            // the stage's maximum), so each row carries an even share of the
            // one window running at a time.
            let shared = 64 * 1024 * 1024_u64;
            let per_row = 8 * 1024 * 1024_u64 + shared.div_ceil(rows as u64);
            acoustic.workspace_per_row_bytes = per_row;
            acoustic.max_workspace_bytes = per_row.saturating_mul(rows as u64);
        } else {
            acoustic.max_batch_size = 1;
            acoustic.concurrency = ConcurrencyClass::Exclusive;
            acoustic.max_work_units = 1;
            // The VAE stack's activations over a window of up to 8 latents
            // (32 frames at width 896) and its 3,530-wide head: a few
            // megabytes; the last window of a short request may carry more
            // latents.
            acoustic.max_workspace_bytes = 256 * 1024 * 1024;
        }
        for stage in [
            &mut preparation,
            &mut prefill,
            &mut decode,
            &mut finalize,
            &mut acoustic,
        ] {
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, finalize, acoustic]),
        })
    }
}

#[derive(Debug)]
pub(super) struct Maya2TtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    /// Rows of the continuous decode stage: `max_batch_size`, or the wider
    /// width the family is certified for (`catalog::tts_decode_width`).
    pub(super) decode_batch_size: usize,
}

impl Maya2TtsExecutionAdapter {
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
        }
    }

    /// Decode `rows` per continuous step (never fewer than the other
    /// stages' rows).
    pub(super) fn with_decode_batch_size(mut self, rows: usize) -> Self {
        self.decode_batch_size = rows.max(self.max_batch_size);
        self
    }
}

impl LoadedExecutionAdapter for Maya2TtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        MAYA2_TTS_ADAPTER_ABI
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        // One graph serves both: every request's audio quanta run Mimi over
        // its newest frames while the backbone runs; a stream sends each one.
        if streaming.model_native && self.metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no native streaming TTS contract",
                self.metadata.model_variant
            )));
        }
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::Static;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:maya2-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.decode_batch_size;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "tts.prepare.maya2",
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units = 16_384;
        // Tokenizing the prompt on the host; a new clone reference also runs
        // Mimi's encoder (in bounded windows) and ECAPA over up to 30 s.
        preparation.max_workspace_bytes = 768 * 1024 * 1024;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "tts.prefill.maya2.tensor_static",
            &profile,
            NativeBatchMode::Static,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        // Prefill stays at the engine rows; only decode widens.
        prefill.max_batch_size = self.max_batch_size;
        prefill.progress = StageProgressKind::Iterative;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_padding_basis_points = 0;
        prefill.max_work_units = 16_384_u64.saturating_mul(self.max_batch_size as u64);
        prefill.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.max_batch_size as u64);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "tts.decode.maya2.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.progress = StageProgressKind::Iterative;
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = 64_u64.saturating_mul(self.decode_batch_size as u64);
        decode.max_workspace_bytes = 512_u64
            .saturating_mul(1024 * 1024)
            .saturating_mul(self.decode_batch_size as u64);
        // Hands over the audio (a stream's end-of-stream marker).
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(3),
            "tts.finalize.maya2.scalar",
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        // One Mimi window per request and quantum, so other requests' quanta
        // run between them. On CUDA the due windows of up to the engine rows
        // decode in one quantum, sharing fixed-row Mimi calls
        // (`maya2::retained::mimi_call_rows`).
        let batched_audio = self.backend_kind == BackendKind::Cuda
            && self.max_batch_size > 1
            && crate::models::architectures::maya2::retained::mimi_batching_enabled();
        let mut acoustic = StageDescriptor::from_execution_profile(
            StageId::new(4),
            if batched_audio {
                "tts.audio.maya2.tensor_static"
            } else {
                "tts.audio.maya2.scalar"
            },
            &profile,
            if batched_audio {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        acoustic.selector = StageWorkSelector::SequenceAudioDecode;
        acoustic.progress = StageProgressKind::Iterative;
        acoustic.shape_policy = StageShapePolicy::Exact;
        acoustic.max_padding_basis_points = 0;
        let rows = if batched_audio {
            self.max_batch_size
        } else {
            1
        };
        acoustic.max_batch_size = rows;
        acoustic.concurrency = if batched_audio {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        acoustic.max_work_units = rows as u64;
        // Mimi's activations over a window of a few 80 ms frames (1,920
        // samples each at up to 1,024 channels) and its per-stream state,
        // for each call's rows.
        acoustic.max_workspace_bytes =
            (64 * 1024 * 1024_u64).saturating_mul(rows.div_ceil(4) as u64);
        for stage in [
            &mut preparation,
            &mut prefill,
            &mut decode,
            &mut finalize,
            &mut acoustic,
        ] {
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, finalize, acoustic]),
        })
    }
}

/// LFM3-Audio speech and voice-chat replies as retained continuous rows: a
/// scalar preparation (the prompt's embeddings, with a spoken turn's
/// encoder embeddings), a static prefill of each row's prompt, and a
/// continuous decode that steps every row one slot with the language model
/// batched across rows. The codec decodes inside the decode quantum, so the
/// graph has no separate audio stage.
#[derive(Debug)]
pub(super) struct Lfm3AudioSpeechExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
}

impl Lfm3AudioSpeechExecutionAdapter {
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
        }
    }
}

impl LoadedExecutionAdapter for Lfm3AudioSpeechExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        match self.metadata.capability {
            CapabilityKind::Tts => LFM3_AUDIO_TTS_ADAPTER_ABI,
            _ => LFM3_AUDIO_CHAT_ADAPTER_ABI,
        }
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        if streaming.model_native && self.metadata.streaming_mode == StreamingMode::None {
            return Err(Error::InvalidInput(format!(
                "Model {} has no native streaming TTS contract",
                self.metadata.model_variant
            )));
        }
        // A voice-chat reply's prompt holds its history and the spoken turn,
        // which preparation encodes.
        let (task, prompt_tokens, preparation_bytes) = match self.metadata.capability {
            CapabilityKind::Tts => ("tts", 4_096_u64, 64 * 1024 * 1024),
            _ => ("s2s", 16_384, 512 * 1024 * 1024),
        };
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::Static;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:{task}:{}:lfm3-audio-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        // A recomputed row would draw its frames again; it cannot rebuild
        // the speech it already sent.
        profile.recompute_safe = false;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.max_batch_size;
        profile.resolved_from_loaded_model = true;
        let rows = self.max_batch_size as u64;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            format!("{task}.prepare.lfm3_audio"),
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units = 16_384;
        // Tokenizing the prompt, encoding a spoken turn and gathering the
        // prompt's embeddings.
        preparation.max_workspace_bytes = preparation_bytes;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            format!("{task}.prefill.lfm3_audio.tensor_static"),
            &profile,
            NativeBatchMode::Static,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.progress = StageProgressKind::Iterative;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_padding_basis_points = 0;
        prefill.max_work_units = prompt_tokens.saturating_mul(rows);
        // Each row's prompt prefills alone: one span's activations.
        prefill.max_workspace_bytes = (256_u64 * 1024 * 1024).saturating_mul(rows);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            format!("{task}.decode.lfm3_audio.tensor_continuous"),
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.progress = StageProgressKind::Iterative;
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = 64_u64.saturating_mul(rows);
        // The depth decoder's passes and the codec's window, per row.
        decode.max_workspace_bytes = (128_u64 * 1024 * 1024).saturating_mul(rows);
        for stage in [&mut preparation, &mut prefill, &mut decode] {
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}

#[derive(Debug)]
pub(super) struct FishS2TtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) capacity: OnceLock<crate::runtime::fish_capacity::ResolvedFishServingCapacity>,
}

impl FishS2TtsExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            capacity: OnceLock::new(),
        }
    }
}

impl LoadedExecutionAdapter for FishS2TtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        FISH_S2_TTS_ADAPTER_ABI
    }

    fn seal_fish_capacity(
        &self,
        capacity: crate::runtime::fish_capacity::ResolvedFishServingCapacity,
    ) -> Result<()> {
        if let Some(existing) = self.capacity.get() {
            return if existing == &capacity {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Fish serving capacity cannot change after sealing".into(),
                ))
            };
        }
        self.capacity
            .set(capacity)
            .map_err(|_| Error::ModelLoadError("Fish capacity seal raced publication".into()))
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        use crate::models::architectures::fish_s2::{
            FISH_S2_SLOW_STATE_GROUP, FISH_S2_TTS_DECODE_STAGE, FISH_S2_TTS_PREFILL_STAGE,
            FISH_S2_TTS_PREPARATION_STAGE,
        };
        if streaming.asr_long_form {
            return Err(Error::InvalidInput(
                "Fish S2 supports retained TTS execution only".into(),
            ));
        }

        let capacity = self
            .capacity
            .get()
            .cloned()
            .unwrap_or(crate::runtime::fish_capacity::ResolvedFishServingCapacity::scalar()?);
        let native = if capacity.native_batching {
            NativeBatchMode::Continuous
        } else {
            NativeBatchMode::None
        };
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.decode_batch = native;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:fish-s2-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = capacity.ar_rows;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            FISH_S2_TTS_PREPARATION_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_batch_size = 1;
        preparation.max_work_units = ModelVariant::FISH_S2_PRO_NATIVE_CONTEXT_TOKENS as u64;
        preparation.max_workspace_bytes =
            crate::models::architectures::fish_s2::codec::maximum_preparation_workspace_bytes()?;

        // Prompts prefill one request at a time, on the model's grid on CUDA
        // (`FishS2TtsModel::prefill_grid_tokens`): packed prompts shared their
        // projections' rows, so a request's frames depended on what it was
        // prefilled beside.
        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            FISH_S2_TTS_PREFILL_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.concurrency = ConcurrencyClass::Exclusive;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_batch_size = 1;
        prefill.max_work_units = capacity.prefill_tokens;
        prefill.workspace_per_row_bytes = 0;
        prefill.workspace_per_work_unit_bytes = capacity.prefill_workspace_per_token;
        prefill.max_workspace_bytes = capacity
            .ar_workspace_per_row
            .saturating_mul(prefill.max_batch_size as u64);
        prefill.retained_state_selections = Some(vec![ClockedStateSelection::new(
            FISH_S2_SLOW_STATE_GROUP,
            StateClock::DecoderTokens,
        )?]);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            FISH_S2_TTS_DECODE_STAGE,
            &profile,
            native,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.concurrency = if capacity.native_batching {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = capacity.ar_rows as u64;
        decode.workspace_per_row_bytes = capacity.ar_workspace_per_row;
        decode.max_workspace_bytes = capacity
            .ar_workspace_per_row
            .saturating_mul(capacity.ar_rows as u64);
        decode.retained_state_selections = Some(vec![ClockedStateSelection::new(
            FISH_S2_SLOW_STATE_GROUP,
            StateClock::DecoderTokens,
        )?]);
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(3),
            "tts.codec.fish_s2.scalar",
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        let mut audio_decode = StageDescriptor::from_execution_profile(
            StageId::new(4),
            crate::models::architectures::fish_s2::FISH_S2_TTS_AUDIO_DECODE_STAGE,
            &profile,
            if capacity.native_batching {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        audio_decode.max_batch_size = capacity.codec_rows;
        audio_decode.selector = StageWorkSelector::SequenceAudioDecode;
        audio_decode.progress = StageProgressKind::Iterative;
        audio_decode.shape_policy = StageShapePolicy::Exact;
        audio_decode.concurrency = if capacity.native_batching {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        audio_decode.max_work_units =
            (crate::models::architectures::fish_s2::FISH_S2_AUDIO_CHUNK_FRAMES as u64)
                .saturating_mul(capacity.codec_rows as u64);
        audio_decode.workspace_per_row_bytes = capacity.codec_workspace_per_row;
        audio_decode.max_workspace_bytes = capacity
            .codec_workspace_per_row
            .saturating_mul(capacity.codec_rows as u64);
        for stage in [
            &mut preparation,
            &mut prefill,
            &mut decode,
            &mut finalize,
            &mut audio_decode,
        ] {
            stage.max_padding_basis_points = 0;
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, finalize, audio_decode]),
        })
    }
}

/// Fish Audio Drama 3 (§7.1): S2's route shape on the family's own rows.
#[derive(Debug)]
pub(super) struct Audio8TtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) capacity: OnceLock<crate::runtime::fish_capacity::ResolvedFishServingCapacity>,
}

impl Audio8TtsExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            capacity: OnceLock::new(),
        }
    }
}

impl LoadedExecutionAdapter for Audio8TtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        AUDIO8_TTS_ADAPTER_ABI
    }

    fn seal_fish_capacity(
        &self,
        capacity: crate::runtime::fish_capacity::ResolvedFishServingCapacity,
    ) -> Result<()> {
        if let Some(existing) = self.capacity.get() {
            return if existing == &capacity {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Fish serving capacity cannot change after sealing".into(),
                ))
            };
        }
        self.capacity
            .set(capacity)
            .map_err(|_| Error::ModelLoadError("Fish capacity seal raced publication".into()))
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        use crate::models::architectures::audio8::{
            AUDIO8_SLOW_STATE_GROUP, AUDIO8_TTS_DECODE_STAGE, AUDIO8_TTS_PREFILL_STAGE,
            AUDIO8_TTS_PREPARATION_STAGE,
        };
        if streaming.asr_long_form {
            return Err(Error::InvalidInput(
                "Audio8 supports retained TTS execution only".into(),
            ));
        }

        let capacity = self
            .capacity
            .get()
            .cloned()
            .unwrap_or(crate::runtime::fish_capacity::ResolvedFishServingCapacity::scalar()?);
        let native = if capacity.native_batching {
            NativeBatchMode::Continuous
        } else {
            NativeBatchMode::None
        };
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.decode_batch = native;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:fish-s2-state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = capacity.ar_rows;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            AUDIO8_TTS_PREPARATION_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_batch_size = 1;
        preparation.max_work_units = ModelVariant::AUDIO8_CONTEXT_POSITIONS as u64;
        preparation.max_workspace_bytes =
            crate::models::architectures::audio8::codec::maximum_preparation_workspace_bytes()?;

        // Prompts prefill one request at a time, on the model's grid on CUDA
        // (`Audio8TtsModel::prefill_grid_tokens`): packed prompts shared their
        // projections' rows, so a request's first frames, and every frame
        // after through its KV, depended on what it was prefilled beside.
        // A prompt is usually one span of a few milliseconds.
        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            AUDIO8_TTS_PREFILL_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.concurrency = ConcurrencyClass::Exclusive;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_batch_size = 1;
        prefill.max_work_units = capacity.prefill_tokens;
        prefill.workspace_per_row_bytes = 0;
        prefill.workspace_per_work_unit_bytes = capacity.prefill_workspace_per_token;
        prefill.max_workspace_bytes = capacity
            .ar_workspace_per_row
            .saturating_mul(prefill.max_batch_size as u64);
        prefill.retained_state_selections = Some(vec![ClockedStateSelection::new(
            AUDIO8_SLOW_STATE_GROUP,
            StateClock::DecoderTokens,
        )?]);

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            AUDIO8_TTS_DECODE_STAGE,
            &profile,
            native,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.concurrency = if capacity.native_batching {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = capacity.ar_rows as u64;
        decode.workspace_per_row_bytes = capacity.ar_workspace_per_row;
        decode.max_workspace_bytes = capacity
            .ar_workspace_per_row
            .saturating_mul(capacity.ar_rows as u64);
        decode.retained_state_selections = Some(vec![ClockedStateSelection::new(
            AUDIO8_SLOW_STATE_GROUP,
            StateClock::DecoderTokens,
        )?]);
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(3),
            "tts.codec.audio8.scalar",
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        let mut audio_decode = StageDescriptor::from_execution_profile(
            StageId::new(4),
            crate::models::architectures::audio8::AUDIO8_TTS_AUDIO_DECODE_STAGE,
            &profile,
            if capacity.native_batching {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        audio_decode.max_batch_size = capacity.codec_rows;
        audio_decode.selector = StageWorkSelector::SequenceAudioDecode;
        audio_decode.progress = StageProgressKind::Iterative;
        audio_decode.shape_policy = StageShapePolicy::Exact;
        audio_decode.concurrency = if capacity.native_batching {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        audio_decode.max_work_units =
            (crate::models::architectures::audio8::AUDIO8_AUDIO_CHUNK_FRAMES as u64)
                .saturating_mul(capacity.codec_rows as u64);
        audio_decode.workspace_per_row_bytes = capacity.codec_workspace_per_row;
        audio_decode.max_workspace_bytes = capacity
            .codec_workspace_per_row
            .saturating_mul(capacity.codec_rows as u64);
        for stage in [
            &mut preparation,
            &mut prefill,
            &mut decode,
            &mut finalize,
            &mut audio_decode,
        ] {
            stage.max_padding_basis_points = 0;
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, finalize, audio_decode]),
        })
    }
}

/// Fish Audio Drama 3 (§7.1): S2's route shape on the family's own rows.
/// A request prepares alone (its references through the reference cache),
/// prefills one cell of the family's grid per quantum (never batched across
/// requests, so other users' cells and frames interleave between a
/// request's), decodes one frame per row per quantum across users, decodes
/// committed frames through the codec in batched quanta, and flushes the
/// stream at finalization.
#[derive(Debug)]
pub(super) struct FishDrama3TtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) capacity: OnceLock<crate::runtime::fish_capacity::ResolvedFishServingCapacity>,
}

impl FishDrama3TtsExecutionAdapter {
    pub(super) fn new(
        execution_group_id: ExecutionGroupId,
        model_instance_id: ModelInstanceId,
        metadata: AdapterMetadata,
        backend_kind: BackendKind,
    ) -> Self {
        Self {
            execution_group_id,
            model_instance_id,
            adapter_instance_id: AdapterInstanceId::new(
                NEXT_ADAPTER_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ),
            metadata,
            backend_kind,
            capacity: OnceLock::new(),
        }
    }
}

impl LoadedExecutionAdapter for FishDrama3TtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }

    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }

    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        FISH_DRAMA3_TTS_ADAPTER_ABI
    }

    fn seal_fish_capacity(
        &self,
        capacity: crate::runtime::fish_capacity::ResolvedFishServingCapacity,
    ) -> Result<()> {
        if let Some(existing) = self.capacity.get() {
            return if existing == &capacity {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "Fish Audio Drama 3 serving capacity cannot change after sealing".into(),
                ))
            };
        }
        self.capacity.set(capacity).map_err(|_| {
            Error::ModelLoadError("Fish Audio Drama 3 capacity seal raced publication".into())
        })
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        use crate::models::architectures::fish_drama3::codec::maximum_preparation_workspace_bytes;
        use crate::models::architectures::fish_drama3::model::FISH_DRAMA3_AUDIO_CHUNK_FRAMES;
        use crate::models::architectures::fish_drama3::physical::{
            AUDIO_DECODE_STAGE, DECODE_STAGE, FINALIZE_STAGE, PREFILL_STAGE, PREPARATION_STAGE,
            STATE_CONTEXT_TOKENS,
        };
        use crate::models::architectures::fish_drama3::prompt::MAX_PROMPT_ROWS;
        if streaming.asr_long_form {
            return Err(Error::InvalidInput(
                "Fish Audio Drama 3 supports retained TTS execution only".into(),
            ));
        }
        // Unsealed (a contract built before the load prices its rows): one
        // scalar row.
        let capacity = self
            .capacity
            .get()
            .cloned()
            .unwrap_or(crate::runtime::fish_capacity::ResolvedFishServingCapacity::scalar()?);
        let rows = capacity.ar_rows.max(1);
        let native = if rows > 1 {
            NativeBatchMode::Continuous
        } else {
            NativeBatchMode::None
        };
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.decode_batch = native;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:fish-drama3-state-v1",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = rows;
        profile.resolved_from_loaded_model = true;

        // Stage 0: references decoded, resampled and encoded one at a time
        // (cancellable between them), the prompt built, the budget planned.
        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            PREPARATION_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_batch_size = 1;
        preparation.max_work_units = STATE_CONTEXT_TOKENS as u64;
        preparation.max_workspace_bytes = maximum_preparation_workspace_bytes()?;

        // Stage 1: one cell of the family's grid per quantum, whatever the
        // span the scheduler offers; a request's cells are never batched
        // with another's. One span's activations, whatever its rows.
        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            PREFILL_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.concurrency = ConcurrencyClass::Exclusive;
        prefill.shape_policy = StageShapePolicy::Ragged;
        prefill.max_batch_size = 1;
        prefill.max_work_units = MAX_PROMPT_ROWS as u64;
        prefill.workspace_per_row_bytes = capacity.ar_workspace_per_row;
        prefill.workspace_per_work_unit_bytes = 0;
        prefill.max_workspace_bytes = capacity.ar_workspace_per_row;
        // Every domain of the one group advances with the decoder clock
        // (the trunk's tensors in a legacy decoder-coupled transaction), so
        // the stage selects no independently clocked group.
        prefill.retained_state_selections = None;

        // Stage 2: one frame per row per quantum, every row alone through
        // each kernel, continuous across users.
        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            DECODE_STAGE,
            &profile,
            native,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.concurrency = if rows > 1 {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_batch_size = rows;
        decode.max_work_units = rows as u64;
        decode.workspace_per_row_bytes = capacity.ar_workspace_per_row;
        decode.max_workspace_bytes = capacity.ar_workspace_per_row.saturating_mul(rows as u64);
        decode.retained_state_selections = None;

        // Stage 3: committed frames through the codec, at most 16 a row.
        let mut audio_decode = StageDescriptor::from_execution_profile(
            StageId::new(3),
            AUDIO_DECODE_STAGE,
            &profile,
            if rows > 1 {
                NativeBatchMode::Static
            } else {
                NativeBatchMode::None
            },
        );
        audio_decode.selector = StageWorkSelector::SequenceAudioDecode;
        audio_decode.progress = StageProgressKind::Iterative;
        audio_decode.shape_policy = StageShapePolicy::Exact;
        audio_decode.concurrency = if rows > 1 {
            ConcurrencyClass::Batchable
        } else {
            ConcurrencyClass::Exclusive
        };
        audio_decode.max_batch_size = capacity.codec_rows.max(1);
        audio_decode.max_work_units = (FISH_DRAMA3_AUDIO_CHUNK_FRAMES as u64)
            .saturating_mul(audio_decode.max_batch_size as u64);
        audio_decode.workspace_per_row_bytes = capacity.codec_workspace_per_row;
        audio_decode.max_workspace_bytes = capacity
            .codec_workspace_per_row
            .saturating_mul(audio_decode.max_batch_size as u64);

        // Stage 4: the stream flushed; its PCM is frames × 2,048.
        let mut finalize = StageDescriptor::from_execution_profile(
            StageId::new(4),
            FINALIZE_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        finalize.selector = StageWorkSelector::SequenceFinalize;
        finalize.progress = StageProgressKind::Atomic;
        finalize.shape_policy = StageShapePolicy::Exact;
        finalize.max_batch_size = 1;
        finalize.concurrency = ConcurrencyClass::Exclusive;
        finalize.max_work_units = 1;
        finalize.max_workspace_bytes = 0;
        for stage in [
            &mut preparation,
            &mut prefill,
            &mut decode,
            &mut audio_decode,
            &mut finalize,
        ] {
            stage.max_padding_basis_points = 0;
            stage.output_visibility = OutputVisibility::AfterQuantumCommit;
            stage.validate()?;
        }
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode, audio_decode, finalize]),
        })
    }
}

#[derive(Debug)]
pub(super) struct VibeVoiceTtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
}

impl VibeVoiceTtsExecutionAdapter {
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
        }
    }
}

impl LoadedExecutionAdapter for VibeVoiceTtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        VIBEVOICE_TTS_ADAPTER_ABI
    }

    fn contract(&self, streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        use crate::models::architectures::vibevoice::{
            VIBEVOICE_TTS_DECODE_STAGE, VIBEVOICE_TTS_LEGACY_STAGE, VIBEVOICE_TTS_PREFILL_STAGE,
            VIBEVOICE_TTS_PREPARATION_STAGE,
        };
        if streaming.asr_long_form {
            let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
            profile.mode = ExecutionMode::Atomic;
            profile.cache_mode = CacheMode::None;
            profile.cache_namespace = None;
            profile.kv_dtype = "none".into();
            profile.max_batch_size = 1;
            profile.resolved_from_loaded_model = true;
            let mut stage = StageDescriptor::from_execution_profile(
                StageId::new(0),
                VIBEVOICE_TTS_LEGACY_STAGE,
                &profile,
                NativeBatchMode::None,
            );
            stage.selector = StageWorkSelector::Atomic;
            stage.shape_policy = StageShapePolicy::Exact;
            stage.validate()?;
            return Ok(LoadedExecutionContract {
                execution_group_id: self.execution_group_id,
                model_instance_id: self.model_instance_id,
                adapter_instance_id: self.adapter_instance_id,
                adapter_abi_revision: self.adapter_abi_revision(),
                metadata: self.metadata,
                execution_profile: profile,
                stages: Arc::from([stage]),
            });
        }
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.max_batch_size;
        profile.resolved_from_loaded_model = true;

        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            VIBEVOICE_TTS_PREPARATION_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.progress = StageProgressKind::Atomic;
        preparation.membership_safe_point = MembershipSafePoint::OperationBoundary;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units =
            crate::models::architectures::vibevoice::VIBEVOICE_TTS_STAGE_MAX_TOKENS as u64;
        preparation.max_workspace_bytes = 512 * 1024 * 1024;
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;

        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            VIBEVOICE_TTS_PREFILL_STAGE,
            &profile,
            NativeBatchMode::None,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.max_batch_size = 1;
        prefill.concurrency = ConcurrencyClass::Exclusive;
        prefill.shape_policy = StageShapePolicy::Exact;
        prefill.max_work_units =
            crate::models::architectures::vibevoice::VIBEVOICE_TTS_STAGE_MAX_TOKENS as u64;
        prefill.max_workspace_bytes = 512 * 1024 * 1024;
        prefill.retained_state_selections = Some(vec![]);
        prefill.output_visibility = OutputVisibility::AfterQuantumCommit;

        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            VIBEVOICE_TTS_DECODE_STAGE,
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.shape_policy = StageShapePolicy::Ragged;
        decode.max_work_units = u64::try_from(self.max_batch_size)
            .map_err(|_| Error::Overloaded("VibeVoice TTS batch width exceeds u64".into()))?;
        decode.workspace_per_row_bytes = 512 * 1024 * 1024;
        decode.max_workspace_bytes = decode
            .workspace_per_row_bytes
            .checked_mul(decode.max_work_units)
            .ok_or_else(|| Error::Overloaded("VibeVoice TTS decode workspace overflow".into()))?;
        decode.retained_state_selections = Some(vec![ClockedStateSelection::new(
            crate::models::architectures::vibevoice::VIBEVOICE_TTS_TOKENIZER_GROUP,
            StateClock::CodecFrames,
        )?]);
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}

#[derive(Debug)]
pub(super) struct Lfm25AudioTtsExecutionAdapter {
    pub(super) execution_group_id: ExecutionGroupId,
    pub(super) model_instance_id: ModelInstanceId,
    pub(super) adapter_instance_id: AdapterInstanceId,
    pub(super) metadata: AdapterMetadata,
    pub(super) backend_kind: BackendKind,
    pub(super) max_batch_size: usize,
    pub(super) ceiling:
        OnceLock<crate::models::architectures::lfm25_audio::model::Lfm25AudioTtsStageCeiling>,
}

impl Lfm25AudioTtsExecutionAdapter {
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
            ceiling: OnceLock::new(),
        }
    }
}

impl LoadedExecutionAdapter for Lfm25AudioTtsExecutionAdapter {
    fn metadata(&self) -> AdapterMetadata {
        self.metadata
    }
    fn adapter_instance_id(&self) -> AdapterInstanceId {
        self.adapter_instance_id
    }
    fn adapter_abi_revision(&self) -> AdapterAbiRevision {
        LFM25_AUDIO_TTS_ADAPTER_ABI
    }

    fn seal_lfm25_audio_tts_preparation(
        &self,
        model: &crate::models::registry::NativeAudioChatModel,
    ) -> Result<()> {
        let ceiling = model.lfm25_audio_tts_stage_ceiling()?;
        if let Some(existing) = self.ceiling.get() {
            return if *existing == ceiling {
                Ok(())
            } else {
                Err(Error::ModelLoadError(
                    "LFM2.5 Audio TTS adapter was resealed with different geometry".into(),
                ))
            };
        }
        self.ceiling.set(ceiling).map_err(|_| {
            Error::ModelLoadError(
                "LFM2.5 Audio TTS adapter preparation seal raced publication".into(),
            )
        })
    }

    #[cfg(test)]
    fn install_test_preparation_seal(
        &self,
        backend: BackendKind,
        _max_batch_size: usize,
    ) -> Result<()> {
        self.ceiling
            .set(
                crate::models::architectures::lfm25_audio::model::Lfm25AudioTtsStageCeiling {
                    backend,
                    max_prompt_tokens: 4_096,
                    max_codebooks: 8,
                    max_materialized_tensor_elements: 4_096 * 2_048,
                    max_retained_resident_bytes: 4_096 * 2_048 * 4,
                    max_preparation_workspace_bytes: 4_096 * 2_048 * 4,
                    max_workspace_bytes: 64 * 1024 * 1024,
                },
            )
            .map_err(|_| Error::ModelLoadError("test LFM TTS seal already installed".into()))
    }

    fn contract(&self, _streaming: StreamingRequirements) -> Result<LoadedExecutionContract> {
        let ceiling = self.ceiling.get().ok_or_else(|| {
            Error::ModelLoadError("LFM2.5 Audio TTS adapter is not preparation-sealed".into())
        })?;
        let mut profile = scalar_execution_profile(self.metadata, self.backend_kind);
        profile.mode = ExecutionMode::Sequence;
        profile.prefill = PrefillMode::Incremental;
        profile.incremental_decode = true;
        profile.prefill_batch = NativeBatchMode::Static;
        profile.decode_batch = NativeBatchMode::Continuous;
        profile.cache_mode = CacheMode::ExternalPaged;
        profile.cache_namespace = Some(format!(
            "{}:tts:{}:state-v2",
            self.metadata.model_variant,
            self.backend_kind.as_str()
        ));
        profile.kv_dtype = "state_v2_resolved".into();
        profile.cancellation = CancellationGranularity::SequenceStep;
        profile.concurrency = ConcurrencyClass::Batchable;
        profile.recompute_safe = true;
        profile.cache_release_safe = true;
        profile.max_batch_size = self.max_batch_size;
        profile.resolved_from_loaded_model = true;
        let mut preparation = StageDescriptor::from_execution_profile(
            StageId::new(0),
            "tts.prepare.lfm25_audio",
            &profile,
            NativeBatchMode::None,
        );
        preparation.selector = StageWorkSelector::PreSequencePreparation;
        preparation.max_batch_size = 1;
        preparation.concurrency = ConcurrencyClass::Exclusive;
        preparation.progress = StageProgressKind::Atomic;
        preparation.shape_policy = StageShapePolicy::Exact;
        preparation.max_work_units = u64::try_from(ceiling.max_prompt_tokens)
            .map_err(|_| Error::Overloaded("LFM2.5 Audio TTS prompt ceiling exceeds u64".into()))?;
        preparation.max_workspace_bytes = ceiling.max_preparation_workspace_bytes;
        preparation.output_visibility = OutputVisibility::AfterQuantumCommit;
        let mut prefill = StageDescriptor::from_execution_profile(
            StageId::new(1),
            "tts.prefill.lfm25_audio.tensor_static",
            &profile,
            NativeBatchMode::Static,
        );
        prefill.selector = StageWorkSelector::SequencePrefill;
        prefill.shape_policy = StageShapePolicy::Exact;
        prefill.max_padding_basis_points = 0;
        prefill.max_work_units = u64::try_from(ceiling.max_prompt_tokens)
            .map_err(|_| Error::Overloaded("LFM2.5 Audio TTS prompt ceiling exceeds u64".into()))?
            .checked_mul(u64::try_from(self.max_batch_size).map_err(|_| {
                Error::Overloaded("LFM2.5 Audio TTS batch ceiling exceeds u64".into())
            })?)
            .ok_or_else(|| Error::Overloaded("LFM2.5 Audio TTS prefill work overflow".into()))?;
        prefill.max_workspace_bytes = ceiling
            .max_workspace_bytes
            .checked_mul(u64::try_from(self.max_batch_size).map_err(|_| {
                Error::Overloaded("LFM2.5 Audio TTS batch ceiling exceeds u64".into())
            })?)
            .ok_or_else(|| {
                Error::Overloaded("LFM2.5 Audio TTS prefill workspace overflow".into())
            })?;
        prefill.output_visibility = OutputVisibility::AfterQuantumCommit;
        let mut decode = StageDescriptor::from_execution_profile(
            StageId::new(2),
            "tts.decode.lfm25_audio.tensor_continuous",
            &profile,
            NativeBatchMode::Continuous,
        );
        decode.selector = StageWorkSelector::SequenceDecode;
        decode.shape_policy = StageShapePolicy::Exact;
        decode.max_work_units = u64::try_from(ceiling.max_codebooks.saturating_add(1))
            .map_err(|_| Error::Overloaded("LFM2.5 Audio TTS codebook ceiling exceeds u64".into()))?
            .checked_mul(u64::try_from(self.max_batch_size).map_err(|_| {
                Error::Overloaded("LFM2.5 Audio TTS batch ceiling exceeds u64".into())
            })?)
            .ok_or_else(|| Error::Overloaded("LFM2.5 Audio TTS batch work overflow".into()))?;
        decode.max_workspace_bytes = ceiling
            .max_workspace_bytes
            .checked_mul(u64::try_from(self.max_batch_size).map_err(|_| {
                Error::Overloaded("LFM2.5 Audio TTS batch ceiling exceeds u64".into())
            })?)
            .ok_or_else(|| Error::Overloaded("LFM2.5 Audio TTS batch workspace overflow".into()))?;
        decode.output_visibility = OutputVisibility::AfterQuantumCommit;
        preparation.validate()?;
        prefill.validate()?;
        decode.validate()?;
        Ok(LoadedExecutionContract {
            execution_group_id: self.execution_group_id,
            model_instance_id: self.model_instance_id,
            adapter_instance_id: self.adapter_instance_id,
            adapter_abi_revision: self.adapter_abi_revision(),
            metadata: self.metadata,
            execution_profile: profile,
            stages: Arc::from([preparation, prefill, decode]),
        })
    }
}
