//! Per-capability state allocation of a model load: each method fits and
//! publishes the physical state one capability of the loaded model needs,
//! called in order by `run_load_attempt_locked`.

use super::*;

impl ModelLifecycleController {
    /// Chat: seal the continuous workspace and fit the chat model's retained
    /// state.
    pub(super) async fn allocate_chat_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if let Some(loaded) = self.model_registry.get_chat(variant).await {
            // Freeze exact MTP/collation geometry before deriving any
            // selectable stage graphs or planning physical state.
            bundle_draft.seal_chat_workspace(
                loaded.continuous_decode_batch_workspace_per_row_bytes()?,
            )?;
            bundle_draft.seal_chat_decode_quantum(
                loaded.speculative_decode_profile().0.max(1) as u64,
            )?;
            if let Some((per_token_bytes, max_span_tokens)) = loaded.prefill_workspace()? {
                bundle_draft.seal_chat_prefill_workspace(per_token_bytes, max_span_tokens)?;
            }
            if loaded.supports_mixed_step()
                && crate::catalog::mixed_step_enabled(variant.family(), backend)
            {
                let token_budget = match self.config.max_tokens_per_step {
                    0 => crate::engine::backend_step_sizes(backend).max_tokens_per_step,
                    tokens => tokens,
                };
                bundle_draft.seal_chat_mixed_step(token_budget as u64)?;
            }
            // The largest stage's workspace, plus on CUDA the per-row
            // dispatch scratch a full-width step also claims
            // (`CUDA_DISPATCH_SCRATCH_BYTES_PER_ROW`): without it the KV fit
            // spends that headroom, a full-width step's reservation loses the
            // race with transient allocations, and the rows run at half width.
            let scratch_per_row = if backend == BackendKind::Cuda {
                crate::engine::CUDA_DISPATCH_SCRATCH_BYTES_PER_ROW
            } else {
                0
            };
            let decode_workspace_reserve_bytes = bundle_draft
                .execution_contracts(CapabilityKind::Chat)?
                .iter()
                .flat_map(|contract| contract.stages.iter())
                .map(|stage| {
                    stage
                        .max_workspace_bytes
                        .saturating_add(scratch_per_row.saturating_mul(stage.max_batch_size as u64))
                })
                .max()
                .unwrap_or(0);
            let loaded_cache = loaded.inference_state_contract()?;
            loaded_cache.validate()?;
            let publication = match &loaded_cache {
                crate::kv::InferenceStateCapability::Managed(contract) => {
                    if !managed_kv_backend_compiled(backend) {
                        return Err(Error::ModelLoadError(format!(
                            "loaded model {variant} publishes managed KV, but the {backend:?} build has no direct paged-attention runtime"
                        )));
                    }
                    let mut capacity_policy = managed_chat_capacity_policy(variant, backend);
                    if capacity_policy.staged_transaction_rows.is_none() {
                        capacity_policy.staged_transaction_rows =
                            self.chat_staged_rows(bundle_draft)?;
                    }
                    let physical = self
                        .core_engine
                        .load_managed_model_cache_with_capacity_policy(
                            model_instance_id,
                            &loaded_cache,
                            Some(loaded.max_context_tokens()?),
                            capacity_policy.staged_transaction_rows,
                            capacity_policy.cuda_resident_pool,
                            decode_workspace_reserve_bytes,
                        )
                        .await?;
                    let physical = physical.ok_or_else(|| {
                        Error::ModelLoadError(
                            "managed state allocation returned no physical runtime".to_string(),
                        )
                    })?;
                    self.model_registry.publish_effective_context(
                        variant,
                        physical.maximum_sequence_tokens(),
                    )?;
                    self.model_registry.publish_kv_storage(variant, &physical);
                    crate::runtime::rollout::validate_managed_state_plan_eligibility(
                        variant,
                        CapabilityKind::Chat,
                        physical.state_plan_v2(),
                    )?;
                    Some(LoadedStatePublication::ManagedV2 {
                        contract: contract.clone(),
                        physical,
                    })
                }
                crate::kv::InferenceStateCapability::Stateless => None,
            };
            if let Some(publication) = publication {
                state_publications.insert(CapabilityKind::Chat, publication);
            }
        }
        Ok(())
    }

    /// Granite Speech: invocation state for ASR and speaker-attributed ASR.
    pub(super) async fn allocate_granite_speech_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::GraniteSpeechAsr {
            if !managed_kv_backend_compiled(backend) {
                return Err(Error::ModelLoadError(format!(
                    "loaded model {variant} requires physical Granite Speech invocation state, but the {backend:?} build has no direct paged-attention runtime"
                )));
            }
            let model = self
                .model_registry
                .get_loading_asr(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Granite Speech model {variant} is missing from the registry"
                    ))
                })?;
            state_publications.extend(
                self.load_granite_speech_state_publications(
                    variant,
                    model_instance_id,
                    bundle_draft,
                    |graphs| model.granite_speech_physical_state_spec(graphs),
                )
                .await?,
            );
        }
        Ok(())
    }

    /// Publish the state each Granite Speech capability's stage graphs need,
    /// as `physical_state_spec` authors it for them.
    pub(super) async fn load_granite_speech_state_publications(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        bundle_draft: &LoadedModelBundleDraft,
        physical_state_spec: impl Fn(
            &[&[StageDescriptor]],
        ) -> Result<
            crate::models::architectures::granite_speech::asr::GraniteSpeechPhysicalStateSpec,
        >,
    ) -> Result<HashMap<CapabilityKind, LoadedStatePublication>> {
        let mut publications = HashMap::new();
        for capability in [CapabilityKind::Asr, CapabilityKind::SpeakerAttributedAsr] {
            if self.adapter_registry.require(capability, variant).is_err() {
                continue;
            }
            let contracts = bundle_draft.execution_contracts(capability)?;
            let stage_graphs = contracts
                .iter()
                .map(|contract| contract.stages.as_ref())
                .collect::<Vec<_>>();
            let physical_spec = physical_state_spec(&stage_graphs)?;
            // Without resumable prefill the ASR capability offers no
            // retained graph, so the model authors no retained state and
            // none is allocated (GRN-8).
            let retained_route =
                capability == CapabilityKind::Asr && physical_spec.retained.is_some();
            let (retained, retained_uses) = if retained_route {
                let retained_contract = physical_spec.retained.as_ref().ok_or_else(|| {
                    Error::ModelLoadError(
                        "Granite Speech ASR graph did not author retained decoder state".into(),
                    )
                })?;
                let retained_max_tokens = physical_spec.retained_max_tokens.ok_or_else(|| {
                    Error::ModelLoadError(
                        "Granite Speech retained decoder has no context bound".into(),
                    )
                })?;
                // Every sequence claims its pages from one shared pool, so
                // the pool holds one automatic sequence (its prompt, one
                // planned chunk's audio and its budget) per retained row, as
                // Qwen3-ASR's does, and never less than one sequence of the
                // decoder's whole context. A pool of one context admitted
                // one request at a time.
                let rows = self.asr_state_rows(bundle_draft)?;
                let pool_tokens = asr_shared_pool_tokens(
                    retained_max_tokens,
                    asr_minimum_tokens(variant),
                    rows.0,
                    self.core_engine.config().block_size,
                );
                let retained = self
                    .core_engine
                    .load_pooled_managed_model_state_with_portable_copies(
                        model_instance_id,
                        retained_contract,
                        pool_tokens,
                        2,
                        rows,
                        asr_minimum_tokens(variant),
                    )
                    .await?;
                // One sequence never reaches past the decoder's context.
                self.model_registry.publish_effective_context(
                    variant,
                    retained
                        .logical_token_reach()
                        .min(retained_max_tokens as u64),
                )?;
                self.model_registry.publish_kv_storage(variant, &retained);
                crate::runtime::rollout::validate_managed_state_plan_eligibility(
                    variant,
                    CapabilityKind::Asr,
                    retained.state_plan_v2(),
                )?;
                let uses = contracts
                    .iter()
                    .map(|contract| {
                        let graph = stage_graph_fingerprint(&contract.stages)?;
                        let use_kind = match contract.execution_profile.mode {
                            crate::engine::ExecutionMode::Sequence => {
                                RetainedStateUseV2::ExternalPaged
                            }
                            crate::engine::ExecutionMode::Atomic => {
                                RetainedStateUseV2::Inactive
                            }
                            _ => {
                                return Err(Error::ModelLoadError(
                                    "Granite Speech ASR graph has an incompatible retained-state profile"
                                        .into(),
                                ));
                            }
                        };
                        Ok((graph, use_kind))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;
                (Some(retained.into()), uses)
            } else {
                if physical_spec.retained.is_some() || physical_spec.retained_max_tokens.is_some() {
                    return Err(Error::ModelLoadError(
                        "speaker-attributed Granite Speech graph unexpectedly requested retained state"
                            .into(),
                    ));
                }
                (None, HashMap::new())
            };
            let publication = self
                .load_invocation_workspace_publication_with_remaining_groups(
                    model_instance_id,
                    &contracts,
                    physical_spec.descriptor,
                    &physical_spec.invocation,
                    retained,
                    retained_uses,
                    LaterStateGroups::sharing(if capability == CapabilityKind::Asr {
                        2
                    } else {
                        1
                    }),
                )
                .await?;
            publications.insert(capability, publication);
        }
        Ok(publications)
    }

    /// Publish the state Granite Speech 5.0's ASR graphs need, as
    /// `physical_state_spec` authors it for them: retained decoder pages
    /// for its retained sequence graph (none when the route is off, GRN-8)
    /// beside the atomic graph's invocation pages.
    pub(super) async fn load_granite_speech5_state_publication(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        bundle_draft: &LoadedModelBundleDraft,
        physical_state_spec: impl Fn(
            &[&[StageDescriptor]],
        ) -> Result<
            crate::models::architectures::granite_speech5::asr::GraniteSpeech5PhysicalStateSpec,
        >,
    ) -> Result<LoadedStatePublication> {
        self.load_retained_sequence_asr_state_publication(
            variant,
            model_instance_id,
            bundle_draft,
            RetainedSequenceAsrFamily {
                name: "Granite Speech 5.0",
                switch: "IZWI_GRANITE_SPEECH5_RETAINED_DECODE",
            },
            |graphs| {
                let spec = physical_state_spec(graphs)?;
                Ok(RetainedSequenceAsrState {
                    descriptor: spec.descriptor,
                    retained: spec.retained,
                    retained_max_tokens: spec.retained_max_tokens,
                    invocation: spec.invocation,
                })
            },
        )
        .await
    }

    /// Publish the state Rumble's ASR graphs need, as `physical_state_spec`
    /// authors it for them: retained decoder pages for its retained
    /// sequence graph (none when the route is off) beside the atomic
    /// graph's invocation pages.
    pub(super) async fn load_rumble_state_publication(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        bundle_draft: &LoadedModelBundleDraft,
        physical_state_spec: impl Fn(
            &[&[StageDescriptor]],
        )
            -> Result<crate::models::architectures::rumble::RumblePhysicalStateSpec>,
    ) -> Result<LoadedStatePublication> {
        self.load_retained_sequence_asr_state_publication(
            variant,
            model_instance_id,
            bundle_draft,
            RetainedSequenceAsrFamily {
                name: "Rumble",
                switch: crate::models::architectures::rumble::RUMBLE_RETAINED_DECODE_ENV,
            },
            |graphs| {
                let spec = physical_state_spec(graphs)?;
                Ok(RetainedSequenceAsrState {
                    descriptor: spec.descriptor,
                    retained: spec.retained,
                    retained_max_tokens: spec.retained_max_tokens,
                    invocation: spec.invocation,
                })
            },
        )
        .await
    }

    /// Retained decoder pages for a family's retained sequence graph beside
    /// its atomic graph's invocation pages.
    async fn load_retained_sequence_asr_state_publication(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        bundle_draft: &LoadedModelBundleDraft,
        family: RetainedSequenceAsrFamily,
        physical_state_spec: impl Fn(&[&[StageDescriptor]]) -> Result<RetainedSequenceAsrState>,
    ) -> Result<LoadedStatePublication> {
        let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
        let stage_graphs = contracts
            .iter()
            .map(|contract| contract.stages.as_ref())
            .collect::<Vec<_>>();
        let physical_spec = physical_state_spec(&stage_graphs)?;
        let (retained, retained_uses) = match (
            physical_spec.retained.as_ref(),
            physical_spec.retained_max_tokens,
        ) {
            (Some(retained_contract), Some(sequence_tokens)) => {
                // Every row claims its pages from one shared pool. A row is
                // at most one retained sequence: preparation runs a longer
                // request atomically. So the pool holds one automatic
                // sequence (a 30 s chunk's prompt, audio and budget) per
                // retained row and never less than one longest retained
                // sequence, with no floor of the model's context, which
                // stays the atomic route's (its invocation fit publishes it).
                let rows = self.asr_state_rows(bundle_draft)?;
                let retained = self
                    .core_engine
                    .load_pooled_managed_model_state_with_portable_copies(
                        model_instance_id,
                        retained_contract,
                        asr_shared_pool_tokens(
                            sequence_tokens,
                            asr_minimum_tokens(variant),
                            rows.0,
                            self.core_engine.config().block_size,
                        ),
                        2,
                        rows,
                        sequence_tokens as u64,
                    )
                    .await?;
                retained_reach_holds_a_sequence(
                    family,
                    retained.logical_token_reach(),
                    sequence_tokens,
                )?;
                self.model_registry.publish_kv_storage(variant, &retained);
                crate::runtime::rollout::validate_managed_state_plan_eligibility(
                    variant,
                    CapabilityKind::Asr,
                    retained.state_plan_v2(),
                )?;
                let uses = contracts
                    .iter()
                    .map(|contract| {
                        let graph = stage_graph_fingerprint(&contract.stages)?;
                        let use_kind = match contract.execution_profile.mode {
                            crate::engine::ExecutionMode::Sequence => {
                                RetainedStateUseV2::ExternalPaged
                            }
                            crate::engine::ExecutionMode::Atomic => RetainedStateUseV2::Inactive,
                            _ => {
                                return Err(Error::ModelLoadError(format!(
                                    "{} ASR graph has an incompatible retained-state profile",
                                    family.name
                                )));
                            }
                        };
                        Ok((graph, use_kind))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;
                (Some(retained.into()), uses)
            }
            (None, None) => (None, HashMap::new()),
            _ => {
                return Err(Error::ModelLoadError(format!(
                    "{} retained state has no context bound",
                    family.name
                )));
            }
        };
        self.load_invocation_workspace_publication(
            model_instance_id,
            &contracts,
            physical_spec.descriptor,
            &physical_spec.invocation,
            retained,
            retained_uses,
        )
        .await
    }

    /// Offline ASR (every family but Granite Speech): retained and invocation
    /// state per loaded ASR capability.
    /// Retained ASR state at `tokens`: an automatic pool already holds one
    /// sequence per row (`asr_automatic_context`, `asr_shared_pool_tokens`)
    /// and loads as given; a configured per-sequence context is pooled
    /// across the rows by the loader.
    async fn load_asr_retained_state(
        &self,
        model_instance_id: ModelInstanceId,
        contract: &crate::kv::v2::InferenceStateContract,
        tokens: usize,
        pooled: bool,
        rows: (usize, usize),
        minimum_tokens: u64,
    ) -> Result<Arc<crate::engine::ManagedKvModelRuntime>> {
        if pooled {
            self.core_engine
                .load_pooled_managed_model_state_with_portable_copies(
                    model_instance_id,
                    contract,
                    tokens,
                    2,
                    rows,
                    minimum_tokens,
                )
                .await
        } else {
            self.core_engine
                .load_managed_model_state_with_portable_copies(
                    model_instance_id,
                    contract,
                    Some(tokens),
                    2,
                    rows,
                    minimum_tokens,
                )
                .await
        }
    }

    pub(super) async fn allocate_asr_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if self
            .adapter_registry
            .require(CapabilityKind::Asr, variant)
            .is_ok()
            && variant.family() != crate::catalog::ModelFamily::GraniteSpeechAsr
        {
            if variant.family() == crate::catalog::ModelFamily::Voxtral {
                if !managed_kv_backend_compiled(backend) {
                    return Err(Error::ModelLoadError(format!(
                        "loaded model {variant} requires physical ASR invocation state, but the {backend:?} build has no direct paged-attention runtime"
                    )));
                }
                let loaded = self
                    .model_registry
                    .get_loading_voxtral(variant)
                    .await
                    .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Voxtral model {variant} is missing from the registry"
                    ))
                    })?;
                let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
                let stage_graphs = contracts
                    .iter()
                    .map(|contract| contract.stages.as_ref())
                    .collect::<Vec<_>>();
                let physical_spec = loaded.offline_physical_state_spec(&stage_graphs)?;
                // Offline rows and realtime sessions share one arena (the
                // same retained contract binds the same runtime): it keeps
                // the engine's retained rows realtime has always had, and
                // stages one step of the offline decode width.
                let engine = self.core_engine.config();
                let rows = (
                    engine.max_retained_sequences,
                    self.asr_state_rows(bundle_draft)?.1,
                );
                let retained = self
                    .core_engine
                    .load_managed_model_state_with_portable_copies(
                        model_instance_id,
                        &physical_spec.retained,
                        Some(physical_spec.retained_max_tokens),
                        1,
                        rows,
                        asr_minimum_tokens(variant),
                    )
                    .await?;
                let retained_uses = contracts
                    .iter()
                    .map(|contract| {
                        let graph = stage_graph_fingerprint(&contract.stages)?;
                        let use_kind = match contract.execution_profile.mode {
                            crate::engine::ExecutionMode::Sequence => {
                                RetainedStateUseV2::ExternalPaged
                            }
                            crate::engine::ExecutionMode::Atomic => RetainedStateUseV2::Inactive,
                            _ => {
                                return Err(Error::ModelLoadError(
                                    "Voxtral ASR graph has an incompatible retained-state profile"
                                        .into(),
                                ));
                            }
                        };
                        Ok((graph, use_kind))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;
                let publication = self
                    .load_invocation_workspace_publication(
                        model_instance_id,
                        &contracts,
                        physical_spec.descriptor,
                        &physical_spec.invocation,
                        Some(retained.into()),
                        retained_uses,
                    )
                    .await?;
                state_publications.insert(CapabilityKind::Asr, publication);
            } else if let Some(loaded) =
                self.model_registry.get_loading_asr(variant).await
            {
                let loaded_cache = loaded.inference_state_contract()?;
                loaded_cache.validate()?;
                let publication_route = loaded_asr_state_publication_route(variant);
                if publication_route == LoadedAsrStatePublicationRoute::Qwen3 {
                    if !managed_kv_backend_compiled(backend) {
                        return Err(Error::ModelLoadError(format!(
                            "loaded model {variant} requires physical ASR state, but the {backend:?} build has no direct paged-attention runtime"
                        )));
                    }
                    let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
                    let stage_graphs = contracts
                        .iter()
                        .map(|contract| contract.stages.as_ref())
                        .collect::<Vec<_>>();
                    // A configured context wins; otherwise Qwen3-ASR bounds
                    // its state by one planned chunk per sequence.
                    let automatic_pool =
                        self.config.max_sequence_length.explicit_tokens().is_none();
                    let context_bound = if !automatic_pool {
                        Qwen3AsrContextBound::Configured
                    } else {
                        Qwen3AsrContextBound::Automatic {
                            retained_rows: self.asr_state_rows(bundle_draft)?.0,
                            page_tokens: self.core_engine.config().block_size,
                        }
                    };
                    let physical_spec =
                        loaded.qwen3_physical_state_spec(&stage_graphs, context_bound)?;
                    let retained_max_tokens = physical_spec.retained_max_tokens;
                    let physical = self
                        .load_asr_retained_state(
                            model_instance_id,
                            &physical_spec.retained,
                            retained_max_tokens,
                            automatic_pool,
                            self.asr_state_rows(bundle_draft)?,
                            asr_minimum_tokens(variant),
                        )
                        .await?;
                    // The retained pool serves several sequences, but one
                    // sequence or invocation never exceeds its own bound.
                    self.model_registry.publish_effective_context(
                        variant,
                        physical
                            .maximum_sequence_tokens()
                            .min(physical_spec.sequence_tokens as u64),
                    )?;
                    self.model_registry.publish_kv_storage(variant, &physical);
                    crate::runtime::rollout::validate_managed_state_plan_eligibility(
                        variant,
                        CapabilityKind::Asr,
                        physical.state_plan_v2(),
                    )?;
                    let retained_uses = contracts
                        .iter()
                        .map(|contract| {
                            let graph = stage_graph_fingerprint(&contract.stages)?;
                            let retained_use = match contract.execution_profile.cache_mode {
                                CacheMode::ExternalPaged
                                    if contract.execution_profile.cache_namespace.is_some()
                                        && contract.execution_profile.kv_dtype != "none" =>
                                {
                                    RetainedStateUseV2::ExternalPaged
                                }
                                CacheMode::None
                                    if contract.execution_profile.cache_namespace.is_none()
                                        && contract.execution_profile.kv_dtype == "none" =>
                                {
                                    RetainedStateUseV2::Inactive
                                }
                                _ => {
                                    return Err(Error::ModelLoadError(
                                        "Qwen3 ASR graph has an incompatible retained-state profile"
                                            .to_string(),
                                    ));
                                }
                            };
                            Ok((graph, retained_use))
                        })
                        .collect::<Result<HashMap<_, _>>>()?;
                    let publication = self
                        .load_invocation_workspace_publication(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            &physical_spec.invocation,
                            Some(physical.into()),
                            retained_uses,
                        )
                        .await?;
                    state_publications.insert(
                        CapabilityKind::Asr,
                        publication,
                    );
                } else if publication_route == LoadedAsrStatePublicationRoute::VibeVoice {
                    if !managed_kv_backend_compiled(backend) {
                        return Err(Error::ModelLoadError(format!(
                            "loaded model {variant} requires physical ASR invocation state, but the {backend:?} build has no direct paged-attention runtime"
                        )));
                    }
                    let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
                    let stage_graphs = contracts
                        .iter()
                        .map(|contract| contract.stages.as_ref())
                        .collect::<Vec<_>>();
                    let physical_spec = loaded.vibevoice_physical_state_spec(&stage_graphs)?;
                    let retained_contract = physical_spec.retained.as_ref().ok_or_else(|| {
                        Error::ModelLoadError(
                            "VibeVoice ASR normal graph did not author retained decoder state"
                                .into(),
                        )
                    })?;
                    let native_tokens = physical_spec.retained_max_tokens.ok_or_else(|| {
                        Error::ModelLoadError(
                            "VibeVoice ASR retained decoder state has no context bound".into(),
                        )
                    })?;
                    // The retained route takes one tokenizer chunk, so
                    // without a configured context each retained row is
                    // bounded by one chunk's prompt and duration budget
                    // (P2.5), not the decoder's native context.
                    let automatic_pool =
                        self.config.max_sequence_length.explicit_tokens().is_none();
                    let retained_max_tokens = if !automatic_pool {
                        native_tokens
                    } else {
                        crate::runtime::asr_automatic_context(
                            native_tokens,
                            loaded.vibevoice_retained_sequence_ceiling()?,
                            self.asr_state_rows(bundle_draft)?.0,
                            self.core_engine.config().block_size,
                        )
                        .1
                    };
                    let retained = self
                        .load_asr_retained_state(
                            model_instance_id,
                            retained_contract,
                            retained_max_tokens,
                            automatic_pool,
                            self.asr_state_rows(bundle_draft)?,
                            asr_minimum_tokens(variant),
                        )
                        .await?;
                    // The legacy invocation route keeps the duration-budget
                    // ceiling (32,768 decode tokens); its own fit bounds it
                    // by memory.
                    let invocation_ceiling = native_tokens.min(
                        crate::models::architectures::vibevoice::asr::VIBEVOICE_ASR_AUTO_MAX_TOKENS,
                    ) as u64;
                    self.model_registry.publish_effective_context(
                        variant,
                        retained.maximum_sequence_tokens().max(invocation_ceiling),
                    )?;
                    self.model_registry.publish_kv_storage(variant, &retained);
                    crate::runtime::rollout::validate_managed_state_plan_eligibility(
                        variant,
                        CapabilityKind::Asr,
                        retained.state_plan_v2(),
                    )?;
                    let retained_uses = contracts
                        .iter()
                        .map(|contract| {
                            let graph = stage_graph_fingerprint(&contract.stages)?;
                            let retained_use = match contract.execution_profile.mode {
                                crate::engine::ExecutionMode::Sequence => {
                                    RetainedStateUseV2::ExternalPaged
                                }
                                crate::engine::ExecutionMode::Atomic => {
                                    RetainedStateUseV2::Inactive
                                }
                                _ => {
                                    return Err(Error::ModelLoadError(
                                        "VibeVoice ASR graph has an incompatible retained-state profile"
                                            .into(),
                                    ));
                                }
                            };
                            Ok((graph, retained_use))
                        })
                        .collect::<Result<HashMap<_, _>>>()?;
                    let publication = self
                        .load_invocation_workspace_publication(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            &physical_spec.invocation,
                            Some(retained.into()),
                            retained_uses,
                        )
                        .await?;
                    state_publications.insert(CapabilityKind::Asr, publication);
                } else if publication_route == LoadedAsrStatePublicationRoute::Whisper {
                    if !managed_kv_backend_compiled(backend) {
                        return Err(Error::ModelLoadError(format!(
                            "loaded model {variant} requires physical Whisper ASR invocation state, but the {backend:?} build has no direct paged-attention runtime"
                        )));
                    }
                    let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
                    let stage_graphs = contracts
                        .iter()
                        .map(|contract| contract.stages.as_ref())
                        .collect::<Vec<_>>();
                    let physical_spec = loaded.whisper_physical_state_spec(&stage_graphs)?;
                    // As many sequences (cross-attention pool slots and
                    // decoder rows) as the other ASR families, never fewer
                    // than one decode batch. Each decoder row claims its
                    // whole 448-position window from the shared self-attention
                    // pool, so the pool holds one window per row; one window
                    // admitted one request at a time.
                    let rows = self.asr_state_rows(bundle_draft)?;
                    let retained = self
                        .core_engine
                        .load_composite_retained_state(
                            model_instance_id,
                            &physical_spec.retained,
                            physical_spec.retained_static_domain,
                            Some(asr_shared_pool_tokens(
                                physical_spec.retained_max_tokens,
                                asr_minimum_tokens(variant),
                                rows.0,
                                self.core_engine.config().block_size,
                            )),
                            rows,
                            asr_minimum_tokens(variant),
                        )
                        .await?;
                    let retained_uses = contracts
                        .iter()
                        .map(|contract| {
                            let graph = stage_graph_fingerprint(&contract.stages)?;
                            let retained_use = if contract.execution_profile.mode
                                == crate::engine::ExecutionMode::Sequence
                            {
                                RetainedStateUseV2::ExternalPagedStatic
                            } else if contract.execution_profile.mode
                                == crate::engine::ExecutionMode::Atomic
                            {
                                RetainedStateUseV2::Inactive
                            } else {
                                return Err(Error::ModelLoadError(
                                    "Whisper graph has an incompatible retained-state profile"
                                        .into(),
                                ));
                            };
                            Ok((graph, retained_use))
                        })
                        .collect::<Result<HashMap<_, _>>>()?;
                    let publication = self
                        .load_invocation_workspace_publication(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            &physical_spec.invocation,
                            Some(retained.into()),
                            retained_uses,
                        )
                        .await?;
                    state_publications.insert(CapabilityKind::Asr, publication);
                } else if publication_route == LoadedAsrStatePublicationRoute::Parakeet {
                    let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
                    let stage_graphs = contracts
                        .iter()
                        .map(|contract| contract.stages.as_ref())
                        .collect::<Vec<_>>();
                    let physical_spec = loaded.parakeet_physical_state_spec(&stage_graphs)?;
                    let retained_contract = physical_spec.retained.as_ref().ok_or_else(|| {
                        Error::ModelLoadError(
                            "Parakeet sequence graph did not author retained recurrent state"
                                .into(),
                        )
                    })?;
                    let retained = self
                        .core_engine
                        .load_retained_tensor_state(
                            model_instance_id,
                            retained_contract,
                            self.transducer_retained_sequences(bundle_draft)?,
                        )
                        .await?;
                    let effective_context = self.config.portable_context_ceiling();
                    self.model_registry.publish_effective_context(
                        variant,
                        u64::try_from(effective_context).map_err(|_| {
                            Error::ModelLoadError(
                                "Parakeet effective context exceeds u64".into(),
                            )
                        })?,
                    )?;
                    let invocation_contract =
                        physical_spec.invocation.as_ref().ok_or_else(|| {
                            Error::ModelLoadError(
                                "Parakeet long-form graph did not author invocation predictor state"
                                    .into(),
                            )
                        })?;
                    let publication = self
                        .load_invocation_workspace_publication(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            invocation_contract,
                            Some(retained.into()),
                            parakeet_retained_uses(&contracts)?,
                        )
                        .await?;
                    state_publications.insert(CapabilityKind::Asr, publication);
                } else if publication_route
                    == LoadedAsrStatePublicationRoute::NemotronOffline
                {
                    let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
                    let stage_graphs = contracts
                        .iter()
                        .map(|contract| contract.stages.as_ref())
                        .collect::<Vec<_>>();
                    let physical_spec =
                        loaded.nemotron_offline_physical_state_spec(&stage_graphs)?;
                    // Short clips decode as rows whose predictor the executor
                    // session retains, as Parakeet's does; their decode
                    // budget is the clip's emittable labels, not a context.
                    let retained_contract = physical_spec.retained.as_ref().ok_or_else(|| {
                        Error::ModelLoadError(
                            "Nemotron sequence graph did not author retained predictor state"
                                .into(),
                        )
                    })?;
                    let retained = self
                        .core_engine
                        .load_retained_tensor_state(
                            model_instance_id,
                            retained_contract,
                            self.transducer_retained_sequences(bundle_draft)?,
                        )
                        .await?;
                    let effective_context = self.config.portable_context_ceiling();
                    self.model_registry.publish_effective_context(
                        variant,
                        u64::try_from(effective_context).map_err(|_| {
                            Error::ModelLoadError("Nemotron effective context exceeds u64".into())
                        })?,
                    )?;
                    let publication = self
                        .load_invocation_workspace_publication(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            &physical_spec.invocation,
                            Some(retained.into()),
                            nemotron_offline_retained_uses(&contracts)?,
                        )
                        .await?;
                    state_publications.insert(CapabilityKind::Asr, publication);
                } else if publication_route == LoadedAsrStatePublicationRoute::GraniteSpeech5 {
                    // Single segments decode as retained rows on managed
                    // decoder pages; long audio runs one atomic invocation
                    // per chunk on leased decoder pages of the model's full
                    // context. With the retained route off the capability
                    // offers only the atomic graph and no retained state is
                    // fitted (GRN-8).
                    if !managed_kv_backend_compiled(backend) {
                        return Err(Error::ModelLoadError(format!(
                            "loaded model {variant} requires physical ASR invocation state, but the {backend:?} build has no direct paged-attention runtime"
                        )));
                    }
                    let publication = self
                        .load_granite_speech5_state_publication(
                            variant,
                            model_instance_id,
                            bundle_draft,
                            |graphs| loaded.granite_speech5_physical_state_spec(graphs),
                        )
                        .await?;
                    state_publications.insert(CapabilityKind::Asr, publication);
                } else if publication_route == LoadedAsrStatePublicationRoute::CohereTranscribe2 {
                    if !managed_kv_backend_compiled(backend) {
                        return Err(Error::ModelLoadError(format!(
                            "loaded model {variant} requires physical ASR state, but the {backend:?} build has no direct paged-attention runtime"
                        )));
                    }
                    let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
                    let stage_graphs = contracts
                        .iter()
                        .map(|contract| contract.stages.as_ref())
                        .collect::<Vec<_>>();
                    let physical_spec =
                        loaded.cohere_transcribe2_physical_state_spec(&stage_graphs)?;
                    // As many sequences (cross-attention slots and decoder
                    // rows) as the other ASR families, never fewer than one
                    // decode batch. The self-attention pool holds one whole
                    // 512-position window per row; a piece of a long file
                    // leases its own pages.
                    let rows = self.asr_state_rows(bundle_draft)?;
                    let retained = self
                        .core_engine
                        .load_composite_retained_state(
                            model_instance_id,
                            &physical_spec.retained,
                            physical_spec.retained_static_domain,
                            Some(asr_shared_pool_tokens(
                                physical_spec.retained_max_tokens,
                                asr_minimum_tokens(variant),
                                rows.0,
                                self.core_engine.config().block_size,
                            )),
                            rows,
                            asr_minimum_tokens(variant),
                        )
                        .await?;
                    let retained_uses = contracts
                        .iter()
                        .map(|contract| {
                            let graph = stage_graph_fingerprint(&contract.stages)?;
                            let retained_use = if contract.execution_profile.mode
                                == crate::engine::ExecutionMode::Sequence
                            {
                                RetainedStateUseV2::ExternalPagedStatic
                            } else if contract.execution_profile.mode
                                == crate::engine::ExecutionMode::Atomic
                            {
                                RetainedStateUseV2::Inactive
                            } else {
                                return Err(Error::ModelLoadError(
                                    "Cohere Transcribe 2 graph has an incompatible retained-state profile"
                                        .into(),
                                ));
                            };
                            Ok((graph, retained_use))
                        })
                        .collect::<Result<HashMap<_, _>>>()?;
                    let publication = self
                        .load_invocation_workspace_publication(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            &physical_spec.invocation,
                            Some(retained.into()),
                            retained_uses,
                        )
                        .await?;
                    state_publications.insert(CapabilityKind::Asr, publication);
                } else if publication_route == LoadedAsrStatePublicationRoute::Rumble {
                    // Audio of up to 30 s decodes as a retained row on
                    // managed decoder pages; longer audio runs one atomic
                    // invocation per chunk on leased pages of one bounded
                    // sequence. With the retained route off the capability
                    // offers only the atomic graph and no retained state is
                    // fitted.
                    if !managed_kv_backend_compiled(backend) {
                        return Err(Error::ModelLoadError(format!(
                            "loaded model {variant} requires physical ASR invocation state, but the {backend:?} build has no direct paged-attention runtime"
                        )));
                    }
                    let publication = self
                        .load_rumble_state_publication(
                            variant,
                            model_instance_id,
                            bundle_draft,
                            |graphs| loaded.rumble_physical_state_spec(graphs),
                        )
                        .await?;
                    state_publications.insert(CapabilityKind::Asr, publication);
                } else if let crate::kv::InferenceStateCapability::Managed(contract) =
                    &loaded_cache
                {
                    return Err(Error::ModelLoadError(format!(
                        "loaded non-Qwen ASR model {variant} still publishes legacy managed state with {} domains",
                        contract.domains.len()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Realtime ASR: the retained session state and staging of the realtime
    /// capability.
    pub(super) async fn allocate_realtime_asr_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        // LFM3-Audio's LiveASR sessions share the arena of its other
        // capabilities (`allocate_lfm3_audio_state`).
        if self
            .adapter_registry
            .require(CapabilityKind::RealtimeAsr, variant)
            .is_ok()
            && variant.family() != crate::catalog::ModelFamily::Lfm3Audio
        {
            let contracts =
                bundle_draft.execution_contracts(CapabilityKind::RealtimeAsr)?;
            let stage_graphs = contracts
                .iter()
                .map(|contract| contract.stages.as_ref())
                .collect::<Vec<_>>();
            if variant.family() == crate::catalog::ModelFamily::Voxtral {
                if !managed_kv_backend_compiled(backend) {
                    return Err(Error::ModelLoadError(format!(
                        "loaded model {variant} requires physical realtime ASR state, but the {backend:?} build has no direct paged-attention runtime"
                    )));
                }
                let model = self
                    .model_registry
                    .get_loading_voxtral(variant)
                    .await
                    .ok_or_else(|| {
                        Error::ModelLoadError(format!(
                            "loaded Voxtral realtime ASR model {variant} is missing from the registry"
                        ))
                    })?;
                let physical_spec = model.realtime_physical_state_spec(&stage_graphs)?;
                // One planned ASR chunk per sequence, as every other
                // ASR retained-state fit guarantees.
                let retained = self
                    .core_engine
                    .load_managed_model_state(
                        model_instance_id,
                        &physical_spec.retained,
                        Some(physical_spec.retained_max_tokens),
                        asr_minimum_tokens(variant),
                        state_fit_reserve,
                        0,
                    )
                    .await?;
                let retained_uses = contracts
                    .iter()
                    .map(|contract| {
                        Ok((
                            stage_graph_fingerprint(&contract.stages)?,
                            RetainedStateUseV2::ExternalPaged,
                        ))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;
                state_publications.insert(
                    CapabilityKind::RealtimeAsr,
                    LoadedStatePublication::PhysicalV2 {
                        descriptor: physical_spec.descriptor,
                        retained: Some(retained.into()),
                        retained_uses,
                        invocation_workspace: InvocationWorkspaceRuntimeV2::default(),
                    },
                );
            } else {
                let model = self
                    .model_registry
                    .get_loading_asr(variant)
                    .await
                    .ok_or_else(|| {
                        Error::ModelLoadError(format!(
                            "loaded realtime ASR model {variant} is missing from the registry"
                        ))
                    })?;
                let physical_spec = model.realtime_physical_state_spec(&stage_graphs)?;
                let retained = self
                    .core_engine
                    .load_retained_tensor_state(
                        model_instance_id,
                        &physical_spec.retained,
                        self.realtime_asr_sequence_capacity,
                    )
                    .await?;
                let retained_uses = contracts
                    .iter()
                    .map(|contract| {
                        Ok((
                            stage_graph_fingerprint(&contract.stages)?,
                            RetainedStateUseV2::ExternalTensor,
                        ))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;
                state_publications.insert(
                    CapabilityKind::RealtimeAsr,
                    LoadedStatePublication::PhysicalV2 {
                        descriptor: physical_spec.descriptor,
                        retained: Some(retained.into()),
                        retained_uses,
                        invocation_workspace: InvocationWorkspaceRuntimeV2::default(),
                    },
                );
            }
        }
        Ok(())
    }

    /// Diarization: Sortformer's invocation state.
    pub(super) async fn allocate_diarization_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::SortformerDiarization {
            let model = self
                .model_registry
                .get_diarization(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Sortformer model {variant} is missing from the registry"
                    ))
                })?;
            let contracts =
                bundle_draft.execution_contracts(CapabilityKind::Diarization)?;
            let stage_graphs = contracts
                .iter()
                .map(|contract| contract.stages.as_ref())
                .collect::<Vec<_>>();
            let physical_spec = model.physical_state_spec(&stage_graphs)?;
            let publication = self
                .load_invocation_workspace_publication(
                    model_instance_id,
                    &contracts,
                    physical_spec.descriptor,
                    &physical_spec.invocation,
                    None,
                    HashMap::new(),
                )
                .await?;
            state_publications.insert(CapabilityKind::Diarization, publication);
        }
        Ok(())
    }

    /// LFM2.5-Audio: ASR and TTS state.
    pub(super) async fn allocate_lfm25_audio_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::Lfm25Audio {
            if !managed_kv_backend_compiled(backend) {
                return Err(Error::ModelLoadError(format!(
                    "loaded model {variant} requires physical LFM2.5 Audio invocation state, but the {backend:?} build has no direct paged-attention runtime"
                )));
            }
            let model = self
                .model_registry
                .get_loading_lfm25_audio_lease(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded LFM2.5 Audio model {variant} is missing from the registry"
                    ))
                })?;
            for capability in [
                CapabilityKind::Asr,
                CapabilityKind::Tts,
                CapabilityKind::AudioChat,
                CapabilityKind::SpeechToSpeech,
            ] {
                let remaining_automatic_state_groups = match capability {
                    CapabilityKind::Asr => 5,
                    CapabilityKind::Tts => 3,
                    CapabilityKind::AudioChat => 2,
                    CapabilityKind::SpeechToSpeech => 1,
                    _ => unreachable!("LFM2.5 Audio capability list is closed above"),
                };
                let contracts = bundle_draft.execution_contracts(capability)?;
                let stage_graphs = contracts
                    .iter()
                    .map(|contract| contract.stages.as_ref())
                    .collect::<Vec<_>>();
                if capability == CapabilityKind::Asr {
                    let physical_spec = model.retained_asr_state_spec(&stage_graphs)?;
                    let retained_max_tokens = physical_spec.retained_max_tokens;
                    let retained = self
                        .core_engine
                        .load_managed_model_state_with_portable_copies(
                            model_instance_id,
                            &physical_spec.retained,
                            Some(retained_max_tokens),
                            2,
                            self.asr_state_rows(bundle_draft)?,
                            asr_minimum_tokens(variant),
                        )
                        .await?;
                    self.model_registry.publish_effective_context(
                        variant,
                        retained.maximum_sequence_tokens(),
                    )?;
                    self.model_registry.publish_kv_storage(variant, &retained);
                    crate::runtime::rollout::validate_managed_state_plan_eligibility(
                        variant,
                        CapabilityKind::Asr,
                        retained.state_plan_v2(),
                    )?;
                    let retained_uses = contracts
                        .iter()
                        .map(|contract| {
                            let graph = stage_graph_fingerprint(&contract.stages)?;
                            let retained_use = match contract.execution_profile.mode {
                                crate::engine::ExecutionMode::Sequence => {
                                    RetainedStateUseV2::ExternalPaged
                                }
                                crate::engine::ExecutionMode::Atomic => {
                                    RetainedStateUseV2::Inactive
                                }
                                _ => {
                                    return Err(Error::ModelLoadError(
                                        "LFM2.5 Audio ASR graph has an incompatible retained-state profile"
                                            .into(),
                                    ));
                                }
                            };
                            Ok((graph, retained_use))
                        })
                        .collect::<Result<HashMap<_, _>>>()?;
                    let main_invocation = physical_spec.main_invocation.as_ref().ok_or_else(|| {
                        Error::ModelLoadError(
                            "LFM2.5 Audio ASR retained topology is missing long-form main invocation state"
                                .into(),
                        )
                    })?;
                    let publication = self
                        .load_invocation_workspace_publication_with_remaining_groups(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            main_invocation,
                            Some(retained.into()),
                            retained_uses,
                            LaterStateGroups::sharing(remaining_automatic_state_groups),
                        )
                        .await?;
                    state_publications.insert(capability, publication);
                    continue;
                }
                if capability == CapabilityKind::Tts {
                    let physical_spec = model.retained_tts_state_spec(&stage_graphs)?;
                    let retained_max_tokens = self
                        .model_registry
                        .effective_context(variant)
                        .map_or(physical_spec.retained_max_tokens, |tokens| {
                            physical_spec.retained_max_tokens.min(tokens)
                        });
                    // The ASR fit above already bound this model's
                    // retained runtime for the same contract; this call
                    // returns it without fitting again.
                    let retained = self
                        .core_engine
                        .load_managed_model_state(
                            model_instance_id,
                            &physical_spec.retained,
                            Some(retained_max_tokens),
                            0,
                            state_fit_reserve,
                            0,
                        )
                        .await?;
                    self.model_registry.publish_effective_context(
                        variant,
                        retained.maximum_sequence_tokens(),
                    )?;
                    self.model_registry.publish_kv_storage(variant, &retained);
                    crate::runtime::rollout::validate_managed_state_plan_eligibility(
                        variant,
                        CapabilityKind::Tts,
                        retained.state_plan_v2(),
                    )?;
                    let retained_uses = contracts
                        .iter()
                        .map(|contract| {
                            Ok((
                                stage_graph_fingerprint(&contract.stages)?,
                                RetainedStateUseV2::ExternalPaged,
                            ))
                        })
                        .collect::<Result<HashMap<_, _>>>()?;
                    let depthformer = physical_spec.depthformer_invocation.as_ref().ok_or_else(
                        || {
                            Error::ModelLoadError(
                                "LFM2.5 Audio TTS topology is missing Depthformer invocation state"
                                    .into(),
                            )
                        },
                    )?;
                    let publication = self
                        .load_invocation_workspace_publication_with_remaining_groups(
                            model_instance_id,
                            &contracts,
                            physical_spec.descriptor,
                            depthformer,
                            Some(retained.into()),
                            retained_uses,
                            LaterStateGroups::sharing(remaining_automatic_state_groups),
                        )
                        .await?;
                    state_publications.insert(capability, publication);
                    continue;
                }
                let mode = if capability == CapabilityKind::Asr {
                    crate::models::architectures::lfm25_audio::physical::Lfm25AudioStateMode::MainOnly
                } else {
                    crate::models::architectures::lfm25_audio::physical::Lfm25AudioStateMode::MainAndDepthformer
                };
                let physical_spec = model.physical_state_spec(mode, &stage_graphs)?;
                let publication = self
                    .load_invocation_workspace_publication_with_remaining_groups(
                        model_instance_id,
                        &contracts,
                        physical_spec.descriptor,
                        &physical_spec.invocation,
                        None,
                        HashMap::new(),
                        LaterStateGroups::sharing(remaining_automatic_state_groups),
                    )
                    .await?;
                state_publications.insert(capability, publication);
            }
        }
        Ok(())
    }

    /// LFM3-Audio: speech, transcription and voice-chat replies run as
    /// retained rows on one managed arena (the language model's paged
    /// attention and ShortConv ring, kept between quanta), fitted up to a
    /// conversation's context; long-form transcription leases one scalar
    /// invocation workspace and runs atomically.
    /// Nemotron 3.5 Transcribe rows: the family's state contract (paged KV
    /// of the six attention layers, the Mamba SSM and convolution states) in
    /// one managed arena, each row up to the model's 65,536-token context.
    /// The rows are the ASR rows ([`Self::asr_state_rows`]), not the
    /// engine's: each holds 47.6 MiB of Mamba state, and the automatic
    /// engine rows (316 retained and 8 staged on an H100) reserved about
    /// 15 GiB of it for a decode 8 rows wide. A request beyond the rows
    /// waits for one.
    pub(super) async fn allocate_nemotron_transcribe_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        use crate::models::architectures::nemotron_transcribe::decoder::state as nt_state;
        if variant.family() != crate::catalog::ModelFamily::NemotronTranscribeAsr {
            return Ok(());
        }
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires managed paged state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let model = self
            .model_registry
            .get_loading_asr(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded Nemotron 3.5 Transcribe model {variant} is missing from the registry"
                ))
            })?;
        let nemotron = model.nemotron_transcribe()?;
        let contract = nt_state::decoder_state_contract(
            nemotron.decoder().config(),
            nt_state::kv_state_dtype(backend),
            crate::models::shared::attention::paged::default_kv_page_size(),
        )?;
        let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
        let stage_graphs = contracts
            .iter()
            .map(|contract| contract.stages.as_ref())
            .collect::<Vec<_>>();
        let descriptor = nt_state::retained_state_descriptor(&contract, &stage_graphs)?;
        let context = self
            .config
            .max_sequence_length
            .explicit_tokens()
            .unwrap_or(nemotron.max_context_tokens())
            .min(nemotron.max_context_tokens());
        // The one context is the pool every row's automatic 30 s request
        // claims from (32 of them fit), so it loads as given rather than
        // pooled again per row.
        let retained = self
            .core_engine
            .load_pooled_managed_model_state_with_rows(
                model_instance_id,
                &contract,
                context,
                self.asr_state_rows(bundle_draft)?,
                asr_minimum_tokens(variant),
                state_fit_reserve,
            )
            .await?;
        self.model_registry.publish_effective_context(
            variant,
            retained.maximum_sequence_tokens().min(context as u64),
        )?;
        self.model_registry.publish_kv_storage(variant, &retained);
        crate::runtime::rollout::validate_managed_state_plan_eligibility(
            variant,
            CapabilityKind::Asr,
            retained.state_plan_v2(),
        )?;
        let retained_uses = contracts
            .iter()
            .map(|contract| {
                let retained_use = match contract.execution_profile.mode {
                    crate::engine::ExecutionMode::Sequence => RetainedStateUseV2::ExternalPaged,
                    _ => return Err(Error::ModelLoadError(
                        "Nemotron 3.5 Transcribe graph has an incompatible retained-state profile"
                            .into(),
                    )),
                };
                Ok((stage_graph_fingerprint(&contract.stages)?, retained_use))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let publication = self.load_scratch_only_workspace_publication(
            &contracts,
            descriptor,
            Some(retained.into()),
            retained_uses,
        )?;
        state_publications.insert(CapabilityKind::Asr, publication);
        Ok(())
    }

    /// SOV-Transcribe's retained rows: one managed paged-attention domain
    /// over the decoder's 30 layers (two key geometries), sized for the ASR
    /// rows; every stage leases its activations as per-row scratch.
    pub(super) async fn allocate_sov_transcribe_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        use crate::models::architectures::sov_transcribe::decoder::state as sov_state;
        if variant.family() != crate::catalog::ModelFamily::SovTranscribeAsr {
            return Ok(());
        }
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires managed paged state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let model = self
            .model_registry
            .get_loading_asr(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded SOV-Transcribe model {variant} is missing from the registry"
                ))
            })?;
        let sov = model.sov_transcribe()?;
        let contract = sov_state::decoder_state_contract(
            sov.decoder().config(),
            sov_state::kv_state_dtype(backend),
            crate::models::shared::attention::paged::default_kv_page_size(),
        )?;
        let contracts = bundle_draft.execution_contracts(CapabilityKind::Asr)?;
        let stage_graphs = contracts
            .iter()
            .map(|contract| contract.stages.as_ref())
            .collect::<Vec<_>>();
        let descriptor = sov_state::retained_state_descriptor(&contract, &stage_graphs)?;
        let context = self
            .config
            .max_sequence_length
            .explicit_tokens()
            .unwrap_or(sov.max_context_tokens())
            .min(sov.max_context_tokens());
        // The one context is the pool every row's 30 s request claims from
        // (about 850 tokens each: 60 fit), so it loads as given rather than
        // pooled again per row.
        let retained = self
            .core_engine
            .load_pooled_managed_model_state_with_rows(
                model_instance_id,
                &contract,
                context,
                self.asr_state_rows(bundle_draft)?,
                asr_minimum_tokens(variant),
                state_fit_reserve,
            )
            .await?;
        self.model_registry.publish_effective_context(
            variant,
            retained.maximum_sequence_tokens().min(context as u64),
        )?;
        self.model_registry.publish_kv_storage(variant, &retained);
        crate::runtime::rollout::validate_managed_state_plan_eligibility(
            variant,
            CapabilityKind::Asr,
            retained.state_plan_v2(),
        )?;
        let retained_uses = contracts
            .iter()
            .map(|contract| {
                let retained_use = match contract.execution_profile.mode {
                    crate::engine::ExecutionMode::Sequence => RetainedStateUseV2::ExternalPaged,
                    _ => return Err(Error::ModelLoadError(
                        "SOV-Transcribe graph has an incompatible retained-state profile"
                            .into(),
                    )),
                };
                Ok((stage_graph_fingerprint(&contract.stages)?, retained_use))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let publication = self.load_scratch_only_workspace_publication(
            &contracts,
            descriptor,
            Some(retained.into()),
            retained_uses,
        )?;
        state_publications.insert(CapabilityKind::Asr, publication);
        Ok(())
    }

    pub(super) async fn allocate_lfm3_audio_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        use crate::models::architectures::lfm3_audio::physical::Lfm3AudioWorkload;
        if variant.family() != crate::catalog::ModelFamily::Lfm3Audio {
            return Ok(());
        }
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires physical LFM3-Audio invocation state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let model = self
            .model_registry
            .get_loading_lfm25_audio_lease(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded LFM3-Audio model {variant} is missing from the registry"
                ))
            })?;
        let capabilities = [
            (CapabilityKind::Tts, Lfm3AudioWorkload::Tts),
            (CapabilityKind::Asr, Lfm3AudioWorkload::Asr),
            (CapabilityKind::AudioChat, Lfm3AudioWorkload::Conversation),
            (
                CapabilityKind::SpeechToSpeech,
                Lfm3AudioWorkload::Conversation,
            ),
            (CapabilityKind::RealtimeAsr, Lfm3AudioWorkload::LiveAsr),
        ];
        let mut plans = Vec::with_capacity(capabilities.len());
        for (capability, workload) in capabilities {
            let contracts = bundle_draft.execution_contracts(capability)?;
            let stage_graphs = contracts
                .iter()
                .map(|contract| contract.stages.as_ref())
                .collect::<Vec<_>>();
            let spec = model.lfm3_audio_retained_state_spec(workload, &stage_graphs)?;
            plans.push((capability, contracts, spec));
        }
        // Every capability binds the same arena (one contract returns the
        // bound runtime), sized for the longest row: a conversation turn.
        let logical_context = plans
            .iter()
            .map(|(_, _, spec)| spec.retained_max_tokens)
            .max();
        let mut kv_published = false;
        for (capability, contracts, spec) in plans {
            let retained = self
                .core_engine
                .load_managed_model_state_with_staged_rows(
                    model_instance_id,
                    &spec.retained,
                    logical_context,
                    self.tts_staged_rows(bundle_draft)?,
                    tts_state_minimum_tokens(variant),
                    state_fit_reserve,
                    0,
                )
                .await?;
            if !kv_published {
                self.model_registry.publish_kv_storage(variant, &retained);
                kv_published = true;
            }
            crate::runtime::rollout::validate_managed_state_plan_eligibility(
                variant,
                capability,
                retained.state_plan_v2(),
            )?;
            let retained_uses = contracts
                .iter()
                .map(|contract| {
                    let retained_use = match contract.execution_profile.mode {
                        crate::engine::ExecutionMode::Sequence
                        | crate::engine::ExecutionMode::Realtime => {
                            RetainedStateUseV2::ExternalPaged
                        }
                        crate::engine::ExecutionMode::Atomic => RetainedStateUseV2::Inactive,
                        _ => {
                            return Err(Error::ModelLoadError(
                                "LFM3-Audio graph has an incompatible retained-state profile"
                                    .into(),
                            ))
                        }
                    };
                    Ok((stage_graph_fingerprint(&contract.stages)?, retained_use))
                })
                .collect::<Result<HashMap<_, _>>>()?;
            // Long-form transcription is the one graph that leases the
            // language model's state for an atomic invocation.
            let publication = match spec.main_invocation.as_ref() {
                Some(main_invocation) => {
                    self.load_invocation_workspace_publication_with_remaining_groups(
                        model_instance_id,
                        &contracts,
                        spec.descriptor,
                        main_invocation,
                        Some(retained.into()),
                        retained_uses,
                        LaterStateGroups::sharing(1),
                    )
                    .await?
                }
                None => self.load_scratch_only_workspace_publication(
                    &contracts,
                    spec.descriptor,
                    Some(retained.into()),
                    retained_uses,
                )?,
            };
            state_publications.insert(capability, publication);
        }
        Ok(())
    }

    /// Qwen3-TTS: retained talker state and the code-predictor workspace.
    pub(super) async fn allocate_qwen_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::Qwen3Tts {
            let model = self
                .model_registry
                .get_qwen_tts(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Qwen3 TTS model {variant} is missing from the registry"
                    ))
                })?;
            // Plan both capabilities first: the retained fit and each
            // predictor fit must leave room for the predictor workspaces
            // loaded after them.
            let mut planned = Vec::with_capacity(2);
            for capability in [CapabilityKind::Tts, CapabilityKind::StreamingTts] {
                if self.adapter_registry.require(capability, variant).is_err() {
                    continue;
                }
                let contracts = bundle_draft.execution_contracts(capability)?;
                let stage_graphs = contracts
                    .iter()
                    .map(|contract| contract.stages.as_ref())
                    .collect::<Vec<_>>();
                let physical_spec = model.physical_state_spec(&stage_graphs)?;
                // At its context floor, if it has a context axis.
                let floor = physical_spec
                    .descriptor
                    .capacity_axis_bounds(StateCapacityAxis::DecoderContext)
                    .map(|(minimum, _)| minimum);
                let predictor_bytes = invocation_state_bytes(
                    &physical_spec.descriptor,
                    &physical_spec.predictor_contract,
                    &contracts,
                    floor,
                )?;
                planned.push((capability, contracts, physical_spec, predictor_bytes));
            }
            let mut later_predictor_bytes = planned
                .iter()
                .try_fold(0_u64, |total, (.., bytes)| total.checked_add(*bytes))
                .ok_or_else(|| {
                    Error::ModelLoadError("Qwen3-TTS state byte plan overflow".into())
                })?;
            let mut remaining_groups = u64::try_from(planned.len()).unwrap_or(u64::MAX);
            for (capability, contracts, physical_spec, predictor_bytes) in planned {
                if !managed_kv_backend_compiled(backend) {
                    return Err(Error::ModelLoadError(format!(
                        "loaded model {variant} requires physical TTS state, but the {backend:?} build has no direct paged-attention runtime"
                    )));
                }
                let retained_max_tokens = self
                    .model_registry
                    .effective_context(variant)
                    .map_or(physical_spec.retained_max_tokens, |tokens| {
                        physical_spec.retained_max_tokens.min(tokens)
                    });
                // Both capabilities bind one retained arena: the first call
                // fits it, leaving both predictor workspaces free; the second
                // gets the bound runtime back.
                let retained = self
                    .core_engine
                    .load_managed_model_state_with_staged_rows(
                        model_instance_id,
                        &physical_spec.retained,
                        Some(retained_max_tokens),
                        self.tts_staged_rows(bundle_draft)?,
                        tts_state_minimum_tokens(variant),
                        state_fit_reserve,
                        later_predictor_bytes,
                    )
                    .await?;
                // This capability's predictor is fitted next; only the ones
                // after it stay held back.
                later_predictor_bytes = later_predictor_bytes.saturating_sub(predictor_bytes);
                // Each request reserves the encoder memory it creates
                // (prefill workspace), so the rows are not also pending.
                self.core_engine
                    .price_tensor_rows_with_requests(model_instance_id)
                    .await?;
                self.model_registry.publish_effective_context(
                    variant,
                    retained.maximum_sequence_tokens(),
                )?;
                self.model_registry.publish_kv_storage(variant, &retained);
                crate::runtime::rollout::validate_managed_state_plan_eligibility(
                    variant,
                    capability,
                    retained.state_plan_v2(),
                )?;
                let retained_uses = contracts
                    .iter()
                    .map(|contract| {
                        let graph = stage_graph_fingerprint(&contract.stages)?;
                        let retained_use = match contract.execution_profile.cache_mode {
                            CacheMode::ExternalPaged
                                if contract.execution_profile.cache_namespace.is_some()
                                    && contract.execution_profile.kv_dtype != "none" =>
                            {
                                RetainedStateUseV2::ExternalPaged
                            }
                            CacheMode::None
                                if contract.execution_profile.cache_namespace.is_none()
                                    && contract.execution_profile.kv_dtype == "none" =>
                            {
                                RetainedStateUseV2::Inactive
                            }
                            _ => {
                                return Err(Error::ModelLoadError(
                                    "Qwen3 TTS retained-state graph has an incompatible cache profile"
                                        .to_string(),
                                ));
                            }
                        };
                        Ok((graph, retained_use))
                    })
                    .collect::<Result<HashMap<_, _>>>()?;
                let publication = self
                    .load_invocation_workspace_publication_with_remaining_groups(
                        model_instance_id,
                        &contracts,
                        physical_spec.descriptor,
                        &physical_spec.predictor_contract,
                        Some(retained.into()),
                        retained_uses,
                        LaterStateGroups {
                            remaining: remaining_groups,
                            minimum_bytes: later_predictor_bytes,
                        },
                    )
                    .await?;
                remaining_groups = remaining_groups.saturating_sub(1);
                state_publications.insert(capability, publication);
            }
        }
        Ok(())
    }

    /// VibeVoice TTS: retained and invocation state.
    pub(super) async fn allocate_vibevoice_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::VibeVoiceTts {
            if !managed_kv_backend_compiled(backend) {
                return Err(Error::ModelLoadError(format!(
                    "loaded model {variant} requires physical TTS invocation state, but the {backend:?} build has no direct paged-attention runtime"
                )));
            }
            let model = self
                .model_registry
                .get_loading_vibevoice_tts(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded VibeVoice TTS model {variant} is missing from the registry"
                    ))
                })?;
            let contracts = bundle_draft.execution_contracts(CapabilityKind::Tts)?;
            let stage_graphs = contracts
                .iter()
                .map(|contract| contract.stages.as_ref())
                .collect::<Vec<_>>();
            let physical_spec = model.physical_state_spec(&stage_graphs)?;
            let retained_contract = physical_spec.retained.as_ref().ok_or_else(|| {
                Error::ModelLoadError(
                    "VibeVoice TTS normal graph did not publish retained state".into(),
                )
            })?;
            let retained_max_tokens = physical_spec.retained_max_tokens;
            let retained = self
                .core_engine
                .load_managed_model_state_with_staged_rows(
                    model_instance_id,
                    retained_contract,
                    retained_max_tokens,
                    self.tts_staged_rows(bundle_draft)?,
                    tts_state_minimum_tokens(variant),
                    state_fit_reserve,
                    0,
                )
                .await?;
            self.model_registry.publish_effective_context(
                variant,
                retained.maximum_sequence_tokens(),
            )?;
            self.model_registry.publish_kv_storage(variant, &retained);
            crate::runtime::rollout::validate_managed_state_plan_eligibility(
                variant,
                CapabilityKind::Tts,
                retained.state_plan_v2(),
            )?;
            let retained_uses = contracts
                .iter()
                .map(|contract| {
                    let graph = stage_graph_fingerprint(&contract.stages)?;
                    let retained_use = match contract.execution_profile.cache_mode {
                        CacheMode::ExternalPaged => RetainedStateUseV2::ExternalPaged,
                        CacheMode::None => RetainedStateUseV2::Inactive,
                    };
                    Ok((graph, retained_use))
                })
                .collect::<Result<HashMap<_, _>>>()?;
            let publication = self
                .load_invocation_workspace_publication(
                    model_instance_id,
                    &contracts,
                    physical_spec.descriptor,
                    &physical_spec.invocation,
                    Some(retained.into()),
                    retained_uses,
                )
                .await?;
            state_publications.insert(CapabilityKind::Tts, publication);
        }
        Ok(())
    }

    /// Fish S2 TTS: retained and invocation state.
    pub(super) async fn allocate_fish_s2_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::FishS2Tts {
            if !managed_kv_backend_compiled(backend) {
                return Err(Error::ModelLoadError(format!(
                    "loaded model {variant} requires physical TTS invocation state, but the {backend:?} build has no direct paged-attention runtime"
                )));
            }
            let model = self
                .model_registry
                .get_loading_fish_s2_tts(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Fish S2 TTS model {variant} is missing from the registry"
                    ))
                })?;
            let headroom = match self.coordinator.resource_authority().planning_headroom_bytes(backend)? {
                ResourceAmount::Known(bytes) => Some(bytes),
                _ => None,
            };
            let native_batching = match crate::env::value("IZWI_FISH_NATIVE_BATCHING") {
                Some(value) => izwi_env::parse_bool("IZWI_FISH_NATIVE_BATCHING", &value)
                    .map_err(|error| Error::ConfigError(error.to_string()))?,
                None => crate::runtime::fish_capacity::fish_native_batching_default(backend),
            };
            // Automatic staged rows are sized for tensor-width launches. Fish
            // fits its own autoregressive width (no tensor arena backs its
            // transactions), so it reads an automatic limit as automatic.
            let fish_limits = if self.core_engine.config().automatic_row_limits.staged_transactions {
                std::borrow::Cow::Owned(crate::config::EngineConfig { max_staged_transactions: 0, ..self.config.clone() })
            } else {
                std::borrow::Cow::Borrowed(&self.config)
            };
            let capacity = crate::runtime::fish_capacity::ResolvedFishServingCapacity::resolve(
                model.config(), &fish_limits, headroom, native_batching,
                model.state_element_bytes(),
            )?;
            tracing::info!(?capacity, ?backend, "Sealing Fish serving capacity; device throughput qualification is separate");
            bundle_draft.seal_fish_capacity(capacity.clone())?;
            state_publications.extend(self.load_fish_s2_state_publications(
                variant, model_instance_id, bundle_draft,
                self.config.max_sequence_length.explicit_tokens().unwrap_or(model.config().max_seq_len).min(model.config().max_seq_len),
                &capacity,
                |graphs| model.physical_state_spec(graphs),
            ).await?);
        }
        Ok(())
    }
    /// Audio8 TTS: retained and invocation state.
    ///
    /// Boxed, and resolved without a future for every other family: the load
    /// awaits each family's allocation in turn, and inline this one's future
    /// would be a temporary in the load's poll frame under every model's
    /// load, deep enough to take a debug build past a 2 MiB thread stack.
    pub(super) fn allocate_audio8_tts_state<'a>(
        &'a self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        bundle_draft: &'a LoadedModelBundleDraft,
        state_publications: &'a mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> futures::future::BoxFuture<'a, Result<()>> {
        if variant.family() != crate::catalog::ModelFamily::Audio8Tts {
            return Box::pin(std::future::ready(Ok(())));
        }
        Box::pin(self.allocate_audio8_tts_state_inline(
            variant,
            model_instance_id,
            backend,
            bundle_draft,
            state_publications,
        ))
    }

    async fn allocate_audio8_tts_state_inline(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::Audio8Tts {
            if !managed_kv_backend_compiled(backend) {
                return Err(Error::ModelLoadError(format!(
                    "loaded model {variant} requires physical TTS invocation state, but the {backend:?} build has no direct paged-attention runtime"
                )));
            }
            let model = self
                .model_registry
                .get_loading_audio8_tts(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Audio8 TTS model {variant} is missing from the registry"
                    ))
                })?;
            let headroom = match self.coordinator.resource_authority().planning_headroom_bytes(backend)? {
                ResourceAmount::Known(bytes) => Some(bytes),
                _ => None,
            };
            let native_batching = match crate::env::value("IZWI_AUDIO8_NATIVE_BATCHING") {
                Some(value) => izwi_env::parse_bool("IZWI_AUDIO8_NATIVE_BATCHING", &value)
                    .map_err(|error| Error::ConfigError(error.to_string()))?,
                None => crate::runtime::audio8_capacity::audio8_native_batching_default(backend),
            };
            // Automatic staged rows are sized for tensor-width launches. Audio8
            // fits its own autoregressive width (no tensor arena backs its
            // transactions), so it reads an automatic limit as automatic.
            let row_limits = if self.core_engine.config().automatic_row_limits.staged_transactions {
                std::borrow::Cow::Owned(crate::config::EngineConfig { max_staged_transactions: 0, ..self.config.clone() })
            } else {
                std::borrow::Cow::Borrowed(&self.config)
            };
            let capacity = crate::runtime::audio8_capacity::Audio8ServingCapacity::resolve(
                model.config(), &row_limits, headroom, native_batching,
                model.state_element_bytes(),
            )?;
            tracing::info!(?capacity, ?backend, "Sealing Audio8 serving capacity; device throughput qualification is separate");
            bundle_draft.seal_fish_capacity(capacity.clone())?;
            state_publications.extend(self.load_audio8_state_publications(
                variant, model_instance_id, bundle_draft,
                self.config.max_sequence_length.explicit_tokens().unwrap_or(model.config().max_seq_len).min(model.config().max_seq_len),
                &capacity,
                |graphs| model.physical_state_spec(graphs),
            ).await?);
        }
        Ok(())
    }

    /// Fish Audio Drama 3 (§7.2–7.3): its own capacity, sealed into its
    /// adapter through Fish S2's interface; one retained state of four
    /// transactional domains (the trunk's and the tower's KV, the DeltaNet's
    /// recurrent and conv tensors), fitted once and shared by both
    /// capabilities; and per capability the descriptor of its stage graphs,
    /// whose span and decode stages lease scratch per row.
    pub(super) async fn allocate_fish_drama3_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() != crate::catalog::ModelFamily::FishDrama3Tts {
            return Ok(());
        }
        let model = self
            .model_registry
            .get_loading_fish_drama3_tts(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded Fish Audio Drama 3 model {variant} is missing from the registry"
                ))
            })?;
        let capacity =
            self.resolve_fish_drama3_capacity(&model, variant, backend, state_fit_reserve)?;
        tracing::info!(
            rows = capacity.rows,
            row_bytes = capacity.row_bytes,
            ?backend,
            "Sealing Fish Audio Drama 3 serving capacity"
        );
        bundle_draft.seal_fish_capacity(capacity.serving())?;
        let (contract, retained) = self
            .allocate_fish_drama3_retained_state(
                variant,
                model_instance_id,
                backend,
                &model,
                &capacity,
                state_fit_reserve,
            )
            .await?;
        for capability in [CapabilityKind::Tts, CapabilityKind::StreamingTts] {
            let contracts = bundle_draft.execution_contracts(capability)?;
            let stage_graphs = contracts
                .iter()
                .map(|contract| contract.stages.as_ref())
                .collect::<Vec<_>>();
            let descriptor = crate::models::architectures::fish_drama3::physical::state_descriptor(
                &contract,
                &capacity.workspace,
                &stage_graphs,
            )?;
            let retained_uses = contracts
                .iter()
                .map(|contract| {
                    Ok((
                        stage_graph_fingerprint(&contract.stages)?,
                        RetainedStateUseV2::ExternalPaged,
                    ))
                })
                .collect::<Result<HashMap<_, _>>>()?;
            let publication = self.load_scratch_only_workspace_publication(
                &contracts,
                descriptor,
                Some(retained.clone().into()),
                retained_uses,
            )?;
            state_publications.insert(capability, publication);
        }
        Ok(())
    }

    /// The rows a Drama 3 load seals on `backend`, from the planning
    /// headroom its weights left, less the reserve its state fit keeps.
    pub(super) fn resolve_fish_drama3_capacity(
        &self,
        model: &crate::models::architectures::fish_drama3::FishDrama3Model,
        variant: ModelVariant,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
    ) -> Result<crate::runtime::fish_drama3_capacity::ResolvedFishDrama3Capacity> {
        use crate::runtime::fish_drama3_capacity::{
            native_batching_from_env, FishDrama3RowCeilings, ResolvedFishDrama3Capacity,
        };
        let authority = self.coordinator.resource_authority();
        let headroom = match authority.planning_headroom_bytes(backend)? {
            ResourceAmount::Known(bytes) => Some(bytes),
            ResourceAmount::Unknown => None,
        };
        let configured =
            portable_context_reserve_bytes(variant, self.config.portable_context_reserve_bytes);
        let mut reserve = match state_fit_reserve {
            StateFitReserve::MeasuredUntracked => {
                authority.state_safety_reserve_bytes(backend, configured)
            }
            StateFitReserve::Configured => configured,
        };
        if backend == BackendKind::Cuda {
            reserve =
                reserve.max(self.core_engine.config().cuda_context_reserve_bytes(
                    authority.snapshot().physical.capacity.device_bytes,
                ));
        }
        let core = self.core_engine.config();
        let context = self
            .config
            .max_sequence_length
            .explicit_tokens()
            .unwrap_or(model.max_positions())
            .min(model.max_positions());
        ResolvedFishDrama3Capacity::resolve_loaded(
            model,
            backend,
            Some(context),
            FishDrama3RowCeilings {
                retained: core.max_retained_sequences,
                staged: core.max_staged_transactions,
                batch: self.config.max_batch_size.fixed_rows(),
            },
            headroom,
            reserve,
            native_batching_from_env()?,
        )
    }

    /// The retained state of `capacity`'s rows: the family's contract fitted
    /// by the managed state (live memory above one worst-case request a
    /// row, keeping `state_fit_reserve`), its context published, its plan
    /// checked against the validated provider routes. Every arena it binds
    /// books into the ledger with the model's lease.
    pub(super) async fn allocate_fish_drama3_retained_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        model: &crate::models::architectures::fish_drama3::FishDrama3Model,
        capacity: &crate::runtime::fish_drama3_capacity::ResolvedFishDrama3Capacity,
        state_fit_reserve: StateFitReserve,
    ) -> Result<(
        InferenceStateContract,
        Arc<crate::engine::ManagedKvModelRuntime>,
    )> {
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires managed paged state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let contract = crate::models::architectures::fish_drama3::physical::state_contract(
            model.config(),
            capacity.kv_dtype,
            crate::models::shared::attention::paged::default_kv_page_size(),
        )?;
        let positions = capacity.positions();
        let retained = self
            .core_engine
            .load_managed_model_state_with_rows(
                model_instance_id,
                &contract,
                Some(positions),
                (capacity.rows, capacity.rows),
                tts_state_minimum_tokens(variant),
                state_fit_reserve,
            )
            .await?;
        self.model_registry.publish_effective_context(
            variant,
            retained.maximum_sequence_tokens().min(positions as u64),
        )?;
        self.model_registry.publish_kv_storage(variant, &retained);
        crate::runtime::rollout::validate_managed_state_plan_eligibility(
            variant,
            CapabilityKind::Tts,
            retained.state_plan_v2(),
        )?;
        Ok((contract, retained))
    }

    /// Voxtral TTS: retained and invocation state.
    pub(super) async fn allocate_voxtral_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::VoxtralTts {
            if !managed_kv_backend_compiled(backend) {
                return Err(Error::ModelLoadError(format!(
                    "loaded model {variant} requires physical TTS invocation state, but the {backend:?} build has no direct paged-attention runtime"
                )));
            }
            let model = self
                .model_registry
                .get_loading_voxtral_tts(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Voxtral TTS model {variant} is missing from the registry"
                    ))
                })?;
            let contracts = bundle_draft.execution_contracts(CapabilityKind::Tts)?;
            let stage_graphs = contracts
                .iter()
                .map(|contract| contract.stages.as_ref())
                .collect::<Vec<_>>();
            let physical_spec = model.physical_state_spec(&stage_graphs)?;
            // The engine route runs the LM on retained paged K/V (one
            // context per request, shared by prefill and decode).
            let retained = self
                .core_engine
                .load_managed_model_state_with_staged_rows(
                    model_instance_id,
                    &physical_spec.retained,
                    Some(physical_spec.retained_max_tokens),
                    self.tts_staged_rows(bundle_draft)?,
                    tts_state_minimum_tokens(variant),
                    state_fit_reserve,
                    0,
                )
                .await?;
            self.model_registry.publish_effective_context(
                variant,
                retained.maximum_sequence_tokens(),
            )?;
            self.model_registry.publish_kv_storage(variant, &retained);
            crate::runtime::rollout::validate_managed_state_plan_eligibility(
                variant,
                CapabilityKind::Tts,
                retained.state_plan_v2(),
            )?;
            let retained_uses = contracts
                .iter()
                .map(|contract| {
                    Ok((
                        stage_graph_fingerprint(&contract.stages)?,
                        RetainedStateUseV2::ExternalPaged,
                    ))
                })
                .collect::<Result<HashMap<_, _>>>()?;
            // Stages keep only scratch; no stage owns K/V of its own.
            let publication = self.load_scratch_only_workspace_publication(
                &contracts,
                physical_spec.descriptor,
                Some(retained.into()),
                retained_uses,
            )?;
            state_publications.insert(CapabilityKind::Tts, publication);
        }
        Ok(())
    }

    /// Chatterbox TTS: T3's two retained guidance branches, with per-stage
    /// scratch for the rest.
    pub(super) async fn allocate_chatterbox_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() != crate::catalog::ModelFamily::ChatterboxTts {
            return Ok(());
        }
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires physical TTS state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let model = self
            .model_registry
            .get_loading_chatterbox_tts(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded Chatterbox model {variant} is missing from the registry"
                ))
            })?;
        let contracts = bundle_draft.execution_contracts(CapabilityKind::Tts)?;
        let stage_graphs = contracts
            .iter()
            .map(|contract| contract.stages.as_ref())
            .collect::<Vec<_>>();
        let physical_spec = model.physical_state_spec(&stage_graphs)?;
        let retained = self
            .core_engine
            .load_managed_model_state_with_staged_rows(
                model_instance_id,
                &physical_spec.retained,
                Some(physical_spec.retained_max_tokens),
                self.tts_staged_rows(bundle_draft)?,
                tts_state_minimum_tokens(variant),
                state_fit_reserve,
                0,
            )
            .await?;
        self.model_registry
            .publish_effective_context(variant, retained.maximum_sequence_tokens())?;
        self.model_registry.publish_kv_storage(variant, &retained);
        crate::runtime::rollout::validate_managed_state_plan_eligibility(
            variant,
            CapabilityKind::Tts,
            retained.state_plan_v2(),
        )?;
        let retained_uses = contracts
            .iter()
            .map(|contract| {
                Ok((
                    stage_graph_fingerprint(&contract.stages)?,
                    RetainedStateUseV2::ExternalPaged,
                ))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let publication = self.load_scratch_only_workspace_publication(
            &contracts,
            physical_spec.descriptor,
            Some(retained.into()),
            retained_uses,
        )?;
        state_publications.insert(CapabilityKind::Tts, publication);
        Ok(())
    }

    /// Maya1 TTS: the decoder's retained pages, with per-stage scratch for
    /// the SNAC windows.
    pub(super) async fn allocate_maya1_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() != crate::catalog::ModelFamily::Maya1Tts {
            return Ok(());
        }
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires physical TTS state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let model = self
            .model_registry
            .get_loading_maya1_tts(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded Maya1 model {variant} is missing from the registry"
                ))
            })?;
        let contracts = bundle_draft.execution_contracts(CapabilityKind::Tts)?;
        let stage_graphs = contracts
            .iter()
            .map(|contract| contract.stages.as_ref())
            .collect::<Vec<_>>();
        let physical_spec = model.physical_state_spec(&stage_graphs)?;
        let retained = self
            .core_engine
            .load_managed_model_state_with_staged_rows(
                model_instance_id,
                &physical_spec.retained,
                Some(physical_spec.retained_max_tokens),
                self.tts_staged_rows(bundle_draft)?,
                tts_state_minimum_tokens(variant),
                state_fit_reserve,
                0,
            )
            .await?;
        self.model_registry
            .publish_effective_context(variant, retained.maximum_sequence_tokens())?;
        self.model_registry.publish_kv_storage(variant, &retained);
        crate::runtime::rollout::validate_managed_state_plan_eligibility(
            variant,
            CapabilityKind::Tts,
            retained.state_plan_v2(),
        )?;
        let retained_uses = contracts
            .iter()
            .map(|contract| {
                Ok((
                    stage_graph_fingerprint(&contract.stages)?,
                    RetainedStateUseV2::ExternalPaged,
                ))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let publication = self.load_scratch_only_workspace_publication(
            &contracts,
            physical_spec.descriptor,
            Some(retained.into()),
            retained_uses,
        )?;
        state_publications.insert(CapabilityKind::Tts, publication);
        Ok(())
    }

    /// Ming TTS: the decoder's retained pages, with per-stage scratch for
    /// the SNAC windows.
    pub(super) async fn allocate_ming_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() != crate::catalog::ModelFamily::MingTts {
            return Ok(());
        }
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires physical TTS state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let model = self
            .model_registry
            .get_loading_ming_tts(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded Ming model {variant} is missing from the registry"
                ))
            })?;
        let contracts = bundle_draft.execution_contracts(CapabilityKind::Tts)?;
        let stage_graphs = contracts
            .iter()
            .map(|contract| contract.stages.as_ref())
            .collect::<Vec<_>>();
        let physical_spec = model.physical_state_spec(&stage_graphs)?;
        let retained = self
            .core_engine
            .load_managed_model_state_with_staged_rows(
                model_instance_id,
                &physical_spec.retained,
                Some(physical_spec.retained_max_tokens),
                self.tts_staged_rows(bundle_draft)?,
                tts_state_minimum_tokens(variant),
                state_fit_reserve,
                0,
            )
            .await?;
        self.model_registry
            .publish_effective_context(variant, retained.maximum_sequence_tokens())?;
        self.model_registry.publish_kv_storage(variant, &retained);
        crate::runtime::rollout::validate_managed_state_plan_eligibility(
            variant,
            CapabilityKind::Tts,
            retained.state_plan_v2(),
        )?;
        let retained_uses = contracts
            .iter()
            .map(|contract| {
                Ok((
                    stage_graph_fingerprint(&contract.stages)?,
                    RetainedStateUseV2::ExternalPaged,
                ))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let publication = self.load_scratch_only_workspace_publication(
            &contracts,
            physical_spec.descriptor,
            Some(retained.into()),
            retained_uses,
        )?;
        state_publications.insert(CapabilityKind::Tts, publication);
        Ok(())
    }

    /// Maya 2 Native TTS: the backbone's retained pages, with per-stage
    /// scratch for the depth decoder and the Mimi windows.
    pub(super) async fn allocate_maya2_tts_state(
        &self,
        variant: ModelVariant,
        model_instance_id: ModelInstanceId,
        backend: BackendKind,
        state_fit_reserve: StateFitReserve,
        bundle_draft: &LoadedModelBundleDraft,
        state_publications: &mut HashMap<CapabilityKind, LoadedStatePublication>,
    ) -> Result<()> {
        if variant.family() != crate::catalog::ModelFamily::Maya2Tts {
            return Ok(());
        }
        if !managed_kv_backend_compiled(backend) {
            return Err(Error::ModelLoadError(format!(
                "loaded model {variant} requires physical TTS state, but the {backend:?} build has no direct paged-attention runtime"
            )));
        }
        let model = self
            .model_registry
            .get_loading_maya2_tts(variant)
            .await
            .ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "loaded Maya2 model {variant} is missing from the registry"
                ))
            })?;
        let contracts = bundle_draft.execution_contracts(CapabilityKind::Tts)?;
        let stage_graphs = contracts
            .iter()
            .map(|contract| contract.stages.as_ref())
            .collect::<Vec<_>>();
        let physical_spec = model.physical_state_spec(&stage_graphs)?;
        let retained = self
            .core_engine
            .load_managed_model_state_with_staged_rows(
                model_instance_id,
                &physical_spec.retained,
                Some(physical_spec.retained_max_tokens),
                self.tts_staged_rows(bundle_draft)?,
                tts_state_minimum_tokens(variant),
                state_fit_reserve,
                0,
            )
            .await?;
        self.model_registry
            .publish_effective_context(variant, retained.maximum_sequence_tokens())?;
        self.model_registry.publish_kv_storage(variant, &retained);
        crate::runtime::rollout::validate_managed_state_plan_eligibility(
            variant,
            CapabilityKind::Tts,
            retained.state_plan_v2(),
        )?;
        let retained_uses = contracts
            .iter()
            .map(|contract| {
                Ok((
                    stage_graph_fingerprint(&contract.stages)?,
                    RetainedStateUseV2::ExternalPaged,
                ))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let publication = self.load_scratch_only_workspace_publication(
            &contracts,
            physical_spec.descriptor,
            Some(retained.into()),
            retained_uses,
        )?;
        state_publications.insert(CapabilityKind::Tts, publication);
        Ok(())
    }

    /// Kokoro: the stateless static TTS publication.
    pub(super) async fn allocate_kokoro_tts_state(
        &self,
        variant: ModelVariant,
    ) -> Result<()> {
        if variant.family() == crate::catalog::ModelFamily::KokoroTts {
            let model = self
                .model_registry
                .get_loading_kokoro(variant)
                .await
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "loaded Kokoro TTS model {variant} is missing from the registry"
                    ))
                })?;
            let effective_context = kokoro_effective_context_tokens(
                model.config().context_length(),
                self.config.portable_context_ceiling(),
            )?;
            self.model_registry
                .publish_effective_context(variant, effective_context)?;
        }
        Ok(())
    }
}
