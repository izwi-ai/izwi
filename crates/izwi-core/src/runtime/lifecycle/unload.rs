use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use futures::FutureExt;
use tokio::sync::oneshot;

use crate::audio::AudioCodec;
use crate::catalog::ModelFamily;
use crate::error::{Error, Result};
use crate::model::ModelVariant;
use crate::runtime::lifecycle::controller::ModelLifecycleController;
use crate::runtime::lifecycle::load::now_unix_millis;
use crate::runtime::service::RuntimeService;
use tracing::{debug, info};

/// How often the idle keep-alive reaper scans residents.
const IDLE_MODEL_REAP_INTERVAL_SECS: u64 = 30;

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        return (*message).to_string();
    }
    if let Some(message) = payload.downcast_ref::<String>() {
        return message.clone();
    }
    "unknown model lifecycle panic".to_string()
}

impl ModelLifecycleController {
    async fn release_resident_slot_and_refresh_capacity(&self, variant: ModelVariant) {
        self.remove_resident_slot(variant);
        // Candle frees a released Metal buffer only when the device next
        // synchronizes. The slot was the last owner of the model's weights
        // and state, so without one they stay allocated, and in the live
        // sample the next load is admitted against, until some later request
        // or load happens to synchronize (measured: Parakeet kept 1.3 GB,
        // Granite Speech 6.5 GB). Only buffers nothing holds are freed, so
        // other residents are untouched. On CUDA the synchronization lets the
        // memory pool take the model's frees back, and the pool then returns
        // its idle pages to the driver; without that it kept them for good
        // (24 GB after one Maya1 load, 45.7 GB after 26 loads). The graph
        // pool is trimmed only once nothing else is resident: a resident
        // model's graphs would map their trimmed pages again, which their
        // cache charges against the bytes priced for it.
        let drained = self.authoritative_resident_variants().is_empty()
            && self.model_manager.resident_variants().await.is_empty();
        match self.core_engine.release_idle_worker_memory(drained).await {
            Ok(Some(release)) => {
                let [pool_before, pool_after] = release.default_pool;
                info!(
                    model = %variant,
                    released_bytes = release.released_bytes(),
                    pool_reserved_before_bytes = pool_before.reserved,
                    pool_reserved_bytes = pool_after.reserved,
                    pool_used_bytes = pool_after.used,
                    graph_pool_reserved_before_bytes =
                        release.graph_pool.map(|[before, _]| before.reserved),
                    graph_pool_reserved_bytes = release.graph_pool.map(|[_, after]| after.reserved),
                    graph_pool_used_bytes = release.graph_pool.map(|[_, after]| after.used),
                    "Returned an unloaded model's idle CUDA memory to the driver"
                );
            }
            Ok(None) => {}
            Err(error) => tracing::warn!(
                model = %variant,
                %error,
                "Synchronizing the device to release an unloaded model's buffers failed"
            ),
        }
        let physical = self
            .coordinator
            .resource_authority()
            .refresh_physical_capacity_after_release();
        tracing::debug!(
            model = %variant,
            source = ?physical.source,
            available = ?physical.available,
            capacity = ?physical.capacity,
            "Refreshed physical capacity after model release"
        );
    }

    async fn remove_registry_and_auxiliary_state(&self, variant: ModelVariant) {
        #[cfg(test)]
        self.wait_at_unload_test_barrier().await;
        #[cfg(test)]
        self.maybe_panic_during_unload_cleanup();

        match variant.family() {
            ModelFamily::ParakeetAsr
            | ModelFamily::WhisperAsr
            | ModelFamily::Qwen3Asr
            | ModelFamily::VibeVoiceAsr
            | ModelFamily::NemotronAsr
            | ModelFamily::GraniteSpeechAsr
            | ModelFamily::GraniteSpeech5Asr
            | ModelFamily::RumbleAsr
            | ModelFamily::CohereTranscribe2Asr
            | ModelFamily::NemotronTranscribeAsr
            | ModelFamily::SovTranscribeAsr
            | ModelFamily::Qwen3ForcedAligner => {
                self.model_registry.unload_asr(variant).await;
            }
            ModelFamily::SortformerDiarization => {
                self.model_registry.unload_diarization(variant).await;
            }
            ModelFamily::Qwen3Chat
            | ModelFamily::Qwen3MoeChat
            | ModelFamily::Qwen35Chat
            | ModelFamily::Qwen35MoeChat
            | ModelFamily::Qwen38Chat
            | ModelFamily::Lfm2Chat
            | ModelFamily::Lfm3Chat
            | ModelFamily::Gemma3Chat
            | ModelFamily::Inkling2Chat
            | ModelFamily::SovOmniChat
            | ModelFamily::Qwen4Chat => {
                self.model_registry.unload_chat(variant).await;
            }
            ModelFamily::Voxtral => {
                self.model_registry.unload_voxtral(variant).await;
            }
            ModelFamily::Lfm25Audio | ModelFamily::Lfm3Audio => {
                self.model_registry.unload_audio_chat(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::Qwen3Tts => {
                self.model_registry.unload_qwen_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::KokoroTts => {
                self.model_registry.unload_kokoro(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::VoxtralTts => {
                self.model_registry.unload_voxtral_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::VibeVoiceTts => {
                self.model_registry.unload_vibevoice_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::FishS2Tts => {
                self.model_registry.unload_fish_s2_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::Audio8Tts => {
                self.model_registry.unload_audio8_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::ChatterboxTts => {
                self.model_registry.unload_chatterbox_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::Maya1Tts => {
                self.model_registry.unload_maya1_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::MingTts => {
                self.model_registry.unload_ming_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::Maya2Tts => {
                self.model_registry.unload_maya2_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::FishDrama3Tts => {
                self.model_registry.unload_fish_drama3_tts(variant).await;
                self.clear_active_tts_variant(variant).await;
            }
            ModelFamily::Tokenizer => {
                let mut tokenizer_guard = self.tokenizer.write().await;
                *tokenizer_guard = None;
                drop(tokenizer_guard);
                let mut codec_guard = self.codec.write().await;
                *codec_guard = AudioCodec::new();
            }
        }
        self.model_registry.clear_effective_context(variant);
        self.model_registry.clear_weight_residency(variant);
    }

    async fn purge_executor_model_cache(&self, variant: ModelVariant) -> Result<()> {
        let release = self.core_engine.purge_model_cache(variant).await;
        if matches!(
            variant.family(),
            ModelFamily::Qwen35Chat | ModelFamily::Qwen38Chat
        ) && !release.confirmed
        {
            return Err(Error::InferenceError(format!(
                "Qwen hybrid chat cache purge was not confirmed before unloading {variant}"
            )));
        }
        Ok(())
    }

    pub(super) async fn rollback_model_locked(&self, variant: ModelVariant) -> Result<()> {
        let model_instance = self.resident_instance_id(variant);
        let _ = self.core_engine.abort_requests_for_variant(variant).await;
        self.purge_executor_model_cache(variant).await?;
        if let Some(model_instance) = model_instance {
            self.retire_loaded_model_bundle(variant, model_instance)?;
            self.core_engine
                .unload_managed_model_cache(model_instance)
                .await?;
        }
        self.model_manager.unload_model(variant).await?;
        self.remove_registry_and_auxiliary_state(variant).await;
        self.release_resident_slot_and_refresh_capacity(variant)
            .await;
        self.forget_model_usage(variant).await;
        self.maybe_recover_poisoned_authority().await;
        Ok(())
    }

    pub(super) async fn rollback_model_after_panic_locked(
        &self,
        variant: ModelVariant,
    ) -> Result<()> {
        self.mark_slot_cleanup_required(variant);
        match AssertUnwindSafe(self.rollback_model_locked(variant))
            .catch_unwind()
            .await
        {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => {
                self.mark_slot_cleanup_required(variant);
                Err(error)
            }
            Err(payload) => {
                self.mark_slot_cleanup_required(variant);
                Err(Error::ModelLoadError(format!(
                    "model rollback task panicked: {}",
                    panic_message(payload)
                )))
            }
        }
    }

    pub(super) async fn unload_model_locked(&self, variant: ModelVariant) -> Result<()> {
        let model_instance = self.resident_instance_id(variant);
        self.begin_unloading_slot(variant)?;
        let _ = self.core_engine.abort_requests_for_variant(variant).await;
        if let Err(error) = self.purge_executor_model_cache(variant).await {
            self.restore_ready_slot_after_failed_unload(variant);
            return Err(error);
        }
        if let Some(model_instance) = model_instance {
            if let Err(error) = self.retire_loaded_model_bundle(variant, model_instance) {
                self.mark_slot_cleanup_required(variant);
                return Err(error);
            }
            if let Err(error) = self
                .core_engine
                .unload_managed_model_cache(model_instance)
                .await
            {
                self.mark_slot_cleanup_required(variant);
                return Err(error);
            }
        }

        // Clear externally visible Ready state before removing the physical
        // handle. The authoritative slot remains Unloading and retains its
        // resource lease until the handle is gone.
        if let Err(error) = self.model_manager.unload_model(variant).await {
            self.mark_slot_cleanup_required(variant);
            return Err(error);
        }

        self.remove_registry_and_auxiliary_state(variant).await;

        let has_other_authoritative_models = self
            .authoritative_resident_variants()
            .into_iter()
            .any(|resident| resident != variant);
        let has_other_manager_models = self
            .model_manager
            .resident_variants()
            .await
            .into_iter()
            .any(|resident| resident != variant);
        if !has_other_authoritative_models && !has_other_manager_models {
            self.clear_metal_pools_on_device();
        }
        // Dropping the slot is the final step: it releases physical resource
        // accounting only after every published handle has been removed. A
        // synchronous post-release observation replaces any cached device
        // sample taken while the model was still resident.
        self.release_resident_slot_and_refresh_capacity(variant)
            .await;
        self.forget_model_usage(variant).await;
        self.unpin_model(variant).await;
        self.forget_kept_model(variant).await;
        self.maybe_recover_poisoned_authority().await;
        Ok(())
    }

    /// A poisoned authority recovers once the backend fully drains: no
    /// authoritative residents, no manager projections, and no active engine
    /// work means nothing queued before the failure can be misattributed to
    /// fresh loads. Called after every unload; pinned residents keep the
    /// device from draining, which is what makes the desktop recreate
    /// backstop meaningful.
    pub(super) async fn maybe_recover_poisoned_authority(&self) {
        let authority = self.coordinator.resource_authority();
        if authority.poison_reason().is_none() {
            return;
        }
        if !self.authoritative_resident_variants().is_empty()
            || !self.model_manager.resident_variants().await.is_empty()
            || !self.core_engine.active_model_variants().await.is_empty()
        {
            return;
        }
        // The last unload flushed the pool only on the authoritative path;
        // flush again so recovery starts from a clean scratch slate.
        self.clear_metal_pools_on_device();
        authority.clear_poison();
    }

    /// Best-effort drain of unpinned, idle residents after the authority has
    /// been poisoned. Ollama expires idle runners for the same reason: a
    /// poisoned device rejects every new reservation, so keeping idle
    /// residents loaded only delays recovery. Pinned residents and models
    /// with active work keep their LM-Studio-style protection.
    pub(super) async fn drain_unpinned_residents_for_recovery(&self) {
        let pinned = self.pinned_variants.lock().await.clone();
        let active = self.core_engine.active_model_variants().await;
        for resident in self.authoritative_resident_variants() {
            if pinned.contains(&resident) || active.contains(&resident) {
                continue;
            }
            if self.model_manager.active_residency_leases(resident) > 0 {
                continue;
            }
            info!(
                model = %resident,
                "Unloading an unpinned resident to drain the poisoned authority"
            );
            if let Err(error) = self.unload_model_locked(resident).await {
                tracing::error!(
                    model = %resident,
                    %error,
                    "Failed to unload a resident while draining the poisoned authority"
                );
            }
        }
        self.maybe_recover_poisoned_authority().await;
    }

    async fn run_unload(self: Arc<Self>, variant: ModelVariant) -> Result<()> {
        let _mutation_guard = self.mutation_gate.lock().await;
        self.supersede_registered_load_locked(variant, "explicit unload");
        self.unload_model_locked(variant).await
    }

    pub(super) async fn unload_model_detached(
        self: &Arc<Self>,
        variant: ModelVariant,
    ) -> Result<()> {
        let (result_tx, result_rx) = oneshot::channel();
        let controller = self.clone();
        tokio::spawn(async move {
            let result = match AssertUnwindSafe(controller.clone().run_unload(variant))
                .catch_unwind()
                .await
            {
                Ok(result) => result,
                Err(payload) => {
                    let message = panic_message(payload);
                    let _mutation_guard = controller.mutation_gate.lock().await;
                    if let Err(error) = controller.rollback_model_after_panic_locked(variant).await
                    {
                        tracing::error!(model = %variant, %error, "Panicked unload cleanup failed");
                    }
                    Err(Error::ModelLoadError(format!(
                        "model unload task panicked: {message}"
                    )))
                }
            };
            let _ = result_tx.send(result);
        });
        result_rx.await.map_err(|_| {
            Error::ModelLoadError("model unload task ended without a result".to_string())
        })?
    }

    async fn run_unload_all(self: Arc<Self>) -> Result<usize> {
        let _mutation_guard = self.mutation_gate.lock().await;
        self.supersede_all_registered_loads_locked("explicit unload-all");
        let mut variants = self.authoritative_resident_variants();
        variants.extend(self.model_manager.resident_variants().await);
        variants.sort_by_key(|variant| variant.to_string());
        variants.dedup();

        let mut unloaded = 0usize;
        let mut first_error = None;
        for variant in variants {
            match AssertUnwindSafe(self.unload_model_locked(variant))
                .catch_unwind()
                .await
            {
                Ok(Ok(())) => unloaded += 1,
                Ok(Err(error)) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
                Err(payload) => {
                    let message = panic_message(payload);
                    if let Err(error) = self.rollback_model_after_panic_locked(variant).await {
                        tracing::error!(
                            model = %variant,
                            %error,
                            "Panicked unload-all variant cleanup failed"
                        );
                    }
                    if first_error.is_none() {
                        first_error = Some(Error::ModelLoadError(format!(
                            "model unload task panicked: {message}"
                        )));
                    }
                }
            }
        }
        if let Some(error) = first_error {
            Err(error)
        } else {
            Ok(unloaded)
        }
    }

    pub(super) async fn unload_all_models_detached(self: &Arc<Self>) -> Result<usize> {
        let (result_tx, result_rx) = oneshot::channel();
        let controller = self.clone();
        tokio::spawn(async move {
            let result = match AssertUnwindSafe(controller.clone().run_unload_all())
                .catch_unwind()
                .await
            {
                Ok(result) => result,
                Err(payload) => {
                    controller.recover_unloading_slots();
                    Err(Error::ModelLoadError(format!(
                        "model unload-all task panicked: {}",
                        panic_message(payload)
                    )))
                }
            };
            let _ = result_tx.send(result);
        });
        result_rx.await.map_err(|_| {
            Error::ModelLoadError("model unload-all task ended without a result".to_string())
        })?
    }
}

impl RuntimeService {
    /// Unload a model from memory. Once accepted, the operation continues to
    /// completion even if the requesting task or HTTP connection is cancelled.
    pub async fn unload_model(&self, variant: ModelVariant) -> Result<()> {
        self.model_lifecycle.unload_model_detached(variant).await
    }

    /// Unload every authoritatively resident model from memory.
    pub async fn unload_all_models(&self) -> Result<usize> {
        self.model_lifecycle.unload_all_models_detached().await
    }

    /// Spawn the idle keep-alive reaper: transient (job auto-loaded)
    /// residents idle longer than `model_keep_alive_secs` are unloaded.
    /// Pinned residents, models loaded on request, models with active
    /// leases, and models with in-flight engine work are never reaped. A no-op when the keep-alive
    /// is disabled (0).
    pub fn spawn_idle_model_reaper(self: &Arc<Self>) {
        if self.config.model_keep_alive_secs == 0 {
            return;
        }
        let service = self.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_secs(
                IDLE_MODEL_REAP_INTERVAL_SECS,
            ));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticker.tick().await;
                for variant in service.reap_idle_models().await {
                    info!(model = %variant, "Reaped idle model past its keep-alive");
                }
            }
        });
    }

    /// Unload every transient resident whose idle time exceeds the
    /// configured keep-alive, returning the reaped variants. A no-op when
    /// the keep-alive is disabled (0).
    pub(crate) async fn reap_idle_models(&self) -> Vec<ModelVariant> {
        let keep_alive_secs = self.config.model_keep_alive_secs;
        if keep_alive_secs == 0 {
            return Vec::new();
        }
        let keep_alive_millis = keep_alive_secs.saturating_mul(1000);
        let now = now_unix_millis();
        let pinned = self.model_lifecycle.pinned_model_variants().await;
        let kept = self.model_lifecycle.kept_model_variants().await;
        let active = self.core_engine.active_model_variants().await;
        let last_used = self.model_lifecycle.model_last_used.lock().await.clone();
        let mut candidates = Vec::new();
        for variant in self.model_manager.resident_variants().await {
            if pinned.contains(&variant) || kept.contains(&variant) || active.contains(&variant) {
                continue;
            }
            if self.model_manager.active_residency_leases(variant) > 0 {
                continue;
            }
            // Never touch a model that is still loading or unloading.
            if !self.model_manager.is_ready(variant).await {
                continue;
            }
            // Usage records start at load time; a resident without one is
            // treated as fresh rather than arbitrarily idle.
            let Some(idle_since) = last_used.get(&variant) else {
                continue;
            };
            if now.saturating_sub(*idle_since) >= keep_alive_millis {
                candidates.push(variant);
            }
        }
        let mut reaped = Vec::with_capacity(candidates.len());
        for variant in candidates {
            match self.unload_model(variant).await {
                Ok(()) => reaped.push(variant),
                Err(error) => {
                    debug!(model = %variant, %error, "Idle reaper unload skipped");
                }
            }
        }
        reaped
    }

    /// Variants currently tracked as resident (loading or ready).
    pub async fn resident_model_variants(&self) -> Vec<ModelVariant> {
        self.model_manager.resident_variants().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::CodecConfig;
    use crate::backends::BackendPreference;
    use crate::config::EngineConfig;
    use crate::engine::{
        CapacitySource, PhysicalCapacityProvider, PhysicalCapacitySnapshot, ReservationClass,
        ReservationOwner, ResourceAmount, ResourceAuthority, ResourceVector,
    };
    use crate::kv::InferenceStateCapability;
    use crate::runtime::adapters::{CapabilityKind, LoadedStatePublication};
    use crate::runtime::lifecycle::controller::ResidentPhase;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::Barrier;
    use uuid::Uuid;

    #[derive(Debug)]
    struct TestCapacityProvider;

    impl PhysicalCapacityProvider for TestCapacityProvider {
        fn snapshot(&self) -> PhysicalCapacitySnapshot {
            let capacity = ResourceVector {
                host_bytes: ResourceAmount::Known(1024),
                ..ResourceVector::zero()
            };
            PhysicalCapacitySnapshot {
                capacity,
                available: capacity,
                source: CapacitySource::Test,
            }
        }
    }

    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn managed_bundle_retirement_releases_state_and_model_claims_across_reload_cycles() {
        // Reserves model and state claims on the process-global authority,
        // which the load.rs OOM-ladder tests poison and load transactions
        // fill; serialize with them for the whole body.
        let _authority_lock = crate::engine::resources::test_support::authority_test_lock()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let models_dir = std::env::temp_dir().join(format!(
            "izwi-runtime-managed-reload-test-{}",
            Uuid::new_v4()
        ));
        std::fs::create_dir_all(&models_dir).unwrap();
        let runtime = RuntimeService::new(EngineConfig {
            models_dir: models_dir.clone(),
            backend: BackendPreference::Cpu,
            max_sequence_length: crate::config::ContextLengthPreference::explicit(4096).unwrap(),
            ..EngineConfig::default()
        })
        .unwrap();
        let variant = ModelVariant::Qwen306B;
        let authority = runtime.coordinator.resource_authority();
        let contract = crate::kv::test_contract();

        for cycle in 0..3 {
            let model_lease = authority
                .reserve(
                    ReservationOwner::new(
                        ReservationClass::Model,
                        format!("managed-reload-model-{cycle}"),
                    ),
                    ResourceVector::zero(),
                )
                .unwrap();
            let model_instance = runtime
                .model_lifecycle
                .install_loading_slot(variant, model_lease)
                .unwrap();
            let physical = runtime
                .core_engine
                .load_managed_model_cache(
                    model_instance,
                    &InferenceStateCapability::Managed(contract.clone()),
                    Some(4096),
                )
                .await
                .unwrap()
                .expect("managed physical state");
            let draft = runtime
                .model_lifecycle
                .draft_loaded_model_bundle(variant, model_instance, None)
                .unwrap();
            draft.seal_chat_workspace(8_192).unwrap();
            let bundle = runtime
                .model_lifecycle
                .bind_loaded_model_bundle_draft(
                    draft,
                    variant,
                    model_instance,
                    HashMap::from([(
                        CapabilityKind::Chat,
                        LoadedStatePublication::ManagedV2 {
                            contract: contract.clone(),
                            physical: physical.clone(),
                        },
                    )]),
                )
                .unwrap();
            runtime
                .model_lifecycle
                .mark_slot_ready_for_instance(variant, model_instance)
                .unwrap();
            drop(bundle);
            drop(physical);

            runtime
                .model_lifecycle
                .begin_unloading_slot(variant)
                .unwrap();
            assert!(runtime
                .model_lifecycle
                .retire_loaded_model_bundle(variant, model_instance)
                .unwrap());
            assert!(runtime
                .core_engine
                .unload_managed_model_cache(model_instance)
                .await
                .unwrap());
            assert!(runtime.model_lifecycle.remove_resident_slot(variant));
            assert!(!runtime.model_lifecycle.remove_resident_slot(variant));
        }

        std::fs::remove_dir_all(models_dir).unwrap();
    }

    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn cancelled_unload_waiter_keeps_lease_until_auxiliary_state_is_removed() {
        let _authority_lock = crate::engine::resources::test_support::authority_test_lock()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let models_dir = std::env::temp_dir().join(format!(
            "izwi-runtime-cancelled-unload-test-{}",
            Uuid::new_v4()
        ));
        std::fs::create_dir_all(&models_dir).unwrap();
        let runtime = RuntimeService::new(EngineConfig {
            models_dir: models_dir.clone(),
            backend: BackendPreference::Cpu,
            ..EngineConfig::default()
        })
        .unwrap();
        let variant = ModelVariant::Qwen3TtsTokenizer12Hz;
        let resources = ResourceVector {
            host_bytes: ResourceAmount::Known(1),
            ..ResourceVector::zero()
        };
        let authority = Arc::new(ResourceAuthority::new(Arc::new(TestCapacityProvider)));
        let resource_lease = authority
            .reserve(
                ReservationOwner::new(ReservationClass::Model, "cancelled-unload-test"),
                resources,
            )
            .expect("test resource reservation");
        runtime
            .model_lifecycle
            .install_loading_slot(variant, resource_lease)
            .expect("loading slot");
        runtime
            .model_lifecycle
            .finalize_slot_materialization(variant, resources)
            .expect("materialized slot");
        runtime
            .model_lifecycle
            .mark_slot_ready(variant)
            .expect("ready slot");
        runtime.model_manager.mark_loaded(variant).await;
        *runtime.codec.write().await = AudioCodec::with_config(CodecConfig {
            sample_rate: 12_345,
            ..CodecConfig::default()
        });

        let reached = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        runtime
            .model_lifecycle
            .set_unload_test_barriers(reached.clone(), release.clone());
        let controller = runtime.model_lifecycle.clone();
        let waiter = tokio::spawn(async move { controller.unload_model_detached(variant).await });

        reached.wait().await;
        assert_eq!(
            runtime.model_lifecycle.resident_phase(variant),
            Some(ResidentPhase::Unloading)
        );
        assert_eq!(authority.snapshot().reservations, 1);
        assert_eq!(runtime.codec.read().await.sample_rate(), 12_345);
        assert!(
            runtime
                .model_lifecycle
                .try_acquire_ready_lease(variant)
                .is_none(),
            "unloading state must reject new inference pins"
        );

        waiter.abort();
        assert!(waiter
            .await
            .expect_err("unload waiter should be cancelled")
            .is_cancelled());
        assert_eq!(
            runtime.model_lifecycle.resident_phase(variant),
            Some(ResidentPhase::Unloading),
            "cancelling the waiter must not release the authoritative lease"
        );
        release.wait().await;

        tokio::time::timeout(Duration::from_secs(1), async {
            while runtime.model_lifecycle.resident_phase(variant).is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("detached unload must finish");

        assert!(!runtime.model_manager.is_ready(variant).await);
        assert_eq!(runtime.codec.read().await.sample_rate(), 24_000);
        assert_eq!(authority.snapshot().reservations, 0);
        std::fs::remove_dir_all(models_dir).unwrap();
    }

    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn shutdown_unload_all_cleans_authoritative_loading_slots() {
        let _authority_lock = crate::engine::resources::test_support::authority_test_lock()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let models_dir = std::env::temp_dir().join(format!(
            "izwi-runtime-loading-slot-shutdown-test-{}",
            Uuid::new_v4()
        ));
        std::fs::create_dir_all(&models_dir).unwrap();
        let runtime = RuntimeService::new(EngineConfig {
            models_dir: models_dir.clone(),
            backend: BackendPreference::Cpu,
            ..EngineConfig::default()
        })
        .unwrap();
        let variant = ModelVariant::Kokoro82M;
        let authority = Arc::new(ResourceAuthority::new(Arc::new(TestCapacityProvider)));
        let resource_lease = authority
            .reserve(
                ReservationOwner::new(ReservationClass::Model, "loading-shutdown-test"),
                ResourceVector {
                    host_bytes: ResourceAmount::Known(1),
                    ..ResourceVector::zero()
                },
            )
            .expect("test resource reservation");
        runtime
            .model_lifecycle
            .install_loading_slot(variant, resource_lease)
            .expect("loading slot");

        assert!(!runtime.model_manager.is_ready(variant).await);
        assert_eq!(authority.snapshot().reservations, 1);
        assert_eq!(
            runtime.unload_all_models().await.expect("shutdown unload"),
            1
        );
        assert_eq!(runtime.model_lifecycle.resident_phase(variant), None);
        assert_eq!(authority.snapshot().reservations, 0);
        std::fs::remove_dir_all(models_dir).unwrap();
    }

    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn unload_all_panic_leaves_retryable_cleanup_state_and_retains_lease() {
        let _authority_lock = crate::engine::resources::test_support::authority_test_lock()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let models_dir =
            std::env::temp_dir().join(format!("izwi-runtime-unload-panic-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&models_dir).unwrap();
        let runtime = RuntimeService::new(EngineConfig {
            models_dir: models_dir.clone(),
            backend: BackendPreference::Cpu,
            ..EngineConfig::default()
        })
        .unwrap();
        let variant = ModelVariant::Kokoro82M;
        let resources = ResourceVector {
            host_bytes: ResourceAmount::Known(1),
            ..ResourceVector::zero()
        };
        let authority = Arc::new(ResourceAuthority::new(Arc::new(TestCapacityProvider)));
        let resource_lease = authority
            .reserve(
                ReservationOwner::new(ReservationClass::Model, "unload-panic-test"),
                resources,
            )
            .expect("test resource reservation");
        runtime
            .model_lifecycle
            .install_loading_slot(variant, resource_lease)
            .expect("loading slot");
        runtime
            .model_lifecycle
            .finalize_slot_materialization(variant, resources)
            .expect("materialized slot");
        runtime.model_manager.mark_loaded(variant).await;
        runtime
            .model_lifecycle
            .mark_slot_ready(variant)
            .expect("ready slot");

        // The first panic interrupts the normal cleanup; the second interrupts
        // its immediate rollback. The slot must remain accounted and retryable.
        runtime.model_lifecycle.set_unload_test_panics(2);
        let error = runtime
            .unload_all_models()
            .await
            .expect_err("injected unload panic");
        assert!(matches!(error, Error::ModelLoadError(_)));
        assert_eq!(
            runtime.model_lifecycle.resident_phase(variant),
            Some(ResidentPhase::CleanupRequired)
        );
        assert_eq!(authority.snapshot().reservations, 1);
        assert!(
            runtime
                .model_lifecycle
                .try_acquire_ready_lease(variant)
                .is_none(),
            "cleanup-required state must reject new inference pins"
        );

        assert_eq!(runtime.unload_all_models().await.expect("retry cleanup"), 1);
        assert_eq!(runtime.model_lifecycle.resident_phase(variant), None);
        assert_eq!(authority.snapshot().reservations, 0);
        std::fs::remove_dir_all(models_dir).unwrap();
    }
}
