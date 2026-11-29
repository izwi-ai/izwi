//! Model lifecycle management

use crate::residency::{
    ModelLifecycleSnapshot, ModelResidency, ModelResidencyLease, ModelResidencyState,
};
use futures::stream::{self, StreamExt};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};
use tracing::info;

use crate::artifacts::ModelWeights;
use crate::catalog::{ModelInfo, ModelStatus, ModelVariant, RemovedModelVariant};
use crate::config::EngineConfig;
use crate::error::{Error, Result};
use crate::model::download::{DownloadProgress, DownloadState, ModelDownloader};

/// Manages model downloading, loading, and lifecycle
pub struct ModelManager {
    _config: EngineConfig,
    downloader: ModelDownloader,
    models: RwLock<HashMap<ModelVariant, ModelState>>,
    residency: Arc<ModelResidency>,
}

struct ModelState {
    info: ModelInfo,
    weights: Option<Arc<ModelWeights>>,
}

/// A download of a variant whose support was removed, still on disk. It is
/// reported, never deleted automatically, so the user can reclaim the space.
#[derive(Debug, Clone)]
pub struct RemovedModelDownload {
    pub removed: &'static RemovedModelVariant,
    pub local_path: PathBuf,
    pub size_bytes: u64,
}

impl ModelManager {
    /// Create a new model manager
    pub fn new(config: EngineConfig) -> Result<Self> {
        let downloader = ModelDownloader::new(config.models_dir.clone())?;

        // Initialize model states
        let mut models = HashMap::new();
        for variant in ModelVariant::all() {
            let mut info = ModelInfo::new(*variant);

            // Check if already downloaded. Size is resolved lazily on the
            // first list refresh (async + cached) rather than blocking the
            // constructor on a recursive directory scan.
            if downloader.is_downloaded(*variant) {
                info.status = ModelStatus::Downloaded;
                info.local_path = Some(downloader.model_path(*variant));
                info.size_bytes = None;
            } else {
                // Use built-in estimates until Hugging Face totals are resolved.
                info.size_bytes = Some(variant.estimated_size());
            }

            models.insert(
                *variant,
                ModelState {
                    info,
                    weights: None,
                },
            );
        }

        Ok(Self {
            _config: config,
            downloader,
            models: RwLock::new(models),
            residency: Arc::new(ModelResidency::default()),
        })
    }

    /// Refresh per-variant catalog state. This must stay free of network and
    /// blocking disk I/O: the model-list endpoint calls it on every request,
    /// and a cold start once blocked it for minutes on Hugging Face lookups.
    /// Sizes come from the persisted/in-memory expected-size cache, active
    /// download progress, or the built-in static estimate; a background task
    /// resolves precise Hugging Face sizes off the request path.
    async fn refresh_model_states(&self) {
        let variants: Vec<ModelVariant> = {
            let models = self.models.read().await;
            models.keys().copied().collect()
        };

        let updates = stream::iter(variants)
            .map(|variant| async move {
                let download_state = self.downloader.state_manager().get_state(variant).await;
                let download_error = self.downloader.state_manager().error(variant).await;
                let latest_progress = if download_state == DownloadState::Downloading {
                    self.downloader.get_latest_progress(variant).await
                } else {
                    None
                };

                let is_downloaded = self.downloader.is_downloaded(variant);
                let size_bytes = if is_downloaded {
                    self.downloader.get_cached_size(variant).await
                } else if let Some(progress) = &latest_progress {
                    if progress.total_bytes > 0 {
                        Some(progress.total_bytes)
                    } else {
                        Some(self.expected_size_or_estimate(variant).await)
                    }
                } else {
                    Some(self.expected_size_or_estimate(variant).await)
                };
                let residency = self.residency.state(variant).await;

                (
                    variant,
                    download_state,
                    download_error,
                    latest_progress,
                    is_downloaded,
                    size_bytes,
                    residency,
                )
            })
            .buffer_unordered(8)
            .collect::<Vec<_>>()
            .await;

        let mut models = self.models.write().await;
        for (
            variant,
            download_state,
            download_error,
            latest_progress,
            is_downloaded,
            size_bytes,
            residency,
        ) in updates
        {
            let Some(state) = models.get_mut(&variant) else {
                continue;
            };

            if download_state == DownloadState::Downloading {
                state.info.status = ModelStatus::Downloading;
                if let Some(progress) = latest_progress {
                    state.info.download_progress = Some(progress.total_percent());
                } else if state.info.download_progress.is_none() {
                    state.info.download_progress = Some(0.0);
                }
                state.info.size_bytes = size_bytes.or(Some(variant.estimated_size()));
                state.info.error_message = None;
                continue;
            }

            if is_downloaded {
                state.info.status = match residency {
                    ModelResidencyState::Loading => ModelStatus::Loading,
                    ModelResidencyState::Ready => ModelStatus::Ready,
                    ModelResidencyState::NotResident => ModelStatus::Downloaded,
                };
                state.info.local_path = Some(self.downloader.model_path(variant));
                state.info.size_bytes = size_bytes;
                state.info.download_progress = Some(100.0);
                state.info.error_message = None;
                continue;
            }

            match download_state {
                DownloadState::Error => {
                    state.info.status = ModelStatus::Error;
                    state.info.local_path = None;
                    state.info.size_bytes = size_bytes.or(Some(variant.estimated_size()));
                    state.info.download_progress = None;
                    state.info.error_message =
                        Some(download_error.unwrap_or_else(|| "Download failed".to_string()));
                }
                DownloadState::Downloaded | DownloadState::NotDownloaded => {
                    state.info.status = ModelStatus::NotDownloaded;
                    state.info.local_path = None;
                    state.info.size_bytes = size_bytes.or(Some(variant.estimated_size()));
                    state.info.download_progress = None;
                    state.info.error_message = None;
                }
                DownloadState::Downloading => {}
            }
        }
    }

    /// Best known expected size for a not-downloaded variant without any
    /// network I/O: the persisted/resolved cache wins, then the static
    /// built-in estimate.
    async fn expected_size_or_estimate(&self, variant: ModelVariant) -> u64 {
        self.downloader
            .cached_expected_size_bytes(variant)
            .await
            .unwrap_or_else(|| variant.estimated_size())
    }

    /// Spawn a one-shot background task that resolves precise Hugging Face
    /// expected sizes for every not-downloaded variant into the shared
    /// expected-size cache. The request path never waits on this; the UI
    /// picks the refined sizes up on its next refresh.
    pub fn spawn_expected_size_resolution(self: &Arc<Self>) {
        let manager = self.clone();
        tokio::spawn(async move {
            manager.resolve_expected_sizes_in_background().await;
        });
    }

    async fn resolve_expected_sizes_in_background(&self) {
        for variant in ModelVariant::all() {
            if !variant.is_enabled() {
                continue;
            }
            if self.downloader.is_downloaded(*variant) {
                continue;
            }
            if self.downloader.is_download_active(*variant).await {
                continue;
            }
            if self
                .downloader
                .cached_expected_size_bytes(*variant)
                .await
                .is_some()
            {
                continue;
            }
            // Populates the shared (persisted) cache; failures fall back to
            // the static estimate inside expected_size_bytes.
            let _ = self.downloader.expected_size_bytes(*variant).await;
        }
    }

    /// Get list of all available models with their status
    pub async fn list_models(&self) -> Vec<ModelInfo> {
        self.refresh_model_states().await;
        let models = self.models.read().await;
        models.values().map(|s| s.info.clone()).collect()
    }

    /// Get info for a specific model
    pub async fn get_model_info(&self, variant: ModelVariant) -> Option<ModelInfo> {
        self.refresh_model_states().await;
        let models = self.models.read().await;
        models.get(&variant).map(|s| s.info.clone())
    }

    /// Return the local path for a fully downloaded model without refreshing
    /// catalog metadata or consulting a remote artifact source.
    pub fn downloaded_model_path(&self, variant: ModelVariant) -> Option<PathBuf> {
        self.downloader
            .is_downloaded(variant)
            .then(|| self.downloader.model_path(variant))
    }

    /// Get explicit artifact and residency state for a specific model.
    pub async fn lifecycle_snapshot(
        &self,
        variant: ModelVariant,
    ) -> Option<ModelLifecycleSnapshot> {
        self.get_model_info(variant)
            .await
            .map(ModelLifecycleSnapshot::from_model_info)
    }

    /// Get explicit artifact and residency states for all known models.
    pub async fn lifecycle_snapshots(&self) -> Vec<ModelLifecycleSnapshot> {
        self.list_models()
            .await
            .into_iter()
            .map(ModelLifecycleSnapshot::from_model_info)
            .collect()
    }

    /// Acquire a lease for active work using a resident model.
    ///
    pub fn acquire_residency_lease(&self, variant: ModelVariant) -> ModelResidencyLease {
        self.residency.acquire_lease(variant)
    }

    /// Acquire a lease tied to one authoritative runtime load generation.
    pub(crate) fn acquire_instance_residency_lease(
        &self,
        variant: ModelVariant,
        model_instance_id: crate::engine::ModelInstanceId,
    ) -> ModelResidencyLease {
        self.residency
            .acquire_instance_lease(variant, model_instance_id)
    }

    /// Number of active leases for a resident model.
    pub fn active_residency_leases(&self, variant: ModelVariant) -> usize {
        self.residency.active_leases(variant)
    }

    /// Return models currently loading or ready without refreshing artifact metadata.
    pub async fn resident_variants(&self) -> Vec<ModelVariant> {
        self.residency.resident_variants().await
    }

    /// Download a model from HuggingFace
    pub async fn download_model(&self, variant: ModelVariant) -> Result<PathBuf> {
        if !variant.is_enabled() {
            return Err(Error::ConfigError(format!(
                "Model {} is disabled and cannot be downloaded",
                variant.dir_name()
            )));
        }

        // Update status to downloading
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.info.status = ModelStatus::Downloading;
                state.info.download_progress = Some(0.0);
            }
        }

        // Perform download (now async - no spawn_blocking needed)
        let result = self.downloader.download(variant).await?;

        // Update status
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.info.status = ModelStatus::Downloaded;
                state.info.local_path = Some(result.clone());
                state.info.download_progress = Some(100.0);
                state.info.size_bytes = self.downloader.get_cached_size(variant).await;
            }
        }

        Ok(result)
    }

    /// Download a model with progress reporting
    pub async fn download_model_with_progress(
        &self,
        variant: ModelVariant,
        progress_tx: broadcast::Sender<DownloadProgress>,
    ) -> Result<PathBuf> {
        if !variant.is_enabled() {
            return Err(Error::ConfigError(format!(
                "Model {} is disabled and cannot be downloaded",
                variant.dir_name()
            )));
        }

        // Update status
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.info.status = ModelStatus::Downloading;
            }
        }

        let result = self
            .downloader
            .download_with_progress(variant, progress_tx)
            .await?;

        // Update status
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.info.status = ModelStatus::Downloaded;
                state.info.local_path = Some(result.clone());
                state.info.size_bytes = self.downloader.get_cached_size(variant).await;
            }
        }

        Ok(result)
    }

    /// Load a model into memory
    pub async fn load_model(&self, variant: ModelVariant) -> Result<Arc<ModelWeights>> {
        // Check if already loaded
        {
            let models = self.models.read().await;
            if let Some(state) = models.get(&variant) {
                if let Some(ref weights) = state.weights {
                    return Ok(weights.clone());
                }
            }
        }

        // Get model path
        let model_path = {
            let models = self.models.read().await;
            models
                .get(&variant)
                .and_then(|s| s.info.local_path.clone())
                .ok_or_else(|| Error::ModelNotFound(variant.to_string()))?
        };

        self.residency.mark_loading(variant).await;

        info!("Loading model {} from {:?}", variant, model_path);

        // Load weights (blocking operation)
        let weights = match tokio::task::spawn_blocking(move || ModelWeights::load(&model_path))
            .await
            .map_err(|e| Error::ModelLoadError(e.to_string()))
        {
            Ok(result) => match result {
                Ok(weights) => weights,
                Err(err) => {
                    self.residency.clear(variant).await;
                    return Err(err);
                }
            },
            Err(err) => {
                self.residency.clear(variant).await;
                return Err(err);
            }
        };

        let weights = Arc::new(weights);

        // Store loaded weights and update residency state.
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.weights = Some(weights.clone());
            }
        }
        self.residency.mark_ready(variant).await;

        info!("Model {} loaded successfully", variant);
        Ok(weights)
    }

    /// Unload a model from memory
    pub async fn unload_model(&self, variant: ModelVariant) -> Result<()> {
        if self.residency.has_active_leases(variant) {
            return Err(Error::ModelBusy(format!(
                "Cannot unload model {variant}: active inference leases are still held"
            )));
        }

        let mut models = self.models.write().await;
        if let Some(state) = models.get_mut(&variant) {
            state.weights = None;
        }
        drop(models);
        self.residency.clear(variant).await;
        Ok(())
    }

    /// Mark a model as loaded without storing weights (native implementations).
    pub async fn mark_loaded(&self, variant: ModelVariant) {
        self.residency.mark_ready(variant).await;
    }

    /// Get loaded model weights
    pub async fn get_weights(&self, variant: ModelVariant) -> Option<Arc<ModelWeights>> {
        let models = self.models.read().await;
        models.get(&variant).and_then(|s| s.weights.clone())
    }

    /// Check if model is ready for inference
    pub async fn is_ready(&self, variant: ModelVariant) -> bool {
        self.residency.state(variant).await == ModelResidencyState::Ready
    }

    /// Delete downloaded model files
    pub async fn delete_model(&self, variant: ModelVariant) -> Result<()> {
        // Ensure background download is stopped before we remove files.
        if self.downloader.is_download_active(variant).await {
            let _ = self.downloader.cancel_download(variant).await;
        }

        // Unload first
        self.unload_model(variant).await?;

        let model_path = self.downloader.model_path(variant);
        if model_path.exists() {
            std::fs::remove_dir_all(&model_path)?;
        }
        self.downloader.invalidate_downloaded_size(variant).await;

        // Update status
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.info = ModelInfo::new(variant);
                state.weights = None;
            }
        }
        self.residency.clear(variant).await;

        Ok(())
    }

    /// Leftover downloads of removed variants in the models directory.
    pub async fn removed_model_downloads(&self) -> Vec<RemovedModelDownload> {
        let models_dir = self.downloader.models_dir.clone();
        tokio::task::spawn_blocking(move || removed_model_downloads_in(&models_dir))
            .await
            .unwrap_or_default()
    }

    /// Delete a removed variant's leftover download. Returns whether a
    /// directory existed.
    pub async fn delete_removed_model(&self, removed: &RemovedModelVariant) -> Result<bool> {
        let path = self.downloader.models_dir.join(removed.id);
        tokio::task::spawn_blocking(move || {
            if !path.is_dir() {
                return Ok(false);
            }
            std::fs::remove_dir_all(&path)?;
            Ok(true)
        })
        .await
        .map_err(|error| Error::InferenceError(format!("removed-model delete failed: {error}")))?
    }

    /// Start a non-blocking background download
    pub async fn spawn_download(
        &self,
        variant: ModelVariant,
    ) -> Result<broadcast::Receiver<DownloadProgress>> {
        self.spawn_download_with(variant, Default::default()).await
    }

    /// Start a background download from another endpoint or held to a
    /// digest.
    pub async fn spawn_download_with(
        &self,
        variant: ModelVariant,
        options: crate::artifacts::DownloadOptions,
    ) -> Result<broadcast::Receiver<DownloadProgress>> {
        if !variant.is_enabled() {
            return Err(Error::ConfigError(format!(
                "Model {} is disabled and cannot be downloaded",
                variant.dir_name()
            )));
        }

        // Update status
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.info.status = ModelStatus::Downloading;
            }
        }

        let progress_rx = self
            .downloader
            .spawn_download_with(variant, options)
            .await?;

        Ok(progress_rx)
    }

    /// Subscribe to progress updates for an active download
    pub async fn subscribe_progress(
        &self,
        variant: ModelVariant,
    ) -> Result<broadcast::Receiver<DownloadProgress>> {
        self.downloader.subscribe_progress(variant).await
    }

    /// The SHA-256 of a downloaded model's files.
    pub async fn model_digest(&self, variant: ModelVariant) -> Result<String> {
        self.downloader.model_digest(variant).await
    }

    /// The Hub endpoint downloads use.
    pub fn hub_endpoint(&self) -> String {
        self.downloader.hub_endpoint().to_string()
    }

    /// Cancel an active download
    pub async fn cancel_download(&self, variant: ModelVariant) -> Result<()> {
        // Update status first
        {
            let mut models = self.models.write().await;
            if let Some(state) = models.get_mut(&variant) {
                state.info.status = ModelStatus::NotDownloaded;
                state.info.download_progress = None;
            }
        }
        self.residency.clear(variant).await;

        self.downloader.cancel_download(variant).await
    }

    /// Check if a download is currently active
    pub async fn is_download_active(&self, variant: ModelVariant) -> bool {
        self.downloader.is_download_active(variant).await
    }

    /// Wait for an active download to complete
    pub async fn wait_for_download(&self, variant: ModelVariant) -> Result<Option<PathBuf>> {
        self.downloader.wait_for_download(variant).await
    }

    /// Get download state
    pub async fn get_download_state(
        &self,
        variant: ModelVariant,
    ) -> super::download::DownloadState {
        self.downloader.state_manager().get_state(variant).await
    }

    /// Why the last download of `variant` failed, if it did.
    pub async fn download_error(&self, variant: ModelVariant) -> Option<String> {
        self.downloader.state_manager().error(variant).await
    }
}

// Make downloader cloneable for async tasks
impl Clone for ModelDownloader {
    fn clone(&self) -> Self {
        ModelDownloader::new(self.models_dir.clone()).unwrap()
    }
}

fn removed_model_downloads_in(models_dir: &std::path::Path) -> Vec<RemovedModelDownload> {
    crate::catalog::REMOVED_MODEL_VARIANTS
        .iter()
        .filter_map(|removed| {
            let local_path = models_dir.join(removed.id);
            if !local_path.is_dir() {
                return None;
            }
            let size_bytes = ModelDownloader::dir_size(&local_path).unwrap_or(0);
            Some(RemovedModelDownload {
                removed,
                local_path,
                size_bytes,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use std::path::PathBuf;
    use uuid::Uuid;

    /// A removed variant's leftover download is listed with its size and is
    /// deleted only on request; supported downloads are not listed as removed.
    #[tokio::test]
    async fn removed_variant_downloads_are_reported_and_deleted_on_request() {
        let temp_dir =
            std::env::temp_dir().join(format!("izwi-removed-model-test-{}", Uuid::new_v4()));
        let leftover = temp_dir.join("Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit");
        std::fs::create_dir_all(leftover.join("speech_tokenizer")).unwrap();
        std::fs::write(leftover.join("model.safetensors"), vec![0u8; 1_000]).unwrap();
        std::fs::write(
            leftover.join("speech_tokenizer/model.safetensors"),
            [0u8; 24],
        )
        .unwrap();
        std::fs::create_dir_all(temp_dir.join("Kokoro-82M")).unwrap();
        let manager = ModelManager::new(EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        })
        .unwrap();

        let removed = manager.removed_model_downloads().await;
        assert_eq!(removed.len(), 1);
        assert_eq!(
            removed[0].removed.id,
            "Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
        );
        assert_eq!(removed[0].size_bytes, 1_024);
        assert!(leftover.is_dir(), "listing must never delete");

        assert!(manager
            .delete_removed_model(removed[0].removed)
            .await
            .unwrap());
        assert!(!leftover.exists());
        assert!(manager.removed_model_downloads().await.is_empty());
        assert!(!manager
            .delete_removed_model(removed[0].removed)
            .await
            .unwrap());
        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn list_models_uses_static_estimate_without_any_network_resolution() {
        // A cold cache and no persisted file: the list path must not call out
        // to Hugging Face. It returns instantly with the built-in estimate.
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let manager = ModelManager::new(EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        })
        .unwrap();
        let variant = ModelVariant::Kokoro82M;
        let started = std::time::Instant::now();
        let models = manager.list_models().await;
        let model = models.into_iter().find(|m| m.variant == variant).unwrap();

        assert_eq!(model.status, ModelStatus::NotDownloaded);
        assert_eq!(model.size_bytes, Some(variant.estimated_size()));
        // Network-free path: even a slow resolver would exceed this if it were
        // called synchronously from list_models.
        assert!(started.elapsed() < std::time::Duration::from_secs(5));

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn expected_size_resolution_persists_to_disk_for_cold_starts() {
        // Seed the persisted cache file directly (as a previous background
        // resolution would have), then confirm a fresh manager reads it with
        // no network access.
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let variant = ModelVariant::Kokoro82M;
        let persisted = variant.estimated_size() + 1024;
        let mut map = std::collections::HashMap::new();
        map.insert(variant.dir_name().to_string(), persisted);
        std::fs::write(
            temp_dir.join("izwi-expected-sizes.json"),
            serde_json::to_string(&map).unwrap(),
        )
        .unwrap();

        let manager = ModelManager::new(EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        })
        .unwrap();
        let size = manager.expected_size_or_estimate(variant).await;
        assert_eq!(size, persisted);

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn refresh_keeps_downloading_status_when_partial_files_exist() {
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let config = EngineConfig {
            models_dir: PathBuf::from(&temp_dir),
            ..EngineConfig::default()
        };
        let manager = ModelManager::new(config).unwrap();
        let variant = ModelVariant::Qwen306B4Bit;

        let model_dir = temp_dir.join(variant.dir_name());
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("config.json"), "{}").unwrap();
        std::fs::write(model_dir.join("vocab.json"), "{}").unwrap();
        std::fs::write(model_dir.join("merges.txt"), "").unwrap();
        std::fs::write(model_dir.join("model.safetensors"), [0u8]).unwrap();

        manager
            .downloader
            .state_manager()
            .set_state(variant, DownloadState::Downloading)
            .await;

        let models = manager.list_models().await;
        let model = models.into_iter().find(|m| m.variant == variant).unwrap();

        assert_eq!(model.status, ModelStatus::Downloading);
        assert_eq!(model.download_progress, Some(0.0));

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn a_failed_download_reports_why_until_the_next_attempt() {
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let manager = ModelManager::new(EngineConfig {
            models_dir: PathBuf::from(&temp_dir),
            ..EngineConfig::default()
        })
        .unwrap();
        let variant = ModelVariant::Kokoro82M;
        let states = manager.downloader.state_manager();
        let error_of = |models: Vec<ModelInfo>| {
            models
                .into_iter()
                .find(|model| model.variant == variant)
                .map(|model| (model.status, model.error_message))
                .unwrap()
        };

        states
            .set_failed(variant, "Not enough free disk space".to_string())
            .await;
        assert_eq!(
            error_of(manager.list_models().await),
            (
                ModelStatus::Error,
                Some("Not enough free disk space".to_string())
            )
        );
        assert_eq!(
            manager.download_error(variant).await.as_deref(),
            Some("Not enough free disk space")
        );

        states.set_state(variant, DownloadState::Downloading).await;
        assert_eq!(manager.download_error(variant).await, None);
        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn qwen3_gguf_manual_layout_is_detected_as_downloaded() {
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let variant = ModelVariant::Qwen314BGguf;
        let model_dir = temp_dir.join(variant.dir_name());
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("Qwen3-14B-Q4_K_M.gguf"), [0u8]).unwrap();
        std::fs::write(model_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(model_dir.join("tokenizer_config.json"), "{}").unwrap();

        let config = EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        };
        let manager = ModelManager::new(config).unwrap();
        let info = manager
            .get_model_info(variant)
            .await
            .expect("qwen3 GGUF model info should exist");

        assert_eq!(info.status, ModelStatus::Downloaded);
        assert_eq!(info.local_path, Some(model_dir));
        assert!(info.size_bytes.is_some_and(|bytes| bytes >= 4));

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[test]
    fn downloaded_model_path_uses_exact_local_artifact_check() {
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let variant = ModelVariant::Qwen314BGguf;
        let model_dir = temp_dir.join(variant.dir_name());
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("Qwen3-14B-Q4_K_M.gguf"), [0u8]).unwrap();
        std::fs::write(model_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(model_dir.join("tokenizer_config.json"), "{}").unwrap();

        let manager = ModelManager::new(EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        })
        .unwrap();

        assert_eq!(manager.downloaded_model_path(variant), Some(model_dir));
        assert_eq!(
            manager.downloaded_model_path(ModelVariant::Qwen3Moe30bA3bGguf),
            None
        );

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn qwen35_gguf_manual_layout_is_detected_as_downloaded() {
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let variant = ModelVariant::Qwen354BGguf;
        let model_dir = temp_dir.join(variant.dir_name());
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("Qwen3.5-4B-Q4_K_M.gguf"), [0u8]).unwrap();
        std::fs::write(model_dir.join("mmproj-F16.gguf"), [0u8]).unwrap();
        std::fs::write(model_dir.join("README.md"), "# Qwen3.5\n").unwrap();
        std::fs::write(model_dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(model_dir.join("tokenizer_config.json"), "{}").unwrap();

        let config = EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        };
        let manager = ModelManager::new(config).unwrap();
        let info = manager
            .get_model_info(variant)
            .await
            .expect("qwen3.5 GGUF model info should exist");

        assert_eq!(info.status, ModelStatus::Downloaded);
        assert_eq!(info.local_path, Some(model_dir));
        assert!(info.size_bytes.is_some_and(|bytes| bytes >= 5));

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn voxtral_manual_layout_is_detected_as_downloaded() {
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let variant = ModelVariant::VoxtralMini4BRealtime2602;
        let model_dir = temp_dir.join(variant.dir_name());
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("params.json"), "{}").unwrap();
        std::fs::write(model_dir.join("config.json"), "{}").unwrap();
        std::fs::write(model_dir.join("tekken.json"), "{}").unwrap();
        std::fs::write(model_dir.join("consolidated.safetensors"), [0u8]).unwrap();

        let config = EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        };
        let manager = ModelManager::new(config).unwrap();
        let info = manager
            .get_model_info(variant)
            .await
            .expect("Voxtral model info should exist");

        assert!(info.enabled);
        assert_eq!(info.status, ModelStatus::Downloaded);
        assert_eq!(info.local_path, Some(model_dir));
        assert!(info.size_bytes.is_some_and(|bytes| bytes >= 5));

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }

    #[tokio::test]
    async fn unload_rejects_model_with_active_residency_lease() {
        let temp_dir = std::env::temp_dir().join(format!("izwi-manager-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&temp_dir).unwrap();

        let config = EngineConfig {
            models_dir: temp_dir.clone(),
            ..EngineConfig::default()
        };
        let manager = ModelManager::new(config).unwrap();
        let lease = manager.acquire_residency_lease(ModelVariant::Kokoro82M);

        let err = manager
            .unload_model(ModelVariant::Kokoro82M)
            .await
            .expect_err("active lease should block unload");
        assert!(err.to_string().contains("active inference lease"));
        assert_eq!(err.kind(), crate::error::ErrorKind::ModelBusy);

        drop(lease);
        manager
            .unload_model(ModelVariant::Kokoro82M)
            .await
            .expect("unload should succeed after lease drops");

        std::fs::remove_dir_all(&temp_dir).unwrap();
    }
}
