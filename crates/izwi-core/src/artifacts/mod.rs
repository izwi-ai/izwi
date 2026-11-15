//! Canonical surface for downloaded model artifacts and artifact lifecycle helpers.
//!
//! This module owns the public API for model downloads, cached weights, and
//! artifact-management state. Legacy `crate::model` imports remain available as
//! compatibility shims.

pub mod downloader;
mod hub_source;
mod model_digest;

pub use crate::model::{
    ModelArtifactState, ModelLifecycleSnapshot, ModelManager, ModelResidency, ModelResidencyState,
    ModelWeights,
};
pub use downloader::{
    read_artifact_manifest, ArtifactManifest, DownloadOptions, DownloadProgress, DownloadState,
    ModelDownloader, ARTIFACT_MANIFEST_FILE,
};
pub use hub_source::DEFAULT_HUB_ENDPOINT;
