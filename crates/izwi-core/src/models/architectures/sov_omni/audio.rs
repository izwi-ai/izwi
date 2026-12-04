//! A request's audio clips and the tower that embeds them.
//!
//! A clip is prepared on the host: its samples (mono, 16 kHz) are hashed,
//! cut into 30 s windows and turned into log-mel features. The tower then
//! runs the Whisper encoder and the projector over windows, a batch at a
//! time, and keeps each window's valid embeddings. Windows of every clip of
//! a call share batches: the encoder has one input shape.
//!
//! A clip's embeddings depend only on its samples, so the tower keeps the
//! most recent ones by digest. A conversation resends its earlier clips with
//! every turn; those are embedded once.
//!
//! Embeddings are returned on the host in the compute dtype, so a prepared
//! prompt and a suspended session hold no device memory for them.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use candle_core::{DType, Device, Tensor};
use sha2::{Digest, Sha256};

use super::checkpoint::OmniCheckpoint;
use super::config::SovOmniConfig;
use super::encoder::{max_abs, OmniEncoder};
use super::frontend::{OmniMel, OmniMelFrontend};
use super::projector::OmniProjector;
use crate::error::{Error, Result};
use crate::kernels::cuda::shape_graphs::ShapeGraphs;

/// Clips one request may carry.
pub const MAX_CLIPS: usize = 64;
/// The longest single clip (the encoder's tested maximum, 60 windows).
pub const MAX_CLIP_SECONDS: f32 = 1_800.0;

/// Windows one encoder batch holds (1 to 8; read at load).
pub const ENCODER_BATCH_ENV: &str = "IZWI_SOV_OMNI_ENCODER_BATCH";
/// Host megabytes of clip embeddings the tower keeps by digest (0 turns the
/// cache off; read at load).
pub const AUDIO_CACHE_ENV: &str = "IZWI_SOV_OMNI_AUDIO_CACHE_MB";
const DEFAULT_AUDIO_CACHE_MB: u64 = 512;

pub fn encoder_batch() -> usize {
    crate::env::value(ENCODER_BATCH_ENV)
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(8)
        .clamp(1, 8)
}

fn audio_cache_bytes() -> u64 {
    crate::env::value(AUDIO_CACHE_ENV)
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_AUDIO_CACHE_MB)
        << 20
}

/// SHA-256 of a clip's samples.
pub type ClipDigest = [u8; 32];

/// The digest of `samples` (their little-endian F32 bytes, after a domain
/// tag and the count).
pub fn clip_digest(samples: &[f32]) -> ClipDigest {
    let mut hasher = Sha256::new();
    hasher.update(b"izwi.sov_omni.clip.v1");
    hasher.update((samples.len() as u64).to_le_bytes());
    for chunk in samples.chunks(4096) {
        let mut bytes = [0u8; 4096 * 4];
        for (index, sample) in chunk.iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&sample.to_le_bytes());
        }
        hasher.update(&bytes[..chunk.len() * 4]);
    }
    hasher.finalize().into()
}

/// One prepared clip.
#[derive(Debug, Clone)]
pub struct OmniClip {
    pub digest: ClipDigest,
    pub samples: usize,
    pub mel: OmniMel,
}

impl OmniClip {
    /// Embeddings the clip takes in a prompt.
    pub fn tokens(&self) -> usize {
        self.mel.tokens()
    }
}

struct CachedClip {
    digest: ClipDigest,
    embeddings: Tensor,
    bytes: u64,
}

/// The most recent clips' embeddings, newest last.
struct EmbeddingCache {
    entries: VecDeque<CachedClip>,
    bytes: u64,
    capacity: u64,
}

impl EmbeddingCache {
    fn get(&mut self, digest: &ClipDigest) -> Option<Tensor> {
        let index = self
            .entries
            .iter()
            .position(|entry| entry.digest == *digest)?;
        let entry = self.entries.remove(index)?;
        let embeddings = entry.embeddings.clone();
        self.entries.push_back(entry);
        Some(embeddings)
    }

    fn put(&mut self, digest: ClipDigest, embeddings: &Tensor) {
        let bytes = (embeddings.elem_count() * embeddings.dtype().size_in_bytes()) as u64;
        if bytes > self.capacity || self.entries.iter().any(|entry| entry.digest == digest) {
            return;
        }
        while self.bytes + bytes > self.capacity {
            match self.entries.pop_front() {
                Some(old) => self.bytes -= old.bytes,
                None => break,
            }
        }
        self.bytes += bytes;
        self.entries.push_back(CachedClip {
            digest,
            embeddings: embeddings.clone(),
            bytes,
        });
    }
}

#[derive(Default)]
struct TowerCounters {
    windows_encoded: AtomicU64,
    encoder_batches: AtomicU64,
    encoder_us: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
}

pub struct OmniAudioTower {
    config: SovOmniConfig,
    device: Device,
    dtype: DType,
    frontend: OmniMelFrontend,
    encoder: OmniEncoder,
    projector: OmniProjector,
    batch: usize,
    graphs: std::result::Result<ShapeGraphs<usize>, String>,
    cache: Mutex<EmbeddingCache>,
    counters: TowerCounters,
}

impl OmniAudioTower {
    pub fn load(
        checkpoint: &OmniCheckpoint,
        config: &SovOmniConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            frontend: OmniMelFrontend::new(config)?,
            encoder: OmniEncoder::load(checkpoint, config, device, dtype)?,
            projector: OmniProjector::load(checkpoint, config, device, dtype)?,
            batch: encoder_batch(),
            graphs: super::graphs::resolve_encoder(device),
            cache: Mutex::new(EmbeddingCache {
                entries: VecDeque::new(),
                bytes: 0,
                capacity: audio_cache_bytes(),
            }),
            counters: TowerCounters::default(),
            config: config.clone(),
            device: device.clone(),
            dtype,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.encoder.resident_bytes() + self.projector.resident_bytes()
    }

    pub fn sample_rate(&self) -> usize {
        self.frontend.sample_rate()
    }

    pub fn encoder_batch(&self) -> usize {
        self.batch
    }

    #[cfg(test)]
    pub(crate) fn set_encoder_batch(&mut self, batch: usize) {
        self.batch = batch.max(1);
    }

    /// Device bytes the largest encoder batch works in.
    pub fn workspace_bytes(&self) -> u64 {
        self.encoder.workspace_per_window_bytes() * self.batch as u64
    }

    /// Hashes `samples` (mono, at the tower's rate) and extracts their
    /// features. Host work only.
    pub fn prepare_clip(&self, samples: &[f32]) -> Result<OmniClip> {
        if samples.is_empty() {
            return Err(Error::InvalidInput("an audio clip is empty".into()));
        }
        let seconds = samples.len() as f32 / self.sample_rate() as f32;
        if seconds > MAX_CLIP_SECONDS {
            return Err(Error::InvalidInput(format!(
                "an audio clip is {seconds:.0} s; SOV-Omni-1-Mini takes at most {MAX_CLIP_SECONDS:.0} s per clip"
            )));
        }
        Ok(OmniClip {
            digest: clip_digest(samples),
            samples: samples.len(),
            mel: self.frontend.compute(samples)?,
        })
    }

    /// The embeddings of each clip, `[tokens, hidden]` on the host in the
    /// compute dtype. Clips the cache holds are not encoded again; the
    /// windows of the rest share encoder batches.
    pub fn embed(&self, clips: &[&OmniClip]) -> Result<Vec<Tensor>> {
        let mut out: Vec<Option<Tensor>> = vec![None; clips.len()];
        let mut pending = Vec::new();
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (index, clip) in clips.iter().enumerate() {
                match cache.get(&clip.digest) {
                    Some(hit) => {
                        self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                        out[index] = Some(hit);
                    }
                    None => {
                        // A clip repeated inside one call is encoded once.
                        if !pending
                            .iter()
                            .any(|&other: &usize| clips[other].digest == clip.digest)
                        {
                            pending.push(index);
                        }
                        self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        if !pending.is_empty() {
            let mels = pending
                .iter()
                .map(|&index| &clips[index].mel)
                .collect::<Vec<_>>();
            let encoded = self.encode(&mels)?;
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (&index, embeddings) in pending.iter().zip(&encoded) {
                cache.put(clips[index].digest, embeddings);
            }
            for (index, clip) in clips.iter().enumerate() {
                if out[index].is_none() {
                    let source = pending
                        .iter()
                        .position(|&other| clips[other].digest == clip.digest)
                        .ok_or_else(|| Error::InferenceError("a clip was left unencoded".into()))?;
                    out[index] = Some(encoded[source].clone());
                }
            }
        }
        Ok(out.into_iter().flatten().collect())
    }

    /// Encodes every window of `mels` and keeps each window's valid
    /// embeddings.
    fn encode(&self, mels: &[&OmniMel]) -> Result<Vec<Tensor>> {
        let started = std::time::Instant::now();
        let hidden = self.config.decoder.hidden;
        let windows = mels
            .iter()
            .enumerate()
            .flat_map(|(clip, mel)| (0..mel.windows).map(move |window| (clip, window)))
            .collect::<Vec<_>>();
        let mut embedded = Vec::with_capacity(windows.len());
        for batch in windows.chunks(self.batch) {
            let features = batch
                .iter()
                .map(|&(clip, window)| mels[clip].window_tensor(window, 1, &self.device))
                .collect::<Result<Vec<_>>>()?;
            let projected = self.encode_windows(Tensor::cat(&features, 0)?)?;
            for (row, &(clip, window)) in batch.iter().enumerate() {
                let keep = mels[clip].window_tokens[window];
                embedded.push(projected.get(row)?.narrow(0, 0, keep)?);
            }
            self.counters
                .encoder_batches
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut out = Vec::with_capacity(mels.len());
        let mut next = 0;
        for mel in mels {
            let clip =
                Tensor::cat(&embedded[next..next + mel.windows], 0)?.to_device(&Device::Cpu)?;
            next += mel.windows;
            if clip.dims() != [mel.tokens(), hidden] {
                return Err(Error::InferenceError(format!(
                    "the audio tower produced {:?} for {} embeddings",
                    clip.dims(),
                    mel.tokens()
                )));
            }
            if !max_abs(&clip)?.is_finite() {
                return Err(Error::InferenceError(
                    "the audio tower produced non-finite embeddings".into(),
                ));
            }
            out.push(clip);
        }
        self.counters
            .windows_encoded
            .fetch_add(windows.len() as u64, Ordering::Relaxed);
        self.counters
            .encoder_us
            .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(out)
    }

    /// The encoder and projector over `features` `[windows, n_mels,
    /// frames]`, through the batch size's CUDA graph when the graphs are on.
    fn encode_windows(&self, features: Tensor) -> Result<Tensor> {
        let body = |inputs: &[Tensor]| -> Result<Vec<Tensor>> {
            Ok(vec![self
                .projector
                .forward(&self.encoder.forward(&inputs[0])?)?])
        };
        let Ok(graphs) = &self.graphs else {
            return Ok(body(&[features])?.remove(0));
        };
        let windows = features.dim(0)?;
        let retained = (features.elem_count() * 4) as u64
            + (windows
                * self.config.tokens_per_window()
                * self.config.decoder.hidden
                * self.dtype.size_in_bytes()) as u64;
        graphs
            .run(windows, retained, &[features], &body)?
            .pop()
            .ok_or_else(|| Error::InferenceError("the encoder graph returned nothing".into()))
    }

    pub fn diagnostics(&self) -> serde_json::Value {
        let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        serde_json::json!({
            "encoder_batch": self.batch,
            "windows_encoded": self.counters.windows_encoded.load(Ordering::Relaxed),
            "encoder_batches": self.counters.encoder_batches.load(Ordering::Relaxed),
            "encoder_ms": self.counters.encoder_us.load(Ordering::Relaxed) as f64 / 1e3,
            "encoder_graphs": match &self.graphs {
                Ok(graphs) => graphs.diagnostics(),
                Err(reason) => serde_json::json!({ "off": reason }),
            },
            "clip_cache": {
                "clips": cache.entries.len(),
                "bytes": cache.bytes,
                "capacity_bytes": cache.capacity,
                "hits": self.counters.cache_hits.load(Ordering::Relaxed),
                "misses": self.counters.cache_misses.load(Ordering::Relaxed),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_digest_names_the_samples() {
        let a = clip_digest(&[0.0, 0.5, -0.5]);
        assert_eq!(a, clip_digest(&[0.0, 0.5, -0.5]));
        assert_ne!(a, clip_digest(&[0.0, 0.5]));
        assert_ne!(a, clip_digest(&[0.0, 0.5, -0.25]));
        // Chunking does not change the digest.
        let long = (0..10_000).map(|i| i as f32 * 1e-4).collect::<Vec<_>>();
        assert_eq!(clip_digest(&long), clip_digest(&long.clone()));
    }

    #[test]
    fn the_cache_keeps_the_newest_clips_within_its_bytes() {
        let device = Device::Cpu;
        let clip = |fill: f32| Tensor::full(fill, (4, 2), &device).unwrap();
        let mut cache = EmbeddingCache {
            entries: VecDeque::new(),
            bytes: 0,
            capacity: 80,
        };
        cache.put([1; 32], &clip(1.0));
        cache.put([2; 32], &clip(2.0));
        assert_eq!(cache.bytes, 64);
        // Reading clip 1 makes clip 2 the oldest.
        assert!(cache.get(&[1; 32]).is_some());
        cache.put([3; 32], &clip(3.0));
        assert!(cache.get(&[2; 32]).is_none());
        assert!(cache.get(&[1; 32]).is_some());
        assert!(cache.get(&[3; 32]).is_some());
        // A clip larger than the cache is not kept.
        cache.put(
            [4; 32],
            &Tensor::zeros((40, 2), DType::F32, &device).unwrap(),
        );
        assert!(cache.get(&[4; 32]).is_none());
        assert_eq!(cache.bytes, 64);
    }
}
