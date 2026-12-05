//! The loaded model: the audio tower, the decoder, and the embedding of a
//! prompt span whose audio slots take a clip's embeddings.
//!
//! `chat.rs` serves it (prompt, sampling, reply text, engine state); this
//! file holds what is the same for any use of the weights.

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};

use super::audio::OmniAudioTower;
use super::checkpoint::OmniCheckpoint;
use super::config::SovOmniConfig;
use super::decoder::state::OmniCaches;
use super::decoder::{DecoderFastPaths, OmniDecoder, SpanRow};
use super::precision::{backend_of, compute_dtype, require_serving_backend_for};
use crate::backends::DeviceProfile;
use crate::error::{Error, Result};

/// Kill switch of the fused MLP activation (`kernels::gelu_gate`).
pub const FUSED_GATE_ENV: &str = "IZWI_SOV_OMNI_FUSED_GATE";
/// Kill switch of the fused q/k norm and rotation (`kernels::qk_norm_rope`).
pub const FUSED_QK_ENV: &str = "IZWI_SOV_OMNI_FUSED_QK";

/// Relative L2 bound of a fused kernel against the composed form at load
/// (BF16 on CUDA: the two round at different points).
const FAST_PATH_CHECK_LIMIT: f64 = 2e-2;

/// What the load-time checks found.
#[derive(Debug, Clone, Default)]
pub struct OmniLoadChecks {
    pub load_seconds: f64,
    /// The fused activation's relative error, or why it is off.
    pub fused_gate: Option<std::result::Result<f64, String>>,
    /// The fused q/k path's relative error, or why it is off.
    pub fused_qk: Option<std::result::Result<f64, String>>,
}

/// The audio embeddings a span needs: `used` of `features`' rows belong to
/// slots before the span, and only the span's first `prompt` tokens are
/// prompt tokens (a generated token is never an audio slot, whatever its
/// id).
pub struct SpanAudio<'a> {
    pub features: &'a Tensor,
    pub used: usize,
    pub prompt: usize,
}

pub struct SovOmniModel {
    model_dir: PathBuf,
    device: Device,
    dtype: DType,
    config: SovOmniConfig,
    tower: OmniAudioTower,
    decoder: OmniDecoder,
    checks: OmniLoadChecks,
}

impl std::fmt::Debug for SovOmniModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SovOmniModel")
            .field("model_dir", &self.model_dir)
            .field("device", &backend_of(&self.device))
            .field("dtype", &self.dtype)
            .finish()
    }
}

fn check_fast_path(
    env: &str,
    check: impl FnOnce() -> Result<f64>,
) -> std::result::Result<f64, String> {
    if !crate::env::flag_or(env, true) {
        return Err(format!("{env} is off"));
    }
    match check() {
        Ok(error) if error.is_finite() && error <= FAST_PATH_CHECK_LIMIT => Ok(error),
        Ok(error) => Err(format!(
            "the kernel deviates from the composed form by {error:.3e}"
        )),
        Err(error) => Err(format!("the kernel's check failed: {error}")),
    }
}

impl SovOmniModel {
    /// Loads the published model. It serves on CUDA only: any other device
    /// is refused before a weight is read.
    pub fn load(model_dir: &Path, device: &DeviceProfile) -> Result<Self> {
        require_serving_backend_for(model_dir, &device.device)?;
        Self::load_on(model_dir, &device.device)
    }

    /// Loads on `device` without the serving gate: CUDA, or the CPU as the
    /// test reference for a synthetic checkpoint.
    pub fn load_on(model_dir: &Path, device: &Device) -> Result<Self> {
        let started = Instant::now();
        let dtype = compute_dtype(device)?;
        let config = SovOmniConfig::load(model_dir)?;
        let checkpoint = OmniCheckpoint::open(model_dir, &config)?;
        for &eos in &config.eos_token_ids {
            if eos as usize >= config.decoder.vocab {
                return Err(Error::ModelLoadError(format!(
                    "SOV-Omni: stop token {eos} is outside the vocabulary"
                )));
            }
        }
        let tower = OmniAudioTower::load(&checkpoint, &config, device, dtype)?;
        let mut decoder = OmniDecoder::load(&checkpoint, &config, device, dtype)?;
        drop(checkpoint);
        // The fused kernels serve only after they agree with the composed
        // form on a probe; otherwise the composed form serves every call
        // and the diagnostics say why.
        let mut checks = OmniLoadChecks::default();
        if device.is_cuda() {
            let gate = check_fast_path(FUSED_GATE_ENV, || decoder.check_fused_gate(4));
            let qk = check_fast_path(FUSED_QK_ENV, || decoder.check_fused_qk(4));
            for (name, outcome) in [("activation", &gate), ("q/k", &qk)] {
                if let Err(reason) = outcome {
                    tracing::warn!("SOV-Omni: the fused {name} kernel is off: {reason}");
                }
            }
            decoder.set_fast_paths(DecoderFastPaths {
                fused_gate: gate.is_ok(),
                fused_qk: qk.is_ok(),
            });
            checks.fused_gate = Some(gate);
            checks.fused_qk = Some(qk);
        }
        checks.load_seconds = started.elapsed().as_secs_f64();
        let model = Self {
            model_dir: model_dir.to_path_buf(),
            device: device.clone(),
            dtype,
            tower,
            decoder,
            checks,
            config,
        };
        tracing::info!(
            "Loaded SOV-Omni-1-Mini from {:?} on {:?} ({:?}), {:.1} GiB resident, in {:.1} s",
            model_dir,
            backend_of(device),
            dtype,
            model.resident_bytes() as f64 / (1u64 << 30) as f64,
            model.checks.load_seconds
        );
        Ok(model)
    }

    pub fn config(&self) -> &SovOmniConfig {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn tower(&self) -> &OmniAudioTower {
        &self.tower
    }

    #[cfg(test)]
    pub(crate) fn tower_mut(&mut self) -> &mut OmniAudioTower {
        &mut self.tower
    }

    pub fn decoder(&self) -> &OmniDecoder {
        &self.decoder
    }

    #[cfg(test)]
    pub(crate) fn decoder_mut(&mut self) -> &mut OmniDecoder {
        &mut self.decoder
    }

    pub fn checks(&self) -> &OmniLoadChecks {
        &self.checks
    }

    pub fn resident_bytes(&self) -> usize {
        self.tower.resident_bytes() + self.decoder.resident_bytes()
    }

    /// Whether a prompt id is an audio slot. A prompt names each slot by an
    /// id past the vocabulary derived from its clip (`chat::slot_ids`), so
    /// two prompts share a token prefix only where they share the audio.
    pub fn is_audio_slot(&self, id: u32) -> bool {
        id as usize >= self.config.decoder.vocab
    }

    /// Audio slots among `ids`.
    pub fn audio_slots(&self, ids: &[u32]) -> usize {
        ids.iter().filter(|id| self.is_audio_slot(**id)).count()
    }

    /// The decoder inputs of `ids`, `[ids, hidden]` in the compute dtype:
    /// scaled text embeddings, with each audio slot of the prompt part
    /// taking the next row of `audio.features` (unscaled). An id past the
    /// vocabulary anywhere else is an error.
    pub fn embed_span(&self, ids: &[u32], audio: Option<SpanAudio<'_>>) -> Result<Tensor> {
        let prompt = audio
            .as_ref()
            .map_or(0, |audio| audio.prompt.min(ids.len()));
        let slot = |index: usize| index < prompt && self.is_audio_slot(ids[index]);
        let Some(audio) = audio.filter(|_| (0..prompt).any(slot)) else {
            return Ok(self.decoder.embed_text(ids)?.to_dtype(self.dtype)?);
        };
        // A slot's own id has no embedding row; the audio token's stands in
        // until the clip's embedding replaces it.
        let text_ids = (0..ids.len())
            .map(|index| {
                if slot(index) {
                    self.config.audio_token_id
                } else {
                    ids[index]
                }
            })
            .collect::<Vec<_>>();
        let text = self.decoder.embed_text(&text_ids)?.to_dtype(self.dtype)?;
        let needed = self.audio_slots(&ids[..prompt]);
        let (available, hidden) = audio.features.dims2()?;
        if audio.used + needed > available || hidden != self.config.decoder.hidden {
            return Err(Error::InferenceError(format!(
                "a span needs audio embeddings {}..{} of {available}",
                audio.used,
                audio.used + needed
            )));
        }
        let features = audio
            .features
            .narrow(0, audio.used, needed)?
            .to_device(&self.device)?
            .to_dtype(self.dtype)?;
        // Runs of text rows and of audio rows, in order.
        let mut pieces = Vec::new();
        let mut taken = 0usize;
        let mut start = 0usize;
        while start < ids.len() {
            let is_slot = slot(start);
            let mut end = start + 1;
            while end < ids.len() && slot(end) == is_slot {
                end += 1;
            }
            if is_slot {
                pieces.push(features.narrow(0, taken, end - start)?);
                taken += end - start;
            } else {
                pieces.push(text.narrow(0, start, end - start)?);
            }
            start = end;
        }
        Ok(Tensor::cat(&pieces, 0)?)
    }

    /// Appends `embeds` at the caches' cursor and returns the last token's
    /// final hidden state, `[1, hidden]` F32. The span's keys and values
    /// are committed on success and aborted on an error.
    pub fn forward_span(&self, embeds: Tensor, caches: &mut OmniCaches) -> Result<Tensor> {
        self.decoder
            .forward_rows(&mut [SpanRow { embeds, caches }], None)
    }

    pub fn diagnostics(&self) -> serde_json::Value {
        let fast = |outcome: &Option<std::result::Result<f64, String>>| match outcome {
            Some(Ok(error)) => serde_json::json!({ "on": true, "check_error": error }),
            Some(Err(reason)) => serde_json::json!({ "on": false, "reason": reason }),
            None => serde_json::json!({ "on": false, "reason": "not on CUDA" }),
        };
        serde_json::json!({
            "load_seconds": self.checks.load_seconds,
            "resident_bytes": self.resident_bytes(),
            "compute_dtype": format!("{:?}", self.dtype),
            "fused_gate": fast(&self.checks.fused_gate),
            "fused_qk": fast(&self.checks.fused_qk),
            "decode_graphs": self.decoder.graph_diagnostics(),
            "audio": self.tower.diagnostics(),
        })
    }
}
