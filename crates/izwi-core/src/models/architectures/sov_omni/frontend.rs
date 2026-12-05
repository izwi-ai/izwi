//! The log-mel front end and the 30 s window plan.
//!
//! The reference processor cuts the **waveform** into 30 s pieces first and
//! runs the Whisper feature extractor on each piece by itself, padded to
//! 30 s: the `max - 8` clamp sees one window only, and no STFT frame reads
//! samples from two windows. (SOV-Transcribe extracts over the whole clip;
//! this model was trained the other way.)
//!
//! A window's embedding count comes from its valid mel frames (one per hop
//! that starts inside the audio): `enc = (valid - 1) / 2 + 1`,
//! `tokens = ceil(enc / stack)`. The encoder still runs on all 3,000
//! frames, unmasked, so the last kept embedding of a short window mixes
//! real frames with the encoder's output for padding, as in training.

use std::sync::Arc;

use candle_core::{Device, Tensor};

use super::config::SovOmniConfig;
use crate::audio::{MelConfig, MelNorm, MelScale, MelSpectrogram};
use crate::error::{Error, Result};

/// A clip's normalized log-mel features, frame-major: window `w`, frame `t`,
/// bin `m` is `data[(w * frames + t) * n_mels + m]`.
#[derive(Clone)]
pub struct OmniMel {
    pub windows: usize,
    pub frames_per_window: usize,
    pub n_mels: usize,
    /// Embeddings each window contributes to the prompt.
    pub window_tokens: Vec<usize>,
    data: Arc<Vec<f32>>,
}

impl std::fmt::Debug for OmniMel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OmniMel")
            .field("windows", &self.windows)
            .field("frames_per_window", &self.frames_per_window)
            .field("window_tokens", &self.window_tokens)
            .finish()
    }
}

impl OmniMel {
    pub fn host_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }

    /// The frame-major values of every window.
    pub fn values(&self) -> &[f32] {
        &self.data
    }

    /// Embeddings the whole clip contributes.
    pub fn tokens(&self) -> usize {
        self.window_tokens.iter().sum()
    }

    /// Windows `first..first + count` as the encoder's input
    /// `[count, n_mels, frames]` F32 on `device`.
    pub fn window_tensor(&self, first: usize, count: usize, device: &Device) -> Result<Tensor> {
        if count == 0 || first + count > self.windows {
            return Err(Error::InvalidInput(format!(
                "windows {first}+{count} are outside a {}-window clip",
                self.windows
            )));
        }
        let (frames, bins) = (self.frames_per_window, self.n_mels);
        let mut out = vec![0f32; count * bins * frames];
        for window in 0..count {
            let source = &self.data[(first + window) * frames * bins..][..frames * bins];
            let target = &mut out[window * bins * frames..][..bins * frames];
            for (frame, values) in source.chunks_exact(bins).enumerate() {
                for (bin, value) in values.iter().enumerate() {
                    target[bin * frames + frame] = *value;
                }
            }
        }
        Ok(Tensor::from_vec(out, (count, bins, frames), device)?)
    }
}

pub struct OmniMelFrontend {
    config: SovOmniConfig,
    mel: MelSpectrogram,
}

impl OmniMelFrontend {
    pub fn new(config: &SovOmniConfig) -> Result<Self> {
        let f = &config.frontend;
        let mel = MelSpectrogram::new(MelConfig {
            sample_rate: f.sample_rate,
            n_fft: f.n_fft,
            win_length: None,
            hop_length: f.hop_length,
            n_mels: f.n_mels,
            f_min: 0.0,
            f_max: (f.sample_rate / 2) as f32,
            // Normalized below, after the extra STFT frame is dropped.
            normalize: false,
            mel_scale: MelScale::Slaney,
            mel_norm: MelNorm::Slaney,
        })?;
        Ok(Self {
            config: config.clone(),
            mel,
        })
    }

    pub fn sample_rate(&self) -> usize {
        self.config.frontend.sample_rate
    }

    /// Features of `samples` (mono, at the front end's rate), each 30 s
    /// piece extracted and normalized on its own.
    pub fn compute(&self, samples: &[f32]) -> Result<OmniMel> {
        let f = &self.config.frontend;
        let windows = self.config.windows_for_samples(samples.len());
        let per_window = f.window_frames * f.n_mels;
        let mut data = Vec::with_capacity(windows * per_window);
        let mut window_tokens = Vec::with_capacity(windows);
        let mut padded = vec![0f32; f.window_samples];
        for window in 0..windows {
            let start = (window * f.window_samples).min(samples.len());
            let end = (start + f.window_samples).min(samples.len());
            let piece = &samples[start..end];
            padded[..piece.len()].copy_from_slice(piece);
            padded[piece.len()..].fill(0.0);
            let (mut flat, frames) = self.mel.compute_flat(&padded)?;
            if frames < f.window_frames {
                return Err(Error::InferenceError(format!(
                    "the STFT produced {frames} frames for {}",
                    f.window_frames
                )));
            }
            // `WhisperFeatureExtractor` drops the STFT's last frame.
            flat.truncate(per_window);
            MelSpectrogram::whisper_normalize_flat(&mut flat);
            data.extend_from_slice(&flat);
            window_tokens.push(self.config.tokens_for_window_samples(piece.len()));
        }
        Ok(OmniMel {
            windows,
            frames_per_window: f.window_frames,
            n_mels: f.n_mels,
            window_tokens,
            data: Arc::new(data),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frontend() -> OmniMelFrontend {
        OmniMelFrontend::new(&super::super::config::tests::published()).unwrap()
    }

    fn tone(samples: usize, amplitude: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| amplitude * (i as f32 * 0.05).sin())
            .collect()
    }

    #[test]
    fn a_clip_is_cut_into_whole_windows_with_their_own_token_counts() {
        let frontend = frontend();
        for (samples, tokens) in [
            (1usize, vec![1usize]),
            (160_000, vec![63]),
            (480_000, vec![188]),
            (480_001, vec![188, 1]),
            (1_000_000, vec![188, 188, 16]),
        ] {
            let mel = frontend.compute(&tone(samples, 0.3)).unwrap();
            assert_eq!(mel.window_tokens, tokens, "{samples} samples");
            assert_eq!(mel.values().len(), tokens.len() * 3000 * 128);
        }
    }

    #[test]
    fn each_window_is_normalized_on_its_own() {
        // A loud first window and a near-silent second one: the second
        // window's features are what the quiet audio gives alone.
        let frontend = frontend();
        let mut samples = tone(480_000, 0.8);
        samples.extend(tone(240_000, 1e-4));
        let whole = frontend.compute(&samples).unwrap();
        let alone = frontend.compute(&samples[480_000..]).unwrap();
        assert_eq!(whole.windows, 2);
        assert_eq!(&whole.values()[3000 * 128..], alone.values());
        let first = frontend.compute(&samples[..480_000]).unwrap();
        assert_eq!(&whole.values()[..3000 * 128], first.values());
    }

    #[test]
    fn a_window_tensor_is_channel_major() {
        let frontend = frontend();
        let mel = frontend.compute(&tone(600_000, 0.3)).unwrap();
        let tensor = mel.window_tensor(1, 1, &Device::Cpu).unwrap();
        assert_eq!(tensor.dims(), &[1, 128, 3000]);
        let values = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (frame, bin) = (17, 5);
        assert_eq!(
            values[bin * 3000 + frame],
            mel.values()[(3000 + frame) * 128 + bin]
        );
        assert!(mel.window_tensor(1, 2, &Device::Cpu).is_err());
    }
}
