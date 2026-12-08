//! Cohere Transcribe 2's audio front end and its long-audio cuts.
//!
//! 16 kHz mono; pre-emphasis; a centred STFT (`n_fft` 512, a symmetric
//! 400-sample Hann window, hop 160, zero padding); power spectrum; 128 Slaney
//! mel bins with Slaney normalisation; `log(mel + 2^-24)`; then each mel bin
//! is normalised over the clip's own frames (mean, unbiased variance,
//! `std + 1e-5`). A clip of `n` samples gives `n / 160` frames.
//!
//! The reference adds dither (noise of 1e-5 seeded by the clip length)
//! before pre-emphasis. This front end adds none: the outputs are
//! deterministic, and they are the ones the model's bundled reference
//! outputs list for the undithered run.
//!
//! Audio of up to 30 s is one piece. Longer audio is cut into pieces of at
//! most 35 s with no overlap: each cut lands on the quietest 100 ms window
//! in the last 5 s of the 35 s span.

use std::ops::Range;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::error::{Error, Result};

use super::config::CohereTranscribe2ProcessorConfig;

pub const COHERE_TRANSCRIBE2_SAMPLE_RATE: u32 = 16_000;
/// The longest piece one encoder pass takes, in seconds.
pub const COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS: f32 = 35.0;
/// Audio up to this long runs whole.
pub const COHERE_TRANSCRIBE2_WHOLE_AUDIO_SECONDS: f32 = 30.0;
/// Encoder frames per second of audio (10 ms mel frames, subsampled by 8).
pub const COHERE_TRANSCRIBE2_ENCODER_FRAMES_PER_SECOND: f32 = 12.5;

/// `log` guard: 2^-24.
const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8;
const NORMALIZE_EPSILON: f32 = 1e-5;
/// The window the quietest point of a cut is searched with, in samples.
const QUIET_WINDOW_SAMPLES: usize = 1_600;
/// Clips shorter than this are zero-padded to it, so every clip has frames
/// to normalise over and at least one encoder frame.
const MIN_SAMPLES: usize = 1_600;

/// One clip's normalised log-mel features, row-major `[frames][bins]`.
#[derive(Debug, Clone, PartialEq)]
pub struct CohereTranscribe2Features {
    pub mel: Vec<f32>,
    pub frames: usize,
    pub bins: usize,
    /// Samples the features were computed from (after any minimum padding).
    pub samples: usize,
}

impl CohereTranscribe2Features {
    pub fn seconds(&self) -> f32 {
        self.samples as f32 / COHERE_TRANSCRIBE2_SAMPLE_RATE as f32
    }
}

/// One triangular mel filter: its first FFT bin and its weights.
#[derive(Debug, Clone)]
struct MelFilter {
    first_bin: usize,
    weights: Vec<f32>,
}

pub struct CohereTranscribe2Frontend {
    n_fft: usize,
    hop: usize,
    preemphasis: f32,
    /// The window, centred in `n_fft` samples.
    window: Vec<f32>,
    filters: Vec<MelFilter>,
    fft: Arc<dyn Fft<f32>>,
    max_chunk_samples: usize,
    whole_audio_samples: usize,
    boundary_search_samples: usize,
}

impl std::fmt::Debug for CohereTranscribe2Frontend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereTranscribe2Frontend")
            .field("n_fft", &self.n_fft)
            .field("hop", &self.hop)
            .field("bins", &self.filters.len())
            .finish()
    }
}

impl CohereTranscribe2Frontend {
    pub fn new(config: &CohereTranscribe2ProcessorConfig) -> Result<Self> {
        let extractor = &config.feature_extractor;
        let n_fft = extractor.n_fft;
        let win = extractor.win_length;
        let mut window = vec![0.0_f32; n_fft];
        let left = (n_fft - win) / 2;
        for (index, value) in window[left..left + win].iter_mut().enumerate() {
            // Symmetric Hann.
            let phase = 2.0 * std::f64::consts::PI * index as f64 / (win as f64 - 1.0);
            *value = (0.5 - 0.5 * phase.cos()) as f32;
        }
        let sample_rate = extractor.sampling_rate as f64;
        let filters = slaney_mel_filters(
            n_fft / 2 + 1,
            extractor.feature_size,
            0.0,
            sample_rate / 2.0,
            sample_rate,
        );
        let seconds = |value: f64| (value * sample_rate).round().max(1.0) as usize;
        let max_chunk_samples = seconds(extractor.max_audio_clip_s);
        let boundary_search_samples = seconds(extractor.overlap_chunk_second);
        if boundary_search_samples >= max_chunk_samples {
            return Err(Error::ModelLoadError(
                "Cohere Transcribe 2 processor config: the cut search window is not shorter than a chunk"
                    .into(),
            ));
        }
        Ok(Self {
            n_fft,
            hop: extractor.hop_length,
            preemphasis: extractor.preemphasis as f32,
            window,
            filters,
            fft: FftPlanner::<f32>::new().plan_fft_forward(n_fft),
            max_chunk_samples,
            whole_audio_samples: max_chunk_samples - boundary_search_samples,
            boundary_search_samples,
        })
    }

    pub fn bins(&self) -> usize {
        self.filters.len()
    }

    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Mel frames a clip of `samples` gives.
    pub fn frames_for(&self, samples: usize) -> usize {
        samples.max(MIN_SAMPLES) / self.hop
    }

    /// The longest piece of one encoder pass, in samples.
    pub fn max_chunk_samples(&self) -> usize {
        self.max_chunk_samples
    }

    /// Normalised log-mel features of one clip of at most one chunk.
    pub fn extract(&self, samples: &[f32]) -> Result<CohereTranscribe2Features> {
        if samples.len() > self.max_chunk_samples {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 encodes at most {} samples per piece, got {}",
                self.max_chunk_samples,
                samples.len()
            )));
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 audio has a non-finite sample".into(),
            ));
        }
        let length = samples.len().max(MIN_SAMPLES);
        let half = self.n_fft / 2;
        // Pre-emphasised signal with `half` zeros on each side (the
        // centred STFT's padding).
        let mut signal = vec![0.0_f32; length + 2 * half];
        if let Some(first) = samples.first() {
            signal[half] = *first;
        }
        for index in 1..samples.len() {
            signal[half + index] = samples[index] - self.preemphasis * samples[index - 1];
        }

        let frames = length / self.hop;
        let bins = self.filters.len();
        let mut mel = vec![0.0_f32; frames * bins];
        let mut buffer = vec![Complex::new(0.0_f32, 0.0); self.n_fft];
        let mut scratch = vec![Complex::new(0.0_f32, 0.0); self.fft.get_inplace_scratch_len()];
        let mut power = vec![0.0_f32; half + 1];
        for frame in 0..frames {
            let start = frame * self.hop;
            for (slot, (sample, weight)) in buffer.iter_mut().zip(
                signal[start..start + self.n_fft]
                    .iter()
                    .zip(self.window.iter()),
            ) {
                *slot = Complex::new(sample * weight, 0.0);
            }
            self.fft.process_with_scratch(&mut buffer, &mut scratch);
            for (value, bin) in power.iter_mut().zip(buffer.iter()) {
                *value = bin.re * bin.re + bin.im * bin.im;
            }
            let row = &mut mel[frame * bins..(frame + 1) * bins];
            for (value, filter) in row.iter_mut().zip(self.filters.iter()) {
                let energy: f32 = filter
                    .weights
                    .iter()
                    .zip(power[filter.first_bin..].iter())
                    .map(|(weight, power)| weight * power)
                    .sum();
                *value = (energy + LOG_ZERO_GUARD).ln();
            }
        }

        // Per-bin normalisation over the clip's frames.
        let count = frames as f64;
        for bin in 0..bins {
            let mut sum = 0.0_f64;
            for frame in 0..frames {
                sum += mel[frame * bins + bin] as f64;
            }
            let mean = (sum / count) as f32;
            let mut squares = 0.0_f64;
            for frame in 0..frames {
                let centred = mel[frame * bins + bin] - mean;
                squares += (centred * centred) as f64;
            }
            let std = (squares / (count - 1.0).max(1.0)).sqrt() as f32;
            let scale = 1.0 / (std + NORMALIZE_EPSILON);
            for frame in 0..frames {
                let value = &mut mel[frame * bins + bin];
                *value = (*value - mean) * scale;
            }
        }
        Ok(CohereTranscribe2Features {
            mel,
            frames,
            bins,
            samples: length,
        })
    }

    /// The pieces a clip is transcribed in: itself when it is at most 30 s,
    /// otherwise consecutive pieces of at most 35 s, each cut at the
    /// quietest 100 ms window of the span's last 5 s.
    pub fn plan_chunks(&self, samples: &[f32]) -> Vec<Range<usize>> {
        let total = samples.len();
        if total <= self.whole_audio_samples || total <= self.max_chunk_samples {
            // One piece: the whole clip as a single range.
            #[allow(clippy::single_range_in_vec_init)]
            return vec![0..total];
        }
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < total {
            if start + self.max_chunk_samples >= total {
                chunks.push(start..total);
                break;
            }
            let search_end = start + self.max_chunk_samples;
            let search_start = search_end - self.boundary_search_samples;
            let cut = quietest_window(samples, search_start, search_end)
                .max(start + 1)
                .min(total);
            chunks.push(start..cut);
            start = cut;
        }
        chunks
    }
}

/// The start of the quietest `QUIET_WINDOW_SAMPLES` window of
/// `samples[start..end]`, stepping by one window; the span's middle when it
/// is no longer than a window.
fn quietest_window(samples: &[f32], start: usize, end: usize) -> usize {
    let length = end - start;
    if length <= QUIET_WINDOW_SAMPLES {
        return (start + end) / 2;
    }
    let mut quietest = start;
    let mut min_energy = f32::INFINITY;
    let mut offset = 0;
    while offset < length - QUIET_WINDOW_SAMPLES {
        let window = &samples[start + offset..start + offset + QUIET_WINDOW_SAMPLES];
        let energy = (window.iter().map(|sample| sample * sample).sum::<f32>()
            / QUIET_WINDOW_SAMPLES as f32)
            .sqrt();
        if energy < min_energy {
            min_energy = energy;
            quietest = start + offset;
        }
        offset += QUIET_WINDOW_SAMPLES;
    }
    quietest
}

fn hertz_to_slaney_mel(hertz: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let log_step = 27.0 / 6.4_f64.ln();
    if hertz >= MIN_LOG_HERTZ {
        MIN_LOG_MEL + (hertz / MIN_LOG_HERTZ).ln() * log_step
    } else {
        3.0 * hertz / 200.0
    }
}

fn slaney_mel_to_hertz(mel: f64) -> f64 {
    const MIN_LOG_HERTZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let log_step = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HERTZ * (log_step * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Triangular filters on the Slaney mel scale with Slaney (area)
/// normalisation, computed in F64 and stored as each filter's non-zero run.
fn slaney_mel_filters(
    frequency_bins: usize,
    mel_bins: usize,
    min_hertz: f64,
    max_hertz: f64,
    sample_rate: f64,
) -> Vec<MelFilter> {
    let mel_min = hertz_to_slaney_mel(min_hertz);
    let mel_max = hertz_to_slaney_mel(max_hertz);
    let edges = (0..mel_bins + 2)
        .map(|index| {
            let mel = mel_min + (mel_max - mel_min) * index as f64 / (mel_bins + 1) as f64;
            slaney_mel_to_hertz(mel)
        })
        .collect::<Vec<_>>();
    let nyquist = (sample_rate / 2.0).floor();
    let fft_hertz = (0..frequency_bins)
        .map(|bin| nyquist * bin as f64 / (frequency_bins - 1) as f64)
        .collect::<Vec<_>>();
    (0..mel_bins)
        .map(|filter| {
            let (lower, centre, upper) = (edges[filter], edges[filter + 1], edges[filter + 2]);
            let norm = 2.0 / (upper - lower);
            let dense = fft_hertz
                .iter()
                .map(|hertz| {
                    let down = (hertz - lower) / (centre - lower);
                    let up = (upper - hertz) / (upper - centre);
                    (down.min(up).max(0.0) * norm) as f32
                })
                .collect::<Vec<_>>();
            let first_bin = dense.iter().position(|weight| *weight != 0.0).unwrap_or(0);
            let last_bin = dense
                .iter()
                .rposition(|weight| *weight != 0.0)
                .map_or(first_bin, |bin| bin + 1);
            MelFilter {
                first_bin,
                weights: dense[first_bin..last_bin].to_vec(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROCESSOR: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/nano/processor_config.json");

    fn frontend() -> CohereTranscribe2Frontend {
        CohereTranscribe2Frontend::new(
            &CohereTranscribe2ProcessorConfig::from_json(PROCESSOR).unwrap(),
        )
        .unwrap()
    }

    fn tone(samples: usize, hertz: f32) -> Vec<f32> {
        (0..samples)
            .map(|index| {
                (2.0 * std::f32::consts::PI * hertz * index as f32 / 16_000.0).sin() * 0.3
                    + ((index * 7919) % 101) as f32 * 1e-4
            })
            .collect()
    }

    #[test]
    fn a_clip_gives_one_frame_per_hop_and_normalised_bins() {
        let frontend = frontend();
        let features = frontend.extract(&tone(16_080, 440.0)).unwrap();
        assert_eq!(features.frames, 100);
        assert_eq!(features.bins, 128);
        assert_eq!(features.mel.len(), 100 * 128);
        assert_eq!(frontend.frames_for(16_080), 100);
        for bin in [0, 17, 127] {
            let column = (0..features.frames)
                .map(|frame| features.mel[frame * 128 + bin] as f64)
                .collect::<Vec<_>>();
            let mean = column.iter().sum::<f64>() / 100.0;
            let variance = column.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 99.0;
            assert!(mean.abs() < 1e-3, "bin {bin} mean {mean}");
            assert!(
                (variance - 1.0).abs() < 1e-2,
                "bin {bin} variance {variance}"
            );
        }
    }

    #[test]
    fn the_mel_filters_are_the_slaney_bank() {
        let filters = slaney_mel_filters(257, 128, 0.0, 8_000.0, 16_000.0);
        assert_eq!(filters.len(), 128);
        // Slaney normalisation gives every triangle unit area: the weights
        // of a filter much wider than the 31.25 Hz bin spacing sum to one
        // over that spacing.
        for filter in &filters[100..] {
            let area = filter.weights.iter().sum::<f32>() * 31.25;
            assert!((area - 1.0).abs() < 0.02, "area {area}");
        }
        // Filters widen above 1 kHz, so their peaks fall.
        let peak = |filter: &MelFilter| filter.weights.iter().cloned().fold(0.0_f32, f32::max);
        assert!(peak(&filters[120]) < peak(&filters[3]) * 0.3);
        // Every filter touches at least one bin and stays inside the
        // spectrum.
        for filter in &filters {
            assert!(!filter.weights.is_empty());
            assert!(filter.first_bin + filter.weights.len() <= 257);
        }
    }

    #[test]
    fn silence_and_short_clips_are_finite() {
        let frontend = frontend();
        let features = frontend.extract(&vec![0.0; 16_000]).unwrap();
        assert!(features.mel.iter().all(|value| *value == 0.0));
        let features = frontend.extract(&tone(200, 300.0)).unwrap();
        assert_eq!(features.frames, 10);
        assert!(features.mel.iter().all(|value| value.is_finite()));
        assert!(frontend.extract(&[f32::NAN; 400]).is_err());
        assert!(frontend.extract(&vec![0.0; 16_000 * 35 + 1]).is_err());
    }

    #[test]
    #[allow(clippy::single_range_in_vec_init)]
    fn audio_up_to_thirty_five_seconds_is_one_piece() {
        let frontend = frontend();
        assert_eq!(frontend.plan_chunks(&vec![0.1; 16_000 * 30]), [0..480_000]);
        assert_eq!(frontend.plan_chunks(&vec![0.1; 16_000 * 35]), [0..560_000]);
        assert_eq!(frontend.plan_chunks(&[]), [0..0]);
    }

    #[test]
    fn long_audio_is_cut_at_the_quietest_window_without_overlap() {
        let frontend = frontend();
        let mut samples = tone(16_000 * 80, 220.0);
        // A quiet 100 ms window 32 s in, on the search grid (30 s + 20
        // windows), and another 3.2 s before the second span's end.
        let first_quiet = 16_000 * 30 + 20 * 1_600;
        samples[first_quiet..first_quiet + 1_600].fill(0.0);
        let second_quiet = first_quiet + 16_000 * 30 + 12 * 1_600;
        samples[second_quiet..second_quiet + 1_600].fill(0.0);
        let chunks = frontend.plan_chunks(&samples);
        assert_eq!(chunks[0], 0..first_quiet);
        assert_eq!(chunks[1], first_quiet..second_quiet);
        assert_eq!(chunks.last().unwrap().end, samples.len());
        for pair in chunks.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
        }
        assert!(chunks.iter().all(|chunk| chunk.len() <= 16_000 * 35));
    }
}
