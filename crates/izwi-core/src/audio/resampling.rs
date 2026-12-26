//! Shared high-quality audio resampling primitives.
//!
//! This module is intentionally a primitive, not a blanket replacement for
//! model-specific preprocessing. Model adapters should opt into it one call site
//! at a time with fixture-backed parity tests.
//!
//! The response matches soxr's "HQ" recipe, which the reference pipelines get
//! from `librosa.resample` (`res_type="soxr_hq"`): an FFT resampler with a
//! near-ideal anti-alias filter changes the rate, then a linear-phase Kaiser
//! lowpass at the output rate gives soxr's passband (flat to 91.3 % of the
//! lower Nyquist) and its rolloff to -126 dB at the Nyquist. Without that
//! stage the 7.3-8 kHz band of 16 kHz speech passed whole where soxr removes
//! it, which moved forced-alignment word boundaries by up to 800 ms.

use rubato::audioadapter_buffers::direct::{SequentialSlice, SequentialSliceOfVecs};
use rubato::{Fft, FixedSync, Indexing, Resampler, WindowFunction};

use crate::error::{Error, Result};

const DEFAULT_FFT_RESAMPLE_CHUNK_FRAMES: usize = 4096;
/// soxr HQ's passband end, as a fraction of the lower rate's Nyquist.
const PASSBAND_END: f64 = 0.913;
/// soxr HQ's stopband rejection: (20 bits + 1) * 6.02 dB.
const STOPBAND_ATTENUATION_DB: f64 = 126.0;

/// The linear-phase lowpass that shapes the output band like soxr HQ: flat
/// to `PASSBAND_END` of the lower Nyquist, `STOPBAND_ATTENUATION_DB` down
/// from the Nyquist on (a Kaiser-windowed sinc, normalized to unit DC gain).
/// Odd length, so its delay is a whole number of samples.
fn passband_filter_taps(src_rate: u32, dst_rate: u32) -> Vec<f32> {
    let band_edge = f64::from(src_rate.min(dst_rate)) / 2.0;
    let rate = f64::from(dst_rate);
    let transition = band_edge * (1.0 - PASSBAND_END) / rate;
    let len = ((STOPBAND_ATTENUATION_DB - 7.95) / (2.285 * std::f64::consts::TAU * transition))
        .ceil() as usize
        | 1;
    let beta = 0.1102 * (STOPBAND_ATTENUATION_DB - 8.7);
    let cutoff = band_edge * (1.0 + PASSBAND_END) / 2.0 / rate;
    let half = (len - 1) as f64 / 2.0;
    let taps = (0..len)
        .map(|index| {
            let n = index as f64 - half;
            let x = 2.0 * cutoff * n;
            let sinc = if n == 0.0 {
                1.0
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            };
            let ratio = n / half;
            let window = bessel_i0(beta * (1.0 - ratio * ratio).max(0.0).sqrt()) / bessel_i0(beta);
            2.0 * cutoff * sinc * window
        })
        .collect::<Vec<_>>();
    let gain = taps.iter().sum::<f64>();
    taps.into_iter().map(|tap| (tap / gain) as f32).collect()
}

/// The modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    loop {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if term < sum * 1e-17 {
            return sum;
        }
        k += 1.0;
    }
}

/// Zero-phase FIR over a stream: output `i` is the filter centred on input
/// `i`, with zeros beyond both ends, so the output keeps the input's length
/// and timing. Each output is computed from the same window in the same
/// order whatever the push sizes, so streamed and whole-buffer output match
/// bit for bit.
struct PassbandFilter {
    taps: Vec<f32>,
    /// Inputs from the first one the next output needs, after `half` leading
    /// zeros at the start of the stream.
    window: Vec<f32>,
}

impl PassbandFilter {
    fn new(taps: Vec<f32>) -> Self {
        let half = taps.len() / 2;
        Self {
            taps,
            window: vec![0.0; half],
        }
    }

    fn push(&mut self, samples: &[f32], out: &mut Vec<f32>, workers: usize) {
        // A non-finite input would spread over a whole filter length.
        self.window.extend(
            samples
                .iter()
                .map(|sample| if sample.is_finite() { *sample } else { 0.0 }),
        );
        let len = self.taps.len();
        if self.window.len() < len {
            return;
        }
        let outputs = self.window.len() - len + 1;
        // Outputs do not depend on each other, so any split gives the same.
        let workers = workers.min(outputs.div_ceil(MIN_PARALLEL_FILTER_OUTPUTS));
        let first = out.len();
        out.resize(first + outputs, 0.0);
        let share = outputs.div_ceil(workers.max(1));
        let filter = |start: usize, out: &mut [f32]| {
            for (index, output) in out.iter_mut().enumerate() {
                let at = start + index;
                *output = dot(&self.taps, &self.window[at..at + len]);
            }
        };
        std::thread::scope(|scope| {
            let mut shares = out[first..].chunks_mut(share).enumerate();
            let own = shares.next();
            for (index, out) in shares {
                scope.spawn(move || filter(index * share, out));
            }
            if let Some((_, out)) = own {
                filter(0, out);
            }
        });
        self.window.drain(..outputs);
    }

    /// Flush the trailing outputs, which see zeros past the end.
    fn finish(&mut self, out: &mut Vec<f32>) {
        let half = self.taps.len() / 2;
        self.push(&vec![0.0; half], out, 1);
    }
}

/// Filter outputs worth a thread of their own (about a millisecond of work).
const MIN_PARALLEL_FILTER_OUTPUTS: usize = 16_384;
/// Resampler chunks worth a thread of their own (about 0.4 ms of work).
const MIN_PARALLEL_CHUNKS: usize = 16;

/// An eight-lane dot product: vectorizable, and the same summation order on
/// every call.
fn dot(taps: &[f32], window: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (taps_chunks, taps_tail) = taps.as_chunks::<8>();
    let (window_chunks, window_tail) = window.as_chunks::<8>();
    for (tap, sample) in taps_chunks.iter().zip(window_chunks) {
        for lane in 0..8 {
            lanes[lane] += tap[lane] * sample[lane];
        }
    }
    let tail = taps_tail
        .iter()
        .zip(window_tail)
        .map(|(tap, sample)| tap * sample)
        .sum::<f32>();
    lanes.iter().sum::<f32>() + tail
}

/// rubato's FFT resampler with both chunk sizes fixed, one FFT block per
/// chunk and the BlackmanHarris2 anti-alias window: the resampler rubato
/// 0.15's `FftFixedInOut` built.
fn fixed_fft_resampler(src_rate: u32, dst_rate: u32, chunk_frames: usize) -> Result<Fft<f32>> {
    Fft::<f32>::new_custom(
        src_rate as usize,
        dst_rate as usize,
        chunk_frames,
        1,
        1,
        WindowFunction::BlackmanHarris2,
        FixedSync::Both,
    )
    .map_err(|err| Error::AudioError(format!("Failed to construct resampler: {err}")))
}

/// Resample one chunk of mono `input` into `outbuffer`, reading only its
/// first `partial_len` frames when set (the rest of the chunk is silence).
/// Returns the input frames consumed and the output frames written.
fn process_mono_chunk(
    resampler: &mut Fft<f32>,
    input: &[f32],
    outbuffer: &mut [Vec<f32>],
    partial_len: Option<usize>,
) -> Result<(usize, usize)> {
    let failed = |err: &dyn std::fmt::Display| {
        Error::AudioError(format!("Failed to resample audio: {err}"))
    };
    let input = SequentialSlice::new(input, 1, input.len()).map_err(|err| failed(&err))?;
    let frames = outbuffer.first().map_or(0, Vec::len);
    let mut output =
        SequentialSliceOfVecs::new_mut(outbuffer, 1, frames).map_err(|err| failed(&err))?;
    let indexing = partial_len.map(|partial_len| Indexing {
        partial_len: Some(partial_len),
        ..Indexing::default()
    });
    resampler
        .process_into_buffer(&input, &mut output, indexing.as_ref())
        .map_err(|err| failed(&err))
}

/// Resample `input`, a whole number of `chunk`-frame chunks.
fn convert_chunks(
    resampler: &mut Fft<f32>,
    input: &[f32],
    chunk: usize,
    outbuffer: &mut [Vec<f32>],
) -> Result<Vec<f32>> {
    let mut converted = Vec::with_capacity(input.len() / chunk * resampler.output_frames_max());
    for input in input.chunks_exact(chunk) {
        let (_, written) = process_mono_chunk(resampler, input, outbuffer, None)?;
        converted.extend_from_slice(&outbuffer[0][..written]);
    }
    Ok(converted)
}

/// Incremental high-quality mono resampler.
///
/// Feed native-rate mono samples through [`Self::push`] and collect
/// canonical-rate output; [`Self::finish`] flushes the resampler's internal
/// tail. The first `output_delay` produced samples are held back so the
/// concatenated stream matches the whole-buffer [`resample_mono_high_quality`]
/// contract: the caller aligns the final buffer with
/// [`align_resampled_length`] once the total input length is known.
pub(crate) struct HighQualityResampler {
    resampler: Fft<f32>,
    outbuffer: Vec<Vec<f32>>,
    input_tail: Vec<f32>,
    delay: DelayHoldback,
    rates: (u32, u32),
    /// Rate-converted samples handed to `passband` so far.
    forwarded: usize,
    passband: PassbandFilter,
    finished: bool,
}

/// The resampler's leading output delay, cut from the start of the stream.
struct DelayHoldback {
    delay: usize,
    held: Vec<f32>,
    open: bool,
    /// Rate-converted samples seen, the delay included.
    produced_total: usize,
}

impl DelayHoldback {
    /// Append newly rate-converted samples to `converted`, minus the delay.
    fn pass(&mut self, produced: &[f32], converted: &mut Vec<f32>) {
        self.produced_total = self.produced_total.saturating_add(produced.len());
        if !self.open {
            converted.extend_from_slice(produced);
            return;
        }
        self.held.extend_from_slice(produced);
        if self.held.len() >= self.delay {
            converted.extend_from_slice(&self.held[self.delay..]);
            self.held.clear();
            self.open = false;
        }
    }
}

impl HighQualityResampler {
    pub(crate) fn new(src_rate: u32, dst_rate: u32) -> Result<Self> {
        if src_rate == 0 || dst_rate == 0 {
            return Err(Error::InvalidInput(
                "Resampling sample rates must be greater than zero".to_string(),
            ));
        }
        let resampler =
            fixed_fft_resampler(src_rate, dst_rate, DEFAULT_FFT_RESAMPLE_CHUNK_FRAMES)?;
        Ok(Self {
            outbuffer: vec![vec![0.0f32; resampler.output_frames_max()]; 1],
            delay: DelayHoldback {
                delay: resampler.output_delay(),
                held: Vec::new(),
                open: true,
                produced_total: 0,
            },
            resampler,
            input_tail: Vec::new(),
            rates: (src_rate, dst_rate),
            forwarded: 0,
            passband: PassbandFilter::new(passband_filter_taps(src_rate, dst_rate)),
            finished: false,
        })
    }

    /// Push native-rate mono samples, appending produced output to `out`.
    pub(crate) fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.push_parallel(samples, out, 1)
    }

    /// [`Self::push`] on up to `workers` threads. The output is the same to
    /// the bit whatever their number: a chunk's output depends on that chunk
    /// and the one before it, which a worker runs first to warm up.
    pub(crate) fn push_parallel(
        &mut self,
        samples: &[f32],
        out: &mut Vec<f32>,
        workers: usize,
    ) -> Result<()> {
        debug_assert!(!self.finished, "push after finish");
        self.input_tail.extend_from_slice(samples);
        // Both chunk sizes are fixed, so every chunk reads this many frames.
        let chunk = self.resampler.input_frames_next();
        let chunks = self.input_tail.len() / chunk;
        if chunks == 0 {
            return Ok(());
        }
        let ready = chunks * chunk;
        let mut converted = Vec::new();
        let workers = workers.min(chunks.div_ceil(MIN_PARALLEL_CHUNKS));
        if workers < 2 {
            for input in self.input_tail[..ready].chunks_exact(chunk) {
                let (_, written) =
                    process_mono_chunk(&mut self.resampler, input, &mut self.outbuffer, None)?;
                self.delay
                    .pass(&self.outbuffer[0][..written], &mut converted);
            }
        } else {
            let share = chunks.div_ceil(workers) * chunk;
            let input = &self.input_tail[..ready];
            let (src_rate, dst_rate) = self.rates;
            let resampler = &mut self.resampler;
            let outbuffer = &mut self.outbuffer;
            let shares = std::thread::scope(|scope| {
                let others = (share..ready)
                    .step_by(share)
                    .map(|start| {
                        scope.spawn(move || {
                            let mut resampler = fixed_fft_resampler(
                                src_rate,
                                dst_rate,
                                DEFAULT_FFT_RESAMPLE_CHUNK_FRAMES,
                            )?;
                            let mut outbuffer = vec![vec![0.0f32; resampler.output_frames_max()]];
                            let warm_up = &input[start - chunk..start];
                            process_mono_chunk(&mut resampler, warm_up, &mut outbuffer, None)?;
                            let share = &input[start..(start + share).min(ready)];
                            convert_chunks(&mut resampler, share, chunk, &mut outbuffer)
                        })
                    })
                    .collect::<Vec<_>>();
                // This thread takes the first share, whose warm-up the
                // stream's own resampler already holds.
                let mut shares = vec![convert_chunks(resampler, &input[..share], chunk, outbuffer)];
                shares.extend(others.into_iter().map(|worker| {
                    worker.join().unwrap_or_else(|_| {
                        Err(Error::AudioError("A resampling thread stopped".to_string()))
                    })
                }));
                shares
            });
            for share in shares {
                self.delay.pass(&share?, &mut converted);
            }
            // Leave the stream's resampler as if it had run every chunk.
            process_mono_chunk(
                &mut self.resampler,
                &self.input_tail[ready - chunk..ready],
                &mut self.outbuffer,
                None,
            )?;
        }
        self.input_tail.drain(..ready);
        self.forwarded += converted.len();
        self.passband.push(&converted, out, workers);
        Ok(())
    }

    /// Flush the retained input tail and the resampler's internal pipeline.
    ///
    /// `target_len` is the expected total canonical output length for the
    /// whole input stream (see [`target_sample_count`]). rubato keeps
    /// returning buffered frames for chunks of silence, so the flush
    /// must be bounded by the expected output length exactly like the
    /// whole-buffer implementation — an unbounded drain spins forever.
    pub(crate) fn finish(&mut self, out: &mut Vec<f32>, target_len: usize) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let flush_limit = target_len.saturating_add(self.delay.delay);
        // The rate-converted tail, cut or padded so the filter sees exactly
        // `target_len` samples and its zero padding starts where the output
        // ends, as in a whole-buffer filter of the aligned signal.
        let mut tail = Vec::new();
        if !self.input_tail.is_empty() {
            let (_consumed, written) = process_mono_chunk(
                &mut self.resampler,
                &self.input_tail,
                &mut self.outbuffer,
                Some(self.input_tail.len()),
            )?;
            self.delay.pass(&self.outbuffer[0][..written], &mut tail);
            self.input_tail.clear();
        }
        while self.delay.produced_total < flush_limit {
            let (_consumed, written) =
                process_mono_chunk(&mut self.resampler, &[], &mut self.outbuffer, Some(0))?;
            if written == 0 {
                break;
            }
            self.delay.pass(&self.outbuffer[0][..written], &mut tail);
        }
        tail.resize(target_len.saturating_sub(self.forwarded), 0.0);
        self.forwarded += tail.len();
        self.passband.push(&tail, out, 1);
        self.passband.finish(out);
        Ok(())
    }
}

/// Align streamed resampler output to the exact duration contract of the
/// whole-buffer API: truncate or zero-pad to the target length, then sanitize
/// non-finite samples.
pub(crate) fn align_resampled_length(output: &mut Vec<f32>, target_len: usize) {
    output.truncate(target_len);
    if output.len() < target_len {
        output.resize(target_len, 0.0);
    }
    for sample in output.iter_mut() {
        if !sample.is_finite() {
            *sample = 0.0;
        }
    }
}

pub fn resample_mono_high_quality(
    samples: &[f32],
    src_rate: u32,
    dst_rate: u32,
) -> Result<Vec<f32>> {
    if src_rate == 0 || dst_rate == 0 {
        return Err(Error::InvalidInput(
            "Resampling sample rates must be greater than zero".to_string(),
        ));
    }
    if samples.is_empty() || src_rate == dst_rate {
        return Ok(samples.to_vec());
    }

    let target_len = target_sample_count(samples.len(), src_rate, dst_rate);
    if target_len == 0 {
        return Ok(Vec::new());
    }

    let mut resampler = HighQualityResampler::new(src_rate, dst_rate)?;
    let mut output = Vec::with_capacity(target_len);
    resampler.push(samples, &mut output)?;
    resampler.finish(&mut output, target_len)?;
    align_resampled_length(&mut output, target_len);
    Ok(output)
}

pub fn target_sample_count(input_samples: usize, src_rate: u32, dst_rate: u32) -> usize {
    if src_rate == 0 || dst_rate == 0 || input_samples == 0 {
        return 0;
    }
    ((input_samples as u128 * dst_rate as u128 + (src_rate as u128 / 2)) / src_rate as u128)
        as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    /// Any number of threads gives the streamed output to the bit, whatever
    /// the window sizes, down- and upsampling.
    #[test]
    fn parallel_resampling_matches_one_thread_bit_for_bit() {
        let mut state = 1u32;
        let input = (0..700_000)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 16) as f32 / 65_536.0 - 0.5;
                0.4 * (index as f32 * 0.031).sin() + 0.2 * noise
            })
            .collect::<Vec<_>>();
        for (src_rate, dst_rate) in [(44_100, 16_000), (48_000, 16_000), (8_000, 16_000)] {
            let target = target_sample_count(input.len(), src_rate, dst_rate);
            let run = |window: usize, workers: usize| {
                let mut resampler = HighQualityResampler::new(src_rate, dst_rate).unwrap();
                let mut out = Vec::new();
                for part in input.chunks(window) {
                    resampler.push_parallel(part, &mut out, workers).unwrap();
                }
                resampler.finish(&mut out, target).unwrap();
                align_resampled_length(&mut out, target);
                out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            let one = run(1_152, 1);
            for (window, workers) in [(700_000, 4), (300_001, 3), (200_000, 7), (700_000, 1)] {
                assert!(
                    run(window, workers) == one,
                    "{src_rate} Hz, {workers} threads, windows of {window}"
                );
            }
        }
    }

    #[test]
    fn identity_resampling_preserves_samples() {
        let input = vec![0.0, 0.25, -0.5, 0.75];
        let output = resample_mono_high_quality(&input, 24_000, 24_000)
            .expect("identity resampling should pass");

        assert_eq!(output, input);
    }

    #[test]
    fn resampling_preserves_duration_sample_count() {
        let input = sine(440.0, 48_000, 4_800);
        let output =
            resample_mono_high_quality(&input, 48_000, 16_000).expect("resampling should pass");

        assert_eq!(output.len(), 1_600);
        assert!(output.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn target_sample_count_rounds_to_nearest_duration() {
        assert_eq!(target_sample_count(4_800, 48_000, 16_000), 1_600);
        assert_eq!(target_sample_count(44_100, 44_100, 16_000), 16_000);
        assert_eq!(target_sample_count(0, 44_100, 16_000), 0);
    }

    #[test]
    fn downsampling_attenuates_above_target_nyquist() {
        let high_frequency = sine(12_000.0, 48_000, 4_800);
        let linear = resample_linear_for_test(&high_frequency, 48_000, 16_000);
        let high_quality = resample_mono_high_quality(&high_frequency, 48_000, 16_000)
            .expect("resampling should pass");

        assert!(
            rms(&high_quality) < rms(&linear) * 0.5,
            "high-quality RMS {} should be clearly below linear RMS {}",
            rms(&high_quality),
            rms(&linear)
        );
    }

    /// The response matches soxr HQ (`librosa.resample`'s default): flat
    /// passband, the same rolloff above 7.3 kHz, no aliasing. The soxr gains
    /// were measured with python-soxr 1.1.0 (44.1/22.05 kHz input; 24/48 kHz
    /// differ by under 0.2 dB below 7.9 kHz).
    #[test]
    fn response_matches_soxr_hq_at_16k() {
        for src_rate in [44_100, 24_000] {
            for (frequency, soxr_db, tolerance_db) in [
                (1_000.0, 0.0, 0.05),
                (7_000.0, -0.01, 0.05),
                (7_400.0, -0.02, 0.1),
                (7_600.0, -2.84, 0.5),
                (7_800.0, -25.0, 1.5),
                (7_900.0, -52.9, 3.0),
            ] {
                let input = sine_f64(frequency, src_rate, src_rate as usize * 2);
                let output =
                    resample_mono_high_quality(&input, src_rate, 16_000).expect("resample");
                let gain = tone_gain_db(&output, frequency, 16_000);
                assert!(
                    (gain - soxr_db).abs() <= tolerance_db,
                    "{src_rate} Hz: {frequency} Hz at {gain:.2} dB, soxr {soxr_db} dB"
                );
            }
        }
        // 9 kHz at 44.1 kHz would alias to 7 kHz.
        let input = sine_f64(9_000.0, 44_100, 88_200);
        let output = resample_mono_high_quality(&input, 44_100, 16_000).expect("resample");
        assert!(tone_gain_db(&output, 7_000.0, 16_000) < -120.0);
    }

    /// A unit tone with an f64 phase: an f32 phase over two seconds is noisy
    /// enough to fill the stopband.
    fn sine_f64(frequency_hz: f64, sample_rate: u32, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|index| {
                (std::f64::consts::TAU * frequency_hz * index as f64 / f64::from(sample_rate)).sin()
                    as f32
            })
            .collect()
    }

    /// Gain in dB of a unit-amplitude tone, from a Hann-windowed correlation
    /// at `frequency` away from the edges.
    fn tone_gain_db(samples: &[f32], frequency: f64, sample_rate: u32) -> f64 {
        let samples = &samples[2_000..samples.len() - 2_000];
        let len = samples.len() as f64;
        let (mut re, mut im, mut window_sum) = (0.0f64, 0.0f64, 0.0f64);
        for (index, sample) in samples.iter().enumerate() {
            let window = 0.5 - 0.5 * (std::f64::consts::TAU * index as f64 / (len - 1.0)).cos();
            let phase = std::f64::consts::TAU * frequency * index as f64 / f64::from(sample_rate);
            re += f64::from(*sample) * window * phase.cos();
            im += f64::from(*sample) * window * phase.sin();
            window_sum += window;
        }
        let amplitude = 2.0 * (re * re + im * im).sqrt() / window_sum;
        20.0 * amplitude.max(1e-12).log10()
    }

    #[test]
    fn resampling_trims_fft_output_delay_for_short_clips() {
        let mut impulse = vec![0.0f32; 86_400];
        impulse[120] = 1.0;

        let delayed = resample_one_fft_chunk_for_test(&impulse, 24_000, 16_000);
        let corrected =
            resample_mono_high_quality(&impulse, 24_000, 16_000).expect("resampling should pass");

        assert_eq!(
            corrected.len(),
            target_sample_count(impulse.len(), 24_000, 16_000)
        );
        assert!(
            max_abs_index(&delayed) > corrected.len() / 3,
            "single whole-clip FFT resampling should retain a large delay"
        );
        assert!(
            max_abs_index(&corrected) < 2_000,
            "corrected resampling should keep the impulse near the start"
        );
    }

    #[test]
    fn rejects_zero_sample_rates() {
        let err =
            resample_mono_high_quality(&[0.0], 0, 16_000).expect_err("zero input rate should fail");
        assert!(err.to_string().contains("greater than zero"));
    }

    #[test]
    fn streaming_resampler_matches_whole_buffer_output() {
        let input = sine(220.0, 44_100, 96_000);
        let whole = resample_mono_high_quality(&input, 44_100, 16_000).expect("whole-buffer");
        let target = target_sample_count(input.len(), 44_100, 16_000);
        for chunk_frames in [1usize, 333, 4_096, 12_257] {
            let mut streamed = Vec::new();
            let mut resampler = HighQualityResampler::new(44_100, 16_000).expect("resampler");
            for chunk in input.chunks(chunk_frames) {
                resampler.push(chunk, &mut streamed).expect("push");
            }
            resampler.finish(&mut streamed, target).expect("finish");
            align_resampled_length(&mut streamed, target);
            assert_eq!(streamed.len(), whole.len(), "chunk size {chunk_frames}");
            let max_delta = streamed
                .iter()
                .zip(&whole)
                .map(|(streamed, whole)| (streamed - whole).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                max_delta, 0.0,
                "streamed output diverged at chunk size {chunk_frames}"
            );
        }
    }

    #[test]
    fn streaming_resampler_preserves_short_clip_duration() {
        let input = sine(440.0, 44_100, 22_050);
        let target = target_sample_count(input.len(), 44_100, 16_000);
        let mut streamed = Vec::new();
        let mut resampler = HighQualityResampler::new(44_100, 16_000).expect("resampler");
        for chunk in input.chunks(1_024) {
            resampler.push(chunk, &mut streamed).expect("push");
        }
        resampler.finish(&mut streamed, target).expect("finish");
        align_resampled_length(&mut streamed, target);
        assert_eq!(streamed.len(), 8_000);
    }

    fn sine(frequency_hz: f32, sample_rate: u32, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|index| (TAU * frequency_hz * index as f32 / sample_rate as f32).sin())
            .collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        (samples
            .iter()
            .map(|sample| (*sample as f64) * (*sample as f64))
            .sum::<f64>()
            / samples.len() as f64)
            .sqrt() as f32
    }

    fn max_abs_index(samples: &[f32]) -> usize {
        samples
            .iter()
            .enumerate()
            .max_by(|(_, lhs), (_, rhs)| lhs.abs().total_cmp(&rhs.abs()))
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    }

    fn resample_one_fft_chunk_for_test(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
        let target_len = target_sample_count(samples.len(), src_rate, dst_rate);
        let mut resampler = fixed_fft_resampler(src_rate, dst_rate, samples.len()).unwrap();
        let input_frames = resampler.input_frames_next();
        let mut input = samples.to_vec();
        input.resize(input_frames, 0.0);
        let mut output = vec![vec![0.0f32; resampler.output_frames_max()]];
        let (_, written) = process_mono_chunk(&mut resampler, &input, &mut output, None).unwrap();
        let mut output = output.remove(0);
        output.truncate(written);
        output.truncate(target_len);
        output
    }

    fn resample_linear_for_test(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
        let target_len = target_sample_count(samples.len(), src_rate, dst_rate);
        if target_len == 0 {
            return Vec::new();
        }
        (0..target_len)
            .map(|index| {
                let src_pos = index as f64 * src_rate as f64 / dst_rate as f64;
                let left = src_pos.floor() as usize;
                let right = (left + 1).min(samples.len().saturating_sub(1));
                let frac = (src_pos - left as f64) as f32;
                samples[left] * (1.0 - frac) + samples[right] * frac
            })
            .collect()
    }
}
