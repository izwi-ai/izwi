//! Audio decode and preprocessing helpers used by runtime task handlers.

use std::io::Cursor;

use self::decode_threads::DecodeThreads;
pub(crate) use self::decoding::MAX_PUBLISHED_SAMPLES_ON_CUDA;
pub use self::decoding::{DecodeProgress, DecodingAudio};
use crate::audio::AudioSourceMetadata;
use crate::error::{Error, Result};

mod decode_threads;
mod decoding;
mod parallel_mp3;

const MIB: usize = 1024 * 1024;
/// The largest encoded file the engine takes. The HTTP routes have their own,
/// smaller limits; this one is the last guard behind them.
pub(crate) const MAX_AUDIO_SOURCE_BYTES: usize = 1024 * MIB;
/// Native-rate decodes keep every sample at the source rate.
const MAX_DECODED_AUDIO_BYTES: usize = 256 * MIB;
/// The longest audio, unless [`MAX_AUDIO_SECS_ENV`] allows more.
const DEFAULT_MAX_AUDIO_DURATION_SECONDS: u64 = 60 * 60;
/// What an operator can raise it to: four hours decode to 922 MB of
/// canonical samples.
const MAX_AUDIO_DURATION_SECONDS: u64 = 4 * 60 * 60;
/// The longest audio transcription takes, in seconds, read once per process.
pub(crate) const MAX_AUDIO_SECS_ENV: &str = "IZWI_ASR_MAX_AUDIO_SECS";

fn max_audio_duration_seconds() -> u64 {
    static SECONDS: crate::env::ReadOnce<u64> = crate::env::ReadOnce::new(|| {
        audio_duration_limit(crate::env::value(MAX_AUDIO_SECS_ENV).as_deref())
    });
    SECONDS.get()
}

/// An hour unless the operator asks for more, and never above four.
fn audio_duration_limit(configured: Option<&str>) -> u64 {
    configured
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|seconds| *seconds > 0)
        .unwrap_or(DEFAULT_MAX_AUDIO_DURATION_SECONDS)
        .min(MAX_AUDIO_DURATION_SECONDS)
}

const MAX_AUDIO_SAMPLE_RATE: u32 = 384_000;
const MAX_AUDIO_CHANNELS: u16 = 32;
/// Canonical speech representation every ASR/diarization consumer converges on:
/// all model families resample to 16 kHz internally with identity short-circuits,
/// so decoding straight into this rate bounds the accumulation buffer to
/// 64 KB/s whatever the source rate is.
pub(crate) const CANONICAL_SPEECH_SAMPLE_RATE: u32 = 16_000;
/// Native-rate mono frames staged between resampler pushes for the canonical
/// decode path. Keeps the transient native-rate buffer bounded regardless of
/// source duration.
const CANONICAL_RESAMPLE_WINDOW_FRAMES: usize = 65_536;
pub(crate) const MAX_REFERENCE_SOURCE_BYTES: usize = 32 * MIB;
const MAX_REFERENCE_DECODED_BYTES: usize = 32 * MIB;
const MAX_REFERENCE_DURATION_SECONDS: u64 =
    crate::catalog::SpeechModelCapabilities::MAX_REFERENCE_AUDIO_SECS;
const MAX_BASE64_AUDIO_METADATA_BYTES: usize = 1024;

#[derive(Debug, Clone, Copy)]
enum DecodeOutputRate<'a> {
    /// Accumulate mono samples at the source rate (legacy contract).
    Native,
    /// Accumulate mono samples at [`CANONICAL_SPEECH_SAMPLE_RATE`]; source
    /// metadata still reports the true source rate. `progress` follows the
    /// decode, for a transcription that starts before it ends.
    CanonicalSpeech {
        progress: Option<&'a DecodeProgress>,
    },
}

/// Streams native-rate mono windows through the high-quality resampler into a
/// canonical-rate accumulation buffer. The projected canonical sample count is
/// a pure function of the total native count, so the production limit is
/// enforced before each push instead of after allocation.
struct CanonicalAccumulator<'a> {
    out: Vec<f32>,
    progress: Option<&'a DecodeProgress>,
    /// Samples of `out` published to `progress`.
    published: usize,
    resampler: Option<crate::audio::HighQualityResampler>,
    src_rate: u32,
    native_mono_samples: usize,
    max_canonical_samples: usize,
    /// Threads that resample a long file; one resamples each window as it
    /// comes.
    threads: usize,
    /// Native samples waiting for a stretch worth sharing out.
    staged: Vec<f32>,
}

/// Native samples resampled together on several threads (about 24 s of
/// 44.1 kHz audio, 4 MiB).
const PARALLEL_RESAMPLE_FRAMES: usize = 1024 * 1024;

impl<'a> CanonicalAccumulator<'a> {
    fn new(
        max_canonical_samples: usize,
        threads: usize,
        progress: Option<&'a DecodeProgress>,
    ) -> Self {
        if let Some(progress) = progress {
            progress.begin();
        }
        Self {
            out: Vec::new(),
            progress,
            published: 0,
            resampler: None,
            src_rate: 0,
            native_mono_samples: 0,
            max_canonical_samples,
            threads,
            staged: Vec::new(),
        }
    }

    fn ensure(&mut self, src_rate: u32) -> Result<()> {
        if self.src_rate != 0 {
            if self.src_rate != src_rate {
                return Err(Error::InvalidInput(format!(
                    "Audio sample rate changed while decoding ({src_rate} Hz cannot join {} Hz canonical accumulation)",
                    self.src_rate
                )));
            }
            return Ok(());
        }
        self.src_rate = src_rate;
        self.resampler = (src_rate != CANONICAL_SPEECH_SAMPLE_RATE).then(|| {
            crate::audio::HighQualityResampler::new(
                src_rate,
                CANONICAL_SPEECH_SAMPLE_RATE,
            )
        }).transpose()?;
        Ok(())
    }

    fn push(&mut self, mono: &[f32]) -> Result<()> {
        if mono.is_empty() {
            return Ok(());
        }
        let native_total = self
            .native_mono_samples
            .checked_add(mono.len())
            .ok_or_else(|| Error::InvalidInput("Decoded audio sample count overflowed".to_string()))?;
        let projected = crate::audio::target_sample_count(
            native_total,
            self.src_rate,
            CANONICAL_SPEECH_SAMPLE_RATE,
        );
        if projected > self.max_canonical_samples {
            return Err(Error::InvalidInput(format!(
                "Decoded audio would contain {projected} canonical samples at {CANONICAL_SPEECH_SAMPLE_RATE} Hz, exceeding the {}-sample production limit",
                self.max_canonical_samples
            )));
        }
        self.native_mono_samples = native_total;
        match &mut self.resampler {
            Some(_) if self.threads > 1 => {
                self.staged.extend_from_slice(mono);
                if self.staged.len() >= PARALLEL_RESAMPLE_FRAMES {
                    self.resample_staged()?;
                }
            }
            Some(resampler) => resampler.push(mono, &mut self.out)?,
            None => self.out.extend_from_slice(mono),
        }
        if let Some(progress) = self.progress {
            let new = &self.out[self.published..];
            if new.len() >= decoding::MIN_PUBLISHED_SAMPLES {
                progress.append(new);
                self.published = self.out.len();
            }
        }
        Ok(())
    }

    fn resample_staged(&mut self) -> Result<()> {
        if let Some(resampler) = &mut self.resampler {
            resampler.push_parallel(&self.staged, &mut self.out, self.threads)?;
        }
        self.staged.clear();
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<f32>> {
        let target = crate::audio::target_sample_count(
            self.native_mono_samples,
            self.src_rate,
            CANONICAL_SPEECH_SAMPLE_RATE,
        );
        self.resample_staged()?;
        if let Some(mut resampler) = self.resampler.take() {
            resampler.finish(&mut self.out, target)?;
        }
        crate::audio::align_resampled_length(&mut self.out, target);
        Ok(self.out)
    }
}

#[derive(Debug, Clone, Copy)]
struct AudioDecodeLimits {
    max_source_bytes: usize,
    max_decoded_bytes: usize,
    max_duration_seconds: u64,
    max_sample_rate: u32,
    max_channels: u16,
}

impl AudioDecodeLimits {
    const fn inference() -> Self {
        Self {
            max_source_bytes: MAX_AUDIO_SOURCE_BYTES,
            max_decoded_bytes: MAX_DECODED_AUDIO_BYTES,
            max_duration_seconds: DEFAULT_MAX_AUDIO_DURATION_SECONDS,
            max_sample_rate: MAX_AUDIO_SAMPLE_RATE,
            max_channels: MAX_AUDIO_CHANNELS,
        }
    }

    /// Decodes to canonical speech: bounded by the duration, which bounds the
    /// samples too.
    fn canonical_speech(max_seconds: u64) -> Self {
        let samples = max_seconds.saturating_mul(u64::from(CANONICAL_SPEECH_SAMPLE_RATE));
        Self {
            max_decoded_bytes: usize::try_from(samples)
                .unwrap_or(usize::MAX)
                .saturating_mul(std::mem::size_of::<f32>()),
            max_duration_seconds: max_seconds,
            ..Self::inference()
        }
    }

    const fn reference() -> Self {
        Self {
            max_source_bytes: MAX_REFERENCE_SOURCE_BYTES,
            max_decoded_bytes: MAX_REFERENCE_DECODED_BYTES,
            max_duration_seconds: MAX_REFERENCE_DURATION_SECONDS,
            max_sample_rate: MAX_AUDIO_SAMPLE_RATE,
            max_channels: MAX_AUDIO_CHANNELS,
        }
    }

    /// The reference limits for a family whose inline clips may run to
    /// `max_seconds` (at least the shared limit): the decoded-byte bound
    /// grows with the duration, the encoded upload's does not.
    fn long_reference(max_seconds: u64) -> Self {
        let seconds = if max_seconds > MAX_REFERENCE_DURATION_SECONDS {
            max_seconds
        } else {
            MAX_REFERENCE_DURATION_SECONDS
        };
        Self {
            max_decoded_bytes: (MAX_REFERENCE_DECODED_BYTES as u64)
                .saturating_mul(seconds)
                .div_ceil(MAX_REFERENCE_DURATION_SECONDS)
                .try_into()
                .unwrap_or(usize::MAX),
            max_duration_seconds: seconds,
            ..Self::reference()
        }
    }

    fn validate_source_len(self, source_len: usize) -> Result<()> {
        if source_len > self.max_source_bytes {
            return Err(Error::InvalidInput(format!(
                "Encoded audio is {source_len} bytes, exceeding the {}-byte limit",
                self.max_source_bytes
            )));
        }
        Ok(())
    }

    fn validate_format(self, sample_rate: u32, channels: u16) -> Result<()> {
        if sample_rate == 0 || sample_rate > self.max_sample_rate {
            return Err(Error::InvalidInput(format!(
                "Audio sample rate {sample_rate} Hz is outside the supported 1..={} Hz range",
                self.max_sample_rate
            )));
        }
        if channels == 0 || channels > self.max_channels {
            return Err(Error::InvalidInput(format!(
                "Audio channel count {channels} is outside the supported 1..={} range",
                self.max_channels
            )));
        }
        Ok(())
    }

    fn max_mono_samples(self, sample_rate: u32) -> Result<usize> {
        self.validate_format(sample_rate, 1)?;
        let duration_samples = u64::from(sample_rate)
            .checked_mul(self.max_duration_seconds)
            .ok_or_else(|| Error::InvalidInput("Audio duration limit overflowed".to_string()))?;
        let byte_samples = self.max_decoded_bytes / std::mem::size_of::<f32>();
        Ok(usize::try_from(duration_samples)
            .unwrap_or(usize::MAX)
            .min(byte_samples))
    }

    fn validate_mono_samples(self, samples: usize, sample_rate: u32) -> Result<()> {
        let limit = self.max_mono_samples(sample_rate)?;
        if samples > limit {
            return Err(Error::InvalidInput(format!(
                "Decoded audio would contain {samples} mono samples at {sample_rate} Hz, exceeding the {limit}-sample production limit"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeErrorMode {
    Permissive,
    Strict,
}

impl DecodeErrorMode {
    fn is_strict(self) -> bool {
        self == Self::Strict
    }
}

pub(crate) fn base64_decode(data: &str) -> Result<Vec<u8>> {
    base64_decode_with_limit(data, MAX_AUDIO_SOURCE_BYTES)
}

fn base64_decode_with_limit(data: &str, max_decoded_bytes: usize) -> Result<Vec<u8>> {
    use base64::Engine;

    let (payload, encoded_len) = validated_base64_audio_payload(data, max_decoded_bytes)?;

    let decoded = if !payload.as_bytes().iter().any(u8::is_ascii_whitespace) {
        base64::engine::general_purpose::STANDARD.decode(payload.as_bytes())
    } else {
        // Reserve for the actual base64 alphabet, not the attacker-controlled
        // raw string length. In particular, a payload containing a small amount
        // of base64 surrounded by arbitrary whitespace must not cause a second
        // allocation proportional to the whitespace.
        let mut normalized = Vec::new();
        normalized.try_reserve_exact(encoded_len).map_err(|_| {
            Error::Overloaded("Unable to reserve bounded base64 audio input".to_string())
        })?;
        normalized.extend(
            payload
                .as_bytes()
                .iter()
                .copied()
                .filter(|byte| !byte.is_ascii_whitespace()),
        );
        base64::engine::general_purpose::STANDARD.decode(&normalized)
    }
    .map_err(|e| Error::InvalidInput(format!("Base64 audio decode error: {e}")))?;
    if decoded.len() > max_decoded_bytes {
        return Err(Error::InvalidInput(format!(
            "Decoded base64 audio is {} bytes, exceeding the {max_decoded_bytes}-byte limit",
            decoded.len()
        )));
    }
    Ok(decoded)
}

/// Validate the decoded upper bound of a base64 audio payload without
/// allocating or decoding it. Direct engine admission uses the same source
/// contract as the eventual decoder before it moves or clones request data.
pub(crate) fn validate_base64_audio_source_size(
    data: &str,
    max_decoded_bytes: usize,
) -> Result<()> {
    validated_base64_audio_payload(data, max_decoded_bytes).map(|_| ())
}

/// Bound both the retained string and its decoded upper size before a direct
/// request copies or moves base64 audio. The fixed allowance covers ordinary
/// data-URI metadata and modest formatting whitespace without permitting those
/// non-payload bytes to amplify retained memory without limit.
pub(crate) fn validate_base64_audio_source_input(
    data: &str,
    max_decoded_bytes: usize,
) -> Result<()> {
    validate_base64_audio_retained_size(data.len(), max_decoded_bytes)?;
    validate_base64_audio_source_size(data, max_decoded_bytes)
}

/// O(1) retained-input guard suitable for async admission paths. Callers can
/// apply it before admission, then run the decoded-upper-bound scan only after
/// copying work is covered by a lease and moved to a blocking boundary.
pub(crate) fn validate_base64_audio_retained_size(
    retained_bytes: usize,
    max_decoded_bytes: usize,
) -> Result<()> {
    if retained_bytes == 0 {
        return Err(Error::InvalidInput(
            "Base64 audio input cannot be empty".to_string(),
        ));
    }
    let max_encoded_bytes = max_decoded_bytes
        .checked_add(2)
        .and_then(|value| value.checked_div(3))
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| Error::InvalidInput("Base64 audio input limit overflow".to_string()))?;
    let retained_limit = max_encoded_bytes
        .checked_add(MAX_BASE64_AUDIO_METADATA_BYTES)
        .ok_or_else(|| Error::InvalidInput("Base64 audio input limit overflow".to_string()))?;
    if retained_bytes > retained_limit {
        return Err(Error::InvalidInput(format!(
            "Base64 audio input retains {} bytes, exceeding the {retained_limit}-byte encoded input limit",
            retained_bytes
        )));
    }
    Ok(())
}

fn validated_base64_audio_payload(data: &str, max_decoded_bytes: usize) -> Result<(&str, usize)> {
    let payload = if data.starts_with("data:") {
        data.split_once(',').map(|(_, b64)| b64).unwrap_or(data)
    } else {
        data
    };

    let encoded_len = payload
        .as_bytes()
        .iter()
        .filter(|byte| !byte.is_ascii_whitespace())
        .count();
    let decoded_upper_bound = encoded_len
        .checked_add(3)
        .and_then(|value| value.checked_div(4))
        .and_then(|groups| groups.checked_mul(3))
        .ok_or_else(|| Error::InvalidInput("Base64 audio size overflowed".to_string()))?;
    if decoded_upper_bound > max_decoded_bytes.saturating_add(2) {
        return Err(Error::InvalidInput(format!(
            "Base64 audio may decode to {decoded_upper_bound} bytes, exceeding the {max_decoded_bytes}-byte limit"
        )));
    }
    Ok((payload, encoded_len))
}

pub(crate) fn decode_reference_audio_base64(data: &str) -> Result<(Vec<f32>, u32)> {
    let bytes = base64_decode_with_limit(data, MAX_REFERENCE_SOURCE_BYTES)?;
    decode_reference_audio_bytes(&bytes)
}

/// [`decode_reference_audio_base64`] for a family whose inline reference
/// clips may run longer than the shared limit (Fish Audio Drama 3: 60 s).
/// Saved voices keep the shared limit at upload, and every other family
/// decodes with it.
pub(crate) fn decode_long_reference_audio_base64(
    data: &str,
    max_seconds: u64,
) -> Result<(Vec<f32>, u32)> {
    let bytes = base64_decode_with_limit(data, MAX_REFERENCE_SOURCE_BYTES)?;
    decode_audio_bytes_with_metadata_and_limits(
        &bytes,
        DecodeErrorMode::Permissive,
        AudioDecodeLimits::long_reference(max_seconds),
        DecodeOutputRate::Native,
    )
    .map(|(samples, source)| (samples, source.sample_rate))
}

pub(crate) fn decode_audio_bytes_with_metadata(
    audio_bytes: &[u8],
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    decode_audio_bytes_with_metadata_and_limits(
        audio_bytes,
        DecodeErrorMode::Strict,
        AudioDecodeLimits::inference(),
        DecodeOutputRate::Native,
    )
}

/// Decode into the canonical 16 kHz mono speech representation. Returned
/// samples are always at [`CANONICAL_SPEECH_SAMPLE_RATE`]; the source metadata
/// keeps the true source rate and channel count.
pub(crate) fn decode_audio_bytes_canonical_with_metadata(
    audio_bytes: &[u8],
    error_mode: DecodeErrorMode,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    decode_audio_bytes_canonical_with_progress(audio_bytes, error_mode, None)
}

/// [`decode_audio_bytes_canonical_with_metadata`], publishing the samples to
/// `progress` as they are decoded.
pub(crate) fn decode_audio_bytes_canonical_with_progress(
    audio_bytes: &[u8],
    error_mode: DecodeErrorMode,
    progress: Option<&DecodeProgress>,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    decode_audio_bytes_with_metadata_and_limits(
        audio_bytes,
        error_mode,
        AudioDecodeLimits::canonical_speech(max_audio_duration_seconds()),
        DecodeOutputRate::CanonicalSpeech { progress },
    )
}

pub(crate) fn decode_audio_bytes_canonical(audio_bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    decode_audio_bytes_canonical_with_metadata(audio_bytes, DecodeErrorMode::Permissive)
        .map(|(samples, _)| (samples, CANONICAL_SPEECH_SAMPLE_RATE))
}

fn decode_audio_bytes_with_metadata_and_limits(
    audio_bytes: &[u8],
    error_mode: DecodeErrorMode,
    limits: AudioDecodeLimits,
    output_rate: DecodeOutputRate<'_>,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    if audio_bytes.is_empty() {
        return Err(Error::InvalidInput("Empty audio input".to_string()));
    }
    limits.validate_source_len(audio_bytes.len())?;

    if is_riff_wave(audio_bytes) {
        if error_mode.is_strict() {
            validate_riff_wave_structure(audio_bytes).map_err(|err| {
                Error::InferenceError(format!("Failed to decode WAV strictly: {err}"))
            })?;
        }
        match decode_wav_bytes_with_metadata(audio_bytes, error_mode, limits, output_rate) {
            Ok((samples, source)) => {
                return finalize_decoded_output(samples, source, limits, output_rate);
            }
            Err(wav_err) => {
                return match decode_audio_bytes_symphonia_with_metadata(
                    audio_bytes,
                    error_mode,
                    limits,
                    output_rate,
                ) {
                    Ok((samples, source)) => {
                        finalize_decoded_output(samples, source, limits, output_rate)
                    }
                    Err(symphonia_err) => Err(Error::InferenceError(format!(
                        "Failed to decode WAV strictly. WAV path: {wav_err}; Symphonia: {symphonia_err}"
                    ))),
                };
            }
        }
    }

    match decode_audio_bytes_symphonia_with_metadata(audio_bytes, error_mode, limits, output_rate) {
        Ok((samples, source)) => finalize_decoded_output(samples, source, limits, output_rate),
        Err(symphonia_err) => {
            let (samples, source) = decode_wav_bytes_hound_with_metadata(
                audio_bytes,
                error_mode,
                limits,
                output_rate,
            )
            .map_err(|wav_err| {
                Error::InferenceError(format!(
                            "Failed to decode audio strictly. Symphonia: {symphonia_err}; WAV fallback: {wav_err}"
                        ))
            })?;
            finalize_decoded_output(samples, source, limits, output_rate)
        }
    }
}

#[cfg(test)]
pub(crate) fn decode_audio_bytes(audio_bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    decode_audio_bytes_with_metadata_and_limits(
        audio_bytes,
        DecodeErrorMode::Permissive,
        AudioDecodeLimits::inference(),
        DecodeOutputRate::Native,
    )
    .map(|(samples, source)| (samples, source.sample_rate))
}

pub(crate) fn decode_reference_audio_bytes(audio_bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    decode_audio_bytes_with_metadata_and_limits(
        audio_bytes,
        DecodeErrorMode::Permissive,
        AudioDecodeLimits::reference(),
        DecodeOutputRate::Native,
    )
    .map(|(samples, source)| (samples, source.sample_rate))
}

fn is_riff_wave(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn validate_riff_wave_structure(wav_bytes: &[u8]) -> Result<()> {
    let mut offset = 12usize;
    while offset < wav_bytes.len() {
        if offset.saturating_add(8) > wav_bytes.len() {
            return Err(Error::InferenceError(format!(
                "truncated WAV chunk header at byte {offset}"
            )));
        }
        let chunk_size = u32::from_le_bytes([
            wav_bytes[offset + 4],
            wav_bytes[offset + 5],
            wav_bytes[offset + 6],
            wav_bytes[offset + 7],
        ]) as usize;
        let chunk_start = offset + 8;
        let chunk_end = chunk_start.checked_add(chunk_size).ok_or_else(|| {
            Error::InferenceError(format!(
                "WAV chunk at byte {offset} exceeds addressable size"
            ))
        })?;
        if chunk_end > wav_bytes.len() {
            return Err(Error::InferenceError(format!(
                "truncated WAV chunk at byte {offset}: declared {chunk_size} bytes, only {} remain",
                wav_bytes.len().saturating_sub(chunk_start)
            )));
        }
        let padded_end = chunk_end.checked_add(chunk_size & 1).ok_or_else(|| {
            Error::InferenceError(format!("WAV chunk padding at byte {offset} overflowed"))
        })?;
        if padded_end > wav_bytes.len() {
            return Err(Error::InferenceError(format!(
                "truncated WAV padding after chunk at byte {offset}"
            )));
        }
        offset = padded_end;
    }
    Ok(())
}

/// A WAV upload's duration from its header, without decoding it; `None`
/// for anything but a RIFF WAVE with a format and a data chunk.
pub(crate) fn wav_duration_seconds_fast(wav_bytes: &[u8]) -> Option<f32> {
    if !is_riff_wave(wav_bytes) {
        return None;
    }

    let mut offset = 12usize;
    let mut sample_rate = None;
    let mut block_align = None;
    let mut data_len = None;

    while offset.saturating_add(8) <= wav_bytes.len() {
        let chunk_id = &wav_bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            wav_bytes[offset + 4],
            wav_bytes[offset + 5],
            wav_bytes[offset + 6],
            wav_bytes[offset + 7],
        ]) as usize;
        let chunk_start = offset + 8;
        let Some(chunk_end) = chunk_start.checked_add(chunk_size) else {
            break;
        };
        if chunk_end > wav_bytes.len() {
            break;
        }

        match chunk_id {
            b"fmt " if chunk_size >= 16 => {
                sample_rate = Some(u32::from_le_bytes([
                    wav_bytes[chunk_start + 4],
                    wav_bytes[chunk_start + 5],
                    wav_bytes[chunk_start + 6],
                    wav_bytes[chunk_start + 7],
                ]));
                block_align = Some(u16::from_le_bytes([
                    wav_bytes[chunk_start + 12],
                    wav_bytes[chunk_start + 13],
                ]));
            }
            b"data" => data_len = Some(chunk_size),
            _ => {}
        }

        let padded = chunk_end + (chunk_size & 1);
        if padded <= offset {
            break;
        }
        offset = padded;
    }

    let sample_rate = sample_rate?;
    let block_align = usize::from(block_align?);
    let data_len = data_len?;
    if sample_rate == 0 || block_align == 0 {
        return None;
    }
    let frames = data_len / block_align;
    Some(frames as f32 / sample_rate as f32)
}

fn decode_wav_bytes_with_metadata(
    wav_bytes: &[u8],
    error_mode: DecodeErrorMode,
    limits: AudioDecodeLimits,
    output_rate: DecodeOutputRate<'_>,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    decode_wav_pcm16_mono_with_metadata(wav_bytes, error_mode, limits, output_rate)
        .or_else(|_| decode_wav_bytes_hound_with_metadata(wav_bytes, error_mode, limits, output_rate))
}

fn decode_wav_pcm16_mono_with_metadata(
    wav_bytes: &[u8],
    error_mode: DecodeErrorMode,
    limits: AudioDecodeLimits,
    output_rate: DecodeOutputRate<'_>,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    let mut offset = 12usize;
    let mut audio_format = None;
    let mut channels = None;
    let mut sample_rate = None;
    let mut block_align = None;
    let mut bits_per_sample = None;
    let mut data_range = None;

    while offset.saturating_add(8) <= wav_bytes.len() {
        let chunk_id = &wav_bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            wav_bytes[offset + 4],
            wav_bytes[offset + 5],
            wav_bytes[offset + 6],
            wav_bytes[offset + 7],
        ]) as usize;
        let chunk_start = offset + 8;
        let Some(chunk_end) = chunk_start.checked_add(chunk_size) else {
            break;
        };
        if chunk_end > wav_bytes.len() {
            break;
        }

        match chunk_id {
            b"fmt " if chunk_size >= 16 => {
                audio_format = Some(u16::from_le_bytes([
                    wav_bytes[chunk_start],
                    wav_bytes[chunk_start + 1],
                ]));
                channels = Some(u16::from_le_bytes([
                    wav_bytes[chunk_start + 2],
                    wav_bytes[chunk_start + 3],
                ]));
                sample_rate = Some(u32::from_le_bytes([
                    wav_bytes[chunk_start + 4],
                    wav_bytes[chunk_start + 5],
                    wav_bytes[chunk_start + 6],
                    wav_bytes[chunk_start + 7],
                ]));
                block_align = Some(u16::from_le_bytes([
                    wav_bytes[chunk_start + 12],
                    wav_bytes[chunk_start + 13],
                ]));
                bits_per_sample = Some(u16::from_le_bytes([
                    wav_bytes[chunk_start + 14],
                    wav_bytes[chunk_start + 15],
                ]));
            }
            b"data" => data_range = Some(chunk_start..chunk_end),
            _ => {}
        }

        let padded = chunk_end + (chunk_size & 1);
        if padded <= offset {
            break;
        }
        offset = padded;
    }

    let audio_format =
        audio_format.ok_or_else(|| Error::InferenceError("WAV missing fmt chunk".to_string()))?;
    let channels =
        channels.ok_or_else(|| Error::InferenceError("WAV missing channel count".to_string()))?;
    let sample_rate =
        sample_rate.ok_or_else(|| Error::InferenceError("WAV missing sample rate".to_string()))?;
    let block_align =
        block_align.ok_or_else(|| Error::InferenceError("WAV missing block align".to_string()))?;
    let bits_per_sample = bits_per_sample
        .ok_or_else(|| Error::InferenceError("WAV missing bits per sample".to_string()))?;
    let data_range =
        data_range.ok_or_else(|| Error::InferenceError("WAV missing data chunk".to_string()))?;

    if audio_format != 1 || channels == 0 || sample_rate == 0 || bits_per_sample != 16 {
        return Err(Error::InferenceError(
            "WAV fast path only supports PCM16 audio".to_string(),
        ));
    }
    limits.validate_format(sample_rate, channels)?;
    let source_channel_count = channels;
    let channels = channels as usize;
    let block_align = block_align as usize;
    if block_align != channels * 2 {
        return Err(Error::InferenceError(format!(
            "Unsupported PCM16 WAV block alignment: {block_align}"
        )));
    }

    let data = &wav_bytes[data_range];
    if error_mode.is_strict() && !data.len().is_multiple_of(block_align) {
        return Err(Error::InferenceError(format!(
            "WAV PCM16 data length {} is not aligned to {block_align}-byte frames",
            data.len()
        )));
    }
    let frame_count = data.len() / block_align;
    if frame_count == 0 {
        return Err(Error::InferenceError(
            "Decoded audio produced zero samples".to_string(),
        ));
    }

    let samples = match output_rate {
        DecodeOutputRate::Native => {
            limits.validate_mono_samples(frame_count, sample_rate)?;
            let mut samples = Vec::with_capacity(frame_count);
            downmix_pcm16_frames(
                data,
                channels,
                block_align,
                0..frame_count,
                &mut samples,
            );
            samples
        }
        DecodeOutputRate::CanonicalSpeech { progress } => {
            let threads = DecodeThreads::for_source(wav_bytes.len());
            let mut accumulator = CanonicalAccumulator::new(
                limits.max_mono_samples(CANONICAL_SPEECH_SAMPLE_RATE)?,
                threads.count(),
                progress,
            );
            accumulator.ensure(sample_rate)?;
            let window_frames = CANONICAL_RESAMPLE_WINDOW_FRAMES.min(frame_count);
            let mut window: Vec<f32> = Vec::with_capacity(window_frames);
            for start in (0..frame_count).step_by(CANONICAL_RESAMPLE_WINDOW_FRAMES) {
                let end = (start + CANONICAL_RESAMPLE_WINDOW_FRAMES).min(frame_count);
                window.clear();
                downmix_pcm16_frames(data, channels, block_align, start..end, &mut window);
                accumulator.push(&window)?;
            }
            accumulator.finish()?
        }
    };

    Ok((
        samples,
        AudioSourceMetadata {
            container: "wav".to_string(),
            codec: "pcm_s16le".to_string(),
            sample_rate,
            channel_count: source_channel_count,
        },
    ))
}

/// Downmix a frame range of a PCM16 WAV data chunk to mono. Frame indices are
/// in source frames; `block_align` is the byte width of one interleaved frame.
fn downmix_pcm16_frames(
    data: &[u8],
    channels: usize,
    block_align: usize,
    frame_range: std::ops::Range<usize>,
    out: &mut Vec<f32>,
) {
    let frames = &data[frame_range.start * block_align..frame_range.end * block_align];
    if channels == 1 {
        for bytes in frames.as_chunks::<2>().0 {
            let sample = i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32767.0;
            out.push(sample.clamp(-1.0, 1.0));
        }
    } else {
        for frame in frames.chunks_exact(block_align) {
            let mut sum = 0.0f32;
            for channel in 0..channels {
                let idx = channel * 2;
                sum += i16::from_le_bytes([frame[idx], frame[idx + 1]]) as f32;
            }
            out.push((sum / channels as f32 / 32767.0).clamp(-1.0, 1.0));
        }
    }
}

/// The default audio track of an encoded file, ready to read from its start.
struct EncodedTrack<'a> {
    container: String,
    format: Box<dyn symphonia::core::formats::FormatReader + 'a>,
    id: u32,
    codec_params: symphonia::core::codecs::audio::AudioCodecParameters,
}

fn open_encoded_track(audio_bytes: &[u8]) -> Result<EncodedTrack<'_>> {
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::default::get_probe;

    let container = detect_audio_container(audio_bytes).to_string();
    let media_source = MediaSourceStream::new(
        Box::new(Cursor::new(audio_bytes)),
        Default::default(),
    );
    let hint = Hint::new();
    let format = get_probe()
        .probe(
            &hint,
            media_source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| {
            Error::InferenceError(format!(
                "Symphonia probe failed for container={container}: {e}"
            ))
        })?;

    let (track_id, codec_params) = {
        let track = format
            .default_track(TrackType::Audio)
            .ok_or_else(|| Error::InferenceError("No default audio track found".to_string()))?;
        let codec_params = track
            .codec_params
            .as_ref()
            .and_then(|params| params.audio())
            .cloned()
            .ok_or_else(|| {
                Error::InferenceError("Default audio track has no audio codec".to_string())
            })?;
        (track.id, codec_params)
    };
    Ok(EncodedTrack {
        container,
        format,
        id: track_id,
        codec_params,
    })
}

fn decode_audio_bytes_symphonia_with_metadata(
    audio_bytes: &[u8],
    error_mode: DecodeErrorMode,
    limits: AudioDecodeLimits,
    output_rate: DecodeOutputRate<'_>,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    // A long canonical decode runs on several threads; its samples are the
    // same to the bit.
    let threads = match output_rate {
        DecodeOutputRate::Native => DecodeThreads::one(),
        DecodeOutputRate::CanonicalSpeech { .. } => DecodeThreads::for_source(audio_bytes.len()),
    };
    if let DecodeOutputRate::CanonicalSpeech { progress } = output_rate {
        if threads.count() > 1 {
            let decoded = parallel_mp3::decode(audio_bytes, limits, threads.count(), progress)?;
            if let Some(decoded) = decoded {
                return Ok(decoded);
            }
        }
    }
    decode_encoded_track(
        audio_bytes,
        error_mode,
        limits,
        output_rate,
        threads.count(),
    )
}

/// Decode packet after packet with one decoder; `resample_threads` share the
/// conversion of a long file to the canonical rate.
fn decode_encoded_track(
    audio_bytes: &[u8],
    error_mode: DecodeErrorMode,
    limits: AudioDecodeLimits,
    output_rate: DecodeOutputRate<'_>,
    resample_threads: usize,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::default::get_codecs;

    let EncodedTrack {
        container,
        mut format,
        id: track_id,
        codec_params,
    } = open_encoded_track(audio_bytes)?;
    let codec = get_codecs()
        .get_audio_decoder(codec_params.codec)
        .map(|registered| registered.codec.info.short_name.to_string())
        .unwrap_or_else(|| format!("{:?}", codec_params.codec));
    let mut sample_rate = codec_params.sample_rate.unwrap_or(0);
    let mut channel_count = codec_params
        .channels
        .as_ref()
        .map(|channels| u16::try_from(channels.count()).unwrap_or(u16::MAX))
        .unwrap_or(0);
    if sample_rate > 0 && channel_count > 0 {
        limits.validate_format(sample_rate, channel_count)?;
    }
    // Decoding is gapless (symphonia 0.6's default): encoder delay and padding
    // frames are trimmed, so samples and timestamps line up with the source
    // (an MP3 no longer starts with ~1105 frames of LAME/decoder delay).
    let mut decoder = get_codecs()
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|e| Error::InferenceError(format!("Failed to create audio decoder: {e}")))?;

    let mut samples = Vec::new();
    let mut canonical = match output_rate {
        DecodeOutputRate::Native => None,
        DecodeOutputRate::CanonicalSpeech { progress } => Some((
            CanonicalAccumulator::new(
                limits.max_mono_samples(CANONICAL_SPEECH_SAMPLE_RATE)?,
                resample_threads,
                progress,
            ),
            Vec::<f32>::new(),
        )),
    };
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                return Err(Error::InferenceError(
                    "Audio stream format reset is not supported".to_string(),
                ));
            }
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::IoError(_)) if !error_mode.is_strict() => break,
            Err(SymphoniaError::IoError(err)) => {
                return Err(Error::InferenceError(format!(
                    "Failed reading {container}/{codec} audio packets: {err}"
                )));
            }
            Err(err) => {
                return Err(Error::InferenceError(format!(
                    "Failed reading audio packets: {err}"
                )));
            }
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) if !error_mode.is_strict() => continue,
            Err(SymphoniaError::DecodeError(err)) => {
                return Err(Error::InferenceError(format!(
                    "Failed decoding {container}/{codec} audio packet ({channel_count} channels at {sample_rate} Hz): {err}"
                )));
            }
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                return Err(Error::InferenceError(
                    "Audio decoder reset is not supported".to_string(),
                ));
            }
            Err(err) => {
                return Err(Error::InferenceError(format!(
                    "Failed decoding audio packet: {err}"
                )));
            }
        };

        if sample_rate == 0 {
            sample_rate = decoded.spec().rate();
        } else if error_mode.is_strict() && sample_rate != decoded.spec().rate() {
            return Err(Error::InferenceError(format!(
                "Audio sample rate changed while decoding {container}/{codec} ({sample_rate} -> {})",
                decoded.spec().rate()
            )));
        }
        let channels = decoded.spec().channels().count().max(1);
        let decoded_channel_count = u16::try_from(channels).unwrap_or(u16::MAX);
        if channel_count == 0 {
            channel_count = decoded_channel_count;
        } else if error_mode.is_strict() && channel_count != decoded_channel_count {
            return Err(Error::InferenceError(format!(
                "Audio channel count changed while decoding {container}/{codec} ({channel_count} -> {decoded_channel_count})"
            )));
        }
        limits.validate_format(sample_rate, decoded_channel_count)?;
        match canonical.as_mut() {
            None => append_decoded_packet(
                decoded,
                channels,
                &mut samples,
                limits.max_mono_samples(sample_rate)?,
                limits.max_decoded_bytes,
            )?,
            Some((accumulator, mono_window)) => {
                mono_window.clear();
                downmix_decoded_packet(&decoded, channels, mono_window)?;
                accumulator.ensure(sample_rate)?;
                accumulator.push(mono_window)?;
            }
        }
    }

    if sample_rate == 0 {
        return Err(Error::InferenceError(
            "Decoded audio is missing sample rate metadata".to_string(),
        ));
    }
    let samples = match canonical {
        Some((accumulator, _)) => accumulator.finish()?,
        None => samples,
    };
    if samples.is_empty() {
        return Err(Error::InferenceError(
            "Decoded audio produced zero samples".to_string(),
        ));
    }
    if channel_count == 0 {
        return Err(Error::InferenceError(
            "Decoded audio is missing channel metadata".to_string(),
        ));
    }

    Ok((
        samples,
        AudioSourceMetadata {
            container,
            codec,
            sample_rate,
            channel_count,
        },
    ))
}

fn append_decoded_packet(
    decoded: symphonia::core::audio::GenericAudioBufferRef<'_>,
    channels: usize,
    out: &mut Vec<f32>,
    max_mono_samples: usize,
    max_decoded_bytes: usize,
) -> Result<()> {
    let next_len = out
        .len()
        .checked_add(decoded.frames())
        .ok_or_else(|| Error::InvalidInput("Decoded audio sample count overflowed".to_string()))?;
    if next_len > max_mono_samples {
        return Err(Error::InvalidInput(format!(
            "Decoded audio would exceed the {max_mono_samples}-sample production limit"
        )));
    }
    use symphonia::core::audio::GenericAudioBufferRef;
    match decoded {
        GenericAudioBufferRef::U8(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::U16(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::U24(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::U32(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::S8(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::S16(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::S24(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::S32(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::F32(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
        GenericAudioBufferRef::F64(buffer) => {
            append_planar_packet(buffer, channels, out, max_decoded_bytes)
        }
    }
}

/// Downmix any decoded packet to interleaved-free mono without appending to
/// the bounded accumulation machinery. Used by the canonical-rate path, which
/// enforces its limits against the resampled projection.
fn downmix_decoded_packet(
    decoded: &symphonia::core::audio::GenericAudioBufferRef<'_>,
    channels: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    use symphonia::core::audio::GenericAudioBufferRef;
    match decoded {
        GenericAudioBufferRef::U8(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::U16(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::U24(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::U32(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::S8(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::S16(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::S24(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::S32(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::F32(buffer) => downmix_planar_packet(buffer, channels, out),
        GenericAudioBufferRef::F64(buffer) => downmix_planar_packet(buffer, channels, out),
    }
}

fn append_planar_packet<S>(
    decoded: &symphonia::core::audio::AudioBuffer<S>,
    channels: usize,
    out: &mut Vec<f32>,
    max_decoded_bytes: usize,
) -> Result<()>
where
    S: symphonia::core::audio::sample::Sample + symphonia::core::audio::conv::IntoSample<f32>,
{
    use symphonia::core::audio::Audio;

    let packet_bytes = decoded
        .capacity()
        .checked_mul(channels)
        .and_then(|samples| samples.checked_mul(std::mem::size_of::<S>()))
        .ok_or_else(|| Error::InvalidInput("Decoded audio packet size overflowed".to_string()))?;
    let output_bytes = out
        .len()
        .checked_add(decoded.frames())
        .ok_or_else(|| Error::InvalidInput("Decoded audio output size overflowed".to_string()))?
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| Error::InvalidInput("Decoded audio output size overflowed".to_string()))?;
    if packet_bytes
        .checked_add(output_bytes)
        .is_none_or(|peak_bytes| peak_bytes > max_decoded_bytes)
    {
        return Err(Error::InvalidInput(format!(
            "Decoded audio packet and output would exceed the {max_decoded_bytes}-byte production limit"
        )));
    }
    out.try_reserve(decoded.frames()).map_err(|_| {
        Error::Overloaded("Unable to reserve bounded decoded audio output".to_string())
    })?;
    downmix_planar_packet(decoded, channels, out)
}

fn downmix_planar_packet<S>(
    decoded: &symphonia::core::audio::AudioBuffer<S>,
    channels: usize,
    out: &mut Vec<f32>,
) -> Result<()>
where
    S: symphonia::core::audio::sample::Sample + symphonia::core::audio::conv::IntoSample<f32>,
{
    use symphonia::core::audio::conv::IntoSample;
    use symphonia::core::audio::Audio;

    if channels == 0 || channels > decoded.spec().channels().count() {
        return Err(Error::InvalidInput(
            "Decoded audio packet has an invalid channel count".to_string(),
        ));
    }
    let plane = |channel| {
        decoded.plane(channel).ok_or_else(|| {
            Error::InvalidInput("Decoded audio packet is missing a channel plane".to_string())
        })
    };

    if channels == 1 {
        out.extend(
            plane(0)?
                .iter()
                .copied()
                .map(IntoSample::<f32>::into_sample),
        );
        return Ok(());
    }

    let planes = (0..channels).map(plane).collect::<Result<Vec<_>>>()?;
    for frame in 0..decoded.frames() {
        let mut sum = 0.0f32;
        for plane in &planes {
            sum += plane[frame].into_sample();
        }
        out.push(sum / channels as f32);
    }
    Ok(())
}

fn decode_wav_bytes_hound_with_metadata(
    wav_bytes: &[u8],
    error_mode: DecodeErrorMode,
    limits: AudioDecodeLimits,
    output_rate: DecodeOutputRate<'_>,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    let cursor = Cursor::new(wav_bytes);
    let mut reader = hound::WavReader::new(cursor)
        .map_err(|e| Error::InferenceError(format!("Failed to parse WAV: {}", e)))?;

    let spec = reader.spec();
    let sample_rate = spec.sample_rate;
    if error_mode.is_strict() && spec.channels == 0 {
        return Err(Error::InferenceError(
            "WAV source has zero channels".to_string(),
        ));
    }
    let source_channel_count = spec.channels.max(1);
    let channels = source_channel_count as usize;
    limits.validate_format(sample_rate, source_channel_count)?;
    let declared_frames = usize::try_from(reader.duration()).unwrap_or(usize::MAX);
    match output_rate {
        DecodeOutputRate::Native => {
            let max_mono_samples = limits.max_mono_samples(sample_rate)?;
            if declared_frames > max_mono_samples {
                return Err(Error::InvalidInput(format!(
                    "Decoded WAV would exceed the {max_mono_samples}-sample production limit"
                )));
            }
        }
        DecodeOutputRate::CanonicalSpeech { .. } => {
            let max_canonical_samples =
                limits.max_mono_samples(CANONICAL_SPEECH_SAMPLE_RATE)?;
            let projected = crate::audio::target_sample_count(
                declared_frames,
                sample_rate,
                CANONICAL_SPEECH_SAMPLE_RATE,
            );
            if projected > max_canonical_samples {
                return Err(Error::InvalidInput(format!(
                    "Decoded WAV would contain {projected} canonical samples at {CANONICAL_SPEECH_SAMPLE_RATE} Hz, exceeding the {max_canonical_samples}-sample production limit"
                )));
            }
        }
    }

    let samples = match spec.sample_format {
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample.max(1) as u32;
            let max_val = if bits > 1 {
                ((1i64 << (bits - 1)) - 1) as f32
            } else {
                1.0
            };
            decode_hound_frames::<_, i32, _>(
                &mut reader,
                channels,
                declared_frames,
                error_mode,
                |sample| (sample as f32 / max_val).clamp(-1.0, 1.0),
                output_rate,
                limits,
                sample_rate,
            )?
        }
        hound::SampleFormat::Float => decode_hound_frames::<_, f32, _>(
            &mut reader,
            channels,
            declared_frames,
            error_mode,
            |sample| sample,
            output_rate,
            limits,
            sample_rate,
        )?,
    };

    Ok((
        samples,
        AudioSourceMetadata {
            container: "wav".to_string(),
            codec: hound_codec_name(spec.sample_format, spec.bits_per_sample),
            sample_rate,
            channel_count: source_channel_count,
        },
    ))
}

fn decode_hound_frames<R, S, F>(
    reader: &mut hound::WavReader<R>,
    channels: usize,
    declared_frames: usize,
    error_mode: DecodeErrorMode,
    mut convert: F,
    output_rate: DecodeOutputRate<'_>,
    limits: AudioDecodeLimits,
    sample_rate: u32,
) -> Result<Vec<f32>>
where
    R: std::io::Read,
    S: hound::Sample,
    F: FnMut(S) -> f32,
{
    // A WAV header may declare a large data chunk even when the underlying
    // source is truncated. Start with a small bounded allocation and let the
    // vector grow only as samples are successfully read.
    const INITIAL_OUTPUT_FRAMES: usize = 16 * 1024;
    let declared_bytes = declared_frames.saturating_mul(channels * std::mem::size_of::<S>());
    let threads = DecodeThreads::for_source(declared_bytes);
    let mut canonical = match output_rate {
        DecodeOutputRate::Native => None,
        DecodeOutputRate::CanonicalSpeech { progress } => {
            let mut accumulator = CanonicalAccumulator::new(
                limits.max_mono_samples(CANONICAL_SPEECH_SAMPLE_RATE)?,
                threads.count(),
                progress,
            );
            accumulator.ensure(sample_rate)?;
            Some(accumulator)
        }
    };
    let mut staging: Vec<f32> = Vec::new();
    if canonical.is_some() {
        staging.try_reserve_exact(CANONICAL_RESAMPLE_WINDOW_FRAMES.min(declared_frames))
            .map_err(|_| {
                Error::Overloaded("Unable to reserve bounded decoded WAV output".to_string())
            })?;
    }
    let mut output = Vec::new();
    if canonical.is_none() {
        output.try_reserve_exact(declared_frames.min(INITIAL_OUTPUT_FRAMES))
            .map_err(|_| {
                Error::Overloaded("Unable to reserve bounded decoded WAV output".to_string())
            })?;
    }
    let mut input = reader.samples::<S>();
    'frames: for _ in 0..declared_frames {
        let mut sum = 0.0f32;
        for _ in 0..channels {
            match input.next() {
                Some(Ok(sample)) => sum += convert(sample),
                Some(Err(err)) if error_mode.is_strict() => {
                    return Err(Error::InferenceError(format!(
                        "Failed decoding WAV sample: {err}"
                    )));
                }
                Some(Err(_)) => break 'frames,
                None if error_mode.is_strict() => {
                    return Err(Error::InferenceError(
                        "WAV ended before its declared sample count".to_string(),
                    ));
                }
                None => break 'frames,
            }
        }
        let frame = (sum / channels as f32).clamp(-1.0, 1.0);
        match canonical.as_mut() {
            Some(accumulator) => {
                staging.push(frame);
                if staging.len() >= CANONICAL_RESAMPLE_WINDOW_FRAMES {
                    accumulator.push(&staging)?;
                    staging.clear();
                }
            }
            None => output.push(frame),
        }
    }
    match canonical {
        Some(mut accumulator) => {
            accumulator.push(&staging)?;
            accumulator.finish()
        }
        None => Ok(output),
    }
}

fn hound_codec_name(sample_format: hound::SampleFormat, bits_per_sample: u16) -> String {
    match sample_format {
        hound::SampleFormat::Int => format!("pcm_s{bits_per_sample}le"),
        hound::SampleFormat::Float => format!("pcm_f{bits_per_sample}le"),
    }
}

fn detect_audio_container(audio_bytes: &[u8]) -> &'static str {
    if is_riff_wave(audio_bytes) {
        "wav"
    } else if audio_bytes.starts_with(b"fLaC") {
        "flac"
    } else if audio_bytes.starts_with(b"OggS") {
        "ogg"
    } else if audio_bytes.starts_with(b"ID3") {
        "mp3"
    } else if audio_bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        "matroska"
    } else if audio_bytes.len() >= 12 && &audio_bytes[4..8] == b"ftyp" {
        "mp4"
    } else if audio_bytes.starts_with(b"FORM")
        && audio_bytes
            .get(8..12)
            .is_some_and(|kind| kind == b"AIFF" || kind == b"AIFC")
    {
        "aiff"
    } else if audio_bytes.starts_with(b"caff") {
        "caf"
    } else if looks_like_adts_frame(audio_bytes) {
        "aac"
    } else if looks_like_mpeg_audio_frame(audio_bytes) {
        "mp3"
    } else {
        "unknown"
    }
}

fn looks_like_mpeg_audio_frame(audio_bytes: &[u8]) -> bool {
    audio_bytes.len() >= 2 && audio_bytes[0] == 0xff && audio_bytes[1] & 0xe0 == 0xe0
}

fn looks_like_adts_frame(audio_bytes: &[u8]) -> bool {
    audio_bytes.len() >= 2 && audio_bytes[0] == 0xff && audio_bytes[1] & 0xf6 == 0xf0
}

fn finalize_decoded_audio(
    mut samples: Vec<f32>,
    sample_rate: u32,
    limits: AudioDecodeLimits,
) -> Result<(Vec<f32>, u32)> {
    if sample_rate == 0 {
        return Err(Error::InferenceError(
            "Decoded audio has invalid sample rate 0".to_string(),
        ));
    }
    if samples.is_empty() {
        return Err(Error::InferenceError(
            "Decoded audio contains no samples".to_string(),
        ));
    }
    limits.validate_mono_samples(samples.len(), sample_rate)?;

    for sample in &mut samples {
        *sample = canonical_sample(*sample);
    }

    Ok((samples, sample_rate))
}

/// A decoded sample as every consumer gets it: finite and within full scale.
fn canonical_sample(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn finalize_decoded_audio_with_metadata(
    samples: Vec<f32>,
    source: AudioSourceMetadata,
    limits: AudioDecodeLimits,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    if source.channel_count == 0 {
        return Err(Error::InferenceError(
            "Decoded audio has invalid source channel count 0".to_string(),
        ));
    }
    limits.validate_format(source.sample_rate, source.channel_count)?;
    let (samples, sample_rate) = finalize_decoded_audio(samples, source.sample_rate, limits)?;
    debug_assert_eq!(sample_rate, source.sample_rate);
    Ok((samples, source))
}

/// Final validation shared by both accumulation modes. Canonical output is
/// validated at the canonical rate while the metadata keeps the true source
/// rate, so the two rates intentionally disagree in that mode.
fn finalize_decoded_output(
    samples: Vec<f32>,
    source: AudioSourceMetadata,
    limits: AudioDecodeLimits,
    output_rate: DecodeOutputRate<'_>,
) -> Result<(Vec<f32>, AudioSourceMetadata)> {
    match output_rate {
        DecodeOutputRate::Native => {
            finalize_decoded_audio_with_metadata(samples, source, limits)
        }
        DecodeOutputRate::CanonicalSpeech { .. } => {
            if source.channel_count == 0 {
                return Err(Error::InferenceError(
                    "Decoded audio has invalid source channel count 0".to_string(),
                ));
            }
            limits.validate_format(source.sample_rate, source.channel_count)?;
            let (samples, sample_rate) =
                finalize_decoded_audio(samples, CANONICAL_SPEECH_SAMPLE_RATE, limits)?;
            debug_assert_eq!(sample_rate, CANONICAL_SPEECH_SAMPLE_RATE);
            Ok((samples, source))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;

    #[test]
    fn base64_decode_accepts_data_uri_payload() {
        let payload = [1u8, 2, 3, 4, 5];
        let b64 = base64::engine::general_purpose::STANDARD.encode(payload);
        let uri = format!("data:audio/mpeg;base64,{b64}");
        let decoded = base64_decode(&uri).expect("data URI decode should succeed");
        assert_eq!(decoded, payload);
    }

    #[test]
    fn base64_decode_rejects_payload_before_oversized_allocation() {
        let error = base64_decode_with_limit("AAAAAAAA", 3)
            .expect_err("six decoded bytes must exceed a three-byte limit");
        assert!(matches!(error, Error::InvalidInput(_)));
        assert!(error.to_string().contains("exceeding the 3-byte limit"));
    }

    #[test]
    fn base64_retained_input_guard_rejects_unbounded_non_payload_bytes_in_constant_time() {
        let error = validate_base64_audio_retained_size(4 + 1024 + 1, 3)
            .expect_err("retained whitespace/data-URI metadata must stay bounded");
        assert!(error.to_string().contains("encoded input limit"));
    }

    #[test]
    fn base64_decode_ignores_whitespace_without_changing_the_bounded_payload() {
        let decoded = base64_decode_with_limit(" \n\t A Q I D \r\n", 3)
            .expect("bounded whitespace normalization should decode");
        assert_eq!(decoded, vec![1, 2, 3]);
    }

    /// A family with longer inline references (Fish Audio Drama 3: 60 s)
    /// decodes a 45 s clip the shared 30 s limit refuses, and still refuses
    /// one past its own limit.
    #[test]
    fn long_references_decode_past_the_shared_limit_up_to_their_own() {
        let wav = |seconds: u32| {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 48_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut bytes = Vec::new();
            {
                let mut writer =
                    hound::WavWriter::new(std::io::Cursor::new(&mut bytes), spec).unwrap();
                for _ in 0..seconds * 48_000 * 2 {
                    writer.write_sample(0_i16).unwrap();
                }
                writer.finalize().unwrap();
            }
            base64::engine::general_purpose::STANDARD.encode(bytes)
        };
        let clip = wav(45);
        let error = decode_reference_audio_base64(&clip).unwrap_err();
        assert!(error.to_string().contains("production limit"), "{error}");
        let (samples, rate) = decode_long_reference_audio_base64(&clip, 60).unwrap();
        assert_eq!((samples.len(), rate), (45 * 48_000, 48_000));
        let error = decode_long_reference_audio_base64(&wav(61), 60).unwrap_err();
        assert!(error.to_string().contains("production limit"), "{error}");
        // Never below the shared limit.
        assert_eq!(
            AudioDecodeLimits::long_reference(10).max_duration_seconds,
            MAX_REFERENCE_DURATION_SECONDS
        );
        assert_eq!(
            AudioDecodeLimits::long_reference(60).max_decoded_bytes,
            2 * MAX_REFERENCE_DECODED_BYTES
        );
    }

    #[test]
    fn decoder_rejects_declared_audio_duration_before_sample_allocation() {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav_bytes = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut wav_bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            for _ in 0..8_001 {
                writer.write_sample(0_i16).expect("sample");
            }
            writer.finalize().expect("finalize");
        }
        let limits = AudioDecodeLimits {
            max_source_bytes: MIB,
            max_decoded_bytes: MIB,
            max_duration_seconds: 1,
            max_sample_rate: MAX_AUDIO_SAMPLE_RATE,
            max_channels: MAX_AUDIO_CHANNELS,
        };

        let error = decode_audio_bytes_with_metadata_and_limits(
            &wav_bytes,
            DecodeErrorMode::Permissive,
            limits,
            DecodeOutputRate::Native,
        )
        .expect_err("duration above the configured bound must fail");
        assert!(matches!(
            error,
            Error::InferenceError(_) | Error::InvalidInput(_)
        ));
        assert!(error.to_string().contains("production limit"));
    }

    #[test]
    fn hound_downmixes_many_channels_without_materializing_interleaved_output() {
        let channels = 32;
        let frames = 64;
        let spec = hound::WavSpec {
            channels,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut wav_bytes = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut wav_bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            for _ in 0..frames {
                for _ in 0..channels {
                    writer.write_sample(0.25f32).expect("sample");
                }
            }
            writer.finalize().expect("finalize");
        }
        let limits = AudioDecodeLimits {
            max_source_bytes: MIB,
            max_decoded_bytes: frames * std::mem::size_of::<f32>(),
            max_duration_seconds: 1,
            max_sample_rate: MAX_AUDIO_SAMPLE_RATE,
            max_channels: MAX_AUDIO_CHANNELS,
        };

        let (samples, source) = decode_wav_bytes_hound_with_metadata(
            &wav_bytes,
            DecodeErrorMode::Strict,
            limits,
            DecodeOutputRate::Native,
        )
        .expect("bounded planar downmix");
        assert_eq!(source.channel_count, channels);
        assert_eq!(samples.len(), frames);
        assert!(samples.iter().all(|sample| (*sample - 0.25).abs() < 1e-6));
    }

    #[test]
    fn permissive_hound_decode_stops_at_a_truncated_declared_payload() {
        let mut wav_bytes = Vec::new();
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&4_000_036u32.to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVEfmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16_000u32.to_le_bytes());
        wav_bytes.extend_from_slice(&32_000u32.to_le_bytes());
        wav_bytes.extend_from_slice(&2u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&4_000_000u32.to_le_bytes());

        let (samples, _) = decode_wav_bytes_hound_with_metadata(
            &wav_bytes,
            DecodeErrorMode::Permissive,
            AudioDecodeLimits::inference(),
            DecodeOutputRate::Native,
        )
        .expect("permissive decode should stop at the first truncated sample");
        assert!(samples.is_empty());
        assert!(samples.capacity() <= 16 * 1024);
    }

    #[test]
    fn decode_audio_bytes_downmixes_stereo_wav() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };

        let mut wav_bytes = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut wav_bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            writer.write_sample((0.25f32 * 32767.0) as i16).unwrap();
            writer.write_sample((0.75f32 * 32767.0) as i16).unwrap();
            writer.write_sample((0.5f32 * 32767.0) as i16).unwrap();
            writer.write_sample((-0.5f32 * 32767.0) as i16).unwrap();
            writer.finalize().unwrap();
        }

        let (samples, sample_rate) =
            decode_audio_bytes(&wav_bytes).expect("decode should succeed for WAV bytes");
        assert_eq!(sample_rate, 16_000);
        assert_eq!(samples.len(), 2);
        assert!(
            (samples[0] - 0.5).abs() < 0.02,
            "first sample {}",
            samples[0]
        );
        assert!(samples[1].abs() < 0.02, "second sample {}", samples[1]);
    }

    #[test]
    fn strict_metadata_decode_reports_truncated_wav_samples() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav_bytes = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut wav_bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            for sample in [1_i16, 2, 3, 4] {
                writer.write_sample(sample).expect("sample");
            }
            writer.finalize().expect("finalize");
        }
        wav_bytes.pop();

        let error = decode_audio_bytes_with_metadata(&wav_bytes)
            .expect_err("strict decode must reject a truncated WAV frame");

        assert!(error.to_string().contains("Failed to decode WAV strictly"));
    }

    fn pcm16_wav_bytes(channels: u16, sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav_bytes = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut wav_bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            for sample in samples {
                writer.write_sample(*sample).expect("sample");
            }
            writer.finalize().expect("finalize");
        }
        wav_bytes
    }

    #[test]
    fn canonical_decode_resamples_to_16k_and_preserves_source_metadata() {
        let sample_rate = 44_100u32;
        let frames = sample_rate as usize; // 1 s of 220 Hz tone, stereo
        let mut interleaved = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            let value = (0.4f32
                * (2.0 * std::f32::consts::PI * 220.0 * index as f32 / sample_rate as f32).sin()
                * 32767.0) as i16;
            interleaved.push(value);
            interleaved.push(value);
        }
        let wav_bytes = pcm16_wav_bytes(2, sample_rate, &interleaved);

        let (samples, source) =
            decode_audio_bytes_canonical_with_metadata(&wav_bytes, DecodeErrorMode::Strict)
                .expect("canonical decode should succeed");

        assert_eq!(source.sample_rate, 44_100, "source metadata keeps the true source rate");
        assert_eq!(source.channel_count, 2);
        assert_eq!(source.codec, "pcm_s16le");
        let expected = crate::audio::target_sample_count(
            frames,
            sample_rate,
            CANONICAL_SPEECH_SAMPLE_RATE,
        );
        assert_eq!(samples.len(), expected);
        assert!(samples.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn canonical_decode_identity_passthrough_at_canonical_rate() {
        let interleaved = [8_192_i16, -8_192, 16_384, -16_384, 8_192, 8_192];
        let wav_bytes = pcm16_wav_bytes(2, CANONICAL_SPEECH_SAMPLE_RATE, &interleaved);

        let (samples, rate) = decode_audio_bytes_canonical(&wav_bytes)
            .expect("canonical identity decode should succeed");

        assert_eq!(rate, CANONICAL_SPEECH_SAMPLE_RATE);
        assert_eq!(samples.len(), 3);
    }

    #[test]
    fn canonical_decode_rebases_the_production_limit_off_the_source_rate() {
        // 2.5 s @ 44.1 kHz = 110,250 native mono samples, over the scaled
        // 100,000-sample native cap, but only 40,000 canonical samples — the
        // same byte budget must accept the canonical representation.
        let sample_rate = 44_100u32;
        let frames = 110_250usize;
        let interleaved = vec![0_i16; frames];
        let wav_bytes = pcm16_wav_bytes(1, sample_rate, &interleaved);
        let limits = AudioDecodeLimits {
            max_source_bytes: MIB,
            max_decoded_bytes: 400_000, // 100,000 mono f32 samples
            max_duration_seconds: 3600,
            max_sample_rate: MAX_AUDIO_SAMPLE_RATE,
            max_channels: MAX_AUDIO_CHANNELS,
        };

        let native_error = decode_audio_bytes_with_metadata_and_limits(
            &wav_bytes,
            DecodeErrorMode::Permissive,
            limits,
            DecodeOutputRate::Native,
        )
        .expect_err("native-rate accumulation must hit the scaled production limit");
        assert!(native_error.to_string().contains("100000-sample production limit"));

        let (samples, source) = decode_audio_bytes_with_metadata_and_limits(
            &wav_bytes,
            DecodeErrorMode::Permissive,
            limits,
            DecodeOutputRate::CanonicalSpeech { progress: None },
        )
        .expect("canonical accumulation must fit the same byte budget");
        assert_eq!(source.sample_rate, 44_100);
        assert_eq!(samples.len(), 40_000);
    }

    /// The last second decides: 8 kHz PCM16 keeps the source small.
    #[test]
    fn canonical_speech_decodes_up_to_the_configured_duration() {
        let clip = |seconds: usize| pcm16_wav_bytes(1, 8_000, &vec![0_i16; seconds * 8_000]);
        let decode = |bytes: &[u8], limit: u64| {
            decode_audio_bytes_with_metadata_and_limits(
                bytes,
                DecodeErrorMode::Strict,
                AudioDecodeLimits::canonical_speech(limit),
                DecodeOutputRate::CanonicalSpeech { progress: None },
            )
        };
        let (samples, _) = decode(&clip(120), 120).expect("exactly at the limit");
        assert_eq!(samples.len(), 120 * 16_000);
        let error = decode(&clip(121), 120).expect_err("a second over the limit");
        assert!(error.to_string().contains("production limit"), "{error}");
        // The native-rate byte guard does not cut a long canonical decode short.
        let limits = AudioDecodeLimits::canonical_speech(MAX_AUDIO_DURATION_SECONDS);
        assert_eq!(
            limits.max_mono_samples(CANONICAL_SPEECH_SAMPLE_RATE).unwrap(),
            4 * 3_600 * 16_000
        );
    }

    #[test]
    fn the_audio_length_limit_is_an_hour_unless_the_operator_raises_it() {
        assert_eq!(audio_duration_limit(None), 3_600);
        assert_eq!(audio_duration_limit(Some("14400")), 14_400);
        assert_eq!(audio_duration_limit(Some("999999")), 14_400);
        assert_eq!(audio_duration_limit(Some("0")), 3_600);
        assert_eq!(audio_duration_limit(Some("four hours")), 3_600);
    }

    #[test]
    fn wav_duration_seconds_fast_reads_data_duration_without_decoding() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };

        let mut wav_bytes = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut wav_bytes);
            let mut writer = hound::WavWriter::new(cursor, spec).expect("writer");
            for _ in 0..32_000 {
                writer.write_sample(0i16).unwrap();
            }
            writer.finalize().unwrap();
        }

        let duration = wav_duration_seconds_fast(&wav_bytes).expect("wav duration");

        assert!((duration - 1.0).abs() < 1e-6, "duration {duration}");
    }
}
