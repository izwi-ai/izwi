//! The request envelope of the ASR admission framework (ADM-4, PIPE-15): the
//! memory one ASR request needs while it runs, as a function of its audio
//! length and the backend.
//!
//! Every family transcribes long audio in chunks of at most
//! [`AsrEnvelopeGeometry::max_chunk_secs`] (Parakeet in encoder windows), so a
//! request's working set is bounded by one chunk however long the input is:
//! - host: the canonical 16 kHz samples of one chunk with the resampler's and
//!   padder's copies, and the log-mel features of the chunk;
//! - accelerator: the larger of one encoder layer's live set over the chunk
//!   and one decoder layer's prefill live set over the chunk's prompt (the two
//!   run as separate stages), plus one decode logits row.
//!
//! The forced aligner (ADM-5) reuses the formulas for one alignment window:
//! its prompt holds the reference words beside the audio, its classifier
//! scores only the timestamp rows, its portable prefill attends by query
//! blocks, and its convolution stem runs by slices; each window is reserved
//! as a stage workspace when it runs, not held at load.
//!
//! Activations are priced at F32 on every backend (the families compute
//! softmax, norms and logits in F32 even when their weights are half
//! precision), so the envelope is an upper bound for the half-precision
//! paths. Parakeet keeps its own windowed-encoder pricing
//! ([`parakeet_preparation_bytes`]), whose host part grows with the whole
//! utterance because its decode spans all windows. Nemotron adds its sliced
//! convolution stem ([`nemotron_stem_bytes`]) to its encoder layer.
//!
//! The geometry is pinned per published checkpoint; a test checks the
//! dimensions against the checkpoint census fixtures.

use crate::backends::BackendKind;
use crate::catalog::ModelFamily;
use crate::error::{Error, Result};
use crate::kernels::relpos_attention;
use crate::model::ModelVariant;
use crate::models::architectures::nemotron::asr::nemotron_stem_bytes;
use crate::models::architectures::parakeet::asr::parakeet_preparation_bytes;
use crate::models::architectures::qwen3::asr::{
    qwen3_aligner_max_words, qwen3_audio_cnn_chunk_bytes, qwen3_audio_cnn_slice_chunks,
    QWEN3_ALIGNER_MAX_AUDIO_SECONDS,
};
use crate::models::architectures::qwen3::core::QWEN3_STATELESS_QUERY_BLOCK;

const F32_BYTES: u64 = 4;
const CANONICAL_SAMPLE_RATE: u64 = 16_000;
/// Log-mel features: 128 bins at a 10 ms hop (the widest front end here).
const MEL_BINS: u64 = 128;
const MEL_FRAMES_PER_SEC: u64 = 100;
/// Copies of one chunk's samples alive while it is prepared: the source
/// slice, the resampled copy and the padded STFT input.
const HOST_SAMPLE_COPIES: u64 = 3;
/// Text template and instruction tokens the planners reserve beside the
/// audio (`ASR_TEXT_PROMPT_TOKEN_RESERVE`).
const PROMPT_TEXT_TOKENS: u64 = 128;
/// `[T, hidden]` activations alive inside a layer at once: the residual, the
/// normed input, Q, K, V and the attention output.
const HIDDEN_PLANES: u64 = 6;
/// `[T, ff]` activations alive inside a feed-forward block (up and gate or
/// activation).
const FF_PLANES: u64 = 2;
/// Attention scores and their softmax.
const SCORE_PLANES: u64 = 2;
/// The portable causal prefill's scores per query block: scaled, masked and
/// softmaxed copies are alive together.
const BLOCKED_SCORE_PLANES: u64 = 3;
/// Fixed host allowance for request bookkeeping, tokenization and buffers
/// the formulas do not name.
const HOST_BASE_BYTES: u64 = 16 * 1024 * 1024;
/// Candle's Metal pool rounds every buffer up to a power of two and reuses a
/// free buffer only when it is at least as large (`buf_size`,
/// `find_available_buffer` in `metal_backend/device.rs`), so a Metal working
/// set can take up to twice its tensor bytes. A 175 s aligner window
/// measured 1.6×; the aligner's and Nemotron's Metal envelopes are priced at
/// the bound.
const METAL_POOL_ROUNDING: u64 = 2;

/// What one ASR request holds while it runs, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct AsrRequestEnvelope {
    pub(crate) host_bytes: u64,
    pub(crate) accelerator_bytes: u64,
}

impl AsrRequestEnvelope {
    /// Both parts in one memory domain (CPU and Metal share one).
    pub(crate) fn total_bytes(self) -> Result<u64> {
        self.host_bytes
            .checked_add(self.accelerator_bytes)
            .ok_or_else(overflow)
    }

    /// `slots` concurrent requests.
    pub(crate) fn scaled(self, slots: usize) -> Result<Self> {
        self.scaled_by(u64::try_from(slots.max(1)).map_err(|_| overflow())?)
    }

    fn scaled_by(self, factor: u64) -> Result<Self> {
        Ok(Self {
            host_bytes: self.host_bytes.checked_mul(factor).ok_or_else(overflow)?,
            accelerator_bytes: self
                .accelerator_bytes
                .checked_mul(factor)
                .ok_or_else(overflow)?,
        })
    }
}

/// One transformer stack's dimensions for the envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StackGeometry {
    pub(crate) hidden: u64,
    pub(crate) ff: u64,
    pub(crate) heads: u64,
}

/// The envelope inputs of one ASR checkpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AsrEnvelopeGeometry {
    /// The longest audio one encoder/decoder pass takes.
    pub(crate) max_chunk_secs: f32,
    /// Encoder sequence positions per second of audio, at the attention.
    pub(crate) encoder_positions_per_sec: f32,
    /// Encoder attention window when it is local (`None`: the whole chunk).
    pub(crate) encoder_window_secs: Option<f32>,
    pub(crate) encoder: StackGeometry,
    /// Decoder prompt tokens per second of audio (`0` when audio enters
    /// through cross-attention or a transducer).
    pub(crate) audio_tokens_per_sec: f32,
    /// Decoder positions beside the audio tokens: the text prompt for LLM
    /// decoders, the whole target window for Whisper.
    pub(crate) prompt_tokens: u64,
    pub(crate) decoder: StackGeometry,
    pub(crate) vocab: u64,
    /// The audio convolution stem, when it is priced (`None`: folded into
    /// the encoder estimate).
    pub(crate) conv_stem: Option<ConvStemGeometry>,
    /// The forced aligner's text side; `None` for ASR.
    pub(crate) forced_alignment: Option<ForcedAlignmentGeometry>,
    /// The encoder's Shaw relative-position attention, when it has one.
    pub(crate) encoder_rel_pos: Option<ShawRelPosGeometry>,
}

/// Block-local Shaw relative-position attention (the Granite Speech
/// conformers): each `context`-frame block gathers a `[context, context,
/// head_dim]` slice of the position table and scores every query against it
/// in F32, beside the content scores [`layer_bytes`] prices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShawRelPosGeometry {
    pub(crate) head_dim: u64,
}

/// A convolution stem over 1 s feature chunks that runs by slices of whole
/// chunks (`AudioTower::conv_stem`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConvStemGeometry {
    pub(crate) channels: u64,
    pub(crate) mel_bins: u64,
    pub(crate) chunk_frames: u64,
    /// Feature rows (mel bins / 8) and frames per chunk after the stem.
    pub(crate) output_rows: u64,
    pub(crate) output_frames: u64,
    pub(crate) conv_chunksize: usize,
}

/// What a forced-alignment window adds to the ASR formulas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ForcedAlignmentGeometry {
    /// Prompt tokens per aligned word: its text and two timestamp markers.
    pub(crate) tokens_per_word: f32,
    /// Classifier rows per word (its start and end timestamps).
    pub(crate) scored_rows_per_word: u64,
    /// Query rows per block of the portable causal prefill.
    pub(crate) query_block: u64,
}

const fn stack(hidden: u64, ff: u64, heads: u64) -> StackGeometry {
    StackGeometry { hidden, ff, heads }
}

/// The pinned geometry of `variant`, or `None` for a variant that is not an
/// envelope-priced ASR checkpoint (Parakeet is priced by its own windowed
/// formula, see [`request_envelope`]).
pub(crate) fn envelope_geometry(variant: ModelVariant) -> Option<AsrEnvelopeGeometry> {
    // Long-form chunking cuts at `AsrLongFormConfig::default().hard_max_chunk_secs`.
    const CHUNK_SECS: f32 = 30.0;
    Some(match variant {
        // Encoder over 1,500 positions per 30 s window; the decoder sees the
        // audio through cross-attention, with up to 448 target positions.
        ModelVariant::WhisperLargeV3Turbo => AsrEnvelopeGeometry {
            max_chunk_secs: CHUNK_SECS,
            encoder_positions_per_sec: 50.0,
            encoder_window_secs: None,
            encoder: stack(1280, 5120, 20),
            audio_tokens_per_sec: 0.0,
            prompt_tokens: 448,
            decoder: stack(1280, 5120, 20),
            vocab: 51_866,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // Audio tower after its ×8 convolution stem: 13 positions per second.
        ModelVariant::Qwen3Asr06BGguf => AsrEnvelopeGeometry {
            max_chunk_secs: CHUNK_SECS,
            encoder_positions_per_sec: 13.0,
            encoder_window_secs: None,
            encoder: stack(896, 3584, 14),
            audio_tokens_per_sec: 13.0,
            prompt_tokens: PROMPT_TEXT_TOKENS,
            decoder: stack(1024, 3072, 16),
            vocab: 151_936,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        ModelVariant::Qwen3Asr17BGguf => AsrEnvelopeGeometry {
            max_chunk_secs: CHUNK_SECS,
            encoder_positions_per_sec: 13.0,
            encoder_window_secs: None,
            encoder: stack(1024, 4096, 16),
            audio_tokens_per_sec: 13.0,
            prompt_tokens: PROMPT_TEXT_TOKENS,
            decoder: stack(2048, 6144, 16),
            vocab: 151_936,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // FastConformer at 12.5 positions per second; an RNN-T prediction
        // network and joint (13,088 outputs) instead of an LLM decoder.
        ModelVariant::Nemotron35AsrStreaming06B => AsrEnvelopeGeometry {
            max_chunk_secs: CHUNK_SECS,
            encoder_positions_per_sec: 12.5,
            encoder_window_secs: None,
            encoder: stack(1024, 4096, 8),
            audio_tokens_per_sec: 0.0,
            prompt_tokens: 0,
            decoder: stack(640, 640, 1),
            vocab: 13_088,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // Conformer over 50 positions per second in 4 s attention blocks;
        // the projector emits 10 audio tokens per second. Granite Speech 5.0
        // keeps 4.1's shapes.
        _ if matches!(
            variant.family(),
            ModelFamily::GraniteSpeechAsr | ModelFamily::GraniteSpeech5Asr
        ) =>
        {
            AsrEnvelopeGeometry {
                max_chunk_secs: CHUNK_SECS,
                encoder_positions_per_sec: 50.0,
                encoder_window_secs: Some(4.0),
                encoder: stack(1024, 4096, 8),
                audio_tokens_per_sec: 10.0,
                prompt_tokens: PROMPT_TEXT_TOKENS,
                decoder: stack(2048, 8192, 32),
                vocab: 100_353,
                conv_stem: None,
                forced_alignment: None,
                encoder_rel_pos: Some(ShawRelPosGeometry { head_dim: 128 }),
            }
        }
        // The retained route takes one 60 s tokenizer chunk (450 audio
        // tokens) and 512 prompt tokens; the σ-VAE tokenizers are
        // convolutional (priced as a 7.5 Hz stack of the decoder width).
        ModelVariant::VibeVoiceAsr => AsrEnvelopeGeometry {
            max_chunk_secs: 60.0,
            encoder_positions_per_sec: 7.5,
            encoder_window_secs: None,
            encoder: stack(3584, 18_944, 28),
            audio_tokens_per_sec: 7.5,
            prompt_tokens: 512,
            decoder: stack(3584, 18_944, 28),
            vocab: 152_064,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // Causal Whisper-style encoder at 50 positions per second, 12.5
        // audio tokens per second into the decoder.
        ModelVariant::VoxtralMini4BRealtime2602 => AsrEnvelopeGeometry {
            max_chunk_secs: CHUNK_SECS,
            encoder_positions_per_sec: 50.0,
            encoder_window_secs: None,
            encoder: stack(1280, 5120, 32),
            audio_tokens_per_sec: 12.5,
            prompt_tokens: PROMPT_TEXT_TOKENS,
            decoder: stack(3072, 9216, 32),
            vocab: 131_072,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // FastConformer at 12.5 positions per second into the LFM2 backbone.
        ModelVariant::Lfm25Audio15BGguf => AsrEnvelopeGeometry {
            max_chunk_secs: CHUNK_SECS,
            encoder_positions_per_sec: 12.5,
            encoder_window_secs: None,
            encoder: stack(512, 2048, 8),
            audio_tokens_per_sec: 12.5,
            prompt_tokens: PROMPT_TEXT_TOKENS,
            decoder: stack(2048, 8192, 32),
            vocab: 65_536,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // Cohere Transcribe 2's Conformer after its ×8 subsampling: 12.5
        // positions per second, attended over the whole piece of up to 35 s.
        // The decoder reads them through cross-attention, with up to 512
        // target positions.
        _ if variant.family() == ModelFamily::CohereTranscribe2Asr => AsrEnvelopeGeometry {
            max_chunk_secs: 35.0,
            encoder_positions_per_sec: 12.5,
            encoder_window_secs: None,
            encoder: if variant == ModelVariant::CohereTranscribe2Nano {
                stack(768, 2304, 8)
            } else {
                stack(1280, 3840, 8)
            },
            audio_tokens_per_sec: 0.0,
            prompt_tokens: 512,
            decoder: stack(1024, 3072, 8),
            vocab: 16_384,
            conv_stem: None,
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // Rumble's audio tower after its ×8 convolution stem: 13 positions
        // per second in 8 s attention windows, into a 14-layer decoder over
        // a 99,630-token vocabulary.
        _ if variant.family() == ModelFamily::RumbleAsr => AsrEnvelopeGeometry {
            max_chunk_secs: CHUNK_SECS,
            encoder_positions_per_sec: 13.0,
            encoder_window_secs: Some(8.0),
            encoder: stack(896, 3584, 14),
            audio_tokens_per_sec: 13.0,
            prompt_tokens: PROMPT_TEXT_TOKENS,
            decoder: stack(1024, 3072, 16),
            vocab: 99_630,
            conv_stem: Some(ConvStemGeometry {
                channels: 480,
                mel_bins: MEL_BINS,
                chunk_frames: MEL_FRAMES_PER_SEC,
                output_rows: MEL_BINS / 8,
                output_frames: 13,
                conv_chunksize: 500,
            }),
            forced_alignment: None,
            encoder_rel_pos: None,
        },
        // The audio tower of Qwen3-ASR-1.7B (104-position ≈ 8 s attention
        // windows after the ×8 stem) under a 5,000-class timestamp head; the
        // prompt is the window's audio and about 3.5 tokens per word.
        _ if variant.family() == ModelFamily::Qwen3ForcedAligner => AsrEnvelopeGeometry {
            max_chunk_secs: QWEN3_ALIGNER_MAX_AUDIO_SECONDS as f32,
            encoder_positions_per_sec: 13.0,
            encoder_window_secs: Some(8.0),
            encoder: stack(1024, 4096, 16),
            audio_tokens_per_sec: 13.0,
            // `<|audio_start|>` and `<|audio_end|>`.
            prompt_tokens: 2,
            decoder: stack(1024, 3072, 16),
            vocab: 5_000,
            conv_stem: Some(ConvStemGeometry {
                channels: 480,
                mel_bins: MEL_BINS,
                chunk_frames: MEL_FRAMES_PER_SEC,
                output_rows: MEL_BINS / 8,
                output_frames: 13,
                conv_chunksize: 500,
            }),
            forced_alignment: Some(ForcedAlignmentGeometry {
                tokens_per_word: 3.5,
                scored_rows_per_word: 2,
                query_block: QWEN3_STATELESS_QUERY_BLOCK as u64,
            }),
            encoder_rel_pos: None,
        },
        _ => return None,
    })
}

/// Parakeet's encoder window: 1,024 frames (81.92 s) plus 128 frames of
/// context on each side (`EncoderWindowing::V3`).
const PARAKEET_WINDOW_SECS: f32 = 102.4;

/// The longest audio one pass of `variant` takes, or `None` for a variant
/// without an envelope.
pub(crate) fn max_chunk_secs(variant: ModelVariant) -> Option<f32> {
    if variant == ModelVariant::ParakeetTdt06BV3 {
        return Some(PARAKEET_WINDOW_SECS);
    }
    envelope_geometry(variant).map(|geometry| geometry.max_chunk_secs)
}

/// Planners cut long audio at 95% of the solved invocation limit
/// (`NativeExecutor::asr_chunk_plan`), so a full 30 s chunk needs a context
/// sized for `30 / 0.95` seconds.
const PLANNED_CHUNK_SECS: f32 = 30.0 / 0.95;

/// The smallest decoder context, in tokens, one `variant` sequence needs for
/// one full chunk: its text prompt, the chunk's audio tokens and its decode
/// budget (P2.5, ADM-10). A state fit must reach at least this, or refuse
/// the load: a smaller published context cannot hold a default request
/// (an LFM2.5 Audio fit published 320 tokens, below a 30 s prompt of 391).
/// `None` for families without an LLM decoder context (Parakeet, Nemotron).
pub(crate) fn minimum_sequence_tokens(variant: ModelVariant) -> Option<u64> {
    use crate::runtime::{asr_sequence_ceiling, ASR_TEXT_PROMPT_TOKEN_RESERVE as PROMPT};
    // One row of the model's whole context: an hour of audio (45,000 tokens)
    // and its completion budget. KV costs 6 KiB per 16-bit token here, so
    // the floor is about 384 MiB beside 32 GiB of weights.
    if variant.family() == ModelFamily::NemotronTranscribeAsr {
        return Some(crate::models::architectures::nemotron_transcribe::MAX_CONTEXT_TOKENS as u64);
    }
    // One row of a 30 s window: its 375 audio tokens, the chat turn and
    // instruction around them, and the planned decode. 220 KiB of BF16 KV
    // per token, so the floor is about 200 MiB beside 48 GiB of weights.
    if variant.family() == ModelFamily::SovTranscribeAsr {
        return Some(1_024);
    }
    let geometry = envelope_geometry(variant)?;
    let rate = geometry.audio_tokens_per_sec;
    let tokens = match variant {
        // The decoder's whole target window (prompt and output).
        ModelVariant::WhisperLargeV3Turbo => geometry.prompt_tokens as usize,
        _ if variant.family() == ModelFamily::CohereTranscribe2Asr => {
            geometry.prompt_tokens as usize
        }
        // Single-pass planning reserves the default generation budget.
        ModelVariant::Qwen3Asr06BGguf | ModelVariant::Qwen3Asr17BGguf => {
            asr_sequence_ceiling(PROMPT, rate, PLANNED_CHUNK_SECS, 768)
        }
        // One planned chunk with the checkpoint's default decode budget.
        _ if variant.family() == ModelFamily::RumbleAsr => asr_sequence_ceiling(
            PROMPT,
            rate,
            PLANNED_CHUNK_SECS,
            crate::models::architectures::rumble::RUMBLE_DEFAULT_MAX_NEW_TOKENS,
        ),
        _ if variant.family() == ModelFamily::GraniteSpeechAsr => asr_sequence_ceiling(
            PROMPT,
            rate,
            PLANNED_CHUNK_SECS,
            crate::runtime::granite_auto_asr_max_tokens_for_duration(30.0),
        ),
        _ if variant.family() == ModelFamily::GraniteSpeech5Asr => asr_sequence_ceiling(
            PROMPT,
            rate,
            PLANNED_CHUNK_SECS,
            crate::models::architectures::granite_speech5::asr::granite_speech5_auto_max_tokens_for_duration(
                30.0,
            ),
        ),
        // The retained route's one 60 s tokenizer chunk.
        ModelVariant::VibeVoiceAsr => asr_sequence_ceiling(
            geometry.prompt_tokens as usize,
            rate,
            geometry.max_chunk_secs,
            crate::models::architectures::vibevoice::asr::vibevoice_auto_asr_max_tokens_for_duration(
                geometry.max_chunk_secs,
            ),
        ),
        // The realtime decoder emits about one token per audio token.
        ModelVariant::VoxtralMini4BRealtime2602 => asr_sequence_ceiling(
            PROMPT,
            rate,
            PLANNED_CHUNK_SECS,
            (rate * PLANNED_CHUNK_SECS).ceil() as usize,
        ),
        // LFM2.5 Audio cuts 30 s chunks itself and decodes up to its
        // single-pass default.
        ModelVariant::Lfm25Audio15BGguf => asr_sequence_ceiling(
            PROMPT,
            rate,
            geometry.max_chunk_secs,
            crate::models::registry::LFM25_AUDIO_ASR_DEFAULT_MAX_NEW_TOKENS,
        ),
        _ => return None,
    };
    u64::try_from(tokens).ok()
}

fn overflow() -> Error {
    Error::Overloaded("ASR request envelope overflow".into())
}

fn product(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(1u64, |total, value| total.checked_mul(*value))
        .ok_or_else(overflow)
}

fn sum(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(0u64, |total, value| total.checked_add(*value))
        .ok_or_else(overflow)
}

fn positions(rate: f32, secs: f32) -> u64 {
    (rate * secs).ceil().max(0.0) as u64
}

/// One layer's live activations over `length` positions attending over
/// `context` positions.
fn layer_bytes(geometry: StackGeometry, length: u64, context: u64) -> Result<u64> {
    sum(&[
        product(&[HIDDEN_PLANES, length, geometry.hidden, F32_BYTES])?,
        product(&[FF_PLANES, length, geometry.ff, F32_BYTES])?,
        product(&[SCORE_PLANES, geometry.heads, length, context, F32_BYTES])?,
    ])
}

/// The Shaw relative-position transients of one encoder layer over `length`
/// positions in blocks of `context` (`relative_position_bias` in the Granite
/// Speech encoders), beside its content scores: the gathered `[C, C, Dh]`
/// table with its F32 copy and transposed copy, the F32 query and its
/// transposed copy over the padded length, and the F32 position scores with
/// their transposed and scaled copies. Priced at F32 like every activation.
fn shaw_rel_pos_bytes(
    geometry: StackGeometry,
    rel_pos: ShawRelPosGeometry,
    length: u64,
    context: u64,
) -> Result<u64> {
    const TABLE_PLANES: u64 = 3;
    const QUERY_PLANES: u64 = 2;
    const POSITION_SCORE_PLANES: u64 = 3;
    let context = context.max(1);
    let padded = length
        .div_ceil(context)
        .checked_mul(context)
        .ok_or_else(overflow)?;
    sum(&[
        product(&[TABLE_PLANES, context, context, rel_pos.head_dim, F32_BYTES])?,
        product(&[
            QUERY_PLANES,
            padded,
            geometry.heads,
            rel_pos.head_dim,
            F32_BYTES,
        ])?,
        product(&[
            POSITION_SCORE_PLANES,
            geometry.heads,
            padded,
            context,
            F32_BYTES,
        ])?,
    ])
}

/// One encoder layer's live bytes: [`layer_bytes`], plus a Shaw encoder's
/// position copies ([`shaw_rel_pos_bytes`]). With the fused attention
/// kernel (`fused_attention`: on CUDA once its self-check passed) the layer
/// holds neither the score planes nor those copies.
fn encoder_layer_bytes(
    geometry: AsrEnvelopeGeometry,
    length: u64,
    context: u64,
    fused_attention: bool,
) -> Result<u64> {
    let encoder = geometry.encoder;
    if fused_attention {
        return sum(&[
            product(&[HIDDEN_PLANES, length, encoder.hidden, F32_BYTES])?,
            product(&[FF_PLANES, length, encoder.ff, F32_BYTES])?,
        ]);
    }
    let layer = layer_bytes(encoder, length, context)?;
    match geometry.encoder_rel_pos {
        Some(rel_pos) => sum(&[
            layer,
            shaw_rel_pos_bytes(encoder, rel_pos, length, context)?,
        ]),
        None => Ok(layer),
    }
}

/// One causal prefill layer over `length` positions whose attention runs
/// `block` query rows at a time against the keys before them.
fn blocked_prefill_bytes(geometry: StackGeometry, length: u64, block: u64) -> Result<u64> {
    sum(&[
        product(&[HIDDEN_PLANES, length, geometry.hidden, F32_BYTES])?,
        product(&[FF_PLANES, length, geometry.ff, F32_BYTES])?,
        product(&[
            BLOCKED_SCORE_PLANES,
            geometry.heads,
            block.min(length),
            length,
            F32_BYTES,
        ])?,
    ])
}

impl ConvStemGeometry {
    /// The stem's peak over `chunks` chunks: one slice's transient beside
    /// the slice outputs already produced, and those outputs with their
    /// concatenation.
    fn bytes(self, chunks: u64) -> Result<u64> {
        let slice = qwen3_audio_cnn_slice_chunks(
            self.channels,
            self.mel_bins,
            self.chunk_frames,
            Some(self.conv_chunksize),
        ) as u64;
        let transient = product(&[
            slice.min(chunks),
            qwen3_audio_cnn_chunk_bytes(self.channels, self.mel_bins, self.chunk_frames),
        ])?;
        let outputs = product(&[
            2,
            chunks,
            self.channels,
            self.output_rows,
            self.output_frames,
            F32_BYTES,
        ])?;
        sum(&[transient, outputs])
    }
}

/// The envelope of one `variant` request over `audio_secs` of audio on
/// `backend`, or `None` for a variant without one. Audio beyond one chunk
/// adds nothing (it is chunked), except Parakeet's host features and
/// stitched encoder output, which span the whole utterance and grow linearly.
pub(crate) fn request_envelope(
    variant: ModelVariant,
    audio_secs: f32,
    backend: BackendKind,
) -> Result<Option<AsrRequestEnvelope>> {
    let audio_secs = if audio_secs.is_finite() {
        audio_secs.max(0.0)
    } else {
        0.0
    };
    if variant == ModelVariant::ParakeetTdt06BV3 {
        let samples = usize::try_from(positions(CANONICAL_SAMPLE_RATE as f32, audio_secs))
            .map_err(|_| overflow())?;
        let bytes = parakeet_preparation_bytes(samples, backend)?;
        return Ok(Some(AsrRequestEnvelope {
            host_bytes: sum(&[HOST_BASE_BYTES, bytes.host_bytes])?,
            accelerator_bytes: bytes.device_bytes()?,
        }));
    }
    let Some(geometry) = envelope_geometry(variant) else {
        return Ok(None);
    };
    // Without the transcript, a window holds the most words it accepts.
    let words = geometry
        .forced_alignment
        .map(|_| qwen3_aligner_max_words(f64::from(audio_secs.min(geometry.max_chunk_secs))));
    let mut envelope = geometry_envelope(geometry, audio_secs, words, backend)?;
    if variant == ModelVariant::Nemotron35AsrStreaming06B {
        envelope.accelerator_bytes = nemotron_accelerator_bytes(
            envelope.accelerator_bytes,
            audio_secs.min(geometry.max_chunk_secs),
            backend,
        )?;
    }
    Ok(Some(envelope))
}

/// Nemotron's stem runs before its encoder layers, in time slices
/// ([`nemotron_stem_bytes`]), and Candle's Metal pool keeps the stem's
/// buffers while the layers run, so the stem adds to the encoder layer's
/// live set. On Metal both are priced at the pool-rounding bound: a 30 s
/// request grew device memory by 0.17 GB, against 0.26 GB priced.
fn nemotron_accelerator_bytes(encoder_bytes: u64, secs: f32, backend: BackendKind) -> Result<u64> {
    let frames =
        usize::try_from(positions(MEL_FRAMES_PER_SEC as f32, secs)).map_err(|_| overflow())?;
    let bytes = sum(&[encoder_bytes, nemotron_stem_bytes(frames)?])?;
    if backend == BackendKind::Metal {
        product(&[bytes, METAL_POOL_ROUNDING])
    } else {
        Ok(bytes)
    }
}

/// The working set of one forced-alignment window of `audio_secs` holding
/// `words` words on `backend`, or `None` for a variant that is not a forced
/// aligner.
pub(crate) fn forced_alignment_envelope(
    variant: ModelVariant,
    audio_secs: f32,
    words: usize,
    backend: BackendKind,
) -> Result<Option<AsrRequestEnvelope>> {
    let Some(geometry) = envelope_geometry(variant).filter(|g| g.forced_alignment.is_some()) else {
        return Ok(None);
    };
    let audio_secs = if audio_secs.is_finite() {
        audio_secs.max(0.0)
    } else {
        0.0
    };
    geometry_envelope(geometry, audio_secs, Some(words), backend).map(Some)
}

fn geometry_envelope(
    geometry: AsrEnvelopeGeometry,
    audio_secs: f32,
    words: Option<usize>,
    backend: BackendKind,
) -> Result<AsrRequestEnvelope> {
    let secs = audio_secs.min(geometry.max_chunk_secs);
    let samples = positions(CANONICAL_SAMPLE_RATE as f32, secs);
    let host_bytes = sum(&[
        HOST_BASE_BYTES,
        product(&[HOST_SAMPLE_COPIES, samples, F32_BYTES])?,
        product(&[
            2,
            MEL_BINS,
            positions(MEL_FRAMES_PER_SEC as f32, secs),
            F32_BYTES,
        ])?,
    ])?;
    let encoder_length = positions(geometry.encoder_positions_per_sec, secs).max(1);
    let encoder_context = geometry
        .encoder_window_secs
        .map_or(encoder_length, |window| {
            positions(geometry.encoder_positions_per_sec, window).min(encoder_length)
        })
        .max(1);
    let fused = geometry.encoder_rel_pos.is_some() && relpos_attention::fused_priced(backend);
    let encoder = encoder_layer_bytes(geometry, encoder_length, encoder_context, fused)?;
    let words = u64::try_from(words.unwrap_or(0)).map_err(|_| overflow())?;
    let text_tokens = geometry.forced_alignment.map_or(0, |alignment| {
        (alignment.tokens_per_word * words as f32).ceil() as u64
    });
    let prompt = sum(&[
        positions(geometry.audio_tokens_per_sec, secs),
        geometry.prompt_tokens,
        text_tokens,
    ])?
    .max(1);
    let prefill = match geometry.forced_alignment {
        Some(alignment) => blocked_prefill_bytes(geometry.decoder, prompt, alignment.query_block)?,
        None => layer_bytes(geometry.decoder, prompt, prompt)?,
    };
    let stem = match geometry.conv_stem {
        Some(stem) => stem.bytes(secs.ceil().max(1.0) as u64)?,
        None => 0,
    };
    // ASR reads one decode row; the aligner its timestamp rows.
    let logits_rows = geometry.forced_alignment.map_or(Ok(1), |alignment| {
        product(&[alignment.scored_rows_per_word, words]).map(|rows| rows.max(1))
    })?;
    let logits = product(&[logits_rows, geometry.vocab, F32_BYTES])?;
    let mut accelerator_bytes = sum(&[encoder.max(prefill).max(stem), logits])?;
    // The ASR families keep their established Metal pricing.
    if geometry.forced_alignment.is_some() && backend == BackendKind::Metal {
        accelerator_bytes = product(&[accelerator_bytes, METAL_POOL_ROUNDING])?;
    }
    Ok(AsrRequestEnvelope {
        host_bytes,
        accelerator_bytes,
    })
}

/// What load holds back from the state fits for `request_slots` concurrent
/// requests, each on one full chunk (Parakeet: one full encoder window).
/// `None` for the forced aligner: it has no state fit, and each alignment
/// window reserves its own envelope as a stage workspace.
pub(crate) fn deferred_request_envelope(
    variant: ModelVariant,
    backend: BackendKind,
    request_slots: usize,
) -> Result<Option<AsrRequestEnvelope>> {
    if envelope_geometry(variant).is_some_and(|geometry| geometry.forced_alignment.is_some()) {
        return Ok(None);
    }
    let Some(secs) = max_chunk_secs(variant) else {
        return Ok(None);
    };
    let Some(envelope) = request_envelope(variant, secs, backend)? else {
        return Ok(None);
    };
    let slots = u64::try_from(request_slots.max(1)).map_err(|_| overflow())?;
    envelope.scaled_by(slots).map(Some)
}

/// BF16: the KV and prepared-input dtype of the CUDA ASR decoders.
const BF16_BYTES: u64 = 2;
/// Parakeet-TDT-0.6B-v3's encoder: 1,024 wide at 12.5 positions per second.
const PARAKEET_ENCODER_HIDDEN: u64 = 1024;
const PARAKEET_ENCODER_POSITIONS_PER_SEC: f32 = 12.5;
/// Whisper Large v3 Turbo's decoder layers (each with self and cross
/// attention over 1,280-wide K and V).
const WHISPER_DECODER_LAYERS: u64 = 4;
/// Cohere Transcribe 2's decoder: 8 layers (Nano 4), 4 KV heads of 128 in
/// self attention, and CUDA static-attention slots in granules of 32 tokens.
const COHERE_TRANSCRIBE2_DECODER_LAYERS: u64 = 8;
const COHERE_TRANSCRIBE2_NANO_DECODER_LAYERS: u64 = 4;
const COHERE_TRANSCRIBE2_SELF_KV_WIDTH: u64 = 512;
const COHERE_TRANSCRIBE2_CUDA_SLOT_GRANULE: u64 = 32;
/// Whisper's CUDA cross-attention memory: 1,500 encoder positions padded
/// to the 32-token flash-attention block.
const WHISPER_CUDA_CROSS_TOKENS: u64 = 1_504;
/// Allowance for one VibeVoice-ASR row's acoustic and semantic tokenizer
/// streaming caches (convolution histories of a few MiB).
const VIBEVOICE_TOKENIZER_STATE_BYTES: u64 = 16 * 1024 * 1024;

/// A language-model decoder's KV width: its layers and the K (or V) width of
/// one layer (`num_key_value_heads × head_dim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecoderKvGeometry {
    layers: u64,
    kv_width: u64,
}

/// The pinned decoder KV geometry of the ASR variants whose decode runs
/// wider than the engine rows on CUDA (checked against the checkpoint
/// census in the tests).
fn decoder_kv_geometry(variant: ModelVariant) -> Option<DecoderKvGeometry> {
    Some(match variant {
        // Qwen3-0.6B and Qwen3-1.7B: 28 layers, 8 KV heads of 128.
        ModelVariant::Qwen3Asr06BGguf | ModelVariant::Qwen3Asr17BGguf => DecoderKvGeometry {
            layers: 28,
            kv_width: 1024,
        },
        // Qwen2.5-7B: 28 layers, 4 KV heads of 128.
        ModelVariant::VibeVoiceAsr => DecoderKvGeometry {
            layers: 28,
            kv_width: 512,
        },
        // Voxtral's Ministral decoder: 26 layers, 8 KV heads of 128.
        ModelVariant::VoxtralMini4BRealtime2602 => DecoderKvGeometry {
            layers: 26,
            kv_width: 1024,
        },
        // Granite Speech 4.1's Granite 4.0 decoder: 40 layers, 4 KV heads
        // of 128.
        ModelVariant::GraniteSpeech412B | ModelVariant::GraniteSpeech412BPlus => {
            DecoderKvGeometry {
                layers: 40,
                kv_width: 512,
            }
        }
        // Granite Speech 5.0's YaRN-extended granite-4.0-1b: 40 layers, 4
        // KV heads of 128, in both releases.
        ModelVariant::GraniteSpeech502B | ModelVariant::GraniteSpeech502BGguf => {
            DecoderKvGeometry {
                layers: 40,
                kv_width: 512,
            }
        }
        // Rumble's Qwen3 trunk: 14 layers, 8 KV heads of 128.
        ModelVariant::Rumble2Flash => DecoderKvGeometry {
            layers: 14,
            kv_width: 1024,
        },
        _ => return None,
    })
}

/// What one continuous decode row of `variant` holds on CUDA, for the
/// load's decode-width fit (`catalog::fit_asr_decode_width`): its retained
/// sequence state, one prepared-input row and its decode workspace. A
/// language-model decoder holds BF16 K and V over one planned chunk
/// ([`minimum_sequence_tokens`]), that chunk's BF16 prepared embeddings and
/// an F32 logits row (VibeVoice also its tokenizer caches). A transducer
/// holds one pass's F32 encoder output (Parakeet one encoder window,
/// Nemotron one 30 s chunk) and its sealed per-row decode workspace; its
/// predictor state is a few KiB. Whisper holds F16 K and V of its whole
/// target window in self attention, its slot of the retained
/// cross-attention pool, its prepared cross-attention memory (the encoder
/// output projected per layer) until the request ends, and an F32 logits
/// row. `None` for a variant whose decode does not run wider than the
/// engine rows.
pub(crate) fn cuda_decode_row_bytes(variant: ModelVariant) -> Result<Option<u64>> {
    use crate::models::architectures::nemotron::asr::NEMOTRON_RETAINED_WORKSPACE_PER_ROW_BYTES;
    use crate::models::architectures::parakeet::asr::PARAKEET_RETAINED_WORKSPACE_PER_ROW_BYTES;
    let transducer = |positions_per_sec: f32, secs: f32, hidden: u64, workspace: u64| {
        sum(&[
            product(&[positions(positions_per_sec, secs), hidden, F32_BYTES])?,
            workspace,
        ])
    };
    let bytes = match variant {
        ModelVariant::ParakeetTdt06BV3 => transducer(
            PARAKEET_ENCODER_POSITIONS_PER_SEC,
            PARAKEET_WINDOW_SECS,
            PARAKEET_ENCODER_HIDDEN,
            PARAKEET_RETAINED_WORKSPACE_PER_ROW_BYTES,
        )?,
        ModelVariant::Nemotron35AsrStreaming06B => {
            let Some(geometry) = envelope_geometry(variant) else {
                return Ok(None);
            };
            transducer(
                geometry.encoder_positions_per_sec,
                geometry.max_chunk_secs,
                geometry.encoder.hidden,
                NEMOTRON_RETAINED_WORKSPACE_PER_ROW_BYTES,
            )?
        }
        ModelVariant::WhisperLargeV3Turbo => {
            let Some(geometry) = envelope_geometry(variant) else {
                return Ok(None);
            };
            let per_token = product(&[
                2,
                WHISPER_DECODER_LAYERS,
                geometry.decoder.hidden,
                BF16_BYTES,
            ])?;
            let memory_tokens =
                positions(geometry.encoder_positions_per_sec, geometry.max_chunk_secs);
            sum(&[
                product(&[
                    sum(&[
                        geometry.prompt_tokens,
                        WHISPER_CUDA_CROSS_TOKENS,
                        memory_tokens,
                    ])?,
                    per_token,
                ])?,
                product(&[geometry.vocab, F32_BYTES])?,
            ])?
        }
        // A Cohere Transcribe 2 row: F32 self-attention K and V over its
        // whole 512-position window (4 KV heads of 128), its BF16
        // cross-attention slot (8 heads of 128, the 35 s window's 438
        // encoder frames rounded up to the slot granule), its prepared
        // cross-attention memory of the same shape until the request ends,
        // the two F32 encoder streams word timing reads, and an F32 logits
        // row.
        _ if variant.family() == ModelFamily::CohereTranscribe2Asr => {
            let Some(geometry) = envelope_geometry(variant) else {
                return Ok(None);
            };
            let layers = if variant == ModelVariant::CohereTranscribe2Nano {
                COHERE_TRANSCRIBE2_NANO_DECODER_LAYERS
            } else {
                COHERE_TRANSCRIBE2_DECODER_LAYERS
            };
            let memory_tokens =
                positions(geometry.encoder_positions_per_sec, geometry.max_chunk_secs);
            let slot_tokens = memory_tokens.div_ceil(COHERE_TRANSCRIBE2_CUDA_SLOT_GRANULE)
                * COHERE_TRANSCRIBE2_CUDA_SLOT_GRANULE;
            sum(&[
                product(&[
                    geometry.prompt_tokens,
                    2,
                    layers,
                    COHERE_TRANSCRIBE2_SELF_KV_WIDTH,
                    F32_BYTES,
                ])?,
                product(&[
                    sum(&[slot_tokens, memory_tokens])?,
                    2,
                    layers,
                    geometry.decoder.hidden,
                    BF16_BYTES,
                ])?,
                product(&[2, memory_tokens, geometry.encoder.hidden, F32_BYTES])?,
                product(&[geometry.vocab, F32_BYTES])?,
            ])?
        }
        // One row's 30 s window (`minimum_sequence_tokens`) of the published
        // Gemma 4 decoder's BF16 KV (220 KiB a token across its sliding and
        // full layers), and its F32 logits and their sampling copy over the
        // 262,144-token vocabulary. Unpriced, the decode kept the engine's
        // eight rows beside 28 GiB of headroom.
        _ if variant.family() == ModelFamily::SovTranscribeAsr => {
            const KV_BYTES_PER_TOKEN: u64 = 225_280;
            const VOCAB: u64 = 262_144;
            let Some(tokens) = minimum_sequence_tokens(variant) else {
                return Ok(None);
            };
            sum(&[
                product(&[tokens, KV_BYTES_PER_TOKEN])?,
                product(&[VOCAB, F32_BYTES, 2])?,
            ])?
        }
        _ => {
            let (Some(kv), Some(geometry), Some(tokens)) = (
                decoder_kv_geometry(variant),
                envelope_geometry(variant),
                minimum_sequence_tokens(variant),
            ) else {
                return Ok(None);
            };
            let per_token = sum(&[
                product(&[2, kv.layers, kv.kv_width, BF16_BYTES])?,
                product(&[geometry.decoder.hidden, BF16_BYTES])?,
            ])?;
            let tokenizer = if variant == ModelVariant::VibeVoiceAsr {
                VIBEVOICE_TOKENIZER_STATE_BYTES
            } else {
                0
            };
            sum(&[
                product(&[tokens, per_token])?,
                product(&[geometry.vocab, F32_BYTES])?,
                tokenizer,
            ])?
        }
    };
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENVELOPE_VARIANTS: [ModelVariant; 14] = [
        ModelVariant::Rumble2Flash,
        ModelVariant::CohereTranscribe2,
        ModelVariant::CohereTranscribe2Nano,
        ModelVariant::WhisperLargeV3Turbo,
        ModelVariant::Qwen3Asr06BGguf,
        ModelVariant::Qwen3Asr17BGguf,
        ModelVariant::ParakeetTdt06BV3,
        ModelVariant::Nemotron35AsrStreaming06B,
        ModelVariant::GraniteSpeech412BPlus,
        ModelVariant::GraniteSpeech412B,
        ModelVariant::GraniteSpeech502B,
        ModelVariant::VibeVoiceAsr,
        ModelVariant::VoxtralMini4BRealtime2602,
        ModelVariant::Lfm25Audio15BGguf,
    ];

    fn envelope(variant: ModelVariant, secs: f32) -> AsrRequestEnvelope {
        request_envelope(variant, secs, BackendKind::Metal)
            .unwrap()
            .expect("ASR envelope")
    }

    /// Envelopes grow with audio length, stop growing at one chunk (Parakeet:
    /// only its whole-utterance host features and stitched output keep
    /// growing, linearly), and
    /// stay within a request a 16 GB machine can run.
    #[test]
    fn envelopes_are_monotonic_and_bounded_by_one_chunk() {
        const GIB: u64 = 1024 * 1024 * 1024;
        for variant in ENVELOPE_VARIANTS {
            let chunk = max_chunk_secs(variant).expect("chunk");
            let mut previous = AsrRequestEnvelope::default();
            for secs in [0.5, 5.0, 15.0, chunk * 0.5, chunk] {
                let current = envelope(variant, secs);
                assert!(
                    current.host_bytes >= previous.host_bytes
                        && current.accelerator_bytes >= previous.accelerator_bytes,
                    "{variant}: {secs} s shrank: {previous:?} -> {current:?}"
                );
                previous = current;
            }
            let at_chunk = envelope(variant, chunk);
            let at_hour = envelope(variant, 3_600.0);
            if variant != ModelVariant::ParakeetTdt06BV3 {
                assert_eq!(at_hour, at_chunk, "{variant}");
            }
            assert!(
                at_chunk.total_bytes().unwrap() < 2 * GIB,
                "{variant}: {at_chunk:?}"
            );
            assert!(at_chunk.accelerator_bytes > 0 && at_chunk.host_bytes > 0);
            assert_eq!(
                deferred_request_envelope(variant, BackendKind::Metal, 2)
                    .unwrap()
                    .unwrap(),
                at_chunk.scaled(2).unwrap()
            );
        }
        assert_eq!(
            request_envelope(ModelVariant::Kokoro82M, 10.0, BackendKind::Cpu).unwrap(),
            None
        );
        assert_eq!(
            envelope(ModelVariant::WhisperLargeV3Turbo, f32::NAN),
            envelope(ModelVariant::WhisperLargeV3Turbo, 0.0)
        );

        // The forced aligner (ADM-5): one window, at its most words, grows
        // with the window and stops at the 180 s limit, within 2 GiB on Metal
        // (pool rounding included). It is reserved per window stage, never
        // held at load.
        for variant in ALIGNER_VARIANTS {
            let window = max_chunk_secs(variant).expect("aligner window");
            assert_eq!(window, 180.0);
            let mut previous = AsrRequestEnvelope::default();
            for secs in [0.5, 5.0, 15.0, 30.0, 90.0, window] {
                let current = envelope(variant, secs);
                assert!(
                    current.host_bytes > previous.host_bytes
                        && current.accelerator_bytes > previous.accelerator_bytes,
                    "{variant}: {secs} s did not grow: {previous:?} -> {current:?}"
                );
                previous = current;
            }
            let at_window = envelope(variant, window);
            assert_eq!(envelope(variant, 3_600.0), at_window, "{variant}");
            assert!(
                at_window.total_bytes().unwrap() < 2 * GIB,
                "{variant}: {at_window:?}"
            );
            assert_eq!(
                deferred_request_envelope(variant, BackendKind::Metal, 2).unwrap(),
                None
            );
        }
    }

    const ALIGNER_VARIANTS: [ModelVariant; 1] = [ModelVariant::Qwen3ForcedAligner06B];

    /// A window's envelope follows its words and seconds; the 180 s window
    /// at its word bound prices the slice-bounded convolution stem, the
    /// query-blocked prefill and only the timestamp logits rows.
    #[test]
    fn forced_alignment_envelope_follows_words_and_seconds() {
        const MIB: u64 = 1024 * 1024;
        let variant = ModelVariant::Qwen3ForcedAligner06B;
        let window = |secs: f32, words: usize| {
            forced_alignment_envelope(variant, secs, words, BackendKind::Cpu)
                .unwrap()
                .expect("aligner envelope")
        };
        assert!(window(30.0, 80).accelerator_bytes > window(30.0, 20).accelerator_bytes);
        assert!(window(60.0, 80).accelerator_bytes > window(30.0, 80).accelerator_bytes);
        assert!(window(60.0, 80).host_bytes > window(30.0, 80).host_bytes);
        assert_eq!(window(f32::NAN, 10), window(0.0, 10));
        assert_eq!(
            forced_alignment_envelope(ModelVariant::Qwen3Asr06BGguf, 30.0, 80, BackendKind::Cpu)
                .unwrap(),
            None
        );
        for secs in [30.0f32, 60.0, 120.0, 180.0] {
            let words = qwen3_aligner_max_words(f64::from(secs));
            let bound = window(secs, words);
            let typical = window(secs, (secs * 2.7).ceil() as usize);
            let metal = forced_alignment_envelope(variant, secs, words, BackendKind::Metal)
                .unwrap()
                .unwrap();
            assert_eq!(metal.accelerator_bytes, 2 * bound.accelerator_bytes);
            assert_eq!(metal.host_bytes, bound.host_bytes);
            eprintln!(
                "aligner envelope {secs} s: CPU {} MiB at {words} words, {} MiB at 2.7 words/s; \
                 Metal {} MiB at {words} words",
                bound.total_bytes().unwrap() / MIB,
                typical.total_bytes().unwrap() / MIB,
                metal.total_bytes().unwrap() / MIB
            );
        }
        // 180 s at the 10 words/s bound: an 8,642-token prompt.
        let bound = window(180.0, 1_800);
        let geometry = envelope_geometry(variant).unwrap();
        let prefill = blocked_prefill_bytes(geometry.decoder, 8_642, 256).unwrap();
        let stem = geometry.conv_stem.unwrap().bytes(180).unwrap();
        let logits = 2 * 1_800 * 5_000 * 4;
        assert!(stem > 300 * MIB, "{stem}");
        assert_eq!(bound.accelerator_bytes, prefill.max(stem) + logits);
    }

    /// Nemotron prices one stem slice beside its encoder layer, doubled on
    /// Metal for pool rounding: a 30 s request measured 0.17 GB of device
    /// growth (0.50 GB before the stem was sliced).
    #[test]
    fn nemotron_envelope_prices_one_stem_slice_beside_the_encoder() {
        let variant = ModelVariant::Nemotron35AsrStreaming06B;
        let cpu = request_envelope(variant, 30.0, BackendKind::Cpu)
            .unwrap()
            .unwrap();
        let metal = envelope(variant, 30.0);
        let geometry = envelope_geometry(variant).unwrap();
        let encoder = layer_bytes(geometry.encoder, 375, 375).unwrap();
        // One slice of 120 frames and its 2-cell carry: 976 feature frames.
        let stem = 3 * 256 * 489 * 65 * 4;
        assert_eq!(nemotron_stem_bytes(3_000).unwrap(), stem);
        assert_eq!(nemotron_stem_bytes(10_000).unwrap(), stem);
        assert_eq!(cpu.accelerator_bytes, encoder + 13_088 * 4 + stem);
        assert_eq!(metal.accelerator_bytes, 2 * cpu.accelerator_bytes);
        assert!(metal.accelerator_bytes > 170_000_000, "{metal:?}");
        assert_eq!(metal.host_bytes, cpu.host_bytes);
    }

    /// A Granite Speech encoder layer prices its Shaw relative-position
    /// copies beside the content scores: about 105 MB over a 30 s chunk,
    /// which is the encoder's peak on every backend.
    #[test]
    fn granite_envelope_prices_the_relative_position_copies() {
        let rel_pos = 3 * 200 * 200 * 128 * 4 + 2 * 1_600 * 8 * 128 * 4 + 3 * 8 * 1_600 * 200 * 4;
        assert_eq!(rel_pos, 105_267_200);
        for variant in [
            ModelVariant::GraniteSpeech412B,
            ModelVariant::GraniteSpeech412BPlus,
            ModelVariant::GraniteSpeech502B,
            ModelVariant::GraniteSpeech502BGguf,
        ] {
            let geometry = envelope_geometry(variant).unwrap();
            assert_eq!(
                geometry.encoder_rel_pos,
                Some(ShawRelPosGeometry { head_dim: 128 })
            );
            let rel_bytes = shaw_rel_pos_bytes(
                geometry.encoder,
                geometry.encoder_rel_pos.unwrap(),
                1_500,
                200,
            )
            .unwrap();
            assert_eq!(rel_bytes, rel_pos);
            // One block's padded length counts whole blocks.
            let one_frame = shaw_rel_pos_bytes(
                geometry.encoder,
                ShawRelPosGeometry { head_dim: 128 },
                1,
                200,
            )
            .unwrap();
            assert_eq!(
                one_frame,
                3 * 200 * 200 * 128 * 4 + 2 * 200 * 8 * 128 * 4 + 3 * 8 * 200 * 200 * 4
            );
            for backend in [BackendKind::Cpu, BackendKind::Metal, BackendKind::Cuda] {
                let priced = request_envelope(variant, 30.0, backend).unwrap().unwrap();
                let without = geometry_envelope(
                    AsrEnvelopeGeometry {
                        encoder_rel_pos: None,
                        ..geometry
                    },
                    30.0,
                    None,
                    backend,
                )
                .unwrap();
                assert_eq!(
                    priced.accelerator_bytes,
                    without.accelerator_bytes + rel_pos,
                    "{variant:?} {backend:?}"
                );
                assert_eq!(priced.host_bytes, without.host_bytes);
            }
            // With the fused kernel, neither the score planes nor the copies.
            let fused = encoder_layer_bytes(geometry, 1_500, 200, true).unwrap();
            let scores = 2 * 8 * 1_500 * 200 * 4;
            assert_eq!(
                fused + scores + rel_pos,
                encoder_layer_bytes(geometry, 1_500, 200, false).unwrap()
            );
        }
        for variant in ENVELOPE_VARIANTS {
            let granite = matches!(
                variant.family(),
                ModelFamily::GraniteSpeechAsr | ModelFamily::GraniteSpeech5Asr
            );
            if let Some(geometry) = envelope_geometry(variant) {
                assert_eq!(geometry.encoder_rel_pos.is_some(), granite, "{variant:?}");
            }
        }
    }

    /// One chunk per sequence: a default request's prompt and decode budget.
    #[test]
    fn minimum_sequence_tokens_hold_one_chunk() {
        let floor = |variant| minimum_sequence_tokens(variant).unwrap();
        assert_eq!(floor(ModelVariant::Qwen3Asr06BGguf), 1_307);
        assert_eq!(floor(ModelVariant::VibeVoiceAsr), 1_938);
        assert_eq!(floor(ModelVariant::WhisperLargeV3Turbo), 448);
        // A 30 s LFM prompt is about 391 tokens; the floor adds its 1,024
        // single-pass decode budget.
        assert_eq!(floor(ModelVariant::Lfm25Audio15BGguf), 128 + 375 + 1_024);
        assert!(floor(ModelVariant::GraniteSpeech412BPlus) > 128 + 316);
        // 5.0's 30 s budget is 300 tokens, against 4.1's 200.
        assert_eq!(
            floor(ModelVariant::GraniteSpeech502B),
            floor(ModelVariant::GraniteSpeech412B) + 100
        );
        assert!(floor(ModelVariant::VoxtralMini4BRealtime2602) > 2 * 395);
        assert_eq!(
            minimum_sequence_tokens(ModelVariant::ParakeetTdt06BV3),
            None
        );
        assert_eq!(
            minimum_sequence_tokens(ModelVariant::Nemotron35AsrStreaming06B),
            None
        );
    }

    /// Every variant of the families certified wider on CUDA has a decode
    /// row estimate; no other speech variant does. A Qwen3-ASR row is
    /// dominated by its one-chunk KV (1,307 tokens at 112 KiB), so 32 rows
    /// take about 4.6 GiB; a transducer row is its workspace and one pass's
    /// encoder output. A Whisper row is its F16 self-attention window (448
    /// tokens), its cross-attention pool slot (1,504) and its prepared
    /// memory (1,500) at 20 KiB a token over 4 layers, about 68 MiB, so 32
    /// rows take about 2.1 GiB.
    #[test]
    fn cuda_decode_rows_price_their_state_input_and_workspace() {
        const MIB: u64 = 1024 * 1024;
        let row = |variant| cuda_decode_row_bytes(variant).unwrap();
        for variant in crate::model::ModelVariant::all().iter().copied() {
            let wide = crate::catalog::certified_decode_width(variant.family(), BackendKind::Cuda)
                > crate::catalog::CUDA_DEFAULT_WIDTH
                && matches!(
                    variant.family(),
                    ModelFamily::Qwen3Asr
                        | ModelFamily::VibeVoiceAsr
                        | ModelFamily::ParakeetAsr
                        | ModelFamily::NemotronAsr
                        | ModelFamily::WhisperAsr
                        | ModelFamily::CohereTranscribe2Asr
                        | ModelFamily::Voxtral
                        | ModelFamily::GraniteSpeechAsr
                        | ModelFamily::GraniteSpeech5Asr
                        | ModelFamily::RumbleAsr
                        | ModelFamily::SovTranscribeAsr
                );
            assert_eq!(row(variant).is_some(), wide, "{variant}");
        }
        // SOV-Transcribe-1: a 1,024-token window of 220 KiB BF16 KV and two
        // F32 logit rows over 262,144 tokens, about 222 MiB, so 32 rows take
        // about 7 GiB beside 48 GiB of weights.
        let sov = crate::model::ModelVariant::all()
            .iter()
            .copied()
            .find(|variant| variant.family() == ModelFamily::SovTranscribeAsr)
            .expect("SOV in the catalog");
        assert_eq!(row(sov).unwrap(), 1_024 * 225_280 + 262_144 * 4 * 2);
        assert_eq!(row(sov).unwrap() / MIB, 222);
        let qwen_17b = row(ModelVariant::Qwen3Asr17BGguf).unwrap();
        assert_eq!(
            qwen_17b,
            1_307 * (2 * 28 * 1024 * 2 + 2048 * 2) + 151_936 * 4
        );
        assert_eq!(qwen_17b / MIB, 148);
        assert_eq!(row(ModelVariant::Qwen3Asr06BGguf).unwrap() / MIB, 146);
        // VibeVoice: 1,938 tokens of 56 KiB KV and 7 KiB of embeddings.
        assert_eq!(row(ModelVariant::VibeVoiceAsr).unwrap() / MIB, 135);
        assert_eq!(row(ModelVariant::ParakeetTdt06BV3).unwrap() / MIB, 21);
        assert_eq!(
            row(ModelVariant::Nemotron35AsrStreaming06B).unwrap() / MIB,
            17
        );
        // Cohere Transcribe 2: 512 positions of F32 self K/V, 448 + 438
        // frames of BF16 cross K/V per layer, the two timing streams and
        // the logits.
        let cohere = row(ModelVariant::CohereTranscribe2).unwrap();
        assert_eq!(
            cohere,
            512 * 2 * 8 * 512 * 4
                + (448 + 438) * 2 * 8 * 1_024 * 2
                + 2 * 438 * 1_280 * 4
                + 16_384 * 4
        );
        assert_eq!(cohere / MIB, 48);
        assert_eq!(row(ModelVariant::CohereTranscribe2Nano).unwrap() / MIB, 24);
        let whisper = row(ModelVariant::WhisperLargeV3Turbo).unwrap();
        assert_eq!(
            whisper,
            (448 + 1_504 + 1_500) * (2 * 4 * 1_280 * 2) + 51_866 * 4
        );
        assert_eq!(whisper / MIB, 67);
        const GIB: u64 = 1024 * MIB;
        // H100 80 GB and L4 24 GB take the full 32 rows after the ~1.6 GB
        // of weights; it takes a device with under ~4.5 GiB of headroom to
        // narrow the decode.
        assert_eq!(
            crate::catalog::fit_asr_decode_width(32, 8, whisper, 75 * GIB),
            32
        );
        assert_eq!(
            crate::catalog::fit_asr_decode_width(32, 8, whisper, 20 * GIB),
            32
        );
        assert_eq!(
            crate::catalog::fit_asr_decode_width(32, 8, whisper, 3 * GIB),
            16
        );
        assert_eq!(crate::catalog::fit_asr_decode_width(32, 8, whisper, GIB), 8);
        // A Voxtral row holds BF16 K and V of its 26 layers and its BF16
        // prepared audio embedding (3,072 wide) over one 30 s chunk's 918
        // tokens, and an F32 logits row: about 99 MiB, so 32 rows take about
        // 3.1 GiB. Beside ~8.9 GB of BF16 weights an H100 80 GB (about 70
        // GiB of headroom) and an L4 24 GB (about 13 GiB) both take 32 rows;
        // under ~6.2 GiB of headroom the decode narrows.
        let voxtral = row(ModelVariant::VoxtralMini4BRealtime2602).unwrap();
        assert_eq!(voxtral, 918 * (2 * 26 * 1024 * 2 + 3072 * 2) + 131_072 * 4);
        assert_eq!(voxtral / MIB, 99);
        assert_eq!(
            crate::catalog::fit_asr_decode_width(32, 8, voxtral, 70 * GIB),
            32
        );
        assert_eq!(
            crate::catalog::fit_asr_decode_width(32, 8, voxtral, 13 * GIB),
            32
        );
        assert_eq!(
            crate::catalog::fit_asr_decode_width(32, 8, voxtral, 6 * GIB),
            16
        );
        assert_eq!(
            crate::catalog::fit_asr_decode_width(32, 8, voxtral, 3 * GIB),
            8
        );
        // A Granite Speech 4.1 row holds BF16 K and V of its 40 layers and
        // its BF16 prepared prompt embedding (2,048 wide) over one 30 s
        // chunk's 644 tokens (the 128-token prompt reserve, 316 audio
        // tokens and the 200-token budget), and an F32 logits row over the
        // 100k vocabulary: about 53 MiB, so 32 rows take about 1.7 GiB.
        // Beside ~5.3 GB of BF16 weights an H100 and an L4 both take 32
        // rows; under ~3.4 GiB of headroom the decode narrows.
        for variant in [
            ModelVariant::GraniteSpeech412B,
            ModelVariant::GraniteSpeech412BPlus,
        ] {
            let granite = row(variant).unwrap();
            assert_eq!(
                granite,
                644 * (2 * 40 * 512 * 2 + 2048 * 2) + 100_353 * 4,
                "{variant}"
            );
            assert_eq!(granite / MIB, 53);
            assert_eq!(
                crate::catalog::fit_asr_decode_width(32, 8, granite, 70 * GIB),
                32
            );
            assert_eq!(
                crate::catalog::fit_asr_decode_width(32, 8, granite, 13 * GIB),
                32
            );
            assert_eq!(
                crate::catalog::fit_asr_decode_width(32, 8, granite, 3 * GIB),
                16
            );
            assert_eq!(crate::catalog::fit_asr_decode_width(32, 8, granite, GIB), 8);
        }
        // A Granite Speech 5.0 row holds the same 40 layers' BF16 K and V
        // and BF16 prompt embedding over one 30 s chunk's 744 tokens (the
        // 128-token prompt reserve, 316 audio tokens and its 300-token
        // automatic budget) and an F32 logits row: about 61 MiB, so 32 rows
        // take about 1.9 GiB, against the 1.25 GiB 16k lease one request
        // held on the atomic route.
        for variant in [
            ModelVariant::GraniteSpeech502B,
            ModelVariant::GraniteSpeech502BGguf,
        ] {
            let granite = row(variant).unwrap();
            assert_eq!(
                granite,
                744 * (2 * 40 * 512 * 2 + 2048 * 2) + 100_353 * 4,
                "{variant}"
            );
            assert_eq!(granite / MIB, 61);
            for (headroom, width) in [(70 * GIB, 32), (13 * GIB, 32), (3 * GIB, 16), (GIB, 8)] {
                assert_eq!(
                    crate::catalog::fit_asr_decode_width(32, 8, granite, headroom),
                    width,
                    "{variant} {headroom}"
                );
            }
        }
    }

    /// A Rumble row holds 14 layers' BF16 K and V and a BF16 prompt
    /// embedding over its 1,051-token minimum sequence (the 128-token prompt
    /// reserve, one window's audio tokens and its 512-token budget) and an
    /// F32 logits row: about 59 MiB, so 32 rows take about 1.9 GiB and 64
    /// rows about 3.7 GiB.
    #[test]
    fn a_rumble_cuda_decode_row_is_priced_for_the_width_fit() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let rumble = cuda_decode_row_bytes(ModelVariant::Rumble2Flash)
            .unwrap()
            .unwrap();
        assert_eq!(rumble, 1_051 * (2 * 14 * 1024 * 2 + 1024 * 2) + 99_630 * 4);
        assert_eq!(rumble / MIB, 59);
        // Its ceiling on CUDA is 64 rows (about 3.7 GiB of decode rows).
        let ceiling =
            crate::catalog::certified_decode_width(ModelFamily::RumbleAsr, BackendKind::Cuda);
        assert_eq!(ceiling, crate::catalog::CUDA_ASR_MAX_WIDTH);
        for (headroom, width) in [
            (70 * GIB, 64),
            (13 * GIB, 64),
            (6 * GIB, 32),
            (3 * GIB, 16),
            (GIB, 8),
        ] {
            assert_eq!(
                crate::catalog::fit_asr_decode_width(ceiling, 8, rumble, headroom),
                width,
                "{headroom}"
            );
        }
    }

    /// The pinned decoder KV widths match the checkpoints' K projections.
    #[test]
    fn decoder_kv_geometry_matches_the_checkpoint_census() {
        fn k_projection(fixture: &str, name: &str) -> (u64, u64) {
            let value: serde_json::Value = serde_json::from_str(fixture).unwrap();
            let entries = value["files"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|file| file["tensors"].as_array().unwrap())
                .filter(|tensor| tensor[0] == name)
                .collect::<Vec<_>>();
            assert!(!entries.is_empty(), "{name} missing");
            let layers = entries
                .iter()
                .map(|tensor| tensor[4].as_u64().unwrap())
                .sum();
            (layers, entries[0][2][0].as_u64().unwrap())
        }
        for (variant, fixture, name) in [
            (
                ModelVariant::Qwen3Asr06BGguf,
                include_str!("../../../tests/fixtures/asr_residency/qwen3_asr_0_6b_q8_0.json"),
                "thinker.model.layers.{i}.self_attn.k_proj.weight",
            ),
            (
                ModelVariant::Qwen3Asr17BGguf,
                include_str!("../../../tests/fixtures/asr_residency/qwen3_asr_1_7b_q8_0.json"),
                "thinker.model.layers.{i}.self_attn.k_proj.weight",
            ),
            (
                ModelVariant::VibeVoiceAsr,
                include_str!("../../../tests/fixtures/asr_residency/vibevoice_asr.json"),
                "model.language_model.layers.{i}.self_attn.k_proj.weight",
            ),
            (
                ModelVariant::VoxtralMini4BRealtime2602,
                include_str!(
                    "../../../tests/fixtures/asr_residency/voxtral_mini_4b_realtime_2602.json"
                ),
                "layers.{i}.attention.wk.weight",
            ),
            (
                ModelVariant::GraniteSpeech412BPlus,
                include_str!(
                    "../../../tests/fixtures/asr_residency/granite_speech_4_1_2b_plus.json"
                ),
                "language_model.model.layers.{i}.self_attn.k_proj.weight",
            ),
            (
                ModelVariant::GraniteSpeech502B,
                include_str!("../../../tests/fixtures/asr_residency/granite_speech_5_0_2b.json"),
                "language_model.model.layers.{i}.self_attn.k_proj.weight",
            ),
            (
                ModelVariant::GraniteSpeech502BGguf,
                include_str!(
                    "../../../tests/fixtures/asr_residency/granite_speech_5_0_2b_gguf_q8_0.json"
                ),
                "blk.{i}.attn_k.weight",
            ),
            (
                ModelVariant::Rumble2Flash,
                include_str!("../../../tests/fixtures/asr_residency/rumble_2_flash.json"),
                "model.language_model.layers.{i}.self_attn.k_proj.weight",
            ),
        ] {
            let geometry = decoder_kv_geometry(variant).unwrap();
            assert_eq!(
                k_projection(fixture, name),
                (geometry.layers, geometry.kv_width),
                "{variant}"
            );
        }
    }

    /// The pinned dimensions match the published checkpoints' tensor shapes.
    #[test]
    fn pinned_geometry_matches_the_checkpoint_census() {
        fn shape(fixture: &str, name: &str) -> Vec<u64> {
            let value: serde_json::Value = serde_json::from_str(fixture).unwrap();
            value["files"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|file| file["tensors"].as_array().unwrap())
                .find(|tensor| tensor[0] == name)
                .unwrap_or_else(|| panic!("{name} missing"))[2]
                .as_array()
                .unwrap()
                .iter()
                .map(|dim| dim.as_u64().unwrap())
                .collect()
        }
        macro_rules! fixture {
            ($file:literal) => {
                include_str!(concat!("../../../tests/fixtures/asr_residency/", $file))
            };
        }
        let whisper = envelope_geometry(ModelVariant::WhisperLargeV3Turbo).unwrap();
        let fixture = fixture!("whisper_large_v3_turbo.json");
        assert_eq!(
            shape(fixture, "model.decoder.embed_tokens.weight"),
            [whisper.vocab, whisper.decoder.hidden]
        );
        assert_eq!(
            shape(fixture, "model.encoder.embed_positions.weight"),
            [
                (whisper.encoder_positions_per_sec * whisper.max_chunk_secs) as u64,
                whisper.encoder.hidden
            ]
        );
        for (variant, fixture) in [
            (
                ModelVariant::Qwen3Asr06BGguf,
                fixture!("qwen3_asr_0_6b_q8_0.json"),
            ),
            (
                ModelVariant::Qwen3Asr17BGguf,
                fixture!("qwen3_asr_1_7b_q8_0.json"),
            ),
        ] {
            let geometry = envelope_geometry(variant).unwrap();
            assert_eq!(
                shape(fixture, "thinker.model.embed_tokens.weight"),
                [geometry.vocab, geometry.decoder.hidden]
            );
            assert_eq!(
                shape(fixture, "thinker.model.layers.{i}.mlp.gate_proj.weight"),
                [geometry.decoder.ff, geometry.decoder.hidden]
            );
            assert_eq!(
                shape(fixture, "thinker.audio_tower.layers.{i}.fc1.weight"),
                [geometry.encoder.ff, geometry.encoder.hidden]
            );
        }
        let nemotron = envelope_geometry(ModelVariant::Nemotron35AsrStreaming06B).unwrap();
        assert_eq!(
            shape(
                fixture!("nemotron_3_5_asr_streaming_0_6b.json"),
                "joint.joint_net.2.weight"
            ),
            [nemotron.vocab, nemotron.decoder.hidden]
        );
        let granite = envelope_geometry(ModelVariant::GraniteSpeech412BPlus).unwrap();
        assert_eq!(
            shape(
                fixture!("granite_speech_4_1_2b_plus.json"),
                "language_model.model.embed_tokens.weight"
            ),
            [granite.vocab, granite.decoder.hidden]
        );
        let granite_5 = envelope_geometry(ModelVariant::GraniteSpeech502B).unwrap();
        assert_eq!(
            shape(
                fixture!("granite_speech_5_0_2b.json"),
                "language_model.model.embed_tokens.weight"
            ),
            [granite_5.vocab, granite_5.decoder.hidden]
        );
        let vibevoice = envelope_geometry(ModelVariant::VibeVoiceAsr).unwrap();
        assert_eq!(
            shape(fixture!("vibevoice_asr.json"), "lm_head.weight"),
            [vibevoice.vocab, vibevoice.decoder.hidden]
        );
        let voxtral = envelope_geometry(ModelVariant::VoxtralMini4BRealtime2602).unwrap();
        assert_eq!(
            shape(
                fixture!("voxtral_mini_4b_realtime_2602.json"),
                "mm_streams_embeddings.embedding_module.tok_embeddings.weight"
            ),
            [voxtral.vocab, voxtral.decoder.hidden]
        );
        let lfm = envelope_geometry(ModelVariant::Lfm25Audio15BGguf).unwrap();
        assert_eq!(
            shape(fixture!("lfm2_5_audio_1_5b_q4_0.json"), "token_embd.weight"),
            [lfm.vocab, lfm.decoder.hidden]
        );
        let aligner = envelope_geometry(ModelVariant::Qwen3ForcedAligner06B).unwrap();
        let fixture = fixture!("qwen3_forced_aligner_0_6b.json");
        assert_eq!(
            shape(fixture, "thinker.lm_head.weight"),
            [aligner.vocab, aligner.decoder.hidden]
        );
        assert_eq!(
            shape(fixture, "thinker.model.layers.{i}.mlp.gate_proj.weight"),
            [aligner.decoder.ff, aligner.decoder.hidden]
        );
        assert_eq!(
            shape(fixture, "thinker.audio_tower.layers.{i}.fc1.weight"),
            [aligner.encoder.ff, aligner.encoder.hidden]
        );
        let stem = aligner.conv_stem.unwrap();
        assert_eq!(
            shape(fixture, "thinker.audio_tower.conv_out.weight"),
            [aligner.encoder.hidden, stem.channels * stem.output_rows]
        );
    }
}
