//! Cohere Transcribe 2 as retained rows: a piece of at most 35 s is encoded
//! in a batch with other requests' pieces, its cross-attention memory is
//! installed once in a static-attention slot, and it then decodes a token a
//! step beside whichever rows are decoding, each row computing what it
//! computes alone.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use candle_core::{DType, Tensor};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::backends::kv::KvWriteBatchCompletion;
use crate::backends::state::StaticAttentionLayerValue;
use crate::backends::{backend_kind_for_device, BackendKind};
use crate::engine::{
    RetainedStaticAttentionRuntimeV2, RetainedStaticAttentionSequenceId, WorkCost,
};
use crate::error::{Error, Result};
use crate::kernels::greedy::greedy;
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PhysicalPagedKvCheckpoint};
use crate::models::shared::memory::accounting::{
    deep_copy_tensor_storage, TensorStorageAccounting,
};
use crate::tokenizer::IncrementalDecoder;

use super::config::cohere_transcribe2_encoder_frames;
use super::frontend::{CohereTranscribe2Features, COHERE_TRANSCRIBE2_SAMPLE_RATE};
use super::model::{
    timestamp_words_json, CohereTranscribe2AsrModel, CohereTranscribe2GenerationOptions,
    CohereTranscribe2RequestOptions,
};
use super::prompt::{CohereTranscribe2Prompt, COHERE_TRANSCRIBE2_PROMPT_TOKENS};

static NEXT_DECODE_STATE_ID: AtomicU64 = AtomicU64::new(1);

/// The retained graph's batched prefill stage, declared where the engine
/// serves more than one row: one prefill dispatch admits several rows, each
/// prefilling its six prompt tokens exactly as it does alone.
pub(crate) const COHERE_TRANSCRIBE2_STATIC_PREFILL_STAGE: &str =
    "asr.prefill.cohere_transcribe2.tensor_static";

fn overflow(what: &str) -> Error {
    Error::Overloaded(format!("Cohere Transcribe 2 {what} overflow"))
}

fn product(factors: &[usize], what: &str) -> Result<u64> {
    factors.iter().try_fold(1_u64, |total, factor| {
        u64::try_from(*factor)
            .ok()
            .and_then(|factor| total.checked_mul(factor))
            .ok_or_else(|| overflow(what))
    })
}

fn source_identity(audio: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"izwi-cohere-transcribe2-cross-attention-v1");
    hasher.update((audio.len() as u64).to_le_bytes());
    for sample in audio {
        hasher.update(sample.to_bits().to_le_bytes());
    }
    let mut identity: [u8; 32] = hasher.finalize().into();
    if identity.iter().all(|byte| *byte == 0) {
        identity[0] = 1;
    }
    identity
}

/// One request's encoder input, computed on a host worker.
pub(crate) struct CohereTranscribe2HostFeatures {
    features: Arc<CohereTranscribe2Features>,
    source_identity: [u8; 32],
    input_samples: usize,
    word_timestamps: bool,
}

impl CohereTranscribe2HostFeatures {
    /// Host bytes the features hold.
    pub(crate) fn host_bytes(&self) -> Result<u64> {
        product(
            &[self.features.mel.len(), std::mem::size_of::<f32>()],
            "host feature bytes",
        )
    }
}

/// What one row's preparation costs and keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CohereTranscribe2WindowGeometry {
    pub(crate) input_samples: usize,
    pub(crate) mel_frames: usize,
    pub(crate) materialized_mel_elements: u64,
    /// The row's encoder frames: its cross-attention memory length.
    pub(crate) cross_memory_tokens: usize,
    pub(crate) useful_tensor_elements: u64,
    /// Device bytes the prepared window keeps until the row ends.
    pub(crate) retained_artifact_bytes: u64,
    pub(crate) word_timestamps: bool,
}

impl CohereTranscribe2WindowGeometry {
    /// The encoder-batch bucket the row joins: its mel frames' power of
    /// two, and whether its words are timed. Rows of one batch pad to its
    /// longest row and a pass taps the timing streams for every row when
    /// any row is timed. A batch takes rows of one bucket only, so no row
    /// is padded to twice its length or carries taps it did not ask for: a
    /// short clip does not pay for a full window, and a batch's padding
    /// stays under its useful work, which the preparation stage's padding
    /// budget requires of every batch (a batch over it fails all its rows).
    pub(crate) fn batch_bucket(&self) -> usize {
        let octave = (usize::BITS - self.mel_frames.leading_zeros()) as usize;
        2 * octave + usize::from(self.word_timestamps)
    }

    /// The most mel frames a row queued with this one has.
    pub(crate) fn bucket_max_mel_frames(&self) -> usize {
        Self::bucket_bounds(self.batch_bucket()).0
    }

    /// The most mel frames a row of `bucket` has, and whether its words
    /// are timed.
    fn bucket_bounds(bucket: usize) -> (usize, bool) {
        let octave = u32::try_from(bucket / 2).unwrap_or(u32::MAX);
        let frames = 1_usize
            .checked_shl(octave)
            .map_or(usize::MAX, |next| next - 1);
        (frames, bucket % 2 == 1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CohereTranscribe2WindowBatchGeometry {
    pub(crate) rows: usize,
    pub(crate) total_useful_tensor_elements: u64,
    pub(crate) materialized_tensor_elements_per_row: u64,
    pub(crate) workspace_bytes: u64,
}

/// What a load seals about its encoder preparation and decode stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CohereTranscribe2AudioPreparationStageSeal {
    pub(crate) backend: BackendKind,
    pub(crate) dtype: String,
    pub(crate) max_batch_size: usize,
    pub(crate) max_workspace_bytes: u64,
    /// One continuous decode row's workspace.
    pub(crate) decode_workspace_per_row_bytes: u64,
}

/// What word timing reads when the row ends: the row's features and its
/// two tapped encoder streams, `[frames, width]` each.
struct WindowTiming {
    features: Arc<CohereTranscribe2Features>,
    ctc_stream: Tensor,
    boundary_stream: Tensor,
}

/// One encoded piece, ready to decode: its cross-attention memory and, for
/// a request that times words, what the timestamp heads read.
#[derive(Clone)]
pub(crate) struct CohereTranscribe2PreparedWindow {
    preparation_id: u64,
    source_identity: [u8; 32],
    input_samples: usize,
    memory_tokens: usize,
    layers: Vec<StaticAttentionLayerValue>,
    timing: Option<Arc<WindowTiming>>,
}

impl CohereTranscribe2PreparedWindow {
    pub(crate) fn device_location(&self) -> Option<candle_core::DeviceLocation> {
        self.layers
            .first()
            .map(|layer| layer.keys.device().location())
    }

    pub(crate) const fn cross_memory_tokens(&self) -> usize {
        self.memory_tokens
    }

    pub(crate) const fn input_samples(&self) -> usize {
        self.input_samples
    }

    pub(crate) fn times_words(&self) -> bool {
        self.timing.is_some()
    }

    pub(crate) fn resident_tensor_bytes(&self) -> Result<u64> {
        let mut accounting = TensorStorageAccounting::default();
        let tensors = self
            .layers
            .iter()
            .flat_map(|layer| [&layer.keys, &layer.values])
            .chain(
                self.timing
                    .iter()
                    .flat_map(|timing| [&timing.ctc_stream, &timing.boundary_stream]),
            );
        for tensor in tensors {
            accounting
                .add_tensor(tensor)
                .ok_or_else(|| overflow("prepared window accounting"))?;
        }
        Ok(accounting.bytes())
    }
}

/// `IZWI_COHERE_TRANSCRIBE2_DECODE_QUANTUM`: the most decode steps a row
/// runs in one scheduler quantum (1 to 64; 1 unless set). The scheduler
/// grants more than one only while no request waits, but a request that
/// arrives during a quantum waits it out: on an L40S a quantum of 8 served
/// one request at a time 11% faster (262 against 236 audio-s/s, 2.0 Nano)
/// and 8 and 32 in flight 34% and 23% slower (408 and 658 against 621 and
/// 851), so every backend steps one token a quantum.
pub(crate) const COHERE_TRANSCRIBE2_DECODE_QUANTUM_ENV: &str =
    "IZWI_COHERE_TRANSCRIBE2_DECODE_QUANTUM";

/// The decode quantum on `backend`: the switch, or the backend's default.
pub(crate) fn cohere_transcribe2_decode_quantum(backend: crate::backends::BackendKind) -> usize {
    crate::env::value(COHERE_TRANSCRIBE2_DECODE_QUANTUM_ENV)
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|steps| (1..=64).contains(steps))
        .unwrap_or(match backend {
            crate::backends::BackendKind::Cuda
            | crate::backends::BackendKind::Cpu
            | crate::backends::BackendKind::Metal => 1,
        })
}

/// `IZWI_COHERE_TRANSCRIBE2_PREFILL_SERVICE_STEPS`: the most decode-only
/// steps encoded requests wait for their prompt prefill on CUDA
/// (`ExecutionProfile::prefill_service_decode_steps`; 0 keeps the engine's
/// 8). A prefill never shares a transaction with decode rows; one service
/// admits up to the engine rows, so the bound matters less than it does for
/// a scalar prefill. L40S, 112 real-speech clips, bound 8 / 4 / 2 / 1: 2 to
/// 8 s cuts at 64 in flight 70 / 73.7 / 73.1 / 73.7 requests/s, at 32 in
/// flight 66 / 66.7 / 66.1 / 69.6; 3 to 35 s clips at 32 and 64 in flight
/// within noise of each other (468 to 482 and 484 to 508 audio-s/s). CUDA
/// serves waiting prefills after four decode-only steps.
pub(crate) const COHERE_TRANSCRIBE2_PREFILL_SERVICE_STEPS_ENV: &str =
    "IZWI_COHERE_TRANSCRIBE2_PREFILL_SERVICE_STEPS";
const COHERE_TRANSCRIBE2_CUDA_PREFILL_SERVICE_STEPS: usize = 4;

fn cohere_transcribe2_prefill_service_decode_steps(backend: crate::backends::BackendKind) -> usize {
    if backend != crate::backends::BackendKind::Cuda {
        return 0;
    }
    crate::env::value(COHERE_TRANSCRIBE2_PREFILL_SERVICE_STEPS_ENV)
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|steps| *steps <= 64)
        .unwrap_or(COHERE_TRANSCRIBE2_CUDA_PREFILL_SERVICE_STEPS)
}

/// What one decode step did to a row.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CohereTranscribe2DecodeStep {
    /// Text the step added to the transcript.
    pub(crate) delta: String,
    /// The whole transcript, once the row has finished.
    pub(crate) text: String,
    pub(crate) tokens_generated: usize,
    pub(crate) finished: bool,
}

/// The decode bookkeeping a step changes, for checkpoints and rollback.
#[derive(Clone)]
struct DecodeProgress {
    prefill_progress: usize,
    pending_logits: Option<Tensor>,
    /// The language the decoder heard, when the request asked for
    /// detection: a one-element index tensor read once the row reports.
    heard_language: Option<Tensor>,
    generated: Vec<u32>,
    incremental: IncrementalDecoder,
    streamed: String,
    min_margin: f32,
    ended_with_end_token: bool,
    finished: bool,
    managed_completions_drained: bool,
}

/// One retained row: its self-attention pages, its cross-attention slot and
/// where its decode stands.
pub(crate) struct CohereTranscribe2DecodeState {
    state_id: u64,
    next_quantum_nonce: u64,
    active_quantum: Option<u64>,
    self_kv: PhysicalPagedKvCache,
    cross_runtime: Arc<RetainedStaticAttentionRuntimeV2>,
    cross_sequence: Option<RetainedStaticAttentionSequenceId>,
    prompt: CohereTranscribe2Prompt,
    /// Generated tokens the row may hold.
    budget: usize,
    window: CohereTranscribe2PreparedWindow,
    progress: DecodeProgress,
}

pub(crate) struct CohereTranscribe2DecodeCheckpoint {
    state_id: u64,
    quantum_nonce: u64,
    payload: Option<(PhysicalPagedKvCache, DecodeProgress)>,
}

/// Releases a registered cross-attention sequence unless a decode state
/// takes it over.
struct CrossSequenceOwner {
    runtime: Arc<RetainedStaticAttentionRuntimeV2>,
    sequence: Option<RetainedStaticAttentionSequenceId>,
}

impl Drop for CrossSequenceOwner {
    fn drop(&mut self) {
        if let Some(sequence) = self.sequence.take() {
            if let Err(error) = self.runtime.release_sequence(sequence) {
                tracing::warn!(%error, "Cohere Transcribe 2 cross-attention release did not reset its slot");
            }
        }
    }
}

impl Drop for CohereTranscribe2DecodeState {
    fn drop(&mut self) {
        if let Some(sequence) = self.cross_sequence.take() {
            if let Err(error) = self.cross_runtime.release_sequence(sequence) {
                tracing::warn!(%error, "Cohere Transcribe 2 cross-attention release did not reset its slot");
            }
        }
    }
}

impl CohereTranscribe2DecodeState {
    pub(crate) const fn prefill_progress(&self) -> usize {
        self.progress.prefill_progress
    }

    pub(crate) fn prefill_token_count(&self) -> usize {
        self.prompt.ids.len()
    }

    pub(crate) fn self_context_len(&self) -> usize {
        self.self_kv.context_len()
    }

    pub(crate) fn take_managed_write_completions(&mut self) -> Vec<Arc<KvWriteBatchCompletion>> {
        let completions = self.self_kv.take_completed_writes();
        self.progress.managed_completions_drained = true;
        completions
    }

    pub(crate) fn begin_managed_quantum(
        &mut self,
        cache: PhysicalPagedKvCache,
    ) -> Result<CohereTranscribe2DecodeCheckpoint> {
        if self.active_quantum.is_some() {
            return Err(Error::InferenceError(
                "a Cohere Transcribe 2 managed quantum is already active".into(),
            ));
        }
        if !self.progress.managed_completions_drained {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 managed KV write completions must be drained before the next quantum"
                    .into(),
            ));
        }
        if self.self_kv.arena().id() != cache.arena().id()
            || self.self_kv.arena().config().group != cache.arena().config().group
        {
            return Err(Error::InferenceError(
                "a Cohere Transcribe 2 session cannot switch managed KV authority".into(),
            ));
        }
        if cache.context_len() != self.self_kv.context_len() {
            return Err(Error::InferenceError(format!(
                "managed Cohere Transcribe 2 reservation starts at {}, but decode state is at {}",
                cache.context_len(),
                self.self_kv.context_len()
            )));
        }
        let quantum_nonce = self.next_quantum_nonce;
        self.next_quantum_nonce = quantum_nonce
            .checked_add(1)
            .ok_or_else(|| overflow("managed quantum nonce"))?;
        self.active_quantum = Some(quantum_nonce);
        Ok(CohereTranscribe2DecodeCheckpoint {
            state_id: self.state_id,
            quantum_nonce,
            payload: Some((
                std::mem::replace(&mut self.self_kv, cache),
                self.progress.clone(),
            )),
        })
    }

    fn take_checkpoint(
        &mut self,
        checkpoint: &mut CohereTranscribe2DecodeCheckpoint,
    ) -> Result<(PhysicalPagedKvCache, DecodeProgress)> {
        if checkpoint.state_id != self.state_id
            || self.active_quantum != Some(checkpoint.quantum_nonce)
        {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 managed checkpoint is foreign, stale, or out of order".into(),
            ));
        }
        let payload = checkpoint.payload.take().ok_or_else(|| {
            Error::InferenceError(
                "Cohere Transcribe 2 managed checkpoint was already consumed".into(),
            )
        })?;
        self.active_quantum = None;
        Ok(payload)
    }

    pub(crate) fn commit_managed_quantum(
        &mut self,
        checkpoint: &mut CohereTranscribe2DecodeCheckpoint,
    ) -> Result<()> {
        self.take_checkpoint(checkpoint).map(drop)
    }

    pub(crate) fn rollback_managed_quantum(
        &mut self,
        checkpoint: &mut CohereTranscribe2DecodeCheckpoint,
    ) -> Result<()> {
        let (self_kv, progress) = self.take_checkpoint(checkpoint)?;
        self.self_kv = self_kv;
        self.progress = progress;
        Ok(())
    }

    fn sequence(&self) -> Result<RetainedStaticAttentionSequenceId> {
        self.cross_sequence.ok_or_else(|| {
            Error::InferenceError("Cohere Transcribe 2 retained cross sequence was released".into())
        })
    }
}

impl CohereTranscribe2AsrModel {
    /// The geometry of a piece of `input_samples` samples at 16 kHz.
    pub(crate) fn window_preparation_geometry(
        &self,
        input_samples: usize,
        sample_rate: u32,
        word_timestamps: bool,
    ) -> Result<CohereTranscribe2WindowGeometry> {
        if input_samples == 0 || sample_rate != COHERE_TRANSCRIBE2_SAMPLE_RATE {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 window preparation takes non-empty {COHERE_TRANSCRIBE2_SAMPLE_RATE} Hz audio, got {input_samples} samples at {sample_rate} Hz"
            )));
        }
        if input_samples > self.frontend().max_chunk_samples() {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 takes at most {} samples per row, got {input_samples}",
                self.frontend().max_chunk_samples()
            )));
        }
        let mel_frames = self.frontend().frames_for(input_samples);
        let frames = cohere_transcribe2_encoder_frames(mel_frames);
        let bins = self.config().encoder_config.num_mel_bins;
        let decoder = &self.config().decoder_config;
        let mel_elements = product(&[mel_frames, bins], "mel geometry")?;
        let cross_elements = product(
            &[decoder.num_hidden_layers, frames, decoder.hidden_size, 2],
            "cross-memory geometry",
        )?;
        let timing_elements = if word_timestamps {
            product(&[2, frames, self.encoder().width()], "timing geometry")?
        } else {
            0
        };
        let retained_artifact_bytes = cross_elements
            .checked_mul(self.decoder().cross_state_dtype().size_in_bytes() as u64)
            .and_then(|bytes| {
                timing_elements
                    .checked_mul(DType::F32.size_in_bytes() as u64)
                    .and_then(|timing| bytes.checked_add(timing))
            })
            .ok_or_else(|| overflow("retained window bytes"))?;
        Ok(CohereTranscribe2WindowGeometry {
            input_samples,
            mel_frames,
            materialized_mel_elements: mel_elements,
            cross_memory_tokens: frames,
            useful_tensor_elements: mel_elements
                .checked_add(cross_elements)
                .and_then(|elements| elements.checked_add(timing_elements))
                .ok_or_else(|| overflow("useful tensor geometry"))?,
            retained_artifact_bytes,
            word_timestamps,
        })
    }

    /// F32 elements one padded encoder pass of `rows` rows of `mel_frames`
    /// holds at its peak: the subsampling stack's widest activations, the
    /// residual stream and its block temporaries, and the attention scores.
    fn encoder_batch_elements(&self, rows: usize, mel_frames: usize) -> Result<u64> {
        let encoder = &self.config().encoder_config;
        let frames = cohere_transcribe2_encoder_frames(mel_frames);
        // The first convolution's output and the next stage's input and
        // output live together: `[rows, channels, mel / 2, bins / 2]`.
        let subsampling = product(
            &[
                3,
                rows,
                encoder.subsampling_conv_channels,
                mel_frames.div_ceil(2),
                encoder.num_mel_bins.div_ceil(2),
            ],
            "subsampling geometry",
        )?;
        // The stream, the widened feed-forward (3x) and convolution (2x)
        // activations and their temporaries.
        let stream = product(&[12, rows, frames, encoder.hidden_size], "stream geometry")?;
        let attention = product(
            &[2, rows, encoder.num_attention_heads, frames, frames],
            "attention geometry",
        )?;
        subsampling
            .checked_add(stream)
            .and_then(|elements| elements.checked_add(attention))
            .ok_or_else(|| overflow("encoder batch geometry"))
    }

    pub(crate) fn window_preparation_batch_geometry(
        &self,
        rows: &[CohereTranscribe2WindowGeometry],
    ) -> Result<CohereTranscribe2WindowBatchGeometry> {
        let longest = rows.iter().map(|row| row.mel_frames).max().ok_or_else(|| {
            Error::InvalidInput("Cohere Transcribe 2 window preparation batch is empty".into())
        })?;
        let total_useful_tensor_elements = rows.iter().try_fold(0_u64, |total, row| {
            total
                .checked_add(row.useful_tensor_elements)
                .ok_or_else(|| overflow("batch useful geometry"))
        })?;
        let padded = self.window_preparation_geometry(
            (longest * self.frontend().hop()).min(self.frontend().max_chunk_samples()),
            COHERE_TRANSCRIBE2_SAMPLE_RATE,
            rows.iter().any(|row| row.word_timestamps),
        )?;
        let host_elements = rows.iter().try_fold(0_u64, |total, row| {
            total
                .checked_add(row.materialized_mel_elements)
                .ok_or_else(|| overflow("host workspace geometry"))
        })?;
        let width = u64::try_from(rows.len()).map_err(|_| overflow("batch width"))?;
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let workspace_bytes = self
            .encoder_batch_elements(rows.len(), longest)?
            .checked_add(
                width
                    .checked_mul(padded.useful_tensor_elements)
                    .ok_or_else(|| overflow("batch artifact geometry"))?,
            )
            .and_then(|elements| elements.checked_add(host_elements))
            .and_then(|elements| elements.checked_mul(f32_bytes))
            .ok_or_else(|| overflow("batch workspace bytes"))?;
        Ok(CohereTranscribe2WindowBatchGeometry {
            rows: rows.len(),
            total_useful_tensor_elements,
            materialized_tensor_elements_per_row: padded.useful_tensor_elements,
            workspace_bytes,
        })
    }

    pub(crate) fn window_preparation_row_cost_for_batch(
        &self,
        row_index: usize,
        rows: &[CohereTranscribe2WindowGeometry],
        batch: &CohereTranscribe2WindowBatchGeometry,
    ) -> Result<WorkCost> {
        let row = rows.get(row_index).ok_or_else(|| {
            Error::InvalidInput("Cohere Transcribe 2 preparation row index is out of range".into())
        })?;
        if rows.len() != batch.rows {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 preparation rows disagree with batch geometry".into(),
            ));
        }
        let width = batch.rows as u64;
        let share = batch.workspace_bytes / width
            + u64::from((row_index as u64) < batch.workspace_bytes % width);
        Ok(WorkCost::new(
            row.mel_frames as u64,
            row.useful_tensor_elements,
            share,
        ))
    }

    pub(crate) const fn window_retained_tensor_bytes(
        &self,
        row: &CohereTranscribe2WindowGeometry,
    ) -> u64 {
        row.retained_artifact_bytes
    }

    /// The workspace of the widest batch of the longest rows, words timed.
    pub(crate) fn window_max_batch_workspace_bytes(&self, width: usize) -> Result<u64> {
        if width == 0 {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 preparation batch width must be non-zero".into(),
            ));
        }
        let row = self.window_preparation_geometry(
            self.frontend().max_chunk_samples(),
            COHERE_TRANSCRIBE2_SAMPLE_RATE,
            true,
        )?;
        self.window_preparation_batch_geometry(&vec![row; width])
            .map(|batch| batch.workspace_bytes)
    }

    /// Bytes one row of a continuous decode step uses beside its retained
    /// state: its stream row with the widened feed-forward and its logits.
    pub(crate) fn continuous_decode_workspace_per_row_bytes(&self) -> Result<u64> {
        let decoder = &self.config().decoder_config;
        product(
            &[
                2 * decoder.hidden_size + 3 * decoder.intermediate_size + decoder.vocab_size,
                std::mem::size_of::<f32>(),
            ],
            "decode workspace",
        )
    }

    /// Seconds of audio `mel_frames` cover, capped at the longest window.
    pub(crate) fn mel_frames_seconds(&self, mel_frames: usize) -> f64 {
        let samples = mel_frames
            .saturating_mul(self.frontend().hop())
            .min(self.frontend().max_chunk_samples());
        samples as f64 / f64::from(COHERE_TRANSCRIBE2_SAMPLE_RATE)
    }

    /// The most rows of `bucket` ([`CohereTranscribe2WindowGeometry::batch_bucket`])
    /// one encoder pass carries: as many of the bucket's longest row as fit
    /// `max_workspace_bytes`, at most `max_rows` and at least one. The
    /// stage prices its workspace for its width of the longest window, so
    /// a bucket of shorter rows takes more of them in the same memory.
    pub(crate) fn encoder_pass_rows_for_bucket(
        &self,
        bucket: usize,
        max_rows: usize,
        max_workspace_bytes: u64,
    ) -> Result<usize> {
        let (frames, word_timestamps) = CohereTranscribe2WindowGeometry::bucket_bounds(bucket);
        let samples = frames
            .saturating_mul(self.frontend().hop())
            .clamp(1, self.frontend().max_chunk_samples());
        let row = self.window_preparation_geometry(
            samples,
            COHERE_TRANSCRIBE2_SAMPLE_RATE,
            word_timestamps,
        )?;
        let mut rows = max_rows.max(1);
        while rows > 1
            && self
                .window_preparation_batch_geometry(&vec![row; rows])?
                .workspace_bytes
                > max_workspace_bytes
        {
            rows -= 1;
        }
        Ok(rows)
    }

    /// The seal of a load whose encoder passes carry up to `pass_rows` rows
    /// in the workspace of `width` rows of the longest window.
    pub(crate) fn window_preparation_stage_seal(
        &self,
        backend: BackendKind,
        width: usize,
        pass_rows: usize,
    ) -> Result<CohereTranscribe2AudioPreparationStageSeal> {
        let loaded = backend_kind_for_device(&self.device().device);
        if backend != loaded {
            return Err(Error::ModelLoadError(format!(
                "Cohere Transcribe 2 preparation backend mismatch: model={loaded:?}, adapter={backend:?}"
            )));
        }
        Ok(CohereTranscribe2AudioPreparationStageSeal {
            backend,
            dtype: self.weight_form().as_str().to_string(),
            max_batch_size: pass_rows.max(width),
            max_workspace_bytes: self.window_max_batch_workspace_bytes(width)?,
            decode_workspace_per_row_bytes: self.continuous_decode_workspace_per_row_bytes()?,
        })
    }

    /// One piece's log-mel features, computed on the host.
    pub(crate) fn prepare_host_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
        word_timestamps: bool,
    ) -> Result<CohereTranscribe2HostFeatures> {
        if audio.is_empty() {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 window preparation received an empty row".into(),
            ));
        }
        if audio.len() > self.frontend().max_chunk_samples() {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 takes at most {} samples per row, got {}",
                self.frontend().max_chunk_samples(),
                audio.len()
            )));
        }
        Ok(CohereTranscribe2HostFeatures {
            features: Arc::new(self.prepare_features(audio, sample_rate)?),
            source_identity: source_identity(audio),
            input_samples: audio.len(),
            word_timestamps,
        })
    }

    /// Encodes `rows` in one padded pass and returns each row's prepared
    /// window. A row's window is what the row gives alone.
    pub(crate) fn prepare_window_batch_from_features(
        &self,
        rows: &[&CohereTranscribe2HostFeatures],
    ) -> Result<Vec<CohereTranscribe2PreparedWindow>> {
        if rows.is_empty() {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 window preparation requires at least one row".into(),
            ));
        }
        let features = rows
            .iter()
            .map(|row| row.features.as_ref())
            .collect::<Vec<_>>();
        let timed = rows.iter().any(|row| row.word_timestamps);
        let taps = self.taps(&CohereTranscribe2GenerationOptions {
            max_new_tokens: None,
            word_timestamps: timed,
        });
        let encoded = self.encode(&features, &taps)?;
        let slots = self
            .decoder()
            .cross_slot_values(&encoded.hidden, &encoded.frames)?;
        rows.iter()
            .zip(slots)
            .enumerate()
            .map(|(index, (row, layers))| {
                let frames = encoded.frames[index];
                let timing = if row.word_timestamps {
                    let [ctc_stream, boundary_stream] = encoded.taps.as_slice() else {
                        return Err(Error::InferenceError(
                            "Cohere Transcribe 2 encoder pass returned no timestamp taps".into(),
                        ));
                    };
                    let own = |stream: &Tensor| -> Result<Tensor> {
                        Ok(deep_copy_tensor_storage(
                            &stream.get(index)?.narrow(0, 0, frames)?,
                        )?)
                    };
                    Some(Arc::new(WindowTiming {
                        features: Arc::clone(&row.features),
                        ctc_stream: own(ctc_stream)?,
                        boundary_stream: own(boundary_stream)?,
                    }))
                } else {
                    None
                };
                Ok(CohereTranscribe2PreparedWindow {
                    preparation_id: self.model_identity(),
                    source_identity: row.source_identity,
                    input_samples: row.input_samples,
                    memory_tokens: frames,
                    layers,
                    timing,
                })
            })
            .collect()
    }

    fn validate_prepared_window(&self, prepared: &CohereTranscribe2PreparedWindow) -> Result<()> {
        if prepared.preparation_id != self.model_identity()
            || prepared.memory_tokens == 0
            || prepared.layers.len() != self.config().decoder_config.num_hidden_layers
        {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 prepared window belongs to another model or geometry".into(),
            ));
        }
        Ok(())
    }

    /// Prompt tokens a row prefills: always the six-token prompt.
    pub(crate) fn incremental_prompt_token_count_from_prepared_window(
        &self,
        prepared: &CohereTranscribe2PreparedWindow,
        options: &CohereTranscribe2RequestOptions,
    ) -> Result<usize> {
        self.validate_prepared_window(prepared)?;
        Ok(self.build_prompt(options)?.ids.len())
    }

    /// Starts a retained row on `prepared`: installs its cross-attention
    /// memory under `cross_sequence`, which the row owns from here on, and
    /// builds its prompt. `self_kv` is the row's empty self-attention cache.
    pub(crate) fn begin_resumable_prefill_from_prepared_window(
        &self,
        prepared: &CohereTranscribe2PreparedWindow,
        options: &CohereTranscribe2RequestOptions,
        generation: &CohereTranscribe2GenerationOptions,
        self_kv: PhysicalPagedKvCache,
        cross_runtime: Arc<RetainedStaticAttentionRuntimeV2>,
        cross_sequence: RetainedStaticAttentionSequenceId,
    ) -> Result<CohereTranscribe2DecodeState> {
        // Ownership transfers at entry, before any validation.
        let mut owner = CrossSequenceOwner {
            runtime: cross_runtime,
            sequence: Some(cross_sequence),
        };
        self.validate_prepared_window(prepared)?;
        if generation.word_timestamps && !prepared.times_words() {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 word timestamps need a window prepared with its timestamp taps"
                    .into(),
            ));
        }
        if self_kv.context_len() != 0 || owner.runtime.read(cross_sequence)?.is_some() {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 retained prefill requires empty self and cross state".into(),
            ));
        }
        let prompt = self.build_prompt(options)?;
        // The row's pages arrive a quantum at a time, so the budget is the
        // model's own: its sequence limit less the prompt.
        let budget = self.max_new_tokens(generation);
        owner.runtime.install(
            cross_sequence,
            prepared.source_identity,
            prepared.layers.clone(),
        )?;
        let cross_sequence = owner.sequence.take();
        let mut window = prepared.clone();
        if !generation.word_timestamps {
            window.timing = None;
        }
        // The slot holds the memory now; the row keeps only what times words.
        window.layers = Vec::new();
        Ok(CohereTranscribe2DecodeState {
            state_id: NEXT_DECODE_STATE_ID.fetch_add(1, Ordering::Relaxed),
            next_quantum_nonce: 1,
            active_quantum: None,
            self_kv,
            cross_runtime: Arc::clone(&owner.runtime),
            cross_sequence,
            prompt,
            budget,
            window,
            progress: DecodeProgress {
                prefill_progress: 0,
                pending_logits: None,
                heard_language: None,
                generated: Vec::new(),
                incremental: IncrementalDecoder::new(true),
                streamed: String::new(),
                min_margin: f32::INFINITY,
                ended_with_end_token: false,
                finished: false,
                managed_completions_drained: true,
            },
        })
    }

    /// Prefills prompt tokens `span_start..span_end`. Returns whether the
    /// prompt is complete.
    pub(crate) fn continue_resumable_prefill(
        &self,
        state: &mut CohereTranscribe2DecodeState,
        span_start: usize,
        span_end: usize,
    ) -> Result<bool> {
        if span_start != state.progress.prefill_progress
            || span_end <= span_start
            || span_end > state.prompt.ids.len()
            || state.progress.finished
        {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 prefill span is non-monotonic or out of range".into(),
            ));
        }
        let sequence = state.sequence()?;
        let (logits, heard) = self.decoder().step_retained(
            &state.prompt.ids[span_start..span_end],
            &mut state.self_kv,
            state.cross_runtime.as_ref(),
            sequence,
            self.language_slot(&state.prompt, span_start, span_end),
        )?;
        if heard.is_some() {
            state.progress.heard_language = heard;
        }
        let complete = span_end == state.prompt.ids.len();
        state.progress.prefill_progress = span_end;
        state.progress.pending_logits = if complete { Some(logits.get(0)?) } else { None };
        state.progress.managed_completions_drained = false;
        Ok(complete)
    }

    /// Positions a retained row's self-attention cache holds.
    pub(crate) fn retained_positions(&self, state: &CohereTranscribe2DecodeState) -> usize {
        state.self_kv.context_len()
    }

    /// Decode steps a row may run in one scheduler quantum while nothing
    /// waits ([`cohere_transcribe2_decode_quantum`]).
    pub(crate) fn decode_quantum(&self) -> usize {
        cohere_transcribe2_decode_quantum(crate::backends::BackendKind::from(self.device().kind))
    }

    /// Decode-only steps encoded requests wait for their prompt prefill
    /// ([`cohere_transcribe2_prefill_service_decode_steps`]).
    pub(crate) fn prefill_service_decode_steps(&self) -> usize {
        cohere_transcribe2_prefill_service_decode_steps(crate::backends::BackendKind::from(
            self.device().kind,
        ))
    }

    /// One decode step of one retained row.
    pub(crate) fn decode_step_retained(
        &self,
        state: &mut CohereTranscribe2DecodeState,
    ) -> Result<CohereTranscribe2DecodeStep> {
        self.decode_step_retained_batch(&mut [state])?
            .pop()
            .ok_or_else(|| {
                Error::InferenceError("Cohere Transcribe 2 decode step lost its row".into())
            })
    }

    /// One decode step of several retained rows together, each row as it
    /// steps alone: every row picks its next token from its pending logits
    /// (one batch, one readback); a row that picks the end token or has
    /// used its budget finishes; the rows that go on run one batched
    /// decoder forward. A failure restores every row.
    pub(crate) fn decode_step_retained_batch(
        &self,
        states: &mut [&mut CohereTranscribe2DecodeState],
    ) -> Result<Vec<CohereTranscribe2DecodeStep>> {
        let steps = vec![1; states.len()];
        self.decode_quantum_retained_batch(states, &steps)
    }

    /// Up to `steps[i]` decode steps of row `i` (at least one), the rows
    /// that still have steps stepping together
    /// ([`Self::decode_step_retained_batch`]) until each has run its own or
    /// finished. A row's tokens are those it decodes a step at a time. A
    /// failure restores every row to where the quantum began.
    pub(crate) fn decode_quantum_retained_batch(
        &self,
        states: &mut [&mut CohereTranscribe2DecodeState],
        steps: &[usize],
    ) -> Result<Vec<CohereTranscribe2DecodeStep>> {
        if steps.len() != states.len() {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 decode quantum: {} rows and {} step counts",
                states.len(),
                steps.len()
            )));
        }
        if states.iter().any(|state| {
            state.progress.prefill_progress != state.prompt.ids.len()
                || (state.progress.pending_logits.is_none() && !state.progress.finished)
        }) {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 decode requires completed prefill and pending logits".into(),
            ));
        }
        let started = (0..states.len())
            .filter(|row| !states[*row].progress.finished)
            .collect::<Vec<_>>();
        let mut deltas = vec![String::new(); states.len()];
        if !started.is_empty() {
            let snapshots = started
                .iter()
                .map(|row| {
                    (
                        states[*row].self_kv.logical_checkpoint(),
                        states[*row].progress.clone(),
                    )
                })
                .collect::<Vec<(PhysicalPagedKvCheckpoint, DecodeProgress)>>();
            let longest = started
                .iter()
                .map(|row| steps[*row].max(1))
                .max()
                .unwrap_or(1);
            let quantum = (0..longest).try_for_each(|step| -> Result<()> {
                let active = started
                    .iter()
                    .copied()
                    .filter(|row| !states[*row].progress.finished && step < steps[*row].max(1))
                    .collect::<Vec<_>>();
                if active.is_empty() {
                    return Ok(());
                }
                let stepped = self.decode_step_transaction(states, &active)?;
                for (row, delta) in active.iter().zip(stepped) {
                    deltas[*row].push_str(&delta);
                }
                Ok(())
            });
            match quantum {
                Ok(()) => {}
                Err(error) => {
                    let mut rollback_errors = Vec::new();
                    for (row, (checkpoint, progress)) in started.iter().zip(snapshots) {
                        let state = &mut *states[*row];
                        if let Err(rollback) = state.self_kv.restore_logical_checkpoint(checkpoint)
                        {
                            rollback_errors.push(rollback.to_string());
                        }
                        state.progress = progress;
                    }
                    return Err(if rollback_errors.is_empty() {
                        error
                    } else {
                        Error::InferenceError(format!(
                            "Cohere Transcribe 2 batched decode step failed ({error}); state rollback also failed: {}",
                            rollback_errors.join("; ")
                        ))
                    });
                }
            }
        }
        states
            .iter()
            .zip(deltas)
            .map(|(state, delta)| {
                Ok(CohereTranscribe2DecodeStep {
                    delta,
                    text: if state.progress.finished {
                        self.tokenizer().decode(&state.progress.generated)?
                    } else {
                        String::new()
                    },
                    tokens_generated: state.progress.generated.len(),
                    finished: state.progress.finished,
                })
            })
            .collect()
    }

    /// The step of the rows `active`; returns each one's text delta.
    fn decode_step_transaction(
        &self,
        states: &mut [&mut CohereTranscribe2DecodeState],
        active: &[usize],
    ) -> Result<Vec<String>> {
        let pending = active
            .iter()
            .map(|row| {
                states[*row].progress.pending_logits.take().ok_or_else(|| {
                    Error::InferenceError(
                        "Cohere Transcribe 2 decode row has no pending logits".into(),
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let picks = greedy(&Tensor::stack(&pending, 0)?)?;
        let end = self.tokenizer().specials().end_of_text;
        let mut deltas = Vec::with_capacity(active.len());
        let mut forward = Vec::new();
        for (row, (id, margin)) in active.iter().zip(picks) {
            let state = &mut *states[*row];
            let progress = &mut state.progress;
            progress.min_margin = progress.min_margin.min(margin);
            let mut delta = String::new();
            if id == end {
                progress.ended_with_end_token = true;
                progress.finished = true;
            } else if progress.generated.len() >= state.budget {
                progress.finished = true;
            } else {
                progress.generated.push(id);
                delta = self
                    .tokenizer()
                    .decode_incrementally(&mut progress.incremental, id)?;
                if progress.generated.len() >= state.budget {
                    // The budget's last token ends the row in the step
                    // that emits it: the scheduler grants no step after it.
                    progress.finished = true;
                } else {
                    forward.push((*row, id));
                }
            }
            if progress.finished {
                // Whatever the incremental decoder held back, so that the
                // stream adds up to the transcript.
                let text = self.tokenizer().decode(&progress.generated)?;
                delta = text
                    .strip_prefix(progress.streamed.as_str())
                    .unwrap_or_default()
                    .to_string();
            } else if progress.streamed.is_empty() {
                // The transcript is trimmed, so leading space never streams.
                delta = delta.trim_start().to_string();
            }
            progress.streamed.push_str(&delta);
            deltas.push(delta);
        }
        if !forward.is_empty() {
            let runtime = Arc::clone(&states[forward[0].0].cross_runtime);
            let sequences = forward
                .iter()
                .map(|(row, _)| {
                    if !Arc::ptr_eq(&states[*row].cross_runtime, &runtime) {
                        return Err(Error::InvalidInput(
                            "Cohere Transcribe 2 decode batch spans different cross-attention runtimes"
                                .into(),
                        ));
                    }
                    states[*row].sequence()
                })
                .collect::<Result<Vec<_>>>()?;
            let tokens = forward.iter().map(|(_, id)| *id).collect::<Vec<_>>();
            let logits = {
                let cross = runtime.prepare_batch(&sequences)?;
                let mut forward_rows = forward.iter().map(|(row, _)| *row).peekable();
                let mut caches = Vec::with_capacity(forward.len());
                for (row, state) in states.iter_mut().enumerate() {
                    if forward_rows.next_if_eq(&row).is_some() {
                        caches.push(&mut state.self_kv);
                    }
                }
                self.decoder()
                    .step_retained_batch(&tokens, &mut caches, &cross)?
            };
            for (index, (row, _)) in forward.iter().enumerate() {
                let progress = &mut states[*row].progress;
                progress.pending_logits = Some(logits.get(index)?);
                progress.managed_completions_drained = false;
            }
        }
        Ok(deltas)
    }

    /// The diagnostics of a finished retained row, with the keys the atomic
    /// route reports, and its word times when the request asked for them.
    pub(crate) fn retained_terminal_diagnostics(
        &self,
        state: &CohereTranscribe2DecodeState,
    ) -> Result<serde_json::Value> {
        let progress = &state.progress;
        if !progress.finished {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 row diagnostics need a finished row".into(),
            ));
        }
        let mut diagnostics = json!({
            "pieces": 1,
            "generated_tokens": progress.generated.len(),
            "pieces_at_token_limit": usize::from(!progress.ended_with_end_token),
            "min_greedy_margin": if progress.min_margin.is_finite() {
                Some(progress.min_margin)
            } else {
                None
            },
            "transcript_mode": state.prompt.mode.as_str(),
            "language": self.retained_language(state)?,
            "encoder_frames": state.window.memory_tokens,
        });
        if self.device().device.is_cuda() {
            diagnostics["decode_graph"] = self.decoder().decode_graph_diagnostics();
        }
        if let Some(timing) = &state.window.timing {
            let text = self.tokenizer().decode(&progress.generated)?;
            let timed = self.word_times_of_row(
                &text,
                state.prompt.language,
                &timing.features,
                &timing.ctc_stream,
                &timing.boundary_stream,
                state.window.memory_tokens,
            )?;
            diagnostics["timestamp_words"] = timestamp_words_json(&timed.words);
            diagnostics["word_timestamps_note"] = json!(timed.note);
        }
        Ok(diagnostics)
    }

    /// A retained row's language: the request's, or the one the decoder
    /// heard when the request asked for detection.
    pub(crate) fn retained_language(
        &self,
        state: &CohereTranscribe2DecodeState,
    ) -> Result<Option<&'static str>> {
        match (state.prompt.language, &state.progress.heard_language) {
            (None, Some(heard)) => Ok(self.picked_languages(heard)?.pop().flatten()),
            (language, _) => Ok(language),
        }
    }
}

const _: () = assert!(COHERE_TRANSCRIBE2_PROMPT_TOKENS > 0);
