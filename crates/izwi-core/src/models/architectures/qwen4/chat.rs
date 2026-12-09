//! Qwen4 as a served chat model: prompt, sampling and reply text around the
//! trunk, on engine-owned state.
//!
//! A sequence's QSA keys, values and index keys live in the engine's paged
//! cache (one domain, `cache`); its DeltaNet states, convolution histories
//! and n-gram memory histories live in the engine's tensor-state arena
//! between quanta. The trunk runs a span at a time (a prompt span during
//! prefill, one token per decode step) and each span is one transaction: the
//! cache commit and the state advance happen together after the trunk
//! succeeds. A batch of decode rows is one trunk pass with row-wise kernels,
//! so a row's result does not depend on the rows beside it.
//!
//! On Metal and CUDA (SM80+) the device trunk serves, its weights, activations
//! and state on the GPU; elsewhere the host trunk does (`text`). The paged
//! keys and values live on the worker's device.
//!
//! A prompt with images is prepared before it is scheduled
//! ([`Qwen4PreparedPrompt`]): each image is preprocessed and encoded by the
//! vision tower (loaded on the first image, beside the trunk, in its dtype),
//! its placeholder becomes one image pad token per image token, and the
//! prompt's positions place each image on its grid. A prefill or replay span
//! that holds pads runs on embeddings with the pads' rows replaced by the
//! image features. Such a prompt shares no prefix: a pad's id says nothing
//! of the image behind it.
//!
//! A load that serves the MTP head (`draft::MTP_ENV`, off by default) writes
//! the head's row for every token in the trunk's own append, which needs the
//! token after it before the span commits: a prefill span reads the next
//! prompt token, the prompt's last span samples the first reply token then
//! (the first decode quantum emits it), a decode step samples before it
//! commits and a replay reads the next journal token. A sequence decoding
//! alone then verifies the head's drafts in speculative rounds
//! (`draft`); batched rows decode one token each. Such a load shares no
//! prefix.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use candle_core::{DType, Device, Tensor};

use super::cache::state_contract;
use super::checkpoint::Qwen4Checkpoint;
use super::config::{Qwen4Config, Qwen4GenerationConfig};
use super::draft::{self, Draft, Qwen4Drafter};
use super::linear::KernelPhase;
use super::prompt::{
    render_segments, Qwen4PromptEncoder, END_OF_TEXT, IMAGE_PAD, IM_END, IM_START,
};
use super::rope::PositionPlan;
use super::state::{Qwen4SequenceState, StateHome};
use super::text::{Logits, Qwen4Text};
use super::trunk::{Qwen4CpuPrecision, Segment};
use super::vision::{self, Qwen4Vision};
use crate::backends::kv::KvWriteBatchCompletion;
use crate::backends::state::{
    PhysicalStateSequenceId, PhysicalStateTransactionId, TensorStateArena,
};
use crate::backends::{BackendKind, DeviceProfile};
use crate::error::{Error, Result};
use crate::kv::{InferenceStateCapability, InferenceStateContractProvider};
use crate::model::ModelVariant;
use crate::models::shared::attention::paged::default_kv_page_size;
use crate::models::shared::attention::physical::PhysicalPagedKvCache;
use crate::models::shared::chat::{
    replay_journal_span, ChatGenerationConfig, ChatMediaInput, ChatMessage,
};
use crate::models::shared::media::{
    decode_image, fetch_media_bytes, image_media_host_bytes, MediaResourceEstimate,
};
use crate::models::shared::sampling::{
    resolve_token_logprob, sample_chat_rows, ChatSampler, RawTokenLogprobs,
};
use crate::tokenizer::{IncrementalDecoder, Tokenizer};

const NAME: &str = "Qwen4";

/// Context a sequence may reach unless the operator asks for more. Every
/// held token costs keys, values and index keys in ten QSA layers.
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 262_144;
/// Raises (or lowers) the served context, up to the checkpoint's 1M
/// positions: a token count.
pub const MAX_CONTEXT_ENV: &str = "IZWI_QWEN4_MAX_CONTEXT_TOKENS";
/// The checkpoint's Hugging Face tokenizer folder.
pub const TOKENIZER_DIR: &str = "tokenizer-compat";

/// Device bytes the vision tower works in for one image: an attention score
/// block, its softmax and product, and the widest activations (an image is
/// at most [`vision::MAX_IMAGE_TOKENS`] tokens, four patches each).
const VISION_WORKSPACE_BYTES: u64 = 1 << 30;

/// Host and device bytes a request's images need while its prompt is
/// prepared. Rejects more than four media, anything that is not an image and
/// an empty source.
pub fn media_resource_estimate(media_inputs: &[ChatMediaInput]) -> Result<MediaResourceEstimate> {
    let host_bytes = image_media_host_bytes(media_inputs, NAME)?;
    Ok(MediaResourceEstimate {
        host_bytes,
        backend_tensor_bytes: if media_inputs.is_empty() {
            0
        } else {
            VISION_WORKSPACE_BYTES
        },
    })
}

/// A prompt that carries images: its tokens (each image a run of image pad
/// tokens) and what the images add to them.
#[derive(Debug, Clone)]
pub struct Qwen4PreparedPrompt {
    prompt_ids: Vec<u32>,
    media: Arc<Qwen4PromptMedia>,
}

impl Qwen4PreparedPrompt {
    pub fn prompt_ids(&self) -> &[u32] {
        &self.prompt_ids
    }

    /// Image tokens in the prompt.
    pub fn image_tokens(&self) -> usize {
        self.media.pads.len()
    }
}

/// What a prompt's images add to its tokens: their positions and the
/// features that take the pads' place. The features stay on the host, so a
/// suspended session holds no device memory for them.
#[derive(Debug)]
pub(crate) struct Qwen4PromptMedia {
    positions: PositionPlan,
    /// The prompt index of each image pad, ascending.
    pads: Vec<usize>,
    /// `[pads, hidden]` F32, in pad order.
    features: Vec<f32>,
}

impl Qwen4PromptMedia {
    /// The input embeddings of the journal tokens `tokens` starting at
    /// `start` when they hold image pads (each pad's row its feature), or
    /// `None` when they hold none.
    fn span_embeds(
        &self,
        text: &Qwen4Text,
        tokens: &[u32],
        start: usize,
        hidden: usize,
    ) -> Result<Option<Vec<f32>>> {
        let first = self.pads.partition_point(|pad| *pad < start);
        let last = self.pads.partition_point(|pad| *pad < start + tokens.len());
        if first == last {
            return Ok(None);
        }
        let mut embeds = text.embed_rows(tokens)?;
        for (feature, pad) in (first..last).zip(&self.pads[first..last]) {
            let row = pad - start;
            embeds[row * hidden..(row + 1) * hidden]
                .copy_from_slice(&self.features[feature * hidden..(feature + 1) * hidden]);
        }
        Ok(Some(embeds))
    }
}

/// `ids` with its `i`-th image pad repeated `counts[i]` times.
fn expand_image_pads(ids: &[u32], pad: u32, counts: &[usize]) -> Result<Vec<u32>> {
    let found = ids.iter().filter(|id| **id == pad).count();
    if found != counts.len() {
        return Err(Error::InvalidInput(format!(
            "the conversation places {found} images for {} image inputs",
            counts.len()
        )));
    }
    let mut out = Vec::with_capacity(ids.len() + counts.iter().sum::<usize>());
    let mut counts = counts.iter();
    for &id in ids {
        if id == pad {
            out.extend(std::iter::repeat_n(
                pad,
                counts.next().copied().unwrap_or(1),
            ));
        } else {
            out.push(id);
        }
    }
    Ok(out)
}

fn chat_error(message: impl std::fmt::Display) -> Error {
    Error::InferenceError(format!("{NAME}: {message}"))
}

/// The served context: [`MAX_CONTEXT_ENV`] when it holds a token count,
/// else [`DEFAULT_MAX_CONTEXT_TOKENS`], never beyond `native`.
fn max_context_from(value: Option<&str>, native: usize) -> usize {
    value
        .and_then(|value| value.trim().replace('_', "").parse::<usize>().ok())
        .filter(|tokens| *tokens > 0)
        .unwrap_or(DEFAULT_MAX_CONTEXT_TOKENS)
        .min(native)
}

/// Tokens a prefill span takes unless [`PREFILL_SPAN_ENV`] says otherwise.
pub const DEFAULT_PREFILL_SPAN: usize = 256;

/// Sets the prefill span, in tokens: a multiple of 64 from 64 to 2,048.
pub const PREFILL_SPAN_ENV: &str = "IZWI_QWEN4_PREFILL_SPAN";

/// The prefill span: [`PREFILL_SPAN_ENV`] rounded down to a multiple of 64
/// within 64..=2,048 when it holds a token count, else
/// [`DEFAULT_PREFILL_SPAN`].
fn prefill_span_from(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.trim().replace('_', "").parse::<usize>().ok())
        .filter(|tokens| *tokens >= 64)
        .map_or(DEFAULT_PREFILL_SPAN, |tokens| tokens.min(2048) / 64 * 64)
}

/// The paged keys' storage type on each backend.
pub fn kv_dtype(backend: BackendKind) -> DType {
    match backend {
        BackendKind::Metal => DType::F16,
        BackendKind::Cpu | BackendKind::Cuda => DType::BF16,
    }
}

/// The reply as text, decoded token by token. Control tokens the server
/// parses (`</think>`, `<tool_call>`) are written; the ends of the turn
/// end it.
#[derive(Clone)]
struct Qwen4Reply {
    decoder: IncrementalDecoder,
    text: String,
    ended: bool,
}

impl Qwen4Reply {
    fn new() -> Self {
        Self {
            decoder: IncrementalDecoder::new(true),
            text: String::new(),
            ended: false,
        }
    }

    fn push(&mut self, tokenizer: &Tokenizer, turn_ends: &[u32], token: u32) -> Result<String> {
        if turn_ends.contains(&token) {
            self.ended = true;
            return Ok(String::new());
        }
        let delta = tokenizer.decode_incrementally(&mut self.decoder, token)?;
        self.text.push_str(&delta);
        Ok(delta)
    }

    fn finish(&mut self, tokenizer: &Tokenizer) -> Result<String> {
        let tail = tokenizer.finish_incremental_decode(&mut self.decoder)?;
        self.text.push_str(&tail);
        Ok(tail)
    }
}

enum Taken {
    /// A configured stop: not emitted.
    Stop,
    /// The reply ended on it; the text it completed.
    Ended(String),
    /// A token kept, now pending; the text it added.
    Next(String),
}

pub struct ChatDecodeState {
    kv: PhysicalPagedKvCache,
    /// Recurrent, convolution and n-gram state; its tensors are in the
    /// engine's arena between a stage and the next restore.
    seq: Qwen4SequenceState,
    tensor_sequence: Option<PhysicalStateSequenceId>,
    /// The geometry the arena's components are read back with, and the
    /// device they are staged on.
    config: Arc<Qwen4Config>,
    state_device: Device,
    /// Where the trunk keeps the tensor state between quanta.
    state_home: StateHome,
    /// Logits of the last prefilled token, `[vocab]`, not sampled yet.
    unconsumed_logits: Option<Tensor>,
    pending_token: Option<u32>,
    generated_ids: Vec<u32>,
    sampler: ChatSampler,
    reply: Qwen4Reply,
    max_new_tokens: usize,
    finished: bool,
    /// Scheduler-visible prompt cursor.
    prefill_progress: usize,
    /// Cache length a capacity replay is rebuilding.
    replay_end: Option<usize>,
    /// The prompt's images, when it has any.
    media: Option<Arc<Qwen4PromptMedia>>,
    /// Logprob entries of the current decode step, drained by the registry.
    pub(crate) pending_logprobs: Vec<crate::engine::TokenLogprob>,
    /// With the MTP head served: the first reply token, sampled when the
    /// prompt's last span ran and emitted by the first decode quantum.
    bootstrap: Option<Sampled>,
    /// With the MTP head served: its proposal for the token after the
    /// pending one.
    draft: Option<Draft>,
}

/// A sampled token and its raw logprobs (when the request asked for them).
type Sampled = (u32, Option<RawTokenLogprobs>);

/// What follows a span's last token, which the MTP head's last row reads.
#[derive(Debug, Clone, Copy)]
enum Following {
    /// A token already known: the next prompt or journal token.
    Token(u32),
    /// The token the span's last logits sample.
    Sampled,
}

/// What a quantum's rollback restores. The tensor state is not copied: the
/// rolled-back quantum's transaction is aborted, so the arena still holds
/// the state before it, and the next quantum restores from there.
pub(crate) struct ChatDecodeCheckpoint {
    kv: PhysicalPagedKvCache,
    position: usize,
    ngram: super::ngram::NgramContext,
    unconsumed_logits: Option<Tensor>,
    pending_token: Option<u32>,
    generated_ids: Vec<u32>,
    sampler: ChatSampler,
    reply: Qwen4Reply,
    finished: bool,
    prefill_progress: usize,
    bootstrap: Option<Sampled>,
    draft: Option<Draft>,
}

/// CPU continuation record of a session released for capacity: the
/// released state is rebuilt by replaying the prompt and every generated
/// token but the pending one.
#[derive(Clone)]
pub(crate) struct ChatReplayCheckpoint {
    replay_tokens: usize,
    pending_token: u32,
    prefill_progress: usize,
    generated_ids: Vec<u32>,
    sampler: ChatSampler,
    reply: Qwen4Reply,
    max_new_tokens: usize,
    media: Option<Arc<Qwen4PromptMedia>>,
}

impl ChatReplayCheckpoint {
    pub(crate) fn replay_tokens(&self) -> usize {
        self.replay_tokens
    }
}

#[derive(Debug, Clone)]
pub struct ChatDecodeStep {
    pub delta: String,
    /// The whole reply; only a terminal step carries it.
    pub text: String,
    pub tokens_generated: usize,
    pub input_tokens_committed: usize,
    pub finished: bool,
}

impl ChatDecodeState {
    pub(crate) fn prefill_progress(&self) -> usize {
        self.prefill_progress
    }

    pub(crate) fn replay_tokens(&self) -> Option<usize> {
        self.replay_end
    }

    fn position(&self) -> usize {
        self.seq.position
    }

    pub(crate) fn replay_checkpoint(&self) -> Result<ChatReplayCheckpoint> {
        let replay_tokens = self.replay_end.unwrap_or(self.position());
        let pending_token = self.pending_token.filter(|_| {
            !self.finished
                && self.unconsumed_logits.is_none()
                && replay_tokens + 1 == self.prefill_progress + self.generated_ids.len()
        });
        let Some(pending_token) = pending_token else {
            return Err(Error::InvalidInput(
                "a Qwen4 session suspends only between decode quanta".into(),
            ));
        };
        Ok(ChatReplayCheckpoint {
            replay_tokens,
            pending_token,
            prefill_progress: self.prefill_progress,
            generated_ids: self.generated_ids.clone(),
            sampler: self.sampler.clone(),
            reply: self.reply.clone(),
            max_new_tokens: self.max_new_tokens,
            media: self.media.clone(),
        })
    }

    fn continues(&self, cache: &PhysicalPagedKvCache) -> Result<()> {
        if cache.arena().id() != self.kv.arena().id()
            || cache.context_len() != self.kv.context_len()
        {
            return Err(chat_error(
                "a managed reservation does not continue the session",
            ));
        }
        Ok(())
    }

    fn single(
        cache: PhysicalPagedKvCache,
        second: Option<PhysicalPagedKvCache>,
    ) -> Result<PhysicalPagedKvCache> {
        if second.is_some() {
            return Err(chat_error(
                "a reservation carries a second cache; Qwen4 has one",
            ));
        }
        Ok(cache)
    }

    /// Takes the next quantum's reservation.
    pub(crate) fn begin_managed_quantum(
        &mut self,
        cache: PhysicalPagedKvCache,
        second: Option<PhysicalPagedKvCache>,
    ) -> Result<ChatDecodeCheckpoint> {
        let cache = Self::single(cache, second)?;
        self.continues(&cache)?;
        Ok(ChatDecodeCheckpoint {
            kv: std::mem::replace(&mut self.kv, cache),
            position: self.seq.position,
            ngram: self.seq.ngram.clone(),
            unconsumed_logits: self.unconsumed_logits.clone(),
            pending_token: self.pending_token,
            generated_ids: self.generated_ids.clone(),
            sampler: self.sampler.clone(),
            reply: self.reply.clone(),
            finished: self.finished,
            prefill_progress: self.prefill_progress,
            bootstrap: self.bootstrap.clone(),
            draft: self.draft.clone(),
        })
    }

    pub(crate) fn install_managed_reservation(
        &mut self,
        cache: PhysicalPagedKvCache,
        second: Option<PhysicalPagedKvCache>,
    ) -> Result<()> {
        let cache = Self::single(cache, second)?;
        self.continues(&cache)?;
        self.kv = cache;
        Ok(())
    }

    pub(crate) fn rollback_managed_quantum(&mut self, checkpoint: ChatDecodeCheckpoint) {
        self.kv = checkpoint.kv;
        if self.seq.position != checkpoint.position || !self.seq.is_resident() {
            // The tensors moved on (or into the aborted transaction): they
            // come back from the arena before the next forward.
            self.seq.drained = true;
        }
        self.seq.position = checkpoint.position;
        self.seq.ngram = checkpoint.ngram;
        self.unconsumed_logits = checkpoint.unconsumed_logits;
        self.pending_token = checkpoint.pending_token;
        self.generated_ids = checkpoint.generated_ids;
        self.sampler = checkpoint.sampler;
        self.reply = checkpoint.reply;
        self.finished = checkpoint.finished;
        self.prefill_progress = checkpoint.prefill_progress;
        self.bootstrap = checkpoint.bootstrap;
        self.draft = checkpoint.draft;
    }

    pub(crate) fn bind_tensor_sequence(&mut self, sequence: u64) -> Result<()> {
        let sequence = PhysicalStateSequenceId::new(sequence)?;
        if self
            .tensor_sequence
            .is_some_and(|current| current != sequence)
        {
            return Err(chat_error("the tensor-state sequence identity changed"));
        }
        self.tensor_sequence = Some(sequence);
        Ok(())
    }

    pub(crate) fn restore_tensor_state(&mut self, arena: &TensorStateArena) -> Result<()> {
        let sequence = self
            .tensor_sequence
            .ok_or_else(|| chat_error("the state has no tensor sequence"))?;
        let cursor =
            self.seq
                .restore_tensor_domains(&self.config, arena, sequence, &self.state_home)?;
        if cursor as usize != self.seq.position {
            return Err(chat_error(format!(
                "the arena's state is at {cursor}, the session at {}",
                self.seq.position
            )));
        }
        Ok(())
    }

    pub(crate) fn stage_tensor_state(
        &mut self,
        arena: &TensorStateArena,
        transaction: u64,
    ) -> Result<()> {
        self.seq.stage_tensor_domains(
            arena,
            PhysicalStateTransactionId::new(transaction)?,
            self.kv.context_len() as u64,
            &self.state_device,
        )
    }

    pub(crate) fn take_physical_write_completions(&mut self) -> Vec<Arc<KvWriteBatchCompletion>> {
        self.kv.take_completed_writes()
    }

    #[cfg(test)]
    pub(crate) fn generated_ids_for_test(&self) -> &[u32] {
        &self.generated_ids
    }

    #[cfg(test)]
    pub(crate) fn draft_for_test(&self) -> Option<u32> {
        self.draft.as_ref().map(|draft| draft.token)
    }
}

#[cfg(test)]
impl Qwen4ChatModel {
    /// The logits the next sample reads, running the pending token first
    /// (the next decode step then samples them without running it again).
    pub(crate) fn next_logits_for_test(&self, state: &mut ChatDecodeState) -> Result<Vec<f32>> {
        if let Some(token) = state.pending_token.take() {
            state.unconsumed_logits = self.forward_span(&[token], state, true)?;
        }
        state
            .unconsumed_logits
            .as_ref()
            .ok_or_else(|| chat_error("the decode state has no logits"))?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
            .map_err(Into::into)
    }

    /// `ids` as text, the markup the server parses kept.
    pub(crate) fn decode_text_for_test(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids).unwrap_or_default()
    }
}

/// Host time of the batched decode steps, by part (microseconds): the
/// trunk's pass (queueing device work), sampling (which waits for the
/// logits), and the per-row bookkeeping after it.
#[derive(Debug, Default)]
struct BatchTiming {
    steps: AtomicU64,
    rows: AtomicU64,
    forward_micros: AtomicU64,
    sample_micros: AtomicU64,
    after_micros: AtomicU64,
}

impl BatchTiming {
    fn diagnostics(&self) -> serde_json::Value {
        let read = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        serde_json::json!({
            "steps": read(&self.steps),
            "rows": read(&self.rows),
            "forward_micros": read(&self.forward_micros),
            "sample_micros": read(&self.sample_micros),
            "after_micros": read(&self.after_micros),
        })
    }
}

pub struct Qwen4ChatModel {
    variant: ModelVariant,
    device: DeviceProfile,
    config: Arc<Qwen4Config>,
    text: Qwen4Text,
    tokenizer: Tokenizer,
    /// The tokenizer as the sampler's grammar takes it, shared by requests.
    grammar_tokenizer: Arc<Tokenizer>,
    encoder: Qwen4PromptEncoder,
    /// `<|im_start|>`: where the reply's turn opens.
    turn_start: u32,
    /// The turn's own end first (`<|im_end|>`), then the checkpoint's other
    /// stop tokens.
    turn_ends: Vec<u32>,
    /// Ids the sampler may pick: the LM head's rows the tokenizer names.
    vocab: usize,
    max_context_tokens: usize,
    /// Tokens a prefill span takes.
    prefill_span: usize,
    /// Where batched decode steps spend host time.
    batch_timing: BatchTiming,
    /// Whether prompts share committed prefixes (set at load from the
    /// catalog's prefix-reuse cell and the operator's setting).
    prefix_caching: bool,
    model_dir: PathBuf,
    /// The vision tower, loaded on the first image (admission prices it
    /// from the start).
    vision: OnceLock<Qwen4Vision>,
    vision_load: Mutex<()>,
    /// The MTP head and its rounds, when the load serves it.
    drafter: Option<Qwen4Drafter>,
}

impl InferenceStateContractProvider for Qwen4ChatModel {
    fn inference_state_contract(&self) -> Result<InferenceStateCapability> {
        Ok(InferenceStateCapability::Managed(state_contract(
            &self.config,
            kv_dtype(self.device_kind()),
            default_kv_page_size(),
            self.prefix_caching,
        )?))
    }
}

fn validate_generation_config(config: &ChatGenerationConfig) -> Result<()> {
    if !config.temperature.is_finite()
        || config.temperature < 0.0
        || !config.top_p.is_finite()
        || !(0.0..=1.0).contains(&config.top_p)
        || config.top_p == 0.0
        || !config.repetition_penalty.is_finite()
        || config.repetition_penalty < 1.0
        || !config.presence_penalty.is_finite()
    {
        return Err(Error::InvalidInput(format!(
            "{NAME} invalid sampling configuration (repetition penalty must be >= 1)"
        )));
    }
    Ok(())
}

impl Qwen4ChatModel {
    /// Loads the model for serving.
    pub fn load(model_dir: &Path, variant: ModelVariant, device: DeviceProfile) -> Result<Self> {
        Self::load_with_precision(model_dir, variant, device, Qwen4CpuPrecision::default())
    }

    pub fn load_with_precision(
        model_dir: &Path,
        variant: ModelVariant,
        device: DeviceProfile,
        precision: Qwen4CpuPrecision,
    ) -> Result<Self> {
        Self::load_drafting(model_dir, variant, device, precision, draft::drafts_asked())
    }

    /// [`Self::load_with_precision`] with the MTP head drafting `drafts`
    /// tokens a round (0 serves without it; so does a checkpoint without
    /// one MTP layer).
    pub(crate) fn load_drafting(
        model_dir: &Path,
        variant: ModelVariant,
        device: DeviceProfile,
        precision: Qwen4CpuPrecision,
        drafts: usize,
    ) -> Result<Self> {
        let config = draft::config_drafting(model_dir, drafts)?;
        let generation = Qwen4GenerationConfig::load(model_dir)?;
        let checkpoint = Qwen4Checkpoint::open(model_dir, &config)?;
        let text = Qwen4Text::load(&checkpoint, &config, &device.device, precision)?;
        let drafter = config
            .serves_mtp
            .then(|| Qwen4Drafter::load(&checkpoint, &text, drafts))
            .transpose()?;
        let tokenizer = Tokenizer::from_path_keeping_parsed_markup(&model_dir.join(TOKENIZER_DIR))?;
        let encoder = Qwen4PromptEncoder::new(&tokenizer)?;
        let control = |token: &str| {
            encoder
                .control_id(token)
                .ok_or_else(|| Error::ModelLoadError(format!("{NAME} tokenizer has no {token}")))
        };
        let turn_start = control(IM_START)?;
        let mut turn_ends = vec![control(IM_END)?, control(END_OF_TEXT)?];
        for id in generation.stop_tokens {
            if !turn_ends.contains(&id) {
                turn_ends.push(id);
            }
        }
        let vocab = tokenizer.vocab_size().min(text.vocab());
        if turn_ends.iter().any(|id| *id as usize >= vocab) {
            return Err(Error::ModelLoadError(format!(
                "{NAME} stop tokens {turn_ends:?} are outside the {vocab}-token vocabulary"
            )));
        }
        let max_context_tokens = max_context_from(
            crate::env::value(MAX_CONTEXT_ENV).as_deref(),
            config.max_position_embeddings,
        );
        let (mut host_bytes, mut device_bytes) = text.weight_bytes();
        if let Some(drafter) = &drafter {
            let (host, device) = drafter.weight_bytes();
            host_bytes += host;
            device_bytes += device;
        }
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        tracing::info!(
            "{NAME} loaded ({variant}): {} layers, {:.1} GiB of weights on the host and {:.1} GiB on the device ({}), context {max_context_tokens}, MTP drafts {}",
            config.layer_count(),
            gib(host_bytes),
            gib(device_bytes),
            text.compute_dtype(),
            drafter.as_ref().map_or(0, Qwen4Drafter::drafts),
        );
        Ok(Self {
            variant,
            device,
            grammar_tokenizer: Arc::new(tokenizer.clone()),
            tokenizer,
            encoder,
            turn_start,
            turn_ends,
            vocab,
            max_context_tokens,
            prefill_span: prefill_span_from(crate::env::value(PREFILL_SPAN_ENV).as_deref()),
            batch_timing: BatchTiming::default(),
            prefix_caching: false,
            model_dir: model_dir.to_path_buf(),
            vision: OnceLock::new(),
            vision_load: Mutex::new(()),
            config: Arc::new(config),
            text,
            drafter,
        })
    }

    /// Turns prefix sharing on or off; a load that serves the MTP head
    /// shares none (its contract says so).
    pub(crate) fn set_prefix_caching(&mut self, enabled: bool) {
        self.prefix_caching = enabled && !self.config.serves_mtp;
    }

    /// Whether the load serves the MTP head (its quanta are speculative
    /// rounds).
    pub fn serves_mtp(&self) -> bool {
        self.drafter.is_some()
    }

    pub(crate) fn prefix_caching(&self) -> bool {
        self.prefix_caching
    }

    /// Tokens of a rendered prompt that the conversation's next turn renders
    /// again: everything before the reply's turn. What the prompt writes
    /// into that turn (the opened think block, a forced call's opening)
    /// the next prompt may write differently.
    pub(crate) fn history_boundary(&self, prompt_ids: &[u32]) -> Option<usize> {
        prompt_ids
            .iter()
            .rposition(|id| *id == self.turn_start)
            .filter(|boundary| *boundary > 0)
    }

    pub fn variant(&self) -> ModelVariant {
        self.variant
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn device_kind(&self) -> BackendKind {
        BackendKind::from(self.device.kind)
    }

    /// Where the trunk keeps a sequence's tensor state between quanta.
    pub(crate) fn state_home(&self) -> StateHome {
        self.text.state_home()
    }

    /// The device the engine's state lives on.
    pub(crate) fn state_device(&self) -> &Device {
        &self.device.device
    }

    pub fn max_context_tokens(&self) -> Result<usize> {
        Ok(self.max_context_tokens)
    }

    pub fn runtime_device_kind(&self) -> String {
        format!("{:?}", self.device.kind).to_ascii_lowercase()
    }

    pub fn runtime_compute_dtype(&self) -> Option<String> {
        Some(self.text.compute_dtype())
    }

    pub fn runtime_diagnostics(&self) -> serde_json::Value {
        serde_json::json!({
            "family": "qwen4_chat",
            "layers": self.config.layer_count(),
            "prefix_sharing": self.prefix_caching,
            "max_context_tokens": self.max_context_tokens,
            "prefill_span": self.prefill_span,
            "kv_dtype": format!("{:?}", kv_dtype(self.device_kind())).to_ascii_lowercase(),
            "trunk": self.text.diagnostics(),
            "batch_steps": self.batch_timing.diagnostics(),
            "mtp": self.drafter.as_ref().map(Qwen4Drafter::diagnostics),
        })
    }

    pub fn supports_incremental_decode(&self) -> bool {
        true
    }

    /// A continuous batch's rows run in one pass.
    pub fn supports_continuous_decode_batch(&self) -> bool {
        true
    }

    /// Tokens a decode quantum takes: the pending token and the drafts when
    /// the MTP head is served, else one.
    pub fn preferred_decode_tokens(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(1, |drafter| drafter.drafts() + 1)
    }

    /// Whether the MTP quantum outlives the request's soft scheduling SLA.
    /// A streaming request passes that SLA within its first second, after
    /// which the scheduler would grant one token a step and the head a load
    /// asked for would never draft again. The quantum still yields to
    /// waiting or co-batched work and to hard deadlines.
    pub fn sustained_decode_quantum(&self) -> bool {
        self.preferred_decode_tokens() > 1
    }

    /// Prefill span: long enough for the tile kernels to pay off, short
    /// enough that other sequences' decode steps are not held behind a
    /// whole long prompt ([`PREFILL_SPAN_ENV`] sets it).
    pub fn preferred_prefill_tokens(&self) -> usize {
        self.prefill_span
    }

    /// Live activations of one prefill token: the residual streams and
    /// their mixes, one sublayer's projections, and the experts it routes.
    pub(crate) fn prefill_workspace_per_token_bytes(&self) -> u64 {
        let c = &self.config;
        let q = &c.qsa;
        let values = c.stream_width() * 6
            + (q.heads + 2 * q.kv_heads) * q.head_dim * 2
            + c.deltanet.conv_channels() * 2
            + c.experts_per_token * c.expert_width * 3
            + c.shared_width * 3;
        // The MTP head's row runs after the trunk's, which holds the
        // token's streams and the next token's embedding until then.
        let head = if c.serves_mtp {
            c.stream_width() + c.hidden
        } else {
            0
        };
        (values + head) as u64 * 4
    }

    /// One decode row: a token's activations and its logits row, and with
    /// the MTP head served its row's activations and draft logits as well.
    pub fn continuous_decode_batch_workspace_per_row_bytes(&self) -> Result<u64> {
        let row = self.prefill_workspace_per_token_bytes() + self.text.vocab() as u64 * 4;
        Ok(row * if self.drafter.is_some() { 2 } else { 1 })
    }

    fn check_context(&self, prompt_tokens: usize) -> Result<()> {
        if prompt_tokens >= self.max_context_tokens {
            return Err(Error::ContextLengthExceeded(format!(
                "the prompt is {prompt_tokens} tokens; {NAME} holds {} for prompt and reply",
                self.max_context_tokens
            )));
        }
        Ok(())
    }

    /// The prompt's tokens, one image pad per image.
    fn render_ids(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
    ) -> Result<Vec<u32>> {
        // A JSON reply does not think first: the grammar holds the whole
        // reply from its first token.
        let request = if config.constrain_json_object {
            let mut request = config.request.clone();
            request.enable_thinking = Some(false);
            request.reasoning_effort = None;
            Cow::Owned(request)
        } else {
            Cow::Borrowed(&config.request)
        };
        self.encoder
            .encode(&render_segments(messages, &request, true)?)
    }

    /// Whether this checkpoint takes images.
    pub fn accepts_images(&self) -> bool {
        self.config.vision.is_some() && self.config.vision_tokens.is_some()
    }

    /// The vision geometry and the image pad id, checked against the
    /// tokenizer.
    fn image_input(&self) -> Result<(&super::config::Qwen4VisionConfig, u32)> {
        let (Some(vision), Some(tokens)) = (&self.config.vision, &self.config.vision_tokens) else {
            return Err(Error::InvalidInput(format!(
                "this {NAME} checkpoint has no vision tower"
            )));
        };
        if self.encoder.control_id(IMAGE_PAD) != Some(tokens.image) {
            return Err(chat_error(
                "the tokenizer's image pad is not the config's image token",
            ));
        }
        if vision.out_hidden != self.config.hidden {
            return Err(chat_error(format!(
                "the vision tower makes {}-wide tokens for a {}-wide trunk",
                vision.out_hidden, self.config.hidden
            )));
        }
        Ok((vision, tokens.image))
    }

    /// The vision tower, loaded on first use.
    fn vision(&self) -> Result<&Qwen4Vision> {
        if let Some(vision) = self.vision.get() {
            return Ok(vision);
        }
        let (config, _) = self.image_input()?;
        let _load = self
            .vision_load
            .lock()
            .map_err(|_| chat_error("a vision tower load panicked"))?;
        if let Some(vision) = self.vision.get() {
            return Ok(vision);
        }
        let started = std::time::Instant::now();
        let checkpoint = Qwen4Checkpoint::open(&self.model_dir, &self.config)?;
        let (device, dtype) = self.text.vision_placement();
        let vision = Qwen4Vision::load(&checkpoint, config, &device, dtype)?;
        tracing::info!(
            "{NAME} vision tower loaded: {:.2} GiB ({dtype:?}) in {:.1} s",
            vision.bytes() as f64 / (1u64 << 30) as f64,
            started.elapsed().as_secs_f64()
        );
        Ok(self.vision.get_or_init(|| vision))
    }

    /// A request's images, fetched and decoded.
    fn decoded_images(media_inputs: &[ChatMediaInput]) -> Result<Vec<image::DynamicImage>> {
        media_resource_estimate(media_inputs)?;
        media_inputs
            .iter()
            .map(|media| decode_image(&fetch_media_bytes(&media.source)?))
            .collect()
    }

    /// The prompt's tokens, each image's placeholder as the image's pads
    /// (counted from the image's size; the tower does not run).
    pub fn prompt_token_ids(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
    ) -> Result<Vec<u32>> {
        let ids = self.render_ids(messages, config)?;
        let media = &config.request.media_inputs;
        let ids = if media.is_empty() {
            self.refuse_bare_image_pads(&ids)?;
            ids
        } else {
            let (vision, pad) = self.image_input()?;
            let counts = Self::decoded_images(media)?
                .iter()
                .map(|image| {
                    let grid = vision::image_grid(
                        image.height() as usize,
                        image.width() as usize,
                        vision,
                    )?;
                    Ok(vision::image_tokens(grid, vision.merge))
                })
                .collect::<Result<Vec<_>>>()?;
            expand_image_pads(&ids, pad, &counts)?
        };
        self.check_context(ids.len())?;
        Ok(ids)
    }

    /// A prompt without images must not hold an image pad: nothing would
    /// take its place.
    fn refuse_bare_image_pads(&self, ids: &[u32]) -> Result<()> {
        let pad = self.config.vision_tokens.map(|tokens| tokens.image);
        if pad.is_some_and(|pad| ids.contains(&pad)) {
            return Err(Error::InvalidInput(format!(
                "the conversation places an image but the request carries none for {NAME}"
            )));
        }
        Ok(())
    }

    /// The prompt of a request with images: fetches and decodes each image
    /// (one per image placeholder, in order) and seals the tokens with the
    /// images' features and positions.
    pub fn prepare_prompt(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
    ) -> Result<Qwen4PreparedPrompt> {
        self.image_input()?;
        let images = Self::decoded_images(&config.request.media_inputs)?;
        self.prepare_prompt_with_images(messages, config, &images)
    }

    /// [`Self::prepare_prompt`] for decoded `images`.
    pub fn prepare_prompt_with_images(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
        images: &[image::DynamicImage],
    ) -> Result<Qwen4PreparedPrompt> {
        let (vision_config, pad) = self.image_input()?;
        if images.is_empty() {
            return Err(Error::InvalidInput(format!(
                "a {NAME} prompt with images needs at least one image"
            )));
        }
        let vision = self.vision()?;
        let mut grids = Vec::with_capacity(images.len());
        let mut features = Vec::new();
        for image in images {
            let patches = vision::preprocess(image, vision_config)?;
            grids.push(patches.grid);
            features.extend(
                vision
                    .encode(&patches)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            );
        }
        let counts = grids
            .iter()
            .map(|grid| vision::image_tokens(*grid, vision_config.merge))
            .collect::<Vec<_>>();
        let prompt_ids = expand_image_pads(&self.render_ids(messages, config)?, pad, &counts)?;
        self.check_context(prompt_ids.len())?;
        let positions = vision::prompt_positions(&prompt_ids, pad, &grids, vision_config.merge)?;
        let pads = prompt_ids
            .iter()
            .enumerate()
            .filter_map(|(index, id)| (*id == pad).then_some(index))
            .collect::<Vec<_>>();
        if features.len() != pads.len() * self.config.hidden {
            return Err(chat_error(format!(
                "{} image pads for {} feature values",
                pads.len(),
                features.len()
            )));
        }
        Ok(Qwen4PreparedPrompt {
            prompt_ids,
            media: Arc::new(Qwen4PromptMedia {
                positions,
                pads,
                features,
            }),
        })
    }

    fn new_state(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
        media: Option<Arc<Qwen4PromptMedia>>,
    ) -> Result<ChatDecodeState> {
        self.text.validate_cache(&cache)?;
        let attached = cache.context_len();
        let positions = media
            .as_ref()
            .map_or_else(PositionPlan::text, |media| media.positions.clone());
        let seq = if attached == 0 {
            Qwen4SequenceState::new(&self.config, positions)
        } else {
            Qwen4SequenceState::continuing(&self.config, &prompt_ids[..attached], positions)
        };
        Ok(ChatDecodeState {
            kv: cache,
            seq,
            tensor_sequence: None,
            config: self.config.clone(),
            state_device: self.device.device.clone(),
            state_home: self.state_home(),
            unconsumed_logits: None,
            pending_token: None,
            generated_ids: Vec::new(),
            sampler: ChatSampler::new(config.clone(), prompt_ids).with_json_object_constraint(
                self.grammar_tokenizer.clone(),
                self.turn_ends.clone(),
            ),
            reply: Qwen4Reply::new(),
            max_new_tokens: max_new_tokens.max(1),
            finished: false,
            prefill_progress: attached,
            replay_end: None,
            media,
            pending_logprobs: Vec::new(),
            bootstrap: None,
            draft: None,
        })
    }

    pub(crate) fn begin_resumable_prefill_managed(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<ChatDecodeState> {
        self.refuse_bare_image_pads(prompt_ids)?;
        self.begin_prefill(prompt_ids, max_new_tokens, config, cache, None)
    }

    /// [`Self::begin_resumable_prefill_managed`] for a prompt with images.
    pub(crate) fn begin_prepared_prefill_managed(
        &self,
        prepared: &Qwen4PreparedPrompt,
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<ChatDecodeState> {
        if cache.context_len() != 0 {
            return Err(Error::InvalidInput(format!(
                "a {NAME} prompt with images does not attach a shared prefix"
            )));
        }
        self.begin_prefill(
            &prepared.prompt_ids,
            max_new_tokens,
            config,
            cache,
            Some(prepared.media.clone()),
        )
    }

    fn begin_prefill(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
        media: Option<Arc<Qwen4PromptMedia>>,
    ) -> Result<ChatDecodeState> {
        // An attached prefix starts the cache above zero: its pages hold the
        // prompt's first `attached` tokens, and the engine restores the
        // tensor state's snapshot at that cursor before the first span.
        let attached = cache.context_len();
        if prompt_ids.is_empty() || attached >= prompt_ids.len() {
            return Err(Error::InvalidInput(format!(
                "{NAME} managed prefill requires a non-empty prompt beyond any attached prefix"
            )));
        }
        if attached > 0 && !self.prefix_caching {
            return Err(Error::InvalidInput(format!(
                "{NAME} managed prefill received an attached prefix without prefix caching"
            )));
        }
        self.check_context(prompt_ids.len())?;
        validate_generation_config(config)?;
        if config
            .stop_token_ids
            .iter()
            .any(|id| *id as usize >= self.vocab)
        {
            return Err(Error::InvalidInput(format!(
                "{NAME} configured stop ID exceeds vocabulary"
            )));
        }
        self.new_state(prompt_ids, max_new_tokens, config, cache, media)
    }

    /// Runs `tokens` of one sequence and returns the logits of the last
    /// when `logits` is set.
    fn forward_span(
        &self,
        tokens: &[u32],
        state: &mut ChatDecodeState,
        logits: bool,
    ) -> Result<Option<Tensor>> {
        let phase = if tokens.len() == 1 {
            KernelPhase::Step
        } else {
            KernelPhase::Span
        };
        let embeds = match &state.media {
            Some(media) => {
                media.span_embeds(&self.text, tokens, state.position(), self.config.hidden)?
            }
            None => None,
        };
        let logits = self.text.forward(
            &mut [Segment {
                tokens,
                embeds: embeds.as_deref(),
                state: &mut state.seq,
                cache: &mut state.kv,
            }],
            phase,
            if logits { Logits::Last } else { Logits::None },
        )?;
        logits.map(|rows| Ok(rows.get(0)?)).transpose()
    }

    /// The input embeddings of the journal tokens `tokens` from `start`, an
    /// image pad's row its feature.
    fn journal_embeds(
        &self,
        media: Option<&Qwen4PromptMedia>,
        tokens: &[u32],
        start: usize,
    ) -> Result<Vec<f32>> {
        if let Some(media) = media {
            if let Some(embeds) =
                media.span_embeds(&self.text, tokens, start, self.config.hidden)?
            {
                return Ok(embeds);
            }
        }
        self.text.embed_rows(tokens)
    }

    /// Samples one token with `sampler` from `logits` (`[1, vocab]`).
    fn sample_one(&self, sampler: &mut ChatSampler, logits: &Tensor) -> Result<Sampled> {
        let mut samplers = [sampler];
        sample_chat_rows(&mut samplers, logits, self.vocab)?
            .into_iter()
            .next()
            .ok_or_else(|| chat_error("the sampler returned no token"))
    }

    /// [`Self::forward_span`] on a load that serves the MTP head: the head
    /// writes its row for each token into the span's append, reading the
    /// token after it (`following` the one after the last). Returns the
    /// token the last row's logits sampled when `following` asks for it,
    /// and the head's proposal after the span when `draft` is set.
    fn head_span(
        &self,
        drafter: &Qwen4Drafter,
        tokens: &[u32],
        state: &mut ChatDecodeState,
        following: Following,
        draft: bool,
    ) -> Result<(Option<Sampled>, Option<Draft>)> {
        let phase = if tokens.len() == 1 {
            KernelPhase::Step
        } else {
            KernelPhase::Span
        };
        let start = state.position();
        let last = tokens.len() - 1;
        let embeds = match &state.media {
            Some(media) => media.span_embeds(&self.text, tokens, start, self.config.hidden)?,
            None => None,
        };
        let ChatDecodeState {
            seq,
            kv,
            sampler,
            media,
            ..
        } = &mut *state;
        let mut segments = [Segment {
            tokens,
            embeds: embeds.as_deref(),
            state: seq,
            cache: kv,
        }];
        self.text
            .run_open(&mut segments, phase, false, |segments, pass| {
                let (next, sampled) = match following {
                    Following::Token(next) => (next, None),
                    Following::Sampled => {
                        let logits = self.text.pass_logits(pass, &[last], phase)?;
                        let sampled = self.sample_one(sampler, &logits)?;
                        (sampled.0, Some(sampled))
                    }
                };
                let after = tokens[1..]
                    .iter()
                    .copied()
                    .chain([next])
                    .collect::<Vec<_>>();
                let after = self.journal_embeds(media.as_deref(), &after, start + 1)?;
                let mut drafts = drafter.write(
                    &self.text,
                    segments,
                    pass,
                    &[after],
                    &[draft.then_some(last)],
                    self.vocab,
                    phase,
                )?;
                Ok(((sampled, drafts.pop().flatten()), None))
            })
    }

    pub(crate) fn continue_resumable_prefill(
        &self,
        state: &mut ChatDecodeState,
        prompt_ids: &[u32],
        span_start: usize,
        span_end: usize,
    ) -> Result<bool> {
        if state.prefill_progress != span_start
            || span_start >= span_end
            || span_end > prompt_ids.len()
            || state.position() != span_start
            || state.unconsumed_logits.is_some()
            || state.pending_token.is_some()
            || state.bootstrap.is_some()
            || !state.generated_ids.is_empty()
            || state.finished
        {
            return Err(Error::InvalidInput(format!(
                "{NAME} resumable prefill span [{span_start},{span_end}) does not match cursor {}",
                state.prefill_progress
            )));
        }
        let complete = span_end == prompt_ids.len();
        let span = &prompt_ids[span_start..span_end];
        if let Some(drafter) = &self.drafter {
            let following = if complete {
                Following::Sampled
            } else {
                Following::Token(prompt_ids[span_end])
            };
            let (sampled, draft) = self.head_span(drafter, span, state, following, complete)?;
            state.prefill_progress = span_end;
            if complete {
                state.bootstrap = sampled;
                state.draft = draft;
            }
            return Ok(complete);
        }
        let logits = self.forward_span(span, state, complete)?;
        state.prefill_progress = span_end;
        if complete {
            state.unconsumed_logits = logits;
        }
        Ok(complete)
    }

    /// Starts a session and prefills its whole prompt.
    pub(crate) fn start_decode_managed(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<ChatDecodeState> {
        let mut state =
            self.begin_resumable_prefill_managed(prompt_ids, max_new_tokens, config, cache)?;
        let start = state.prefill_progress;
        self.continue_resumable_prefill(&mut state, prompt_ids, start, prompt_ids.len())?;
        Ok(state)
    }

    /// [`Self::start_decode_managed`] for a prompt with images.
    pub(crate) fn start_prepared_decode_managed(
        &self,
        prepared: &Qwen4PreparedPrompt,
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<ChatDecodeState> {
        let mut state =
            self.begin_prepared_prefill_managed(prepared, max_new_tokens, config, cache)?;
        let prompt_ids = &prepared.prompt_ids;
        self.continue_resumable_prefill(&mut state, prompt_ids, 0, prompt_ids.len())?;
        Ok(state)
    }

    /// Starts rebuilding a suspended session in an empty reservation.
    pub(crate) fn begin_replay_managed(
        &self,
        saved: &ChatReplayCheckpoint,
        cache: PhysicalPagedKvCache,
    ) -> Result<ChatDecodeState> {
        self.text.validate_cache(&cache)?;
        if cache.context_len() != 0 || saved.replay_tokens == 0 {
            return Err(Error::InvalidInput(format!(
                "{NAME} replay requires an empty reservation and a non-empty journal"
            )));
        }
        let positions = saved
            .media
            .as_ref()
            .map_or_else(PositionPlan::text, |media| media.positions.clone());
        Ok(ChatDecodeState {
            kv: cache,
            seq: Qwen4SequenceState::new(&self.config, positions),
            tensor_sequence: None,
            config: self.config.clone(),
            state_device: self.device.device.clone(),
            state_home: self.state_home(),
            unconsumed_logits: None,
            pending_token: Some(saved.pending_token),
            generated_ids: saved.generated_ids.clone(),
            sampler: saved.sampler.clone(),
            reply: saved.reply.clone(),
            max_new_tokens: saved.max_new_tokens,
            finished: false,
            prefill_progress: saved.prefill_progress,
            replay_end: Some(saved.replay_tokens),
            media: saved.media.clone(),
            pending_logprobs: Vec::new(),
            bootstrap: None,
            draft: None,
        })
    }

    /// Writes `[span_start, span_end)` of the replay journal (the prompt,
    /// then the generated tokens) without sampling. Returns whether the
    /// replay is complete.
    pub(crate) fn continue_replay(
        &self,
        state: &mut ChatDecodeState,
        prompt_ids: &[u32],
        span_start: usize,
        span_end: usize,
    ) -> Result<bool> {
        let replay_end = state
            .replay_end
            .ok_or_else(|| Error::InvalidInput(format!("{NAME} state has no pending replay")))?;
        if span_start != state.position()
            || span_start >= span_end
            || span_end > replay_end
            || prompt_ids.len() != state.prefill_progress
        {
            return Err(Error::InvalidInput(format!(
                "{NAME} replay span [{span_start},{span_end}) does not continue cursor {} of {replay_end}",
                state.position()
            )));
        }
        let ids = replay_journal_span(prompt_ids, &state.generated_ids, span_start, span_end)?;
        let complete = span_end == replay_end;
        if let Some(drafter) = &self.drafter {
            // The journal's token at `replay_end` is the pending one.
            let next =
                replay_journal_span(prompt_ids, &state.generated_ids, span_end, span_end + 1)?;
            let (_, draft) =
                self.head_span(drafter, &ids, state, Following::Token(next[0]), complete)?;
            if complete {
                state.draft = draft;
            }
        } else {
            self.forward_span(&ids, state, false)?;
        }
        if complete {
            state.replay_end = None;
        }
        Ok(complete)
    }

    fn finish(
        &self,
        state: &mut ChatDecodeState,
        mut delta: String,
        committed: usize,
    ) -> Result<ChatDecodeStep> {
        state.finished = true;
        delta.push_str(&state.reply.finish(&self.tokenizer)?);
        Ok(ChatDecodeStep {
            delta,
            text: state.reply.text.trim().to_string(),
            tokens_generated: state.generated_ids.len(),
            input_tokens_committed: committed,
            finished: true,
        })
    }

    fn check_decodable(state: &ChatDecodeState) -> Result<()> {
        if state.replay_end.is_some() {
            return Err(chat_error("decode cannot run before the replay completes"));
        }
        Ok(())
    }

    pub fn decode_step(&self, state: &mut ChatDecodeState) -> Result<ChatDecodeStep> {
        Self::check_decodable(state)?;
        if let Some(drafter) = &self.drafter {
            state.pending_logprobs.clear();
            return self.head_round(drafter, state, 1);
        }
        if state.finished || state.generated_ids.len() >= state.max_new_tokens {
            return self.finish(state, String::new(), 0);
        }
        let mut committed = 0usize;
        if let Some(token) = state.pending_token.take() {
            match self.forward_span(&[token], state, true) {
                Ok(logits) => state.unconsumed_logits = logits,
                Err(error) => {
                    state.pending_token = Some(token);
                    return Err(error);
                }
            }
            committed = 1;
        }
        self.sample_step(state, committed)
    }

    /// A decode quantum of up to `budget` input tokens: speculative rounds
    /// while the budget lasts when the MTP head is served, else one step.
    pub fn decode_quantum(
        &self,
        state: &mut ChatDecodeState,
        budget: usize,
    ) -> Result<ChatDecodeStep> {
        let Some(drafter) = &self.drafter else {
            return self.decode_step(state);
        };
        Self::check_decodable(state)?;
        state.pending_logprobs.clear();
        let mut budget = budget.max(1);
        let mut delta = String::new();
        let mut committed = 0usize;
        loop {
            let step = self.head_round(drafter, state, budget)?;
            delta.push_str(&step.delta);
            committed += step.input_tokens_committed;
            budget = budget.saturating_sub(step.input_tokens_committed.max(1));
            if step.finished || budget == 0 {
                return Ok(ChatDecodeStep {
                    delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: committed,
                    finished: step.finished,
                });
            }
        }
    }

    /// One round on a load that serves the MTP head, of at most `budget`
    /// input tokens: the first reply token sampled at the prompt's end, or
    /// the pending token and as many drafts as the budget, the token cap
    /// and the reservation leave room for. The state's sampler picks from
    /// each row's logits in turn and the round goes on while its pick is
    /// the next draft, so every emitted token is the sampler's own pick
    /// given the tokens before it, as single steps give (up to a wider
    /// span's summation order in attention).
    fn head_round(
        &self,
        drafter: &Qwen4Drafter,
        state: &mut ChatDecodeState,
        budget: usize,
    ) -> Result<ChatDecodeStep> {
        if state.finished || state.generated_ids.len() >= state.max_new_tokens {
            return self.finish(state, String::new(), 0);
        }
        if let Some((token, raw)) = state.bootstrap.take() {
            return self.after_sample(state, token, raw, 0);
        }
        let drafts = self.propose(drafter, state, budget)?;
        self.verify(drafter, state, drafts)
    }

    /// The head's drafts after the pending token: as many as the budget, the
    /// token cap and the reservation leave room for (a kept draft costs a
    /// generated token and an input token, and the token after the last one
    /// needs room too).
    fn propose(
        &self,
        drafter: &Qwen4Drafter,
        state: &mut ChatDecodeState,
        budget: usize,
    ) -> Result<Vec<u32>> {
        let room = (state.max_new_tokens - state.generated_ids.len())
            .min(budget)
            .min(
                state
                    .kv
                    .capacity_tokens()
                    .saturating_sub(state.kv.context_len()),
            );
        let count = drafter.drafts().min(room.saturating_sub(1));
        match &state.draft {
            Some(first) if count > 0 => drafter.chain(
                &self.text,
                first,
                count,
                &state.seq.positions,
                &mut state.kv,
                self.vocab,
            ),
            _ => Ok(Vec::new()),
        }
    }

    /// Runs the pending token and `drafts` in one pass and keeps the rows
    /// the sampler's picks agree with (see [`Self::head_round`]): the trunk
    /// keeps them and the state after the last, the head writes its rows
    /// for them in the same append, and the last gives the next draft.
    fn verify(
        &self,
        drafter: &Qwen4Drafter,
        state: &mut ChatDecodeState,
        drafts: Vec<u32>,
    ) -> Result<ChatDecodeStep> {
        let pending = state
            .pending_token
            .ok_or_else(|| chat_error("the decode state has no pending token"))?;
        let (generated, cap) = (state.generated_ids.len(), state.max_new_tokens);
        if generated + drafts.len() >= cap {
            return Err(chat_error("more drafts than the token cap leaves room for"));
        }
        let tokens = std::iter::once(pending)
            .chain(drafts.iter().copied())
            .collect::<Vec<_>>();
        let rows = tokens.len();
        let phase = KernelPhase::Step;
        let ChatDecodeState {
            seq, kv, sampler, ..
        } = &mut *state;
        let mut segments = [Segment {
            tokens: &tokens,
            embeds: None,
            state: seq,
            cache: kv,
        }];
        let (picks, draft) =
            self.text
                .run_open(&mut segments, phase, rows > 1, |segments, pass| {
                    let logits =
                        self.text
                            .pass_logits(pass, &(0..rows).collect::<Vec<_>>(), phase)?;
                    let mut picks = Vec::with_capacity(rows);
                    for row in 0..rows {
                        let pick = self.sample_one(sampler, &logits.narrow(0, row, 1)?)?;
                        let token = pick.0;
                        picks.push(pick);
                        let ends =
                            sampler.is_configured_stop(token) || self.turn_ends.contains(&token);
                        if ends || generated + picks.len() >= cap || drafts.get(row) != Some(&token)
                        {
                            break;
                        }
                    }
                    let kept = picks.len();
                    // The head reads the token after each row: the picks for
                    // the rows kept, the drafts (or anything) past them.
                    let after = (0..rows)
                        .map(|row| {
                            picks
                                .get(row)
                                .map(|pick| pick.0)
                                .or_else(|| drafts.get(row).copied())
                                .unwrap_or(pending)
                        })
                        .collect::<Vec<_>>();
                    let mut written = drafter.write(
                        &self.text,
                        segments,
                        pass,
                        &[self.text.embed_rows(&after)?],
                        &[Some(kept - 1)],
                        self.vocab,
                        phase,
                    )?;
                    Ok(((picks, written.pop().flatten()), (rows > 1).then_some(kept)))
                })?;
        let committed = picks.len();
        state.draft = draft;
        if !drafts.is_empty() {
            drafter.record_round(drafts.len(), committed - 1);
        }
        self.apply_picks(state, picks, committed)
    }

    /// [`Self::verify`] with drafts a test chooses.
    #[cfg(test)]
    pub(crate) fn verify_drafts_for_test(
        &self,
        state: &mut ChatDecodeState,
        drafts: Vec<u32>,
    ) -> Result<ChatDecodeStep> {
        let drafter = self
            .drafter
            .as_ref()
            .ok_or_else(|| chat_error("the load does not serve the MTP head"))?;
        state.pending_logprobs.clear();
        self.verify(drafter, state, drafts)
    }

    /// Gives a round's picks to the reply in order; `committed` input
    /// tokens were run to get them.
    fn apply_picks(
        &self,
        state: &mut ChatDecodeState,
        picks: Vec<Sampled>,
        committed: usize,
    ) -> Result<ChatDecodeStep> {
        let mut delta = String::new();
        for (token, raw) in picks {
            state.pending_token = None;
            match self.take_token(state, token, raw)? {
                Taken::Stop => return self.finish(state, delta, committed),
                Taken::Ended(text) => {
                    delta.push_str(&text);
                    return self.finish(state, delta, committed);
                }
                Taken::Next(text) => {
                    delta.push_str(&text);
                    if state.generated_ids.len() >= state.max_new_tokens {
                        return self.finish(state, delta, committed);
                    }
                }
            }
        }
        Ok(ChatDecodeStep {
            delta,
            text: String::new(),
            tokens_generated: state.generated_ids.len(),
            input_tokens_committed: committed,
            finished: false,
        })
    }

    /// Samples the next token from the state's unconsumed logits and
    /// advances the reply; `committed` input tokens were run to get them.
    fn sample_step(&self, state: &mut ChatDecodeState, committed: usize) -> Result<ChatDecodeStep> {
        let logits = state
            .unconsumed_logits
            .take()
            .ok_or_else(|| chat_error("the decode state has no logits to sample"))?;
        state.pending_logprobs.clear();
        let mut samplers = [&mut state.sampler];
        let sampled = sample_chat_rows(&mut samplers, &logits.unsqueeze(0)?, self.vocab)?;
        let (token, raw) = sampled
            .into_iter()
            .next()
            .ok_or_else(|| chat_error("the sampler returned no token"))?;
        self.after_sample(state, token, raw, committed)
    }

    fn after_sample(
        &self,
        state: &mut ChatDecodeState,
        token: u32,
        raw: Option<RawTokenLogprobs>,
        committed: usize,
    ) -> Result<ChatDecodeStep> {
        match self.take_token(state, token, raw)? {
            Taken::Stop => self.finish(state, String::new(), committed),
            Taken::Ended(delta) => self.finish(state, delta, committed),
            Taken::Next(delta) if state.generated_ids.len() >= state.max_new_tokens => {
                self.finish(state, delta, committed)
            }
            Taken::Next(delta) => Ok(ChatDecodeStep {
                delta,
                text: String::new(),
                tokens_generated: state.generated_ids.len(),
                input_tokens_committed: committed,
                finished: false,
            }),
        }
    }

    /// Gives a sampled token to the reply. A token the reply keeps is
    /// generated and becomes the pending token (the next one the model
    /// runs); one that stops or ends the reply is not. The token cap is the
    /// caller's.
    fn take_token(
        &self,
        state: &mut ChatDecodeState,
        next: u32,
        raw: Option<RawTokenLogprobs>,
    ) -> Result<Taken> {
        if next as usize >= self.vocab {
            return Err(chat_error(format!(
                "sampled token {next} is outside the vocabulary"
            )));
        }
        if state.sampler.is_configured_stop(next) {
            return Ok(Taken::Stop);
        }
        let delta = state.reply.push(&self.tokenizer, &self.turn_ends, next)?;
        if state.reply.ended {
            return Ok(Taken::Ended(delta));
        }
        state.generated_ids.push(next);
        state.pending_token = Some(next);
        if let Some(raw) = raw.filter(|_| state.sampler.wants_logprobs()) {
            state
                .pending_logprobs
                .push(resolve_token_logprob(&self.tokenizer, &raw)?);
        }
        Ok(Taken::Next(delta))
    }

    /// One decode step of every row in one trunk pass. A row's result does
    /// not depend on the others.
    pub fn decode_step_batch(
        &self,
        states: &mut [&mut ChatDecodeState],
    ) -> Result<Vec<ChatDecodeStep>> {
        if states.iter().any(|state| {
            state.finished
                || state.generated_ids.len() >= state.max_new_tokens
                || state.unconsumed_logits.is_some()
                || state.pending_token.is_none()
                || state.replay_end.is_some()
        }) {
            return Err(Error::InvalidInput(format!(
                "{NAME} continuous batch contains a non-decodable state"
            )));
        }
        if states.len() == 1 {
            return Ok(vec![self.decode_step(states[0])?]);
        }
        if let Some(drafter) = &self.drafter {
            return self.decode_rows_with_head(drafter, states);
        }
        let started = std::time::Instant::now();
        let tokens = states
            .iter()
            .map(|state| [state.pending_token.unwrap_or_default()])
            .collect::<Vec<_>>();
        let logits = {
            let mut segments = states
                .iter_mut()
                .zip(&tokens)
                .map(|(state, token)| {
                    let state = &mut **state;
                    Segment {
                        tokens: token,
                        embeds: None,
                        state: &mut state.seq,
                        cache: &mut state.kv,
                    }
                })
                .collect::<Vec<_>>();
            self.text
                .forward(&mut segments, KernelPhase::Step, Logits::Last)?
                .ok_or_else(|| chat_error("the batch step returned no logits"))?
        };
        let forwarded = started.elapsed();
        for state in states.iter_mut() {
            state.pending_token = None;
            state.pending_logprobs.clear();
        }
        let sampled = {
            let mut samplers = states
                .iter_mut()
                .map(|state| &mut state.sampler)
                .collect::<Vec<_>>();
            sample_chat_rows(&mut samplers, &logits, self.vocab)?
        };
        let sampled_at = started.elapsed();
        let steps = states
            .iter_mut()
            .zip(sampled)
            .map(|(state, (token, raw))| self.after_sample(state, token, raw, 1))
            .collect::<Result<Vec<_>>>()?;
        let done = started.elapsed();
        let timing = &self.batch_timing;
        let micros = |d: std::time::Duration| d.as_micros() as u64;
        timing.steps.fetch_add(1, Ordering::Relaxed);
        timing.rows.fetch_add(steps.len() as u64, Ordering::Relaxed);
        timing
            .forward_micros
            .fetch_add(micros(forwarded), Ordering::Relaxed);
        timing
            .sample_micros
            .fetch_add(micros(sampled_at - forwarded), Ordering::Relaxed);
        timing
            .after_micros
            .fetch_add(micros(done - sampled_at), Ordering::Relaxed);
        Ok(steps)
    }

    /// [`Self::decode_step_batch`] on a load that serves the MTP head: every
    /// row samples before the pass commits, and the head writes each row's
    /// row reading its pick, which leaves the row's next draft.
    fn decode_rows_with_head(
        &self,
        drafter: &Qwen4Drafter,
        states: &mut [&mut ChatDecodeState],
    ) -> Result<Vec<ChatDecodeStep>> {
        let tokens = states
            .iter()
            .map(|state| [state.pending_token.unwrap_or_default()])
            .collect::<Vec<_>>();
        let phase = KernelPhase::Step;
        let (sampled, drafts) = {
            let (mut segments, mut samplers): (Vec<_>, Vec<_>) = states
                .iter_mut()
                .zip(&tokens)
                .map(|(state, token)| {
                    let ChatDecodeState {
                        seq, kv, sampler, ..
                    } = &mut **state;
                    let segment = Segment {
                        tokens: token,
                        embeds: None,
                        state: seq,
                        cache: kv,
                    };
                    (segment, sampler)
                })
                .unzip();
            let rows = (0..segments.len()).collect::<Vec<_>>();
            self.text
                .run_open(&mut segments, phase, false, |segments, pass| {
                    let logits = self.text.pass_logits(pass, &rows, phase)?;
                    let sampled = sample_chat_rows(&mut samplers, &logits, self.vocab)?;
                    let picks = sampled.iter().map(|(token, _)| *token).collect::<Vec<_>>();
                    let hidden = self.config.hidden;
                    let embeds = self.text.embed_rows(&picks)?;
                    let embeds = embeds
                        .chunks(hidden)
                        .map(<[f32]>::to_vec)
                        .collect::<Vec<_>>();
                    let drafts = drafter.write(
                        &self.text,
                        segments,
                        pass,
                        &embeds,
                        &vec![Some(0); rows.len()],
                        self.vocab,
                        phase,
                    )?;
                    Ok(((sampled, drafts), None))
                })?
        };
        for state in states.iter_mut() {
            state.pending_token = None;
            state.pending_logprobs.clear();
        }
        states
            .iter_mut()
            .zip(sampled)
            .zip(drafts)
            .map(|((state, (token, raw)), draft)| {
                state.draft = draft;
                self.after_sample(state, token, raw, 1)
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
