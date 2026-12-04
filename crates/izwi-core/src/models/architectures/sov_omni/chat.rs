//! SOV-Omni-1-Mini as a served chat model: prompt, audio, sampling and reply
//! text around the decoder, on engine-owned state.
//!
//! A sequence's keys and values live in the engine's paged caches: one for
//! the full-attention layers and one for the sliding-window layers
//! (`decoder::state`). The decoder runs a span at a time: a prompt span
//! during prefill, one token per decode step, and commits the span's keys
//! and values itself.
//!
//! Audio reaches the decoder as embeddings in the place of prompt tokens. A
//! prompt names each of those places by an id past the vocabulary that is
//! derived from the clip ([`slot_ids`]), so two prompts have the same tokens
//! only where they carry the same audio, and anything that compares prompts
//! by their tokens (the engine's prefix sharing) is right about audio
//! without knowing of it.

use std::path::Path;
use std::sync::Arc;

use candle_core::Tensor;
use sha2::{Digest, Sha256};

use super::audio::{ClipDigest, OmniClip, MAX_CLIPS, MAX_CLIP_SECONDS};
use super::decoder::state::{decoder_state_contract, kv_state_dtype, OmniCaches};
use super::decoder::SpanRow;
use super::model::{SovOmniModel, SpanAudio};
use super::prompt::{forced_call, json_reply, render_prompt, ForcedCall, ReplyOpening};
use super::reply::{OmniReply, OmniReplyTokens};
use super::MAX_CONTEXT_TOKENS;
use crate::backends::kv::KvWriteBatchCompletion;
use crate::backends::{BackendKind, DeviceProfile};
use crate::error::{Error, Result};
use crate::kv::{InferenceStateCapability, InferenceStateContractProvider};
use crate::model::ModelVariant;
use crate::models::shared::attention::paged::default_kv_page_size;
use crate::models::shared::attention::physical::PhysicalPagedKvCache;
use crate::models::shared::chat::{
    replay_journal_span, ChatGenerationConfig, ChatMediaInput, ChatMediaKind, ChatMessage,
};
use crate::models::shared::media::{
    encoded_media_budget_within, fetch_media_bytes_within, MediaResourceEstimate,
    MAX_ENCODED_AUDIO_BYTES,
};
use crate::models::shared::sampling::{resolve_token_logprob, sample_chat_rows, ChatSampler};
use crate::tokenizer::Tokenizer;

const NAME: &str = "SOV-Omni-1-Mini";

fn chat_error(message: impl std::fmt::Display) -> Error {
    Error::InferenceError(format!("SOV-Omni chat: {message}"))
}

/// Host bytes one clip may need while it is decoded and prepared: its
/// samples at the source rate, at the model's rate, and its features, for a
/// clip of [`MAX_CLIP_SECONDS`].
const MAX_CLIP_HOST_BYTES: u64 = 560 << 20;
/// Decoded bytes per encoded byte a compressed clip may reach.
const DECODED_PER_ENCODED: u64 = 16;
/// Device bytes the audio tower works in while a request's clips are
/// encoded: the largest encoder batch's attention scores and activations.
const AUDIO_WORKSPACE_BYTES: u64 = 2 << 30;

/// Host and device bytes a request's clips need while its prompt is
/// prepared. Rejects more than [`MAX_CLIPS`], anything that is not audio,
/// and an empty source.
pub fn media_resource_estimate(media_inputs: &[ChatMediaInput]) -> Result<MediaResourceEstimate> {
    if media_inputs.len() > MAX_CLIPS {
        return Err(Error::InvalidInput(format!(
            "{NAME} takes at most {MAX_CLIPS} audio clips per request, not {}",
            media_inputs.len()
        )));
    }
    let mut host_bytes = 0u64;
    for media in media_inputs {
        if media.kind != ChatMediaKind::Audio {
            return Err(Error::InvalidInput(format!(
                "{NAME} takes text and audio; it does not take images or video"
            )));
        }
        if media.source.trim().is_empty() {
            return Err(Error::InvalidInput(format!(
                "{NAME} audio source cannot be empty"
            )));
        }
        let encoded = encoded_media_budget_within(&media.source, MAX_ENCODED_AUDIO_BYTES)?;
        host_bytes = host_bytes.saturating_add(encoded).saturating_add(
            encoded
                .saturating_mul(DECODED_PER_ENCODED)
                .min(MAX_CLIP_HOST_BYTES),
        );
    }
    Ok(MediaResourceEstimate {
        host_bytes,
        backend_tensor_bytes: if media_inputs.is_empty() {
            0
        } else {
            AUDIO_WORKSPACE_BYTES
        },
    })
}

/// Slot ids end below this, so they stay positive wherever an id is held in
/// 32 signed bits.
const SLOT_ID_END: u32 = 1 << 31;

/// The prompt ids of a clip's `tokens` audio slots: each is past the
/// vocabulary and a function of the clip and the slot's place in it, so a
/// run of them matches another prompt's only where the audio is the same
/// (up to a 32-bit collision per slot).
pub fn slot_ids(digest: &ClipDigest, tokens: usize, vocab: usize) -> Result<Vec<u32>> {
    let vocab = u32::try_from(vocab)
        .ok()
        .filter(|vocab| *vocab < SLOT_ID_END)
        .ok_or_else(|| chat_error("the vocabulary leaves no ids for audio slots"))?;
    let span = SLOT_ID_END - vocab;
    Ok((0..tokens as u64)
        .map(|slot| {
            let mut hasher = Sha256::new();
            hasher.update(b"izwi.sov_omni.slot.v1");
            hasher.update(digest);
            hasher.update(slot.to_le_bytes());
            let hash = hasher.finalize();
            let value = u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]);
            vocab + value % span
        })
        .collect())
}

/// A prompt that carries audio: its tokens, with one slot id per audio
/// embedding, and the embeddings that take the slots' place. The embeddings
/// are on the host (`[slots, hidden]`) so a suspended session holds no
/// device memory for them.
#[derive(Debug, Clone)]
pub struct SovOmniPreparedPrompt {
    prompt_ids: Vec<u32>,
    audio_features: Tensor,
    /// Tokens the conversation's next turn renders again, when prompts
    /// share prefixes.
    history_boundary: Option<usize>,
}

impl SovOmniPreparedPrompt {
    pub fn prompt_ids(&self) -> &[u32] {
        &self.prompt_ids
    }

    pub fn history_boundary(&self) -> Option<usize> {
        self.history_boundary
    }

    #[cfg(test)]
    pub(crate) fn audio_features_for_test(&self) -> &Tensor {
        &self.audio_features
    }

    /// Audio embeddings in the prompt.
    pub fn audio_tokens(&self) -> usize {
        self.audio_features.dim(0).unwrap_or(0)
    }
}

pub struct ChatDecodeState {
    physical_kv: OmniCaches,
    /// Logits of the last prefilled token, `[vocab]`, not sampled yet.
    unconsumed_logits: Option<Tensor>,
    pending_token: Option<u32>,
    generated_ids: Vec<u32>,
    sampler: ChatSampler,
    reply: OmniReply,
    max_new_tokens: usize,
    finished: bool,
    /// Tokens the decoder has consumed.
    position: usize,
    /// Scheduler-visible prompt cursor.
    prefill_progress: usize,
    /// Cache length a capacity replay is rebuilding.
    replay_end: Option<usize>,
    /// Logprob entries of the current decode step, drained by the registry.
    pub(crate) pending_logprobs: Vec<crate::engine::TokenLogprob>,
    /// Embeddings of the prompt's audio slots, on the host.
    audio_features: Option<Tensor>,
}

pub(crate) struct ChatDecodeCheckpoint {
    physical_kv: OmniCaches,
    unconsumed_logits: Option<Tensor>,
    pending_token: Option<u32>,
    generated_ids: Vec<u32>,
    sampler: ChatSampler,
    reply: OmniReply,
    finished: bool,
    position: usize,
    prefill_progress: usize,
}

/// CPU continuation record of a session released for capacity. It owns no
/// device tensors (a prompt's audio embeddings are host memory); the
/// released state is rebuilt by replaying the prompt and every generated
/// token but the pending one.
#[derive(Clone)]
pub(crate) struct ChatReplayCheckpoint {
    replay_tokens: usize,
    pending_token: u32,
    prefill_progress: usize,
    generated_ids: Vec<u32>,
    sampler: ChatSampler,
    reply: OmniReply,
    max_new_tokens: usize,
    audio_features: Option<Tensor>,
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

/// The two caches of a sequence from the engine's reservations: the
/// full-attention domain's and the sliding-window domain's.
pub(crate) fn caches(
    full: PhysicalPagedKvCache,
    windowed: Option<PhysicalPagedKvCache>,
) -> Result<OmniCaches> {
    let windowed = windowed
        .ok_or_else(|| chat_error("a reservation has no cache for the sliding-window layers"))?;
    OmniCaches::new(full, windowed)
}

impl ChatDecodeState {
    pub(crate) fn prefill_progress(&self) -> usize {
        self.prefill_progress
    }

    pub(crate) fn replay_tokens(&self) -> Option<usize> {
        self.replay_end
    }

    pub(crate) fn replay_checkpoint(&self) -> Result<ChatReplayCheckpoint> {
        let replay_tokens = self.replay_end.unwrap_or(self.position);
        let pending_token = self.pending_token.filter(|_| {
            !self.finished
                && self.unconsumed_logits.is_none()
                && replay_tokens + 1 == self.prefill_progress + self.generated_ids.len()
        });
        let Some(pending_token) = pending_token else {
            return Err(Error::InvalidInput(
                "a SOV-Omni session suspends only between decode quanta".into(),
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
            audio_features: self.audio_features.clone(),
        })
    }

    fn continues(&self, cache: &OmniCaches) -> Result<()> {
        if !self.physical_kv.continued_by(cache) {
            return Err(chat_error(
                "a managed reservation does not continue the session",
            ));
        }
        Ok(())
    }

    /// Takes the next quantum's reservation.
    pub(crate) fn begin_managed_quantum(
        &mut self,
        cache: PhysicalPagedKvCache,
        windowed: Option<PhysicalPagedKvCache>,
    ) -> Result<ChatDecodeCheckpoint> {
        let cache = caches(cache, windowed)?;
        self.continues(&cache)?;
        Ok(ChatDecodeCheckpoint {
            physical_kv: std::mem::replace(&mut self.physical_kv, cache),
            unconsumed_logits: self.unconsumed_logits.clone(),
            pending_token: self.pending_token,
            generated_ids: self.generated_ids.clone(),
            sampler: self.sampler.clone(),
            reply: self.reply.clone(),
            finished: self.finished,
            position: self.position,
            prefill_progress: self.prefill_progress,
        })
    }

    pub(crate) fn install_managed_reservation(
        &mut self,
        cache: PhysicalPagedKvCache,
        windowed: Option<PhysicalPagedKvCache>,
    ) -> Result<()> {
        let cache = caches(cache, windowed)?;
        self.continues(&cache)?;
        self.physical_kv = cache;
        Ok(())
    }

    pub(crate) fn rollback_managed_quantum(&mut self, checkpoint: ChatDecodeCheckpoint) {
        self.physical_kv = checkpoint.physical_kv;
        self.unconsumed_logits = checkpoint.unconsumed_logits;
        self.pending_token = checkpoint.pending_token;
        self.generated_ids = checkpoint.generated_ids;
        self.sampler = checkpoint.sampler;
        self.reply = checkpoint.reply;
        self.finished = checkpoint.finished;
        self.position = checkpoint.position;
        self.prefill_progress = checkpoint.prefill_progress;
    }

    pub(crate) fn take_physical_write_completions(&mut self) -> Vec<Arc<KvWriteBatchCompletion>> {
        self.physical_kv.take_completed_writes()
    }

    #[cfg(test)]
    pub(crate) fn unconsumed_logits_for_test(&self) -> Option<&Tensor> {
        self.unconsumed_logits.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn generated_ids_for_test(&self) -> &[u32] {
        &self.generated_ids
    }

    #[cfg(test)]
    pub(crate) fn finished_for_test(&self) -> bool {
        self.finished
    }

    /// The reservations the engine would hand back for the next quantum.
    #[cfg(test)]
    pub(crate) fn cache_views_for_test(&self) -> (PhysicalPagedKvCache, PhysicalPagedKvCache) {
        let view = |cache: &PhysicalPagedKvCache| {
            PhysicalPagedKvCache::new(
                cache.arena().clone(),
                cache
                    .arena()
                    .config()
                    .layers
                    .iter()
                    .map(|layer| layer.binding)
                    .collect(),
                cache.blocks.clone(),
                cache.context_len(),
            )
            .unwrap()
        };
        (
            view(self.physical_kv.full()),
            view(self.physical_kv.windowed()),
        )
    }
}

pub struct SovOmniChatModel {
    variant: ModelVariant,
    device: DeviceProfile,
    model: SovOmniModel,
    tokenizer: Tokenizer,
    /// The tokenizer as the sampler's grammar takes it, shared by requests.
    grammar_tokenizer: Arc<Tokenizer>,
    reply_tokens: OmniReplyTokens,
    /// Ids the sampler may pick: the decoder's rows the tokenizer names.
    vocab: usize,
    /// Added to the logits of a reply held to a grammar, `[vocab]`: minus
    /// infinity at every control token but the ends of a turn. The grammar
    /// reads a token by its text, and a control token has none, so it
    /// would pass anywhere; this reply prints control tokens.
    control_ban: Tensor,
    /// Added while a JSON reply's value is not whole, `[vocab]`: minus
    /// infinity at the ends of a turn. Asked for JSON, the model's first
    /// choice is a code fence the grammar refuses; without this its next
    /// was to end the turn with nothing written.
    end_ban: Tensor,
    /// Added to a JSON reply's first token, `[vocab]`: minus infinity at
    /// every token that does not open an object. The shared grammar takes
    /// any JSON value, and refused its code fence the model wrote the fence
    /// inside a string. Built by the first such reply.
    object_ban: std::sync::OnceLock<Tensor>,
    max_context_tokens: usize,
    /// Whether prompts share committed prefixes (set at load from the
    /// catalog's prefix-reuse cell and the operator's setting).
    prefix_caching: bool,
}

impl InferenceStateContractProvider for SovOmniChatModel {
    fn inference_state_contract(&self) -> Result<InferenceStateCapability> {
        Ok(InferenceStateCapability::Managed(decoder_state_contract(
            &self.model.config().decoder,
            kv_state_dtype(self.device_kind()),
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

impl SovOmniChatModel {
    /// Loads the model for serving: CUDA only.
    pub fn load(model_dir: &Path, variant: ModelVariant, device: DeviceProfile) -> Result<Self> {
        let model = SovOmniModel::load(model_dir, &device)?;
        Self::from_model(model_dir, variant, device, model)
    }

    /// Loads a synthetic checkpoint on the CPU, the test reference.
    #[cfg(test)]
    pub(crate) fn load_reference_for_test(model_dir: &Path) -> Result<Self> {
        let device = DeviceProfile::cpu();
        let model = SovOmniModel::load_on(model_dir, &device.device)?;
        Self::from_model(model_dir, ModelVariant::SovOmni1Mini, device, model)
    }

    /// Loads the checkpoint at `model_dir` on `device` without the serving
    /// gate, for the real-checkpoint parity test.
    #[cfg(test)]
    pub(crate) fn load_on_for_test(model_dir: &Path, device: &candle_core::Device) -> Result<Self> {
        let model = SovOmniModel::load_on(model_dir, device)?;
        let mut profile = DeviceProfile::cpu();
        profile.device = device.clone();
        if device.is_cuda() {
            profile.kind = crate::backends::DeviceKind::Cuda;
        }
        Self::from_model(model_dir, ModelVariant::SovOmni1Mini, profile, model)
    }

    #[cfg(test)]
    pub(crate) fn tokenizer_for_test(&self) -> &Tokenizer {
        &self.tokenizer
    }

    #[cfg(test)]
    pub(crate) fn reply_opening_for_test(
        &self,
        prompt_ids: &[u32],
        config: &ChatGenerationConfig,
    ) -> ReplyOpening {
        self.reply_opening(prompt_ids, config)
    }

    fn from_model(
        model_dir: &Path,
        variant: ModelVariant,
        device: DeviceProfile,
        model: SovOmniModel,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_path_requiring_tokenizer_json(model_dir)?;
        let config = model.config();
        let reply_tokens = OmniReplyTokens::load(&tokenizer, &config.eos_token_ids)?;
        let audio_token = super::prompt::special_id(
            &tokenizer,
            crate::models::shared::chat::CHAT_AUDIO_PLACEHOLDER,
        )?;
        if audio_token != config.audio_token_id {
            return Err(Error::ModelLoadError(format!(
                "SOV-Omni: the tokenizer's audio token is {audio_token}, the config's {}",
                config.audio_token_id
            )));
        }
        let vocab = config.decoder.vocab.min(tokenizer.vocab_size());
        let max_context_tokens = MAX_CONTEXT_TOKENS;
        let ban = (0..config.decoder.vocab as u32)
            .map(|id| {
                let ends_turn = id == reply_tokens.turn_end || reply_tokens.eos.contains(&id);
                if (id as usize) < vocab && tokenizer.skips_special_token(id) && !ends_turn {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let control_ban = Tensor::from_vec(ban, config.decoder.vocab, model.device())?;
        let ends = (0..config.decoder.vocab as u32)
            .map(|id| {
                if id == reply_tokens.turn_end || reply_tokens.eos.contains(&id) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let end_ban = Tensor::from_vec(ends, config.decoder.vocab, model.device())?;
        Ok(Self {
            variant,
            device,
            grammar_tokenizer: Arc::new(tokenizer.clone()),
            tokenizer,
            reply_tokens,
            vocab,
            control_ban,
            end_ban,
            object_ban: std::sync::OnceLock::new(),
            max_context_tokens,
            prefix_caching: false,
            model,
        })
    }

    /// Share prompt prefixes across requests.
    pub(crate) fn set_prefix_caching(&mut self, enabled: bool) {
        self.prefix_caching = enabled;
    }

    pub(crate) fn prefix_caching(&self) -> bool {
        self.prefix_caching
    }

    /// Tokens of a rendered prompt that the conversation's next turn renders
    /// again: everything before the last turn it opens, which is the
    /// model's own. What the prompt writes into that turn (an empty thought
    /// channel, the opening of a forced tool call) the next prompt does not
    /// have.
    pub(crate) fn history_boundary(&self, prompt_ids: &[u32]) -> Option<usize> {
        prompt_ids
            .iter()
            .rposition(|id| *id == self.reply_tokens.turn_start)
            .filter(|boundary| *boundary > 0)
    }

    pub fn variant(&self) -> ModelVariant {
        self.variant
    }

    pub fn model(&self) -> &SovOmniModel {
        &self.model
    }

    /// A model whose replies never end on a token, so a test on random
    /// weights generates as many tokens as it asks for.
    #[cfg(test)]
    pub(crate) fn without_turn_end_for_test(mut self) -> Self {
        let never = u32::MAX;
        self.reply_tokens.turn_start = never;
        self.reply_tokens.turn_end = never;
        self.reply_tokens.response_open = never;
        self.reply_tokens.channel_open = never;
        self.reply_tokens.channel_close = never;
        self.reply_tokens.call_open = never;
        self.reply_tokens.call_close = never;
        self.reply_tokens.eos.clear();
        self
    }

    pub fn device_kind(&self) -> BackendKind {
        BackendKind::from(self.device.kind)
    }

    pub fn max_context_tokens(&self) -> Result<usize> {
        Ok(self.max_context_tokens)
    }

    pub fn runtime_device_kind(&self) -> String {
        format!("{:?}", self.device.kind).to_ascii_lowercase()
    }

    pub fn runtime_compute_dtype(&self) -> Option<String> {
        Some(format!("{:?}", self.model.dtype()).to_ascii_lowercase())
    }

    pub fn runtime_diagnostics(&self) -> serde_json::Value {
        let config = self.model.config();
        serde_json::json!({
            "family": "sov_omni_chat",
            "decoder_layers": config.decoder.layers(),
            "prefix_sharing": self.prefix_caching,
            "max_context_tokens": self.max_context_tokens,
            "max_clips": MAX_CLIPS,
            "max_clip_seconds": MAX_CLIP_SECONDS,
            "model": self.model.diagnostics(),
        })
    }

    pub fn supports_incremental_decode(&self) -> bool {
        true
    }

    /// A continuous batch's rows run in one pass.
    pub fn supports_continuous_decode_batch(&self) -> bool {
        true
    }

    /// Tokens a decode quantum takes.
    pub fn preferred_decode_tokens(&self) -> usize {
        1
    }

    /// Prefill span. The decoder is dense, so a long span is one set of
    /// wide products; the span is bounded so that other sequences' decode
    /// steps are not held behind a whole long prompt.
    pub fn preferred_prefill_tokens(&self) -> usize {
        match self.device_kind() {
            BackendKind::Cpu => 64,
            BackendKind::Metal | BackendKind::Cuda => 512,
        }
    }

    /// Live activations of one prefill token.
    pub(crate) fn prefill_workspace_per_token_bytes(&self) -> u64 {
        self.model.decoder().workspace_per_token_bytes()
    }

    /// One decode row: a token's activations and its logits row.
    pub fn continuous_decode_batch_workspace_per_row_bytes(&self) -> Result<u64> {
        Ok(self.prefill_workspace_per_token_bytes() + self.model.config().decoder.vocab as u64 * 4)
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

    pub fn prompt_token_ids(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
    ) -> Result<Vec<u32>> {
        if !config.request.media_inputs.is_empty() {
            return Err(Error::InvalidInput(
                "a SOV-Omni prompt with audio is prepared with its audio".to_string(),
            ));
        }
        let (prompt, _) = render_prompt(messages, &config.request, json_reply(config), false)?;
        prompt.encode(&self.tokenizer, &[])
    }

    /// Hashes one clip's samples (mono, at the model's rate) and extracts
    /// its features.
    pub fn prepare_clip(&self, samples: &[f32]) -> Result<OmniClip> {
        self.model.tower().prepare_clip(samples)
    }

    /// Renders a conversation whose user turns carry `clips` in order (one
    /// per audio placeholder), encodes the clips and seals both.
    pub fn prepare_prompt_with_clips(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
        clips: &[OmniClip],
    ) -> Result<SovOmniPreparedPrompt> {
        if clips.is_empty() || clips.len() > MAX_CLIPS {
            return Err(Error::InvalidInput(format!(
                "{NAME} takes 1 to {MAX_CLIPS} audio clips per request, not {}",
                clips.len()
            )));
        }
        let (prompt, _) = render_prompt(messages, &config.request, json_reply(config), true)?;
        let vocab = self.model.config().decoder.vocab;
        let slots = clips
            .iter()
            .map(|clip| slot_ids(&clip.digest, clip.tokens(), vocab))
            .collect::<Result<Vec<_>>>()?;
        let prompt_ids = prompt.encode(&self.tokenizer, &slots)?;
        // The prompt's length is known before any clip is encoded.
        self.check_context(prompt_ids.len())?;
        let features = self
            .model
            .tower()
            .embed(&clips.iter().collect::<Vec<_>>())?;
        let audio_features = Tensor::cat(&features, 0)?;
        let in_prompt = self.model.audio_slots(&prompt_ids);
        if in_prompt != audio_features.dim(0)? {
            return Err(chat_error(format!(
                "the prompt has {in_prompt} audio slots for {} audio embeddings",
                audio_features.dim(0)?
            )));
        }
        Ok(SovOmniPreparedPrompt {
            history_boundary: self
                .prefix_caching
                .then(|| self.history_boundary(&prompt_ids))
                .flatten(),
            prompt_ids,
            audio_features,
        })
    }

    /// The prompt of a request with audio: fetches and decodes each clip,
    /// brings it to the model's rate, and seals the tokens with the audio
    /// embeddings.
    pub fn prepare_prompt(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
    ) -> Result<SovOmniPreparedPrompt> {
        media_resource_estimate(&config.request.media_inputs)?;
        let rate = self.model.tower().sample_rate() as u32;
        let clips = config
            .request
            .media_inputs
            .iter()
            .map(|media| {
                let bytes = fetch_media_bytes_within(&media.source, MAX_ENCODED_AUDIO_BYTES)?;
                // A clip that is not a sound file is the request's fault.
                let (samples, source_rate) = crate::audio::decode_audio_bytes_to_mono(&bytes)
                    .map_err(|_| {
                        Error::InvalidInput(format!(
                            "an audio clip could not be decoded; {NAME} takes WAV, MP3, FLAC, \
                             AAC/M4A and Ogg audio"
                        ))
                    })?;
                drop(bytes);
                let seconds = samples.len() as f32 / source_rate.max(1) as f32;
                if seconds > MAX_CLIP_SECONDS {
                    return Err(Error::InvalidInput(format!(
                        "an audio clip is {seconds:.0} s; {NAME} takes at most {MAX_CLIP_SECONDS:.0} s per clip"
                    )));
                }
                let samples = if source_rate == rate {
                    samples
                } else {
                    crate::audio::resample_mono_high_quality(
                        &samples,
                        source_rate,
                        rate,
                    )?
                };
                self.prepare_clip(&samples)
            })
            .collect::<Result<Vec<_>>>()?;
        self.prepare_prompt_with_clips(messages, config, &clips)
    }

    /// What a span of the journal (`prompt_ids`, then generated tokens)
    /// needs of the prompt's audio embeddings.
    fn span_audio<'a>(
        &self,
        features: Option<&'a Tensor>,
        prompt_ids: &[u32],
        span_start: usize,
        span_end: usize,
    ) -> Option<SpanAudio<'a>> {
        let features = features?;
        let before = span_start.min(prompt_ids.len());
        Some(SpanAudio {
            features,
            used: self.model.audio_slots(&prompt_ids[..before]),
            prompt: span_end.min(prompt_ids.len()).saturating_sub(span_start),
        })
    }

    /// Runs `tokens` at positions `start..` and commits their keys and
    /// values. Returns the last token's logits (`[vocab]`) when asked.
    fn forward_span(
        &self,
        tokens: &[u32],
        start: usize,
        cache: &mut OmniCaches,
        want_logits: bool,
        audio: Option<SpanAudio<'_>>,
    ) -> Result<Option<Tensor>> {
        if tokens.is_empty() || cache.context_len() != start {
            return Err(chat_error(format!(
                "a span at {start} does not continue the cache ({} tokens)",
                cache.context_len()
            )));
        }
        let embeds = self.model.embed_span(tokens, audio)?;
        let hidden = self.model.forward_span(embeds, cache)?;
        if !want_logits {
            return Ok(None);
        }
        Ok(Some(self.model.decoder().logits(&hidden)?.squeeze(0)?))
    }

    /// Where the prompt leaves the model's turn (`prompt::render_prompt`
    /// decides it; a state is started from the tokens alone): inside a
    /// forced call, inside a thought channel the prompt opened, or at the
    /// start of the answer.
    fn reply_opening(&self, prompt_ids: &[u32], config: &ChatGenerationConfig) -> ReplyOpening {
        match forced_call(&config.request) {
            Some(ForcedCall::Named(_)) => return ReplyOpening::CallArguments,
            Some(ForcedCall::Any) => return ReplyOpening::CallName,
            None => {}
        }
        let t = &self.reply_tokens;
        let last = prompt_ids
            .iter()
            .rev()
            .find(|id| [t.channel_open, t.channel_close, t.turn_start, t.turn_end].contains(*id));
        if last == Some(&t.channel_open) {
            ReplyOpening::Thought
        } else {
            ReplyOpening::Answer
        }
    }

    fn new_state(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: OmniCaches,
    ) -> Result<ChatDecodeState> {
        let attached = cache.context_len();
        // A JSON reply is held to one object by the shared machine; a forced
        // tool call comes first and is opened by the prompt instead.
        let mut sampling = config.clone();
        sampling.constrain_json_object = json_reply(config);
        // The end of the turn first (the grammar's end of sequence), then
        // the checkpoint's other stop tokens.
        let mut turn_ends = vec![self.reply_tokens.turn_end];
        turn_ends.extend(
            self.reply_tokens
                .eos
                .iter()
                .copied()
                .filter(|id| *id != self.reply_tokens.turn_end),
        );
        // An audio slot's id is no token the model can repeat.
        let history = prompt_ids
            .iter()
            .copied()
            .filter(|id| !self.model.is_audio_slot(*id))
            .collect::<Vec<_>>();
        Ok(ChatDecodeState {
            physical_kv: cache,
            unconsumed_logits: None,
            pending_token: None,
            generated_ids: Vec::new(),
            sampler: ChatSampler::new(sampling, &history)
                .with_json_object_constraint(self.grammar_tokenizer.clone(), turn_ends),
            reply: OmniReply::new(
                self.reply_tokens.clone(),
                self.reply_opening(prompt_ids, config),
            ),
            max_new_tokens: max_new_tokens.max(1),
            finished: false,
            position: attached,
            prefill_progress: attached,
            replay_end: None,
            pending_logprobs: Vec::new(),
            audio_features: None,
        })
    }

    /// [`Self::begin_resumable_prefill_managed`] for a prompt with audio.
    /// The prompt's slot ids name its audio, so it attaches a shared prefix
    /// like any other.
    pub(crate) fn begin_prepared_prefill_managed(
        &self,
        prepared: &SovOmniPreparedPrompt,
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: OmniCaches,
    ) -> Result<ChatDecodeState> {
        let mut state =
            self.begin_prefill(&prepared.prompt_ids, max_new_tokens, config, cache, true)?;
        state.audio_features = Some(prepared.audio_features.clone());
        Ok(state)
    }

    pub(crate) fn begin_resumable_prefill_managed(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: OmniCaches,
    ) -> Result<ChatDecodeState> {
        self.begin_prefill(prompt_ids, max_new_tokens, config, cache, false)
    }

    fn begin_prefill(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: OmniCaches,
        with_audio: bool,
    ) -> Result<ChatDecodeState> {
        // An attached prefix starts the caches above zero: their pages hold
        // the prompt's first `attached` tokens.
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
        if !with_audio && self.model.audio_slots(prompt_ids) > 0 {
            return Err(Error::InvalidInput(format!(
                "a {NAME} prompt has audio slots and no audio"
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
        self.new_state(prompt_ids, max_new_tokens, config, cache)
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
            || state.position != span_start
            || state.unconsumed_logits.is_some()
            || state.pending_token.is_some()
            || !state.generated_ids.is_empty()
            || state.finished
        {
            return Err(Error::InvalidInput(format!(
                "{NAME} resumable prefill span [{span_start},{span_end}) does not match cursor {}",
                state.prefill_progress
            )));
        }
        let complete = span_end == prompt_ids.len();
        let audio = self.span_audio(
            state.audio_features.as_ref(),
            prompt_ids,
            span_start,
            span_end,
        );
        let logits = self.forward_span(
            &prompt_ids[span_start..span_end],
            span_start,
            &mut state.physical_kv,
            complete,
            audio,
        )?;
        state.prefill_progress = span_end;
        state.position = span_end;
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
        cache: OmniCaches,
    ) -> Result<ChatDecodeState> {
        let mut state =
            self.begin_resumable_prefill_managed(prompt_ids, max_new_tokens, config, cache)?;
        let start = state.prefill_progress;
        self.continue_resumable_prefill(&mut state, prompt_ids, start, prompt_ids.len())?;
        Ok(state)
    }

    /// [`Self::start_decode_managed`] for a prompt with audio.
    pub(crate) fn start_prepared_decode_managed(
        &self,
        prepared: &SovOmniPreparedPrompt,
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: OmniCaches,
    ) -> Result<ChatDecodeState> {
        let mut state =
            self.begin_prepared_prefill_managed(prepared, max_new_tokens, config, cache)?;
        let prompt_ids = &prepared.prompt_ids;
        let start = state.prefill_progress;
        self.continue_resumable_prefill(&mut state, prompt_ids, start, prompt_ids.len())?;
        Ok(state)
    }

    /// Starts rebuilding a suspended session in an empty reservation.
    pub(crate) fn begin_replay_managed(
        &self,
        saved: &ChatReplayCheckpoint,
        cache: OmniCaches,
    ) -> Result<ChatDecodeState> {
        if cache.context_len() != 0 || saved.replay_tokens == 0 {
            return Err(Error::InvalidInput(format!(
                "{NAME} replay requires an empty reservation and a non-empty journal"
            )));
        }
        Ok(ChatDecodeState {
            physical_kv: cache,
            unconsumed_logits: None,
            pending_token: Some(saved.pending_token),
            generated_ids: saved.generated_ids.clone(),
            sampler: saved.sampler.clone(),
            reply: saved.reply.clone(),
            max_new_tokens: saved.max_new_tokens,
            finished: false,
            position: 0,
            prefill_progress: saved.prefill_progress,
            replay_end: Some(saved.replay_tokens),
            pending_logprobs: Vec::new(),
            audio_features: saved.audio_features.clone(),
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
        if span_start != state.position
            || span_start >= span_end
            || span_end > replay_end
            || prompt_ids.len() != state.prefill_progress
        {
            return Err(Error::InvalidInput(format!(
                "{NAME} replay span [{span_start},{span_end}) does not continue cursor {} of {replay_end}",
                state.position
            )));
        }
        let ids = replay_journal_span(prompt_ids, &state.generated_ids, span_start, span_end)?;
        let audio = self.span_audio(
            state.audio_features.as_ref(),
            prompt_ids,
            span_start,
            span_end,
        );
        self.forward_span(&ids, span_start, &mut state.physical_kv, false, audio)?;
        state.position = span_end;
        let complete = span_end == replay_end;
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
            text: state.reply.text().trim().to_string(),
            tokens_generated: state.generated_ids.len(),
            input_tokens_committed: committed,
            finished: true,
        })
    }

    pub fn decode_step(&self, state: &mut ChatDecodeState) -> Result<ChatDecodeStep> {
        if state.replay_end.is_some() {
            return Err(chat_error("decode cannot run before the replay completes"));
        }
        if state.finished || state.generated_ids.len() >= state.max_new_tokens {
            return self.finish(state, String::new(), 0);
        }
        let (logits, committed) = if state.pending_token.is_some() {
            (self.forward_rows(&mut [&mut *state])?, 1)
        } else {
            let logits = state
                .unconsumed_logits
                .take()
                .ok_or_else(|| chat_error("the decode state has no logits to sample"))?;
            (logits.unsqueeze(0)?, 0)
        };
        let mut steps = self.sample_rows(&mut [&mut *state], &logits, committed)?;
        steps
            .pop()
            .ok_or_else(|| chat_error("a decode step sampled nothing"))
    }

    /// A decode quantum: one decode step.
    pub fn decode_quantum(
        &self,
        state: &mut ChatDecodeState,
        _budget: usize,
    ) -> Result<ChatDecodeStep> {
        self.decode_step(state)
    }

    /// [`Self::object_ban`]'s tensor: zero where a token's text, after any
    /// leading space, starts an object.
    fn object_ban(&self) -> candle_core::Result<&Tensor> {
        if let Some(ban) = self.object_ban.get() {
            return Ok(ban);
        }
        let width = self.control_ban.dim(0)?;
        let ban = (0..width as u32)
            .map(|id| {
                let opens = (id as usize) < self.vocab
                    && self
                        .tokenizer
                        .decode(&[id])
                        .is_ok_and(|text| text.trim_start().starts_with('{'));
                if opens {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect::<Vec<f32>>();
        let ban = Tensor::from_vec(ban, width, self.model.device())?;
        Ok(self.object_ban.get_or_init(|| ban))
    }

    /// Samples every row's next token from `logits` (`[rows, vocab]`) in
    /// one readback, each with its own sampler, and advances its reply;
    /// `committed` input tokens were run to get them.
    fn sample_rows(
        &self,
        states: &mut [&mut ChatDecodeState],
        logits: &Tensor,
        committed: usize,
    ) -> Result<Vec<ChatDecodeStep>> {
        let banned;
        let logits = if states.iter().any(|state| state.sampler.is_constrained()) {
            let rows = states
                .iter()
                .enumerate()
                .map(|(row, state)| {
                    let logits = logits.get(row)?;
                    if state.sampler.is_constrained() {
                        let logits =
                            logits.broadcast_add(&self.control_ban.to_dtype(logits.dtype())?)?;
                        if state.sampler.json_value_open() {
                            let logits =
                                logits.broadcast_add(&self.end_ban.to_dtype(logits.dtype())?)?;
                            if state.generated_ids.is_empty() {
                                logits.broadcast_add(&self.object_ban()?.to_dtype(logits.dtype())?)
                            } else {
                                Ok(logits)
                            }
                        } else {
                            Ok(logits)
                        }
                    } else {
                        Ok(logits)
                    }
                })
                .collect::<candle_core::Result<Vec<_>>>()?;
            banned = Tensor::stack(&rows, 0)?;
            &banned
        } else {
            logits
        };
        let sampled = {
            let mut samplers = states
                .iter_mut()
                .map(|state| &mut state.sampler)
                .collect::<Vec<_>>();
            sample_chat_rows(&mut samplers, logits, self.vocab)?
        };
        states
            .iter_mut()
            .zip(sampled)
            .map(|(state, (next, raw))| {
                state.pending_logprobs.clear();
                let entry = raw
                    .map(|raw| resolve_token_logprob(&self.tokenizer, &raw))
                    .transpose()?;
                self.take_token(state, next, entry, committed)
            })
            .collect()
    }

    /// Gives one sampled token to the reply. A token the reply keeps is
    /// generated and becomes the pending token (the next one the model
    /// runs); one that stops or ends the reply is not.
    fn take_token(
        &self,
        state: &mut ChatDecodeState,
        next: u32,
        entry: Option<crate::engine::TokenLogprob>,
        committed: usize,
    ) -> Result<ChatDecodeStep> {
        if next as usize >= self.vocab {
            return Err(chat_error(format!(
                "sampled token {next} is outside the vocabulary"
            )));
        }
        if state.sampler.is_configured_stop(next) {
            return self.finish(state, String::new(), committed);
        }
        // Every sampled token advances the reply and, unless it ends the
        // turn, the model's own state on the next step, shown or not.
        let delta = state.reply.push(&self.tokenizer, next)?;
        if state.reply.finished() {
            return self.finish(state, delta, committed);
        }
        state.generated_ids.push(next);
        state.pending_token = Some(next);
        if let Some(entry) = entry {
            state.pending_logprobs.push(entry);
        }
        if state.generated_ids.len() >= state.max_new_tokens {
            return self.finish(state, delta, committed);
        }
        Ok(ChatDecodeStep {
            delta,
            text: String::new(),
            tokens_generated: state.generated_ids.len(),
            input_tokens_committed: committed,
            finished: false,
        })
    }

    /// Runs every row's pending token through the decoder in one pass and
    /// returns the rows' logits, `[rows, vocab]`. Either every row advances
    /// or none does.
    fn forward_rows(&self, states: &mut [&mut ChatDecodeState]) -> Result<Tensor> {
        let mut tokens = Vec::with_capacity(states.len());
        for state in states.iter() {
            let token = state
                .pending_token
                .ok_or_else(|| chat_error("a decode row has no pending token"))?;
            if state.physical_kv.context_len() != state.position {
                return Err(chat_error(
                    "a decode row's caches do not continue its position",
                ));
            }
            tokens.push(token);
        }
        // One embedding gather for the step; a row is a view of it.
        let embeds = self.model.embed_span(&tokens, None)?;
        let hidden = {
            let mut rows = states
                .iter_mut()
                .enumerate()
                .map(|(row, state)| {
                    Ok(SpanRow {
                        embeds: embeds.narrow(0, row, 1)?,
                        caches: &mut state.physical_kv,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            self.model.decoder().forward_rows(&mut rows, None)?
        };
        let logits = self.model.decoder().logits(&hidden)?;
        for state in states.iter_mut() {
            state.pending_token = None;
            state.position += 1;
        }
        Ok(logits)
    }

    /// One decode step of every row, in one pass. A row's result does not
    /// depend on the others.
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
        let logits = self.forward_rows(states)?;
        self.sample_rows(states, &logits, 1)
    }
}
