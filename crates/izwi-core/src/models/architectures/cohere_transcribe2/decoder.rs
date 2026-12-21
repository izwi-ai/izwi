//! Cohere Transcribe 2's Transformer decoder.
//!
//! Token embedding (no scaling, no position table), then per layer, each
//! behind an RMSNorm: causal self-attention (grouped-query, per-head q/k
//! RMSNorm before RoPE), cross-attention over the bridged encoder output
//! (per-head q/k RMSNorm, no RoPE) and a bias-free SwiGLU feed-forward. A
//! final RMSNorm feeds the output head, which is tied to the token table.
//!
//! The encoder output passes one bias-free linear (the checkpoint's
//! `encoder_bridge`) once per audio; each layer's cross-attention keys
//! (normalised) and values are computed from it once and reused by every
//! step.
//!
//! Rows decode in lockstep: a step takes the same number of new tokens for
//! every row, at the same positions.

use std::sync::Arc;

use candle_core::{DType, Device, Tensor};

use crate::backends::kv::KvWriteCompletionCollector;
use crate::backends::state::{StaticAttentionLayerValue, StaticAttentionRaggedRow};
use crate::engine::{
    RetainedStaticAttentionBatch, RetainedStaticAttentionRuntimeV2,
    RetainedStaticAttentionSequenceId,
};
use crate::error::{Error, Result};
use crate::kernels::cuda::decode_step::{self, DecodeStepLayout, DecodeStepRow};
use crate::kernels::cuda::split_decode;
use crate::kernels::qk_norm_rope::{qk_norm_rope, QkNormRopeSpec, RopeLayout};
use crate::kernels::residual_norm::rms_norm;
use crate::kernels::swiglu::swiglu;
use crate::models::shared::attention::mixed::{
    MixedRowLayout, MixedRowSpan, PreparedPhysicalMixedStep,
};
use crate::models::shared::attention::physical::PhysicalPagedKvCache;
use crate::models::shared::memory::accounting::deep_copy_tensor_storage;

use super::checkpoint::DECODER_PREFIX;
use super::config::{CohereTranscribe2Config, CohereTranscribe2DecoderConfig};
use super::decode_graph::{DecodeGraph, GraphKey};
use super::encoder::RopeTables;
use super::linear::{Dense, WeightSource};
use super::precision::{LoadPrecision, WeightForm};

/// The cross-attention memory of a batch: per layer, the normalised keys
/// `[rows, heads, head_dim, frames]` and the values `[rows, heads, frames,
/// head_dim]`.
pub(crate) struct CrossMemory {
    layers: Vec<(Tensor, Tensor)>,
    /// Additive key mask `[rows, 1, 1, frames]` of a padded batch.
    mask: Option<Tensor>,
    rows: usize,
}

impl CrossMemory {
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
}

/// The self-attention cache of a batch decoding in lockstep: per layer, keys
/// `[rows, kv_heads, head_dim, tokens]` and values `[rows, kv_heads, tokens,
/// head_dim]`.
#[derive(Default)]
pub(crate) struct DecodeState {
    layers: Vec<(Tensor, Tensor)>,
    tokens: usize,
}

impl DecodeState {
    /// Positions decoded so far.
    pub(crate) fn tokens(&self) -> usize {
        self.tokens
    }
}

struct Layer {
    self_qkv: Dense,
    self_out: Dense,
    self_q_gain: Tensor,
    self_k_gain: Tensor,
    cross_q: Dense,
    cross_k: Dense,
    cross_v: Dense,
    cross_out: Dense,
    cross_q_gain: Tensor,
    cross_k_gain: Tensor,
    gate_up: Dense,
    down: Dense,
    /// F32 gains of the self-attention, cross-attention and feed-forward
    /// pre-norms.
    gains: [Tensor; 3],
}

impl Layer {
    fn load(
        vb: WeightSource,
        config: &CohereTranscribe2DecoderConfig,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let query = config.num_attention_heads * config.head_dim;
        let key_value = config.num_key_value_heads * config.head_dim;
        let weight = |path: &str, out: usize, input: usize| -> Result<Tensor> {
            Ok(vb.pp(path).dense((out, input), "weight")?)
        };
        let gain = |path: &str, size: usize| -> Result<Tensor> {
            Ok(vb.pp(path).get(size, "weight")?.to_dtype(DType::F32)?)
        };
        let writer = precision.gauge.writer_scale();
        Ok(Self {
            self_qkv: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &Tensor::cat(
                    &[
                        weight("self_attention.q_proj", query, hidden)?,
                        weight("self_attention.k_proj", key_value, hidden)?,
                        weight("self_attention.v_proj", key_value, hidden)?,
                    ],
                    0,
                )?,
                None,
            )?
            .for_decode_steps()?,
            self_out: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &(weight("self_attention.o_proj", hidden, query)? * writer)?,
                None,
            )?
            .for_decode_steps()?,
            self_q_gain: gain("self_attention.q_norm", config.head_dim)?,
            self_k_gain: gain("self_attention.k_norm", config.head_dim)?,
            cross_q: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &weight("cross_attention.q_proj", query, hidden)?,
                None,
            )?
            .for_decode_steps()?,
            cross_k: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &weight("cross_attention.k_proj", query, hidden)?,
                None,
            )?,
            cross_v: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &weight("cross_attention.v_proj", query, hidden)?,
                None,
            )?,
            cross_out: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &(weight("cross_attention.o_proj", hidden, query)? * writer)?,
                None,
            )?
            .for_decode_steps()?,
            cross_q_gain: gain("cross_attention.q_norm", config.head_dim)?,
            cross_k_gain: gain("cross_attention.k_norm", config.head_dim)?,
            gate_up: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &Tensor::cat(
                    &[
                        weight("ffn.gate_proj", config.intermediate_size, hidden)?,
                        weight("ffn.up_proj", config.intermediate_size, hidden)?,
                    ],
                    0,
                )?,
                None,
            )?
            .for_decode_steps()?,
            down: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &(weight("ffn.down_proj", hidden, config.intermediate_size)? * writer)?,
                None,
            )?
            .for_decode_steps()?,
            gains: [
                gain("self_norm", hidden)?,
                gain("cross_norm", hidden)?,
                gain("ffn_norm", hidden)?,
            ],
        })
    }

    fn resident_bytes(&self) -> usize {
        [
            &self.self_qkv,
            &self.self_out,
            &self.cross_q,
            &self.cross_k,
            &self.cross_v,
            &self.cross_out,
            &self.gate_up,
            &self.down,
        ]
        .iter()
        .map(|dense| dense.resident_bytes())
        .sum()
    }
}

pub(crate) struct Decoder {
    /// The token table `[vocab, hidden]` in the stream's gauge, F32.
    embedding: Tensor,
    /// The tied output head, on the stored table.
    head: Dense,
    bridge: Dense,
    layers: Vec<Layer>,
    final_gain: Tensor,
    rope: RopeTables,
    self_spec: QkNormRopeSpec,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    vocab: usize,
    /// The epsilon of the norms that read the residual stream.
    stream_eps: f32,
    /// The epsilon of the q/k norms.
    head_eps: f32,
    scale: f64,
    max_positions: usize,
    /// The retained decode step's CUDA graphs, or why there are none.
    decode_graph: std::result::Result<DecodeGraph, String>,
    device: Device,
}

impl Decoder {
    /// Loads from a builder rooted at the file's top level. `max_positions`
    /// bounds a sequence (prompt included).
    pub(crate) fn load(
        config: &CohereTranscribe2Config,
        vb: WeightSource,
        precision: LoadPrecision,
        max_positions: usize,
    ) -> Result<Self> {
        let decoder = &config.decoder_config;
        let device = vb.device().clone();
        let root = vb.pp(DECODER_PREFIX);
        let hidden = decoder.hidden_size;
        let table = root
            .pp("embedding.token_embedding")
            .get((decoder.vocab_size, hidden), "weight")?;
        let mut layers = Vec::with_capacity(decoder.num_hidden_layers);
        for layer in 0..decoder.num_hidden_layers {
            layers.push(Layer::load(
                root.pp("layers").pp(layer.to_string()),
                decoder,
                precision,
            )?);
        }
        let max_positions = max_positions.min(decoder.max_position_embeddings).max(1);
        Ok(Self {
            embedding: (table.to_dtype(DType::F32)? * precision.gauge.writer_scale())?,
            head: Dense::new(&device, WeightForm::F32, &table, None)?.for_decode_steps()?,
            bridge: Dense::new(
                vb.device(),
                precision.decoder_weights(),
                &root
                    .pp("encoder_bridge")
                    .dense((hidden, decoder.encoder_hidden_size), "weight")?,
                None,
            )?,
            layers,
            final_gain: root
                .pp("final_norm")
                .get(hidden, "weight")?
                .to_dtype(DType::F32)?,
            rope: RopeTables::new(
                decoder.head_dim,
                decoder.rope_parameters.rope_theta,
                max_positions,
                &device,
            )?,
            self_spec: QkNormRopeSpec {
                heads: decoder.num_attention_heads,
                kv_heads: decoder.num_key_value_heads,
                head_dim: decoder.head_dim,
                rotary_dims: decoder.head_dim,
                layout: RopeLayout::HalfSplit,
                q_offset: 0,
                q_stride: decoder.head_dim,
                k_offset: decoder.num_attention_heads * decoder.head_dim,
                v_offset: (decoder.num_attention_heads + decoder.num_key_value_heads)
                    * decoder.head_dim,
                eps: decoder.rms_norm_eps as f32,
            },
            heads: decoder.num_attention_heads,
            kv_heads: decoder.num_key_value_heads,
            head_dim: decoder.head_dim,
            hidden,
            vocab: decoder.vocab_size,
            stream_eps: precision.gauge.stream_eps(decoder.rms_norm_eps),
            head_eps: decoder.rms_norm_eps as f32,
            scale: (decoder.head_dim as f64).powf(-0.5),
            max_positions,
            decode_graph: DecodeGraph::resolve(&device),
            device,
        })
    }

    pub(crate) fn max_positions(&self) -> usize {
        self.max_positions
    }

    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    /// The decode graphs' state: why there are none, or their counters.
    pub(crate) fn decode_graph_diagnostics(&self) -> serde_json::Value {
        match &self.decode_graph {
            Ok(graph) => graph.diagnostics(),
            Err(reason) => serde_json::json!({ "off": reason }),
        }
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.embedding.elem_count() * 4
            + self.head.resident_bytes()
            + self.bridge.resident_bytes()
            + self.layers.iter().map(Layer::resident_bytes).sum::<usize>()
    }

    /// The per-head RMSNorm of `[rows, heads * head_dim]` projections.
    fn head_norm(&self, projected: &Tensor, gain: &Tensor) -> Result<Tensor> {
        let (rows, _) = projected.dims2()?;
        let heads = projected.reshape((rows * self.heads, self.head_dim))?;
        Ok(rms_norm(&heads, gain, self.head_eps, DType::F32)?)
    }

    /// Bridges the encoder output `[rows, frames, width]` and computes each
    /// layer's cross-attention keys and values. `frames` is each row's own
    /// frame count; keys past it are masked.
    pub(crate) fn cross_memory(&self, hidden: &Tensor, frames: &[usize]) -> Result<CrossMemory> {
        let (rows, time, width) = hidden.dims3()?;
        if frames.len() != rows || frames.iter().any(|count| *count == 0 || *count > time) {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 cross memory: {rows} rows of {time} frames with counts {frames:?}"
            )));
        }
        let memory = self
            .bridge
            .forward(&hidden.reshape((rows * time, width))?)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let keys = self
                .head_norm(&layer.cross_k.forward(&memory)?, &layer.cross_k_gain)?
                .reshape((rows, time, self.heads, self.head_dim))?
                .permute((0, 2, 3, 1))?
                .contiguous()?;
            let values = layer
                .cross_v
                .forward(&memory)?
                .reshape((rows, time, self.heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?;
            layers.push((keys, values));
        }
        let mask = if frames.iter().all(|count| *count == time) {
            None
        } else {
            let mut mask = vec![0.0_f32; rows * time];
            for (row, count) in frames.iter().enumerate() {
                mask[row * time + count..(row + 1) * time].fill(f32::NEG_INFINITY);
            }
            Some(Tensor::from_vec(mask, (rows, 1, 1, time), &self.device)?)
        };
        Ok(CrossMemory { layers, mask, rows })
    }

    /// Runs `tokens` (`rows` sequences of the same length, row-major) after
    /// the positions `state` holds and returns the logits of each row's last
    /// new position, `[rows, vocab]` F32.
    pub(crate) fn step(
        &self,
        tokens: &[u32],
        state: &mut DecodeState,
        memory: &CrossMemory,
    ) -> Result<Tensor> {
        self.step_with_language(tokens, state, memory, None)
            .map(|(logits, _)| logits)
    }

    /// [`Self::step`], also reading each row's language at `language`.
    pub(crate) fn step_with_language(
        &self,
        tokens: &[u32],
        state: &mut DecodeState,
        memory: &CrossMemory,
        language: Option<LanguageSlot<'_>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let rows = memory.rows;
        let start = state.tokens;
        if state.layers.is_empty() && start != 0 {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 decode state lost its cache".into(),
            ));
        }
        let new = self.new_tokens(tokens, rows, start)?;
        let groups = self.heads / self.kv_heads;
        // Causal mask among the new tokens; cached positions are all
        // visible. `[1, 1, groups * new, start + new]`, tiled over the
        // query heads that share one key head.
        let causal = if new > 1 {
            let total = start + new;
            let mut mask = vec![0.0_f32; groups * new * total];
            for group in 0..groups {
                for query in 0..new {
                    let row = (group * new + query) * total;
                    mask[row + start + query + 1..row + total].fill(f32::NEG_INFINITY);
                }
            }
            Some(Tensor::from_vec(
                mask,
                (1, 1, groups * new, total),
                &self.device,
            )?)
        } else {
            None
        };
        let first_step = state.layers.is_empty();
        let positions = lockstep_positions(rows, start, new);
        let cross = |index: usize, queries: &Tensor| self.attend_memory(memory, index, queries);
        let run = |index: usize, q: &Tensor, k: &Tensor, v: &Tensor| -> Result<Tensor> {
            let new_keys = k
                .reshape((rows, new, self.kv_heads, self.head_dim))?
                .permute((0, 2, 3, 1))?;
            let new_values = v
                .reshape((rows, new, self.kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            let (keys, values) = if first_step {
                (new_keys.contiguous()?, new_values.contiguous()?)
            } else {
                let (keys, values) = &state.layers[index];
                (
                    Tensor::cat(&[keys, &new_keys], 3)?,
                    Tensor::cat(&[values, &new_values], 2)?,
                )
            };
            // Query heads grouped under their key head:
            // [rows, kv_heads, groups * new, head_dim].
            let queries = q
                .reshape((rows, new, self.kv_heads, groups, self.head_dim))?
                .permute((0, 2, 3, 1, 4))?
                .reshape((rows, self.kv_heads, groups * new, self.head_dim))?;
            let mut scores = (queries.matmul(&keys)? * self.scale)?;
            if let Some(mask) = &causal {
                scores = scores.broadcast_add(mask)?;
            }
            let mixed = candle_nn::ops::softmax_last_dim(&scores)?
                .matmul(&values)?
                .reshape((rows, self.kv_heads, groups, new, self.head_dim))?
                .permute((0, 3, 1, 2, 4))?
                .reshape((rows * new, self.heads, self.head_dim))?;
            if first_step {
                state.layers.push((keys, values));
            } else {
                state.layers[index] = (keys, values);
            }
            Ok(mixed)
        };
        let output =
            self.run_layers_with_language(tokens, rows, positions, language, cross, run)?;
        state.tokens = start + new;
        Ok(output)
    }

    /// [`Self::step`] for one row whose self-attention keys and values live
    /// in the engine's paged cache: `tokens` follow the positions `cache`
    /// holds. The cache advances only when the whole step succeeds.
    pub(crate) fn step_physical(
        &self,
        tokens: &[u32],
        cache: &mut PhysicalPagedKvCache,
        memory: &CrossMemory,
    ) -> Result<Tensor> {
        self.step_physical_with_language(tokens, cache, memory, None)
            .map(|(logits, _)| logits)
    }

    /// [`Self::step_physical`], also reading the row's language at
    /// `language`.
    pub(crate) fn step_physical_with_language(
        &self,
        tokens: &[u32],
        cache: &mut PhysicalPagedKvCache,
        memory: &CrossMemory,
        language: Option<LanguageSlot<'_>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        if memory.rows != 1 {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 paged decode step takes one row, got {}",
                memory.rows
            )));
        }
        if cache.layer_count() != self.layers.len() {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 paged cache has {} layers, the decoder {}",
                cache.layer_count(),
                self.layers.len()
            )));
        }
        let start = cache.context_len();
        let new = self.new_tokens(tokens, 1, start)?;
        let mut prepared = cache.prepare_append(start, new)?;
        let cross = |index: usize, queries: &Tensor| self.attend_memory(memory, index, queries);
        let positions = lockstep_positions(1, start, new);
        let logits = self.run_layers_with_language(
            tokens,
            1,
            positions,
            language,
            cross,
            |index, q, k, v| {
                cache.write_and_attend(index, &mut prepared, q, k, v, self.scale as f32)
            },
        );
        match logits {
            Ok(logits) => {
                cache.commit_prepared(prepared)?;
                Ok(logits)
            }
            Err(error) => {
                cache.abort_prepared(prepared)?;
                Err(error)
            }
        }
    }

    /// Cross-attention over a lockstep batch's in-call memory: `queries`
    /// are `[rows * new, heads, head_dim]`, row after row.
    fn attend_memory(
        &self,
        memory: &CrossMemory,
        index: usize,
        queries: &Tensor,
    ) -> Result<Tensor> {
        let rows = memory.rows;
        let new = queries.dim(0)? / rows;
        let queries = queries
            .reshape((rows, new, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let (keys, values) = &memory.layers[index];
        let mut scores = (queries.matmul(keys)? * self.scale)?;
        if let Some(mask) = &memory.mask {
            scores = scores.broadcast_add(mask)?;
        }
        Ok(candle_nn::ops::softmax_last_dim(&scores)?
            .matmul(values)?
            .transpose(1, 2)?
            .contiguous()?)
    }

    /// The dtype a retained row's cross-attention memory is kept in: BF16
    /// on CUDA, whose static-attention slots are 16-bit, F32 elsewhere.
    pub(crate) fn cross_state_dtype(&self) -> DType {
        if self.device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        }
    }

    /// Each row's cross-attention memory for a static-attention slot: per
    /// layer the normalised keys and the values, `[frames, heads,
    /// head_dim]` over the row's own frames, in
    /// [`Self::cross_state_dtype`] and in storage of their own. `hidden` is
    /// the encoder output `[rows, time, width]`.
    pub(crate) fn cross_slot_values(
        &self,
        hidden: &Tensor,
        frames: &[usize],
    ) -> Result<Vec<Vec<StaticAttentionLayerValue>>> {
        let (rows, time, width) = hidden.dims3()?;
        if frames.len() != rows || frames.iter().any(|count| *count == 0 || *count > time) {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 cross memory: {rows} rows of {time} frames with counts {frames:?}"
            )));
        }
        let dtype = self.cross_state_dtype();
        let memory = self
            .bridge
            .forward(&hidden.reshape((rows * time, width))?)?;
        let mut slots = (0..rows)
            .map(|_| Vec::with_capacity(self.layers.len()))
            .collect::<Vec<_>>();
        for (index, layer) in self.layers.iter().enumerate() {
            let model_layer = u32::try_from(index).map_err(|_| {
                Error::InferenceError("Cohere Transcribe 2 layer index exceeds u32".into())
            })?;
            let keys = self
                .head_norm(&layer.cross_k.forward(&memory)?, &layer.cross_k_gain)?
                .reshape((rows, time, self.heads, self.head_dim))?;
            let values =
                layer
                    .cross_v
                    .forward(&memory)?
                    .reshape((rows, time, self.heads, self.head_dim))?;
            for (row, slot) in slots.iter_mut().enumerate() {
                let own = |tensor: &Tensor| -> Result<Tensor> {
                    let row = tensor
                        .get(row)?
                        .narrow(0, 0, frames[row])?
                        .to_dtype(dtype)?;
                    Ok(deep_copy_tensor_storage(&row)?)
                };
                slot.push(StaticAttentionLayerValue {
                    model_layer,
                    keys: own(&keys)?,
                    values: own(&values)?,
                });
            }
        }
        Ok(slots)
    }

    fn check_retained_cache(&self, cache: &PhysicalPagedKvCache) -> Result<()> {
        if cache.layer_count() != self.layers.len() {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 paged cache has {} layers, the decoder {}",
                cache.layer_count(),
                self.layers.len()
            )));
        }
        Ok(())
    }

    /// [`Self::step_physical`] for one retained row whose cross-attention
    /// memory is installed under `sequence` of `cross`: `tokens` follow the
    /// positions `cache` holds. Returns the last token's logits, `[1,
    /// vocab]`, and the row's language at `language` when the step holds
    /// the token before the slot. The cache advances only when the whole
    /// step succeeds.
    pub(crate) fn step_retained(
        &self,
        tokens: &[u32],
        cache: &mut PhysicalPagedKvCache,
        cross: &RetainedStaticAttentionRuntimeV2,
        sequence: RetainedStaticAttentionSequenceId,
        language: Option<LanguageSlot<'_>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.check_retained_cache(cache)?;
        if cross.read(sequence)?.is_none() {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 retained cross-attention memory is not installed".into(),
            ));
        }
        let start = cache.context_len();
        let new = self.new_tokens(tokens, 1, start)?;
        let span = [StaticAttentionRaggedRow {
            query_start: 0,
            query_len: u32::try_from(new).map_err(|_| {
                Error::InferenceError("Cohere Transcribe 2 step length exceeds u32".into())
            })?,
        }];
        let dtype = self.cross_state_dtype();
        let scale = self.scale as f32;
        let cross_attend = |index: usize, queries: &Tensor| -> Result<Tensor> {
            Ok(cross
                .attend(
                    sequence,
                    index as u32,
                    &queries.to_dtype(dtype)?,
                    &span,
                    scale,
                )?
                .to_dtype(DType::F32)?)
        };
        let mut prepared = cache.prepare_append(start, new)?;
        let positions = lockstep_positions(1, start, new);
        let logits = self.run_layers_with_language(
            tokens,
            1,
            positions,
            language,
            cross_attend,
            |index, q, k, v| {
                cache.write_and_attend_row_invariant(index, &mut prepared, q, k, v, scale)
            },
        );
        match logits {
            Ok(logits) => {
                cache.commit_prepared(prepared)?;
                Ok(logits)
            }
            Err(error) => {
                cache.abort_prepared(prepared)?;
                Err(error)
            }
        }
    }

    /// One decode step of several retained rows together: row `i` appends
    /// `tokens[i]` to `caches[i]` at its context and attends `cross`'s row
    /// `i`. Each row computes what it computes alone. Returns `[rows,
    /// vocab]` F32 logits. The caches advance only when the whole step
    /// succeeds.
    pub(crate) fn step_retained_batch(
        &self,
        tokens: &[u32],
        caches: &mut [&mut PhysicalPagedKvCache],
        cross: &RetainedStaticAttentionBatch<'_>,
    ) -> Result<Tensor> {
        let rows = tokens.len();
        if rows == 0 || caches.len() != rows || cross.len() != rows {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 decode batch: {rows} tokens, {} caches and {} memories",
                caches.len(),
                cross.len()
            )));
        }
        let mut positions = Vec::with_capacity(rows);
        let mut spans = Vec::with_capacity(rows);
        for (cache, token) in caches.iter().zip(tokens) {
            self.check_retained_cache(cache)?;
            let start = cache.context_len();
            self.new_tokens(&[*token], 1, start)?;
            positions.push(start as u32);
            spans.push(MixedRowSpan {
                start_pos: start,
                q_len: 1,
            });
        }
        if let Some(graph) = self
            .decode_graph
            .as_ref()
            .ok()
            .filter(|graph| graph.is_on())
        {
            if let Some(logits) = self.graph_step(graph, tokens, &positions, caches, cross)? {
                return Ok(logits);
            }
        }
        self.standard_step(tokens, positions, spans, caches, cross)
    }

    /// [`Self::step_retained_batch`] launch by launch, after its checks.
    fn standard_step(
        &self,
        tokens: &[u32],
        positions: Vec<u32>,
        spans: Vec<MixedRowSpan>,
        caches: &mut [&mut PhysicalPagedKvCache],
        cross: &RetainedStaticAttentionBatch<'_>,
    ) -> Result<Tensor> {
        let rows = tokens.len();
        let layout = MixedRowLayout::new(spans, rows)?;
        let dtype = self.cross_state_dtype();
        let scale = self.scale as f32;
        let (step, logits) = {
            let refs = caches.iter().map(|cache| &**cache).collect::<Vec<_>>();
            let mut step =
                PreparedPhysicalMixedStep::new(&refs, layout)?.with_row_invariant_decode();
            let cross_attend = |index: usize, queries: &Tensor| -> Result<Tensor> {
                Ok(cross
                    .attend(index as u32, &queries.to_dtype(dtype)?, scale)?
                    .to_dtype(DType::F32)?)
            };
            let logits =
                self.run_layers(tokens, rows, positions, cross_attend, |index, q, k, v| {
                    step.write_and_attend(&refs, index, q, k, v, scale, None, None)
                });
            (step, logits)
        };
        step.finish(caches, logits)
    }

    /// One decode step's logits through `graph`: `None` when the step does
    /// not fit one (more rows than the widest, a KV arena or memory the
    /// graph's attention does not serve), so the standard step runs it. A
    /// width's first graphed step is checked against the standard step; a
    /// mismatch turns the graphs off and the step keeps the standard
    /// logits. The caches advance as the standard step advances them.
    fn graph_step(
        &self,
        graph: &DecodeGraph,
        tokens: &[u32],
        positions: &[u32],
        caches: &mut [&mut PhysicalPagedKvCache],
        cross: &RetainedStaticAttentionBatch<'_>,
    ) -> Result<Option<Tensor>> {
        let rows = tokens.len();
        let Some(width) = decode_step::graph_width(rows) else {
            return Ok(None);
        };
        let first = &*caches[0];
        let arena = first.arena().clone();
        let config = arena.config();
        let layer_count = self.layers.len();
        let bindings = (0..layer_count)
            .map(|layer| first.layer_binding(layer))
            .collect::<Result<Vec<_>>>()?;
        for cache in caches.iter().skip(1) {
            if !Arc::ptr_eq(cache.arena(), &arena) {
                return Ok(None);
            }
            for (layer, binding) in bindings.iter().enumerate() {
                if cache.layer_binding(layer)? != *binding {
                    return Ok(None);
                }
            }
        }
        let cross_dtype = self.cross_state_dtype();
        let memories = cross.graph_rows()?;
        if config.dtype != DType::F32
            || memories.rows.len() != rows
            || memories.rows.iter().any(|(tokens, _)| *tokens == 0)
            || memories.layers.len() != layer_count
            || memories
                .layers
                .iter()
                .enumerate()
                .any(|(index, (layer, keys, _))| {
                    *layer as usize != index || keys.dtype() != cross_dtype
                })
            || !split_decode::supported(
                cross_dtype,
                self.heads,
                self.heads,
                self.head_dim,
                self.head_dim,
            )
        {
            return Ok(None);
        }
        let mut logical = Vec::with_capacity(rows);
        let mut step_rows = Vec::with_capacity(rows);
        for (cache, position) in caches.iter().zip(positions) {
            let start = *position as usize;
            let slot = cache.slots_for_append(start, 1)?[0];
            let table = cache.sequence_table(start + 1)?;
            step_rows.push(DecodeStepRow::new(
                *position,
                &slot,
                &table,
                config.page_tokens,
            )?);
            logical.push(slot);
        }
        let lowered = arena.lower_slots(&logical)?;
        let longest = step_rows
            .iter()
            .map(|row| row.blocks.len())
            .max()
            .unwrap_or(1);
        let layout = DecodeStepLayout::for_blocks(width, longest);
        let step = layout.upload(&step_rows, &self.device)?;
        // Spare rows decode token 0 and attend one frame of the first row's
        // memory.
        let mut ids = tokens.to_vec();
        ids.resize(width, 0);
        let ids = Tensor::from_vec(ids, width, &self.device)?;
        // The cross-attention's split-decode metadata over one-page tables:
        // `[frames[width] | first-page offset[width] | slot[width]]`.
        let mut memory_rows = vec![0u32; 3 * width];
        for row in 0..width {
            let (frames, slot) = memories
                .rows
                .get(row)
                .copied()
                .unwrap_or((1, memories.rows[0].1));
            memory_rows[row] = frames;
            memory_rows[2 * width + row] = slot;
        }
        let memory_rows = Tensor::from_vec(memory_rows, 3 * width, &self.device)?;
        let page_tokens = config.page_tokens as usize;
        let max_context = layout.max_context(page_tokens);
        let cross_partitions = decode_step::max_partitions(width, self.heads, memories.page_tokens);
        let scale = self.scale as f32;
        // The graph keeps stable copies of its inputs and its logits.
        let tensor_bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        let retained = tensor_bytes(&ids)
            + tensor_bytes(&step)
            + tensor_bytes(&memory_rows)
            + (width * self.vocab * std::mem::size_of::<f32>()) as u64;
        let inputs = [ids, step, memory_rows];
        let mut completions = KvWriteCompletionCollector::new(config, lowered.logical_slots())?;
        let mut output: Option<Tensor> = None;
        let run = arena.with_graph_writes(
            &bindings,
            lowered.as_ref(),
            layer_count as u64,
            &mut |layers| {
                let key = GraphKey {
                    width,
                    arena: arena.id(),
                    generation: layers.generation,
                    max_blocks: layout.max_blocks,
                    cross: memories.backing,
                };
                let body = |inputs: &[Tensor]| -> Result<Vec<Tensor>> {
                    let [ids, step, memory_rows] = inputs else {
                        return Err(Error::InferenceError(format!(
                            "Cohere Transcribe 2 decode graph received {} inputs, expected 3",
                            inputs.len()
                        )));
                    };
                    let positions = step.narrow(0, layout.positions(), width)?;
                    let slots = step.narrow(0, layout.slots(), width)?;
                    let metadata = step.narrow(0, layout.metadata(), layout.metadata_len())?;
                    let cross_attend = |index: usize, queries: &Tensor| -> Result<Tensor> {
                        let (_, keys, values) = &memories.layers[index];
                        Ok(split_decode::paged_decode_adaptive(
                            &queries.to_dtype(cross_dtype)?,
                            keys,
                            values,
                            memory_rows,
                            width,
                            self.heads,
                            self.heads,
                            memories.page_tokens,
                            1,
                            scale,
                            None,
                            cross_partitions,
                        )?
                        .to_dtype(DType::F32)?)
                    };
                    let self_attend =
                        |index: usize, q: &Tensor, k: &Tensor, v: &Tensor| -> Result<Tensor> {
                            let (keys, values) = layers.layers.get(index).ok_or_else(|| {
                                Error::InferenceError(format!(
                                    "Cohere Transcribe 2 decode graph has no KV cache for layer {index}"
                                ))
                            })?;
                            decode_step::write_kv_rows(keys, values, k, v, &slots)?;
                            // One pass over each row's own context: a
                            // row's output does not depend on the batch.
                            Ok(decode_step::attend_rows_single_pass(
                                q,
                                keys,
                                values,
                                &metadata,
                                width,
                                self.heads,
                                self.kv_heads,
                                page_tokens,
                                layout.max_blocks,
                                self.head_dim,
                                scale,
                                max_context,
                            )?)
                        };
                    Ok(vec![self.layers_from(
                        ids,
                        &positions,
                        width,
                        1,
                        cross_attend,
                        self_attend,
                    )?])
                };
                output = graph.graphs.run(key, retained, &inputs, &body)?.pop();
                Ok(())
            },
        );
        let logits = run.and_then(|written| {
            for completion in written {
                completions.collect(completion)?;
            }
            let logits = output.ok_or_else(|| {
                Error::InferenceError("Cohere Transcribe 2 decode graph returned nothing".into())
            })?;
            // A replay's output is a copy out of graph memory, so a row may
            // keep its logits past the width's next replay.
            Ok(logits.narrow(0, 0, rows)?)
        });
        let logits = match logits {
            Ok(logits) => logits,
            Err(error) => {
                return match completions.drain() {
                    Ok(()) => Err(error),
                    Err(drain) => Err(Error::InferenceError(format!(
                        "Cohere Transcribe 2 graphed step failed: {error}; write-fence drain failed: {drain}"
                    ))),
                }
            }
        };
        graph.record_step(rows, width);
        if graph.needs_check(width) {
            // The check: the standard step of the same rows, which writes
            // the same K/V again and advances the caches.
            completions.seal()?;
            let spans = positions
                .iter()
                .map(|position| MixedRowSpan {
                    start_pos: *position as usize,
                    q_len: 1,
                })
                .collect();
            let reference = self.standard_step(tokens, positions.to_vec(), spans, caches, cross)?;
            return match decode_step::logits_agree(&logits, &reference) {
                Ok(_) => {
                    graph.mark_checked(width);
                    Ok(Some(logits))
                }
                Err(reason) => {
                    graph.disable(format!("a {rows}-row step (width {width}): {reason}"));
                    Ok(Some(reference))
                }
            };
        }
        let completion = Arc::new(completions.seal()?);
        for (cache, position) in caches.iter_mut().zip(positions) {
            cache.commit_shared_completion(*position as usize, 1, completion.clone())?;
        }
        Ok(Some(logits))
    }

    /// The number of new positions per row, after checking the step fits.
    fn new_tokens(&self, tokens: &[u32], rows: usize, start: usize) -> Result<usize> {
        if rows == 0 || tokens.is_empty() || !tokens.len().is_multiple_of(rows) {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 decode step: {} tokens for {rows} rows",
                tokens.len()
            )));
        }
        let new = tokens.len() / rows;
        if start + new > self.max_positions {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 decode step reaches position {}, past the {}-position limit",
                start + new,
                self.max_positions
            )));
        }
        if let Some(token) = tokens.iter().find(|token| **token as usize >= self.vocab) {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 token {token} is outside the vocabulary"
            )));
        }
        Ok(new)
    }

    /// The layers over `rows` sequences' new tokens, token-major, row after
    /// row, the same number per row; `positions` is each token's position.
    /// `self_attend(layer, q, k, v)` takes the normalised, rotated queries
    /// `[tokens, heads, head_dim]` and keys and the values `[tokens,
    /// kv_heads, head_dim]`, stores the keys and values and returns the
    /// attended `[tokens, heads, head_dim]`. `cross_attend(layer, q)` takes
    /// the normalised queries `[tokens, heads, head_dim]` and returns what
    /// they attend of the encoder memory, `tokens * heads * head_dim`
    /// values in the same order. Returns each row's last new position's
    /// logits, `[rows, vocab]` F32.
    fn run_layers(
        &self,
        tokens: &[u32],
        rows: usize,
        positions: Vec<u32>,
        cross_attend: impl FnMut(usize, &Tensor) -> Result<Tensor>,
        self_attend: impl FnMut(usize, &Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        self.run_layers_with_language(tokens, rows, positions, None, cross_attend, self_attend)
            .map(|(logits, _)| logits)
    }

    /// [`Self::run_layers`] with [`Self::layers_from_with_language`]'s
    /// language read.
    fn run_layers_with_language(
        &self,
        tokens: &[u32],
        rows: usize,
        positions: Vec<u32>,
        language: Option<LanguageSlot<'_>>,
        cross_attend: impl FnMut(usize, &Tensor) -> Result<Tensor>,
        self_attend: impl FnMut(usize, &Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let new = tokens.len() / rows;
        let count = rows * new;
        let ids = Tensor::from_vec(tokens.to_vec(), count, &self.device)?;
        let positions = Tensor::from_vec(positions, count, &self.device)?;
        self.layers_from_with_language(
            &ids,
            &positions,
            rows,
            new,
            language,
            cross_attend,
            self_attend,
        )
    }

    /// [`Self::run_layers`] from device token ids and positions (U32,
    /// `[rows * new]`): nothing here reads a per-row value on the host, so
    /// a CUDA graph can record it.
    fn layers_from(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        rows: usize,
        new: usize,
        cross_attend: impl FnMut(usize, &Tensor) -> Result<Tensor>,
        self_attend: impl FnMut(usize, &Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        self.layers_from_with_language(ids, positions, rows, new, None, cross_attend, self_attend)
            .map(|(logits, _)| logits)
    }

    /// [`Self::layers_from`], also returning each row's best language at
    /// `language` (U32 `[rows]`, an index into its tokens) when the step
    /// holds the token before the slot. The logits are the same with and
    /// without it.
    #[allow(clippy::too_many_arguments)]
    fn layers_from_with_language(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        rows: usize,
        new: usize,
        language: Option<LanguageSlot<'_>>,
        mut cross_attend: impl FnMut(usize, &Tensor) -> Result<Tensor>,
        mut self_attend: impl FnMut(usize, &Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let count = rows * new;
        let mut stream = self.embedding.index_select(ids, 0)?;
        for (index, layer) in self.layers.iter().enumerate() {
            // Self-attention.
            let normed = rms_norm(&stream, &layer.gains[0], self.stream_eps, DType::F32)?;
            let packed = layer.self_qkv.forward(&normed)?;
            let (q, k, v) = qk_norm_rope(
                &packed,
                &layer.self_q_gain,
                &layer.self_k_gain,
                &self.rope.cos,
                &self.rope.sin,
                positions,
                self.self_spec,
            )?;
            let mixed = self_attend(
                index,
                &q.reshape((count, self.heads, self.head_dim))?,
                &k.reshape((count, self.kv_heads, self.head_dim))?,
                &v.reshape((count, self.kv_heads, self.head_dim))?,
            )?
            .reshape((count, self.heads * self.head_dim))?;
            stream = (stream + layer.self_out.forward(&mixed)?)?;

            // Cross-attention.
            let normed = rms_norm(&stream, &layer.gains[1], self.stream_eps, DType::F32)?;
            let queries = self
                .head_norm(&layer.cross_q.forward(&normed)?, &layer.cross_q_gain)?
                .reshape((count, self.heads, self.head_dim))?;
            let mixed =
                cross_attend(index, &queries)?.reshape((count, self.heads * self.head_dim))?;
            stream = (stream + layer.cross_out.forward(&mixed)?)?;

            // Feed-forward.
            let normed = rms_norm(&stream, &layer.gains[2], self.stream_eps, DType::F32)?;
            let gated = swiglu(&layer.gate_up.forward(&normed)?, DType::F32)?;
            stream = (stream + layer.down.forward(&gated)?)?;
        }
        let picked = match language {
            Some(slot) if slot.before < new => {
                let before = stream
                    .reshape((rows, new, self.hidden))?
                    .narrow(1, slot.before, 1)?
                    .reshape((rows, self.hidden))?;
                let normed = rms_norm(&before, &self.final_gain, self.stream_eps, DType::F32)?;
                Some(
                    self.head
                        .forward(&normed)?
                        .index_select(slot.tokens, 1)?
                        .argmax(1)?,
                )
            }
            _ => None,
        };
        // Only each row's last new position reaches the head.
        let last = if new == 1 {
            stream
        } else {
            stream
                .reshape((rows, new, self.hidden))?
                .narrow(1, new - 1, 1)?
                .reshape((rows, self.hidden))?
        };
        let normed = rms_norm(&last, &self.final_gain, self.stream_eps, DType::F32)?;
        Ok((self.head.forward(&normed)?, picked))
    }
}

/// Where a step also reads which language the decoder hears: the model
/// scores the language token at the prompt's language slot from the encoder
/// memory even when the request left the slot at detection.
#[derive(Clone, Copy)]
pub(crate) struct LanguageSlot<'a> {
    /// Index among the step's new tokens of the token before the slot.
    pub(crate) before: usize,
    /// The language tokens, U32 `[languages]` on the decoder's device.
    pub(crate) tokens: &'a Tensor,
}

/// Positions `start..start + new` for each of `rows` rows.
fn lockstep_positions(rows: usize, start: usize, new: usize) -> Vec<u32> {
    (0..rows)
        .flat_map(|_| start as u32..(start + new) as u32)
        .collect()
}
