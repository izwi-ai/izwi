//! The published `config.json` and the geometry derived from it.
//!
//! Qwen4 is a 40-layer hybrid decoder (three Gated DeltaNet layers, then one
//! QSA sparse-attention layer, ten times) whose residual stream is
//! `hc_count` streams wide, with a hashed n-gram memory ("PLE") added at one
//! DeltaNet layer. Everything the family reads from the config is checked
//! here, and a config this family cannot run fails the load with the reason.

use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};

pub const CONFIG_FILE: &str = "config.json";
pub const GENERATION_CONFIG_FILE: &str = "generation_config.json";

fn config_error(message: impl std::fmt::Display) -> Error {
    Error::ModelLoadError(format!("Qwen4 config: {message}"))
}

#[derive(Debug, Clone, Deserialize)]
struct RawRope {
    rope_theta: f64,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    mrope_interleaved: Option<bool>,
    #[serde(default)]
    rope_type: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(u32),
    Many(Vec<u32>),
}

impl OneOrMany {
    fn first(&self) -> Option<u32> {
        match self {
            Self::One(id) => Some(*id),
            Self::Many(ids) => ids.first().copied(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawText {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    rope_parameters: RawRope,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    num_experts_per_tok: usize,
    num_experts: usize,
    #[serde(default = "enabled")]
    norm_topk_prob: bool,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    full_attention_interval: Option<usize>,
    eos_token_id: OneOrMany,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    output_gate_type: Option<String>,
    hc_count: usize,
    hc_lowrank: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    #[serde(default)]
    ple_embed_dim: Option<usize>,
    #[serde(default = "four")]
    ple_conv_kernel_size: usize,
    #[serde(default = "three")]
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: u64,
    make_ngram_vocab_size_divisible_by: u64,
    #[serde(default = "seed")]
    seed: u64,
    split_ngram_parts: usize,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    #[serde(default)]
    mtp_num_hidden_layers: Option<usize>,
    #[serde(default)]
    num_mtp_layers: Option<usize>,
}

fn enabled() -> bool {
    true
}
fn three() -> usize {
    3
}
fn four() -> usize {
    4
}
fn seed() -> u64 {
    1234
}

#[derive(Debug, Clone, Deserialize)]
struct RawVision {
    depth: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    #[serde(default = "three")]
    in_channels: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
    out_hidden_size: usize,
    num_position_embeddings: usize,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawQuantization {
    quant_method: String,
    weight_block_size: Vec<usize>,
    #[serde(default)]
    modules_to_convert: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    model_type: String,
    text_config: RawText,
    #[serde(default)]
    vision_config: Option<RawVision>,
    #[serde(default)]
    quantization_config: Option<RawQuantization>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
    #[serde(default)]
    tie_word_embeddings: bool,
}

/// The token mixer of a decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// Gated DeltaNet linear attention with a short causal convolution.
    DeltaNet,
    /// Gated softmax attention over the tokens a learned indexer selects.
    Qsa,
}

/// The activation of the gated output norm of the DeltaNet layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGate {
    Sigmoid,
    Silu,
}

/// Gated DeltaNet geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNetGeometry {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub output_gate: OutputGate,
}

impl DeltaNetGeometry {
    pub fn key_width(&self) -> usize {
        self.key_heads * self.key_dim
    }
    pub fn value_width(&self) -> usize {
        self.value_heads * self.value_dim
    }
    /// Channels of the short convolution: query, key and value.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }
    /// Value heads served by one key head (consecutive value heads share it).
    pub fn value_heads_per_key_head(&self) -> usize {
        self.value_heads / self.key_heads
    }
    /// F32 values of one layer's recurrent state.
    pub fn state_values(&self) -> usize {
        self.value_heads * self.key_dim * self.value_dim
    }
}

/// QSA attention and indexer geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaGeometry {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_head_dim: usize,
    /// Tokens attended beyond the query's unfinished block.
    pub budget: usize,
    /// Tokens per index block.
    pub block: usize,
}

impl QsaGeometry {
    /// Index blocks selected per query.
    pub fn selected_blocks(&self) -> usize {
        self.budget / self.block
    }
    /// Most tokens one query attends: the selected blocks plus its unfinished block.
    pub fn max_attended(&self) -> usize {
        self.budget + self.block - 1
    }
    /// The longest context at which every causal token is selected.
    pub fn dense_context(&self) -> usize {
        self.max_attended()
    }
    pub fn group(&self) -> usize {
        self.heads / self.kv_heads
    }
}

/// Multi-stream residual ("hyper-connection") geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidualGeometry {
    pub streams: usize,
    pub rank: usize,
}

/// The hashed n-gram memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleGeometry {
    /// Zero-based decoder layers that add it (the config lists them one-based).
    pub layers: Vec<usize>,
    pub embed_dim: usize,
    pub conv_kernel: usize,
    pub conv_dilation: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub vocab_base: u64,
    pub vocab_multiple: u64,
    pub seed: u64,
    pub split_parts: usize,
    /// The token that ends a segment: n-gram contexts do not reach past it.
    pub segment_token: u32,
}

impl PleGeometry {
    /// Hashed heads: `heads_per_ngram` per n-gram order from 2 to `ngram_size`.
    pub fn heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.heads()
    }
    /// Previous tokens of convolution input each PLE layer keeps.
    pub fn conv_history(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_dilation
    }
    /// Previous tokens an n-gram reads.
    pub fn context(&self) -> usize {
        self.ngram_size - 1
    }
}

/// The vision tower.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub in_channels: usize,
    pub patch: usize,
    pub temporal_patch: usize,
    pub merge: usize,
    pub out_hidden: usize,
    pub position_embeddings: usize,
}

impl Qwen4VisionConfig {
    /// Values of one flattened patch: channels x temporal x patch x patch.
    pub fn patch_values(&self) -> usize {
        self.in_channels * self.temporal_patch * self.patch * self.patch
    }
    /// Side of the learned position grid.
    pub fn position_grid(&self) -> usize {
        (self.position_embeddings as f64).sqrt().round() as usize
    }
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

/// Tokens that frame images and videos in a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionTokens {
    pub image: u32,
    pub video: u32,
    pub start: u32,
    pub end: u32,
}

/// The full model geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    pub hidden: usize,
    pub vocab: usize,
    pub rms_eps: f64,
    pub max_position_embeddings: usize,
    pub layers: Vec<Qwen4LayerKind>,
    pub residual: ResidualGeometry,
    pub deltanet: DeltaNetGeometry,
    pub qsa: QsaGeometry,
    pub rope_theta: f64,
    /// Rotated dimensions of each attention and index head (the first ones).
    pub rotary_dim: usize,
    /// Interleaved M-RoPE sections (temporal, height, width) over `rotary_dim / 2` frequencies.
    pub mrope_section: [usize; 3],
    pub experts: usize,
    pub experts_per_token: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub norm_topk_prob: bool,
    pub ple: PleGeometry,
    /// FP8 block of the routed experts (rows, columns).
    pub fp8_block: (usize, usize),
    pub mtp_layers: usize,
    /// Whether the load serves the MTP head (its two paged layers follow
    /// the trunk's, see `trunk::kv_layers`). A serving choice, never read
    /// from `config.json`; see [`Self::serving_mtp`].
    pub serves_mtp: bool,
    pub vision: Option<Qwen4VisionConfig>,
    pub vision_tokens: Option<VisionTokens>,
}

impl Qwen4Config {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join(CONFIG_FILE);
        let bytes = std::fs::read(&path)
            .map_err(|err| config_error(format!("{}: {err}", path.display())))?;
        Self::from_json(&bytes)
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let raw: RawConfig = serde_json::from_slice(bytes).map_err(config_error)?;
        if raw.model_type != "qwen4_moe" {
            return Err(config_error(format!(
                "model_type is {:?}, expected \"qwen4_moe\"",
                raw.model_type
            )));
        }
        let t = &raw.text_config;
        let layers = layer_kinds(t)?;
        let rope = &t.rope_parameters;
        if let Some(kind) = rope.rope_type.as_deref() {
            if kind != "default" {
                return Err(config_error(format!("rope_type {kind:?} is not supported")));
            }
        }
        let partial = rope
            .partial_rotary_factor
            .or(t.partial_rotary_factor)
            .unwrap_or(1.0);
        let rotary_dim = (t.head_dim as f64 * partial).round() as usize;
        let section = rope
            .mrope_section
            .clone()
            .unwrap_or_else(|| vec![11, 11, 10]);
        if section.len() != 3 || section.iter().sum::<usize>() * 2 != rotary_dim {
            return Err(config_error(format!(
                "mrope_section {section:?} does not cover the {rotary_dim} rotated dimensions"
            )));
        }
        if rope.mrope_interleaved == Some(false) {
            return Err(config_error("only interleaved M-RoPE is supported"));
        }
        let output_gate = match t
            .output_gate_type
            .as_deref()
            .or(t.hidden_act.as_deref())
            .unwrap_or("silu")
        {
            "sigmoid" => OutputGate::Sigmoid,
            "silu" => OutputGate::Silu,
            other => {
                return Err(config_error(format!(
                    "output gate {other:?} is not supported"
                )))
            }
        };
        if t.hidden_act.as_deref().is_some_and(|act| act != "silu") {
            return Err(config_error("hidden_act must be silu"));
        }
        if t.attention_bias {
            return Err(config_error("attention_bias is not supported"));
        }
        if t.tie_word_embeddings || raw.tie_word_embeddings {
            return Err(config_error("tied embeddings are not supported"));
        }
        let segment_token = t
            .eos_token_id
            .first()
            .ok_or_else(|| config_error("eos_token_id is empty"))?;
        let ple = PleGeometry {
            layers: {
                let mut ids = t.ple_layer_ids.clone();
                ids.sort_unstable();
                ids.dedup();
                ids.into_iter()
                    .map(|id| {
                        id.checked_sub(1)
                            .filter(|layer| *layer < layers.len())
                            .ok_or_else(|| {
                                config_error(format!("ple_layer_ids entry {id} is out of range"))
                            })
                    })
                    .collect::<Result<Vec<_>>>()?
            },
            embed_dim: t.ple_embed_dim.unwrap_or(t.hidden_size),
            conv_kernel: t.ple_conv_kernel_size,
            conv_dilation: t.ngram_size,
            ngram_size: t.ngram_size,
            heads_per_ngram: t.heads_per_ngram,
            vocab_base: t.ngram_vocab_size_base,
            vocab_multiple: t.make_ngram_vocab_size_divisible_by,
            seed: t.seed,
            split_parts: t.split_ngram_parts,
            segment_token,
        };
        let quant = raw.quantization_config.as_ref().ok_or_else(|| {
            config_error("quantization_config is missing; the family reads the FP8 checkpoint")
        })?;
        if quant.quant_method != "fp8" || quant.weight_block_size.len() != 2 {
            return Err(config_error(format!(
                "quantization {:?} with block {:?} is not supported",
                quant.quant_method, quant.weight_block_size
            )));
        }
        if !quant
            .modules_to_convert
            .iter()
            .any(|module| module.ends_with("ngram_embedding"))
            && !ple.layers.is_empty()
        {
            return Err(config_error(
                "the n-gram table is expected in FP8 (modules_to_convert)",
            ));
        }
        let vision = raw.vision_config.as_ref().map(|v| Qwen4VisionConfig {
            depth: v.depth,
            hidden: v.hidden_size,
            intermediate: v.intermediate_size,
            heads: v.num_heads,
            in_channels: v.in_channels,
            patch: v.patch_size,
            temporal_patch: v.temporal_patch_size,
            merge: v.spatial_merge_size,
            out_hidden: v.out_hidden_size,
            position_embeddings: v.num_position_embeddings,
        });
        if let Some(v) = raw.vision_config.as_ref() {
            if !v.deepstack_visual_indexes.is_empty() {
                return Err(config_error("deepstack vision features are not supported"));
            }
            if v.hidden_act
                .as_deref()
                .is_some_and(|act| act != "gelu_pytorch_tanh")
            {
                return Err(config_error("vision hidden_act must be gelu_pytorch_tanh"));
            }
        }
        let vision_tokens = match (
            raw.image_token_id,
            raw.video_token_id,
            raw.vision_start_token_id,
            raw.vision_end_token_id,
        ) {
            (Some(image), Some(video), Some(start), Some(end)) => Some(VisionTokens {
                image,
                video,
                start,
                end,
            }),
            _ => None,
        };
        let config = Self {
            hidden: t.hidden_size,
            vocab: t.vocab_size,
            rms_eps: t.rms_norm_eps,
            max_position_embeddings: t.max_position_embeddings.unwrap_or(262_144),
            layers,
            residual: ResidualGeometry {
                streams: t.hc_count,
                rank: t.hc_lowrank,
            },
            deltanet: DeltaNetGeometry {
                key_heads: t.linear_num_key_heads,
                value_heads: t.linear_num_value_heads,
                key_dim: t.linear_key_head_dim,
                value_dim: t.linear_value_head_dim,
                conv_kernel: t.linear_conv_kernel_dim,
                output_gate,
            },
            qsa: QsaGeometry {
                heads: t.num_attention_heads,
                kv_heads: t.num_key_value_heads,
                head_dim: t.head_dim,
                index_heads: t.indexer_n_heads,
                index_head_dim: t.indexer_head_dim,
                budget: t.indexer_budget,
                block: t.indexer_compress_ratio,
            },
            rope_theta: rope.rope_theta,
            rotary_dim,
            mrope_section: [section[0], section[1], section[2]],
            experts: t.num_experts,
            experts_per_token: t.num_experts_per_tok,
            expert_width: t.moe_intermediate_size,
            shared_width: t.shared_expert_intermediate_size,
            norm_topk_prob: t.norm_topk_prob,
            ple,
            fp8_block: (quant.weight_block_size[0], quant.weight_block_size[1]),
            mtp_layers: t.num_mtp_layers.or(t.mtp_num_hidden_layers).unwrap_or(0),
            serves_mtp: false,
            vision,
            vision_tokens,
        };
        config.validate(t.indexer_kv_heads)?;
        Ok(config)
    }

    fn validate(&self, indexer_kv_heads: usize) -> Result<()> {
        let fail = |message: String| Err(config_error(message));
        if self.residual.streams < 2 || self.residual.rank == 0 {
            return fail(format!("hc_count {} must be > 1", self.residual.streams));
        }
        let q = &self.qsa;
        if q.kv_heads == 0 || !q.heads.is_multiple_of(q.kv_heads) {
            return fail(format!(
                "{} heads do not group over {} key heads",
                q.heads, q.kv_heads
            ));
        }
        if indexer_kv_heads != 1 {
            return fail("QSA needs indexer_kv_heads = 1".into());
        }
        if q.block == 0 || q.budget == 0 || !q.budget.is_multiple_of(q.block) {
            return fail(format!(
                "indexer budget {} is not a multiple of block {}",
                q.budget, q.block
            ));
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > q.index_head_dim
        {
            return fail(format!(
                "{} rotated dimensions must be even and fit the {}-dim index head",
                self.rotary_dim, q.index_head_dim
            ));
        }
        let d = &self.deltanet;
        if d.key_heads == 0 || !d.value_heads.is_multiple_of(d.key_heads) {
            return fail(format!(
                "{} value heads do not group over {} key heads",
                d.value_heads, d.key_heads
            ));
        }
        if self.experts_per_token == 0 || self.experts_per_token > self.experts {
            return fail(format!(
                "top-{} of {} experts",
                self.experts_per_token, self.experts
            ));
        }
        let (br, bc) = self.fp8_block;
        if br == 0
            || bc == 0
            || !self.expert_width.is_multiple_of(br)
            || !self.hidden.is_multiple_of(bc)
            || !self.hidden.is_multiple_of(br)
            || !self.expert_width.is_multiple_of(bc)
        {
            return fail(format!(
                "FP8 block {br}x{bc} does not tile the {}x{} experts",
                self.expert_width, self.hidden
            ));
        }
        let p = &self.ple;
        if !p.layers.is_empty() {
            if p.ngram_size < 2 || p.heads() == 0 || !p.embed_dim.is_multiple_of(p.heads()) {
                return fail(format!(
                    "{} n-gram heads do not split {} dims",
                    p.heads(),
                    p.embed_dim
                ));
            }
            if p.conv_kernel < 1 || p.split_parts == 0 {
                return fail("PLE convolution kernel and shard count must be positive".into());
            }
            for &layer in &p.layers {
                if self.layers[layer] != Qwen4LayerKind::DeltaNet {
                    return fail(format!("PLE at layer {layer} is not a DeltaNet layer"));
                }
            }
            if (self.vocab as u64) == 0 || u64::MAX / (self.vocab as u64) < 2 {
                return fail("vocabulary too large for 64-bit n-gram hashing".into());
            }
        }
        if let Some(v) = &self.vision {
            if v.heads == 0 || v.hidden % v.heads != 0 || v.merge == 0 {
                return fail("vision heads must split the tower width".into());
            }
            let grid = v.position_grid();
            if grid * grid != v.position_embeddings {
                return fail(format!(
                    "{} position embeddings are not a square grid",
                    v.position_embeddings
                ));
            }
            if v.out_hidden != self.hidden {
                return fail(format!(
                    "vision output {} differs from hidden {}",
                    v.out_hidden, self.hidden
                ));
            }
            if self.vision_tokens.is_none() {
                return fail("vision tokens are missing".into());
            }
        }
        Ok(())
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// This geometry serving the MTP head; the checkpoint must have exactly
    /// one MTP layer.
    pub fn serving_mtp(mut self) -> Result<Self> {
        if self.mtp_layers != 1 {
            return Err(config_error(format!(
                "MTP drafting needs one MTP layer; the checkpoint has {}",
                self.mtp_layers
            )));
        }
        self.serves_mtp = true;
        Ok(self)
    }

    /// Width of the residual stream: `streams x hidden`.
    pub fn stream_width(&self) -> usize {
        self.residual.streams * self.hidden
    }

    pub fn qsa_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == Qwen4LayerKind::Qsa)
            .map(|(layer, _)| layer)
    }

    pub fn deltanet_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == Qwen4LayerKind::DeltaNet)
            .map(|(layer, _)| layer)
    }

    pub fn qsa_layer_count(&self) -> usize {
        self.qsa_layers().count()
    }

    pub fn deltanet_layer_count(&self) -> usize {
        self.deltanet_layers().count()
    }

    /// The index among the PLE layers of decoder layer `layer`, if it adds the n-gram memory.
    pub fn ple_index(&self, layer: usize) -> Option<usize> {
        self.ple.layers.iter().position(|&l| l == layer)
    }

    /// Width of `q_proj`'s output: a query and an output gate per head.
    pub fn q_proj_rows(&self) -> usize {
        2 * self.qsa.heads * self.qsa.head_dim
    }
}

fn layer_kinds(t: &RawText) -> Result<Vec<Qwen4LayerKind>> {
    let kinds = match &t.layer_types {
        Some(types) => types
            .iter()
            .map(|kind| match kind.as_str() {
                "linear_attention" => Ok(Qwen4LayerKind::DeltaNet),
                // The published config says `full_attention` for the QSA layers.
                "full_attention" | "indexed_attention" => Ok(Qwen4LayerKind::Qsa),
                other => Err(config_error(format!(
                    "layer type {other:?} is not supported"
                ))),
            })
            .collect::<Result<Vec<_>>>()?,
        None => {
            let interval = t.full_attention_interval.unwrap_or(4).max(1);
            (0..t.num_hidden_layers)
                .map(|layer| {
                    if (layer + 1) % interval == 0 {
                        Qwen4LayerKind::Qsa
                    } else {
                        Qwen4LayerKind::DeltaNet
                    }
                })
                .collect()
        }
    };
    if kinds.len() != t.num_hidden_layers {
        return Err(config_error(format!(
            "{} layer types for {} layers",
            kinds.len(),
            t.num_hidden_layers
        )));
    }
    Ok(kinds)
}

/// Stop tokens and sampling defaults of `generation_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4GenerationConfig {
    pub stop_tokens: Vec<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
}

impl Qwen4GenerationConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join(GENERATION_CONFIG_FILE);
        match std::fs::read(&path) {
            Ok(bytes) => Self::from_json(&bytes),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                stop_tokens: Vec::new(),
                temperature: None,
                top_p: None,
                top_k: None,
            }),
            Err(err) => Err(config_error(format!("{}: {err}", path.display()))),
        }
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        #[derive(Deserialize)]
        struct Raw {
            #[serde(default)]
            eos_token_id: Option<OneOrMany>,
            #[serde(default)]
            temperature: Option<f32>,
            #[serde(default)]
            top_p: Option<f32>,
            #[serde(default)]
            top_k: Option<usize>,
        }
        let raw: Raw = serde_json::from_slice(bytes).map_err(config_error)?;
        let stop_tokens = match raw.eos_token_id {
            None => Vec::new(),
            Some(OneOrMany::One(id)) => vec![id],
            Some(OneOrMany::Many(ids)) => ids,
        };
        Ok(Self {
            stop_tokens,
            temperature: raw.temperature,
            top_p: raw.top_p,
            top_k: raw.top_k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    #[test]
    fn published_config_reads_as_the_known_geometry() {
        let config = Qwen4Config::load(&fixture("qwen4")).unwrap();
        assert_eq!(config.hidden, 2048);
        assert_eq!(config.vocab, 248_320);
        assert_eq!(config.layer_count(), 40);
        assert_eq!(
            config.qsa_layers().collect::<Vec<_>>(),
            (0..10).map(|i| 4 * i + 3).collect::<Vec<_>>()
        );
        assert_eq!(
            config.residual,
            ResidualGeometry {
                streams: 4,
                rank: 256
            }
        );
        assert_eq!(config.stream_width(), 8192);
        assert_eq!(config.deltanet.output_gate, OutputGate::Sigmoid);
        assert_eq!(config.deltanet.conv_channels(), 8192);
        assert_eq!(config.deltanet.value_heads_per_key_head(), 2);
        assert_eq!(config.qsa.group(), 8);
        assert_eq!(config.qsa.selected_blocks(), 512);
        assert_eq!(config.qsa.dense_context(), 2051);
        assert_eq!(config.rotary_dim, 64);
        assert_eq!(config.mrope_section, [11, 11, 10]);
        assert_eq!(config.rope_theta, 1e7);
        assert_eq!(config.ple.layers, vec![1]);
        assert_eq!(config.ple.heads(), 16);
        assert_eq!(config.ple.head_dim(), 128);
        assert_eq!(config.ple.conv_dilation, 3);
        assert_eq!(config.ple.conv_history(), 9);
        assert_eq!(config.ple.segment_token, 248_044);
        assert_eq!(config.fp8_block, (128, 128));
        assert_eq!(config.mtp_layers, 1);
        assert_eq!(config.max_position_embeddings, 1_048_576);
        let vision = config.vision.as_ref().unwrap();
        assert_eq!(
            (vision.depth, vision.hidden, vision.position_grid()),
            (27, 1152, 48)
        );
        assert_eq!(vision.patch_values(), 1536);
        assert_eq!(config.vision_tokens.unwrap().image, 248_056);
    }

    #[test]
    fn generation_config_stops_on_both_end_tokens() {
        let generation = Qwen4GenerationConfig::load(&fixture("qwen4")).unwrap();
        assert_eq!(generation.stop_tokens, vec![248_046, 248_044]);
        assert_eq!(generation.top_k, Some(20));
    }

    #[test]
    fn tiny_golden_config_reads() {
        let config = Qwen4Config::load(&fixture("qwen4_golden")).unwrap();
        assert_eq!(config.layer_count(), 8);
        assert_eq!(config.qsa.selected_blocks(), 2);
        assert_eq!(config.fp8_block, (16, 16));
        assert_eq!(config.ple.heads(), 4);
    }

    fn edited(edit: impl Fn(&mut serde_json::Value)) -> Result<Qwen4Config> {
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture("qwen4").join(CONFIG_FILE)).unwrap())
                .unwrap();
        edit(&mut value);
        Qwen4Config::from_json(&serde_json::to_vec(&value).unwrap())
    }

    #[test]
    fn unsupported_configs_fail_with_the_reason() {
        let err = edited(|v| v["model_type"] = "qwen3_5_moe".into()).unwrap_err();
        assert!(err.to_string().contains("model_type"), "{err}");
        let err = edited(|v| v["text_config"]["indexer_kv_heads"] = 2.into()).unwrap_err();
        assert!(err.to_string().contains("indexer_kv_heads"), "{err}");
        let err = edited(|v| v["text_config"]["indexer_budget"] = 2047.into()).unwrap_err();
        assert!(err.to_string().contains("budget"), "{err}");
        let err =
            edited(|v| v["text_config"]["ple_layer_ids"] = serde_json::json!([4])).unwrap_err();
        assert!(err.to_string().contains("not a DeltaNet layer"), "{err}");
        let err = edited(|v| v["text_config"]["output_gate_type"] = "relu".into()).unwrap_err();
        assert!(err.to_string().contains("output gate"), "{err}");
        let err = edited(|v| {
            v["quantization_config"]["weight_block_size"] = serde_json::json!([96, 128]);
        })
        .unwrap_err();
        assert!(err.to_string().contains("FP8 block"), "{err}");
        let err = edited(|v| v["text_config"]["layer_types"][3] = "sliding_attention".into())
            .unwrap_err();
        assert!(err.to_string().contains("layer type"), "{err}");
    }
}
