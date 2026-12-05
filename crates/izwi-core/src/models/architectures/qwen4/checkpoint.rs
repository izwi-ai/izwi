//! The published checkpoint: memory map, census and tensor access.
//!
//! The census derives the exact tensor set (name, stored dtype, shape) from
//! the config and fails the load on any missing, extra or reshaped tensor
//! before a byte is read. Its grouped form (layer and expert numbers folded
//! to `N`) is the checked-in `tests/fixtures/qwen4/tensor_census.txt`, read
//! from all 33 published headers.
//!
//! Stored forms:
//! * routed experts (`mlp.experts.{e}.{gate,up,down}_proj`): FP8 E4M3 with
//!   F32 `weight_scale_inv` block scales, the product `code * scale` is the
//!   weight (no inversion despite the name);
//! * the n-gram table: `split_ngram_parts` FP8 shards of equal rows with one
//!   BF16 `weight_scale` for all of them; it is never copied, rows are read
//!   from the mapping ([`NgramTable`]);
//! * everything else BF16; the n-gram constants I64.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use half::bf16;
use memmap2::Mmap;
use safetensors::tensor::Dtype;
use safetensors::SafeTensors;
use serde::Deserialize;

use super::config::{Qwen4Config, Qwen4LayerKind};
use crate::error::{Error, Result};
use crate::kernels::cuda::fp8::decode_e4m3fn;

pub const INDEX_FILE: &str = "model.safetensors.index.json";
pub const SINGLE_FILE: &str = "model.safetensors";
pub const TEXT_PREFIX: &str = "model.language_model";
pub const VISION_PREFIX: &str = "model.visual";
pub const MTP_PREFIX: &str = "mtp";
pub const LM_HEAD: &str = "lm_head.weight";
pub const FP8_SCALE_SUFFIX: &str = "weight_scale_inv";

fn load_error(message: impl std::fmt::Display) -> Error {
    Error::ModelLoadError(format!("Qwen4 checkpoint: {message}"))
}

/// How a tensor is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stored {
    Bf16,
    F32,
    Fp8,
    I64,
}

impl Stored {
    fn admits(self, dtype: Dtype) -> bool {
        matches!(
            (self, dtype),
            (Self::Bf16, Dtype::BF16)
                | (Self::F32, Dtype::F32)
                | (Self::Fp8, Dtype::F8_E4M3)
                | (Self::I64, Dtype::I64)
        )
    }

    /// The dtype name the published header uses.
    pub fn published_name(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::Fp8 => "F8_E4M3",
            Self::I64 => "I64",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CensusEntry {
    pub name: String,
    pub stored: Stored,
    pub shape: Vec<usize>,
}

fn entry(out: &mut Vec<CensusEntry>, name: impl Into<String>, stored: Stored, shape: &[usize]) {
    out.push(CensusEntry {
        name: name.into(),
        stored,
        shape: shape.to_vec(),
    });
}

pub fn layer_prefix(layer: usize) -> String {
    format!("{TEXT_PREFIX}.layers.{layer}")
}

pub fn mtp_layer_prefix(layer: usize) -> String {
    format!("{MTP_PREFIX}.layers.{layer}")
}

/// The module of expert `expert`'s projection `proj` under the layer prefix `layer`.
pub fn expert_module(layer: &str, expert: usize, proj: &str) -> String {
    format!("{layer}.mlp.experts.{expert}.{proj}")
}

/// The n-gram table shard `shard` of the PLE layer `layer`.
pub fn ngram_shard(layer: usize, shard: usize) -> String {
    format!(
        "{}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight",
        layer_prefix(layer)
    )
}

fn gated_residual_entries(
    out: &mut Vec<CensusEntry>,
    prefix: &str,
    config: &Qwen4Config,
    inject: bool,
) {
    let width = config.stream_width();
    let rank = config.residual.rank;
    entry(
        out,
        format!("{prefix}.hc_norm.weight"),
        Stored::Bf16,
        &[width],
    );
    entry(
        out,
        format!("{prefix}.input_mix_weight_down.weight"),
        Stored::Bf16,
        &[rank, width],
    );
    entry(
        out,
        format!("{prefix}.input_mix_weight_up.weight"),
        Stored::Bf16,
        &[width, rank],
    );
    if inject {
        entry(
            out,
            format!("{prefix}.block_inject_weight.weight"),
            Stored::Bf16,
            &[config.residual.streams, width],
        );
    }
}

fn moe_entries(out: &mut Vec<CensusEntry>, layer: &str, config: &Qwen4Config) {
    let (h, i, si) = (config.hidden, config.expert_width, config.shared_width);
    let (br, bc) = config.fp8_block;
    for e in 0..config.experts {
        for (proj, rows, cols) in [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
            let module = expert_module(layer, e, proj);
            entry(out, format!("{module}.weight"), Stored::Fp8, &[rows, cols]);
            entry(
                out,
                format!("{module}.{FP8_SCALE_SUFFIX}"),
                Stored::F32,
                &[rows.div_ceil(br), cols.div_ceil(bc)],
            );
        }
    }
    entry(
        out,
        format!("{layer}.mlp.gate.weight"),
        Stored::Bf16,
        &[config.experts, h],
    );
    entry(
        out,
        format!("{layer}.mlp.shared_expert.gate_proj.weight"),
        Stored::Bf16,
        &[si, h],
    );
    entry(
        out,
        format!("{layer}.mlp.shared_expert.up_proj.weight"),
        Stored::Bf16,
        &[si, h],
    );
    entry(
        out,
        format!("{layer}.mlp.shared_expert.down_proj.weight"),
        Stored::Bf16,
        &[h, si],
    );
    entry(
        out,
        format!("{layer}.mlp.shared_expert_gate.weight"),
        Stored::Bf16,
        &[1, h],
    );
}

fn qsa_entries(out: &mut Vec<CensusEntry>, layer: &str, config: &Qwen4Config) {
    let h = config.hidden;
    let q = &config.qsa;
    let a = format!("{layer}.self_attn");
    entry(
        out,
        format!("{a}.q_proj.weight"),
        Stored::Bf16,
        &[config.q_proj_rows(), h],
    );
    entry(
        out,
        format!("{a}.k_proj.weight"),
        Stored::Bf16,
        &[q.kv_heads * q.head_dim, h],
    );
    entry(
        out,
        format!("{a}.v_proj.weight"),
        Stored::Bf16,
        &[q.kv_heads * q.head_dim, h],
    );
    entry(
        out,
        format!("{a}.o_proj.weight"),
        Stored::Bf16,
        &[h, q.heads * q.head_dim],
    );
    entry(
        out,
        format!("{a}.q_norm.weight"),
        Stored::Bf16,
        &[q.head_dim],
    );
    entry(
        out,
        format!("{a}.k_norm.weight"),
        Stored::Bf16,
        &[q.head_dim],
    );
    entry(
        out,
        format!("{a}.indexer.index_qk_proj.weight"),
        Stored::Bf16,
        &[(q.index_heads + 1) * q.index_head_dim, h],
    );
    entry(
        out,
        format!("{a}.indexer.q_layernorm.weight"),
        Stored::Bf16,
        &[q.index_head_dim],
    );
    entry(
        out,
        format!("{a}.indexer.k_layernorm.weight"),
        Stored::Bf16,
        &[q.index_head_dim],
    );
}

fn deltanet_entries(out: &mut Vec<CensusEntry>, layer: &str, config: &Qwen4Config) {
    let h = config.hidden;
    let d = &config.deltanet;
    let x = format!("{layer}.linear_attn");
    entry(out, format!("{x}.A_log"), Stored::Bf16, &[d.value_heads]);
    entry(out, format!("{x}.dt_bias"), Stored::Bf16, &[d.value_heads]);
    entry(
        out,
        format!("{x}.conv1d.weight"),
        Stored::Bf16,
        &[d.conv_channels(), 1, d.conv_kernel],
    );
    entry(
        out,
        format!("{x}.in_proj_qkv.weight"),
        Stored::Bf16,
        &[d.conv_channels(), h],
    );
    entry(
        out,
        format!("{x}.in_proj_z.weight"),
        Stored::Bf16,
        &[d.value_width(), h],
    );
    entry(
        out,
        format!("{x}.in_proj_a.weight"),
        Stored::Bf16,
        &[d.value_heads, h],
    );
    entry(
        out,
        format!("{x}.in_proj_b.weight"),
        Stored::Bf16,
        &[d.value_heads, h],
    );
    entry(
        out,
        format!("{x}.norm.weight"),
        Stored::Bf16,
        &[d.value_dim],
    );
    entry(
        out,
        format!("{x}.out_proj.weight"),
        Stored::Bf16,
        &[h, d.value_width()],
    );
}

fn ple_entries(out: &mut Vec<CensusEntry>, layer: usize, config: &Qwen4Config) -> Result<()> {
    let p = &config.ple;
    let l = layer_prefix(layer);
    let width = config.stream_width();
    let ple_index = config.ple_index(layer).expect("a PLE layer");
    let layout = super::ngram::head_layout(p, ple_index);
    let parts = p.split_parts as u64;
    if !layout.padded_total.is_multiple_of(parts) {
        return Err(load_error(format!(
            "{} n-gram rows do not split into {parts} shards",
            layout.padded_total
        )));
    }
    let rows = (layout.padded_total / parts) as usize;
    let e = format!("{l}.ple.ple_embedding");
    entry(
        out,
        format!("{l}.ple.key_proj.weight"),
        Stored::Bf16,
        &[width, p.embed_dim],
    );
    entry(
        out,
        format!("{l}.ple.value_proj.weight"),
        Stored::Bf16,
        &[config.hidden, p.embed_dim],
    );
    for norm in ["norm_key", "norm_query", "norm_conv"] {
        entry(
            out,
            format!("{l}.ple.{norm}.weight"),
            Stored::Bf16,
            &[width],
        );
    }
    entry(
        out,
        format!("{l}.ple.conv1d.weight"),
        Stored::Bf16,
        &[width, 1, p.conv_kernel],
    );
    entry(
        out,
        format!("{e}.layer_multipliers"),
        Stored::I64,
        &[p.ngram_size],
    );
    entry(
        out,
        format!("{e}.ngram_heads_offsets"),
        Stored::I64,
        &[p.heads()],
    );
    entry(
        out,
        format!("{e}.ngram_heads_vocab_sizes"),
        Stored::I64,
        &[p.heads()],
    );
    entry(
        out,
        format!("{e}.ngram_embedding.weight_scale"),
        Stored::Bf16,
        &[1],
    );
    for shard in 0..p.split_parts {
        entry(
            out,
            ngram_shard(layer, shard),
            Stored::Fp8,
            &[rows, p.head_dim()],
        );
    }
    Ok(())
}

fn vision_entries(out: &mut Vec<CensusEntry>, config: &Qwen4Config) {
    let Some(v) = &config.vision else { return };
    let b = VISION_PREFIX;
    let w = v.hidden;
    let merged = v.merge * v.merge * w;
    for block in 0..v.depth {
        let l = format!("{b}.blocks.{block}");
        for (name, shape) in [
            ("attn.qkv.weight", vec![3 * w, w]),
            ("attn.qkv.bias", vec![3 * w]),
            ("attn.proj.weight", vec![w, w]),
            ("attn.proj.bias", vec![w]),
            ("mlp.linear_fc1.weight", vec![v.intermediate, w]),
            ("mlp.linear_fc1.bias", vec![v.intermediate]),
            ("mlp.linear_fc2.weight", vec![w, v.intermediate]),
            ("mlp.linear_fc2.bias", vec![w]),
            ("norm1.weight", vec![w]),
            ("norm1.bias", vec![w]),
            ("norm2.weight", vec![w]),
            ("norm2.bias", vec![w]),
        ] {
            entry(out, format!("{l}.{name}"), Stored::Bf16, &shape);
        }
    }
    entry(out, format!("{b}.merger.norm.weight"), Stored::Bf16, &[w]);
    entry(out, format!("{b}.merger.norm.bias"), Stored::Bf16, &[w]);
    entry(
        out,
        format!("{b}.merger.linear_fc1.weight"),
        Stored::Bf16,
        &[merged, merged],
    );
    entry(
        out,
        format!("{b}.merger.linear_fc1.bias"),
        Stored::Bf16,
        &[merged],
    );
    entry(
        out,
        format!("{b}.merger.linear_fc2.weight"),
        Stored::Bf16,
        &[config.hidden, merged],
    );
    entry(
        out,
        format!("{b}.merger.linear_fc2.bias"),
        Stored::Bf16,
        &[config.hidden],
    );
    entry(
        out,
        format!("{b}.patch_embed.proj.weight"),
        Stored::Bf16,
        &[w, v.in_channels, v.temporal_patch, v.patch, v.patch],
    );
    entry(
        out,
        format!("{b}.patch_embed.proj.bias"),
        Stored::Bf16,
        &[w],
    );
    entry(
        out,
        format!("{b}.pos_embed.weight"),
        Stored::Bf16,
        &[v.position_embeddings, w],
    );
}

fn mtp_entries(out: &mut Vec<CensusEntry>, config: &Qwen4Config) {
    if config.mtp_layers == 0 {
        return;
    }
    let h = config.hidden;
    entry(
        out,
        format!("{MTP_PREFIX}.fc_embedding.weight"),
        Stored::Bf16,
        &[h, h],
    );
    entry(
        out,
        format!("{MTP_PREFIX}.fc_hidden.weight"),
        Stored::Bf16,
        &[h, h],
    );
    entry(
        out,
        format!("{MTP_PREFIX}.pre_fc_norm_embedding.weight"),
        Stored::Bf16,
        &[h],
    );
    entry(
        out,
        format!("{MTP_PREFIX}.pre_fc_norm_hidden.weight"),
        Stored::Bf16,
        &[config.stream_width()],
    );
    gated_residual_entries(
        out,
        &format!("{MTP_PREFIX}.hyper_connection_mixer"),
        config,
        false,
    );
    for layer in 0..config.mtp_layers {
        let l = mtp_layer_prefix(layer);
        gated_residual_entries(out, &format!("{l}.attn_hyper_connection"), config, true);
        gated_residual_entries(out, &format!("{l}.mlp_hyper_connection"), config, true);
        qsa_entries(out, &l, config);
        moe_entries(out, &l, config);
    }
}

/// Every tensor of a checkpoint with `config`'s geometry, sorted by name.
pub fn expected_census(config: &Qwen4Config) -> Result<Vec<CensusEntry>> {
    let mut out = Vec::new();
    let (h, v) = (config.hidden, config.vocab);
    entry(&mut out, LM_HEAD, Stored::Bf16, &[v, h]);
    entry(
        &mut out,
        format!("{TEXT_PREFIX}.embed_tokens.weight"),
        Stored::Bf16,
        &[v, h],
    );
    gated_residual_entries(
        &mut out,
        &format!("{TEXT_PREFIX}.hyper_connection_mixer"),
        config,
        false,
    );
    for (layer, kind) in config.layers.iter().enumerate() {
        let l = layer_prefix(layer);
        gated_residual_entries(
            &mut out,
            &format!("{l}.attn_hyper_connection"),
            config,
            true,
        );
        gated_residual_entries(&mut out, &format!("{l}.mlp_hyper_connection"), config, true);
        match kind {
            Qwen4LayerKind::DeltaNet => deltanet_entries(&mut out, &l, config),
            Qwen4LayerKind::Qsa => qsa_entries(&mut out, &l, config),
        }
        moe_entries(&mut out, &l, config);
        if config.ple_index(layer).is_some() {
            ple_entries(&mut out, layer, config)?;
        }
    }
    vision_entries(&mut out, config);
    mtp_entries(&mut out, config);
    out.sort();
    Ok(out)
}

/// The census grouped as the fixture writes it: `count name dtype [shape]`,
/// numbers in dotted name segments (and `shard_k`) folded to `N`, sorted by name.
pub fn grouped_census(entries: &[CensusEntry]) -> Vec<String> {
    let mut groups: BTreeMap<(String, &'static str, String), usize> = BTreeMap::new();
    for e in entries {
        let name = e
            .name
            .split('.')
            .map(|part| {
                if !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) {
                    "N".to_string()
                } else if let Some(rest) = part.strip_prefix("shard_") {
                    if rest.bytes().all(|b| b.is_ascii_digit()) {
                        "shard_N".to_string()
                    } else {
                        part.to_string()
                    }
                } else {
                    part.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(".");
        let shape = format!(
            "[{}]",
            e.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        *groups
            .entry((name, e.stored.published_name(), shape))
            .or_default() += 1;
    }
    groups
        .into_iter()
        .map(|((name, dtype, shape), count)| format!("{count} {name} {dtype} {shape}"))
        .collect()
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
struct Located {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// The weight files of a model directory: the index's, or the single file.
pub fn weight_files(dir: &Path) -> Result<Vec<String>> {
    let index_path = dir.join(INDEX_FILE);
    if !index_path.exists() {
        return Ok(vec![SINGLE_FILE.to_string()]);
    }
    let bytes = std::fs::read(&index_path)
        .map_err(|err| load_error(format!("{}: {err}", index_path.display())))?;
    let index: Index = serde_json::from_slice(&bytes)
        .map_err(|err| load_error(format!("{}: {err}", index_path.display())))?;
    let files = index
        .weight_map
        .values()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    if files.is_empty() {
        return Err(load_error("the index names no weight file"));
    }
    if let Some(file) = files
        .iter()
        .find(|file| file.contains('/') || file.contains('\\') || file.contains(".."))
    {
        return Err(load_error(format!("the index names a path, {file:?}")));
    }
    Ok(files)
}

/// One routed expert projection as stored: E4M3 codes and F32 block scales.
pub struct Fp8Block<'a> {
    pub codes: &'a [u8],
    /// `[rows / block_rows, cols / block_cols]`, row-major.
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub block: (usize, usize),
}

impl Fp8Block<'_> {
    /// The scale of element `(row, col)`.
    pub fn scale(&self, row: usize, col: usize) -> f32 {
        let scale_cols = self.cols.div_ceil(self.block.1);
        self.scales[(row / self.block.0) * scale_cols + col / self.block.1]
    }

    /// Row `row` exactly dequantized (`code * scale` in F32).
    pub fn row(&self, row: usize, out: &mut [f32]) {
        let codes = &self.codes[row * self.cols..(row + 1) * self.cols];
        let scale_cols = self.cols.div_ceil(self.block.1);
        let scales = &self.scales[(row / self.block.0) * scale_cols..][..scale_cols];
        for (block, (codes, out)) in codes
            .chunks(self.block.1)
            .zip(out.chunks_mut(self.block.1))
            .enumerate()
        {
            let scale = scales[block];
            for (value, &code) in out.iter_mut().zip(codes) {
                *value = decode_e4m3fn(code) * scale;
            }
        }
    }

    /// The whole weight exactly dequantized, `[rows, cols]` row-major.
    pub fn dequantized(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        for (row, values) in out.chunks_exact_mut(self.cols).enumerate() {
            self.row(row, values);
        }
        out
    }
}

/// The n-gram table of one PLE layer, read from the mapped shards.
#[derive(Clone)]
pub struct NgramTable {
    /// `(map, byte start)` of each shard's rows.
    shards: Vec<(Arc<Mmap>, usize)>,
    rows_per_shard: usize,
    dim: usize,
    scale: f32,
}

impl std::fmt::Debug for NgramTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NgramTable")
            .field("shards", &self.shards.len())
            .field("rows_per_shard", &self.rows_per_shard)
            .field("dim", &self.dim)
            .field("scale", &self.scale)
            .finish()
    }
}

impl NgramTable {
    pub fn rows(&self) -> usize {
        self.shards.len() * self.rows_per_shard
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// The stored codes of row `row`.
    pub fn row_codes(&self, row: u64) -> Result<&[u8]> {
        let row = usize::try_from(row).map_err(|_| load_error("n-gram row past usize"))?;
        if row >= self.rows() {
            return Err(Error::InferenceError(format!(
                "n-gram row {row} is past the table's {} rows",
                self.rows()
            )));
        }
        let (map, start) = &self.shards[row / self.rows_per_shard];
        let at = start + (row % self.rows_per_shard) * self.dim;
        Ok(&map[at..at + self.dim])
    }

    /// Rows `rows` dequantized into `out` (`rows.len() * dim` F32): `code * scale`.
    pub fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<()> {
        if out.len() != rows.len() * self.dim {
            return Err(Error::InferenceError(
                "n-gram gather output has the wrong length".into(),
            ));
        }
        let decode = |(&row, out): (&u64, &mut [f32])| -> Result<()> {
            for (value, &code) in out.iter_mut().zip(self.row_codes(row)?) {
                *value = decode_e4m3fn(code) * self.scale;
            }
            Ok(())
        };
        // A row not yet in the page cache faults on first touch; a prefill's
        // thousands of rows fault in parallel.
        if rows.len() >= PARALLEL_GATHER_ROWS {
            use rayon::prelude::*;
            rows.par_iter()
                .zip(out.par_chunks_exact_mut(self.dim))
                .try_for_each(decode)
        } else {
            rows.iter()
                .zip(out.chunks_exact_mut(self.dim))
                .try_for_each(decode)
        }
    }

    /// Asks the kernel to read the table ahead (a hint; the table works without it).
    pub fn advise_willneed(&self) {
        #[cfg(unix)]
        for (map, start) in &self.shards {
            let len = self.rows_per_shard * self.dim;
            let _ = map.advise_range(memmap2::Advice::WillNeed, *start, len);
        }
    }

    pub fn stored_bytes(&self) -> u64 {
        (self.rows() * self.dim) as u64
    }
}

/// Gathers of at least this many n-gram rows run on the thread pool.
const PARALLEL_GATHER_ROWS: usize = 64;

/// A BF16 matrix read row by row from the mapping (the token embeddings).
#[derive(Clone)]
pub struct MappedRows {
    map: Arc<Mmap>,
    start: usize,
    rows: usize,
    cols: usize,
}

impl std::fmt::Debug for MappedRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedRows")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl MappedRows {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Row `row` as F32 into `out` (`cols` values).
    pub fn row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows || out.len() != self.cols {
            return Err(Error::InvalidInput(format!(
                "row {row} of a [{}, {}] table",
                self.rows, self.cols
            )));
        }
        let at = self.start + row * self.cols * 2;
        for (value, pair) in out
            .iter_mut()
            .zip(self.map[at..at + self.cols * 2].as_chunks::<2>().0)
        {
            *value = bf16::from_le_bytes(*pair).to_f32();
        }
        Ok(())
    }
}

/// The memory-mapped checkpoint.
pub struct Qwen4Checkpoint {
    dir: PathBuf,
    files: Vec<String>,
    maps: Vec<Arc<Mmap>>,
    tensors: BTreeMap<String, Located>,
    fp8_block: (usize, usize),
}

impl std::fmt::Debug for Qwen4Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Checkpoint")
            .field("dir", &self.dir)
            .field("files", &self.files.len())
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

impl Qwen4Checkpoint {
    /// Maps the weight files and checks the census against `config`.
    pub fn open(dir: &Path, config: &Qwen4Config) -> Result<Self> {
        let files = weight_files(dir)?;
        let mut maps = Vec::with_capacity(files.len());
        let mut tensors = BTreeMap::new();
        for (file_index, file) in files.iter().enumerate() {
            let path = dir.join(file);
            let handle = File::open(&path)
                .map_err(|err| load_error(format!("{}: {err}", path.display())))?;
            // SAFETY: the model directory is not modified while it is loaded.
            let map = unsafe { Mmap::map(&handle) }
                .map_err(|err| load_error(format!("{}: {err}", path.display())))?;
            let (header_len, metadata) = SafeTensors::read_metadata(&map)
                .map_err(|err| load_error(format!("{}: {err}", path.display())))?;
            let data_start = 8 + header_len;
            for (name, info) in metadata.tensors() {
                let (start, end) = info.data_offsets;
                let (start, end) = (data_start + start, data_start + end);
                if end > map.len() || start > end {
                    return Err(load_error(format!("`{name}` runs past the end of {file}")));
                }
                let located = Located {
                    file: file_index,
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    start,
                    end,
                };
                if tensors.insert(name.clone(), located).is_some() {
                    return Err(load_error(format!("`{name}` is stored twice")));
                }
            }
            maps.push(Arc::new(map));
        }
        let checkpoint = Self {
            dir: dir.to_path_buf(),
            files,
            maps,
            tensors,
            fp8_block: config.fp8_block,
        };
        checkpoint.verify_census(config)?;
        checkpoint.verify_ngram_constants(config)?;
        Ok(checkpoint)
    }

    fn verify_census(&self, config: &Qwen4Config) -> Result<()> {
        let expected = expected_census(config)?;
        let names = expected
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<BTreeSet<_>>();
        let mut problems = Vec::new();
        for entry in &expected {
            match self.tensors.get(&entry.name) {
                None => problems.push(format!("missing `{}`", entry.name)),
                Some(found) => {
                    if !entry.stored.admits(found.dtype) || found.shape != entry.shape {
                        problems.push(format!(
                            "`{}` is {:?} {:?}, expected {} {:?}",
                            entry.name,
                            found.dtype,
                            found.shape,
                            entry.stored.published_name(),
                            entry.shape
                        ));
                    }
                }
            }
        }
        for name in self.tensors.keys() {
            if !names.contains(name.as_str()) {
                problems.push(format!("unexpected `{name}`"));
            }
        }
        if problems.is_empty() {
            return Ok(());
        }
        let shown = problems
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        Err(load_error(format!(
            "{} tensors differ from the config's geometry: {shown}",
            problems.len()
        )))
    }

    /// The stored n-gram multipliers, head sizes and offsets must be the recomputed ones.
    fn verify_ngram_constants(&self, config: &Qwen4Config) -> Result<()> {
        for (ple_index, &layer) in config.ple.layers.iter().enumerate() {
            let e = format!("{}.ple.ple_embedding", layer_prefix(layer));
            let hasher = super::ngram::NgramHasher::new(&config.ple, config.vocab, ple_index);
            hasher.verify_stored(
                &self.i64_values(&format!("{e}.layer_multipliers"))?,
                &self.i64_values(&format!("{e}.ngram_heads_vocab_sizes"))?,
                &self.i64_values(&format!("{e}.ngram_heads_offsets"))?,
            )?;
        }
        Ok(())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn files(&self) -> &[String] {
        &self.files
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn located(&self, name: &str) -> Result<&Located> {
        self.tensors
            .get(name)
            .ok_or_else(|| load_error(format!("`{name}` is missing")))
    }

    fn bytes(&self, located: &Located) -> &[u8] {
        &self.maps[located.file][located.start..located.end]
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.located(name)?.shape)
    }

    /// Stored bytes of every tensor whose name starts with `prefix`.
    pub fn stored_bytes_under(&self, prefix: &str) -> u64 {
        self.tensors
            .iter()
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(_, located)| (located.end - located.start) as u64)
            .sum()
    }

    fn check_shape(&self, name: &str, located: &Located, shape: &[usize]) -> Result<()> {
        if located.shape != shape {
            return Err(load_error(format!(
                "`{name}` is {:?}, expected {shape:?}",
                located.shape
            )));
        }
        Ok(())
    }

    /// The BF16 (or F32) tensor `name` of shape `shape` as host F32.
    pub fn host_f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let located = self.located(name)?;
        self.check_shape(name, located, shape)?;
        let bytes = self.bytes(located);
        match located.dtype {
            Dtype::BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| bf16::from_le_bytes(*pair).to_f32())
                .collect()),
            Dtype::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|quad| f32::from_le_bytes(*quad))
                .collect()),
            other => Err(load_error(format!("`{name}` has dtype {other:?}"))),
        }
    }

    /// The raw little-endian BF16 bytes of `name` (shape checked).
    pub fn bf16_bytes(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        let located = self.located(name)?;
        self.check_shape(name, located, shape)?;
        if located.dtype != Dtype::BF16 {
            return Err(load_error(format!(
                "`{name}` is {:?}, expected BF16",
                located.dtype
            )));
        }
        Ok(self.bytes(located))
    }

    /// The BF16 tensor `name` on `device` as `dtype`: BF16 uploads the mapped
    /// bytes as they are, anything else converts through host F32.
    pub fn tensor(
        &self,
        name: &str,
        shape: &[usize],
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        if dtype == DType::BF16 {
            let bytes = self.bf16_bytes(name, shape)?;
            return Ok(Tensor::from_raw_buffer(bytes, DType::BF16, shape, device)?);
        }
        let values = self.host_f32(name, shape)?;
        Ok(Tensor::from_vec(values, shape, &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(device)?)
    }

    /// The BF16 matrix `name` (`[rows, cols]`) read from the mapping.
    pub fn mapped_rows(&self, name: &str, rows: usize, cols: usize) -> Result<MappedRows> {
        let located = self.located(name)?;
        self.check_shape(name, located, &[rows, cols])?;
        if located.dtype != Dtype::BF16 {
            return Err(load_error(format!(
                "`{name}` is {:?}, expected BF16",
                located.dtype
            )));
        }
        Ok(MappedRows {
            map: self.maps[located.file].clone(),
            start: located.start,
            rows,
            cols,
        })
    }

    pub fn i64_values(&self, name: &str) -> Result<Vec<i64>> {
        let located = self.located(name)?;
        if located.dtype != Dtype::I64 {
            return Err(load_error(format!(
                "`{name}` is {:?}, expected I64",
                located.dtype
            )));
        }
        Ok(self
            .bytes(located)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    }

    /// A routed expert projection `module` (`.weight` + `.weight_scale_inv`), `[rows, cols]`.
    pub fn fp8_block(&self, module: &str, rows: usize, cols: usize) -> Result<Fp8Block<'_>> {
        let weight = format!("{module}.weight");
        let located = self.located(&weight)?;
        self.check_shape(&weight, located, &[rows, cols])?;
        if located.dtype != Dtype::F8_E4M3 {
            return Err(load_error(format!(
                "`{weight}` is {:?}, expected F8_E4M3",
                located.dtype
            )));
        }
        let codes = self.bytes(located);
        if let Some(position) = codes.iter().position(|&code| code & 0x7f == 0x7f) {
            return Err(load_error(format!(
                "`{weight}` holds the E4M3 NaN at element {position}"
            )));
        }
        let block = self.fp8_block;
        let scale_name = format!("{module}.{FP8_SCALE_SUFFIX}");
        let scales = self.host_f32(
            &scale_name,
            &[rows.div_ceil(block.0), cols.div_ceil(block.1)],
        )?;
        if let Some(bad) = scales.iter().find(|scale| !scale.is_finite()) {
            return Err(load_error(format!("`{scale_name}` holds the scale {bad}")));
        }
        Ok(Fp8Block {
            codes,
            scales,
            rows,
            cols,
            block,
        })
    }

    /// The n-gram table of the PLE layer `layer`.
    pub fn ngram_table(&self, config: &Qwen4Config, layer: usize) -> Result<NgramTable> {
        let p = &config.ple;
        let ple_index = config
            .ple_index(layer)
            .ok_or_else(|| load_error(format!("layer {layer} has no n-gram table")))?;
        let layout = super::ngram::head_layout(p, ple_index);
        let rows_per_shard = (layout.padded_total / p.split_parts as u64) as usize;
        let dim = p.head_dim();
        let mut shards = Vec::with_capacity(p.split_parts);
        for shard in 0..p.split_parts {
            let name = ngram_shard(layer, shard);
            let located = self.located(&name)?;
            self.check_shape(&name, located, &[rows_per_shard, dim])?;
            shards.push((self.maps[located.file].clone(), located.start));
        }
        let scale_name = format!(
            "{}.ple.ple_embedding.ngram_embedding.weight_scale",
            layer_prefix(layer)
        );
        let scale = self.host_f32(&scale_name, &[1])?[0];
        if !scale.is_finite() || scale <= 0.0 {
            return Err(load_error(format!(
                "`{scale_name}` holds the scale {scale}"
            )));
        }
        Ok(NgramTable {
            shards,
            rows_per_shard,
            dim,
            scale,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::architectures::qwen4::config::Qwen4Config;
    use safetensors::SafeTensors;

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    /// The census derived from the published config is the one read from the
    /// 33 published headers, line for line.
    #[test]
    fn the_published_census_is_derived_from_the_config() {
        let config = Qwen4Config::load(&fixture("qwen4")).unwrap();
        let census = expected_census(&config).unwrap();
        assert_eq!(census.len(), 64_361);
        let text = std::fs::read_to_string(fixture("qwen4").join("tensor_census.txt")).unwrap();
        let mut published = text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>();
        let mut ours = grouped_census(&census);
        published.sort();
        ours.sort();
        assert_eq!(ours, published);
    }

    #[test]
    fn the_tiny_checkpoint_opens_and_reads_its_tables() {
        let dir = fixture("qwen4_golden");
        let config = Qwen4Config::load(&dir).unwrap();
        let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
        assert_eq!(checkpoint.files().len(), 2);
        let table = checkpoint.ngram_table(&config, 1).unwrap();
        assert_eq!((table.rows(), table.dim()), (4096, 8));
        let block = checkpoint
            .fp8_block(&expert_module(&layer_prefix(0), 3, "down_proj"), 64, 32)
            .unwrap();
        assert_eq!(block.scales.len(), 4 * 2);
        assert_eq!(block.dequantized().len(), 64 * 32);
    }

    /// A tensor of the wrong shape or an extra tensor fails the open with the reason.
    #[test]
    fn a_mismatched_checkpoint_fails_closed() {
        let dir = fixture("qwen4_golden");
        let mut config = Qwen4Config::load(&dir).unwrap();
        config.expert_width *= 2;
        let err = Qwen4Checkpoint::open(&dir, &config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("differ from the config's geometry"), "{err}");
        let mut config = Qwen4Config::load(&dir).unwrap();
        config.mtp_layers = 0;
        let err = Qwen4Checkpoint::open(&dir, &config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unexpected `mtp."), "{err}");
    }

    fn slices() -> (Vec<u8>, std::path::PathBuf) {
        let path = fixture("qwen4").join("real_slices.safetensors");
        (std::fs::read(&path).unwrap(), path)
    }

    fn f32_values(tensors: &SafeTensors, name: &str) -> Vec<f32> {
        let view = tensors.tensor(name).unwrap();
        match view.dtype() {
            Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::BF16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b).to_f32())
                .collect(),
            other => panic!("{name} is {other:?}"),
        }
    }

    fn i64s(tensors: &SafeTensors, name: &str) -> Vec<i64> {
        tensors
            .tensor(name)
            .unwrap()
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect()
    }

    /// Rows of a published expert dequantize as `code * scale_inv` (the
    /// F32 product, not a division), matching the published values.
    #[test]
    fn published_expert_rows_dequantize_as_code_times_scale() {
        let (bytes, _) = slices();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        for (proj, cols) in [("gate_proj", 2048usize), ("down_proj", 512)] {
            let p = format!("layer0.expert3.{proj}");
            let codes = tensors
                .tensor(&format!("{p}.codes"))
                .unwrap()
                .data()
                .to_vec();
            let row_ids = i64s(&tensors, &format!("{p}.row_ids"));
            let scales = f32_values(&tensors, &format!("{p}.scale_inv"));
            let expected = f32_values(&tensors, &format!("{p}.expected"));
            let scale_cols = cols / 128;
            for (i, &row) in row_ids.iter().enumerate() {
                let block = Fp8Block {
                    codes: &codes[i * cols..(i + 1) * cols],
                    scales: scales[(row as usize / 128) * scale_cols..][..scale_cols].to_vec(),
                    rows: 1,
                    cols,
                    block: (128, 128),
                };
                let mut out = vec![0f32; cols];
                block.row(0, &mut out);
                assert_eq!(out, expected[i * cols..(i + 1) * cols], "{proj} row {row}");
                // RED: dividing by the scale is far off.
                let divided = block.codes[..8]
                    .iter()
                    .map(|&c| decode_e4m3fn(c) / block.scales[0])
                    .collect::<Vec<_>>();
                assert!(divided.iter().zip(&out).any(|(a, b)| (a - b).abs() > 1e-3));
            }
        }
    }

    /// Published n-gram rows: the hash of the published tokens names the
    /// published rows, which dequantize as `code * weight_scale`.
    #[test]
    fn published_ngram_rows_hash_and_dequantize() {
        let (bytes, _) = slices();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let config = Qwen4Config::load(&fixture("qwen4")).unwrap();
        let hasher = super::super::ngram::NgramHasher::new(&config.ple, config.vocab, 0);
        hasher
            .verify_stored(
                &i64s(&tensors, "ngram.layer_multipliers"),
                &i64s(&tensors, "ngram.head_vocab_sizes"),
                &i64s(&tensors, "ngram.head_offsets"),
            )
            .unwrap();
        let tokens = i64s(&tensors, "ngram.token_ids")
            .into_iter()
            .map(|t| t as u32)
            .collect::<Vec<_>>();
        let start = super::super::ngram::NgramContext::start(
            config.ple.context(),
            config.ple.segment_token,
        );
        let rows = hasher.rows(&start, &tokens);
        let expected_rows = i64s(&tensors, "ngram.row_ids")
            .into_iter()
            .map(|r| r as u64)
            .collect::<Vec<_>>();
        assert_eq!(rows, expected_rows);
        let scale = f32_values(&tensors, "ngram.weight_scale")[0];
        let codes = tensors.tensor("ngram.codes").unwrap().data().to_vec();
        let expected = f32_values(&tensors, "ngram.expected");
        let ours = codes
            .iter()
            .map(|&c| decode_e4m3fn(c) * scale)
            .collect::<Vec<_>>();
        assert_eq!(ours, expected);
    }
}
