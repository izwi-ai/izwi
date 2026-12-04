//! The sharded checkpoint: index, memory maps and census.
//!
//! `model.safetensors.index.json` maps every tensor to one of the 14
//! shards. The census derives the exact tensor set (name, dtype, shape) from
//! the config and fails the load on any missing, extra or reshaped tensor
//! before a byte is uploaded. Every weight is BF16.
//!
//! There is no `lm_head` tensor: the head is tied to the embedding by the
//! config, and the census refuses a checkpoint that stores one (it would be
//! an untied head this family does not read). The Whisper and Gemma LoRAs
//! are merged, so there are no adapter tensors either.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use half::bf16;
use memmap2::Mmap;
use safetensors::tensor::Dtype;
use safetensors::SafeTensors;
use serde::Deserialize;

use super::config::{OmniLayerKind, SovOmniConfig};
use crate::error::{Error, Result};

pub const INDEX_FILE: &str = "model.safetensors.index.json";
pub const ENCODER_PREFIX: &str = "audio_tower";
pub const PROJECTOR_PREFIX: &str = "multi_modal_projector";
pub const DECODER_PREFIX: &str = "language_model.model";
pub const EMBEDDING: &str = "language_model.model.embed_tokens.weight";

/// The shard names of an `n`-shard checkpoint.
pub fn shard_files(shards: usize) -> Vec<String> {
    (1..=shards)
        .map(|shard| format!("model-{shard:05}-of-{shards:05}.safetensors"))
        .collect()
}

/// Shards of the published checkpoint.
pub const PUBLISHED_SHARDS: usize = 14;

/// One tensor the census expects.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CensusEntry {
    pub name: String,
    pub shape: Vec<usize>,
}

fn entry(name: impl Into<String>, shape: &[usize]) -> CensusEntry {
    CensusEntry {
        name: name.into(),
        shape: shape.to_vec(),
    }
}

/// Every tensor of a checkpoint with `config`'s geometry.
pub fn expected_census(config: &SovOmniConfig) -> Vec<CensusEntry> {
    let e = &config.encoder;
    let d = &config.decoder;
    let mut out = Vec::new();
    let a = ENCODER_PREFIX;
    out.push(entry(format!("{a}.conv1.weight"), &[e.width, e.n_mels, 3]));
    out.push(entry(format!("{a}.conv1.bias"), &[e.width]));
    out.push(entry(format!("{a}.conv2.weight"), &[e.width, e.width, 3]));
    out.push(entry(format!("{a}.conv2.bias"), &[e.width]));
    out.push(entry(
        format!("{a}.embed_positions.weight"),
        &[e.positions, e.width],
    ));
    out.push(entry(format!("{a}.layer_norm.weight"), &[e.width]));
    out.push(entry(format!("{a}.layer_norm.bias"), &[e.width]));
    for layer in 0..e.layers {
        let l = format!("{a}.layers.{layer}");
        for (proj, bias) in [
            ("q_proj", true),
            ("k_proj", false),
            ("v_proj", true),
            ("out_proj", true),
        ] {
            out.push(entry(
                format!("{l}.self_attn.{proj}.weight"),
                &[e.width, e.width],
            ));
            if bias {
                out.push(entry(format!("{l}.self_attn.{proj}.bias"), &[e.width]));
            }
        }
        for norm in ["self_attn_layer_norm", "final_layer_norm"] {
            out.push(entry(format!("{l}.{norm}.weight"), &[e.width]));
            out.push(entry(format!("{l}.{norm}.bias"), &[e.width]));
        }
        out.push(entry(format!("{l}.fc1.weight"), &[e.ffn, e.width]));
        out.push(entry(format!("{l}.fc1.bias"), &[e.ffn]));
        out.push(entry(format!("{l}.fc2.weight"), &[e.width, e.ffn]));
        out.push(entry(format!("{l}.fc2.bias"), &[e.width]));
    }
    let p = PROJECTOR_PREFIX;
    let stacked = e.width * config.projector.stack_factor;
    out.push(entry(format!("{p}.ln_pre.weight"), &[stacked]));
    out.push(entry(
        format!("{p}.linear_1.weight"),
        &[config.projector.hidden, stacked],
    ));
    out.push(entry(
        format!("{p}.ln_mid.weight"),
        &[config.projector.mid()],
    ));
    out.push(entry(
        format!("{p}.linear_2.weight"),
        &[d.hidden, config.projector.mid()],
    ));
    let t = DECODER_PREFIX;
    out.push(entry(EMBEDDING, &[d.vocab, d.hidden]));
    out.push(entry(format!("{t}.norm.weight"), &[d.hidden]));
    for (layer, kind) in d.layer_kinds.iter().enumerate() {
        let l = format!("{t}.layers.{layer}");
        let g = d.geometry(layer);
        let q = g.heads * g.head_dim;
        let kv = g.kv_heads * g.head_dim;
        out.push(entry(
            format!("{l}.self_attn.q_proj.weight"),
            &[q, d.hidden],
        ));
        out.push(entry(
            format!("{l}.self_attn.k_proj.weight"),
            &[kv, d.hidden],
        ));
        if *kind == OmniLayerKind::Sliding {
            out.push(entry(
                format!("{l}.self_attn.v_proj.weight"),
                &[kv, d.hidden],
            ));
        }
        out.push(entry(
            format!("{l}.self_attn.o_proj.weight"),
            &[d.hidden, q],
        ));
        out.push(entry(format!("{l}.self_attn.q_norm.weight"), &[g.head_dim]));
        out.push(entry(format!("{l}.self_attn.k_norm.weight"), &[g.head_dim]));
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            out.push(entry(format!("{l}.{norm}.weight"), &[d.hidden]));
        }
        out.push(entry(format!("{l}.layer_scalar"), &[1]));
        out.push(entry(
            format!("{l}.mlp.gate_proj.weight"),
            &[d.mlp_width, d.hidden],
        ));
        out.push(entry(
            format!("{l}.mlp.up_proj.weight"),
            &[d.mlp_width, d.hidden],
        ));
        out.push(entry(
            format!("{l}.mlp.down_proj.weight"),
            &[d.hidden, d.mlp_width],
        ));
    }
    out.sort();
    out
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

struct Located {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// The memory-mapped checkpoint.
pub struct OmniCheckpoint {
    dir: PathBuf,
    maps: Vec<Mmap>,
    files: Vec<String>,
    tensors: BTreeMap<String, Located>,
}

impl std::fmt::Debug for OmniCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OmniCheckpoint")
            .field("dir", &self.dir)
            .field("files", &self.files.len())
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

fn load_error(message: impl std::fmt::Display) -> Error {
    Error::ModelLoadError(format!("SOV-Omni checkpoint: {message}"))
}

impl OmniCheckpoint {
    /// Maps every shard the index names and checks the census.
    pub fn open(dir: &Path, config: &SovOmniConfig) -> Result<Self> {
        let index_path = dir.join(INDEX_FILE);
        let index: Index = serde_json::from_slice(
            &std::fs::read(&index_path)
                .map_err(|err| load_error(format!("{}: {err}", index_path.display())))?,
        )
        .map_err(|err| load_error(format!("{}: {err}", index_path.display())))?;
        let files = index
            .weight_map
            .values()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let mut maps = Vec::with_capacity(files.len());
        let mut tensors = BTreeMap::new();
        for (file_index, file) in files.iter().enumerate() {
            if file.contains('/') || file.contains('\\') || file.contains("..") {
                return Err(load_error(format!("the index names a path, {file:?}")));
            }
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
                if index.weight_map.get(&name).map(String::as_str) != Some(file.as_str()) {
                    return Err(load_error(format!(
                        "{file} holds `{name}`, which the index places elsewhere"
                    )));
                }
                let (start, end) = info.data_offsets;
                let (start, end) = (data_start + start, data_start + end);
                if end > map.len() || start > end {
                    return Err(load_error(format!("`{name}` runs past the end of {file}")));
                }
                tensors.insert(
                    name,
                    Located {
                        file: file_index,
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        start,
                        end,
                    },
                );
            }
            maps.push(map);
        }
        if let Some(name) = index
            .weight_map
            .keys()
            .find(|name| !tensors.contains_key(*name))
        {
            return Err(load_error(format!(
                "the index names `{name}`, which no shard holds"
            )));
        }
        let checkpoint = Self {
            dir: dir.to_path_buf(),
            maps,
            files,
            tensors,
        };
        checkpoint.verify_census(config)?;
        Ok(checkpoint)
    }

    fn verify_census(&self, config: &SovOmniConfig) -> Result<()> {
        let expected = expected_census(config);
        let mut problems = Vec::new();
        let names = expected
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<BTreeSet<_>>();
        for entry in &expected {
            match self.tensors.get(&entry.name) {
                None => problems.push(format!("missing `{}`", entry.name)),
                Some(found) => {
                    // The published weights are BF16; a test's synthetic
                    // checkpoint is F32.
                    let dtype_ok = matches!(found.dtype, Dtype::BF16 | Dtype::F32);
                    if !dtype_ok || found.shape != entry.shape {
                        problems.push(format!(
                            "`{}` is {:?} {:?}, expected BF16 {:?}",
                            entry.name, found.dtype, found.shape, entry.shape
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

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn files(&self) -> &[String] {
        &self.files
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Bytes of every stored tensor.
    pub fn stored_bytes(&self) -> u64 {
        self.tensors
            .values()
            .map(|located| (located.end - located.start) as u64)
            .sum()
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

    /// Whether the checkpoint stores `name` as BF16.
    pub fn is_bf16(&self, name: &str) -> Result<bool> {
        Ok(self.located(name)?.dtype == Dtype::BF16)
    }

    /// `name` as host F32 values.
    pub fn host_f32(&self, name: &str) -> Result<Vec<f32>> {
        let located = self.located(name)?;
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

    /// `name` on `device` as `dtype`. A BF16 tensor wanted as BF16 uploads
    /// its mapped bytes as they are (a 231 MiB MLP matrix never widens to
    /// F32 on the host); anything else converts through host F32.
    pub fn tensor(&self, name: &str, device: &Device, dtype: DType) -> Result<Tensor> {
        let located = self.located(name)?;
        if located.dtype == Dtype::BF16 && dtype == DType::BF16 {
            return Ok(Tensor::from_raw_buffer(
                self.bytes(located),
                DType::BF16,
                &located.shape,
                device,
            )?);
        }
        let values = self.host_f32(name)?;
        Ok(Tensor::from_vec(values, located.shape.as_slice(), device)?.to_dtype(dtype)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grouped census of the published checkpoint
    /// (`tests/fixtures/sov_omni/tensor_census.txt`): `count name dtype
    /// shape`, with layer indices written `N`.
    fn published_groups() -> BTreeMap<(String, String), usize> {
        let path = super::super::config::tests::fixture_dir().join("tensor_census.txt");
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
            .map(|line| {
                let mut parts = line.splitn(4, ' ');
                let count = parts.next().unwrap().parse::<usize>().unwrap();
                let name = parts.next().unwrap().to_string();
                assert_eq!(parts.next().unwrap(), "BF16", "{line}");
                let shape = parts.next().unwrap().to_string();
                ((name, shape), count)
            })
            .collect()
    }

    #[test]
    fn the_expected_census_is_the_published_checkpoint() {
        let config = super::super::config::tests::published();
        let mut groups: BTreeMap<(String, String), usize> = BTreeMap::new();
        let expected = expected_census(&config);
        for entry in &expected {
            let name = entry
                .name
                .split('.')
                .map(|part| {
                    if part.parse::<usize>().is_ok() {
                        "N"
                    } else {
                        part
                    }
                })
                .collect::<Vec<_>>()
                .join(".");
            *groups
                .entry((name, format!("{:?}", entry.shape)))
                .or_default() += 1;
        }
        assert_eq!(expected.len(), 1323);
        assert_eq!(groups, published_groups());
        // 31.39B parameters; in BF16, the 62,774,559,352 bytes the index
        // reports.
        let parameters = expected
            .iter()
            .map(|entry| entry.shape.iter().product::<usize>() as u64)
            .sum::<u64>();
        assert_eq!(parameters, 31_387_279_676);
        assert_eq!(parameters * 2, 62_774_559_352);
        assert!(expected.iter().all(|entry| !entry.name.contains("lm_head")));
    }

    #[test]
    fn the_published_checkpoint_has_fourteen_shards() {
        let files = shard_files(PUBLISHED_SHARDS);
        assert_eq!(files[0], "model-00001-of-00014.safetensors");
        assert_eq!(files[13], "model-00014-of-00014.safetensors");
    }
}
