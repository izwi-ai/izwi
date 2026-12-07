//! Cohere Transcribe 2's checkpoint layout and its census check.
//!
//! The published file is one `model.safetensors` that keeps the tensor names
//! of the framework the model was trained in: `encoder.pre_encode.*` (the
//! subsampling stack), `encoder.layers.N.*`, `transf_decoder._decoder.*` and
//! `aux_ctc.*` (the two timestamp heads). The loader reads those names as
//! stored. Before any weight is mapped it compares the file's header with
//! the tensors the config implies, so a re-laid-out or truncated release
//! fails with the tensor's name instead of a shape error deep in a layer.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

use super::config::CohereTranscribe2Config;

pub(crate) const COHERE_TRANSCRIBE2_WEIGHTS_FILE: &str = "model.safetensors";
/// Files the loader reads besides the weights.
pub(crate) const COHERE_TRANSCRIBE2_CONFIG_ARTIFACTS: &[&str] = &[
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "alignment_tokenizer/tokenizer.json",
];

pub(crate) const ENCODER_PREFIX: &str = "encoder";
pub(crate) const SUBSAMPLING_PREFIX: &str = "encoder.pre_encode";
pub(crate) const DECODER_PREFIX: &str = "transf_decoder._decoder";
pub(crate) const HEADS_PREFIX: &str = "aux_ctc";
pub(crate) const BOUNDARY_HEAD_PREFIX: &str = "aux_ctc.boundary_head";

/// The scale the file's metadata declares for its residual stream: the
/// stream is stored this many times smaller than a unit-gain stream.
pub(crate) const RESIDUAL_STREAM_SCALE_KEY: &str = "residual_stream_scale";

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// The checkpoint's weights file, once every file the loader reads exists.
pub fn ensure_cohere_transcribe2_artifacts(model_dir: &Path) -> Result<PathBuf> {
    let weights = model_dir.join(COHERE_TRANSCRIBE2_WEIGHTS_FILE);
    let configs = COHERE_TRANSCRIBE2_CONFIG_ARTIFACTS
        .iter()
        .map(|file| model_dir.join(file));
    for path in configs.chain(std::iter::once(weights.clone())) {
        if !path.is_file() {
            return Err(Error::ModelNotFound(format!(
                "Missing Cohere Transcribe 2 artifact {}",
                path.display()
            )));
        }
    }
    Ok(weights)
}

/// One tensor of the layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlannedTensor {
    pub(crate) shape: Vec<usize>,
    /// False for tensors the file carries and this loader leaves unread:
    /// the mel filterbank and window (computed here) and BatchNorm's batch
    /// counters.
    pub(crate) read: bool,
}

/// The name of the CTC head's tensors: the file keys the head by the
/// encoder block it reads.
pub(crate) fn ctc_head_prefix(config: &CohereTranscribe2Config) -> String {
    format!(
        "{HEADS_PREFIX}.heads.{}.net.1",
        config.alignment_head_config.word_timestamp_layer
    )
}

/// Every tensor of the file, with its shape, for `config`.
pub(crate) fn cohere_transcribe2_tensor_plan(
    config: &CohereTranscribe2Config,
) -> BTreeMap<String, PlannedTensor> {
    let encoder = &config.encoder_config;
    let decoder = &config.decoder_config;
    let heads = &config.alignment_head_config;
    let mut plan = BTreeMap::new();
    let mut insert = |name: String, shape: Vec<usize>, read: bool| {
        plan.insert(name, PlannedTensor { shape, read });
    };
    macro_rules! add {
        ($name:expr, $shape:expr) => {
            insert($name, $shape, true)
        };
    }

    // Subsampling: conv2d, then twice depthwise + pointwise (the indices
    // skip the activations), then the output linear.
    let channels = encoder.subsampling_conv_channels;
    let kernel = encoder.subsampling_conv_kernel_size;
    let sub = SUBSAMPLING_PREFIX;
    add!(
        format!("{sub}.conv.0.weight"),
        vec![channels, 1, kernel, kernel]
    );
    add!(format!("{sub}.conv.0.bias"), vec![channels]);
    for (depthwise, pointwise) in [(2, 3), (5, 6)] {
        add!(
            format!("{sub}.conv.{depthwise}.weight"),
            vec![channels, 1, kernel, kernel]
        );
        add!(format!("{sub}.conv.{depthwise}.bias"), vec![channels]);
        add!(
            format!("{sub}.conv.{pointwise}.weight"),
            vec![channels, channels, 1, 1]
        );
        add!(format!("{sub}.conv.{pointwise}.bias"), vec![channels]);
    }
    let width = encoder.hidden_size;
    add!(
        format!("{sub}.out.weight"),
        vec![width, channels * config.subsampled_mel_bins()]
    );
    add!(format!("{sub}.out.bias"), vec![width]);

    let head_dim = config.encoder_head_dim();
    let ffn = encoder.intermediate_size;
    for layer in 0..encoder.num_hidden_layers {
        let base = format!("{ENCODER_PREFIX}.layers.{layer}");
        for feed_forward in ["feed_forward1", "feed_forward2"] {
            for (projection, out, input) in [
                ("gate_proj", ffn, width),
                ("up_proj", ffn, width),
                ("down_proj", width, ffn),
            ] {
                add!(
                    format!("{base}.{feed_forward}.{projection}.weight"),
                    vec![out, input]
                );
                add!(
                    format!("{base}.{feed_forward}.{projection}.bias"),
                    vec![out]
                );
            }
        }
        for norm in [
            "norm_feed_forward1",
            "norm_self_att",
            "norm_conv",
            "norm_feed_forward2",
        ] {
            add!(format!("{base}.{norm}.weight"), vec![width]);
        }
        for projection in ["linear_q", "linear_k", "linear_v", "linear_out"] {
            add!(
                format!("{base}.self_attn.{projection}.weight"),
                vec![width, width]
            );
        }
        add!(format!("{base}.self_attn.linear_out.bias"), vec![width]);
        add!(format!("{base}.self_attn.q_norm.weight"), vec![head_dim]);
        add!(format!("{base}.self_attn.k_norm.weight"), vec![head_dim]);
        add!(
            format!("{base}.conv.pointwise_conv1.weight"),
            vec![2 * width, width, 1]
        );
        add!(format!("{base}.conv.pointwise_conv1.bias"), vec![2 * width]);
        add!(
            format!("{base}.conv.depthwise_conv.weight"),
            vec![width, 1, encoder.conv_kernel_size]
        );
        add!(format!("{base}.conv.depthwise_conv.bias"), vec![width]);
        for statistic in ["weight", "bias", "running_mean", "running_var"] {
            add!(format!("{base}.conv.batch_norm.{statistic}"), vec![width]);
        }
        insert(
            format!("{base}.conv.batch_norm.num_batches_tracked"),
            Vec::new(),
            false,
        );
        add!(
            format!("{base}.conv.pointwise_conv2.weight"),
            vec![width, width, 1]
        );
        add!(format!("{base}.conv.pointwise_conv2.bias"), vec![width]);
    }
    add!(format!("{ENCODER_PREFIX}.final_norm.weight"), vec![width]);

    let hidden = decoder.hidden_size;
    let query = decoder.num_attention_heads * decoder.head_dim;
    let key_value = decoder.num_key_value_heads * decoder.head_dim;
    let dec = DECODER_PREFIX;
    add!(
        format!("{dec}.embedding.token_embedding.weight"),
        vec![decoder.vocab_size, hidden]
    );
    add!(format!("{dec}.encoder_bridge.weight"), vec![hidden, width]);
    add!(format!("{dec}.final_norm.weight"), vec![hidden]);
    for layer in 0..decoder.num_hidden_layers {
        let base = format!("{dec}.layers.{layer}");
        for norm in ["self_norm", "cross_norm", "ffn_norm"] {
            add!(format!("{base}.{norm}.weight"), vec![hidden]);
        }
        add!(
            format!("{base}.self_attention.q_proj.weight"),
            vec![query, hidden]
        );
        add!(
            format!("{base}.self_attention.k_proj.weight"),
            vec![key_value, hidden]
        );
        add!(
            format!("{base}.self_attention.v_proj.weight"),
            vec![key_value, hidden]
        );
        add!(
            format!("{base}.self_attention.o_proj.weight"),
            vec![hidden, query]
        );
        for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            add!(
                format!("{base}.cross_attention.{projection}.weight"),
                vec![query, hidden]
            );
        }
        for attention in ["self_attention", "cross_attention"] {
            add!(
                format!("{base}.{attention}.q_norm.weight"),
                vec![decoder.head_dim]
            );
            add!(
                format!("{base}.{attention}.k_norm.weight"),
                vec![decoder.head_dim]
            );
        }
        add!(
            format!("{base}.ffn.gate_proj.weight"),
            vec![decoder.intermediate_size, hidden]
        );
        add!(
            format!("{base}.ffn.up_proj.weight"),
            vec![decoder.intermediate_size, hidden]
        );
        add!(
            format!("{base}.ffn.down_proj.weight"),
            vec![hidden, decoder.intermediate_size]
        );
    }

    let ctc = ctc_head_prefix(config);
    add!(format!("{ctc}.weight"), vec![heads.vocab_size, width, 1]);
    add!(format!("{ctc}.bias"), vec![heads.vocab_size]);
    let boundary = BOUNDARY_HEAD_PREFIX;
    let head = heads.hidden_size;
    add!(format!("{boundary}.enc_proj.weight"), vec![head, width]);
    add!(format!("{boundary}.enc_proj.bias"), vec![head]);
    add!(
        format!("{boundary}.sub"),
        vec![encoder.subsampling_factor, head]
    );
    add!(
        format!("{boundary}.mel_proj.weight"),
        vec![head, encoder.num_mel_bins, 5]
    );
    add!(format!("{boundary}.mel_proj.bias"), vec![head]);
    for block in 0..heads.word_boundary_dilations.len() {
        let base = format!("{boundary}.blocks.{block}");
        add!(format!("{base}.norm.weight"), vec![head]);
        add!(format!("{base}.norm.bias"), vec![head]);
        add!(
            format!("{base}.conv.weight"),
            vec![head, head, heads.kernel_size]
        );
        add!(format!("{base}.conv.bias"), vec![head]);
        add!(format!("{base}.pw.weight"), vec![head, head, 1]);
        add!(format!("{base}.pw.bias"), vec![head]);
    }
    add!(format!("{boundary}.out.weight"), vec![2, head, 1]);
    add!(format!("{boundary}.out.bias"), vec![2]);

    // Carried by the file, computed here instead.
    insert(
        "preprocessor.featurizer.fb".into(),
        vec![1, encoder.num_mel_bins, 257],
        false,
    );
    insert("preprocessor.featurizer.window".into(), vec![400], false);
    plan
}

/// One tensor of a safetensors header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HeaderTensor {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
}

/// A safetensors header: its tensors and its string metadata.
#[derive(Debug, Clone, Default)]
pub(crate) struct CheckpointHeader {
    pub(crate) tensors: BTreeMap<String, HeaderTensor>,
    pub(crate) metadata: BTreeMap<String, String>,
}

impl CheckpointHeader {
    /// The declared residual stream scale; 1 when the file declares none.
    pub(crate) fn residual_stream_scale(&self) -> Result<f64> {
        match self.metadata.get(RESIDUAL_STREAM_SCALE_KEY) {
            None => Ok(1.0),
            Some(raw) => raw
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|scale| scale.is_finite() && *scale > 0.0)
                .ok_or_else(|| {
                    Error::ModelLoadError(format!(
                        "Cohere Transcribe 2 checkpoint: invalid {RESIDUAL_STREAM_SCALE_KEY} {raw:?}"
                    ))
                }),
        }
    }
}

/// The tensors and metadata a safetensors file declares, from its header
/// alone.
pub(crate) fn read_safetensors_header(path: &Path) -> Result<CheckpointHeader> {
    let invalid = |reason: String| {
        Error::ModelLoadError(format!(
            "Invalid safetensors header in {}: {reason}",
            path.display()
        ))
    };
    let mut file = File::open(path)?;
    let mut length = [0_u8; 8];
    file.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    if length == 0 || length > MAX_HEADER_BYTES {
        return Err(invalid(format!("header length {length}")));
    }
    let mut raw = vec![0_u8; length as usize];
    file.read_exact(&mut raw)?;
    let header: serde_json::Value =
        serde_json::from_slice(&raw).map_err(|error| invalid(error.to_string()))?;
    let entries = header
        .as_object()
        .ok_or_else(|| invalid("not an object".into()))?;
    let mut parsed = CheckpointHeader::default();
    for (name, entry) in entries {
        if name == "__metadata__" {
            if let Some(metadata) = entry.as_object() {
                for (key, value) in metadata {
                    if let Some(value) = value.as_str() {
                        parsed.metadata.insert(key.clone(), value.to_string());
                    }
                }
            }
            continue;
        }
        let dtype = entry
            .get("dtype")
            .and_then(|value| value.as_str())
            .ok_or_else(|| invalid(format!("{name} has no dtype")))?
            .to_string();
        let shape = entry
            .get("shape")
            .and_then(|value| value.as_array())
            .ok_or_else(|| invalid(format!("{name} has no shape")))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .and_then(|dim| usize::try_from(dim).ok())
                    .ok_or_else(|| invalid(format!("{name} has a non-integer dimension")))
            })
            .collect::<Result<Vec<_>>>()?;
        parsed
            .tensors
            .insert(name.clone(), HeaderTensor { dtype, shape });
    }
    Ok(parsed)
}

/// Check a file's declared tensors against the plan: every tensor the
/// loader reads present with its shape in a float dtype, and nothing in the
/// file outside the layout.
pub(crate) fn check_cohere_transcribe2_census(
    plan: &BTreeMap<String, PlannedTensor>,
    header: &CheckpointHeader,
) -> Result<()> {
    let fail = |reason: String| {
        Err(Error::ModelLoadError(format!(
            "Cohere Transcribe 2 checkpoint does not match its config: {reason}"
        )))
    };
    for (name, planned) in plan.iter().filter(|(_, planned)| planned.read) {
        let Some(tensor) = header.tensors.get(name) else {
            return fail(format!("missing tensor {name}"));
        };
        if tensor.shape != planned.shape {
            return fail(format!(
                "tensor {name} has shape {:?}, expected {:?}",
                tensor.shape, planned.shape
            ));
        }
        if !matches!(tensor.dtype.as_str(), "BF16" | "F16" | "F32") {
            return fail(format!("tensor {name} has dtype {}", tensor.dtype));
        }
    }
    let unread = |name: &&String| !plan.contains_key(*name);
    if let Some(extra) = header.tensors.keys().find(unread) {
        return fail(format!(
            "tensor {extra} is not part of the layout this loader reads ({} unread in all)",
            header.tensors.keys().filter(unread).count()
        ));
    }
    Ok(())
}

/// Parameters in the tensors the loader reads.
pub(crate) fn cohere_transcribe2_parameter_count(plan: &BTreeMap<String, PlannedTensor>) -> u64 {
    plan.values()
        .filter(|planned| planned.read)
        .map(|planned| planned.shape.iter().map(|dim| *dim as u64).product::<u64>())
        .sum()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const FULL_CONFIG: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/full/config.json");
    const FULL_CENSUS: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/full/tensor_census.json");
    const NANO_CONFIG: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/nano/config.json");
    const NANO_CENSUS: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/nano/tensor_census.json");

    fn published_header(raw: &str) -> CheckpointHeader {
        let census: serde_json::Value = serde_json::from_str(raw).unwrap();
        let tensors = census["tensors"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, entry)| {
                (
                    name.clone(),
                    HeaderTensor {
                        dtype: entry["dtype"].as_str().unwrap().to_string(),
                        shape: entry["shape"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|dim| dim.as_u64().unwrap() as usize)
                            .collect(),
                    },
                )
            })
            .collect();
        let metadata = census["metadata"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.clone(), value.as_str().unwrap().to_string()))
            .collect();
        CheckpointHeader { tensors, metadata }
    }

    /// The plan is checked against the PUBLISHED headers (read from the
    /// pinned revisions), not against a fixture generated from the plan.
    #[test]
    fn the_plan_matches_both_published_checkpoints_exactly() {
        for (config, census, tensors, parameters) in [
            (FULL_CONFIG, FULL_CENSUS, 1_827, 2_147_302_279_u64),
            (NANO_CONFIG, NANO_CENSUS, 939, 456_018_823),
        ] {
            let config = CohereTranscribe2Config::from_json(config).unwrap();
            let plan = cohere_transcribe2_tensor_plan(&config);
            let header = published_header(census);
            assert_eq!(header.tensors.len(), tensors);
            assert_eq!(plan.len(), tensors);
            check_cohere_transcribe2_census(&plan, &header).unwrap();
            // The unread tensors: the mel filterbank and window, and one
            // scalar counter per block.
            let unread: u64 = plan
                .values()
                .filter(|planned| !planned.read)
                .map(|planned| planned.shape.iter().map(|dim| *dim as u64).product::<u64>())
                .sum();
            assert_eq!(
                cohere_transcribe2_parameter_count(&plan) + unread,
                parameters + config.encoder_config.num_hidden_layers as u64
            );
            assert_eq!(header.residual_stream_scale().unwrap(), 64.0);
        }
    }

    #[test]
    fn a_missing_reshaped_or_extra_tensor_is_named() {
        let config = CohereTranscribe2Config::from_json(NANO_CONFIG).unwrap();
        let plan = cohere_transcribe2_tensor_plan(&config);

        let mut header = published_header(NANO_CENSUS);
        header
            .tensors
            .remove("transf_decoder._decoder.encoder_bridge.weight");
        let error = check_cohere_transcribe2_census(&plan, &header)
            .unwrap_err()
            .to_string();
        assert!(error.contains("encoder_bridge.weight"), "{error}");

        let mut header = published_header(NANO_CENSUS);
        header
            .tensors
            .get_mut("encoder.layers.3.self_attn.linear_q.weight")
            .unwrap()
            .shape = vec![1024, 768];
        let error = check_cohere_transcribe2_census(&plan, &header)
            .unwrap_err()
            .to_string();
        assert!(error.contains("layers.3.self_attn.linear_q"), "{error}");

        let mut header = published_header(NANO_CENSUS);
        header.tensors.insert(
            "log_softmax.mlp.layer0.weight".into(),
            HeaderTensor {
                dtype: "BF16".into(),
                shape: vec![16_384, 1024],
            },
        );
        let error = check_cohere_transcribe2_census(&plan, &header)
            .unwrap_err()
            .to_string();
        assert!(error.contains("log_softmax.mlp.layer0.weight"), "{error}");
    }

    #[test]
    fn a_file_without_the_scale_metadata_is_a_unit_stream() {
        let header = CheckpointHeader::default();
        assert_eq!(header.residual_stream_scale().unwrap(), 1.0);
        let mut header = CheckpointHeader::default();
        header
            .metadata
            .insert(RESIDUAL_STREAM_SCALE_KEY.into(), "zero".into());
        assert!(header.residual_stream_scale().is_err());
    }
}
