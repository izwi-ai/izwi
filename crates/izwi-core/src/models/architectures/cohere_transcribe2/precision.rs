//! How Cohere Transcribe 2's weights are kept on each backend.
//!
//! The checkpoint is BF16. Activations, norms, convolutions and the output
//! head are F32 everywhere. The dense projections (every 2-D linear and
//! pointwise weight) are kept either in F32 or in F16 with F32 activations
//! and accumulation, which halves the resident size.
//!
//! F16 weights need the residual stream regauged: as stored, a few percent
//! of the weights that write to the stream are below F16's smallest normal
//! value. Loading with the checkpoint's declared `residual_stream_scale`
//! (64, a power of two) multiplies them into range without changing a
//! mantissa bit (see `gauge.rs`); BF16's eight mantissa bits then fit F16's
//! ten.
//!
//! Metal keeps F16 weights by default and the CPU keeps F32.
//!
//! CUDA keeps the encoder's projections as stored, in BF16: nine tenths of
//! the checkpoint, so 2.0's resident weights are 4.7 GiB where F32 takes
//! 8.7. Their products take activations rounded to BF16 and accumulate and
//! write F32; the decoder and the heads stay F32. That rounding is two bits
//! coarser than TF32's. On a scored set of 3,299 utterances in eleven
//! groups it changed 5 of 2.0's transcripts and no group's error rate by
//! more than 0.04 points, and it serves about a tenth more audio. A device
//! whose cuBLAS does not take BF16 operands loads F32 instead, and `f32`
//! asks for that: the encoder's F32 projections then multiply in TF32 on
//! tensor cores.

use crate::backends::{DeviceKind, DeviceProfile};
use crate::error::{Error, Result};

use super::gauge::StreamGauge;

/// Overrides how the dense projections are kept (`f32`, `f16`, or on CUDA
/// `bf16`).
pub(crate) const COHERE_TRANSCRIBE2_WEIGHTS_ENV: &str = "IZWI_COHERE_TRANSCRIBE2_WEIGHTS";

/// The resident form of a dense projection's weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightForm {
    F32,
    /// F16 weight, F32 activations, accumulation and output.
    F16,
    /// F32 weight whose products run on tensor cores in TF32 where the
    /// device has them (CUDA): operands are rounded to a 10-bit mantissa
    /// inside the multiply, which holds the checkpoint's BF16 weights
    /// exactly, and accumulation and output stay F32. Elsewhere it is
    /// [`Self::F32`]. Only the encoder's projections take it
    /// ([`LoadPrecision::encoder_weights`]).
    Tf32,
    /// The encoder's projections in BF16, as the checkpoint stores them, on
    /// CUDA: each product rounds its activations to BF16 and accumulates
    /// and writes F32 ([`crate::kernels::cuda::bf16_gemm`]). The decoder
    /// and the heads keep F32 ([`LoadPrecision::decoder_weights`]).
    Bf16,
}

impl WeightForm {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::F32 | Self::Tf32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    /// Bytes per weight element.
    pub(crate) fn element_bytes(self) -> usize {
        match self {
            Self::F32 | Self::Tf32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

/// What a load decides once for every layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LoadPrecision {
    pub(crate) weights: WeightForm,
    pub(crate) gauge: StreamGauge,
}

/// Turns the encoder's TF32 products off on CUDA (`0`): its F32 projections
/// then multiply in full FP32, without tensor cores.
pub(crate) const COHERE_TRANSCRIBE2_ENCODER_TF32_ENV: &str = "IZWI_COHERE_TRANSCRIBE2_ENCODER_TF32";

fn encoder_tf32_requested() -> bool {
    static REQUESTED: crate::env::ReadOnce<bool> = crate::env::ReadOnce::new(|| {
        crate::env::flag_or(COHERE_TRANSCRIBE2_ENCODER_TF32_ENV, true)
    });
    REQUESTED.get()
}

impl LoadPrecision {
    /// The form of the encoder's projections: the load's, with F32 weights
    /// multiplied in TF32 unless the switch is off. The decoder and the
    /// heads keep [`Self::weights`]: their products are a few rows a step.
    pub(crate) fn encoder_weights(&self) -> WeightForm {
        match self.weights {
            WeightForm::F32 if encoder_tf32_requested() => WeightForm::Tf32,
            other => other,
        }
    }

    /// The form of the decoder's projections: the load's, except that a
    /// BF16 load keeps them in F32, as its decode graphs read them.
    pub(crate) fn decoder_weights(&self) -> WeightForm {
        match self.weights {
            WeightForm::Bf16 => WeightForm::F32,
            other => other,
        }
    }

    /// F32 weights on the stream as stored.
    pub(crate) fn stored() -> Self {
        Self {
            weights: WeightForm::F32,
            gauge: StreamGauge::stored(),
        }
    }
}

fn parse_weight_form(raw: &str) -> Result<WeightForm> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(WeightForm::F32),
        "f16" | "float16" | "half" => Ok(WeightForm::F16),
        "bf16" | "bfloat16" => Ok(WeightForm::Bf16),
        other => Err(Error::ModelLoadError(format!(
            "{COHERE_TRANSCRIBE2_WEIGHTS_ENV}={other:?} is not one of f32, f16, bf16"
        ))),
    }
}

/// The weight form `kind` loads with: the override when one is set, else
/// F16 on Metal, BF16 encoder weights on a CUDA device that has BF16
/// (`cuda_bf16`), and F32 elsewhere.
pub(crate) fn cohere_transcribe2_weight_form(
    kind: DeviceKind,
    requested: Option<&str>,
    cuda_bf16: bool,
) -> Result<WeightForm> {
    match requested.map(str::trim).filter(|raw| !raw.is_empty()) {
        Some(raw) => match parse_weight_form(raw)? {
            WeightForm::Bf16 if kind != DeviceKind::Cuda => Err(Error::ModelLoadError(format!(
                "{COHERE_TRANSCRIBE2_WEIGHTS_ENV}=bf16 is a CUDA form; this device is {kind:?}"
            ))),
            form => Ok(form),
        },
        None => Ok(match kind {
            DeviceKind::Metal => WeightForm::F16,
            DeviceKind::Cuda if cuda_bf16 => WeightForm::Bf16,
            _ => WeightForm::F32,
        }),
    }
}

/// The weight form a load on `device` resolves, override included.
pub(crate) fn cohere_transcribe2_selected_weight_form(
    device: &DeviceProfile,
) -> Result<WeightForm> {
    cohere_transcribe2_weight_form(
        device.kind,
        requested_weight_form().as_deref(),
        device.capabilities.supports_bf16,
    )
}

/// The override, when one is set to something.
fn requested_weight_form() -> Option<String> {
    std::env::var(COHERE_TRANSCRIBE2_WEIGHTS_ENV)
        .ok()
        .filter(|raw| !raw.trim().is_empty())
}

/// What the loader does with one tensor of the file, for pricing a load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorUse {
    /// Not read: the front end's tables (computed here) and BatchNorm's
    /// batch counters.
    Unread,
    /// Read and folded into another tensor (BatchNorm's statistics).
    Folded,
    /// The token table: kept twice in F32, as the embedding and as the
    /// transposed output head.
    TokenTable,
    /// A dense projection, kept in the load's [`WeightForm`]. `rewritten`
    /// when the loader joins or rescales it before the resident form.
    Projection { rewritten: bool },
    /// Kept in F32; `rewritten` when a device op replaces the read tensor.
    Plain { rewritten: bool },
}

/// How the loader uses the tensor `name` of shape `shape`.
pub(crate) fn cohere_transcribe2_tensor_use(name: &str, shape: &[usize]) -> TensorUse {
    if name.starts_with("preprocessor.") || name.ends_with(".num_batches_tracked") {
        return TensorUse::Unread;
    }
    // The timestamp heads stay F32 on every backend; their linear weights
    // are transposed (and the stream readers rescaled) at load.
    if name.starts_with("aux_ctc.") {
        let linear =
            name.ends_with(".weight") && shape[2.min(shape.len())..].iter().all(|dim| *dim == 1);
        return TensorUse::Plain { rewritten: linear };
    }
    if name.contains(".batch_norm.") {
        return TensorUse::Folded;
    }
    if name.ends_with(".token_embedding.weight") {
        return TensorUse::TokenTable;
    }
    let pointwise = shape.len() >= 2 && shape[2..].iter().all(|dim| *dim == 1);
    if name.ends_with(".weight") && pointwise {
        // Read and transposed or converted as they are: the cross-attention
        // inputs, the encoder bridge and the subsampling pointwise
        // convolutions. Every other projection is joined or rescaled first.
        let as_stored = name.contains(".encoder_bridge.")
            || name.contains(".pre_encode.conv.")
            || (name.contains(".cross_attention.") && !name.contains(".o_proj."));
        return TensorUse::Projection {
            rewritten: !as_stored,
        };
    }
    // The depthwise kernel and bias take the folded BatchNorm; joined and
    // rescaled biases are rewritten too.
    let rewritten = name.contains(".conv.depthwise_conv.")
        || (name.ends_with(".bias") && !name.contains(".pre_encode.conv."));
    TensorUse::Plain { rewritten }
}

/// The precision `device` loads with. `declared_scale` is the checkpoint's
/// `residual_stream_scale`; F16 weights load on that gauge. BF16 weights
/// need the device's cuBLAS to multiply them: when it does not, the default
/// loads F32 and a requested `bf16` fails the load.
pub(crate) fn cohere_transcribe2_load_precision(
    device: &DeviceProfile,
    declared_scale: f64,
) -> Result<LoadPrecision> {
    let weights = cohere_transcribe2_selected_weight_form(device)?;
    let bf16_products =
        weights != WeightForm::Bf16 || crate::kernels::cuda::bf16_gemm::verified(&device.device);
    resolve_load_precision(
        weights,
        bf16_products,
        requested_weight_form().is_some(),
        declared_scale,
    )
}

fn resolve_load_precision(
    weights: WeightForm,
    bf16_products: bool,
    requested: bool,
    declared_scale: f64,
) -> Result<LoadPrecision> {
    let (weights, gauge) = match weights {
        WeightForm::F32 | WeightForm::Tf32 => (weights, StreamGauge::stored()),
        WeightForm::F16 => (weights, StreamGauge::scaled(declared_scale)?),
        // BF16 has F32's exponent range, so the stream stays as stored.
        WeightForm::Bf16 if bf16_products => (weights, StreamGauge::stored()),
        WeightForm::Bf16 if requested => {
            return Err(Error::ModelLoadError(format!(
                "{COHERE_TRANSCRIBE2_WEIGHTS_ENV}=bf16: this device's cuBLAS did not \
                 multiply BF16 operands into F32"
            )));
        }
        WeightForm::Bf16 => {
            tracing::warn!(
                "Cohere Transcribe 2: this device's cuBLAS did not multiply BF16 operands \
                 into F32; loading F32 weights"
            );
            (WeightForm::F32, StreamGauge::stored())
        }
    };
    Ok(LoadPrecision { weights, gauge })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_keeps_f16_weights_cuda_bf16_and_the_cpu_f32() {
        let form = |kind, bf16| cohere_transcribe2_weight_form(kind, None, bf16).unwrap();
        assert_eq!(form(DeviceKind::Metal, false), WeightForm::F16);
        assert_eq!(form(DeviceKind::Cpu, false), WeightForm::F32);
        assert_eq!(form(DeviceKind::Cuda, true), WeightForm::Bf16);
        // A CUDA device without BF16 keeps F32, and BF16 support elsewhere
        // changes nothing.
        assert_eq!(form(DeviceKind::Cuda, false), WeightForm::F32);
        assert_eq!(form(DeviceKind::Metal, true), WeightForm::F16);
        assert_eq!(form(DeviceKind::Cpu, true), WeightForm::F32);
    }

    #[test]
    fn f32_on_cuda_is_the_opt_out() {
        let form = cohere_transcribe2_weight_form(DeviceKind::Cuda, Some("f32"), true).unwrap();
        assert_eq!(form, WeightForm::F32);
    }

    #[test]
    fn a_device_that_cannot_multiply_bf16_loads_f32_unless_bf16_was_asked_for() {
        let load = |products, requested| {
            resolve_load_precision(WeightForm::Bf16, products, requested, 64.0)
        };
        assert_eq!(load(true, false).unwrap().weights, WeightForm::Bf16);
        assert_eq!(load(true, true).unwrap().weights, WeightForm::Bf16);
        let fallback = load(false, false).unwrap();
        assert_eq!(fallback, LoadPrecision::stored());
        assert!(load(false, true).is_err());
    }

    #[test]
    fn bf16_weights_are_a_cuda_form_for_the_encoder() {
        let form = |kind| cohere_transcribe2_weight_form(kind, Some("bf16"), false);
        assert_eq!(form(DeviceKind::Cuda).unwrap(), WeightForm::Bf16);
        assert!(form(DeviceKind::Cpu).is_err());
        assert!(form(DeviceKind::Metal).is_err());
        let load = LoadPrecision {
            weights: WeightForm::Bf16,
            gauge: StreamGauge::stored(),
        };
        assert_eq!(load.encoder_weights(), WeightForm::Bf16);
        assert_eq!(load.decoder_weights(), WeightForm::F32);
        assert_eq!(WeightForm::Bf16.element_bytes(), 2);
    }

    #[test]
    fn tensors_are_classified_as_the_loader_reads_them() {
        let class = cohere_transcribe2_tensor_use;
        assert_eq!(
            class("aux_ctc.boundary_head.blocks.0.pw.weight", &[256, 256, 1]),
            TensorUse::Plain { rewritten: true }
        );
        assert_eq!(
            class("aux_ctc.boundary_head.blocks.0.conv.weight", &[256, 256, 5]),
            TensorUse::Plain { rewritten: false }
        );
        assert_eq!(
            class("aux_ctc.boundary_head.sub", &[8, 256]),
            TensorUse::Plain { rewritten: false }
        );
        assert_eq!(
            class("preprocessor.featurizer.fb", &[1, 80, 257]),
            TensorUse::Unread
        );
        assert_eq!(
            class("encoder.layers.3.conv.batch_norm.num_batches_tracked", &[]),
            TensorUse::Unread
        );
        assert_eq!(
            class("encoder.layers.3.conv.batch_norm.running_var", &[768]),
            TensorUse::Folded
        );
        assert_eq!(
            class(
                "transf_decoder._decoder.embedding.token_embedding.weight",
                &[16384, 1024]
            ),
            TensorUse::TokenTable
        );
        assert_eq!(
            class(
                "encoder.layers.0.conv.pointwise_conv1.weight",
                &[1536, 768, 1]
            ),
            TensorUse::Projection { rewritten: true }
        );
        assert_eq!(
            class("encoder.pre_encode.conv.3.weight", &[256, 256, 1, 1]),
            TensorUse::Projection { rewritten: false }
        );
        assert_eq!(
            class(
                "transf_decoder._decoder.layers.0.cross_attention.k_proj.weight",
                &[1024, 1024]
            ),
            TensorUse::Projection { rewritten: false }
        );
        assert_eq!(
            class(
                "transf_decoder._decoder.layers.0.cross_attention.o_proj.weight",
                &[1024, 1024]
            ),
            TensorUse::Projection { rewritten: true }
        );
        assert_eq!(
            class("encoder.layers.0.conv.depthwise_conv.weight", &[768, 1, 9]),
            TensorUse::Plain { rewritten: true }
        );
        assert_eq!(
            class("encoder.pre_encode.conv.0.weight", &[256, 1, 9, 9]),
            TensorUse::Plain { rewritten: false }
        );
        assert_eq!(
            class("encoder.layers.0.norm_conv.weight", &[768]),
            TensorUse::Plain { rewritten: false }
        );
    }

    #[test]
    fn the_override_wins_and_a_bad_one_fails_the_load() {
        let form = |raw| cohere_transcribe2_weight_form(DeviceKind::Metal, Some(raw), false);
        assert_eq!(form("f32").unwrap(), WeightForm::F32);
        assert_eq!(form(" F16 ").unwrap(), WeightForm::F16);
        assert_eq!(form("").unwrap(), WeightForm::F16);
        assert!(form("bf16").is_err());
    }
}
