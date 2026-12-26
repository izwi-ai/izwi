//! Whisper model shim adapted from Candle's implementation so generated
//! positional tensors follow the active Izwi model dtype and decoder attention
//! consumes lifecycle-owned physical state.

use std::sync::Arc;

use candle_core::{DType, Device, Tensor, D};
use candle_nn::{embedding, Conv1d, Conv1dConfig, Embedding, LayerNorm, Module, VarBuilder};
use candle_transformers::models::whisper::Config;

use crate::backends::state::{StaticAttentionLayerValue, StaticAttentionRaggedRow};
use crate::backends::BackendKind;
use crate::engine::{
    InvocationStaticAttentionLease, RetainedStaticAttentionBatch, RetainedStaticAttentionRuntimeV2,
    RetainedStaticAttentionSequenceId,
};
use crate::error::{Error, Result};
use crate::kernels::cpu_rows_linear::few_rows_product;
use crate::kernels::cuda::decode_step::graph_width;
use crate::kernels::cuda::shape_graphs::{ShapeGraphLimits, ShapeGraphs};
use crate::kernels::cuda::stretch_graphs::decode_graphs_switched_off;
use crate::kv::v2::{DomainStepIntent, StateUpdateKind};
use crate::models::shared::attention::flash::try_fused_self_attention;
use crate::models::shared::attention::mixed::{
    MixedRowLayout, MixedRowSpan, PreparedPhysicalMixedStep,
};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};
use crate::models::shared::memory::accounting::deep_copy_tensor_storage;
use crate::models::shared::memory::exact::exact_zeros;

use super::physical::WHISPER_CROSS_STATE_DOMAIN;

mod fused_encoder;

/// A linear layer. On the CPU a call of a few rows (a decoder step) runs as
/// threaded dot products over the weight where it is stored
/// ([`few_rows_product`]): Candle's CPU matmul gives a one-row product one
/// thread, which read the decoder's F32 weights at one core's memory
/// bandwidth on every token. Any other call is Candle's linear layer.
#[derive(Debug, Clone)]
struct Linear {
    inner: candle_nn::Linear,
}

impl Linear {
    fn from_weights(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            inner: candle_nn::Linear::new(weight, bias),
        }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if let Some(product) = few_rows_product(self.inner.weight(), x)? {
            return match self.inner.bias() {
                Some(bias) => product.broadcast_add(bias),
                None => Ok(product),
            };
        }
        if fuses_bias(x) {
            return crate::kernels::cuda::bias_rows::linear_forward(&self.inner, x, false);
        }
        self.inner.forward(x)
    }
}

impl Linear {
    /// [`Module::forward`], then the exact GELU.
    fn forward_gelu(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if fuses_bias(x) {
            return crate::kernels::cuda::bias_rows::linear_forward(&self.inner, x, true);
        }
        self.forward(x)?.gelu_erf()
    }
}

/// `IZWI_WHISPER_FUSED_BIAS`: on CUDA a linear layer's bias, and the GELU
/// after it, are applied to the product in place in one launch
/// ([`crate::kernels::cuda::bias_rows`]) instead of Candle's broadcast add
/// and GELU, each of which reads the product and writes a new tensor. The
/// bits are the same. On an L40S the adds and the GELU were 9 of the 33 ms
/// an encoder row takes (32 layers of 1500 positions); `0` keeps Candle's
/// ops. Other backends always run Candle's.
pub(crate) const WHISPER_FUSED_BIAS_ENV: &str = "IZWI_WHISPER_FUSED_BIAS";

fn fuses_bias(x: &Tensor) -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(WHISPER_FUSED_BIAS_ENV, true));
    x.device().is_cuda() && ENABLED.get()
}

fn linear(in_features: usize, out_features: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear {
        inner: candle_nn::linear(in_features, out_features, vb)?,
    })
}

fn linear_no_bias(in_features: usize, out_features: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear {
        inner: candle_nn::linear_no_bias(in_features, out_features, vb)?,
    })
}

fn conv1d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    config: Conv1dConfig,
    vb: VarBuilder,
) -> Result<Conv1d> {
    let weight = vb.get((out_channels, in_channels, kernel_size), "weight")?;
    let bias = vb.get(out_channels, "bias")?;
    Ok(Conv1d::new(weight, Some(bias), config))
}

fn layer_norm(size: usize, vb: VarBuilder) -> Result<LayerNorm> {
    let weight = vb.get(size, "weight")?;
    let bias = vb.get(size, "bias")?;
    Ok(LayerNorm::new(weight, bias, 1e-5))
}

fn to_add_dtype(tensor: Tensor, dtype: DType) -> Result<Tensor> {
    if tensor.dtype() == dtype {
        Ok(tensor)
    } else {
        Ok(tensor.to_dtype(dtype)?)
    }
}

/// Query rows the dense attention scores at a time. A 30 s encoder window
/// scored all 1,500 rows at once: `[20, 1500, 1500]` scores in the model
/// dtype, their F32 copy, the F32 softmax and the weights back in the model
/// dtype, held in 0.77 GB of Metal pool buffers. Each row's softmax reads
/// only its own scores, so blocks of rows compute the same values.
const DENSE_ATTENTION_QUERY_BLOCK: usize = 256;

/// Whether dense attention on Metal runs in the fused kernel. It scores and
/// normalizes in F32 whatever the model dtype, as the blocked path below
/// does, and takes a third of that path's time on a 30 s encoder window.
/// `IZWI_WHISPER_METAL_SDPA=0` returns to the blocked path.
fn whisper_metal_sdpa_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_WHISPER_METAL_SDPA", true));
    ENABLED.get()
}

#[derive(Debug, Clone)]
enum AttentionProjections {
    SelfQkv(Linear),
    Cross {
        query: Linear,
        key: Linear,
        value: Linear,
    },
}

#[derive(Debug, Clone)]
struct MultiHeadAttention {
    projections: AttentionProjections,
    out: Linear,
    n_head: usize,
    span: tracing::Span,
    softmax_span: tracing::Span,
    matmul_span: tracing::Span,
}

impl MultiHeadAttention {
    fn load_self(n_state: usize, n_head: usize, vb: VarBuilder) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "multi-head-attn");
        let softmax_span = tracing::span!(tracing::Level::TRACE, "multi-head-attn-softmax");
        let matmul_span = tracing::span!(tracing::Level::TRACE, "multi-head-attn-matmul");
        let projections = AttentionProjections::SelfQkv(Self::load_self_qkv(n_state, &vb)?);
        let out = linear(n_state, n_state, vb.pp("out_proj"))?;
        Ok(Self {
            projections,
            out,
            n_head,
            span,
            softmax_span,
            matmul_span,
        })
    }

    fn load_cross(n_state: usize, n_head: usize, vb: VarBuilder) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "multi-head-attn");
        let softmax_span = tracing::span!(tracing::Level::TRACE, "multi-head-attn-softmax");
        let matmul_span = tracing::span!(tracing::Level::TRACE, "multi-head-attn-matmul");
        let query = linear(n_state, n_state, vb.pp("q_proj"))?;
        let value = linear(n_state, n_state, vb.pp("v_proj"))?;
        let key = linear_no_bias(n_state, n_state, vb.pp("k_proj"))?;
        let projections = AttentionProjections::Cross { query, key, value };
        let out = linear(n_state, n_state, vb.pp("out_proj"))?;
        Ok(Self {
            projections,
            out,
            n_head,
            span,
            softmax_span,
            matmul_span,
        })
    }

    fn forward_dense_self_attention(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (q, k, v) = self.project_self_attention_qkv_head_major(x)?;
        let wv = self.dense_attention(&q, &k, &v)?;
        let out = self.out.forward(&wv)?;
        Ok(out)
    }

    fn load_self_qkv(n_state: usize, vb: &VarBuilder) -> Result<Linear> {
        let q_weight = vb.pp("q_proj").get((n_state, n_state), "weight")?;
        let k_weight = vb.pp("k_proj").get((n_state, n_state), "weight")?;
        let v_weight = vb.pp("v_proj").get((n_state, n_state), "weight")?;
        let q_bias = vb.pp("q_proj").get(n_state, "bias")?;
        let k_bias = Tensor::zeros(n_state, q_bias.dtype(), q_bias.device())?;
        let v_bias = vb.pp("v_proj").get(n_state, "bias")?;
        // Joined at its exact size (`Tensor::cat` rounds the joined weight
        // up to a power of two on Metal), then the parts are dropped and the
        // device synchronized, so Candle frees their buffers before a later
        // weight can inherit one.
        let weight = crate::models::shared::memory::exact::exact_concat_rows(&[
            &q_weight, &k_weight, &v_weight,
        ])?;
        let bias = Tensor::cat(&[&q_bias, &k_bias, &v_bias], 0)?;
        drop((q_weight, k_weight, v_weight));
        weight.device().synchronize()?;
        Ok(Linear::from_weights(weight, Some(bias)))
    }

    fn project_self_attention_qkv_head_major(
        &self,
        x: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let AttentionProjections::SelfQkv(self_qkv) = &self.projections else {
            return Err(Error::InferenceError(
                "Whisper cross-attention projections were used for self attention".into(),
            ));
        };
        let qkv = self_qkv.forward(x)?;
        let chunks = qkv.chunk(3, D::Minus1)?;
        let q = reshape_head_major(&chunks[0], self.n_head)?;
        let k = reshape_head_major(&chunks[1], self.n_head)?;
        let v = reshape_head_major(&chunks[2], self.n_head)?;
        // CUDA's fused attention lays q, k and v out token-major itself,
        // from any layout: a head-major copy of k and v first is two
        // copies of the window it then undoes (1.9 of an encoder row's
        // 33 ms on an L40S).
        if qkv.device().is_cuda() {
            return Ok((q, k, v));
        }
        Ok((q, k.contiguous()?, v.contiguous()?))
    }

    fn project_self_attention_qkv_token_major(
        &self,
        x: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let AttentionProjections::SelfQkv(self_qkv) = &self.projections else {
            return Err(Error::InferenceError(
                "Whisper cross-attention projections were used for self attention".into(),
            ));
        };
        let qkv = self_qkv.forward(x)?;
        let chunks = qkv.chunk(3, D::Minus1)?;
        Ok((
            reshape_token_major(&chunks[0], self.n_head)?,
            reshape_token_major(&chunks[1], self.n_head)?,
            reshape_token_major(&chunks[2], self.n_head)?,
        ))
    }

    fn project_cross_attention_query(&self, x: &Tensor) -> Result<Tensor> {
        let AttentionProjections::Cross { query, .. } = &self.projections else {
            return Err(Error::InferenceError(
                "Whisper self-attention projections were used for cross attention".into(),
            ));
        };
        reshape_token_major(&query.forward(x)?, self.n_head)
    }

    fn project_cross_attention_memory(
        &self,
        model_layer: u32,
        audio_features: &Tensor,
    ) -> Result<StaticAttentionLayerValue> {
        let AttentionProjections::Cross { key, value, .. } = &self.projections else {
            return Err(Error::InferenceError(
                "Whisper self-attention projections were used for cross attention".into(),
            ));
        };
        Ok(StaticAttentionLayerValue {
            model_layer,
            keys: reshape_token_major(&key.forward(audio_features)?, self.n_head)?,
            values: reshape_token_major(&value.forward(audio_features)?, self.n_head)?,
        })
    }

    /// [`Self::project_cross_attention_memory`] for every row of an encoder
    /// batch (`[rows, tokens, d]`): one key and one value product over all
    /// rows, each row then copied into storage of its own.
    fn project_cross_attention_memory_rows(
        &self,
        model_layer: u32,
        audio_features: &Tensor,
    ) -> Result<Vec<StaticAttentionLayerValue>> {
        let AttentionProjections::Cross { key, value, .. } = &self.projections else {
            return Err(Error::InferenceError(
                "Whisper self-attention projections were used for cross attention".into(),
            ));
        };
        let keys = key.forward(audio_features)?;
        let values = value.forward(audio_features)?;
        (0..audio_features.dim(0)?)
            .map(|row| {
                Ok(StaticAttentionLayerValue {
                    model_layer,
                    keys: deep_copy_tensor_storage(&reshape_token_major(
                        &keys.narrow(0, row, 1)?,
                        self.n_head,
                    )?)?,
                    values: deep_copy_tensor_storage(&reshape_token_major(
                        &values.narrow(0, row, 1)?,
                        self.n_head,
                    )?)?,
                })
            })
            .collect()
    }

    fn project_output_token_major(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.out.forward(&flatten_token_major(x)?)?)
    }

    fn dense_attention(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let (_, _, _, head_dim) = q.dims4()?;
        let scale = (head_dim as f64).powf(-0.25);

        let can_try_fused =
            q.device().is_cuda() || (q.device().is_metal() && whisper_metal_sdpa_enabled());
        if can_try_fused {
            if let Ok(Some(wv)) = try_fused_self_attention(q, k, v, None, head_dim, false) {
                return Ok(wv.transpose(1, 2)?.flatten_from(2)?);
            }
        }

        let q = (q * scale)?;
        let k = (k.transpose(2, 3)? * scale)?;
        let v = &v.contiguous()?;
        let (batch, heads, rows, _) = q.dims4()?;
        if rows <= DENSE_ATTENTION_QUERY_BLOCK {
            return self.attend_rows(&q, &k, v);
        }
        // The blocks are written into an exact-size output and dropped, so
        // no finished block pins a pooled buffer while the next one runs.
        let output = exact_zeros((batch, rows, heads * v.dim(3)?), v.dtype(), v.device())?;
        for first in (0..rows).step_by(DENSE_ATTENTION_QUERY_BLOCK) {
            let block = DENSE_ATTENTION_QUERY_BLOCK.min(rows - first);
            let wv = self.attend_rows(&q.narrow(2, first, block)?.contiguous()?, &k, v)?;
            output.slice_set(&wv, 1, first)?;
        }
        Ok(output)
    }

    /// The scaled query rows `q` (`[B, H, rows, D]`) attending over every
    /// key, token-major: `[B, rows, H·D]`.
    fn attend_rows(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let qk = {
            let _enter = self.matmul_span.enter();
            q.matmul(k)?
        };
        let w = {
            let _enter = self.softmax_span.enter();
            attention_weights(&qk, v.dtype())?
        };
        let wv = {
            let _enter = self.matmul_span.enter();
            w.matmul(v)?
        }
        .transpose(1, 2)?
        .flatten_from(2)?
        .contiguous()?;
        Ok(wv)
    }

    /// Dense cross attention of `x` over `audio_features`, without
    /// lifecycle state (the load-time numeric probe).
    fn forward_dense_cross_attention(&self, x: &Tensor, audio_features: &Tensor) -> Result<Tensor> {
        let AttentionProjections::Cross { query, key, value } = &self.projections else {
            return Err(Error::InferenceError(
                "Whisper self-attention projections were used for cross attention".into(),
            ));
        };
        let q = reshape_head_major(&query.forward(x)?, self.n_head)?;
        let k = reshape_head_major(&key.forward(audio_features)?, self.n_head)?.contiguous()?;
        let v = reshape_head_major(&value.forward(audio_features)?, self.n_head)?.contiguous()?;
        let wv = self.dense_attention(&q, &k, &v)?;
        Ok(self.out.forward(&wv)?)
    }
}

/// The attention softmax on F32 scores whatever the model dtype, as OpenAI
/// Whisper (`qk.float()`) and mlx-whisper (`precise=True`) do: Candle's
/// Metal softmax keeps its running max in the input dtype and its CPU
/// softmax sums in it. The weights return in `dtype`.
fn attention_weights(qk: &Tensor, dtype: DType) -> Result<Tensor> {
    Ok(candle_nn::ops::softmax_last_dim(&qk.to_dtype(DType::F32)?)?.to_dtype(dtype)?)
}

fn reshape_head_major(x: &Tensor, n_head: usize) -> Result<Tensor> {
    let (n_batch, n_ctx, n_state) = x.dims3()?;
    if n_head == 0 || n_state % n_head != 0 {
        return Err(Error::InvalidInput(
            "Whisper attention hidden size is not divisible by its head count".into(),
        ));
    }
    x.reshape((n_batch, n_ctx, n_head, n_state / n_head))?
        .transpose(1, 2)
        .map_err(Error::from)
}

fn reshape_token_major(x: &Tensor, n_head: usize) -> Result<Tensor> {
    let (n_batch, n_ctx, n_state) = x.dims3()?;
    if n_batch != 1 {
        return Err(Error::InvalidInput(format!(
            "Whisper physical attention requires batch size 1, got {n_batch}"
        )));
    }
    if n_head == 0 || n_state % n_head != 0 {
        return Err(Error::InvalidInput(
            "Whisper attention hidden size is not divisible by its head count".into(),
        ));
    }
    x.reshape((n_ctx, n_head, n_state / n_head))?
        .contiguous()
        .map_err(Error::from)
}

fn flatten_token_major(x: &Tensor) -> Result<Tensor> {
    let (n_ctx, n_head, head_dim) = x.dims3()?;
    let n_state = n_head
        .checked_mul(head_dim)
        .ok_or_else(|| Error::InvalidInput("Whisper attention width overflow".into()))?;
    x.reshape((1, n_ctx, n_state)).map_err(Error::from)
}

#[derive(Debug, Clone)]
struct ResidualAttentionBlock {
    attn: MultiHeadAttention,
    attn_ln: LayerNorm,
    cross_attn: Option<(MultiHeadAttention, LayerNorm)>,
    mlp_linear1: Linear,
    mlp_linear2: Linear,
    mlp_ln: LayerNorm,
    span: tracing::Span,
}

impl ResidualAttentionBlock {
    fn load(n_state: usize, n_head: usize, ca: bool, vb: VarBuilder) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "residual-attn");
        let attn = MultiHeadAttention::load_self(n_state, n_head, vb.pp("self_attn"))?;
        let attn_ln = layer_norm(n_state, vb.pp("self_attn_layer_norm"))?;
        let cross_attn = if ca {
            let cross_attn =
                MultiHeadAttention::load_cross(n_state, n_head, vb.pp("encoder_attn"))?;
            let cross_attn_ln = layer_norm(n_state, vb.pp("encoder_attn_layer_norm"))?;
            Some((cross_attn, cross_attn_ln))
        } else {
            None
        };
        let n_mlp = n_state * 4;
        let mlp_linear1 = linear(n_state, n_mlp, vb.pp("fc1"))?;
        let mlp_linear2 = linear(n_mlp, n_state, vb.pp("fc2"))?;
        let mlp_ln = layer_norm(n_state, vb.pp("final_layer_norm"))?;
        Ok(Self {
            attn,
            attn_ln,
            cross_attn,
            mlp_linear1,
            mlp_linear2,
            mlp_ln,
            span,
        })
    }

    fn forward_encoder(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let attn = self
            .attn
            .forward_dense_self_attention(&self.attn_ln.forward(x)?)?;
        let x = (x + attn)?;
        let mlp = self
            .mlp_linear2
            .forward(&self.mlp_linear1.forward_gelu(&self.mlp_ln.forward(&x)?)?)?;
        Ok((x + mlp)?)
    }

    /// One decoder token through this block without lifecycle state: with a
    /// single token, causal self attention is attention over itself.
    fn forward_decoder_dense_single(&self, x: &Tensor, audio_features: &Tensor) -> Result<Tensor> {
        if x.dim(1)? != 1 {
            return Err(Error::InvalidInput(
                "Whisper dense decoder probe takes exactly one token".into(),
            ));
        }
        let (cross_attn, cross_ln) = self.cross_attn.as_ref().ok_or_else(|| {
            Error::InvalidInput("Whisper decoder layer has no cross attention".into())
        })?;
        let attn = self
            .attn
            .forward_dense_self_attention(&self.attn_ln.forward(x)?)?;
        let x = (x + attn)?;
        let cross =
            cross_attn.forward_dense_cross_attention(&cross_ln.forward(&x)?, audio_features)?;
        let x = (x + cross)?;
        let mlp = self
            .mlp_linear2
            .forward(&self.mlp_linear1.forward_gelu(&self.mlp_ln.forward(&x)?)?)?;
        Ok((x + mlp)?)
    }

    fn project_cross_attention_memory(
        &self,
        model_layer: u32,
        audio_features: &Tensor,
    ) -> Result<StaticAttentionLayerValue> {
        let (cross_attn, _) = self.cross_attn.as_ref().ok_or_else(|| {
            Error::InvalidInput("Whisper decoder layer has no cross-attention projection".into())
        })?;
        let projected = cross_attn.project_cross_attention_memory(model_layer, audio_features)?;
        Ok(StaticAttentionLayerValue {
            model_layer: projected.model_layer,
            keys: deep_copy_tensor_storage(&projected.keys)?,
            values: deep_copy_tensor_storage(&projected.values)?,
        })
    }

    fn project_cross_attention_memory_rows(
        &self,
        model_layer: u32,
        audio_features: &Tensor,
    ) -> Result<Vec<StaticAttentionLayerValue>> {
        let (cross_attn, _) = self.cross_attn.as_ref().ok_or_else(|| {
            Error::InvalidInput("Whisper decoder layer has no cross-attention projection".into())
        })?;
        cross_attn.project_cross_attention_memory_rows(model_layer, audio_features)
    }

    /// One decoder block over token-major rows `x` (`[1, tokens, d]`):
    /// `self_attend(q, k, v, scale)` runs causal self attention on the rows'
    /// paged state and `cross_attend(layer, q, scale)` attends their audio
    /// memories; both take and return `[tokens, heads, head_dim]`.
    fn forward_decoder_step(
        &self,
        model_layer: usize,
        x: &Tensor,
        self_attend: impl FnOnce(&Tensor, &Tensor, &Tensor, f32) -> Result<Tensor>,
        cross_attend: impl FnOnce(u32, &Tensor, f32) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (q, k, v) = self.decoder_self_qkv(x)?;
        let scale = decoder_attention_scale(&q)?;
        let attended = self_attend(&q, &k, &v, scale)?;
        let (x, cross_query) = self.decoder_after_self_attention(x, &attended)?;
        let model_layer = u32::try_from(model_layer)
            .map_err(|_| Error::InvalidInput("Whisper layer index exceeds u32".into()))?;
        let cross_attended = cross_attend(model_layer, &cross_query, scale)?;
        self.decoder_after_cross_attention(&x, &cross_attended)
    }

    /// A decoder step's self-attention input: `x`'s token-major q, k, v.
    fn decoder_self_qkv(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let self_input = self.attn_ln.forward(x)?;
        self.attn
            .project_self_attention_qkv_token_major(&self_input)
    }

    /// The residual after self-attention's `attended` rows, and its
    /// cross-attention query.
    fn decoder_after_self_attention(
        &self,
        x: &Tensor,
        attended: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let x = (x + self.attn.project_output_token_major(attended)?)?;
        let (cross_attn, cross_ln) = self.decoder_cross_attention()?;
        let cross_query = cross_attn.project_cross_attention_query(&cross_ln.forward(&x)?)?;
        Ok((x, cross_query))
    }

    /// The layer's output after cross-attention's `cross_attended` rows.
    fn decoder_after_cross_attention(&self, x: &Tensor, cross_attended: &Tensor) -> Result<Tensor> {
        let (cross_attn, _) = self.decoder_cross_attention()?;
        let x = (x + cross_attn.project_output_token_major(cross_attended)?)?;

        let mlp = self
            .mlp_linear2
            .forward(&self.mlp_linear1.forward_gelu(&self.mlp_ln.forward(&x)?)?)?;
        Ok((x + mlp)?)
    }

    fn decoder_cross_attention(&self) -> Result<&(MultiHeadAttention, LayerNorm)> {
        self.cross_attn.as_ref().ok_or_else(|| {
            Error::InvalidInput("Whisper decoder layer has no cross attention".into())
        })
    }

    fn forward_decoder_physical(
        &self,
        model_layer: usize,
        x: &Tensor,
        self_kv: &PhysicalPagedKvCache,
        prepared: &mut PreparedPhysicalPagedStep,
        cross_kv: &InvocationStaticAttentionLease,
    ) -> Result<Tensor> {
        self.forward_decoder_step(
            model_layer,
            x,
            |q, k, v, scale| self_kv.write_and_attend(model_layer, prepared, q, k, v, scale),
            |layer, query, scale| cross_kv.attend(layer, query, &[one_query_row(query)?], scale),
        )
    }

    /// One block of a retained sequence. Decode tokens attend
    /// batch-invariantly, as a row of [`Self::forward_decoder_retained_batch`]
    /// does.
    fn forward_decoder_retained(
        &self,
        model_layer: usize,
        x: &Tensor,
        self_kv: &PhysicalPagedKvCache,
        prepared: &mut PreparedPhysicalPagedStep,
        cross_runtime: &RetainedStaticAttentionRuntimeV2,
        cross_sequence: RetainedStaticAttentionSequenceId,
    ) -> Result<Tensor> {
        self.forward_decoder_step(
            model_layer,
            x,
            |q, k, v, scale| {
                self_kv.write_and_attend_row_invariant(model_layer, prepared, q, k, v, scale)
            },
            |layer, query, scale| {
                cross_runtime.attend(
                    cross_sequence,
                    layer,
                    query,
                    &[one_query_row(query)?],
                    scale,
                )
            },
        )
    }

    /// One block of a decode step whose row `i` is one token of the
    /// retained sequence `caches[i]` / `cross`'s row `i`.
    fn forward_decoder_retained_batch(
        &self,
        model_layer: usize,
        x: &Tensor,
        caches: &[&PhysicalPagedKvCache],
        step: &mut PreparedPhysicalMixedStep,
        cross: &RetainedStaticAttentionBatch<'_>,
    ) -> Result<Tensor> {
        self.forward_decoder_step(
            model_layer,
            x,
            |q, k, v, scale| step.write_and_attend(caches, model_layer, q, k, v, scale, None, None),
            |layer, query, scale| cross.attend(layer, query, scale),
        )
    }
}

/// The one ragged row covering every query of `queries` (`[tokens, heads,
/// head_dim]`): one sequence's span.
fn one_query_row(queries: &Tensor) -> Result<StaticAttentionRaggedRow> {
    Ok(StaticAttentionRaggedRow {
        query_start: 0,
        query_len: u32::try_from(queries.dim(0)?)
            .map_err(|_| Error::InvalidInput("Whisper query length exceeds u32".into()))?,
    })
}

/// The decoder's attention scale for token-major `q` (`[tokens, heads,
/// head_dim]`).
fn decoder_attention_scale(q: &Tensor) -> Result<f32> {
    let head_dim = q.dim(2)?;
    Ok(1.0_f32 / (head_dim as f32).sqrt())
}

/// Kill switch for the Whisper decoder's step graphs (a boolean; on when
/// unset). Read by admission pricing and the loader.
pub(crate) const WHISPER_DECODE_GRAPHS_ENV: &str = "IZWI_WHISPER_DECODE_GRAPHS";

fn decode_graphs_requested() -> bool {
    crate::env::flag_or(WHISPER_DECODE_GRAPHS_ENV, true) && !decode_graphs_switched_off()
}

const MIB: u64 = 1024 * 1024;

/// What the decoder's step graphs may hold: nine segments a step (the
/// embeddings, then two per layer between its eager self- and
/// cross-attention calls) at up to twelve widths. Each graph retains its
/// input copies and outputs: a few `[width, 1280]` rows, or the last
/// segment's F32 logits (`64 x 51,866 x 4` = 13.3 MB at 64 rows); all 108
/// are 91 MB. The pool grows by 32 MiB at a time and fills before they are
/// all captured; the rest run eagerly. Room for every one of them took
/// 1.7 GB more on an L40S and was no faster at 1 to 64 requests in flight.
const DECODE_GRAPH_LIMITS: ShapeGraphLimits = ShapeGraphLimits {
    max_graphs: 112,
    retained_bytes: 128 * MIB,
    pool_bytes: 64 * MIB,
};

/// Device bytes a load on `backend` prices for the decoder's step graphs,
/// which allocate lazily on their first steps: zero off CUDA or with the
/// graphs switched off.
pub(crate) fn whisper_decode_graph_device_bytes(backend: BackendKind) -> u64 {
    if backend == BackendKind::Cuda && decode_graphs_requested() {
        DECODE_GRAPH_LIMITS.device_bytes()
    } else {
        0
    }
}

/// The decoder's step graphs (CUDA), shared by clones of the decoder, or
/// why there are none: one graph per `(segment, width)` of a retained
/// decode step ([`TextDecoder::graphed_retained_decode`]).
#[derive(Clone)]
struct DecoderStepGraphs(Arc<std::result::Result<ShapeGraphs<(usize, usize)>, String>>);

impl std::fmt::Debug for DecoderStepGraphs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DecoderStepGraphs")
    }
}

impl DecoderStepGraphs {
    fn resolve(device: &Device) -> Self {
        Self(Arc::new(
            if !crate::env::flag_or(WHISPER_DECODE_GRAPHS_ENV, true) {
                Err(format!("{WHISPER_DECODE_GRAPHS_ENV} is off"))
            } else if decode_graphs_switched_off() {
                Err("cuda.decode_graphs=off".into())
            } else {
                ShapeGraphs::resolve("Whisper decoder", device, DECODE_GRAPH_LIMITS)
            },
        ))
    }

    /// The graphs while they are on.
    fn on(&self) -> Option<&ShapeGraphs<(usize, usize)>> {
        self.0
            .as_ref()
            .as_ref()
            .ok()
            .filter(|graphs| graphs.is_on())
    }

    fn diagnostics(&self) -> serde_json::Value {
        match self.0.as_ref() {
            Ok(graphs) => graphs.diagnostics(),
            Err(reason) => serde_json::json!({ "off": reason }),
        }
    }
}

/// Runs one segment of a graphed decode step: its index, retained bytes,
/// inputs and eager body.
type SegmentRun<'a> = &'a dyn Fn(
    usize,
    u64,
    &[Tensor],
    &dyn Fn(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Tensor>>;

#[cfg(test)]
thread_local! {
    /// Tests run a retained decode step's segments eagerly, padded to a
    /// graph width of at least this many rows (0: off), as the CUDA graphs
    /// run them (there are none off CUDA).
    pub(crate) static SEGMENTED_STEP_FOR_TEST: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// `t` (`[rows, ..]`) zero-padded to `width` rows.
fn pad_rows(t: &Tensor, width: usize) -> Result<Tensor> {
    let rows = t.dim(0)?;
    if rows >= width {
        Ok(t.clone())
    } else {
        Ok(t.pad_with_zeros(0, 0, width - rows)?)
    }
}

/// Exact (erf) GELU, as OpenAI Whisper's `nn.GELU()`/`F.gelu` and HF's
/// `ACT2FN["gelu"]` compute it. Candle's `gelu()` is the tanh approximation.
fn gelu(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu_erf()?)
}

fn sinusoids(length: usize, channels: usize, device: &Device, dtype: DType) -> Result<Tensor> {
    let max_timescale = 10000f32;
    let log_timescale_increment = max_timescale.ln() / (channels / 2 - 1) as f32;
    let inv_timescales: Vec<_> = (0..channels / 2)
        .map(|i| (i as f32 * (-log_timescale_increment)).exp())
        .collect();
    let inv_timescales = Tensor::new(inv_timescales.as_slice(), device)?.unsqueeze(0)?;
    let arange = Tensor::arange(0, length as u32, device)?
        .to_dtype(DType::F32)?
        .unsqueeze(1)?;
    let sh = (length, channels / 2);
    let scaled_time = (arange.broadcast_as(sh)? * inv_timescales.broadcast_as(sh)?)?;
    let sincos = Tensor::cat(&[scaled_time.sin()?, scaled_time.cos()?], 1)?;
    to_add_dtype(sincos, dtype)
}

#[derive(Debug, Clone)]
pub struct AudioEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    positional_embedding: Tensor,
    blocks: Vec<ResidualAttentionBlock>,
    ln_post: LayerNorm,
    /// Passes run through [`fused_encoder`].
    fused: bool,
    span: tracing::Span,
    conv1_span: tracing::Span,
    conv2_span: tracing::Span,
}

impl AudioEncoder {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "audio-encoder");
        let conv1_span = tracing::span!(tracing::Level::TRACE, "conv1");
        let conv2_span = tracing::span!(tracing::Level::TRACE, "conv2");
        let n_state = cfg.d_model;
        let n_head = cfg.encoder_attention_heads;
        let n_ctx = cfg.max_source_positions;
        let cfg1 = Conv1dConfig {
            padding: 1,
            stride: 1,
            groups: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let cfg2 = Conv1dConfig {
            padding: 1,
            stride: 2,
            groups: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let conv1 = conv1d(cfg.num_mel_bins, n_state, 3, cfg1, vb.pp("conv1"))?;
        let conv2 = conv1d(n_state, n_state, 3, cfg2, vb.pp("conv2"))?;
        let positional_embedding = sinusoids(n_ctx, n_state, vb.device(), vb.dtype())?;
        let blocks = (0..cfg.encoder_layers)
            .map(|i| {
                ResidualAttentionBlock::load(n_state, n_head, false, vb.pp(format!("layers.{i}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let ln_post = layer_norm(n_state, vb.pp("layer_norm"))?;
        Ok(Self {
            conv1,
            conv2,
            positional_embedding,
            blocks,
            ln_post,
            fused: fused_encoder::serves(vb.device()),
            conv1_span,
            conv2_span,
            span,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.fused {
            let _enter = self.span.enter();
            return self.fused_passes(x);
        }
        self.forward_observed(x, &mut |_, _| Ok(()))
    }

    /// [`Self::forward`], passing each block's output to `observe` (the
    /// load-time numeric self-check reads the residual stream per layer).
    pub(crate) fn forward_observed(
        &self,
        x: &Tensor,
        observe: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let mut x = self.stem(x)?;
        for (index, block) in self.blocks.iter().enumerate() {
            x = block.forward_encoder(&x)?;
            observe(index, &x)?;
        }
        let x = self.ln_post.forward(&x)?;
        Ok(x)
    }

    /// The convolutions and the positions: the stream the blocks read.
    fn stem(&self, x: &Tensor) -> Result<Tensor> {
        let x = {
            let _enter = self.conv1_span.enter();
            gelu(&self.conv1.forward(x)?)?
        };
        let x = {
            let _enter = self.conv2_span.enter();
            gelu(&self.conv2.forward(&x)?)?
        };
        let x = x.transpose(1, 2)?;
        let (_bsize, seq_len, _hidden) = x.dims3()?;
        let positional_embedding = self.positional_embedding.narrow(0, 0, seq_len)?;
        let positional_embedding = to_add_dtype(positional_embedding, x.dtype())?;
        Ok(x.broadcast_add(&positional_embedding)?)
    }

    pub(crate) fn forward_batch(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, _, frames) = x.dims3()?;
        if batch == 0 || frames == 0 {
            return Err(Error::InvalidInput(
                "Whisper encoder batch requires non-empty rows and frames".into(),
            ));
        }
        self.forward(x)
    }
}

#[derive(Debug, Clone)]
pub struct TextDecoder {
    token_embedding: Embedding,
    positional_embedding: Tensor,
    blocks: Vec<ResidualAttentionBlock>,
    ln: LayerNorm,
    n_head: usize,
    span: tracing::Span,
    span_final: tracing::Span,
    /// CUDA graphs of a retained decode step's pure segments.
    decode_graphs: DecoderStepGraphs,
}

impl TextDecoder {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "text-decoder");
        let span_final = tracing::span!(tracing::Level::TRACE, "text-decoder-final");
        let n_state = cfg.d_model;
        let n_head = cfg.decoder_attention_heads;
        let n_ctx = cfg.max_target_positions;
        let token_embedding = embedding(cfg.vocab_size, n_state, vb.pp("embed_tokens"))?;
        let positional_embedding = vb.get((n_ctx, n_state), "embed_positions.weight")?;
        let blocks = (0..cfg.decoder_layers)
            .map(|i| {
                ResidualAttentionBlock::load(n_state, n_head, true, vb.pp(format!("layers.{i}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let ln = layer_norm(n_state, vb.pp("layer_norm"))?;
        let decode_graphs = DecoderStepGraphs::resolve(vb.device());
        Ok(Self {
            token_embedding,
            positional_embedding,
            blocks,
            ln,
            n_head,
            span,
            span_final,
            decode_graphs,
        })
    }

    pub(crate) fn install_cross_attention_memory(
        &self,
        audio_features: &Tensor,
        source_identity: [u8; 32],
        cross_kv: &mut InvocationStaticAttentionLease,
    ) -> Result<()> {
        let (batch, memory_tokens, _) = audio_features.dims3()?;
        if batch != 1 || memory_tokens == 0 {
            return Err(Error::InvalidInput(format!(
                "Whisper cross attention requires one non-empty encoder row, got batch {batch} and {memory_tokens} tokens"
            )));
        }
        let target_cursor = u64::try_from(memory_tokens)
            .map_err(|_| Error::InvalidInput("Whisper encoder length exceeds u64".into()))?;
        let intent = DomainStepIntent {
            domain: WHISPER_CROSS_STATE_DOMAIN,
            expected_cursor: 0,
            target_cursor,
            update: StateUpdateKind::StaticInitialize {
                source_identity,
                components: Vec::new(),
            },
        };
        cross_kv.begin_install(&intent)?;
        for layer in self.prepare_cross_attention_memory(audio_features)? {
            cross_kv.install_layer(layer)?;
        }
        cross_kv.commit_install()
    }

    pub(crate) fn prepare_cross_attention_memory(
        &self,
        audio_features: &Tensor,
    ) -> Result<Vec<StaticAttentionLayerValue>> {
        let (batch, memory_tokens, _) = audio_features.dims3()?;
        if batch != 1 || memory_tokens == 0 {
            return Err(Error::InvalidInput(format!(
                "Whisper cross attention requires one non-empty encoder row, got batch {batch} and {memory_tokens} tokens"
            )));
        }
        self.blocks
            .iter()
            .enumerate()
            .map(|(model_layer, block)| {
                let model_layer = u32::try_from(model_layer)
                    .map_err(|_| Error::InvalidInput("Whisper layer index exceeds u32".into()))?;
                block.project_cross_attention_memory(model_layer, audio_features)
            })
            .collect()
    }

    /// [`Self::prepare_cross_attention_memory`] for every row of an encoder
    /// batch, as each row's layers: a layer projects all the rows in one
    /// key and one value product instead of one pair per row.
    pub(crate) fn prepare_cross_attention_memory_rows(
        &self,
        audio_features: &Tensor,
    ) -> Result<Vec<Vec<StaticAttentionLayerValue>>> {
        let (rows, memory_tokens, _) = audio_features.dims3()?;
        if rows == 0 || memory_tokens == 0 {
            return Err(Error::InvalidInput(format!(
                "Whisper cross attention requires non-empty encoder rows, got {rows} rows of {memory_tokens} tokens"
            )));
        }
        // One row alone is projected as it always was.
        if rows == 1 {
            return Ok(vec![self.prepare_cross_attention_memory(audio_features)?]);
        }
        let mut memory = (0..rows)
            .map(|_| Vec::with_capacity(self.blocks.len()))
            .collect::<Vec<_>>();
        for (model_layer, block) in self.blocks.iter().enumerate() {
            let model_layer = u32::try_from(model_layer)
                .map_err(|_| Error::InvalidInput("Whisper layer index exceeds u32".into()))?;
            let layer_rows =
                block.project_cross_attention_memory_rows(model_layer, audio_features)?;
            for (row, layer) in memory.iter_mut().zip(layer_rows) {
                row.push(layer);
            }
        }
        Ok(memory)
    }

    pub(crate) fn forward_physical_at(
        &self,
        tokens: &Tensor,
        position_offset: usize,
        self_kv: &mut PhysicalPagedKvCache,
        cross_kv: &InvocationStaticAttentionLease,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (batch, token_count) = tokens.dims2()?;
        if batch != 1 || token_count == 0 {
            return Err(Error::InvalidInput(format!(
                "Whisper physical decoder requires one non-empty token row, got batch {batch} and {token_count} tokens"
            )));
        }
        if position_offset != self_kv.context_len() {
            return Err(Error::InvalidInput(format!(
                "Whisper decoder position {position_offset} does not match physical cache cursor {}",
                self_kv.context_len()
            )));
        }
        let hidden_size = self.token_embedding.embeddings().dim(1)?;
        if self.n_head == 0 || hidden_size % self.n_head != 0 {
            return Err(Error::InvalidInput(
                "Whisper decoder hidden size is not divisible by its head count".into(),
            ));
        }
        self_kv.validate_model(self.blocks.len(), self.n_head, hidden_size / self.n_head)?;
        if cross_kv.metadata()?.is_none() {
            return Err(Error::InvalidInput(
                "Whisper cross-attention memory is not installed".into(),
            ));
        }

        let position_end = position_offset
            .checked_add(token_count)
            .ok_or_else(|| Error::InvalidInput("Whisper decoder position overflow".into()))?;
        if position_end > self.positional_embedding.dim(0)? {
            return Err(Error::InvalidInput(format!(
                "Whisper decoder position {position_end} exceeds its positional capacity"
            )));
        }
        let token_embedding = self.token_embedding.forward(tokens)?;
        let positional_embedding =
            self.positional_embedding
                .narrow(0, position_offset, token_count)?;
        let positional_embedding = to_add_dtype(positional_embedding, token_embedding.dtype())?;
        let mut x = token_embedding.broadcast_add(&positional_embedding)?;
        let mut prepared = self_kv.prepare_append(position_offset, token_count)?;
        for (model_layer, block) in self.blocks.iter().enumerate() {
            x = block.forward_decoder_physical(
                model_layer,
                &x,
                self_kv,
                &mut prepared,
                cross_kv,
            )?;
        }
        let x = self.ln.forward(&x)?;
        self_kv.commit_prepared(prepared)?;
        Ok(x)
    }

    pub(crate) fn forward_retained_at(
        &self,
        tokens: &Tensor,
        position_offset: usize,
        self_kv: &mut PhysicalPagedKvCache,
        cross_runtime: &RetainedStaticAttentionRuntimeV2,
        cross_sequence: RetainedStaticAttentionSequenceId,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (batch, token_count) = tokens.dims2()?;
        if batch != 1 || token_count == 0 {
            return Err(Error::InvalidInput(format!(
                "Whisper retained decoder requires one non-empty token row, got batch {batch} and {token_count} tokens"
            )));
        }
        if position_offset != self_kv.context_len() {
            return Err(Error::InvalidInput(format!(
                "Whisper decoder position {position_offset} does not match physical cache cursor {}",
                self_kv.context_len()
            )));
        }
        let hidden_size = self.token_embedding.embeddings().dim(1)?;
        if self.n_head == 0 || hidden_size % self.n_head != 0 {
            return Err(Error::InvalidInput(
                "Whisper decoder hidden size is not divisible by its head count".into(),
            ));
        }
        self_kv.validate_model(self.blocks.len(), self.n_head, hidden_size / self.n_head)?;
        if cross_runtime.read(cross_sequence)?.is_none() {
            return Err(Error::InvalidInput(
                "Whisper retained cross-attention memory is not installed".into(),
            ));
        }
        let position_end = position_offset
            .checked_add(token_count)
            .ok_or_else(|| Error::InvalidInput("Whisper decoder position overflow".into()))?;
        if position_end > self.positional_embedding.dim(0)? {
            return Err(Error::InvalidInput(format!(
                "Whisper decoder position {position_end} exceeds its positional capacity"
            )));
        }
        let token_embedding = self.token_embedding.forward(tokens)?;
        let positional_embedding =
            self.positional_embedding
                .narrow(0, position_offset, token_count)?;
        let positional_embedding = to_add_dtype(positional_embedding, token_embedding.dtype())?;
        let mut x = token_embedding.broadcast_add(&positional_embedding)?;
        let mut prepared = self_kv.prepare_append(position_offset, token_count)?;
        for (model_layer, block) in self.blocks.iter().enumerate() {
            x = block.forward_decoder_retained(
                model_layer,
                &x,
                self_kv,
                &mut prepared,
                cross_runtime,
                cross_sequence,
            )?;
        }
        let x = self.ln.forward(&x)?;
        self_kv.commit_prepared(prepared)?;
        Ok(x)
    }

    /// One decode step of `tokens.len()` retained sequences together: row
    /// `i` appends `tokens[i]` at `positions[i]` (its cache's context) to
    /// `caches[i]` and attends `cross`'s row `i`. Each layer writes every
    /// row's K/V and attends all rows in one paged call (batch-invariant
    /// decode, as a lone row's) and one cross-attention batch. Returns the
    /// F32 logits `[rows, vocab]`. The caches advance only when the whole
    /// step succeeds.
    pub(crate) fn forward_retained_decode_batch(
        &self,
        tokens: &[u32],
        positions: &[usize],
        caches: &mut [&mut PhysicalPagedKvCache],
        cross: &RetainedStaticAttentionBatch<'_>,
    ) -> Result<Tensor> {
        let _enter = self.span.enter();
        let rows = tokens.len();
        if rows == 0 || positions.len() != rows || caches.len() != rows || cross.len() != rows {
            return Err(Error::InvalidInput(format!(
                "Whisper decode batch needs one position, cache and memory per token, got {rows} tokens, {} positions, {} caches and {} memories",
                positions.len(),
                caches.len(),
                cross.len()
            )));
        }
        let hidden_size = self.token_embedding.embeddings().dim(1)?;
        if self.n_head == 0 || hidden_size % self.n_head != 0 {
            return Err(Error::InvalidInput(
                "Whisper decoder hidden size is not divisible by its head count".into(),
            ));
        }
        let capacity = self.positional_embedding.dim(0)?;
        for (cache, position) in caches.iter().zip(positions) {
            if *position != cache.context_len() {
                return Err(Error::InvalidInput(format!(
                    "Whisper decoder position {position} does not match physical cache cursor {}",
                    cache.context_len()
                )));
            }
            if *position >= capacity {
                return Err(Error::InvalidInput(format!(
                    "Whisper decoder position {} exceeds its positional capacity",
                    position + 1
                )));
            }
            cache.validate_model(self.blocks.len(), self.n_head, hidden_size / self.n_head)?;
        }
        let device = self.positional_embedding.device();
        let token_ids = Tensor::from_slice(tokens, rows, device)?;
        let position_ids = positions
            .iter()
            .map(|position| {
                u32::try_from(*position)
                    .map_err(|_| Error::InvalidInput("Whisper decoder position exceeds u32".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let graphed = self
            .decode_graphs
            .on()
            .zip(graph_width(rows))
            .map(|(graphs, width)| (graphs, width, position_ids.clone()));
        let position_ids = Tensor::from_vec(position_ids, rows, device)?;
        let layout = MixedRowLayout::new(
            positions
                .iter()
                .map(|start_pos| MixedRowSpan {
                    start_pos: *start_pos,
                    q_len: 1,
                })
                .collect(),
            rows,
        )?;
        let (step, logits) = {
            let refs = caches.iter().map(|cache| &**cache).collect::<Vec<_>>();
            // The attention calls of a step run between its graphed
            // segments, never inside a capture.
            let mut step = PreparedPhysicalMixedStep::new(&refs, layout)?
                .with_row_invariant_decode()
                .with_eager_decode();
            let logits =
                (|| -> Result<Tensor> {
                    if let Some((graphs, width, positions)) = graphed {
                        let run = |segment: usize,
                               retained: u64,
                               inputs: &[Tensor],
                               body: &dyn Fn(&[Tensor]) -> Result<Vec<Tensor>>| {
                        graphs.run((segment, width), retained, inputs, body)
                    };
                        return self.graphed_retained_decode(
                            &run, width, tokens, &positions, &refs, &mut step, cross,
                        );
                    }
                    #[cfg(test)]
                    if let Some(width) = Some(SEGMENTED_STEP_FOR_TEST.with(std::cell::Cell::get))
                        .filter(|min| *min > 0)
                        .and_then(|min| graph_width(rows.max(min)))
                    {
                        let run = |_: usize,
                               _: u64,
                               inputs: &[Tensor],
                               body: &dyn Fn(&[Tensor]) -> Result<Vec<Tensor>>| {
                        body(inputs)
                    };
                        let positions = positions
                            .iter()
                            .map(|position| *position as u32)
                            .collect::<Vec<_>>();
                        return self.graphed_retained_decode(
                            &run, width, tokens, &positions, &refs, &mut step, cross,
                        );
                    }
                    let mut x = self.embed_step(&token_ids, &position_ids)?;
                    for (model_layer, block) in self.blocks.iter().enumerate() {
                        x = block.forward_decoder_retained_batch(
                            model_layer,
                            &x,
                            &refs,
                            &mut step,
                            cross,
                        )?;
                    }
                    Ok(self.final_linear(&self.ln.forward(&x)?)?.squeeze(0)?)
                })();
            (step, logits)
        };
        step.finish(caches, logits)
    }

    /// The decoder input of a step: each row's token and positional
    /// embedding, `[1, rows, d_model]`.
    fn embed_step(&self, token_ids: &Tensor, position_ids: &Tensor) -> Result<Tensor> {
        let token_embedding = self.token_embedding.forward(token_ids)?;
        let positional_embedding = to_add_dtype(
            self.positional_embedding.index_select(position_ids, 0)?,
            token_embedding.dtype(),
        )?;
        Ok((token_embedding + positional_embedding)?.unsqueeze(0)?)
    }

    /// [`Self::forward_retained_decode_batch`]'s layers through the step
    /// graphs: the rows pad to `width` and the step's pure segments (the
    /// embeddings and first self-attention projection; per layer, the
    /// self-attention output to the cross-attention query, and the
    /// cross-attention output through the MLP to the next layer's
    /// projection or the logits) replay one CUDA graph per `(segment,
    /// width)`, each checked bit for bit against its eager segment on its
    /// first two runs. The self- and cross-attention calls stay eager over
    /// the real rows, as their per-step metadata and caches require.
    ///
    /// `run` runs one segment (its index, retained bytes, inputs and eager
    /// body): through the graphs, or eagerly in tests.
    #[allow(clippy::too_many_arguments)]
    fn graphed_retained_decode(
        &self,
        run: SegmentRun<'_>,
        width: usize,
        tokens: &[u32],
        positions: &[u32],
        caches: &[&PhysicalPagedKvCache],
        step: &mut PreparedPhysicalMixedStep,
        cross: &RetainedStaticAttentionBatch<'_>,
    ) -> Result<Tensor> {
        let rows = tokens.len();
        let device = self.positional_embedding.device();
        let padded = |values: &[u32]| -> Result<Tensor> {
            let mut values = values.to_vec();
            values.resize(width, 0);
            Ok(Tensor::from_vec(values, width, device)?)
        };
        let hidden = self.token_embedding.embeddings().dim(1)?;
        let vocab = self.token_embedding.embeddings().dim(0)?;
        let bytes = |t: &[Tensor]| {
            t.iter()
                .map(|t| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
                .sum::<u64>()
        };
        // A segment keeps stable copies of its inputs and at most four
        // `[width, d_model]` F32 outputs, or the F32 logits.
        let rows_bytes = (4 * width * hidden * 4) as u64;
        let logits_bytes = (width * vocab * 4) as u64;
        let wrong_inputs = |count: usize| {
            Error::InferenceError(format!(
                "Whisper decoder step graph received {count} inputs"
            ))
        };
        let first = self
            .blocks
            .first()
            .ok_or_else(|| Error::InvalidInput("Whisper decoder has no layers".into()))?;
        let inputs = [padded(tokens)?, padded(positions)?];
        let mut state = run(0, bytes(&inputs) + rows_bytes, &inputs, &|inputs| {
            let [ids, positions] = inputs else {
                return Err(wrong_inputs(inputs.len()));
            };
            let x = self.embed_step(ids, positions)?;
            let (q, k, v) = first.decoder_self_qkv(&x)?;
            Ok(vec![x, q, k, v])
        })?;
        for (model_layer, block) in self.blocks.iter().enumerate() {
            let [x, q, k, v] =
                <[Tensor; 4]>::try_from(state).map_err(|outputs| wrong_inputs(outputs.len()))?;
            let scale = decoder_attention_scale(&q)?;
            let real = |t: &Tensor| t.narrow(0, 0, rows);
            let attended = step.write_and_attend(
                caches,
                model_layer,
                &real(&q)?,
                &real(&k)?,
                &real(&v)?,
                scale,
                None,
                None,
            )?;
            let inputs = [x, pad_rows(&attended, width)?];
            let after_self = run(
                1 + 2 * model_layer,
                bytes(&inputs) + rows_bytes,
                &inputs,
                &|inputs| {
                    let [x, attended] = inputs else {
                        return Err(wrong_inputs(inputs.len()));
                    };
                    let (x, cross_query) = block.decoder_after_self_attention(x, attended)?;
                    Ok(vec![x, cross_query])
                },
            )?;
            let [x, cross_query] = <[Tensor; 2]>::try_from(after_self)
                .map_err(|outputs| wrong_inputs(outputs.len()))?;
            let layer = u32::try_from(model_layer)
                .map_err(|_| Error::InvalidInput("Whisper layer index exceeds u32".into()))?;
            let cross_attended = cross.attend(layer, &cross_query.narrow(0, 0, rows)?, scale)?;
            let inputs = [x, pad_rows(&cross_attended, width)?];
            let next = self.blocks.get(model_layer + 1);
            let retained = bytes(&inputs)
                + if next.is_some() {
                    rows_bytes
                } else {
                    logits_bytes
                };
            state = run(2 + 2 * model_layer, retained, &inputs, &|inputs| {
                let [x, cross_attended] = inputs else {
                    return Err(wrong_inputs(inputs.len()));
                };
                let x = block.decoder_after_cross_attention(x, cross_attended)?;
                match next {
                    Some(next) => {
                        let (q, k, v) = next.decoder_self_qkv(&x)?;
                        Ok(vec![x, q, k, v])
                    }
                    None => Ok(vec![self
                        .final_linear(&self.ln.forward(&x)?)?
                        .squeeze(0)?]),
                }
            })?;
        }
        let logits = state.pop().ok_or_else(|| {
            Error::InferenceError("Whisper decoder graphs returned no logits".into())
        })?;
        Ok(logits.narrow(0, 0, rows)?)
    }

    /// The decoder's step graphs: captures, replays and why they are off.
    pub(crate) fn decode_graphs_diagnostics(&self) -> serde_json::Value {
        self.decode_graphs.diagnostics()
    }

    /// One decoder step for `token` at position 0 over `audio_features`
    /// (`[1, frames, d_model]`), without lifecycle state, passing each
    /// block's output to `observe`. Returns the F32 logits `[1, 1, vocab]`.
    /// The load-time numeric self-check and the precision parity tests use
    /// it; serving decodes through the physical caches.
    pub(crate) fn forward_dense_single_step(
        &self,
        token: u32,
        audio_features: &Tensor,
        observe: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let tokens = Tensor::new(&[[token]], audio_features.device())?;
        let token_embedding = self.token_embedding.forward(&tokens)?;
        let positional_embedding = self.positional_embedding.narrow(0, 0, 1)?;
        let positional_embedding = to_add_dtype(positional_embedding, token_embedding.dtype())?;
        let mut x = token_embedding.broadcast_add(&positional_embedding)?;
        for (index, block) in self.blocks.iter().enumerate() {
            x = block.forward_decoder_dense_single(&x, audio_features)?;
            observe(index, &x)?;
        }
        self.final_linear(&self.ln.forward(&x)?)
    }

    /// Logits in F32 whatever the model dtype, as OpenAI Whisper's
    /// `.float()`: the product runs in the model dtype and is cast after it,
    /// and the sampler, the suppression masks and the log-probabilities read
    /// F32.
    pub fn final_linear(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span_final.enter();
        let embeddings = self.token_embedding.embeddings();
        if x.device().is_cpu() {
            // A decoder step is a few rows: threaded dot products over the
            // table where it is stored.
            if let Some(logits) = few_rows_product(embeddings, x)? {
                return Ok(logits);
            }
            if x.rank() == 3 {
                // `x · Eᵀ` asks the CPU matmul for a contiguous `Eᵀ`, which
                // copies the whole 51,866 x 1,280 table on every call.
                // `E · xᵀ` reads the table as stored and transposes only the
                // small sides.
                let (batch, tokens, width) = x.dims3()?;
                let rows = x.reshape((batch * tokens, width))?;
                let logits = embeddings.matmul(&rows.t()?.contiguous()?)?;
                let logits = logits.t()?.contiguous()?.reshape((batch, tokens, ()))?;
                return Ok(logits.to_dtype(DType::F32)?);
            }
        }
        let w = embeddings.broadcast_left(x.dim(0)?)?;
        let logits = x.matmul(&w.t()?)?;
        Ok(logits.to_dtype(DType::F32)?)
    }
}

#[derive(Debug, Clone)]
pub struct Whisper {
    pub encoder: AudioEncoder,
    pub decoder: TextDecoder,
    pub config: Config,
}

impl Whisper {
    pub fn load(vb: &VarBuilder, config: Config) -> Result<Self> {
        let encoder = AudioEncoder::load(vb.pp("model.encoder"), &config)?;
        let decoder = TextDecoder::load(vb.pp("model.decoder"), &config)?;
        Ok(Self {
            encoder,
            decoder,
            config,
        })
    }

    /// The load-time numeric probe: `mel` (`[1, mel_bins, frames]`, in the
    /// model dtype) through the encoder, then one decoder step for `token`
    /// over its output. Returns each encoder and decoder block's output, the
    /// encoder output and the F32 logits, copied to the host as they are
    /// produced so the probe holds no device memory per layer.
    pub(crate) fn numeric_probe(&self, mel: &Tensor, token: u32) -> Result<Vec<(String, Tensor)>> {
        let mut outputs = Vec::new();
        let host = |x: &Tensor| x.to_device(&Device::Cpu).map_err(Error::from);
        let features = self.encoder.forward_observed(mel, &mut |index, x| {
            outputs.push((format!("encoder.layers.{index}"), host(x)?));
            Ok(())
        })?;
        outputs.push(("encoder.output".into(), host(&features)?));
        let mut observe = |index: usize, x: &Tensor| {
            outputs.push((format!("decoder.layers.{index}"), host(x)?));
            Ok(())
        };
        let logits = self
            .decoder
            .forward_dense_single_step(token, &features, &mut observe)?;
        outputs.push(("logits".into(), host(&logits)?));
        Ok(outputs)
    }
}

/// A tiny random Whisper for precision tests: checkpoint-named F32
/// tensors with xorshift values, loadable at any dtype through
/// `VarBuilder::from_tensors`.
#[cfg(test)]
pub(crate) mod test_fixture {
    use std::collections::HashMap;

    use candle_core::{Device, Tensor};
    use candle_transformers::models::whisper::Config;

    use crate::kernels::numeric_check::xorshift_tensor;

    pub(crate) fn tiny_config() -> Config {
        Config {
            num_mel_bins: 16,
            max_source_positions: 24,
            d_model: 64,
            encoder_attention_heads: 4,
            encoder_layers: 2,
            vocab_size: 96,
            max_target_positions: 8,
            decoder_attention_heads: 4,
            decoder_layers: 2,
            suppress_tokens: Vec::new(),
        }
    }

    /// Projection weights in `[-weight_scale, weight_scale)`; LayerNorm
    /// gains near one and small biases, so activations stay O(1) at a
    /// weight scale of about 0.2.
    pub(crate) fn tiny_tensors(config: &Config, weight_scale: f32) -> HashMap<String, Tensor> {
        let d = config.d_model;
        let mut seed = 0u64;
        let mut tensors = HashMap::new();
        let mut put = |name: String, shape: &[usize], scale: f32, offset: f32| {
            seed += 1;
            let tensor = (xorshift_tensor(shape, seed, scale, &Device::Cpu).unwrap()
                + f64::from(offset))
            .unwrap();
            tensors.insert(name, tensor);
        };
        let linear = |put: &mut dyn FnMut(String, &[usize], f32, f32),
                      name: &str,
                      out: usize,
                      inp: usize,
                      bias: bool| {
            put(format!("{name}.weight"), &[out, inp], weight_scale, 0.0);
            if bias {
                put(format!("{name}.bias"), &[out], 0.05, 0.0);
            }
        };
        let layer_norm = |put: &mut dyn FnMut(String, &[usize], f32, f32), name: &str| {
            put(format!("{name}.weight"), &[d], 0.1, 1.0);
            put(format!("{name}.bias"), &[d], 0.05, 0.0);
        };
        let block = |put: &mut dyn FnMut(String, &[usize], f32, f32), prefix: &str, cross: bool| {
            for (proj, bias) in [("q_proj", true), ("k_proj", false), ("v_proj", true)] {
                linear(put, &format!("{prefix}.self_attn.{proj}"), d, d, bias);
            }
            linear(put, &format!("{prefix}.self_attn.out_proj"), d, d, true);
            layer_norm(put, &format!("{prefix}.self_attn_layer_norm"));
            if cross {
                for (proj, bias) in [
                    ("q_proj", true),
                    ("k_proj", false),
                    ("v_proj", true),
                    ("out_proj", true),
                ] {
                    linear(put, &format!("{prefix}.encoder_attn.{proj}"), d, d, bias);
                }
                layer_norm(put, &format!("{prefix}.encoder_attn_layer_norm"));
            }
            linear(put, &format!("{prefix}.fc1"), 4 * d, d, true);
            linear(put, &format!("{prefix}.fc2"), d, 4 * d, true);
            layer_norm(put, &format!("{prefix}.final_layer_norm"));
        };
        let encoder = "model.encoder";
        put(
            format!("{encoder}.conv1.weight"),
            &[d, config.num_mel_bins, 3],
            weight_scale,
            0.0,
        );
        put(format!("{encoder}.conv1.bias"), &[d], 0.05, 0.0);
        put(
            format!("{encoder}.conv2.weight"),
            &[d, d, 3],
            weight_scale,
            0.0,
        );
        put(format!("{encoder}.conv2.bias"), &[d], 0.05, 0.0);
        for layer in 0..config.encoder_layers {
            block(&mut put, &format!("{encoder}.layers.{layer}"), false);
        }
        layer_norm(&mut put, &format!("{encoder}.layer_norm"));
        let decoder = "model.decoder";
        put(
            format!("{decoder}.embed_tokens.weight"),
            &[config.vocab_size, d],
            1.0,
            0.0,
        );
        put(
            format!("{decoder}.embed_positions.weight"),
            &[config.max_target_positions, d],
            0.5,
            0.0,
        );
        for layer in 0..config.decoder_layers {
            block(&mut put, &format!("{decoder}.layers.{layer}"), true);
        }
        layer_norm(&mut put, &format!("{decoder}.layer_norm"));
        tensors
    }
}

#[cfg(test)]
mod tests {
    use super::{
        decode_graphs_requested, flatten_token_major, gelu, pad_rows, reshape_head_major,
        reshape_token_major, sinusoids, whisper_decode_graph_device_bytes,
        whisper_metal_sdpa_enabled, BackendKind, DecoderStepGraphs, WHISPER_DECODE_GRAPHS_ENV,
    };
    use candle_core::{DType, Device, Tensor};

    #[test]
    fn gelu_is_exact_erf_like_openai_whisper() {
        let x = Tensor::new(&[1.0f32, -1.0, 3.0], &Device::Cpu).expect("input");
        let y = gelu(&x).expect("gelu").to_vec1::<f32>().expect("values");
        // torch.nn.functional.gelu(torch.tensor([1., -1., 3.])), approximate="none".
        let expected = [0.841_344_7f32, -0.158_655_26, 2.995_950_2];
        for (got, want) in y.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "gelu {got} != {want}");
        }
    }

    #[test]
    fn sinusoidal_embedding_uses_requested_dtype() {
        let device = Device::Cpu;
        let pos = sinusoids(4, 8, &device, DType::F16).expect("sinusoids");
        assert_eq!(pos.dtype(), DType::F16);

        let activations = Tensor::zeros((1, 4, 8), DType::F16, &device).expect("activations");
        activations
            .broadcast_add(&pos)
            .expect("same-dtype positional add");
    }

    #[test]
    fn attention_reshape_helpers_preserve_token_and_head_order() {
        let device = Device::Cpu;
        let input = Tensor::from_vec(
            (0..24).map(|value| value as f32).collect::<Vec<_>>(),
            (1, 3, 8),
            &device,
        )
        .expect("input");
        let token_major = reshape_token_major(&input, 2).expect("token-major");
        assert_eq!(token_major.dims(), &[3, 2, 4]);
        let flattened = flatten_token_major(&token_major).expect("flattened");
        assert_eq!(flattened.dims(), input.dims());
        assert_eq!(
            flattened.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            input.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );

        let head_major = reshape_head_major(&input, 2).expect("head-major");
        assert_eq!(head_major.dims(), &[1, 2, 3, 4]);
        let head_major_values = head_major
            .transpose(1, 2)
            .unwrap()
            .reshape((1, 3, 8))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(
            head_major_values,
            input.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    #[test]
    fn token_major_reshape_rejects_non_scalar_batch() {
        let input = Tensor::zeros((2, 3, 8), DType::F32, &Device::Cpu).expect("input");
        assert!(reshape_token_major(&input, 2).is_err());
    }

    #[test]
    fn whisper_metal_sdpa_is_on_unless_switched_off() {
        let _guard = crate::env_test_lock().lock().expect("env lock");
        for (value, expected) in [
            ("1", true),
            ("true", true),
            ("YES", true),
            (" on ", true),
            ("", true),
            ("0", false),
            ("off", false),
        ] {
            std::env::set_var("IZWI_WHISPER_METAL_SDPA", value);
            assert_eq!(whisper_metal_sdpa_enabled(), expected, "{value:?}");
        }
        std::env::remove_var("IZWI_WHISPER_METAL_SDPA");
        assert!(whisper_metal_sdpa_enabled());
    }

    /// The tiny model at `dtype` on `device`, and its probe on the shared
    /// xorshift mel: (name, host F32 values) per probed tensor.
    fn probe_at(dtype: DType, device: &Device) -> Vec<(String, Vec<f32>)> {
        use super::test_fixture::{tiny_config, tiny_tensors};
        use crate::kernels::numeric_check::{host_f32, xorshift_tensor};

        let config = tiny_config();
        let vb = candle_nn::VarBuilder::from_tensors(tiny_tensors(&config, 0.2), dtype, device);
        let whisper = super::Whisper::load(&vb, config.clone()).expect("tiny whisper");
        let frames = config.max_source_positions * 2;
        let mel = xorshift_tensor(&[1, config.num_mel_bins, frames], 7, 1.5, device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        whisper
            .numeric_probe(&mel, 3)
            .expect("probe")
            .into_iter()
            .map(|(name, tensor)| (name, host_f32(&tensor).unwrap()))
            .collect()
    }

    fn argmax(values: &[f32]) -> usize {
        values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .unwrap()
    }

    /// F16 weights and activations against F32 on the same weights: every
    /// block output and the encoder output within F16 rounding, the logits
    /// F32 with the same top-1.
    fn assert_f16_tracks_f32(f16: &[(String, Vec<f32>)], f32: &[(String, Vec<f32>)]) {
        use crate::kernels::numeric_check::relative_l2;

        assert_eq!(f16.len(), f32.len());
        // Two blocks each side, the encoder output and the logits.
        assert_eq!(f16.len(), 6);
        for ((name, low), (reference_name, reference)) in f16.iter().zip(f32) {
            assert_eq!(name, reference_name);
            let rel = relative_l2(low, reference);
            assert!(rel < 1e-2, "{name}: F16 vs F32 relative L2 {rel:e}");
        }
        let (_, logits) = f16.last().unwrap();
        let (_, reference) = f32.last().unwrap();
        assert_eq!(logits.len(), super::test_fixture::tiny_config().vocab_size);
        assert_eq!(argmax(logits), argmax(reference), "top-1 logit");
    }

    #[test]
    fn f16_whisper_tracks_f32_encoder_and_decoder_on_cpu() {
        let f32 = probe_at(DType::F32, &Device::Cpu);
        let f16 = probe_at(DType::F16, &Device::Cpu);
        assert_f16_tracks_f32(&f16, &f32);
        // F16 is not silently F32: the outputs differ by rounding.
        assert_ne!(f16[0].1, f32[0].1);
    }

    #[test]
    fn whisper_logits_are_f32_under_f16_weights() {
        use super::test_fixture::{tiny_config, tiny_tensors};
        use crate::kernels::numeric_check::xorshift_tensor;

        let config = tiny_config();
        let device = Device::Cpu;
        let vb =
            candle_nn::VarBuilder::from_tensors(tiny_tensors(&config, 0.2), DType::F16, &device);
        let whisper = super::Whisper::load(&vb, config.clone()).expect("tiny whisper");
        let features = xorshift_tensor(
            &[1, config.max_source_positions, config.d_model],
            9,
            1.0,
            &device,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let logits = whisper
            .decoder
            .forward_dense_single_step(3, &features, &mut |_, x| {
                assert_eq!(x.dtype(), DType::F16, "the residual stream stays F16");
                Ok(())
            })
            .unwrap();
        assert_eq!(logits.dtype(), DType::F32);
        assert_eq!(logits.dims(), &[1, 1, config.vocab_size]);
    }

    /// Dense attention scored by blocks of query rows returns what one pass
    /// over every row does, including a short last block, within F32
    /// rounding (the CPU matrix product blocks its sums by its row count).
    #[test]
    fn blocked_dense_attention_matches_one_pass() {
        use super::{MultiHeadAttention, DENSE_ATTENTION_QUERY_BLOCK};
        let device = Device::Cpu;
        let (heads, head_dim) = (4, 16);
        let attention = MultiHeadAttention::load_self(
            heads * head_dim,
            heads,
            candle_nn::VarBuilder::zeros(DType::F32, &device),
        )
        .unwrap();
        let rows = 2 * DENSE_ATTENTION_QUERY_BLOCK + 37;
        let hashed = |seed: usize, rows: usize| {
            let values = (0..heads * rows * head_dim)
                .map(|i| (((i * 2_654_435_761 + seed) % 1_000) as f32 / 500.0) - 1.0)
                .collect::<Vec<_>>();
            Tensor::from_vec(values, (1, heads, rows, head_dim), &device).unwrap()
        };
        let (q, k, v) = (hashed(1, rows), hashed(2, rows), hashed(3, rows));
        let blocked = attention.dense_attention(&q, &k, &v).unwrap();
        let scale = (head_dim as f64).powf(-0.25);
        let one_pass = attention
            .attend_rows(
                &(&q * scale).unwrap(),
                &(k.transpose(2, 3).unwrap() * scale).unwrap(),
                &v,
            )
            .unwrap();
        assert_eq!(blocked.dims(), &[1, rows, heads * head_dim]);
        assert_eq!(blocked.dims(), one_pass.dims());
        let difference = (blocked - one_pass)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(difference <= 1e-6, "{difference}");
    }

    /// A softmax over 4096 equal F16 scores: an F16 running sum stops at
    /// 2048 (2048 + 1 rounds back to 2048), which would double every
    /// attention weight. On F32 scores each weight is 1/4096, exact in F16.
    #[test]
    fn whisper_attention_softmax_runs_on_f32_scores() {
        let qk = Tensor::zeros((1, 1, 1, 4096), DType::F16, &Device::Cpu).unwrap();
        let weights = super::attention_weights(&qk, DType::F16).unwrap();
        assert_eq!(weights.dtype(), DType::F16);
        let values = weights
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(
            values.iter().all(|value| *value == 1.0 / 4096.0),
            "{:?}",
            &values[..4]
        );
    }

    fn argmax_rows(logits: &Tensor) -> Vec<u32> {
        logits
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap()
            .iter()
            .map(|row| argmax(row) as u32)
            .collect()
    }

    /// Rows of the tiny Whisper with different audio memories, prompt
    /// lengths and join steps, decoded greedily one row at a time
    /// (`forward_retained_at`) and together (`forward_retained_decode_batch`,
    /// whose batch changes as rows join): every step picks the same tokens,
    /// with logits within `tolerance` of the lone rows'. Returns the largest
    /// logit difference seen.
    fn retained_decode_rows_match_alone(device: &Device, dtype: DType, tolerance: f32) -> f32 {
        use super::test_fixture::{tiny_config, tiny_tensors};
        use crate::engine::test_retained_static_runtime;
        use crate::kernels::numeric_check::xorshift_tensor;
        use crate::kv::v2::StateDType;
        use crate::models::shared::attention::physical::test_physical_caches_with_dtype_on;

        let mut config = tiny_config();
        config.max_target_positions = 32;
        let vb = candle_nn::VarBuilder::from_tensors(tiny_tensors(&config, 0.2), dtype, device);
        let whisper = super::Whisper::load(&vb, config.clone()).expect("tiny whisper");
        let decoder = &whisper.decoder;
        let heads = config.decoder_attention_heads;
        let head_dim = config.d_model / heads;
        // (prompt tokens, step the row joins the batch at)
        let rows = [
            (vec![3u32], 0usize),
            (vec![5, 2, 7], 0),
            (vec![9, 4, 11, 6, 2], 2),
        ];
        let steps = 6;
        let mut caches = test_physical_caches_with_dtype_on(
            device,
            dtype,
            config.decoder_layers,
            heads,
            head_dim,
            config.max_target_positions,
            2 * rows.len(),
        );
        let state_dtype = if dtype == DType::F32 {
            StateDType::F32
        } else {
            StateDType::F16
        };
        let runtime = test_retained_static_runtime(
            device,
            state_dtype,
            &(0..config.decoder_layers as u32).collect::<Vec<_>>(),
            heads as u32,
            head_dim as u32,
            config.max_source_positions as u64,
            2 * rows.len() as u32,
        );
        // Sequence `2i` decodes row `i` alone; `2i + 1` decodes it batched.
        let mut sequences = Vec::new();
        let mut alone_logits = Vec::new();
        for (row, (prompt, _)) in rows.iter().enumerate() {
            let features = xorshift_tensor(
                &[1, config.max_source_positions, config.d_model],
                40 + row as u64,
                1.0,
                device,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let memory = decoder.prepare_cross_attention_memory(&features).unwrap();
            let mut prompt_logits = None;
            for copy in 0..2 {
                let sequence = runtime.register_sequence().unwrap();
                runtime
                    .install(sequence, [row as u8 + 1; 32], memory.clone())
                    .unwrap();
                let tokens = Tensor::new(prompt.as_slice(), device)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap();
                let hidden = decoder
                    .forward_retained_at(
                        &tokens,
                        0,
                        &mut caches[2 * row + copy],
                        &runtime,
                        sequence,
                    )
                    .unwrap();
                let last = hidden.narrow(1, prompt.len() - 1, 1).unwrap();
                prompt_logits = Some(decoder.final_linear(&last).unwrap().flatten_all().unwrap());
                sequences.push(sequence);
            }
            alone_logits.push(prompt_logits.unwrap());
        }
        let mut batched_logits = alone_logits.clone();
        let mut largest = 0.0f32;
        for step in 0..steps {
            let live = (0..rows.len())
                .filter(|row| rows[*row].1 <= step)
                .collect::<Vec<_>>();
            let mut tokens = Vec::new();
            let mut positions = Vec::new();
            for row in &live {
                let alone = argmax_rows(&alone_logits[*row].unsqueeze(0).unwrap())[0];
                let together = argmax_rows(&batched_logits[*row].unsqueeze(0).unwrap())[0];
                assert_eq!(alone, together, "step {step} row {row}");
                let position = caches[2 * row].context_len();
                assert_eq!(caches[2 * row + 1].context_len(), position);
                let token = Tensor::new(&[[alone]], device).unwrap();
                let hidden = decoder
                    .forward_retained_at(
                        &token,
                        position,
                        &mut caches[2 * row],
                        &runtime,
                        sequences[2 * row],
                    )
                    .unwrap();
                alone_logits[*row] = decoder
                    .final_linear(&hidden)
                    .unwrap()
                    .flatten_all()
                    .unwrap();
                tokens.push(together);
                positions.push(position);
            }
            let batch_sequences = live
                .iter()
                .map(|row| sequences[2 * row + 1])
                .collect::<Vec<_>>();
            let cross = runtime.prepare_batch(&batch_sequences).unwrap();
            let mut batch_caches = caches
                .iter_mut()
                .enumerate()
                .filter(|(index, _)| index % 2 == 1 && live.contains(&(index / 2)))
                .map(|(_, cache)| cache)
                .collect::<Vec<_>>();
            let logits = decoder
                .forward_retained_decode_batch(&tokens, &positions, &mut batch_caches, &cross)
                .unwrap();
            drop(cross);
            assert_eq!(logits.dims(), &[live.len(), config.vocab_size]);
            assert_eq!(logits.dtype(), DType::F32);
            for (index, row) in live.iter().enumerate() {
                batched_logits[*row] = logits.get(index).unwrap();
                let difference = (&batched_logits[*row] - &alone_logits[*row])
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert!(
                    difference <= tolerance,
                    "step {step} row {row}: {difference}"
                );
                largest = largest.max(difference);
            }
        }
        for row in 0..rows.len() {
            assert_eq!(
                caches[2 * row].context_len(),
                caches[2 * row + 1].context_len()
            );
        }
        largest
    }

    /// The cross-attention memory of an encoder batch, projected for all
    /// rows at once, is each row's own projection to rounding (one product
    /// over all rows sums in a different order than a product per row); a
    /// batch of one row takes the per-row path and is the same bits.
    #[test]
    fn cross_attention_memory_of_a_batch_matches_rows_alone_on_cpu() {
        use super::test_fixture::{tiny_config, tiny_tensors};
        use crate::kernels::numeric_check::xorshift_tensor;

        let config = tiny_config();
        let device = Device::Cpu;
        let vb =
            candle_nn::VarBuilder::from_tensors(tiny_tensors(&config, 0.2), DType::F32, &device);
        let whisper = super::Whisper::load(&vb, config.clone()).expect("tiny whisper");
        let decoder = &whisper.decoder;
        let features = xorshift_tensor(
            &[3, config.max_source_positions, config.d_model],
            71,
            1.0,
            &device,
        )
        .unwrap();
        let batched = decoder
            .prepare_cross_attention_memory_rows(&features)
            .unwrap();
        assert_eq!(batched.len(), 3);
        let flat = |tensor: &Tensor| tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let close = |left: &Tensor, right: &Tensor| {
            flat(left)
                .iter()
                .zip(flat(right))
                .all(|(left, right)| (left - right).abs() <= 1e-5 * (1.0 + right.abs()))
        };
        for (row, layers) in batched.iter().enumerate() {
            let lone = features.narrow(0, row, 1).unwrap();
            let alone = decoder.prepare_cross_attention_memory(&lone).unwrap();
            assert_eq!(layers.len(), alone.len());
            for (batched, alone) in layers.iter().zip(&alone) {
                assert_eq!(batched.model_layer, alone.model_layer);
                assert_eq!(batched.keys.dims(), alone.keys.dims());
                assert!(close(&batched.keys, &alone.keys), "row {row} keys");
                assert!(close(&batched.values, &alone.values), "row {row} values");
            }
            let single = decoder.prepare_cross_attention_memory_rows(&lone).unwrap();
            for (single, alone) in single[0].iter().zip(&alone) {
                assert_eq!(flat(&single.keys), flat(&alone.keys), "lone row {row} keys");
                assert_eq!(flat(&single.values), flat(&alone.values));
            }
        }
    }

    #[test]
    fn batched_retained_decode_matches_rows_alone_on_cpu() {
        let largest = retained_decode_rows_match_alone(&Device::Cpu, DType::F32, 1e-4);
        eprintln!("CPU F32 batched vs alone: largest logit difference {largest:e}");
    }

    /// The batched decoder step on Metal in F16 (Whisper's Metal dtype):
    /// the same tokens as each row alone, logits within F16 rounding.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_f16_batched_retained_decode_matches_rows_alone() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "metal_f16_batched_retained_decode_matches_rows_alone",
        ) else {
            return;
        };
        let largest = retained_decode_rows_match_alone(&device, DType::F16, 2e-2);
        eprintln!("Metal F16 batched vs alone: largest logit difference {largest:e}");
    }

    /// The tiny model in F16 on the GPU: finite throughout, and within F16
    /// rounding of the CPU F32 reference with the same top-1 logit.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_f16_whisper_is_finite_and_tracks_cpu_f32() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "metal_f16_whisper_is_finite_and_tracks_cpu_f32",
        ) else {
            return;
        };
        let f16 = probe_at(DType::F16, &device);
        for (name, values) in &f16 {
            assert!(values.iter().all(|value| value.is_finite()), "{name}");
        }
        assert_f16_tracks_f32(&f16, &probe_at(DType::F32, &Device::Cpu));
    }

    /// The decoder's step graphs price their memory on CUDA loads with
    /// their switch on, and never resolve off CUDA or with a switch off.
    #[test]
    fn decoder_step_graphs_price_and_resolve_on_cuda_only() {
        let _env = crate::env_test_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(whisper_decode_graph_device_bytes(BackendKind::Cpu), 0);
        assert_eq!(whisper_decode_graph_device_bytes(BackendKind::Metal), 0);
        let cpu = DecoderStepGraphs::resolve(&Device::Cpu);
        assert!(cpu.on().is_none());
        if decode_graphs_requested() {
            assert_eq!(
                whisper_decode_graph_device_bytes(BackendKind::Cuda),
                192 << 20
            );
            assert!(cpu.diagnostics()["off"].to_string().contains("CUDA only"));
        }
        let previous = std::env::var_os(WHISPER_DECODE_GRAPHS_ENV);
        std::env::set_var(WHISPER_DECODE_GRAPHS_ENV, "0");
        let bytes = whisper_decode_graph_device_bytes(BackendKind::Cuda);
        let off = DecoderStepGraphs::resolve(&Device::Cpu).diagnostics();
        std::env::remove_var(WHISPER_DECODE_GRAPHS_ENV);
        if let Some(previous) = previous {
            std::env::set_var(WHISPER_DECODE_GRAPHS_ENV, previous);
        }
        assert_eq!(bytes, 0);
        assert!(off["off"].to_string().contains(WHISPER_DECODE_GRAPHS_ENV));
    }

    #[test]
    fn rows_pad_to_their_graph_width() {
        let rows = Tensor::new(&[[1f32, 2.], [3., 4.]], &Device::Cpu).unwrap();
        let padded = pad_rows(&rows, 3).unwrap();
        assert_eq!(
            padded.to_vec2::<f32>().unwrap(),
            [[1., 2.], [3., 4.], [0., 0.]]
        );
        assert_eq!(pad_rows(&rows, 2).unwrap().dims(), [2, 2]);
    }

    /// Where a 30 s encoder window spends its time on Metal: each op of one
    /// Large v3 Turbo encoder layer at its real shape, synchronized, in the
    /// model dtype. Run it by hand when tuning the encoder:
    /// `cargo test -p izwi-core --lib --features metal -- --ignored --nocapture metal_encoder_layer_op_timings`
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "a timing probe, not an assertion"]
    fn metal_encoder_layer_op_timings() {
        use super::{
            AttentionProjections, Linear, MultiHeadAttention, DENSE_ATTENTION_QUERY_BLOCK,
        };
        use candle_nn::Module;
        use std::time::Instant;
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_encoder_layer_op_timings")
        else {
            return;
        };
        let dtype = DType::F16;
        let (frames, width, heads) = (1500usize, 1280usize, 20usize);
        let head_dim = width / heads;
        let rand = |shape: &[usize]| {
            Tensor::randn(0f32, 0.2, shape, &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let lin =
            |inp: usize, out: usize| Linear::from_weights(rand(&[out, inp]), Some(rand(&[out])));
        let x = rand(&[1, frames, width]);
        let wide = rand(&[1, frames, width * 4]);
        let fc1 = lin(width, width * 4);
        let fc2 = lin(width * 4, width);
        let qkv = lin(width, width * 3);
        let out = lin(width, width);
        let ln = candle_nn::LayerNorm::new(rand(&[width]), rand(&[width]), 1e-5);
        let q = rand(&[1, heads, frames, head_dim]);
        let k = rand(&[1, heads, frames, head_dim]);
        let v = rand(&[1, heads, frames, head_dim]);
        let kt = k.transpose(2, 3).unwrap().contiguous().unwrap();
        let q_block = q
            .narrow(2, 0, DENSE_ATTENTION_QUERY_BLOCK)
            .unwrap()
            .contiguous()
            .unwrap();
        let scores = q_block.matmul(&kt).unwrap();
        let scores_f32 = scores.to_dtype(DType::F32).unwrap();
        let weights = candle_nn::ops::softmax_last_dim(&scores_f32)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let attention = MultiHeadAttention {
            projections: AttentionProjections::SelfQkv(qkv.clone()),
            out: out.clone(),
            n_head: heads,
            span: tracing::span!(tracing::Level::TRACE, "probe"),
            softmax_span: tracing::span!(tracing::Level::TRACE, "probe"),
            matmul_span: tracing::span!(tracing::Level::TRACE, "probe"),
        };
        device.synchronize().unwrap();

        let mut total = 0.0f64;
        let mut time = |name: &str, per_layer: f64, op: &dyn Fn() -> Tensor| {
            for _ in 0..2 {
                drop(op());
            }
            device.synchronize().unwrap();
            let runs = 8;
            let started = Instant::now();
            for _ in 0..runs {
                drop(op());
            }
            device.synchronize().unwrap();
            let ms = started.elapsed().as_secs_f64() * 1e3 / runs as f64;
            total += ms * per_layer;
            println!(
                "{name:<46} {ms:8.3} ms  x{per_layer:<3} = {:8.2} ms per layer",
                ms * per_layer
            );
        };
        time("layer norm [1500,1280]", 2.0, &|| ln.forward(&x).unwrap());
        time("qkv linear 1280 -> 3840", 1.0, &|| qkv.forward(&x).unwrap());
        time("q * scale (and k)", 2.0, &|| (&q * 0.35).unwrap());
        time("scores block: q[256] . k^T", 6.0, &|| {
            q_block.matmul(&kt).unwrap()
        });
        time("scores block to F32", 6.0, &|| {
            scores.to_dtype(DType::F32).unwrap()
        });
        time("softmax block (F32)", 6.0, &|| {
            candle_nn::ops::softmax_last_dim(&scores_f32).unwrap()
        });
        time("weights block to F16", 6.0, &|| {
            candle_nn::ops::softmax_last_dim(&scores_f32)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        });
        time("weights . v block (+ transpose, flatten)", 6.0, &|| {
            weights
                .matmul(&v)
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .flatten_from(2)
                .unwrap()
                .contiguous()
                .unwrap()
        });
        time(
            "whole dense attention (as the encoder runs it)",
            1.0,
            &|| attention.dense_attention(&q, &k, &v).unwrap(),
        );
        time("attention out linear 1280 -> 1280", 1.0, &|| {
            out.forward(&x).unwrap()
        });
        time("residual add", 2.0, &|| (&x + &x).unwrap());
        time("mlp fc1 1280 -> 5120", 1.0, &|| fc1.forward(&x).unwrap());
        time("exact GELU [1500,5120]", 1.0, &|| gelu(&wide).unwrap());
        time("mlp fc2 5120 -> 1280", 1.0, &|| fc2.forward(&wide).unwrap());
        println!("sum of the listed ops (attention parts counted twice): {total:.1} ms per layer");
    }

    /// Where a 30 s encoder window spends its time on CUDA: each op of one
    /// Large v3 Turbo encoder layer at its real shape, synchronized, in
    /// F16, at 1 and 8 rows a pass, beside the fused bias kernels that
    /// could replace Candle's bias adds. Build with the server's features
    /// so attention takes the fused path, and run it by hand:
    /// `cargo test -p izwi-core --release --lib --features cuda,cudnn,flash-attn -- --ignored --nocapture cuda_encoder_layer_op_timings`
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "a timing probe, not an assertion"]
    fn cuda_encoder_layer_op_timings() {
        use super::{AttentionProjections, Linear, MultiHeadAttention};
        use crate::kernels::cuda::bias_rows;
        use candle_nn::Module;
        use std::time::Instant;
        let device = Device::new_cuda(0).expect("a CUDA device");
        let dtype = DType::F16;
        let (frames, width, heads, layers) = (1500usize, 1280usize, 20usize, 32.0f64);
        let head_dim = width / heads;
        let rand = |shape: &[usize]| {
            Tensor::randn(0f32, 0.2, shape, &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let lin =
            |inp: usize, out: usize| Linear::from_weights(rand(&[out, inp]), Some(rand(&[out])));
        let fc1 = lin(width, width * 4);
        let fc2 = lin(width * 4, width);
        let qkv = lin(width, width * 3);
        let out = lin(width, width);
        let ln = candle_nn::LayerNorm::new(rand(&[width]), rand(&[width]), 1e-5);
        let attention = MultiHeadAttention {
            projections: AttentionProjections::SelfQkv(qkv.clone()),
            out: out.clone(),
            n_head: heads,
            span: tracing::span!(tracing::Level::TRACE, "probe"),
            softmax_span: tracing::span!(tracing::Level::TRACE, "probe"),
            matmul_span: tracing::span!(tracing::Level::TRACE, "probe"),
        };
        for rows in [1usize, 8] {
            let x = rand(&[rows, frames, width]);
            let wide = rand(&[rows, frames, width * 4]);
            let packed = rand(&[rows, frames, width * 3]);
            let q = rand(&[rows, heads, frames, head_dim]);
            let k = rand(&[rows, heads, frames, head_dim]);
            let v = rand(&[rows, heads, frames, head_dim]);
            let fc1_weight = fc1.inner.weight().t().unwrap().contiguous().unwrap();
            let fc2_weight = fc2.inner.weight().t().unwrap().contiguous().unwrap();
            let qkv_weight = qkv.inner.weight().t().unwrap().contiguous().unwrap();
            let flat = x.reshape((rows * frames, width)).unwrap();
            let flat_wide = wide.reshape((rows * frames, width * 4)).unwrap();
            device.synchronize().unwrap();
            println!("--- {rows} row(s) a pass; ms per pass, then per row over {layers} layers");
            let mut total = 0.0f64;
            let mut time = |name: &str, per_layer: f64, op: &dyn Fn() -> Tensor| {
                for _ in 0..3 {
                    drop(op());
                }
                device.synchronize().unwrap();
                let runs = 20;
                let started = Instant::now();
                for _ in 0..runs {
                    drop(op());
                }
                device.synchronize().unwrap();
                let ms = started.elapsed().as_secs_f64() * 1e3 / runs as f64;
                if per_layer > 0.0 {
                    total += ms * per_layer;
                }
                println!(
                    "{name:<52} {ms:8.3} ms  x{per_layer:<3} = {:7.2} ms a row over the encoder",
                    ms * per_layer.abs() * layers / rows as f64
                );
            };
            time("layer norm", 2.0, &|| ln.forward(&x).unwrap());
            time("qkv linear 1280 -> 3840 (product + bias)", 1.0, &|| {
                qkv.forward(&x).unwrap()
            });
            time("  product alone", -1.0, &|| {
                flat.matmul(&qkv_weight).unwrap()
            });
            time("  bias add alone (Candle broadcast)", -1.0, &|| {
                packed.broadcast_add(qkv.inner.bias().unwrap()).unwrap()
            });
            time("  product + fused bias kernel", -1.0, &|| {
                bias_rows::linear_forward(&qkv.inner, &x, false).unwrap()
            });
            time("k and v made contiguous (2 copies)", 1.0, &|| {
                let k = k.transpose(1, 2).unwrap().contiguous().unwrap();
                drop(k);
                v.transpose(1, 2).unwrap().contiguous().unwrap()
            });
            time("dense attention (as the encoder runs it)", 1.0, &|| {
                attention.dense_attention(&q, &k, &v).unwrap()
            });
            time("attention out linear 1280 -> 1280", 1.0, &|| {
                out.forward(&x).unwrap()
            });
            time("residual add", 2.0, &|| (&x + &x).unwrap());
            time("mlp fc1 1280 -> 5120 (product + bias)", 1.0, &|| {
                fc1.forward(&x).unwrap()
            });
            time("  product alone", -1.0, &|| {
                flat.matmul(&fc1_weight).unwrap()
            });
            time("exact GELU [.., 5120]", 1.0, &|| gelu(&wide).unwrap());
            time("  fc1 product + fused bias and GELU kernel", -1.0, &|| {
                bias_rows::linear_forward(&fc1.inner, &x, true).unwrap()
            });
            time("mlp fc2 5120 -> 1280 (product + bias)", 1.0, &|| {
                fc2.forward(&wide).unwrap()
            });
            time("  product alone", -1.0, &|| {
                flat_wide.matmul(&fc2_weight).unwrap()
            });
            println!(
                "sum of the ops the encoder runs: {total:.2} ms per layer per pass, {:.1} ms a row over the encoder",
                total * layers / rows as f64
            );
        }
    }

    /// The fused encoder gives the bits of the separate launches on the
    /// published checkpoint, and prints both paths' time a pass. Run by hand
    /// with the server's features and `IZWI_WHISPER_MODEL_DIR`.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device and a Whisper checkpoint"]
    fn cuda_fused_encoder_matches_the_separate_launches() {
        use std::time::Instant;
        let device = crate::kernels::cuda::cuda_test_device().expect("a CUDA device");
        let dir = std::env::var("IZWI_WHISPER_MODEL_DIR").expect("IZWI_WHISPER_MODEL_DIR");
        let dir = std::path::Path::new(&dir);
        let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let config: candle_transformers::models::whisper::Config =
            serde_json::from_str(&config).unwrap();
        let weights = [dir.join("model.safetensors")];
        // SAFETY: nothing writes the checkpoint while the test runs.
        let vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(&weights, DType::F16, &device)
        }
        .unwrap();
        let encoder = super::AudioEncoder::load(vb.pp("model.encoder"), &config).unwrap();
        assert!(encoder.fused, "the fused encoder is off");
        for rows in [1usize, 2, 3, 4, 5, 6, 7, 8] {
            let mel = Tensor::randn(0f32, 0.5, (rows, config.num_mel_bins, 3000), &device)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let run = |fused: bool| -> (Vec<f32>, f64) {
                let pass = || match fused {
                    true => encoder.forward(&mel).unwrap(),
                    false => encoder.forward_observed(&mel, &mut |_, _| Ok(())).unwrap(),
                };
                let values = pass()
                    .to_dtype(DType::F32)
                    .and_then(|out| out.flatten_all()?.to_vec1::<f32>())
                    .unwrap();
                let mut passes = Vec::new();
                for _ in 0..11 {
                    device.synchronize().unwrap();
                    let started = Instant::now();
                    let out = pass();
                    device.synchronize().unwrap();
                    passes.push(started.elapsed().as_secs_f64() * 1e3);
                    drop(out);
                }
                passes.sort_by(f64::total_cmp);
                (values, passes[5])
            };
            let (separate, separate_ms) = run(false);
            let (fused, fused_ms) = run(true);
            println!("{rows} row(s): {separate_ms:.2} ms separate, {fused_ms:.2} ms fused");
            let differ = separate
                .iter()
                .zip(&fused)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differ, 0, "{rows} rows");
        }
    }
}
