//! The audio encoder's blocks on CUDA with the steps between their products
//! fused.
//!
//! [`super::ResidualAttentionBlock::forward_encoder`] runs a bias, a residual
//! add and a LayerNorm as launches of their own after each attention and MLP
//! output, and copies q, k and v out of the packed projection. Here the
//! output is handed on without its bias and [`add_layer_norm`] does the three
//! in one launch, and FlashAttention reads the packed projection in place.
//! The values are the separate launches' bit for bit
//! (`cuda_fused_encoder_matches_the_separate_launches`). The sum a norm
//! computes is the stream, so a block's output exists once the next block has
//! begun; the load-time probe, which observes each block, runs the separate
//! launches.

use candle_core::{Device, Tensor};
use candle_nn::{LayerNorm, Module};

use crate::error::{Error, Result};
use crate::kernels::cuda::add_layer_norm::{self, add_layer_norm};
use crate::kernels::cuda::bias_rows;

use super::{AttentionProjections, AudioEncoder, Linear, MultiHeadAttention};

/// `IZWI_WHISPER_FUSED_ENCODER`: `0` keeps the encoder's launches separate.
pub(crate) const WHISPER_FUSED_ENCODER_ENV: &str = "IZWI_WHISPER_FUSED_ENCODER";

/// The epsilon [`super::layer_norm`] loads every norm with.
const NORM_EPS: f32 = 1e-5;

/// Rows one pass encodes. On an L40S a row costs 14 ms in a pass of two to
/// six, and 17 ms in a pass of eight, whose activations no longer fit the
/// 96 MB cache.
const MAX_PASS_ROWS: usize = 4;

/// Whether the encoder on `device` runs fused, decided at load.
pub(super) fn serves(device: &Device) -> bool {
    device.is_cuda()
        && crate::env::flag_or(WHISPER_FUSED_ENCODER_ENV, true)
        && add_layer_norm::prepare(device)
}

/// What a sublayer adds to the stream: a product and the bias still to add.
struct Delta<'a> {
    product: Tensor,
    bias: Option<&'a Tensor>,
}

impl<'a> Delta<'a> {
    fn of(linear: &'a Linear, x: &Tensor) -> Result<Self> {
        Ok(Self {
            product: bias_rows::product(&linear.inner, x)?,
            bias: linear.inner.bias(),
        })
    }

    /// Adds this to `stream` and returns the sum under `norm`.
    fn add(self, stream: &mut Tensor, norm: &LayerNorm) -> Result<Tensor> {
        let bias = norm
            .bias()
            .ok_or_else(|| Error::InferenceError("a Whisper LayerNorm has no bias".into()))?;
        let (sum, normed) = add_layer_norm(
            stream,
            &self.product,
            self.bias,
            norm.weight(),
            bias,
            NORM_EPS,
        )?;
        *stream = sum;
        Ok(normed)
    }
}

impl MultiHeadAttention {
    fn fused(&self, normed: &Tensor) -> Result<Delta<'_>> {
        let AttentionProjections::SelfQkv(qkv) = &self.projections else {
            return Err(Error::InferenceError(
                "Whisper cross-attention projections were used for self attention".into(),
            ));
        };
        let (batch, frames, width) = normed.dims3()?;
        let head_dim = width / self.n_head;
        let packed = qkv
            .forward(normed)?
            .reshape((batch, frames, 3, self.n_head, head_dim))?;
        // Views of the packed rows: no copy.
        let heads = |part: usize| packed.narrow(2, part, 1)?.squeeze(2)?.transpose(1, 2);
        let mixed = self.dense_attention(&heads(0)?, &heads(1)?, &heads(2)?)?;
        Delta::of(&self.out, &mixed)
    }
}

impl AudioEncoder {
    /// The encoder over `mels` `[rows, bins, frames]`, in even passes of at
    /// most [`MAX_PASS_ROWS`] rows.
    pub(super) fn fused_passes(&self, mels: &Tensor) -> Result<Tensor> {
        let passes = mels
            .chunk(mels.dim(0)?.div_ceil(MAX_PASS_ROWS), 0)?
            .iter()
            .map(|rows| self.fused_blocks(self.stem(rows)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&passes, 0)?)
    }

    /// The blocks and the final norm over `stream` `[batch, frames, width]`.
    fn fused_blocks(&self, mut stream: Tensor) -> Result<Tensor> {
        let mut pending: Option<Delta> = None;
        for block in &self.blocks {
            let normed = match pending.take() {
                Some(delta) => delta.add(&mut stream, &block.attn_ln)?,
                None => block.attn_ln.forward(&stream)?,
            };
            let normed = block.attn.fused(&normed)?.add(&mut stream, &block.mlp_ln)?;
            let hidden = block.mlp_linear1.forward_gelu(&normed)?;
            pending = Some(Delta::of(&block.mlp_linear2, &hidden)?);
        }
        match pending {
            Some(delta) => delta.add(&mut stream, &self.ln_post),
            None => Ok(self.ln_post.forward(&stream)?),
        }
    }
}
