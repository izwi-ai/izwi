//! The encoder's blocks and stem on CUDA with the steps between their
//! products fused ([`conformer_step`]).
//!
//! The projections hold BF16 weights and write F32 products. Between two of
//! them [`super::Block::forward`] runs five to eight launches over the same
//! rows; here each product is handed on without its bias, and the launch
//! that needs it next adds it: the norm in front of the next module, the
//! SwiGLU, the GLU. The residual sum a norm computes is the stream, so a
//! block's output exists once the block after it has begun.
//!
//! The kernels' values are the separate launches', except that attention
//! runs in FlashAttention over BF16 heads (normed and rotated in F32) where
//! [`super::SelfAttention::forward`] scores in F32, and that the stem's
//! first convolution sums its nine taps in its own order.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::kernels::cuda::conformer_step::{self, Conv};
use crate::kernels::qk_norm_rope::qk_norm_rope_into;
use crate::kernels::residual_norm::rms_norm;
use crate::models::shared::attention::flash::try_fused_varlen_self_attention;

use super::super::linear::Dense;
use super::{
    Block, ConvModule, Encoder, EncoderOutput, FeedForward, PaddingMasks, RopeTables,
    SelfAttention, Subsampling,
};

/// What a module adds to the stream: a product and the bias still to add.
struct Delta<'a> {
    product: Tensor,
    bias: Option<&'a Tensor>,
}

/// `IZWI_COHERE_TRANSCRIBE2_FUSED_ENCODER`: `0` keeps the encoder's steps in
/// launches of their own and its attention scores in F32.
pub(crate) const COHERE_TRANSCRIBE2_FUSED_ENCODER_ENV: &str =
    "IZWI_COHERE_TRANSCRIBE2_FUSED_ENCODER";

pub(super) fn requested() -> bool {
    crate::env::flag_or(COHERE_TRANSCRIBE2_FUSED_ENCODER_ENV, true)
}

fn delta<'a>(dense: &'a Dense, rows: &Tensor) -> Result<Delta<'a>> {
    Ok(Delta {
        product: dense.bf16_product(rows)?,
        bias: dense.bias(),
    })
}

fn bias(dense: &Dense) -> Result<&Tensor> {
    dense.bias().ok_or_else(|| {
        Error::InferenceError("a Cohere Transcribe 2 projection holds no bias".into())
    })
}

/// The batch a pass encodes.
struct Pass<'a> {
    batch: usize,
    frames: usize,
    rope: &'a RopeTables,
    positions: &'a Tensor,
    masks: Option<&'a PaddingMasks>,
    /// Cumulative ends of the spans that attend among themselves: each
    /// recording's frames, then its padding.
    spans: Vec<u32>,
}

/// [`Pass::spans`] of recordings of `lengths` frames padded to `frames`.
fn attention_spans(lengths: &[usize], frames: usize) -> Vec<u32> {
    let mut spans = vec![0u32];
    for (row, length) in lengths.iter().enumerate() {
        let start = row * frames;
        spans.push((start + length) as u32);
        if *length < frames {
            spans.push((start + frames) as u32);
        }
    }
    spans
}

impl FeedForward {
    fn fused(&self, normed: &Tensor) -> Result<Delta<'_>> {
        let packed = self.gate_up.bf16_product(normed)?;
        let hidden = conformer_step::bias_swiglu(&packed, bias(&self.gate_up)?)?;
        delta(&self.down, &hidden)
    }
}

impl SelfAttention {
    fn fused(&self, normed: &Tensor, pass: &Pass) -> Result<Delta<'_>> {
        let rows = pass.batch * pass.frames;
        let (q, k, v) = qk_norm_rope_into(
            &self.qkv.bf16_product(normed)?,
            &self.q_gain,
            &self.k_gain,
            &pass.rope.cos,
            &pass.rope.sin,
            pass.positions,
            self.spec,
            DType::BF16,
        )?;
        // The helper takes `[1, heads, rows, d]` and turns it back into the
        // `[rows, heads, d]` these already are: no copy is made.
        let heads = |rows: &Tensor| rows.transpose(0, 1)?.unsqueeze(0);
        let mixed = match try_fused_varlen_self_attention(
            &heads(&q)?,
            &heads(&k)?,
            &heads(&v)?,
            &pass.spans,
            pass.frames,
            self.head_dim,
            false,
        )? {
            Some(mixed) => mixed.squeeze(0)?.transpose(0, 1)?.contiguous()?,
            None => self.scored(&q, &k, &v, pass)?,
        };
        let width = self.heads * self.head_dim;
        delta(&self.out, &mixed.reshape((rows, width))?)
    }

    /// Attention without FlashAttention (a build or a device without it):
    /// F32 scores of the BF16 heads `[rows, heads, d]`, in the same layout.
    fn scored(&self, q: &Tensor, k: &Tensor, v: &Tensor, pass: &Pass) -> Result<Tensor> {
        let shape = (pass.batch, pass.frames, self.heads, self.head_dim);
        let split = |rows: &Tensor| rows.to_dtype(DType::F32)?.reshape(shape);
        let q = split(q)?.transpose(1, 2)?.contiguous()?;
        let k = split(k)?.permute((0, 2, 3, 1))?.contiguous()?;
        let v = split(v)?.transpose(1, 2)?.contiguous()?;
        let mut scores = (q.matmul(&k)? * self.scale)?;
        if let Some(masks) = pass.masks {
            scores = scores.broadcast_add(&masks.keys)?;
        }
        Ok(candle_nn::ops::softmax_last_dim(&scores)?
            .matmul(&v)?
            .transpose(1, 2)?
            .to_dtype(DType::BF16)?
            .contiguous()?)
    }
}

impl ConvModule {
    fn fused(&self, normed: &Tensor, pass: &Pass) -> Result<Delta<'_>> {
        let activated = conformer_step::glu_conv(
            &self.pointwise1.bf16_product(normed)?,
            bias(&self.pointwise1)?,
            pass.masks.map(|masks| &masks.frames),
            pass.frames,
            Conv {
                weight: &self.depthwise_weight,
                bias: &self.depthwise_bias,
            },
            self.padding,
        )?;
        delta(&self.pointwise2, &activated)
    }
}

impl Block {
    fn module(&self, step: usize, normed: &Tensor, pass: &Pass) -> Result<Delta<'_>> {
        match step {
            0 => self.feed_forward1.fused(normed),
            1 => self.attention.fused(normed, pass),
            2 => self.conv.fused(normed, pass),
            _ => self.feed_forward2.fused(normed),
        }
    }
}

impl Encoder {
    /// The blocks and the final norm over `stream` `[batch * frames, width]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_fused(
        &self,
        mut stream: Tensor,
        lengths: Vec<usize>,
        frames: usize,
        rope: &RopeTables,
        positions: &Tensor,
        masks: Option<&PaddingMasks>,
        taps: &[usize],
    ) -> Result<EncoderOutput> {
        let batch = lengths.len();
        let pass = Pass {
            batch,
            frames,
            rope,
            positions,
            masks,
            spans: attention_spans(&lengths, frames),
        };
        let shape = (batch, frames, self.width);
        let mut tapped = vec![None; taps.len()];
        let mut tap = |block: usize, stream: &Tensor| -> Result<()> {
            for (slot, tap) in tapped.iter_mut().zip(taps) {
                if *tap == block {
                    *slot = Some(stream.reshape(shape)?);
                }
            }
            Ok(())
        };
        let mut pending: Option<Delta> = None;
        for (index, block) in self.blocks.iter().enumerate() {
            for (step, gain) in block.gains.iter().enumerate() {
                let normed = match pending.take() {
                    Some(Delta { product, bias }) => {
                        let (sum, normed) =
                            conformer_step::add_norm(&stream, &product, bias, gain, self.eps)?;
                        stream = sum;
                        normed
                    }
                    None => conformer_step::norm(&stream, gain, self.eps)?,
                };
                if step == 0 && index > 0 {
                    tap(index - 1, &stream)?;
                }
                pending = Some(block.module(step, &normed, &pass)?);
            }
        }
        if let Some(Delta { product, bias }) = pending {
            let delta = match bias {
                Some(bias) => product.broadcast_add(bias)?,
                None => product,
            };
            stream = (stream + delta)?;
        }
        tap(self.blocks.len() - 1, &stream)?;
        let hidden = rms_norm(&stream, &self.final_gain, self.eps, DType::F32)?.reshape(shape)?;
        Ok(EncoderOutput {
            hidden,
            frames: lengths,
            taps: tapped
                .into_iter()
                .map(|tap| tap.expect("every requested tap is a block"))
                .collect(),
        })
    }
}

impl Subsampling {
    /// [`Self::forward`] with the convolutions and activations fused.
    pub(super) fn forward_fused(
        &self,
        features: &Tensor,
        lengths: &[usize],
    ) -> Result<(Tensor, Vec<usize>)> {
        let device = features.device();
        let (batch, mel_frames, mel_bins) = features.dims3()?;
        let halve = |lengths: &[usize]| -> Vec<usize> {
            lengths.iter().map(|n| conformer_step::halved(*n)).collect()
        };
        let upload = |lengths: &[usize], device: &Device| {
            Tensor::from_iter(lengths.iter().map(|length| *length as u32), device)
        };
        let [(weight1, bias1, pointwise1), (weight2, bias2, pointwise2)] = self.stages.as_slice()
        else {
            return Err(Error::InferenceError(
                "the Cohere Transcribe 2 stem has two depthwise stages".into(),
            ));
        };
        let lengths = halve(lengths);
        let rows = conformer_step::stem(
            features,
            &upload(&lengths, device)?,
            Conv {
                weight: &self.conv0_weight,
                bias: &self.conv0_bias.flatten_all()?,
            },
            Conv {
                weight: weight1,
                bias: bias1,
            },
        )?;
        let halved = conformer_step::halved;
        let (time, bins) = (halved(halved(mel_frames)), halved(halved(mel_bins)));
        let lengths = halve(&lengths);
        let product = pointwise1.bf16_product(&rows)?;
        let rows = conformer_step::stage(
            &product,
            &upload(&lengths, device)?,
            bias(pointwise1)?,
            Conv {
                weight: weight2,
                bias: bias2,
            },
            (batch, time, bins),
        )?;
        let (time, bins) = (halved(time), halved(bins));
        let lengths = halve(&lengths);
        let product = pointwise2.bf16_product(&rows)?;
        let rows = conformer_step::flatten(
            &product,
            &upload(&lengths, device)?,
            bias(pointwise2)?,
            (batch, time, bins),
        )?;
        let hidden = self.out.bf16_product(&rows)?;
        let hidden = hidden.broadcast_add(bias(&self.out)?)?;
        let width = self.out.out_features();
        Ok((hidden.reshape((batch, time, width))?, lengths))
    }
}

#[cfg(test)]
mod tests {
    use super::attention_spans;

    #[test]
    fn a_recording_attends_apart_from_its_padding() {
        assert_eq!(attention_spans(&[5], 5), [0, 5]);
        assert_eq!(attention_spans(&[3, 5, 1], 5), [0, 3, 5, 10, 11, 15]);
    }
}
