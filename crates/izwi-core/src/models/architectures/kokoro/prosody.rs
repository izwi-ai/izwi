use std::collections::BTreeMap;
#[cfg(feature = "metal")]
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "metal")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "metal")]
use candle_core::{backend::BackendStorage, MetalStorage};
use candle_core::{
    CpuStorage, CustomOp3, DType, IndexOp, Layout, Result as CandleResult, Shape, Tensor,
};
#[cfg(feature = "metal")]
use candle_metal_kernels::metal::{ComputePipeline, Device as MetalDevice};
use candle_nn::{
    ops, Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, Linear, Module, VarBuilder,
};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::kernels::conv1d_direct::DirectConv1d;
use crate::kernels::conv_tiling::conv1d_bounded;
use crate::kernels::depthwise_conv;
#[cfg(feature = "metal")]
use crate::kernels::metal_conv1d::MetalConv1d;
#[cfg(feature = "metal")]
use crate::kernels::metal_encoder::IzwiMetalCommandEncoderExt;

use super::config::KokoroConfig;

#[cfg(feature = "metal")]
const KOKORO_PROSODY_METAL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint KOKORO_ADAIN_THREADS = 256;

kernel void kokoro_adain1d_snake_f32(
    device const float* input [[buffer(0)]],
    device const float* affine [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& time [[buffer(6)]],
    constant uint& alpha_by_channel [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    const uint row = gid / KOKORO_ADAIN_THREADS;
    if (row >= rows || tid >= KOKORO_ADAIN_THREADS) {
        return;
    }

    const uint channel = row % channels;
    const uint batch = row / channels;
    const uint base = row * time;

    threadgroup float sums[KOKORO_ADAIN_THREADS];
    threadgroup float sum_sqs[KOKORO_ADAIN_THREADS];

    // Two passes, mean then squared deviations: the one-pass
    // E[x^2] - E[x]^2 cancels badly in F32 when |mean| >> std. The variance
    // is biased (divide by n), as InstanceNorm1d computes it.
    float sum = 0.0f;
    for (uint t = tid; t < time; t += KOKORO_ADAIN_THREADS) {
        sum += input[base + t];
    }
    sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = KOKORO_ADAIN_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = sums[0] / float(time);

    float sum_sq = 0.0f;
    for (uint t = tid; t < time; t += KOKORO_ADAIN_THREADS) {
        const float d = input[base + t] - mean;
        sum_sq += d * d;
    }
    sum_sqs[tid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = KOKORO_ADAIN_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sum_sqs[tid] += sum_sqs[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float var = sum_sqs[0] / float(time);
    const float inv_std = rsqrt(var + eps);
    const uint affine_base = batch * channels * 2;
    const float scale = affine[affine_base + channel] + 1.0f;
    const float bias = affine[affine_base + channels + channel];
    const float a = alpha_by_channel != 0 ? alpha[channel] : alpha[0];

    for (uint t = tid; t < time; t += KOKORO_ADAIN_THREADS) {
        const float y = (input[base + t] - mean) * inv_std * scale + bias;
        const float s = sin(y * a);
        output[base + t] = y + (s * s) / a;
    }
}
"#;

/// The valid lengths of the rows of a padded batch at one time rate.
///
/// A batch whose rows all fill it carries no mask (`RowMask::new` returns
/// `None`) and runs exactly as before. With a mask, every operator that
/// mixes time steps keeps a row equal to its solo run: instance-norm
/// statistics are taken over the row's valid steps only, and a row's
/// padding is zeroed before each convolution, so the convolution reads the
/// same zeros past the row's end as it does when the row runs alone.
#[derive(Debug, Clone)]
pub(crate) struct RowMask {
    lengths: Vec<usize>,
    time: usize,
    /// `[B, 1, T]`: one over a row's valid steps, zero over its padding.
    mask: Tensor,
    /// `[B, 1, 1]`: one over each row's length.
    inv_len: Tensor,
}

impl RowMask {
    /// The mask of rows of `lengths` in a batch of `time` steps, or `None`
    /// when every row is `time` long.
    pub(crate) fn new(
        lengths: &[usize],
        time: usize,
        device: &candle_core::Device,
    ) -> Result<Option<Self>> {
        if lengths.iter().all(|&length| length == time) {
            return Ok(None);
        }
        Self::build(lengths.to_vec(), time, device).map(Some)
    }

    fn build(lengths: Vec<usize>, time: usize, device: &candle_core::Device) -> Result<Self> {
        if lengths.iter().any(|&length| length == 0 || length > time) {
            return Err(Error::InferenceError(format!(
                "Kokoro batch row lengths {lengths:?} do not fit {time} steps"
            )));
        }
        let mut data = vec![0.0f32; lengths.len() * time];
        for (row, &length) in lengths.iter().enumerate() {
            data[row * time..row * time + length].fill(1.0);
        }
        let inv_len = lengths
            .iter()
            .map(|&length| 1.0 / length as f32)
            .collect::<Vec<_>>();
        Ok(Self {
            mask: Tensor::from_vec(data, (lengths.len(), 1, time), device)?,
            inv_len: Tensor::from_vec(inv_len, (lengths.len(), 1, 1), device)?,
            lengths,
            time,
        })
    }

    pub(crate) fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// `x` (`[B, C, T]`) with each row's padding zeroed.
    pub(crate) fn apply(&self, x: &Tensor) -> Result<Tensor> {
        x.broadcast_mul(&self.mask).map_err(Error::from)
    }

    /// The same rows after every step became `factor` steps, plus `extra`.
    pub(crate) fn rescaled(&self, factor: usize, extra: usize) -> Result<Self> {
        Self::build(
            self.lengths
                .iter()
                .map(|&length| length * factor + extra)
                .collect(),
            self.time * factor + extra,
            self.mask.device(),
        )
    }
}

/// `x` with its rows' padding zeroed, when the batch is padded.
pub(crate) fn masked(x: Tensor, mask: Option<&RowMask>) -> Result<Tensor> {
    match mask {
        Some(mask) => mask.apply(&x),
        None => Ok(x),
    }
}

#[derive(Debug, Clone)]
pub struct KokoroProsodyDebugOutput {
    pub duration_frames: Vec<u32>,
    pub expanded_frames: usize,
    pub f0_shape: Vec<usize>,
    pub n_shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct KokoroProsodyOutput {
    pub duration_frames: Vec<u32>,
    pub expanded_frames: usize,
    pub f0: Tensor,
    pub n: Tensor,
}

#[derive(Debug, Clone)]
pub(crate) struct KokoroProsodyBatchOutput {
    pub duration_frames: Vec<Vec<u32>>,
    pub expanded_frames: Vec<usize>,
    /// Padded to the largest expanded-frame count in this batch.
    pub f0: Tensor,
    /// Padded to the largest expanded-frame count in this batch.
    pub n: Tensor,
}

#[derive(Debug)]
pub struct KokoroProsodyPredictor {
    duration_encoder: DurationEncoder,
    duration_lstm: BiLstm1,
    duration_proj: Linear,
    shared_lstm: BiLstm1,
    f0_blocks: Vec<AdainResBlk1d>,
    n_blocks: Vec<AdainResBlk1d>,
    f0_proj: Conv1d,
    n_proj: Conv1d,
    hidden_dim: usize,
    style_dim: usize,
    max_dur: usize,
}

impl KokoroProsodyPredictor {
    pub fn load(cfg: &KokoroConfig, vb: VarBuilder) -> Result<Self> {
        let root = vb.pp("module");
        let hidden_dim = cfg.hidden_dim;
        let style_dim = cfg.style_dim;
        let duration_encoder =
            DurationEncoder::load(style_dim, hidden_dim, cfg.n_layer, root.pp("text_encoder"))?;
        let duration_lstm = BiLstm1::load(hidden_dim + style_dim, hidden_dim / 2, root.pp("lstm"))?;
        let duration_proj = candle_nn::linear(
            hidden_dim,
            cfg.max_dur,
            root.pp("duration_proj.linear_layer"),
        )
        .map_err(Error::from)?;
        let shared_lstm = BiLstm1::load(hidden_dim + style_dim, hidden_dim / 2, root.pp("shared"))?;

        let f0_blocks = vec![
            AdainResBlk1d::load(hidden_dim, hidden_dim, style_dim, false, root.pp("F0.0"))?,
            AdainResBlk1d::load(hidden_dim, hidden_dim / 2, style_dim, true, root.pp("F0.1"))?,
            AdainResBlk1d::load(
                hidden_dim / 2,
                hidden_dim / 2,
                style_dim,
                false,
                root.pp("F0.2"),
            )?,
        ];

        let n_blocks = vec![
            AdainResBlk1d::load(hidden_dim, hidden_dim, style_dim, false, root.pp("N.0"))?,
            AdainResBlk1d::load(hidden_dim, hidden_dim / 2, style_dim, true, root.pp("N.1"))?,
            AdainResBlk1d::load(
                hidden_dim / 2,
                hidden_dim / 2,
                style_dim,
                false,
                root.pp("N.2"),
            )?,
        ];

        let f0_proj = load_plain_conv1d(root.pp("F0_proj"), Conv1dConfig::default())?;
        let n_proj = load_plain_conv1d(root.pp("N_proj"), Conv1dConfig::default())?;

        Ok(Self {
            duration_encoder,
            duration_lstm,
            duration_proj,
            shared_lstm,
            f0_blocks,
            n_blocks,
            f0_proj,
            n_proj,
            hidden_dim,
            style_dim,
            max_dur: cfg.max_dur,
        })
    }

    pub(crate) fn forward(
        &self,
        d_en: &Tensor,      // [B, hidden_dim, T]
        ref_style: &Tensor, // [B, 256]
        speed: f32,
    ) -> Result<KokoroProsodyOutput> {
        let batch = self.forward_batch(d_en, ref_style, &[speed], None)?;
        let duration_frames = batch.duration_frames.into_iter().next().ok_or_else(|| {
            Error::InferenceError("Kokoro prosody returned an empty scalar batch".to_string())
        })?;
        let expanded_frames = batch.expanded_frames[0];
        Ok(KokoroProsodyOutput {
            duration_frames,
            expanded_frames,
            f0: batch.f0,
            n: batch.n,
        })
    }

    /// Durations, F0 and noise curves of a batch. With `token_lengths` the
    /// batch is padded: row `i` holds `token_lengths[i]` tokens, and every
    /// row runs through the F0/N network together, masked to its own frame
    /// count. Without it all rows fill the batch and rows of equal frame
    /// counts run together.
    pub(crate) fn forward_batch(
        &self,
        d_en: &Tensor,      // [B, hidden_dim, T]
        ref_style: &Tensor, // [B, 256]
        speeds: &[f32],
        token_lengths: Option<&[usize]>,
    ) -> Result<KokoroProsodyBatchOutput> {
        let (b, c, t) = d_en.dims3().map_err(Error::from)?;
        if token_lengths.is_some_and(|lengths| lengths.len() != b) {
            return Err(Error::InvalidInput(format!(
                "Kokoro prosody batch has {b} rows but {} token lengths",
                token_lengths.map_or(0, <[usize]>::len)
            )));
        }
        if b == 0 || speeds.len() != b {
            return Err(Error::InvalidInput(format!(
                "Kokoro prosody batch has {b} rows but {} speeds",
                speeds.len()
            )));
        }
        if c != self.hidden_dim {
            return Err(Error::InferenceError(format!(
                "Kokoro prosody debug expected d_en channels {}, got {}",
                self.hidden_dim, c
            )));
        }
        let (b_style, style_total) = ref_style.dims2().map_err(Error::from)?;
        if b_style != b || style_total < self.style_dim * 2 {
            return Err(Error::InferenceError(format!(
                "Kokoro ref_style must be [{b}, >= {}], got {:?}",
                self.style_dim * 2,
                ref_style.shape().dims()
            )));
        }

        let style = predictor_style(ref_style, self.style_dim)?;

        let t_dur = std::time::Instant::now();
        let d = self.duration_encoder.forward(d_en, &style, token_lengths)?; // [B, T, hidden+style]
        super::log_kokoro_profile("predecoder.duration_encoder", t_dur.elapsed());
        let t_lstm = std::time::Instant::now();
        let x = self.duration_lstm.forward_lengths(&d, token_lengths)?; // [B, T, hidden]
        super::log_kokoro_profile("predecoder.duration_lstm", t_lstm.elapsed());
        let duration_logits = self.duration_proj.forward(&x).map_err(Error::from)?; // [B,T,max_dur]
        let duration = ops::sigmoid(&duration_logits).map_err(Error::from)?;
        let duration = duration.sum_keepdim(2).map_err(Error::from)?; // [B,T,1]
        if speeds
            .iter()
            .any(|speed| !speed.is_finite() || *speed <= 0.0)
        {
            return Err(Error::InvalidInput(
                "Kokoro speeds must be finite and greater than zero".to_string(),
            ));
        }
        let speed = Tensor::from_vec(speeds.to_vec(), (b, 1), d_en.device())?;
        let duration = duration
            .squeeze(2)
            .map_err(Error::from)?
            .broadcast_div(&speed)
            .map_err(Error::from)?;
        let duration_vec = duration.to_vec2::<f32>().map_err(Error::from)?;
        let mut duration_frames = Vec::with_capacity(b);
        let mut expanded_frames = Vec::with_capacity(b);
        for (row, (mut dur_row, speed)) in duration_vec.into_iter().zip(speeds).enumerate() {
            // A padded row's durations cover its own tokens only.
            let tokens = token_lengths.map_or(t, |lengths| lengths[row]);
            dur_row.truncate(tokens);
            let max_frames_per_token = ((self.max_dur as f64) / f64::from(*speed)).ceil() as usize;
            let max_expanded_frames = tokens
                .checked_mul(max_frames_per_token)
                .ok_or_else(|| {
                    Error::Overloaded("Kokoro duration-frame contract overflowed".to_string())
                })?
                .min(super::KOKORO_MAX_EXPANDED_FRAMES_PER_CHUNK);
            let (pred_dur, frames) = bounded_duration_frames(dur_row, max_expanded_frames)?;
            duration_frames.push(pred_dur);
            expanded_frames.push(frames);
        }
        let d_t = d.transpose(1, 2).map_err(Error::from)?; // [B, hidden+style, T]
        if token_lengths.is_some() {
            // One padded pass: the alignment gives a padded token no frame,
            // so `en` is zero past each row's frames, and the F0/N network
            // masks every row to its own frame count.
            let t_f0n = std::time::Instant::now();
            let pred_aln = build_alignment_matrix_padded(&duration_frames, t, d.device())?;
            let frames = pred_aln.dim(2).map_err(Error::from)?;
            let en = d_t
                .contiguous()
                .and_then(|d_t| d_t.matmul(&pred_aln))
                .map_err(Error::from)?;
            let mask = RowMask::new(&expanded_frames, frames, d.device())?;
            let (f0, n) = self.f0n_train(&en, &style, mask.as_ref())?;
            super::log_kokoro_profile("predecoder.f0n_total", t_f0n.elapsed());
            return Ok(KokoroProsodyBatchOutput {
                duration_frames,
                expanded_frames,
                f0,
                n,
            });
        }
        let mut f0_rows = vec![None; b];
        let mut n_rows = vec![None; b];
        let mut duration_buckets = BTreeMap::<usize, Vec<usize>>::new();
        for (row, &frames) in expanded_frames.iter().enumerate() {
            duration_buckets.entry(frames).or_default().push(row);
        }
        // The shared bidirectional F0/N LSTM must not see padded duration
        // frames: padding would alter the backward recurrence of valid frames.
        // Bucket after the one native duration pass and pad only completed
        // outputs for transport to the duration-aware decoder scheduler.
        for rows in duration_buckets.into_values() {
            let durations = rows
                .iter()
                .map(|&row| duration_frames[row].clone())
                .collect::<Vec<_>>();
            let pred_aln = build_alignment_matrix_batch(&durations, d.device())?;
            let d_rows = select_batch_rows(&d_t, &rows)?;
            let style_rows = select_batch_rows(&style, &rows)?;
            let t_f0n = std::time::Instant::now();
            let en = d_rows.matmul(&pred_aln).map_err(Error::from)?;
            super::log_kokoro_profile("predecoder.alignment_expand", t_f0n.elapsed());
            let (f0, n) = self.f0n_train(&en, &style_rows, None)?;
            super::log_kokoro_profile("predecoder.f0n_total", t_f0n.elapsed());
            for (bucket_row, &original_row) in rows.iter().enumerate() {
                f0_rows[original_row] = Some(f0.narrow(0, bucket_row, 1).map_err(Error::from)?);
                n_rows[original_row] = Some(n.narrow(0, bucket_row, 1).map_err(Error::from)?);
            }
        }
        let f0_rows = f0_rows
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::InferenceError("Kokoro omitted an F0 batch row".to_string()))?;
        let n_rows = n_rows
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::InferenceError("Kokoro omitted a noise batch row".to_string()))?;
        let f0 = pad_rows_to_longest(&f0_rows)?;
        let n = pad_rows_to_longest(&n_rows)?;

        Ok(KokoroProsodyBatchOutput {
            duration_frames,
            expanded_frames,
            f0,
            n,
        })
    }

    pub fn forward_debug(
        &self,
        d_en: &Tensor,      // [B, hidden_dim, T]
        ref_style: &Tensor, // [B, 256]
        speed: f32,
    ) -> Result<KokoroProsodyDebugOutput> {
        let out = self.forward(d_en, ref_style, speed)?;
        Ok(KokoroProsodyDebugOutput {
            duration_frames: out.duration_frames,
            expanded_frames: out.expanded_frames,
            f0_shape: out.f0.shape().dims().to_vec(),
            n_shape: out.n.shape().dims().to_vec(),
        })
    }

    /// F0 and noise curves at twice the frame rate. With a mask (rows of
    /// different frame counts) each row's curves are zero past its frames.
    fn f0n_train(
        &self,
        x: &Tensor,
        style: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<(Tensor, Tensor)> {
        let x_bt = x.transpose(1, 2).map_err(Error::from)?; // [B,T,C]
        let t_shared = std::time::Instant::now();
        let shared = self
            .shared_lstm
            .forward_lengths(&x_bt, mask.map(RowMask::lengths))?; // [B,T,hidden]
        super::log_kokoro_profile("predecoder.f0n_shared_lstm", t_shared.elapsed());
        let curve = |blocks: &[AdainResBlk1d], proj: &Conv1d| -> Result<Tensor> {
            let mut y = shared.transpose(1, 2).map_err(Error::from)?; // [B,H,T]
            let mut y_mask = mask.cloned();
            for block in blocks {
                (y, y_mask) = block.forward_masked(&y, style, y_mask.as_ref())?;
            }
            // [B,1,2T] -> [B,2T]; the projection's bias fills the padding.
            let y = masked(proj.forward(&y).map_err(Error::from)?, y_mask.as_ref())?;
            y.squeeze(1).map_err(Error::from)
        };
        Ok((
            curve(&self.f0_blocks, &self.f0_proj)?,
            curve(&self.n_blocks, &self.n_proj)?,
        ))
    }
}

/// Rows of different lengths, zero-padded on the right to the longest and
/// stacked. F0 and N run at twice the frame rate, so a row's padding is its
/// own length's shortfall, never a frame count; the decoder trims each row
/// back to its own conditioning length.
fn pad_rows_to_longest(rows: &[Tensor]) -> Result<Tensor> {
    let longest = rows
        .iter()
        .map(|row| row.dim(1))
        .collect::<CandleResult<Vec<_>>>()?
        .into_iter()
        .max()
        .unwrap_or(0);
    let padded = rows
        .iter()
        .map(|row| row.pad_with_zeros(1, 0, longest - row.dim(1)?))
        .collect::<CandleResult<Vec<_>>>()?;
    Tensor::cat(&padded.iter().collect::<Vec<_>>(), 0).map_err(Error::from)
}

/// `rows` of a batch, contiguous: they feed a matmul, and a lone row of a
/// transposed batch (which `cat` hands back as the same strided view) is a
/// layout no CUDA or Metal matmul takes.
fn select_batch_rows(tensor: &Tensor, rows: &[usize]) -> Result<Tensor> {
    let selected = rows
        .iter()
        .map(|&row| tensor.narrow(0, row, 1).map_err(Error::from))
        .collect::<Result<Vec<_>>>()?;
    Tensor::cat(&selected.iter().collect::<Vec<_>>(), 0)
        .and_then(|rows| rows.contiguous())
        .map_err(Error::from)
}

pub(super) fn bounded_duration_frames(
    duration_values: Vec<f32>,
    max_expanded_frames: usize,
) -> Result<(Vec<u32>, usize)> {
    let mut durations = Vec::with_capacity(duration_values.len());
    let mut expanded_frames = 0usize;
    for value in duration_values {
        if !value.is_finite() {
            return Err(Error::InferenceError(
                "Kokoro duration predictor produced a non-finite value".to_string(),
            ));
        }
        // `torch.round(duration).clamp(min=1)`: halves round to even.
        let duration = value.round_ties_even().max(1.0) as u32;
        expanded_frames = expanded_frames
            .checked_add(duration as usize)
            .ok_or_else(|| {
                Error::Overloaded("Kokoro duration-frame count overflowed".to_string())
            })?;
        if expanded_frames > max_expanded_frames {
            return Err(Error::InferenceError(format!(
                "Kokoro duration predictor exceeded its hard frame contract: {expanded_frames} > {max_expanded_frames}"
            )));
        }
        durations.push(duration);
    }
    Ok((durations, expanded_frames))
}

#[derive(Debug)]
struct DurationEncoder {
    blocks: Vec<DurationBlock>,
    style_dim: usize,
    hidden_dim: usize,
}

#[derive(Debug)]
enum DurationBlock {
    Lstm(BiLstm1),
    Ada(AdaLayerNorm),
}

impl DurationEncoder {
    fn load(style_dim: usize, hidden_dim: usize, nlayers: usize, vb: VarBuilder) -> Result<Self> {
        let mut blocks = Vec::with_capacity(nlayers * 2);
        for i in 0..nlayers {
            blocks.push(DurationBlock::Lstm(BiLstm1::load(
                hidden_dim + style_dim,
                hidden_dim / 2,
                vb.pp(format!("lstms.{}", i * 2)),
            )?));
            blocks.push(DurationBlock::Ada(AdaLayerNorm::load(
                style_dim,
                hidden_dim,
                vb.pp(format!("lstms.{}", i * 2 + 1)),
            )?));
        }
        Ok(Self {
            blocks,
            style_dim,
            hidden_dim,
        })
    }

    fn forward(&self, x: &Tensor, style: &Tensor, lengths: Option<&[usize]>) -> Result<Tensor> {
        let (b, c, t) = x.dims3().map_err(Error::from)?;
        if c != self.hidden_dim {
            return Err(Error::InferenceError(format!(
                "DurationEncoder expected hidden_dim {}, got {}",
                self.hidden_dim, c
            )));
        }
        let style_bt = style
            .unsqueeze(1)
            .map_err(Error::from)?
            .broadcast_as((b, t, self.style_dim))
            .map_err(Error::from)?;
        let style_ch = style_bt.transpose(1, 2).map_err(Error::from)?; // [B,S,T]

        let mut cur = x.transpose(1, 2).map_err(Error::from)?; // [B,T,H]
        cur = Tensor::cat(&[cur, style_bt.clone()], 2).map_err(Error::from)?; // [B,T,H+S]
        let mut cur = cur.transpose(1, 2).map_err(Error::from)?; // [B,H+S,T]

        for block in &self.blocks {
            match block {
                DurationBlock::Lstm(lstm) => {
                    let bt = cur.transpose(1, 2).map_err(Error::from)?;
                    let out = lstm.forward_lengths(&bt, lengths)?; // [B,T,H]
                    cur = out.transpose(1, 2).map_err(Error::from)?; // [B,H,T]
                }
                DurationBlock::Ada(ada) => {
                    let bt = cur.transpose(1, 2).map_err(Error::from)?; // [B,T,H]
                    let out = ada.forward(&bt, style)?; // [B,T,H]
                    let out = out.transpose(1, 2).map_err(Error::from)?; // [B,H,T]
                    cur = Tensor::cat(&[out, style_ch.clone()], 1).map_err(Error::from)?;
                    // [B,H+S,T]
                }
            }
        }

        cur.transpose(1, 2).map_err(Error::from) // [B,T,H+S]
    }
}

#[derive(Debug)]
struct AdaLayerNorm {
    channels: usize,
    eps: f64,
    fc: Linear,
}

impl AdaLayerNorm {
    fn load(style_dim: usize, channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            channels,
            eps: 1e-5,
            fc: candle_nn::linear(style_dim, channels * 2, vb.pp("fc")).map_err(Error::from)?,
        })
    }

    fn forward(&self, x: &Tensor, style: &Tensor) -> Result<Tensor> {
        let (_b, _t, c) = x.dims3().map_err(Error::from)?;
        if c != self.channels {
            return Err(Error::InferenceError(format!(
                "AdaLayerNorm expected channels {}, got {}",
                self.channels, c
            )));
        }
        let (mean, var) = biased_mean_var_keepdim(x, 2)?;
        let denom = (var + self.eps)
            .map_err(Error::from)?
            .sqrt()
            .map_err(Error::from)?;
        let xhat = (x.broadcast_sub(&mean).map_err(Error::from)?)
            .broadcast_div(&denom)
            .map_err(Error::from)?;

        let h = self.fc.forward(style).map_err(Error::from)?; // [B,2C]
        let chunks = h.chunk(2, 1).map_err(Error::from)?;
        let gamma = chunks[0].unsqueeze(1).map_err(Error::from)?; // [B,1,C]
        let beta = chunks[1].unsqueeze(1).map_err(Error::from)?;
        let y = xhat
            .broadcast_mul(&(gamma + 1.0f64).map_err(Error::from)?)
            .map_err(Error::from)?
            .broadcast_add(&beta)
            .map_err(Error::from)?;
        Ok(y)
    }
}

#[derive(Debug)]
pub(crate) struct AdaIN1d {
    channels: usize,
    eps: f64,
    fc: Linear,
}

impl AdaIN1d {
    pub(crate) fn load(style_dim: usize, channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            channels,
            eps: 1e-5,
            fc: candle_nn::linear(style_dim, channels * 2, vb.pp("fc")).map_err(Error::from)?,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor, style: &Tensor) -> Result<Tensor> {
        self.forward_masked(x, style, None)
    }

    /// AdaIN over each row's valid steps; with a mask the output's padding
    /// is zero.
    pub(crate) fn forward_masked(
        &self,
        x: &Tensor,
        style: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<Tensor> {
        let (_b, c, _t) = x.dims3().map_err(Error::from)?;
        if c != self.channels {
            return Err(Error::InferenceError(format!(
                "AdaIN1d expected channels {}, got {}",
                self.channels, c
            )));
        }
        let h = self.fc.forward(style).map_err(Error::from)?;
        let chunks = h.chunk(2, 1).map_err(Error::from)?;
        let gamma = chunks[0].unsqueeze(2).map_err(Error::from)?;
        let beta = chunks[1].unsqueeze(2).map_err(Error::from)?;

        if let Some(out) = crate::kernels::adain1d::cuda_adain1d(
            x,
            &h,
            None,
            mask.map(RowMask::lengths),
            self.eps,
        )? {
            return Ok(out);
        }
        if let Some(mask) = mask {
            // Mean and biased variance over the valid steps of each row.
            let mean = mask
                .apply(x)?
                .sum_keepdim(2)
                .and_then(|sum| sum.broadcast_mul(&mask.inv_len))
                .map_err(Error::from)?;
            let centered = mask.apply(&x.broadcast_sub(&mean).map_err(Error::from)?)?;
            let var = centered
                .sqr()
                .and_then(|sq| sq.sum_keepdim(2))
                .and_then(|sum| sum.broadcast_mul(&mask.inv_len))
                .map_err(Error::from)?;
            let denom = (var + self.eps)
                .and_then(|v| v.sqrt())
                .map_err(Error::from)?;
            let y = centered
                .broadcast_div(&denom)
                .and_then(|xhat| xhat.broadcast_mul(&(gamma + 1.0f64)?))
                .and_then(|scaled| scaled.broadcast_add(&beta))
                .map_err(Error::from)?;
            return mask.apply(&y);
        }

        if x.device().is_cpu()
            && x.dtype() == DType::F32
            && gamma.dtype() == DType::F32
            && beta.dtype() == DType::F32
        {
            if let Ok(out) = x.apply_op3_no_bwd(&gamma, &beta, &AdaIN1dCpuOp { eps: self.eps }) {
                return Ok(out);
            }
        }

        let (mean, var) = biased_mean_var_keepdim(x, 2)?;
        let denom = (var + self.eps)
            .map_err(Error::from)?
            .sqrt()
            .map_err(Error::from)?;
        let xhat = (x.broadcast_sub(&mean).map_err(Error::from)?)
            .broadcast_div(&denom)
            .map_err(Error::from)?;
        xhat.broadcast_mul(&(gamma + 1.0f64).map_err(Error::from)?)
            .map_err(Error::from)?
            .broadcast_add(&beta)
            .map_err(Error::from)
    }

    pub(crate) fn forward_snake(
        &self,
        x: &Tensor,
        style: &Tensor,
        alpha: &Tensor,
    ) -> Result<Tensor> {
        self.forward_snake_masked(x, style, alpha, None)
    }

    /// AdaIN then Snake; with a mask the statistics cover each row's valid
    /// steps and the output's padding is zero (Snake maps zero to zero).
    pub(crate) fn forward_snake_masked(
        &self,
        x: &Tensor,
        style: &Tensor,
        alpha: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<Tensor> {
        if x.device().is_cuda() {
            let h = self.fc.forward(style).map_err(Error::from)?;
            if let Some(out) = crate::kernels::adain1d::cuda_adain1d(
                x,
                &h,
                Some(alpha),
                mask.map(RowMask::lengths),
                self.eps,
            )? {
                return Ok(out);
            }
        }
        if mask.is_some() {
            let normalized = self.forward_masked(x, style, mask)?;
            return snake1d_expr(&normalized, alpha);
        }
        let (_b, c, _t) = x.dims3().map_err(Error::from)?;
        if c != self.channels {
            return Err(Error::InferenceError(format!(
                "AdaIN1d expected channels {}, got {}",
                self.channels, c
            )));
        }
        let h = self.fc.forward(style).map_err(Error::from)?;
        #[cfg(feature = "metal")]
        if x.device().is_metal()
            && x.dtype() == DType::F32
            && h.dtype() == DType::F32
            && alpha.dtype() == DType::F32
        {
            if let Ok(out) = x.apply_op3_no_bwd(&h, alpha, &AdaIN1dSnakeMetalOp { eps: self.eps }) {
                return Ok(out);
            }
        }
        if x.device().is_cpu()
            && x.dtype() == DType::F32
            && h.dtype() == DType::F32
            && alpha.dtype() == DType::F32
        {
            if let Ok(out) = x.apply_op3_no_bwd(&h, alpha, &AdaIN1dSnakeCpuOp { eps: self.eps }) {
                return Ok(out);
            }
        }

        let normalized = self.forward(x, style)?;
        snake1d_expr(&normalized, alpha)
    }
}

#[derive(Debug, Clone, Copy)]
struct AdaIN1dCpuOp {
    eps: f64,
}

impl CustomOp3 for AdaIN1dCpuOp {
    fn name(&self) -> &'static str {
        "kokoro-adain1d-cpu"
    }

    fn cpu_fwd(
        &self,
        x_storage: &CpuStorage,
        x_layout: &Layout,
        gamma_storage: &CpuStorage,
        gamma_layout: &Layout,
        beta_storage: &CpuStorage,
        beta_layout: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        let x = match x_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-adain1d-cpu only supports F32 input"),
        };
        let gamma = match gamma_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-adain1d-cpu only supports F32 gamma"),
        };
        let beta = match beta_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-adain1d-cpu only supports F32 beta"),
        };
        let x = match x_layout.contiguous_offsets() {
            Some((start, end)) => &x[start..end],
            None => candle_core::bail!("kokoro-adain1d-cpu requires contiguous input"),
        };
        let gamma = match gamma_layout.contiguous_offsets() {
            Some((start, end)) => &gamma[start..end],
            None => candle_core::bail!("kokoro-adain1d-cpu requires contiguous gamma"),
        };
        let beta = match beta_layout.contiguous_offsets() {
            Some((start, end)) => &beta[start..end],
            None => candle_core::bail!("kokoro-adain1d-cpu requires contiguous beta"),
        };

        let dims = x_layout.shape().dims();
        if dims.len() != 3 {
            candle_core::bail!("kokoro-adain1d-cpu expects [B,C,T] input")
        }
        let batch = dims[0];
        let channels = dims[1];
        let time = dims[2];
        if time < 2 {
            candle_core::bail!("kokoro-adain1d-cpu requires time length >= 2")
        }
        validate_adain_affine_shape(gamma_layout.shape().dims(), batch, channels, "gamma")?;
        validate_adain_affine_shape(beta_layout.shape().dims(), batch, channels, "beta")?;
        if gamma.len() != batch * channels || beta.len() != batch * channels {
            candle_core::bail!(
                "kokoro-adain1d-cpu affine storage length mismatch: gamma={}, beta={}, expected={}",
                gamma.len(),
                beta.len(),
                batch * channels
            )
        }

        let mut out = vec![0.0f32; x.len()];
        out.par_chunks_mut(time)
            .enumerate()
            .for_each(|(row, out_row)| {
                let b = row / channels;
                let c = row % channels;
                let base = row * time;
                let values = &x[base..base + time];
                let (mean, var) = row_mean_biased_var(values);
                let inv_std = 1.0f32 / (var + self.eps as f32).sqrt();
                let affine_idx = b * channels + c;
                let scale = gamma[affine_idx] + 1.0;
                let bias = beta[affine_idx];
                for t in 0..time {
                    let v = values[t];
                    out_row[t] = (v - mean) * inv_std * scale + bias;
                }
            });
        Ok((CpuStorage::F32(out), x_layout.shape().clone()))
    }
}

/// Samples per block of the fused AdaIN+Snake sine pass (4 KB of angles).
const SNAKE_BLOCK: usize = 1024;

/// Mean and biased variance (divide by n) of one channel row, each summed in
/// eight lanes: the compiler vectorizes lane sums, and they round better
/// than one running `f32` sum over a hundred thousand samples.
fn row_mean_biased_var(values: &[f32]) -> (f32, f32) {
    fn lane_sum(values: &[f32], term: impl Fn(f32) -> f32) -> f32 {
        let mut acc = [0.0f32; 8];
        let chunks = values.chunks_exact(8);
        let tail = chunks.remainder();
        for chunk in chunks {
            for lane in 0..8 {
                acc[lane] += term(chunk[lane]);
            }
        }
        acc.iter().sum::<f32>() + tail.iter().map(|v| term(*v)).sum::<f32>()
    }
    let n = values.len() as f32;
    let mean = lane_sum(values, |v| v) / n;
    let var = lane_sum(values, |v| (v - mean) * (v - mean)) / n;
    (mean, var)
}

/// `values[i] = sin(values[i])`: Accelerate's vector sine where it is
/// linked, the scalar sine elsewhere.
pub(super) fn sin_in_place(values: &mut [f32]) {
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    {
        #[link(name = "Accelerate", kind = "framework")]
        extern "C" {
            fn vvsinf(y: *mut f32, x: *const f32, n: *const i32);
        }
        let n = values.len() as i32;
        // SAFETY: vvsinf reads and writes `n` floats; in-place is allowed.
        unsafe { vvsinf(values.as_mut_ptr(), values.as_ptr(), &n) };
    }
    #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
    {
        for value in values {
            *value = value.sin();
        }
    }
}

/// Mean and biased variance (divide by n) over `dim`, kept: what PyTorch's
/// `F.layer_norm` and `InstanceNorm1d` normalize with. Candle's
/// `var_keepdim` divides by n - 1.
pub(super) fn biased_mean_var_keepdim(x: &Tensor, dim: usize) -> Result<(Tensor, Tensor)> {
    let mean = x.mean_keepdim(dim)?;
    let var = x.broadcast_sub(&mean)?.sqr()?.mean_keepdim(dim)?;
    Ok((mean, var))
}

fn validate_adain_affine_shape(
    dims: &[usize],
    batch: usize,
    channels: usize,
    name: &str,
) -> CandleResult<()> {
    match dims {
        [b, c, 1] if *b == batch && *c == channels => Ok(()),
        [b, c] if *b == batch && *c == channels => Ok(()),
        _ => candle_core::bail!(
            "kokoro-adain1d-cpu {name} shape {:?} cannot broadcast to [{batch},{channels},T]",
            dims
        ),
    }
}

#[derive(Debug, Clone, Copy)]
struct AdaIN1dSnakeCpuOp {
    eps: f64,
}

#[cfg(feature = "metal")]
#[derive(Debug, Clone, Copy)]
struct AdaIN1dSnakeMetalOp {
    eps: f64,
}

#[cfg(feature = "metal")]
impl CustomOp3 for AdaIN1dSnakeMetalOp {
    fn name(&self) -> &'static str {
        "kokoro-adain1d-snake-metal"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        candle_core::bail!("kokoro-adain1d-snake-metal requires Metal tensors")
    }

    fn metal_fwd(
        &self,
        x_storage: &MetalStorage,
        x_layout: &Layout,
        h_storage: &MetalStorage,
        h_layout: &Layout,
        alpha_storage: &MetalStorage,
        alpha_layout: &Layout,
    ) -> CandleResult<(MetalStorage, Shape)> {
        if x_storage.dtype() != DType::F32
            || h_storage.dtype() != DType::F32
            || alpha_storage.dtype() != DType::F32
        {
            candle_core::bail!("kokoro-adain1d-snake-metal only supports F32 tensors")
        }
        if !x_layout.is_contiguous() || !h_layout.is_contiguous() || !alpha_layout.is_contiguous() {
            candle_core::bail!("kokoro-adain1d-snake-metal requires contiguous tensors")
        }

        let dims = x_layout.shape().dims();
        if dims.len() != 3 {
            candle_core::bail!("kokoro-adain1d-snake-metal expects [B,C,T] input")
        }
        let batch = dims[0];
        let channels = dims[1];
        let time = dims[2];
        if time < 2 {
            candle_core::bail!("kokoro-adain1d-snake-metal requires time length >= 2")
        }
        match h_layout.shape().dims() {
            [b, two_c] if *b == batch && *two_c == channels * 2 => {}
            other => candle_core::bail!(
                "kokoro-adain1d-snake-metal affine shape {:?} cannot broadcast to [{batch},{channels},T]",
                other
            ),
        }
        let alpha_by_channel = validate_snake_alpha_shape(alpha_layout.shape().dims(), channels)?;
        let alpha_len = alpha_layout.shape().elem_count();
        if alpha_by_channel && alpha_len != channels {
            candle_core::bail!(
                "kokoro-adain1d-snake-metal alpha storage length {}, expected {}",
                alpha_len,
                channels
            )
        }
        if !alpha_by_channel && alpha_len != 1 {
            candle_core::bail!("kokoro-adain1d-snake-metal scalar alpha has invalid storage length")
        }

        let rows = batch.saturating_mul(channels);
        let elem_count = rows.saturating_mul(time);
        if rows > u32::MAX as usize || channels > u32::MAX as usize || time > u32::MAX as usize {
            candle_core::bail!("kokoro-adain1d-snake-metal tensor is too large")
        }

        let device = x_storage.device().clone();
        let output = device.new_buffer(elem_count, DType::F32, "kokoro-adain1d-snake")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("kokoro-adain1d-snake");
        let pipeline = adain1d_snake_pipeline(device.metal_device())?;
        encoder.set_compute_pipeline_state(&pipeline);

        encoder.set_input_buffer(
            0,
            Some(x_storage.buffer()),
            x_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder.set_input_buffer(
            1,
            Some(h_storage.buffer()),
            h_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder.set_input_buffer(
            2,
            Some(alpha_storage.buffer()),
            alpha_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder.set_output_buffer(3, Some(&output), 0);
        encoder.set_bytes(4, &(rows as u32));
        encoder.set_bytes(5, &(channels as u32));
        encoder.set_bytes(6, &(time as u32));
        encoder.set_bytes(7, &(u32::from(alpha_by_channel)));
        encoder.set_bytes(8, &(self.eps as f32));

        encoder.dispatch_threads(
            objc2_metal::MTLSize {
                width: rows * 256,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );

        drop(encoder);

        Ok((
            MetalStorage::new(output, device, elem_count, DType::F32),
            x_layout.shape().clone(),
        ))
    }
}

#[cfg(feature = "metal")]
fn adain1d_snake_pipeline(device: &MetalDevice) -> CandleResult<ComputePipeline> {
    static PIPELINES: OnceLock<Mutex<HashMap<u64, ComputePipeline>>> = OnceLock::new();
    let registry_id = device.registry_id();
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));

    if let Some(pipeline) = pipelines
        .lock()
        .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        .get(&registry_id)
        .cloned()
    {
        return Ok(pipeline);
    }

    let library = device
        .new_library_with_source(KOKORO_PROSODY_METAL_SOURCE, None)
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function("kokoro_adain1d_snake_f32", None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;

    pipelines
        .lock()
        .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        .insert(registry_id, pipeline.clone());

    Ok(pipeline)
}

impl CustomOp3 for AdaIN1dSnakeCpuOp {
    fn name(&self) -> &'static str {
        "kokoro-adain1d-snake-cpu"
    }

    fn cpu_fwd(
        &self,
        x_storage: &CpuStorage,
        x_layout: &Layout,
        h_storage: &CpuStorage,
        h_layout: &Layout,
        alpha_storage: &CpuStorage,
        alpha_layout: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        let x = match x_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-adain1d-snake-cpu only supports F32 input"),
        };
        let h = match h_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-adain1d-snake-cpu only supports F32 affine"),
        };
        let alpha = match alpha_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-adain1d-snake-cpu only supports F32 alpha"),
        };
        let x = match x_layout.contiguous_offsets() {
            Some((start, end)) => &x[start..end],
            None => candle_core::bail!("kokoro-adain1d-snake-cpu requires contiguous input"),
        };
        let h = match h_layout.contiguous_offsets() {
            Some((start, end)) => &h[start..end],
            None => candle_core::bail!("kokoro-adain1d-snake-cpu requires contiguous affine"),
        };
        let alpha = match alpha_layout.contiguous_offsets() {
            Some((start, end)) => &alpha[start..end],
            None => candle_core::bail!("kokoro-adain1d-snake-cpu requires contiguous alpha"),
        };

        let dims = x_layout.shape().dims();
        if dims.len() != 3 {
            candle_core::bail!("kokoro-adain1d-snake-cpu expects [B,C,T] input")
        }
        let batch = dims[0];
        let channels = dims[1];
        let time = dims[2];
        if time < 2 {
            candle_core::bail!("kokoro-adain1d-snake-cpu requires time length >= 2")
        }
        match h_layout.shape().dims() {
            [b, two_c] if *b == batch && *two_c == channels * 2 => {}
            other => candle_core::bail!(
                "kokoro-adain1d-snake-cpu affine shape {:?} cannot broadcast to [{batch},{channels},T]",
                other
            ),
        }
        let alpha_by_channel = validate_snake_alpha_shape(alpha_layout.shape().dims(), channels)?;
        if alpha_by_channel && alpha.len() != channels {
            candle_core::bail!(
                "kokoro-adain1d-snake-cpu alpha storage length {}, expected {}",
                alpha.len(),
                channels
            )
        }
        if !alpha_by_channel && alpha.len() != 1 {
            candle_core::bail!("kokoro-adain1d-snake-cpu scalar alpha has invalid storage length")
        }

        let mut out = vec![0.0f32; x.len()];
        out.par_chunks_mut(time)
            .enumerate()
            .for_each(|(row, out_row)| {
                let b = row / channels;
                let c = row % channels;
                let base = row * time;
                let values = &x[base..base + time];
                let (mean, var) = row_mean_biased_var(values);
                let inv_std = 1.0f32 / (var + self.eps as f32).sqrt();
                let h_base = b * channels * 2;
                let scale = h[h_base + c] + 1.0;
                let bias = h[h_base + channels + c];
                let alpha = if alpha_by_channel { alpha[c] } else { alpha[0] };
                // y = normalized affine; out = y + sin²(αy)/α, the sines a
                // block at a time through the vector library.
                let gain = inv_std * scale;
                let offset = bias - mean * gain;
                let inv_alpha = 1.0 / alpha;
                let mut angles = [0.0f32; SNAKE_BLOCK];
                for (out_block, in_block) in out_row
                    .chunks_mut(SNAKE_BLOCK)
                    .zip(values.chunks(SNAKE_BLOCK))
                {
                    let angles = &mut angles[..in_block.len()];
                    for ((y, angle), v) in out_block.iter_mut().zip(angles.iter_mut()).zip(in_block)
                    {
                        *y = *v * gain + offset;
                        *angle = *y * alpha;
                    }
                    sin_in_place(angles);
                    for (y, s) in out_block.iter_mut().zip(angles.iter()) {
                        *y += s * s * inv_alpha;
                    }
                }
            });
        Ok((CpuStorage::F32(out), x_layout.shape().clone()))
    }
}

fn validate_snake_alpha_shape(dims: &[usize], channels: usize) -> CandleResult<bool> {
    match dims {
        [1] => Ok(false),
        [c] if *c == channels => Ok(true),
        [1, c, 1] if *c == channels => Ok(true),
        [c, 1] if *c == channels => Ok(true),
        _ => candle_core::bail!(
            "kokoro-adain1d-snake-cpu alpha shape {:?} cannot broadcast to channel count {}",
            dims,
            channels
        ),
    }
}

fn snake1d_expr(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let ax = x.broadcast_mul(alpha).map_err(Error::from)?;
    let sin_sq = ax.sin().map_err(Error::from)?.sqr().map_err(Error::from)?;
    let scaled = sin_sq.broadcast_div(alpha).map_err(Error::from)?;
    x.broadcast_add(&scaled).map_err(Error::from)
}

#[derive(Debug)]
pub(crate) struct AdainResBlk1d {
    norm1: AdaIN1d,
    norm2: AdaIN1d,
    conv1: KokoroConv1d,
    conv2: KokoroConv1d,
    conv1x1: Option<Conv1d>,
    pool: Option<ConvTranspose1d>,
    upsample: bool,
    learned_sc: bool,
}

impl AdainResBlk1d {
    pub(crate) fn load(
        dim_in: usize,
        dim_out: usize,
        style_dim: usize,
        upsample: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let learned_sc = dim_in != dim_out;
        let conv1 = load_weight_norm_conv1d_no_bias(
            vb.pp("conv1"),
            Conv1dConfig {
                padding: 1,
                stride: 1,
                dilation: 1,
                groups: 1,
                cudnn_fwd_algo: None,
            },
        )?;
        let conv2 = load_weight_norm_conv1d(
            vb.pp("conv2"),
            Conv1dConfig {
                padding: 1,
                stride: 1,
                dilation: 1,
                groups: 1,
                cudnn_fwd_algo: None,
            },
        )?;
        let (conv1, conv2) = (KokoroConv1d::new(conv1)?, KokoroConv1d::new(conv2)?);
        let conv1x1 = if learned_sc {
            Some(load_weight_norm_conv1d(
                vb.pp("conv1x1"),
                Conv1dConfig::default(),
            )?)
        } else {
            None
        };
        let pool = if upsample {
            Some(load_weight_norm_conv_transpose1d(
                vb.pp("pool"),
                ConvTranspose1dConfig {
                    padding: 1,
                    output_padding: 1,
                    stride: 2,
                    dilation: 1,
                    groups: dim_in,
                },
            )?)
        } else {
            None
        };

        Ok(Self {
            norm1: AdaIN1d::load(style_dim, dim_in, vb.pp("norm1"))?,
            norm2: AdaIN1d::load(style_dim, dim_out, vb.pp("norm2"))?,
            conv1,
            conv2,
            conv1x1,
            pool,
            upsample,
            learned_sc,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor, style: &Tensor) -> Result<Tensor> {
        self.forward_masked(x, style, None).map(|(y, _)| y)
    }

    /// The block over a padded batch: the output and its row mask (at twice
    /// the input's rate when the block upsamples). The input's padding may
    /// hold anything; the output's is zero.
    pub(crate) fn forward_masked(
        &self,
        x: &Tensor,
        style: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<(Tensor, Option<RowMask>)> {
        let out_mask = match mask {
            Some(mask) if self.upsample => Some(mask.rescaled(2, 0)?),
            Some(mask) => Some(mask.clone()),
            None => None,
        };
        let shortcut = self.shortcut(x)?;
        let residual = self.residual(x, style, mask, out_mask.as_ref())?;
        let y = ((shortcut + residual).map_err(Error::from)? * (1.0f64 / 2.0f64.sqrt()))
            .map_err(Error::from)?;
        Ok((masked(y, out_mask.as_ref())?, out_mask))
    }

    fn shortcut(&self, x: &Tensor) -> Result<Tensor> {
        let mut y = if self.upsample {
            upsample_nearest_2x_1d(x)?
        } else {
            x.clone()
        };
        if self.learned_sc {
            y = self
                .conv1x1
                .as_ref()
                .expect("conv1x1 present when learned_sc")
                .forward(&y)
                .map_err(Error::from)?;
        }
        Ok(y)
    }

    fn residual(
        &self,
        x: &Tensor,
        style: &Tensor,
        mask: Option<&RowMask>,
        out_mask: Option<&RowMask>,
    ) -> Result<Tensor> {
        let mut y = self.norm1.forward_masked(x, style, mask)?;
        y = ops::leaky_relu(&y, 0.2).map_err(Error::from)?;
        if let Some(pool) = &self.pool {
            // The pool's bias fills the padding again: zero it for conv1.
            y = masked(depthwise_pool_forward(pool, &y)?, out_mask)?;
        }
        y = self.conv1.forward(&y).map_err(Error::from)?;
        y = self.norm2.forward_masked(&y, style, out_mask)?;
        y = ops::leaky_relu(&y, 0.2).map_err(Error::from)?;
        self.conv2.forward(&y).map_err(Error::from)
    }
}

/// Runs the AdaIN block's depthwise 2x upsampler (`groups == channels`)
/// through the shared phase-decomposed kernel instead of Candle's grouped
/// `conv_transpose1d`, which issues one transposed conv per channel (up to
/// 1090 in the decoder) plus a concatenation.
fn depthwise_pool_forward(pool: &ConvTranspose1d, x: &Tensor) -> Result<Tensor> {
    let cfg = pool.config();
    let channels = x.dim(1).map_err(Error::from)?;
    if !depthwise_conv::is_depthwise_conv_transpose1d(
        pool.weight(),
        channels,
        cfg.groups,
        cfg.dilation,
    ) {
        return pool.forward(x).map_err(Error::from);
    }
    depthwise_conv::depthwise_conv_transpose1d(
        x,
        pool.weight(),
        pool.bias(),
        cfg.stride,
        cfg.padding,
        cfg.output_padding,
    )
    .map_err(Error::from)
}

static KOKORO_FUSED_LSTM_STEPS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static THREAD_FUSED_LSTM_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Process-wide count of fused bidirectional LSTM recurrent steps. Each step
/// advances both directions by one frame, so a `T`-frame sequence costs `T`
/// steps (Candle's per-direction `LSTM::seq` took `2T`).
pub fn kokoro_fused_lstm_steps() -> u64 {
    KOKORO_FUSED_LSTM_STEPS.load(Ordering::Relaxed)
}

#[cfg(test)]
fn thread_fused_lstm_steps() -> u64 {
    THREAD_FUSED_LSTM_STEPS.with(|steps| steps.get())
}

fn record_fused_lstm_step() {
    KOKORO_FUSED_LSTM_STEPS.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_FUSED_LSTM_STEPS.with(|steps| steps.set(steps.get() + 1));
}

/// Single-layer bidirectional LSTM (PyTorch `nn.LSTM(bidirectional=True,
/// batch_first=True)`, gate order i, f, g, o).
///
/// The input projection `x·W_ihᵀ + b_ih + b_hh` of both directions is one
/// matmul over the whole sequence, and the recurrence advances both
/// directions together: one batched `[2, B, H]·[2, H, 4H]` matmul and a
/// handful of element-wise gate ops per frame, with the backward direction
/// reading a time-reversed copy of its projections.
#[derive(Debug)]
pub(crate) struct BiLstm1 {
    /// `[C, 8H]`: forward then backward `W_ihᵀ`.
    w_ih_t: Tensor,
    /// `[8H]`: forward then backward `b_ih + b_hh`.
    bias: Tensor,
    /// `[2, H, 4H]`: forward and backward `W_hhᵀ`.
    w_hh_t: Tensor,
    /// Forward and backward `W_hh`, `[4H, H]` row-major, for the host
    /// recurrence.
    w_hh_host: [Vec<f32>; 2],
    hidden_dim: usize,
}

impl BiLstm1 {
    /// Joins both directions on the host and uploads each joined weight at
    /// its exact size: joined on the device, they came from Candle's pool
    /// rounded up to a power of two, and the per-direction uploads stayed
    /// held until the next synchronization (the predictor's LSTMs held
    /// 90 MiB beyond their 62 MiB of weights).
    pub(crate) fn load(input_dim: usize, hidden_dim: usize, vb: VarBuilder) -> Result<Self> {
        let gates = 4 * hidden_dim;
        let host = vb.clone().set_device(candle_core::Device::Cpu);
        let mut w_ih_t = Vec::with_capacity(2);
        let mut w_hh_t = Vec::with_capacity(2);
        let mut w_hh_host = Vec::with_capacity(2);
        let mut bias = Vec::with_capacity(2);
        for suffix in ["", "_reverse"] {
            let w_ih = host
                .get((gates, input_dim), &format!("weight_ih_l0{suffix}"))
                .map_err(Error::from)?;
            let w_hh = host
                .get((gates, hidden_dim), &format!("weight_hh_l0{suffix}"))
                .map_err(Error::from)?;
            let b_ih = host
                .get(gates, &format!("bias_ih_l0{suffix}"))
                .map_err(Error::from)?;
            let b_hh = host
                .get(gates, &format!("bias_hh_l0{suffix}"))
                .map_err(Error::from)?;
            w_hh_host.push(
                w_hh.flatten_all()
                    .and_then(|w| w.to_vec1::<f32>())
                    .map_err(Error::from)?,
            );
            w_ih_t.push(w_ih.t().map_err(Error::from)?);
            w_hh_t.push(w_hh.t().map_err(Error::from)?);
            bias.push((b_ih + b_hh).map_err(Error::from)?);
        }
        let device = vb.device();
        Ok(Self {
            w_ih_t: Tensor::cat(&w_ih_t, 1)
                .and_then(|w| w.contiguous())
                .and_then(|w| w.to_device(device))
                .map_err(Error::from)?,
            bias: Tensor::cat(&bias, 0)
                .and_then(|b| b.to_device(device))
                .map_err(Error::from)?,
            w_hh_t: Tensor::stack(&w_hh_t, 0)
                .and_then(|w| w.contiguous())
                .and_then(|w| w.to_device(device))
                .map_err(Error::from)?,
            w_hh_host: w_hh_host.try_into().map_err(|_| {
                Error::ModelLoadError("Kokoro BiLSTM expects two directions".to_string())
            })?,
            hidden_dim,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_lengths(x, None)
    }

    /// The LSTM over a padded batch: row `i` runs over its first
    /// `lengths[i]` steps in both directions (the backward pass starts at
    /// its own last step), and its output past them is zero.
    pub(crate) fn forward_lengths(&self, x: &Tensor, lengths: Option<&[usize]>) -> Result<Tensor> {
        if lengths.is_some() || (kokoro_host_lstm_enabled() && x.dtype() == DType::F32) {
            return self.forward_host(x, lengths).map_err(Error::from);
        }
        self.forward_inner(x).map_err(Error::from)
    }

    /// The input projection on the device (one matmul), the recurrence on
    /// the host. The hidden state is a few hundred floats, so a recurrent
    /// step is a small matrix-vector product: as tensor ops it is about ten
    /// allocations (CPU) or kernel launches (Metal, CUDA) per frame, which
    /// cost far more than the arithmetic. Rows and directions are
    /// independent and run on the rayon pool.
    fn forward_host(&self, x: &Tensor, lengths: Option<&[usize]>) -> CandleResult<Tensor> {
        let (b, t, c) = x.dims3()?;
        if let Some(lengths) = lengths {
            if lengths.len() != b || lengths.iter().any(|&length| length == 0 || length > t) {
                candle_core::bail!("Kokoro LSTM row lengths {lengths:?} do not fit [{b}, {t}]")
            }
        }
        let h = self.hidden_dim;
        let gates = 4 * h;
        // [B, T, 2, 4H] input projections for both directions in one matmul.
        let projected = x
            .contiguous()?
            .reshape((b * t, c))?
            .matmul(&self.w_ih_t)?
            .broadcast_add(&self.bias)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut out = vec![0.0f32; b * t * 2 * h];
        let out_ptr = HostLstmOut(out.as_mut_ptr());
        (0..b * 2).into_par_iter().for_each(|job| {
            let (row, dir) = (job / 2, job % 2);
            let w_hh = &self.w_hh_host[dir];
            let mut hidden = vec![0.0f32; h];
            let mut cell = vec![0.0f32; h];
            let mut g = vec![0.0f32; gates];
            let steps = lengths.map_or(t, |lengths| lengths[row]);
            for step in 0..steps {
                let frame = if dir == 0 { step } else { steps - 1 - step };
                let base = ((row * t + frame) * 2 + dir) * gates;
                g.copy_from_slice(&projected[base..base + gates]);
                if step > 0 {
                    matvec_accumulate(w_hh, &hidden, &mut g);
                }
                for k in 0..h {
                    let input_gate = sigmoid_f32(g[k]);
                    let forget_gate = sigmoid_f32(g[h + k]);
                    let cell_gate = g[2 * h + k].tanh();
                    let output_gate = sigmoid_f32(g[3 * h + k]);
                    cell[k] = forget_gate * cell[k] + input_gate * cell_gate;
                    hidden[k] = output_gate * cell[k].tanh();
                }
                // SAFETY: `[row, frame, dir·H .. (dir+1)·H]` of the output
                // belongs to this (row, direction) job alone.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        hidden.as_ptr(),
                        out_ptr.get().add((row * t + frame) * 2 * h + dir * h),
                        h,
                    );
                }
            }
        });
        for _ in 0..t {
            record_fused_lstm_step();
        }
        Tensor::from_vec(out, (b, t, 2 * h), x.device())?.to_dtype(x.dtype())
    }

    fn forward_inner(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (b, t, c) = x.dims3()?;
        let h = self.hidden_dim;
        let gates = 4 * h;
        // [B·T, 8H] input projections for both directions in one matmul.
        let projected = x
            .contiguous()?
            .reshape((b * t, c))?
            .matmul(&self.w_ih_t)?
            .broadcast_add(&self.bias)?
            .reshape((b, t, 2, gates))?;
        let rev_idx: Vec<u32> = (0..t as u32).rev().collect();
        let rev_idx = Tensor::new(&rev_idx[..], x.device())?;
        let fwd = projected.i((.., .., 0))?;
        let bwd = projected
            .i((.., .., 1))?
            .contiguous()?
            .index_select(&rev_idx, 1)?;
        // [T, 2, B, 4H]: frame `s` holds forward time `s` and backward time
        // `T - 1 - s`.
        let projected = Tensor::stack(&[fwd, bwd], 0)?
            .permute((2, 0, 1, 3))?
            .contiguous()?;

        let mut hidden = Tensor::zeros((2, b, h), x.dtype(), x.device())?;
        let mut cell = hidden.clone();
        let mut outputs = Vec::with_capacity(t);
        for step in 0..t {
            let mut g = projected.get(step)?;
            if step > 0 {
                g = (g + hidden.matmul(&self.w_hh_t)?)?;
            }
            let sig = ops::sigmoid(&g)?;
            let input_gate = sig.narrow(2, 0, h)?;
            let forget_gate = sig.narrow(2, h, h)?;
            let output_gate = sig.narrow(2, 3 * h, h)?;
            let cell_gate = g.narrow(2, 2 * h, h)?.tanh()?;
            cell = ((forget_gate * &cell)? + (input_gate * cell_gate)?)?;
            hidden = (output_gate * cell.tanh()?)?;
            outputs.push(hidden.clone());
            record_fused_lstm_step();
        }
        // [T, 2, B, H] -> forward [B, T, H] and time-restored backward.
        let outputs = Tensor::stack(&outputs, 0)?;
        let fwd = outputs.i((.., 0))?.transpose(0, 1)?;
        let bwd = outputs
            .i((.., 1))?
            .contiguous()?
            .index_select(&rev_idx, 0)?
            .transpose(0, 1)?;
        // Concatenating the transposed views lays `[B, T, 2H]` out as
        // `[2H, T, B]`; a CUDA matmul cannot take that once B exceeds one.
        Tensor::cat(&[fwd, bwd], 2)?.contiguous()
    }
}

fn kokoro_host_lstm_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_HOST_LSTM", true));
    ENABLED.get()
}

#[derive(Clone, Copy)]
struct HostLstmOut(*mut f32);
// SAFETY: only used to write disjoint (row, direction) ranges.
unsafe impl Send for HostLstmOut {}
unsafe impl Sync for HostLstmOut {}
impl HostLstmOut {
    fn get(self) -> *mut f32 {
        self.0
    }
}

fn sigmoid_f32(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `g += W · h` for row-major `W [g.len(), h.len()]`.
fn matvec_accumulate(w: &[f32], h: &[f32], g: &mut [f32]) {
    debug_assert_eq!(w.len(), g.len() * h.len());
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    {
        const ROW_MAJOR: i32 = 101;
        const NO_TRANS: i32 = 111;
        #[link(name = "Accelerate", kind = "framework")]
        extern "C" {
            fn cblas_sgemv(
                order: i32,
                trans: i32,
                m: i32,
                n: i32,
                alpha: f32,
                a: *const f32,
                lda: i32,
                x: *const f32,
                incx: i32,
                beta: f32,
                y: *mut f32,
                incy: i32,
            );
        }
        // SAFETY: `w` covers `g.len()` rows of `h.len()` columns (asserted).
        unsafe {
            cblas_sgemv(
                ROW_MAJOR,
                NO_TRANS,
                g.len() as i32,
                h.len() as i32,
                1.0,
                w.as_ptr(),
                h.len() as i32,
                h.as_ptr(),
                1,
                1.0,
                g.as_mut_ptr(),
                1,
            );
        }
    }
    #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
    {
        matvec_accumulate_portable(w, h, g);
    }
}

/// [`matvec_accumulate`] in plain Rust: eight running sums per row, which
/// the compiler turns into vector code (a single running sum is not, since
/// float addition does not reorder). On x86-64 the same loop is also
/// compiled for AVX2 + FMA and chosen at run time: the default target has
/// only SSE2.
#[cfg_attr(all(target_os = "macos", feature = "accelerate"), allow(dead_code))]
fn matvec_accumulate_portable(w: &[f32], h: &[f32], g: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(w: &[f32], h: &[f32], g: &mut [f32]) {
            matvec_accumulate_lanes(w, h, g)
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the CPU supports the features `wide` is compiled for.
            return unsafe { wide(w, h, g) };
        }
    }
    matvec_accumulate_lanes(w, h, g)
}

#[inline(always)]
fn matvec_accumulate_lanes(w: &[f32], h: &[f32], g: &mut [f32]) {
    let n = h.len();
    for (row, out) in w.chunks_exact(n).zip(g.iter_mut()) {
        let mut acc = [0.0f32; 8];
        let (row_chunks, row_tail) = row.split_at(n - n % 8);
        let (h_chunks, h_tail) = h.split_at(n - n % 8);
        for (wr, hr) in row_chunks.chunks_exact(8).zip(h_chunks.chunks_exact(8)) {
            for lane in 0..8 {
                acc[lane] += wr[lane] * hr[lane];
            }
        }
        let mut sum = acc.iter().sum::<f32>();
        for (wv, hv) in row_tail.iter().zip(h_tail) {
            sum += wv * hv;
        }
        *out += sum;
    }
}

pub(crate) fn build_alignment_matrix(
    durations: &[u32],
    device: &candle_core::Device,
) -> Result<Tensor> {
    let t = durations.len();
    let frames: usize = durations.iter().map(|&v| v as usize).sum();
    let frames = frames.max(1);
    let mut data = vec![0.0f32; t * frames];
    let mut col = 0usize;
    for (row, &dur) in durations.iter().enumerate() {
        let dur = dur.max(1) as usize;
        for _ in 0..dur {
            if col >= frames {
                break;
            }
            data[row * frames + col] = 1.0;
            col += 1;
        }
    }
    Tensor::from_vec(data, (1, t, frames), device).map_err(Error::from)
}

pub(crate) fn build_alignment_matrix_batch(
    durations: &[Vec<u32>],
    device: &candle_core::Device,
) -> Result<Tensor> {
    let Some(first) = durations.first() else {
        return Err(Error::InvalidInput(
            "Kokoro alignment batch cannot be empty".to_string(),
        ));
    };
    let tokens = first.len();
    if durations.iter().any(|row| row.len() != tokens) {
        return Err(Error::InvalidInput(
            "Kokoro static alignment batch requires equal token widths".to_string(),
        ));
    }
    let max_frames = durations
        .iter()
        .map(|row| row.iter().map(|&value| value as usize).sum::<usize>())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut data = vec![0.0f32; durations.len() * tokens * max_frames];
    for (batch, row) in durations.iter().enumerate() {
        let mut col = 0usize;
        for (token, &duration) in row.iter().enumerate() {
            for _ in 0..duration.max(1) as usize {
                if col >= max_frames {
                    break;
                }
                data[(batch * tokens + token) * max_frames + col] = 1.0;
                col += 1;
            }
        }
    }
    Tensor::from_vec(data, (durations.len(), tokens, max_frames), device).map_err(Error::from)
}

/// The alignment of a padded batch: `[B, tokens, max_frames]`, where row
/// `i` has `durations[i].len() <= tokens` tokens. A token past a row's own
/// gets no frame, and a frame past a row's own belongs to no token.
pub(crate) fn build_alignment_matrix_padded(
    durations: &[Vec<u32>],
    tokens: usize,
    device: &candle_core::Device,
) -> Result<Tensor> {
    if durations.is_empty() || durations.iter().any(|row| row.len() > tokens) {
        return Err(Error::InvalidInput(
            "Kokoro padded alignment batch has a row wider than the batch".to_string(),
        ));
    }
    let max_frames = durations
        .iter()
        .map(|row| {
            row.iter()
                .map(|&value| value.max(1) as usize)
                .sum::<usize>()
        })
        .max()
        .unwrap_or(1)
        .max(1);
    let mut data = vec![0.0f32; durations.len() * tokens * max_frames];
    for (batch, row) in durations.iter().enumerate() {
        let mut col = 0usize;
        for (token, &duration) in row.iter().enumerate() {
            for _ in 0..duration.max(1) as usize {
                data[(batch * tokens + token) * max_frames + col] = 1.0;
                col += 1;
            }
        }
    }
    Tensor::from_vec(data, (durations.len(), tokens, max_frames), device).map_err(Error::from)
}

fn upsample_nearest_2x_1d(x: &Tensor) -> Result<Tensor> {
    let (b, c, t) = x.dims3().map_err(Error::from)?;
    x.unsqueeze(3)
        .map_err(Error::from)?
        .broadcast_as((b, c, t, 2))
        .map_err(Error::from)?
        .reshape((b, c, t * 2))
        .map_err(Error::from)
}

pub(crate) fn load_plain_conv1d(vb: VarBuilder, cfg: Conv1dConfig) -> Result<Conv1d> {
    // Candle's `.pth` reader returns a Fortran-ordered tensor as a strided
    // view, and Candle 0.11's im2col conv1d misreads a strided kernel.
    let w = vb
        .get_unchecked_dtype("weight", DType::F32)
        .map_err(Error::from)?
        .contiguous()
        .map_err(Error::from)?;
    let b = if vb.contains_tensor("bias") {
        Some(
            vb.get_unchecked_dtype("bias", DType::F32)
                .map_err(Error::from)?,
        )
    } else {
        None
    };
    Ok(Conv1d::new(w, b, cfg))
}

/// A weight-normalized kernel, `g * v / ||v||`, fused on the host from the
/// checkpoint's `weight_v` and `weight_g` and uploaded once at its exact size.
/// Fused on the device, each kernel landed in a power-of-two buffer and its
/// operands beside it (Kokoro held 0.2 GB over its plan on Metal).
fn load_weight_norm(vb: &VarBuilder) -> Result<Tensor> {
    let host = vb.clone().set_device(candle_core::Device::Cpu);
    let wv = host
        .get_unchecked_dtype("weight_v", DType::F32)
        .map_err(Error::from)?;
    let wg = host
        .get_unchecked_dtype("weight_g", DType::F32)
        .map_err(Error::from)?;
    fuse_weight_norm_dim0(&wv, &wg)?
        .contiguous()?
        .to_device(vb.device())
        .map_err(Error::from)
}

pub(crate) fn kokoro_cpu_direct_conv_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_CPU_DIRECT_CONV", true));
    ENABLED.get()
}

/// A Kokoro conv1d. A stride-1 conv runs with no im2col on the CPU (shifted
/// matrix products, `kernels::conv1d_direct`) and on Metal (one tiled
/// kernel, `kernels::metal_conv1d`); everywhere else it is Candle's conv1d,
/// with its im2col bounded when the caller asks.
#[derive(Debug, Clone)]
pub(crate) struct KokoroConv1d {
    conv: Conv1d,
    direct: Option<DirectConv1d>,
    #[cfg(feature = "metal")]
    tile: Option<MetalConv1d>,
    /// On CUDA with cuDNN: the same conv with a fixed algorithm, run whole.
    cudnn_whole: Option<Conv1d>,
}

/// `IZWI_KOKORO_CUDA_CONV_TILING` (default false): bound each CUDA conv1d's
/// working set by output-time tiles. By default a cuDNN build runs a
/// stride-1 conv as one cuDNN call with the implicit-precomputed-GEMM
/// algorithm: cuDNN builds no im2col, so tiles only multiplied launches
/// (each one creates descriptors, picks an algorithm and zero-fills a
/// workspace). H100, 23 s chunk: 712 ms tiled, 381 ms whole.
fn kokoro_cuda_conv_tiling_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_CUDA_CONV_TILING", false));
    ENABLED.get()
}

/// Compiles Kokoro's Metal kernels for `device` at load (a no-op off
/// Metal), so the first request does not pay for the shader builds.
#[cfg(feature = "metal")]
pub(crate) fn warm_metal_kernels(device: &candle_core::Device) -> CandleResult<()> {
    if let candle_core::Device::Metal(metal) = device {
        adain1d_snake_pipeline(metal.metal_device())?;
        crate::kernels::metal_conv1d::warm(device)?;
    }
    Ok(())
}

#[cfg(feature = "metal")]
pub(crate) fn kokoro_metal_tile_conv_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_METAL_TILE_CONV", true));
    ENABLED.get()
}

impl KokoroConv1d {
    pub(crate) fn new(conv: Conv1d) -> Result<Self> {
        let direct = if kokoro_cpu_direct_conv_enabled() {
            DirectConv1d::from_conv(&conv).map_err(Error::from)?
        } else {
            None
        };
        #[cfg(feature = "metal")]
        let tile = if kokoro_metal_tile_conv_enabled() {
            MetalConv1d::from_conv(&conv).map_err(Error::from)?
        } else {
            None
        };
        let cudnn_whole = (cfg!(feature = "cudnn")
            && conv.weight().device().is_cuda()
            && conv.config().stride == 1
            && conv.config().groups == 1
            && !kokoro_cuda_conv_tiling_enabled())
        .then(|| {
            Conv1d::new(
                conv.weight().clone(),
                conv.bias().cloned(),
                Conv1dConfig {
                    cudnn_fwd_algo: Some(candle_core::conv::CudnnFwdAlgo::ImplicitPrecompGemm),
                    ..*conv.config()
                },
            )
        });
        Ok(Self {
            conv,
            direct,
            #[cfg(feature = "metal")]
            tile,
            cudnn_whole,
        })
    }

    fn direct_for(&self, x: &Tensor) -> Option<&DirectConv1d> {
        self.direct.as_ref().filter(|direct| direct.accepts(x))
    }

    /// The backend kernel's result for `x`, when one applies.
    fn kernel_forward(&self, x: &Tensor) -> Option<candle_core::Result<Tensor>> {
        if let Some(direct) = self.direct_for(x) {
            return Some(direct.forward(x));
        }
        #[cfg(feature = "metal")]
        if let Some(tile) = self.tile.as_ref().filter(|tile| tile.accepts(x)) {
            return Some(tile.forward(x));
        }
        None
    }

    pub(crate) fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self.kernel_forward(x) {
            Some(out) => out,
            None => self.conv.forward(x),
        }
    }

    /// As [`Self::forward`], with Candle's im2col held to `max_im2col_bytes`
    /// (`kernels::conv_tiling`); the direct form builds none.
    pub(crate) fn forward_bounded(
        &self,
        x: &Tensor,
        max_im2col_bytes: u64,
    ) -> candle_core::Result<Tensor> {
        match (self.kernel_forward(x), &self.cudnn_whole) {
            (Some(out), _) => out,
            (None, Some(whole)) if x.device().is_cuda() => whole.forward(x),
            (None, _) => conv1d_bounded(x, &self.conv, max_im2col_bytes),
        }
    }
}

pub(crate) fn load_weight_norm_conv1d(vb: VarBuilder, cfg: Conv1dConfig) -> Result<Conv1d> {
    let b = if vb.contains_tensor("bias") {
        Some(
            vb.get_unchecked_dtype("bias", DType::F32)
                .map_err(Error::from)?,
        )
    } else {
        None
    };
    Ok(Conv1d::new(load_weight_norm(&vb)?, b, cfg))
}

pub(crate) fn load_weight_norm_conv1d_no_bias(vb: VarBuilder, cfg: Conv1dConfig) -> Result<Conv1d> {
    Ok(Conv1d::new(load_weight_norm(&vb)?, None, cfg))
}

pub(crate) fn load_weight_norm_conv_transpose1d(
    vb: VarBuilder,
    cfg: ConvTranspose1dConfig,
) -> Result<ConvTranspose1d> {
    let b = if vb.contains_tensor("bias") {
        Some(
            vb.get_unchecked_dtype("bias", DType::F32)
                .map_err(Error::from)?,
        )
    } else {
        None
    };
    Ok(ConvTranspose1d::new(load_weight_norm(&vb)?, b, cfg))
}

pub(crate) fn fuse_weight_norm_dim0(weight_v: &Tensor, weight_g: &Tensor) -> Result<Tensor> {
    let rank = weight_v.rank();
    let sq = (weight_v * weight_v).map_err(Error::from)?;
    let norm = match rank {
        2 => sq.sum_keepdim(1).map_err(Error::from)?,
        3 => sq.sum_keepdim((1, 2)).map_err(Error::from)?,
        _ => {
            return Err(Error::ModelLoadError(format!(
                "Unsupported weight_norm tensor rank {} for Kokoro loader",
                rank
            )))
        }
    }
    .sqrt()
    .map_err(Error::from)?;
    let scale = weight_g.broadcast_div(&norm).map_err(Error::from)?;
    weight_v.broadcast_mul(&scale).map_err(Error::from)
}

/// The predictor's half of a `[B, 2 * style_dim]` reference style: its
/// second `style_dim` columns, made contiguous. With two or more rows the
/// column slice is a strided view (row stride `2 * style_dim`), which CUDA's
/// matmul refuses ("matmul is only supported for contiguous tensors"): every
/// batched Kokoro prefill on CUDA failed that way from two rows up.
fn predictor_style(ref_style: &Tensor, style_dim: usize) -> Result<Tensor> {
    ref_style
        .i((.., style_dim..(style_dim * 2)))
        .and_then(|style| style.contiguous())
        .map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_predictor_style_is_the_contiguous_second_half() {
        let device = candle_core::Device::Cpu;
        let values: Vec<f32> = (0..2 * 8).map(|value| value as f32).collect();
        let ref_style = Tensor::from_vec(values, (2, 8), &device).unwrap();
        let style = predictor_style(&ref_style, 4).unwrap();
        assert!(style.is_contiguous(), "{:?}", style.layout());
        assert_eq!(
            style.to_vec2::<f32>().unwrap(),
            vec![vec![4.0, 5.0, 6.0, 7.0], vec![12.0, 13.0, 14.0, 15.0]]
        );
    }

    /// The previous BiLstm1: two Candle `LSTM`s stepped one direction at a
    /// time, the backward one over an index-selected reversed copy.
    fn candle_bilstm_reference(x: &Tensor, hidden: usize, vb: VarBuilder) -> Tensor {
        use candle_nn::rnn::Direction;
        use candle_nn::{LSTMConfig, RNN};

        let input = x.dim(2).unwrap();
        let lstm = |direction| {
            let cfg = LSTMConfig {
                direction,
                ..Default::default()
            };
            candle_nn::lstm(input, hidden, cfg, vb.clone()).unwrap()
        };
        let (fwd, bwd) = (lstm(Direction::Forward), lstm(Direction::Backward));
        let t = x.dim(1).unwrap();
        let rev: Vec<u32> = (0..t as u32).rev().collect();
        let rev = Tensor::new(&rev[..], x.device()).unwrap();
        let f = fwd.states_to_tensor(&fwd.seq(x).unwrap()).unwrap();
        let x_rev = x.index_select(&rev, 1).unwrap().contiguous().unwrap();
        let b = bwd
            .states_to_tensor(&bwd.seq(&x_rev).unwrap())
            .unwrap()
            .contiguous()
            .unwrap()
            .index_select(&rev, 1)
            .unwrap();
        Tensor::cat(&[f, b], 2).unwrap()
    }

    /// The fused LSTM gives the same result on Metal as on the CPU.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_fused_bilstm_matches_cpu() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};

        let Some((metal, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_fused_bilstm_matches_cpu")
        else {
            return;
        };
        let (input, hidden) = (40usize, 16usize);
        let run = |device: &candle_core::Device| {
            let mut tensors = std::collections::HashMap::new();
            for (n, (name, shape)) in [
                ("weight_ih_l0", vec![4 * hidden, input]),
                ("weight_hh_l0", vec![4 * hidden, hidden]),
                ("bias_ih_l0", vec![4 * hidden]),
                ("bias_hh_l0", vec![4 * hidden]),
                ("weight_ih_l0_reverse", vec![4 * hidden, input]),
                ("weight_hh_l0_reverse", vec![4 * hidden, hidden]),
                ("bias_ih_l0_reverse", vec![4 * hidden]),
                ("bias_hh_l0_reverse", vec![4 * hidden]),
            ]
            .into_iter()
            .enumerate()
            {
                tensors.insert(
                    name.to_string(),
                    xorshift_tensor(&shape, 300 + n as u64, 0.25, device).unwrap(),
                );
            }
            let vb = VarBuilder::from_tensors(tensors, DType::F32, device);
            let x = xorshift_tensor(&[2, 19, input], 399, 1.0, device).unwrap();
            let out = BiLstm1::load(input, hidden, vb)
                .unwrap()
                .forward(&x)
                .unwrap();
            host_f32(&out).unwrap()
        };
        let diff = max_abs_diff(&run(&metal), &run(&candle_core::Device::Cpu));
        assert!(diff <= 1e-4, "max |diff| {diff}");
    }

    /// The padded-batch primitives: a short row of a padded batch gets the
    /// AdaIN (and AdaIN+Snake) output and the LSTM output of its solo run
    /// over its own steps, and zeros past them.
    #[test]
    fn masked_adain_and_lstm_rows_match_their_solo_runs() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};

        let device = candle_core::Device::Cpu;
        let (batch, channels, time, style_dim) = (3usize, 5usize, 40usize, 6usize);
        let lengths = [40usize, 23, 9];
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "fc.weight".to_string(),
            xorshift_tensor(&[channels * 2, style_dim], 41, 0.4, &device).unwrap(),
        );
        tensors.insert(
            "fc.bias".to_string(),
            xorshift_tensor(&[channels * 2], 42, 0.4, &device).unwrap(),
        );
        let adain = AdaIN1d::load(
            style_dim,
            channels,
            VarBuilder::from_tensors(tensors, DType::F32, &device),
        )
        .unwrap();
        let x = xorshift_tensor(&[batch, channels, time], 43, 1.0, &device).unwrap();
        let style = xorshift_tensor(&[batch, style_dim], 44, 1.0, &device).unwrap();
        let alpha = (xorshift_tensor(&[1, channels, 1], 45, 0.3, &device).unwrap() + 1.0).unwrap();
        let mask = RowMask::new(&lengths, time, &device).unwrap().unwrap();
        assert!(RowMask::new(&[time; 3], time, &device).unwrap().is_none());

        let check = |name: &str, batched: &Tensor, solo: &dyn Fn(&Tensor, &Tensor) -> Tensor| {
            for (row, &length) in lengths.iter().enumerate() {
                let x_row = x.narrow(0, row, 1).unwrap().narrow(2, 0, length).unwrap();
                let expected = solo(&x_row, &style.narrow(0, row, 1).unwrap());
                let got = batched.narrow(0, row, 1).unwrap();
                let diff = max_abs_diff(
                    &host_f32(&got.narrow(2, 0, length).unwrap()).unwrap(),
                    &host_f32(&expected).unwrap(),
                );
                assert!(diff < 1e-4, "{name} row {row}: {diff}");
                if length < time {
                    let padding = host_f32(&got.narrow(2, length, time - length).unwrap()).unwrap();
                    assert!(
                        padding.iter().all(|&v| v == 0.0),
                        "{name} row {row} padding"
                    );
                }
            }
        };
        check(
            "adain",
            &adain.forward_masked(&x, &style, Some(&mask)).unwrap(),
            &|x, style| adain.forward(x, style).unwrap(),
        );
        check(
            "adain+snake",
            &adain
                .forward_snake_masked(&x, &style, &alpha, Some(&mask))
                .unwrap(),
            &|x, style| adain.forward_snake(x, style, &alpha).unwrap(),
        );
        let doubled = mask.rescaled(2, 1).unwrap();
        assert_eq!(doubled.lengths(), &[81, 47, 19]);

        let (input, hidden) = (7usize, 4usize);
        let mut tensors = std::collections::HashMap::new();
        for (n, suffix) in ["", "_reverse"].into_iter().enumerate() {
            for (k, (name, shape)) in [
                ("weight_ih_l0", vec![4 * hidden, input]),
                ("weight_hh_l0", vec![4 * hidden, hidden]),
                ("bias_ih_l0", vec![4 * hidden]),
                ("bias_hh_l0", vec![4 * hidden]),
            ]
            .into_iter()
            .enumerate()
            {
                tensors.insert(
                    format!("{name}{suffix}"),
                    xorshift_tensor(&shape, 60 + (n * 4 + k) as u64, 0.4, &device).unwrap(),
                );
            }
        }
        let lstm = BiLstm1::load(
            input,
            hidden,
            VarBuilder::from_tensors(tensors, DType::F32, &device),
        )
        .unwrap();
        let seq = xorshift_tensor(&[batch, time, input], 69, 1.0, &device).unwrap();
        let batched = lstm.forward_lengths(&seq, Some(&lengths)).unwrap();
        for (row, &length) in lengths.iter().enumerate() {
            let solo = lstm
                .forward(&seq.narrow(0, row, 1).unwrap().narrow(1, 0, length).unwrap())
                .unwrap();
            let got = batched.narrow(0, row, 1).unwrap();
            let diff = max_abs_diff(
                &host_f32(&got.narrow(1, 0, length).unwrap()).unwrap(),
                &host_f32(&solo).unwrap(),
            );
            assert!(diff < 1e-6, "lstm row {row}: {diff}");
            if length < time {
                let padding = host_f32(&got.narrow(1, length, time - length).unwrap()).unwrap();
                assert!(padding.iter().all(|&v| v == 0.0), "lstm row {row} padding");
            }
        }
    }

    /// The host recurrence equals the tensor-op recurrence, and the portable
    /// matrix-vector product equals the reference loop.
    #[test]
    fn host_bilstm_recurrence_matches_the_tensor_recurrence() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};

        let device = candle_core::Device::Cpu;
        let (batch, frames, input, hidden) = (3usize, 41usize, 40usize, 12usize);
        let mut tensors = std::collections::HashMap::new();
        for (n, suffix) in ["", "_reverse"].into_iter().enumerate() {
            for (k, (name, shape)) in [
                ("weight_ih_l0", vec![4 * hidden, input]),
                ("weight_hh_l0", vec![4 * hidden, hidden]),
                ("bias_ih_l0", vec![4 * hidden]),
                ("bias_hh_l0", vec![4 * hidden]),
            ]
            .into_iter()
            .enumerate()
            {
                tensors.insert(
                    format!("{name}{suffix}"),
                    xorshift_tensor(&shape, 700 + (n * 4 + k) as u64, 0.3, &device).unwrap(),
                );
            }
        }
        let lstm = BiLstm1::load(
            input,
            hidden,
            VarBuilder::from_tensors(tensors, DType::F32, &device),
        )
        .unwrap();
        let x = xorshift_tensor(&[batch, frames, input], 799, 1.0, &device).unwrap();
        let host = lstm.forward_host(&x, None).unwrap();
        let tensor = lstm.forward_inner(&x).unwrap();
        assert_eq!(host.dims(), tensor.dims());
        let diff = max_abs_diff(&host_f32(&host).unwrap(), &host_f32(&tensor).unwrap());
        assert!(diff <= 1e-5, "max |diff| {diff}");

        let (rows, cols) = (5usize, 19usize);
        let w = (0..rows * cols)
            .map(|v| (v % 13) as f32 * 0.25 - 1.0)
            .collect::<Vec<_>>();
        let h = (0..cols).map(|v| v as f32 * 0.1 - 0.7).collect::<Vec<_>>();
        let mut g = vec![1.0f32; rows];
        matvec_accumulate_portable(&w, &h, &mut g);
        for (row, got) in g.iter().enumerate() {
            let want = 1.0 + (0..cols).map(|c| w[row * cols + c] * h[c]).sum::<f32>();
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
    }

    /// KOK-10: the fused bidirectional LSTM (one input-projection matmul,
    /// both directions per recurrent step) matches the per-direction Candle
    /// LSTMs, at a toy size and at Kokoro's predictor size (640 -> 2x256),
    /// in T recurrent steps instead of 2T.
    #[test]
    fn fused_bilstm_matches_candle_lstm_in_half_the_steps() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};

        let device = candle_core::Device::Cpu;
        for (seed, batch, frames, input, hidden) in [
            (21u64, 2usize, 13usize, 24usize, 8usize),
            (22, 1, 37, 640, 256),
        ] {
            let mut tensors = std::collections::HashMap::new();
            for (n, suffix) in ["", "_reverse"].into_iter().enumerate() {
                let seed = seed * 10 + n as u64 * 4;
                for (k, (name, shape)) in [
                    ("weight_ih_l0", vec![4 * hidden, input]),
                    ("weight_hh_l0", vec![4 * hidden, hidden]),
                    ("bias_ih_l0", vec![4 * hidden]),
                    ("bias_hh_l0", vec![4 * hidden]),
                ]
                .into_iter()
                .enumerate()
                {
                    let scale = 1.0 / (hidden as f32).sqrt();
                    tensors.insert(
                        format!("{name}{suffix}"),
                        xorshift_tensor(&shape, seed + k as u64, scale, &device).unwrap(),
                    );
                }
            }
            let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
            let x = xorshift_tensor(&[batch, frames, input], seed + 99, 1.0, &device).unwrap();

            let lstm = BiLstm1::load(input, hidden, vb.clone()).unwrap();
            let before = thread_fused_lstm_steps();
            let fused = lstm.forward(&x).unwrap();
            assert_eq!(thread_fused_lstm_steps() - before, frames as u64);
            let reference = candle_bilstm_reference(&x, hidden, vb);
            assert_eq!(fused.dims(), &[batch, frames, 2 * hidden]);
            assert_eq!(fused.dims(), reference.dims());
            let diff = max_abs_diff(&host_f32(&fused).unwrap(), &host_f32(&reference).unwrap());
            assert!(diff <= 1e-5, "{input}->{hidden}: max |diff| {diff}");
        }
    }

    /// Rows of one batch expand to different frame counts, and their F0/N
    /// curves run at twice the frame rate. Padding each by its frame shortfall
    /// left rows of 396 and 367 samples (198 and 169 frames) that could not
    /// be stacked: every Kokoro batch spanning two duration buckets failed
    /// ("shape mismatch in cat", one text at two speeds on Metal). Rows now
    /// pad to the longest curve and keep their values.
    #[test]
    fn rows_pad_to_the_longest_curve_and_keep_their_values() {
        let device = candle_core::Device::Cpu;
        let long = Tensor::arange(0f32, 396., &device)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let short = Tensor::arange(0f32, 338., &device)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let stacked = pad_rows_to_longest(&[short.clone(), long.clone()]).unwrap();
        assert_eq!(stacked.dims(), &[2, 396]);
        let rows = stacked.to_vec2::<f32>().unwrap();
        assert_eq!(rows[0][..338], short.to_vec2::<f32>().unwrap()[0][..]);
        assert!(rows[0][338..].iter().all(|&v| v == 0.0));
        assert_eq!(rows[1], long.to_vec2::<f32>().unwrap()[0]);
    }

    /// A batch whose rows expand to different frame counts runs each row's
    /// F0/N alignment matmul on that row alone, sliced from the transposed
    /// `[B, hidden+style, T]` duration features. A lone row came back as the
    /// strided view (leading dimension 2T), which CUDA and Metal matmuls
    /// refuse: Kokoro failed from 32 streams on the H100, and on Metal with
    /// one text at two speeds. Every bucket's rows are now contiguous and in
    /// bucket order.
    #[test]
    fn selected_batch_rows_are_contiguous_for_any_bucket() {
        let device = candle_core::Device::Cpu;
        let features = Tensor::arange(0f32, 24., &device)
            .unwrap()
            .reshape((2, 3, 4))
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        for rows in [&[1usize][..], &[0], &[0, 1], &[1, 0]] {
            let selected = select_batch_rows(&features, rows).unwrap();
            assert!(selected.is_contiguous(), "rows {rows:?}");
            let expected = rows
                .iter()
                .map(|&row| features.get(row).unwrap().to_vec2::<f32>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                selected.to_vec3::<f32>().unwrap(),
                expected,
                "rows {rows:?}"
            );
        }
    }

    /// Two or more rows of BiLSTM output feed the duration projection's
    /// matmul. Concatenating the two directions' transposed views left a
    /// `[B, T, 2H]` tensor laid out `[2H, T, B]`, which cuBLAS cannot take
    /// once B exceeds one (Kokoro failed every batched request from 32
    /// streams on the H100 with "matmul is only supported for contiguous
    /// tensors"). The CPU's general-stride GEMM accepts that layout, so the
    /// test checks the layout itself: the output is contiguous at any width.
    #[test]
    fn batched_bilstm_output_feeds_a_linear_projection() {
        use crate::kernels::numeric_check::xorshift_tensor;

        let device = candle_core::Device::Cpu;
        let (input, hidden, out) = (24usize, 8usize, 5usize);
        let mut tensors = std::collections::HashMap::new();
        for (n, suffix) in ["", "_reverse"].into_iter().enumerate() {
            for (k, (name, shape)) in [
                ("weight_ih_l0", vec![4 * hidden, input]),
                ("weight_hh_l0", vec![4 * hidden, hidden]),
                ("bias_ih_l0", vec![4 * hidden]),
                ("bias_hh_l0", vec![4 * hidden]),
            ]
            .into_iter()
            .enumerate()
            {
                let seed = 40 + n as u64 * 4 + k as u64;
                tensors.insert(
                    format!("{name}{suffix}"),
                    xorshift_tensor(&shape, seed, 0.3, &device).unwrap(),
                );
            }
        }
        let lstm = BiLstm1::load(
            input,
            hidden,
            VarBuilder::from_tensors(tensors, DType::F32, &device),
        )
        .unwrap();
        let projection = candle_nn::Linear::new(
            xorshift_tensor(&[out, 2 * hidden], 51, 0.3, &device).unwrap(),
            None,
        );
        for batch in [1usize, 2, 3] {
            let x = xorshift_tensor(&[batch, 11, input], 60 + batch as u64, 1.0, &device).unwrap();
            let y = lstm.forward(&x).unwrap();
            let logits = projection
                .forward(&y)
                .unwrap_or_else(|error| panic!("batch {batch}: {error}"));
            assert_eq!(logits.dims(), &[batch, 11, out]);
            assert!(y.is_contiguous(), "batch {batch}: {:?}", y.layout());
        }
    }

    /// KOK-10: the AdaIN block's depthwise 2x upsampler runs through the
    /// shared phase-decomposed kernel and matches Candle's grouped
    /// `conv_transpose1d` (one transposed conv per channel plus a concat) at
    /// the predictor (512 channels) and decoder (1090 channels) widths.
    #[test]
    fn adain_pool_uses_the_depthwise_transposed_kernel() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};

        let device = candle_core::Device::Cpu;
        for (seed, channels, frames) in [(11u64, 512usize, 41usize), (12, 1090, 23)] {
            let weight = xorshift_tensor(&[channels, 1, 3], seed, 0.5, &device).unwrap();
            let bias = xorshift_tensor(&[channels], seed + 100, 0.1, &device).unwrap();
            let pool = ConvTranspose1d::new(
                weight,
                Some(bias),
                ConvTranspose1dConfig {
                    padding: 1,
                    output_padding: 1,
                    stride: 2,
                    dilation: 1,
                    groups: channels,
                },
            );
            let x = xorshift_tensor(&[1, channels, frames], seed + 200, 1.0, &device).unwrap();
            let before = depthwise_conv::depthwise_conv_transpose1d_calls();
            let fast = depthwise_pool_forward(&pool, &x).unwrap();
            assert!(depthwise_conv::depthwise_conv_transpose1d_calls() > before);
            let reference = pool.forward(&x).unwrap();
            assert_eq!(fast.dims(), &[1, channels, 2 * frames]);
            assert_eq!(fast.dims(), reference.dims());
            let diff = max_abs_diff(&host_f32(&fast).unwrap(), &host_f32(&reference).unwrap());
            assert!(diff <= 1e-5, "{channels} channels: max |diff| {diff}");
        }
    }

    #[test]
    fn duration_frame_ceiling_is_enforced_before_alignment_construction() {
        let values = vec![100.0; 512];
        assert!(matches!(
            bounded_duration_frames(
                values,
                super::super::KOKORO_MAX_EXPANDED_FRAMES_PER_CHUNK,
            ),
            Err(Error::InferenceError(message)) if message.contains("hard frame contract")
        ));

        let values = vec![8.0; 512];
        let (durations, expanded) =
            bounded_duration_frames(values, super::super::KOKORO_MAX_EXPANDED_FRAMES_PER_CHUNK)
                .unwrap();
        assert_eq!(durations.len(), 512);
        assert_eq!(expanded, super::super::KOKORO_MAX_EXPANDED_FRAMES_PER_CHUNK);
    }

    /// KOK-15: every Kokoro norm divides by n like PyTorch (`F.layer_norm`,
    /// `InstanceNorm1d`), checked against a hand-computed f64 reference on a
    /// short row (n = 5, where n - 1 would be a 12% gain error) with a large
    /// mean (which a one-pass variance would also lose).
    #[test]
    fn kokoro_norms_use_the_biased_variance() {
        let device = candle_core::Device::Cpu;
        let values = [
            1000.1f32, 999.7, 1000.4, 999.9, 1000.3, -2.0, 0.5, 1.0, 3.5, -1.5,
        ];
        let x = Tensor::from_vec(values.to_vec(), (1, 2, 5), &device).unwrap();
        let eps = 1e-5f64;
        let reference = values
            .chunks(5)
            .flat_map(|row| {
                let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / 5.0;
                let var = row
                    .iter()
                    .map(|v| (f64::from(*v) - mean).powi(2))
                    .sum::<f64>()
                    / 5.0;
                row.iter()
                    .map(move |v| ((f64::from(*v) - mean) / (var + eps).sqrt()) as f32)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let check = |label: &str, actual: Vec<f32>| {
            for (got, expected) in actual.iter().zip(&reference) {
                assert!(
                    (got - expected).abs() < 2e-3,
                    "{label}: {got} vs {expected}"
                );
            }
        };
        // Shared helper (AdaLayerNorm, AdaIN fallback, channel LayerNorm).
        let (mean, var) = biased_mean_var_keepdim(&x, 2).unwrap();
        let helper = x
            .broadcast_sub(&mean)
            .unwrap()
            .broadcast_div(&(var + eps).unwrap().sqrt().unwrap())
            .unwrap();
        check("helper", helper.flatten_all().unwrap().to_vec1().unwrap());
        // Fused CPU AdaIN with identity affine (gamma = 0, beta = 0).
        let zeros = Tensor::zeros((1, 2, 1), candle_core::DType::F32, &device).unwrap();
        let fused = x
            .apply_op3_no_bwd(&zeros, &zeros, &AdaIN1dCpuOp { eps })
            .unwrap();
        check("cpu adain", fused.flatten_all().unwrap().to_vec1().unwrap());
    }

    /// KOK-15: the Metal AdaIN + Snake kernel matches the CPU op, including
    /// rows whose mean dwarfs their spread.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_adain_snake_matches_cpu_with_large_means() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_values};

        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "metal_adain_snake_matches_cpu_with_large_means",
        ) else {
            return;
        };
        let cpu = candle_core::Device::Cpu;
        let (channels, time) = (4usize, 37usize);
        let values = xorshift_values(channels * time, 3, 0.5)
            .into_iter()
            .enumerate()
            .map(|(i, v)| v + if i / time % 2 == 0 { 3000.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let x = Tensor::from_vec(values, (1, channels, time), &cpu).unwrap();
        let affine = Tensor::from_vec(
            xorshift_values(channels * 2, 4, 0.3),
            (1, channels * 2),
            &cpu,
        )
        .unwrap();
        let alpha =
            Tensor::from_vec(xorshift_values(channels, 5, 0.4), (1, channels, 1), &cpu).unwrap();
        let alpha = (alpha + 1.0).unwrap();
        let reference = host_f32(
            &x.apply_op3_no_bwd(&affine, &alpha, &AdaIN1dSnakeCpuOp { eps: 1e-5 })
                .unwrap(),
        )
        .unwrap();
        let metal = host_f32(
            &x.to_device(&device)
                .unwrap()
                .apply_op3_no_bwd(
                    &affine.to_device(&device).unwrap(),
                    &alpha.to_device(&device).unwrap(),
                    &AdaIN1dSnakeMetalOp { eps: 1e-5 },
                )
                .unwrap(),
        )
        .unwrap();
        // F32 rounding at a mean of 3000 leaves ~2e-3; the old one-pass
        // variance was off by 2e2 here, and n - 1 by ~3e-2.
        let error = max_abs_diff(&metal, &reference);
        assert!(error < 1e-2, "Metal vs CPU AdaIN max abs {error}");
    }

    /// KOK-16: durations round like `torch.round` (half to even), then
    /// clamp to at least one frame, as kokoro model.py does.
    #[test]
    fn durations_round_half_to_even_like_torch() {
        let (durations, expanded) =
            bounded_duration_frames(vec![0.5, 1.5, 2.5, 3.49, 4.5, 0.2], 1_000).unwrap();
        assert_eq!(durations, vec![1, 2, 2, 3, 4, 1]);
        assert_eq!(expanded, 13);
    }

    #[test]
    fn adain1d_cpu_op_matches_candle_expression() {
        let device = candle_core::Device::Cpu;
        let eps = 1e-5;
        let x = Tensor::from_vec(
            vec![-0.4f32, 0.0, 0.25, 0.7, -1.2, 0.3, 0.9, 1.4],
            (1, 2, 4),
            &device,
        )
        .expect("x tensor");
        let gamma =
            Tensor::from_vec(vec![0.2f32, -0.15], (1, 2, 1), &device).expect("gamma tensor");
        let beta = Tensor::from_vec(vec![0.05f32, -0.2], (1, 2, 1), &device).expect("beta tensor");

        let fused = x
            .apply_op3_no_bwd(&gamma, &beta, &AdaIN1dCpuOp { eps })
            .expect("fused adain")
            .flatten_all()
            .expect("flatten fused")
            .to_vec1::<f32>()
            .expect("fused values");

        // The reference normalization: InstanceNorm1d's biased variance.
        let mean = x.mean_keepdim(2).expect("mean");
        let var = x
            .broadcast_sub(&mean)
            .expect("centre")
            .sqr()
            .expect("square")
            .mean_keepdim(2)
            .expect("biased var");
        let denom = (var + eps).expect("eps").sqrt().expect("sqrt");
        let xhat = x
            .broadcast_sub(&mean)
            .expect("sub mean")
            .broadcast_div(&denom)
            .expect("div denom");
        let reference = xhat
            .broadcast_mul(&(gamma + 1.0f64).expect("gamma plus one"))
            .expect("mul gamma")
            .broadcast_add(&beta)
            .expect("add beta")
            .flatten_all()
            .expect("flatten reference")
            .to_vec1::<f32>()
            .expect("reference values");

        assert_eq!(fused.len(), reference.len());
        for (got, expected) in fused.iter().zip(reference.iter()) {
            assert!((got - expected).abs() < 1e-5, "{got} != {expected}");
        }
    }

    #[test]
    fn adain1d_snake_cpu_op_matches_separate_expression() {
        let device = candle_core::Device::Cpu;
        let eps = 1e-5;
        let x = Tensor::from_vec(
            vec![-0.4f32, 0.0, 0.25, 0.7, -1.2, 0.3, 0.9, 1.4],
            (1, 2, 4),
            &device,
        )
        .expect("x tensor");
        let affine = Tensor::from_vec(vec![0.2f32, -0.15, 0.05, -0.2], (1, 4), &device)
            .expect("affine tensor");
        let alpha = Tensor::from_vec(vec![0.7f32, 1.3], (1, 2, 1), &device).expect("alpha tensor");

        let fused = x
            .apply_op3_no_bwd(&affine, &alpha, &AdaIN1dSnakeCpuOp { eps })
            .expect("fused adain snake")
            .flatten_all()
            .expect("flatten fused")
            .to_vec1::<f32>()
            .expect("fused values");

        let gamma = affine
            .narrow(1, 0, 2)
            .expect("gamma")
            .unsqueeze(2)
            .expect("gamma unsqueeze");
        let beta = affine
            .narrow(1, 2, 2)
            .expect("beta")
            .unsqueeze(2)
            .expect("beta unsqueeze");
        // The reference normalization: InstanceNorm1d's biased variance.
        let mean = x.mean_keepdim(2).expect("mean");
        let var = x
            .broadcast_sub(&mean)
            .expect("centre")
            .sqr()
            .expect("square")
            .mean_keepdim(2)
            .expect("biased var");
        let denom = (var + eps).expect("eps").sqrt().expect("sqrt");
        let xhat = x
            .broadcast_sub(&mean)
            .expect("sub mean")
            .broadcast_div(&denom)
            .expect("div denom");
        let adain = xhat
            .broadcast_mul(&(gamma + 1.0f64).expect("gamma plus one"))
            .expect("mul gamma")
            .broadcast_add(&beta)
            .expect("add beta");
        let reference = snake1d_expr(&adain, &alpha)
            .expect("snake")
            .flatten_all()
            .expect("flatten reference")
            .to_vec1::<f32>()
            .expect("reference values");

        assert_eq!(fused.len(), reference.len());
        for (got, expected) in fused.iter().zip(reference.iter()) {
            assert!((got - expected).abs() < 1e-5, "{got} != {expected}");
        }
    }

    /// `noise_convs`, `F0_proj` and `N_proj` load plain kernels through
    /// Candle's `.pth` reader, which returns a Fortran tensor strided.
    #[test]
    fn plain_conv1d_from_fortran_pth_is_contiguous() {
        use crate::kernels::numeric_check::xorshift_tensor;
        use crate::models::shared::weights::pytorch::test_support::write_f32_state_dict;

        let device = candle_core::Device::Cpu;
        let dir = std::env::temp_dir().join(format!("izwi-kokoro-conv-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("conv.pth");
        let oik = xorshift_tensor(&[6, 8, 3], 9, 0.05, &device).unwrap();
        write_f32_state_dict(&path, "weight", &oik, true);
        let vb = VarBuilder::from_pth(&path, DType::F32, &device).unwrap();
        let conv = load_plain_conv1d(vb, Conv1dConfig::default()).unwrap();
        std::fs::remove_dir_all(dir).unwrap();

        assert!(conv.weight().is_contiguous());
        assert_eq!(
            conv.weight().to_vec3::<f32>().unwrap(),
            oik.to_vec3::<f32>().unwrap()
        );
    }
}
