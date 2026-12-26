//! Cohere Transcribe 2's Conformer encoder.
//!
//! ```text
//! mel [rows, frames, 128]
//!   -> conv2d 3x3 s2, then twice (depthwise 3x3 s2 + pointwise), SiLU each  (x8 in time)
//!   -> linear(256 * 16 -> width)
//!   -> blocks:  x += ff1(norm(x));  x += attn(norm(x));  x += conv(norm(x));  x += ff2(norm(x))
//!   -> RMSNorm
//! ```
//!
//! Attention is full and bidirectional, with a per-head RMSNorm on q and k
//! before RoPE. The feed-forward modules are SwiGLU; the convolution module
//! is pointwise, GLU, depthwise (k = 9), BatchNorm, SiLU, pointwise.
//!
//! Load-time folds, all exact unless noted: q, k and v become one packed
//! projection; gate and up become one packed projection; the 0.5 residual
//! scale of both feed-forward modules goes into their `down_proj`; BatchNorm
//! (inference statistics) goes into the depthwise convolution (to rounding).
//!
//! A batch is padded to its longest row. Padded mel frames are zero, the
//! padded frames are zeroed again after every subsampling stage and before
//! each depthwise convolution, and padded keys are masked in attention, so a
//! row's valid frames get the values they get when the row runs alone, up to
//! the kernels' summation order.
//!
//! On CUDA with BF16 projections a pass runs through [`fused`] instead: the
//! same steps in fewer launches, with FlashAttention for the scores.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::kernels::cuda::conformer_step;
use crate::kernels::depthwise_conv::{
    batch_norm_affine, depthwise_conv1d, depthwise_conv2d, fold_channel_affine, ConvLayout,
    DepthwiseConv1dSpec, DepthwiseConv2dSpec,
};
use crate::kernels::qk_norm_rope::{qk_norm_rope, QkNormRopeSpec, RopeLayout};
use crate::kernels::residual_norm::rms_norm;
use crate::kernels::swiglu::swiglu;

use super::checkpoint::{ENCODER_PREFIX, SUBSAMPLING_PREFIX};
use super::config::{CohereTranscribe2Config, CohereTranscribe2EncoderConfig};
use super::frontend::CohereTranscribe2Features;
use super::linear::{Dense, WeightSource};
use super::precision::LoadPrecision;

mod fused;

/// PyTorch's default BatchNorm epsilon; the checkpoint stores none.
const BATCH_NORM_EPS: f64 = 1e-5;
/// RoPE rows built at load: more than a 35 s piece's 438 frames.
const ROPE_TABLE_POSITIONS: usize = 512;

/// Host-built RoPE tables `[positions, head_dim / 2]`, uploaded once.
#[derive(Debug, Clone)]
pub(crate) struct RopeTables {
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
    positions: usize,
}

impl RopeTables {
    pub(crate) fn new(
        head_dim: usize,
        theta: f64,
        positions: usize,
        device: &Device,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(positions * half);
        let mut sin = Vec::with_capacity(positions * half);
        for position in 0..positions {
            for index in 0..half {
                // The reference computes the frequency and the angle in F32.
                let frequency = (1.0 / theta.powf(2.0 * index as f64 / head_dim as f64)) as f32;
                let angle = position as f32 * frequency;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (positions, half), device)?,
            sin: Tensor::from_vec(sin, (positions, half), device)?,
            positions,
        })
    }

    pub(crate) fn positions(&self) -> usize {
        self.positions
    }
}

struct FeedForward {
    gate_up: Dense,
    down: Dense,
}

impl FeedForward {
    fn load(
        vb: WeightSource,
        width: usize,
        hidden: usize,
        residual_scale: f64,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let weight =
            |name: &str, out: usize, input: usize| vb.pp(name).dense((out, input), "weight");
        let bias = |name: &str, out: usize| vb.pp(name).dense(out, "bias");
        let gate_up = Dense::new(
            vb.device(),
            precision.encoder_weights(),
            &Tensor::cat(
                &[
                    weight("gate_proj", hidden, width)?,
                    weight("up_proj", hidden, width)?,
                ],
                0,
            )?,
            Some(&Tensor::cat(
                &[bias("gate_proj", hidden)?, bias("up_proj", hidden)?],
                0,
            )?),
        )?;
        // The residual scale and the stream gauge are powers of two.
        let scale = residual_scale * precision.gauge.writer_scale();
        let down = Dense::new(
            vb.device(),
            precision.encoder_weights(),
            &(weight("down_proj", width, hidden)? * scale)?,
            Some(&(bias("down_proj", width)? * scale)?),
        )?;
        Ok(Self { gate_up, down })
    }

    fn forward(&self, rows: &Tensor) -> Result<Tensor> {
        let packed = self.gate_up.forward(rows)?;
        self.down.forward(&swiglu(&packed, DType::F32)?)
    }

    fn resident_bytes(&self) -> usize {
        self.gate_up.resident_bytes() + self.down.resident_bytes()
    }
}

struct SelfAttention {
    qkv: Dense,
    out: Dense,
    q_gain: Tensor,
    k_gain: Tensor,
    spec: QkNormRopeSpec,
    heads: usize,
    head_dim: usize,
    scale: f64,
}

impl SelfAttention {
    fn load(
        vb: WeightSource,
        config: &CohereTranscribe2EncoderConfig,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let width = config.hidden_size;
        let heads = config.num_attention_heads;
        let head_dim = width / heads;
        let weight = |name: &str| vb.pp(name).dense((width, width), "weight");
        let qkv = Dense::new(
            vb.device(),
            precision.encoder_weights(),
            &Tensor::cat(
                &[
                    weight("linear_q")?,
                    weight("linear_k")?,
                    weight("linear_v")?,
                ],
                0,
            )?,
            None,
        )?;
        let out = Dense::new(
            vb.device(),
            precision.encoder_weights(),
            &(weight("linear_out")? * precision.gauge.writer_scale())?,
            Some(&(vb.pp("linear_out").dense(width, "bias")? * precision.gauge.writer_scale())?),
        )?;
        let gain = |name: &str| -> Result<Tensor> {
            Ok(vb.pp(name).get(head_dim, "weight")?.to_dtype(DType::F32)?)
        };
        Ok(Self {
            qkv,
            out,
            q_gain: gain("q_norm")?,
            k_gain: gain("k_norm")?,
            spec: QkNormRopeSpec {
                heads,
                kv_heads: heads,
                head_dim,
                rotary_dims: head_dim,
                layout: RopeLayout::HalfSplit,
                q_offset: 0,
                q_stride: head_dim,
                k_offset: width,
                v_offset: 2 * width,
                // The q/k norms read projections, not the residual stream:
                // their epsilon is not gauged.
                eps: config.rms_norm_eps as f32,
            },
            heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    /// `rows` is `[batch * frames, width]`; `key_mask` is additive,
    /// `[batch, 1, 1, frames]`.
    fn forward(
        &self,
        rows: &Tensor,
        batch: usize,
        frames: usize,
        rope: &RopeTables,
        positions: &Tensor,
        key_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let packed = self.qkv.forward(rows)?;
        let (q, k, v) = qk_norm_rope(
            &packed,
            &self.q_gain,
            &self.k_gain,
            &rope.cos,
            &rope.sin,
            positions,
            self.spec,
        )?;
        let shape = (batch, frames, self.heads, self.head_dim);
        let q = q.reshape(shape)?.transpose(1, 2)?.contiguous()?;
        let k = k.reshape(shape)?.permute((0, 2, 3, 1))?.contiguous()?;
        let v = v.reshape(shape)?.transpose(1, 2)?.contiguous()?;
        let mut scores = (q.matmul(&k)? * self.scale)?;
        if let Some(mask) = key_mask {
            scores = scores.broadcast_add(mask)?;
        }
        let weights = candle_nn::ops::softmax_last_dim(&scores)?;
        let mixed = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((batch * frames, self.heads * self.head_dim))?;
        self.out.forward(&mixed)
    }

    fn resident_bytes(&self) -> usize {
        self.qkv.resident_bytes() + self.out.resident_bytes()
    }
}

struct ConvModule {
    pointwise1: Dense,
    /// `[width, 1, kernel]` with BatchNorm folded in.
    depthwise_weight: Tensor,
    depthwise_bias: Tensor,
    pointwise2: Dense,
    width: usize,
    padding: usize,
}

impl ConvModule {
    fn load(
        vb: WeightSource,
        config: &CohereTranscribe2EncoderConfig,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let width = config.hidden_size;
        let kernel = config.conv_kernel_size;
        let pointwise = |name: &str, out: usize, scale: f64| -> Result<Dense> {
            let vb = vb.pp(name);
            Dense::new(
                vb.device(),
                precision.encoder_weights(),
                &(vb.dense((out, width, 1), "weight")?.squeeze(2)? * scale)?,
                Some(&(vb.dense(out, "bias")? * scale)?),
            )
        };
        let norm = vb.pp("batch_norm");
        let statistic =
            |name: &str| -> Result<Tensor> { Ok(norm.get(width, name)?.to_dtype(DType::F32)?) };
        let (scale, shift) = batch_norm_affine(
            &statistic("running_mean")?,
            &statistic("running_var")?,
            BATCH_NORM_EPS,
            Some((&statistic("weight")?, &statistic("bias")?)),
        )?;
        let depthwise = vb.pp("depthwise_conv");
        let (depthwise_weight, depthwise_bias) = fold_channel_affine(
            &depthwise
                .get((width, 1, kernel), "weight")?
                .to_dtype(DType::F32)?,
            Some(&depthwise.get(width, "bias")?.to_dtype(DType::F32)?),
            &scale,
            &shift,
        )?;
        Ok(Self {
            pointwise1: pointwise("pointwise_conv1", 2 * width, 1.0)?,
            depthwise_weight,
            depthwise_bias,
            pointwise2: pointwise("pointwise_conv2", width, precision.gauge.writer_scale())?,
            width,
            padding: (kernel - 1) / 2,
        })
    }

    /// `frame_mask` is `[batch, frames, 1]`, one for valid frames.
    fn forward(
        &self,
        rows: &Tensor,
        batch: usize,
        frames: usize,
        frame_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let packed = self.pointwise1.forward(rows)?;
        let signal = packed.narrow(1, 0, self.width)?;
        let gate = candle_nn::ops::sigmoid(&packed.narrow(1, self.width, self.width)?)?;
        let mut gated = (signal * gate)?.reshape((batch, frames, self.width))?;
        if let Some(mask) = frame_mask {
            gated = gated.broadcast_mul(mask)?;
        }
        let convolved = self.depthwise(&gated)?;
        let activated = candle_nn::ops::silu(&convolved)?.reshape((batch * frames, self.width))?;
        self.pointwise2.forward(&activated)
    }

    /// The depthwise convolution over time of channels-last `gated`.
    fn depthwise(&self, gated: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(convolved) = super::metal_kernels::depthwise_conv1d_channels_last(
            gated,
            &self.depthwise_weight,
            &self.depthwise_bias,
            self.padding,
        )? {
            return Ok(convolved);
        }
        Ok(depthwise_conv1d(
            gated,
            &self.depthwise_weight,
            Some(&self.depthwise_bias),
            DepthwiseConv1dSpec::symmetric(self.padding).with_layout(ConvLayout::ChannelsLast),
        )?)
    }

    fn resident_bytes(&self) -> usize {
        self.pointwise1.resident_bytes()
            + self.pointwise2.resident_bytes()
            + (self.depthwise_weight.elem_count() + self.depthwise_bias.elem_count()) * 4
    }
}

struct Block {
    feed_forward1: FeedForward,
    attention: SelfAttention,
    conv: ConvModule,
    feed_forward2: FeedForward,
    /// F32 gains of the four pre-norms, in block order.
    gains: [Tensor; 4],
}

impl Block {
    fn load(
        vb: WeightSource,
        config: &CohereTranscribe2EncoderConfig,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let width = config.hidden_size;
        let gain = |name: &str| -> Result<Tensor> {
            Ok(vb.pp(name).get(width, "weight")?.to_dtype(DType::F32)?)
        };
        let feed_forward = |name: &str| {
            FeedForward::load(
                vb.pp(name),
                width,
                config.intermediate_size,
                config.feed_forward_residual_scale,
                precision,
            )
        };
        Ok(Self {
            feed_forward1: feed_forward("feed_forward1")?,
            attention: SelfAttention::load(vb.pp("self_attn"), config, precision)?,
            conv: ConvModule::load(vb.pp("conv"), config, precision)?,
            feed_forward2: feed_forward("feed_forward2")?,
            gains: [
                gain("norm_feed_forward1")?,
                gain("norm_self_att")?,
                gain("norm_conv")?,
                gain("norm_feed_forward2")?,
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        stream: &Tensor,
        eps: f32,
        batch: usize,
        frames: usize,
        rope: &RopeTables,
        positions: &Tensor,
        masks: Option<&PaddingMasks>,
    ) -> Result<Tensor> {
        let normed = rms_norm(stream, &self.gains[0], eps, DType::F32)?;
        let stream = (stream + self.feed_forward1.forward(&normed)?)?;
        let normed = rms_norm(&stream, &self.gains[1], eps, DType::F32)?;
        let stream = (&stream
            + self.attention.forward(
                &normed,
                batch,
                frames,
                rope,
                positions,
                masks.map(|masks| &masks.keys),
            )?)?;
        let normed = rms_norm(&stream, &self.gains[2], eps, DType::F32)?;
        let stream = (&stream
            + self
                .conv
                .forward(&normed, batch, frames, masks.map(|masks| &masks.frames))?)?;
        let normed = rms_norm(&stream, &self.gains[3], eps, DType::F32)?;
        Ok((&stream + self.feed_forward2.forward(&normed)?)?)
    }

    fn resident_bytes(&self) -> usize {
        self.feed_forward1.resident_bytes()
            + self.attention.resident_bytes()
            + self.conv.resident_bytes()
            + self.feed_forward2.resident_bytes()
    }
}

/// The masks of a padded batch.
struct PaddingMasks {
    /// Additive, `[batch, 1, 1, frames]`: zero for valid keys, `-inf` for
    /// padded ones.
    keys: Tensor,
    /// `[batch, frames, 1]`: one for valid frames.
    frames: Tensor,
}

impl PaddingMasks {
    fn new(lengths: &[usize], frames: usize, device: &Device) -> Result<Option<Self>> {
        if lengths.iter().all(|length| *length == frames) {
            return Ok(None);
        }
        let batch = lengths.len();
        let mut keys = vec![0.0_f32; batch * frames];
        let mut valid = vec![1.0_f32; batch * frames];
        for (row, length) in lengths.iter().enumerate() {
            keys[row * frames + length..(row + 1) * frames].fill(f32::NEG_INFINITY);
            valid[row * frames + length..(row + 1) * frames].fill(0.0);
        }
        Ok(Some(Self {
            keys: Tensor::from_vec(keys, (batch, 1, 1, frames), device)?,
            frames: Tensor::from_vec(valid, (batch, frames, 1), device)?,
        }))
    }
}

struct Subsampling {
    conv0_weight: Tensor,
    conv0_bias: Tensor,
    /// The two depthwise + pointwise stages.
    stages: Vec<(Tensor, Tensor, Dense)>,
    out: Dense,
    channels: usize,
}

impl Subsampling {
    fn load(
        vb: WeightSource,
        config: &CohereTranscribe2Config,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let encoder = &config.encoder_config;
        let channels = encoder.subsampling_conv_channels;
        let kernel = encoder.subsampling_conv_kernel_size;
        let conv = vb.pp("conv");
        let f32 = |tensor: Tensor| tensor.to_dtype(DType::F32);
        let mut stages = Vec::new();
        for (depthwise, pointwise) in [(2, 3), (5, 6)] {
            let depthwise = conv.pp(depthwise.to_string());
            let pointwise = conv.pp(pointwise.to_string());
            stages.push((
                f32(depthwise.get((channels, 1, kernel, kernel), "weight")?)?,
                f32(depthwise.get(channels, "bias")?)?,
                Dense::new(
                    vb.device(),
                    precision.encoder_weights(),
                    &pointwise
                        .dense((channels, channels, 1, 1), "weight")?
                        .reshape((channels, channels))?,
                    Some(&pointwise.dense(channels, "bias")?),
                )?,
            ));
        }
        let flat = channels * config.subsampled_mel_bins();
        let out = vb.pp("out");
        Ok(Self {
            conv0_weight: f32(conv.pp("0").get((channels, 1, kernel, kernel), "weight")?)?,
            conv0_bias: f32(conv.pp("0").get(channels, "bias")?)?.reshape((1, channels, 1, 1))?,
            stages,
            out: Dense::new(
                vb.device(),
                precision.encoder_weights(),
                &(out.dense((encoder.hidden_size, flat), "weight")?
                    * precision.gauge.writer_scale())?,
                Some(&(out.dense(encoder.hidden_size, "bias")? * precision.gauge.writer_scale())?),
            )?,
            channels,
        })
    }

    /// `[batch, 1, time, 1]`, one below each row's length; `None` when no
    /// row is shorter than `time`.
    fn time_mask(lengths: &[usize], time: usize, device: &Device) -> Result<Option<Tensor>> {
        if lengths.iter().all(|length| *length >= time) {
            return Ok(None);
        }
        let batch = lengths.len();
        let mut mask = vec![0.0_f32; batch * time];
        for (row, length) in lengths.iter().enumerate() {
            mask[row * time..row * time + (*length).min(time)].fill(1.0);
        }
        Ok(Some(Tensor::from_vec(mask, (batch, 1, time, 1), device)?))
    }

    /// `features` is `[batch, frames, bins]` with zeros past each row's
    /// `lengths`; returns `[batch, frames', width]` and each row's frames.
    fn forward(&self, features: &Tensor, lengths: &[usize]) -> Result<(Tensor, Vec<usize>)> {
        let device = features.device();
        let (batch, _, _) = features.dims3()?;
        let halve = |lengths: &[usize]| -> Vec<usize> {
            lengths
                .iter()
                .map(|length| {
                    if *length == 0 {
                        0
                    } else {
                        (length - 1) / 2 + 1
                    }
                })
                .collect()
        };
        let masked = |hidden: Tensor, lengths: &[usize]| -> Result<Tensor> {
            match Self::time_mask(lengths, hidden.dim(2)?, device)? {
                Some(mask) => Ok(hidden.broadcast_mul(&mask)?),
                None => Ok(hidden),
            }
        };
        let mut lengths = halve(lengths);
        let hidden = self.stem(features)?;
        let mut hidden = candle_nn::ops::silu(&masked(hidden, &lengths)?)?;
        for (depthwise_weight, depthwise_bias, pointwise) in &self.stages {
            lengths = halve(&lengths);
            let convolved = Self::depthwise(&hidden, depthwise_weight, depthwise_bias)?;
            let (_, _, time, bins) = convolved.dims4()?;
            // The pointwise convolution as a linear over channel-last rows.
            let rows = convolved
                .permute((0, 2, 3, 1))?
                .reshape((batch * time * bins, self.channels))?;
            let mixed = pointwise
                .forward(&rows)?
                .reshape((batch, time, bins, self.channels))?
                .permute((0, 3, 1, 2))?;
            hidden = candle_nn::ops::silu(&masked(mixed, &lengths)?)?;
        }
        let (_, _, time, bins) = hidden.dims4()?;
        let rows = hidden
            .transpose(1, 2)?
            .reshape((batch * time, self.channels * bins))?;
        let width = self.out.out_features();
        Ok((
            self.out.forward(&rows)?.reshape((batch, time, width))?,
            lengths,
        ))
    }

    /// The stride-2 stem convolution of `[batch, frames, bins]`, with its
    /// bias: `[batch, channels, frames / 2, bins / 2]`.
    fn stem(&self, features: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(hidden) = super::metal_kernels::stem_conv2d(
            features,
            &self.conv0_weight,
            &self.conv0_bias.flatten_all()?,
            2,
            1,
        )? {
            return Ok(hidden);
        }
        Ok(features
            .unsqueeze(1)?
            .conv2d(&self.conv0_weight, 1, 2, 1, 1)?
            .broadcast_add(&self.conv0_bias)?)
    }

    /// One stride-2 depthwise stage.
    fn depthwise(hidden: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(convolved) = super::metal_kernels::depthwise_conv2d(hidden, weight, bias, 2, 1)?
        {
            return Ok(convolved);
        }
        Ok(depthwise_conv2d(
            hidden,
            weight,
            Some(bias),
            DepthwiseConv2dSpec {
                padding: 1,
                stride: 2,
            },
        )?)
    }

    fn resident_bytes(&self) -> usize {
        let stages: usize = self
            .stages
            .iter()
            .map(|(weight, bias, pointwise)| {
                (weight.elem_count() + bias.elem_count()) * 4 + pointwise.resident_bytes()
            })
            .sum();
        (self.conv0_weight.elem_count() + self.conv0_bias.elem_count()) * 4
            + stages
            + self.out.resident_bytes()
    }
}

/// What one encoder pass returns.
pub(crate) struct EncoderOutput {
    /// `[rows, frames, width]` after the final norm, F32. Frames past a
    /// row's own count are not meaningful.
    pub(crate) hidden: Tensor,
    /// Each row's encoder frames.
    pub(crate) frames: Vec<usize>,
    /// The residual stream after each requested block, `[rows, frames,
    /// width]`, before the final norm, in the order requested.
    pub(crate) taps: Vec<Tensor>,
}

pub(crate) struct Encoder {
    subsampling: Subsampling,
    blocks: Vec<Block>,
    final_gain: Tensor,
    rope: RopeTables,
    head_dim: usize,
    theta: f64,
    eps: f32,
    width: usize,
    bins: usize,
    /// Passes run with the steps between their products fused ([`fused`]).
    fused: bool,
    device: Device,
}

impl Encoder {
    /// Loads from a builder rooted at the file's top level.
    pub(crate) fn load(
        config: &CohereTranscribe2Config,
        vb: WeightSource,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let encoder = &config.encoder_config;
        let device = vb.device().clone();
        let subsampling = Subsampling::load(vb.pp(SUBSAMPLING_PREFIX), config, precision)?;
        let root = vb.pp(ENCODER_PREFIX);
        let mut blocks = Vec::with_capacity(encoder.num_hidden_layers);
        for layer in 0..encoder.num_hidden_layers {
            blocks.push(Block::load(
                root.pp("layers").pp(layer.to_string()),
                encoder,
                precision,
            )?);
        }
        let head_dim = config.encoder_head_dim();
        let theta = encoder.rope_parameters.rope_theta;
        // Every projection is in the one form.
        let fused = fused::requested()
            && subsampling.out.takes_bf16_rows()
            && conformer_step::prepare(&device);
        Ok(Self {
            subsampling,
            blocks,
            final_gain: root
                .pp("final_norm")
                .get(encoder.hidden_size, "weight")?
                .to_dtype(DType::F32)?,
            rope: RopeTables::new(head_dim, theta, ROPE_TABLE_POSITIONS, &device)?,
            head_dim,
            theta,
            eps: precision.gauge.stream_eps(encoder.rms_norm_eps),
            width: encoder.hidden_size,
            bins: encoder.num_mel_bins,
            fused,
            device,
        })
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn blocks(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.subsampling.resident_bytes()
            + self.blocks.iter().map(Block::resident_bytes).sum::<usize>()
    }

    /// The zero-padded feature batch `[rows, longest, bins]` on the
    /// encoder's device.
    fn feature_batch(&self, rows: &[&CohereTranscribe2Features]) -> Result<(Tensor, Vec<usize>)> {
        let longest = rows.iter().map(|row| row.frames).max().unwrap_or(0);
        if rows.is_empty() || longest == 0 {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 encoder needs at least one frame".into(),
            ));
        }
        let mut values = vec![0.0_f32; rows.len() * longest * self.bins];
        for (index, row) in rows.iter().enumerate() {
            if row.bins != self.bins || row.mel.len() != row.frames * row.bins || row.frames == 0 {
                return Err(Error::InvalidInput(format!(
                    "Cohere Transcribe 2 encoder takes {}-bin features, got {} bins and {} frames",
                    self.bins, row.bins, row.frames
                )));
            }
            let start = index * longest * self.bins;
            values[start..start + row.mel.len()].copy_from_slice(&row.mel);
        }
        Ok((
            Tensor::from_vec(values, (rows.len(), longest, self.bins), &self.device)?,
            rows.iter().map(|row| row.frames).collect(),
        ))
    }

    /// Encodes `rows` in one padded pass. `taps` names the blocks
    /// (zero-based) whose output stream is returned.
    pub(crate) fn encode(
        &self,
        rows: &[&CohereTranscribe2Features],
        taps: &[usize],
    ) -> Result<EncoderOutput> {
        if let Some(tap) = taps.iter().find(|tap| **tap >= self.blocks.len()) {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 encoder has no block {tap}"
            )));
        }
        let (features, mel_lengths) = self.feature_batch(rows)?;
        let (hidden, frames) = if self.fused {
            self.subsampling.forward_fused(&features, &mel_lengths)?
        } else {
            self.subsampling.forward(&features, &mel_lengths)?
        };
        let (batch, time, _) = hidden.dims3()?;
        let masks = PaddingMasks::new(&frames, time, &self.device)?;
        let grown;
        let rope = if time <= self.rope.positions() {
            &self.rope
        } else {
            grown = RopeTables::new(self.head_dim, self.theta, time, &self.device)?;
            &grown
        };
        let positions = Tensor::from_vec(
            (0..batch).flat_map(|_| 0..time as u32).collect::<Vec<_>>(),
            batch * time,
            &self.device,
        )?;
        let mut stream = hidden.reshape((batch * time, self.width))?;
        if self.fused {
            return self.encode_fused(stream, frames, time, rope, &positions, masks.as_ref(), taps);
        }
        let mut tapped = vec![None; taps.len()];
        for (index, block) in self.blocks.iter().enumerate() {
            stream = block.forward(
                &stream,
                self.eps,
                batch,
                time,
                rope,
                &positions,
                masks.as_ref(),
            )?;
            for (slot, tap) in tapped.iter_mut().zip(taps) {
                if *tap == index {
                    *slot = Some(stream.reshape((batch, time, self.width))?);
                }
            }
        }
        let hidden = rms_norm(&stream, &self.final_gain, self.eps, DType::F32)?
            .reshape((batch, time, self.width))?;
        Ok(EncoderOutput {
            hidden,
            frames,
            taps: tapped
                .into_iter()
                .map(|tap| tap.expect("every requested tap is a block"))
                .collect(),
        })
    }
}
