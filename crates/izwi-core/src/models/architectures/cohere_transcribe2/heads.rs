//! Cohere Transcribe 2's two timestamp heads, which read the encoder's
//! residual stream after two of its blocks (before the final norm).
//!
//! * The CTC head: one linear from the stream after block
//!   `word_timestamp_layer` to the alignment vocabulary and its blank, one
//!   frame per 80 ms.
//! * The word boundary head, per 10 ms mel frame: a projection of the
//!   stream after block `word_boundary_layer`, repeated over the eight mel
//!   frames of each encoder frame with a learned offset each, plus a
//!   convolution (k = 5) of the mel features; then residual blocks of
//!   GroupNorm (one group), dilated convolution, GELU and a pointwise
//!   convolution; then a start and an end logit.
//!
//! Both are kept in F32 on every backend, as the reference keeps them. They
//! read the raw stream, so their input weights are divided by the stream
//! gauge.

use candle_core::{DType, Tensor, D};

use crate::error::{Error, Result};

use super::checkpoint::{ctc_head_prefix, BOUNDARY_HEAD_PREFIX};
use super::config::CohereTranscribe2Config;
use super::frontend::CohereTranscribe2Features;
use super::linear::{Dense, WeightSource};
use super::precision::{LoadPrecision, WeightForm};

/// `nn.GroupNorm`'s default epsilon.
const GROUP_NORM_EPS: f64 = 1e-5;

struct BoundaryBlock {
    /// `[1, channels, 1]`.
    gain: Tensor,
    shift: Tensor,
    /// `[channels, channels, kernel]`.
    conv_weight: Tensor,
    conv_bias: Tensor,
    dilation: usize,
    pointwise: Dense,
}

pub(crate) struct AlignmentHeads {
    ctc: Dense,
    ctc_layer: usize,
    boundary_layer: usize,
    encoder_projection: Dense,
    /// `[1, subsampling, channels]`.
    subframe: Tensor,
    /// `[channels, mel bins, 5]`.
    mel_weight: Tensor,
    mel_bias: Tensor,
    blocks: Vec<BoundaryBlock>,
    classifier: Dense,
    channels: usize,
    subsampling: usize,
    classes: usize,
    resident_bytes: usize,
}

impl AlignmentHeads {
    /// Loads from a builder rooted at the file's top level.
    pub(crate) fn load(
        config: &CohereTranscribe2Config,
        vb: &WeightSource,
        precision: LoadPrecision,
    ) -> Result<Self> {
        let heads = &config.alignment_head_config;
        let encoder = &config.encoder_config;
        let width = encoder.hidden_size;
        let channels = heads.hidden_size;
        let device = vb.device().clone();
        let reader = precision.gauge.reader_scale();
        let mut resident = 0usize;
        let mut plain = |tensor: Tensor| -> Result<Tensor> {
            resident += tensor.elem_count() * 4;
            Ok(tensor.to_dtype(DType::F32)?)
        };
        let column = |tensor: Tensor| -> Result<Tensor> { Ok(tensor.reshape((1, (), 1))?) };

        let ctc = vb.pp(ctc_head_prefix(config));
        let ctc = Dense::new(
            &device,
            WeightForm::F32,
            &(ctc
                .get((heads.vocab_size, width, 1), "weight")?
                .squeeze(2)?
                * reader)?,
            Some(&ctc.get(heads.vocab_size, "bias")?),
        )?;
        let boundary = vb.pp(BOUNDARY_HEAD_PREFIX);
        let projection = boundary.pp("enc_proj");
        let encoder_projection = Dense::new(
            &device,
            WeightForm::F32,
            &(projection.get((channels, width), "weight")? * reader)?,
            Some(&projection.get(channels, "bias")?),
        )?;
        let subframe =
            plain(boundary.get((encoder.subsampling_factor, channels), "sub")?)?.unsqueeze(0)?;
        let mel = boundary.pp("mel_proj");
        let mel_weight = plain(mel.get((channels, encoder.num_mel_bins, 5), "weight")?)?;
        let mel_bias = column(plain(mel.get(channels, "bias")?)?)?;
        let mut blocks = Vec::with_capacity(heads.word_boundary_dilations.len());
        for (index, dilation) in heads.word_boundary_dilations.iter().copied().enumerate() {
            let block = boundary.pp("blocks").pp(index.to_string());
            let norm = block.pp("norm");
            let conv = block.pp("conv");
            let pointwise = block.pp("pw");
            blocks.push(BoundaryBlock {
                gain: column(plain(norm.get(channels, "weight")?)?)?,
                shift: column(plain(norm.get(channels, "bias")?)?)?,
                conv_weight: plain(conv.get((channels, channels, heads.kernel_size), "weight")?)?,
                conv_bias: column(plain(conv.get(channels, "bias")?)?)?,
                dilation,
                pointwise: Dense::new(
                    &device,
                    WeightForm::F32,
                    &pointwise
                        .get((channels, channels, 1), "weight")?
                        .squeeze(2)?,
                    Some(&pointwise.get(channels, "bias")?),
                )?,
            });
        }
        let out = boundary.pp("out");
        let classifier = Dense::new(
            &device,
            WeightForm::F32,
            &out.get((2, channels, 1), "weight")?.squeeze(2)?,
            Some(&out.get(2, "bias")?),
        )?;
        let resident_bytes = resident
            + ctc.resident_bytes()
            + encoder_projection.resident_bytes()
            + classifier.resident_bytes()
            + blocks
                .iter()
                .map(|block| block.pointwise.resident_bytes())
                .sum::<usize>();
        Ok(Self {
            ctc,
            ctc_layer: heads.word_timestamp_layer,
            boundary_layer: heads.word_boundary_layer,
            encoder_projection,
            subframe,
            mel_weight,
            mel_bias,
            blocks,
            classifier,
            channels,
            subsampling: encoder.subsampling_factor,
            classes: heads.vocab_size,
            resident_bytes,
        })
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// The encoder blocks (zero-based) whose output stream the heads read:
    /// the CTC head's, then the boundary head's.
    pub(crate) fn taps(&self) -> [usize; 2] {
        [self.ctc_layer, self.boundary_layer]
    }

    /// Classes of the CTC head, the blank (the last) included.
    pub(crate) fn classes(&self) -> usize {
        self.classes
    }

    /// Mel frames per encoder frame.
    pub(crate) fn subsampling(&self) -> usize {
        self.subsampling
    }

    /// Log-probabilities of `columns` of the CTC head on one row's stream
    /// `[frames, width]`: row-major `[frames, columns.len()]` on the host.
    pub(crate) fn ctc_log_probs(&self, stream: &Tensor, columns: &[u32]) -> Result<Vec<f32>> {
        if let Some(column) = columns
            .iter()
            .find(|column| **column as usize >= self.classes)
        {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 CTC head has no class {column}"
            )));
        }
        let log_probs = candle_nn::ops::log_softmax(&self.ctc.forward(stream)?, D::Minus1)?;
        let columns = Tensor::from_slice(columns, columns.len(), stream.device())?;
        Ok(log_probs
            .index_select(&columns, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    }

    /// The word-start and word-end logits of each mel frame of one row,
    /// from its stream `[frames, width]` and its features.
    pub(crate) fn boundary_logits(
        &self,
        stream: &Tensor,
        features: &CohereTranscribe2Features,
    ) -> Result<Vec<[f32; 2]>> {
        let device = stream.device();
        let mel_frames = features.frames;
        let (frames, _) = stream.dims2()?;
        // Each encoder frame's projection on its mel frames, with a learned
        // offset per sub-frame, padded or cut to the mel length.
        let projected = self
            .encoder_projection
            .forward(stream)?
            .unsqueeze(1)?
            .broadcast_add(&self.subframe)?
            .reshape((frames * self.subsampling, self.channels))?;
        let covered = frames * self.subsampling;
        let projected = if covered < mel_frames {
            let padding = Tensor::zeros((mel_frames - covered, self.channels), DType::F32, device)?;
            Tensor::cat(&[&projected, &padding], 0)?
        } else {
            projected.narrow(0, 0, mel_frames)?
        };
        let channels_first =
            |rows: &Tensor| -> Result<Tensor> { Ok(rows.t()?.contiguous()?.unsqueeze(0)?) };
        let rows =
            |hidden: &Tensor| -> Result<Tensor> { Ok(hidden.squeeze(0)?.t()?.contiguous()?) };
        let mel = Tensor::from_slice(&features.mel, (mel_frames, features.bins), device)?;
        let mut hidden = (channels_first(&projected)?
            + channels_first(&mel)?
                .conv1d(&self.mel_weight, 2, 1, 1, 1)?
                .broadcast_add(&self.mel_bias)?)?;
        for block in &self.blocks {
            // GroupNorm with one group: over every channel and frame.
            let centred = hidden.broadcast_sub(&hidden.mean_all()?)?;
            let variance = centred.sqr()?.mean_all()?;
            let normed = centred
                .broadcast_div(&(variance + GROUP_NORM_EPS)?.sqrt()?)?
                .broadcast_mul(&block.gain)?
                .broadcast_add(&block.shift)?;
            let kernel = block.conv_weight.dim(2)?;
            let convolved = normed
                .conv1d(
                    &block.conv_weight,
                    block.dilation * (kernel / 2),
                    1,
                    block.dilation,
                    1,
                )?
                .broadcast_add(&block.conv_bias)?
                .gelu_erf()?;
            let update = channels_first(&block.pointwise.forward(&rows(&convolved)?)?)?;
            hidden = (hidden + update)?;
        }
        let logits = self
            .classifier
            .forward(&rows(&hidden)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(logits
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect())
    }
}
