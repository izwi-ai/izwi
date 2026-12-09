//! Cohere Transcribe 2's published configuration: `config.json` (encoder,
//! decoder and alignment-head geometry), `processor_config.json` (front end,
//! prompt slots, word-boundary settings) and `generation_config.json`.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};

/// `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2Config {
    #[serde(default)]
    pub model_type: Option<String>,
    pub encoder_config: CohereTranscribe2EncoderConfig,
    pub decoder_config: CohereTranscribe2DecoderConfig,
    pub alignment_head_config: CohereTranscribe2AlignmentHeadConfig,
    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub decoder_start_token_id: u32,
    #[serde(default)]
    pub dtype: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2RopeParameters {
    pub rope_theta: f64,
    #[serde(default)]
    pub rope_type: Option<String>,
}

/// `encoder_config`: the Conformer encoder.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "yes")]
    pub mlp_bias: bool,
    pub rms_norm_eps: f64,
    pub rope_parameters: CohereTranscribe2RopeParameters,
    #[serde(default = "yes")]
    pub convolution_bias: bool,
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub num_mel_bins: usize,
    #[serde(default = "yes")]
    pub attention_output_bias: bool,
    #[serde(default = "half")]
    pub feed_forward_residual_scale: f64,
    #[serde(default = "yes")]
    pub qk_norm: bool,
    #[serde(default)]
    pub subsampling_act: Option<String>,
}

/// `decoder_config`: the Transformer decoder.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub hidden_act: Option<String>,
    pub rms_norm_eps: f64,
    pub rope_parameters: CohereTranscribe2RopeParameters,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    pub max_position_embeddings: usize,
    pub encoder_hidden_size: usize,
}

/// `alignment_head_config`: the word timestamp (CTC) head and the word
/// boundary head.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2AlignmentHeadConfig {
    /// The encoder block whose output the CTC head reads (zero-based).
    pub word_timestamp_layer: usize,
    /// CTC classes; the blank is the last one.
    pub vocab_size: usize,
    /// The encoder block whose output the boundary head reads.
    pub word_boundary_layer: usize,
    pub hidden_size: usize,
    pub kernel_size: usize,
    pub word_boundary_dilations: Vec<usize>,
}

fn yes() -> bool {
    true
}
fn half() -> f64 {
    0.5
}

impl CohereTranscribe2Config {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let raw = fs::read_to_string(&path).map_err(|error| {
            Error::ModelNotFound(format!(
                "Missing Cohere Transcribe 2 config {}: {error}",
                path.display()
            ))
        })?;
        Self::from_json(&raw)
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(raw).map_err(|error| {
            Error::ModelLoadError(format!("Invalid Cohere Transcribe 2 config.json: {error}"))
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Reject a config this loader does not implement, before any weight is
    /// read.
    pub fn validate(&self) -> Result<()> {
        let fail = |reason: String| {
            Err(Error::ModelLoadError(format!(
                "Cohere Transcribe 2 config: {reason}"
            )))
        };
        if let Some(model_type) = self.model_type.as_deref() {
            if model_type != "cohere_asr_v2" {
                return fail(format!("unsupported model_type {model_type:?}"));
            }
        }
        let encoder = &self.encoder_config;
        let decoder = &self.decoder_config;
        let heads = &self.alignment_head_config;
        if encoder.num_attention_heads == 0
            || !encoder
                .hidden_size
                .is_multiple_of(encoder.num_attention_heads)
            || !(encoder.hidden_size / encoder.num_attention_heads).is_multiple_of(2)
        {
            return fail("encoder width is not divisible into even heads".into());
        }
        if encoder.attention_bias || !encoder.attention_output_bias {
            return fail("unsupported encoder attention bias layout".into());
        }
        if !encoder.mlp_bias || !encoder.convolution_bias || !encoder.qk_norm {
            return fail("unsupported encoder block layout".into());
        }
        if encoder.feed_forward_residual_scale != 0.5 {
            return fail(format!(
                "unsupported feed-forward residual scale {}",
                encoder.feed_forward_residual_scale
            ));
        }
        for activation in [
            &encoder.hidden_act,
            &encoder.subsampling_act,
            &decoder.hidden_act,
        ] {
            if activation.as_deref().is_some_and(|name| name != "silu") {
                return fail(format!("unsupported activation {activation:?}"));
            }
        }
        if encoder.subsampling_factor != 8
            || encoder.subsampling_conv_kernel_size != 3
            || encoder.subsampling_conv_stride != 2
        {
            return fail("unsupported subsampling geometry".into());
        }
        if encoder.num_mel_bins == 0 || !encoder.num_mel_bins.is_multiple_of(8) {
            return fail("mel bins must be a positive multiple of 8".into());
        }
        if encoder.conv_kernel_size.is_multiple_of(2) {
            return fail("the convolution module needs an odd kernel".into());
        }
        if decoder.encoder_hidden_size != encoder.hidden_size {
            return fail(format!(
                "decoder expects encoder width {}, the encoder has {}",
                decoder.encoder_hidden_size, encoder.hidden_size
            ));
        }
        if decoder.attention_bias || decoder.mlp_bias {
            return fail("unsupported decoder bias layout".into());
        }
        if decoder.num_key_value_heads == 0
            || !decoder
                .num_attention_heads
                .is_multiple_of(decoder.num_key_value_heads)
            || decoder.num_attention_heads * decoder.head_dim != decoder.hidden_size
            || !decoder.head_dim.is_multiple_of(2)
        {
            return fail("unsupported decoder attention geometry".into());
        }
        if !self.tie_word_embeddings {
            return fail("the output head must be tied to the token table".into());
        }
        if decoder.vocab_size != self.vocab_size || decoder.vocab_size == 0 {
            return fail("decoder vocabulary differs from the model's".into());
        }
        for rope in [&encoder.rope_parameters, &decoder.rope_parameters] {
            if rope
                .rope_type
                .as_deref()
                .is_some_and(|kind| kind != "default")
            {
                return fail(format!("unsupported rope_type {:?}", rope.rope_type));
            }
            if !rope.rope_theta.is_finite() || rope.rope_theta <= 0.0 {
                return fail("rope_theta must be finite and positive".into());
            }
        }
        for (name, eps) in [
            ("encoder", encoder.rms_norm_eps),
            ("decoder", decoder.rms_norm_eps),
        ] {
            if !eps.is_finite() || eps <= 0.0 {
                return fail(format!("{name} rms_norm_eps must be positive"));
            }
        }
        for (name, id) in [
            ("pad_token_id", self.pad_token_id),
            ("bos_token_id", self.bos_token_id),
            ("eos_token_id", self.eos_token_id),
            ("decoder_start_token_id", self.decoder_start_token_id),
        ] {
            if id as usize >= self.vocab_size {
                return fail(format!("{name} {id} is outside the vocabulary"));
            }
        }
        if heads.word_timestamp_layer >= encoder.num_hidden_layers
            || heads.word_boundary_layer >= encoder.num_hidden_layers
        {
            return fail("an alignment head reads a block the encoder does not have".into());
        }
        if heads.vocab_size < 2 || heads.kernel_size.is_multiple_of(2) || heads.hidden_size == 0 {
            return fail("unsupported alignment head geometry".into());
        }
        if heads.word_boundary_dilations.is_empty() {
            return fail("the word boundary head has no blocks".into());
        }
        Ok(())
    }

    pub fn encoder_head_dim(&self) -> usize {
        self.encoder_config.hidden_size / self.encoder_config.num_attention_heads
    }

    /// Mel bins left after the three stride-2 stages.
    pub fn subsampled_mel_bins(&self) -> usize {
        self.encoder_config.num_mel_bins / self.encoder_config.subsampling_factor
    }

    /// The blank class of the CTC head.
    pub fn ctc_blank_id(&self) -> u32 {
        (self.alignment_head_config.vocab_size - 1) as u32
    }
}

/// Encoder frames a clip of `mel_frames` produces: three `k=3, s=2, p=1`
/// stages.
pub fn cohere_transcribe2_encoder_frames(mel_frames: usize) -> usize {
    let mut frames = mel_frames;
    for _ in 0..3 {
        // floor((n + 2 - 3) / 2) + 1, with n = 0 giving 0 upstream's floor
        // of -0.5 + 1.
        frames = if frames == 0 { 0 } else { (frames - 1) / 2 + 1 };
    }
    frames
}

/// `processor_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2ProcessorConfig {
    pub feature_extractor: CohereTranscribe2FeatureExtractorConfig,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_boundary_window")]
    pub word_boundary_window_frames: usize,
    #[serde(default = "default_boundary_penalty")]
    pub word_boundary_penalty: f64,
    #[serde(default = "default_boundary_min_duration")]
    pub word_boundary_min_duration_frames: usize,
    pub prompt_template: Vec<String>,
    pub prompt_slots: CohereTranscribe2PromptSlots,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2FeatureExtractorConfig {
    pub feature_size: usize,
    pub sampling_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemphasis: f64,
    #[serde(default)]
    pub dither: f64,
    #[serde(default = "default_max_clip")]
    pub max_audio_clip_s: f64,
    #[serde(default = "default_overlap")]
    pub overlap_chunk_second: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2PromptSlots {
    pub language: CohereTranscribe2LanguageSlot,
    pub transcript_mode: CohereTranscribe2ModeSlot,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2LanguageSlot {
    pub values: Vec<String>,
    /// The token content (without `<|` and `|>`) that asks the model to
    /// detect the language.
    pub auto: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2ModeSlot {
    pub values: Vec<String>,
    pub default: String,
}

fn default_subsampling_factor() -> usize {
    8
}
fn default_boundary_window() -> usize {
    48
}
fn default_boundary_penalty() -> f64 {
    0.05
}
fn default_boundary_min_duration() -> usize {
    6
}
fn default_max_clip() -> f64 {
    35.0
}
fn default_overlap() -> f64 {
    5.0
}

impl CohereTranscribe2ProcessorConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("processor_config.json");
        let raw = fs::read_to_string(&path).map_err(|error| {
            Error::ModelNotFound(format!(
                "Missing Cohere Transcribe 2 processor config {}: {error}",
                path.display()
            ))
        })?;
        Self::from_json(&raw)
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(raw).map_err(|error| {
            Error::ModelLoadError(format!(
                "Invalid Cohere Transcribe 2 processor_config.json: {error}"
            ))
        })?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        let fail = |reason: String| {
            Err(Error::ModelLoadError(format!(
                "Cohere Transcribe 2 processor config: {reason}"
            )))
        };
        let extractor = &self.feature_extractor;
        if extractor.sampling_rate != 16_000 {
            return fail(format!(
                "unsupported sampling rate {}",
                extractor.sampling_rate
            ));
        }
        if extractor.n_fft == 0
            || extractor.win_length == 0
            || extractor.win_length > extractor.n_fft
            || extractor.hop_length == 0
            || extractor.feature_size == 0
        {
            return fail("unsupported STFT geometry".into());
        }
        if self.subsampling_factor != 8 {
            return fail(format!(
                "unsupported subsampling factor {}",
                self.subsampling_factor
            ));
        }
        // The prompt is the fixed six-token template; a different template
        // is a different prompt contract.
        let expected = [
            "\u{2581}",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|{transcript_mode}|>",
            "<|{language}|>",
        ];
        if self.prompt_template != expected {
            return fail(format!(
                "unsupported prompt template {:?}",
                self.prompt_template
            ));
        }
        if self.prompt_slots.language.values.is_empty() {
            return fail("the prompt lists no languages".into());
        }
        let modes = &self.prompt_slots.transcript_mode;
        if !modes.values.iter().any(|mode| mode == "verbatim")
            || !modes.values.iter().any(|mode| mode == "clean")
            || !modes.values.contains(&modes.default)
        {
            return fail("the prompt needs the verbatim and clean transcript modes".into());
        }
        Ok(())
    }
}

/// `generation_config.json`: only the decode budget is read.
#[derive(Debug, Clone, Deserialize)]
pub struct CohereTranscribe2GenerationConfig {
    /// Decoder positions including the six prompt tokens.
    #[serde(default = "default_max_length")]
    pub max_length: usize,
}

fn default_max_length() -> usize {
    512
}

impl CohereTranscribe2GenerationConfig {
    /// A missing file means the published default.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("generation_config.json");
        match fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str(&raw).map_err(|error| {
                Error::ModelLoadError(format!(
                    "Invalid Cohere Transcribe 2 generation_config.json: {error}"
                ))
            }),
            Err(_) => Ok(Self {
                max_length: default_max_length(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/full/config.json");
    const NANO: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/nano/config.json");
    const PROCESSOR: &str =
        include_str!("../../../../tests/fixtures/cohere_transcribe2/nano/processor_config.json");

    #[test]
    fn the_published_configs_parse() {
        let full = CohereTranscribe2Config::from_json(FULL).unwrap();
        assert_eq!(full.encoder_config.num_hidden_layers, 48);
        assert_eq!(full.encoder_config.hidden_size, 1280);
        assert_eq!(full.encoder_head_dim(), 160);
        assert_eq!(full.decoder_config.num_hidden_layers, 8);
        assert_eq!(full.alignment_head_config.word_boundary_layer, 24);
        assert_eq!(full.encoder_config.rms_norm_eps, 1e-6 / 4096.0);

        let nano = CohereTranscribe2Config::from_json(NANO).unwrap();
        assert_eq!(nano.encoder_config.num_hidden_layers, 24);
        assert_eq!(nano.encoder_head_dim(), 96);
        assert_eq!(nano.decoder_config.num_hidden_layers, 4);
        assert_eq!(nano.alignment_head_config.word_boundary_layer, 18);
        assert_eq!(nano.ctc_blank_id(), 14_964);
        assert_eq!(nano.subsampled_mel_bins(), 16);
        assert_eq!(nano.decoder_start_token_id, 13_764);
        assert_eq!(nano.eos_token_id, 3);
    }

    #[test]
    fn the_published_processor_config_parses() {
        let processor = CohereTranscribe2ProcessorConfig::from_json(PROCESSOR).unwrap();
        assert_eq!(processor.feature_extractor.n_fft, 512);
        assert_eq!(processor.feature_extractor.win_length, 400);
        assert_eq!(processor.prompt_slots.language.values.len(), 14);
        assert_eq!(processor.prompt_slots.language.auto, "unklang");
        assert_eq!(processor.word_boundary_window_frames, 48);
    }

    #[test]
    fn an_unsupported_layout_is_refused_by_name() {
        let mut raw: serde_json::Value = serde_json::from_str(NANO).unwrap();
        raw["model_type"] = "cohere_asr".into();
        let error = CohereTranscribe2Config::from_json(&raw.to_string())
            .unwrap_err()
            .to_string();
        assert!(error.contains("model_type"), "{error}");

        let mut raw: serde_json::Value = serde_json::from_str(NANO).unwrap();
        raw["decoder_config"]["encoder_hidden_size"] = 1280.into();
        let error = CohereTranscribe2Config::from_json(&raw.to_string())
            .unwrap_err()
            .to_string();
        assert!(error.contains("encoder width"), "{error}");
    }

    #[test]
    fn encoder_frames_follow_the_three_stride_two_stages() {
        // 35 s: 3,500 mel frames, 438 encoder frames.
        assert_eq!(cohere_transcribe2_encoder_frames(3_500), 438);
        assert_eq!(cohere_transcribe2_encoder_frames(1_002), 126);
        assert_eq!(cohere_transcribe2_encoder_frames(8), 1);
        assert_eq!(cohere_transcribe2_encoder_frames(9), 2);
        assert_eq!(cohere_transcribe2_encoder_frames(1), 1);
    }
}
