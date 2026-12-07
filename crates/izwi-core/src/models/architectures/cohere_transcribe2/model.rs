//! The loaded Cohere Transcribe 2 model: checkpoint load, batched encode and
//! greedy decode, and whole-request transcription with long audio cut into
//! pieces.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use serde_json::json;
use tracing::info;

use crate::backends::DeviceProfile;
use crate::engine::{AsrTranscriptStyle, StageDescriptor};
use crate::error::{Error, Result};
use crate::kernels::greedy::greedy;
use crate::kv::v2::InferenceStateContract;
use crate::models::shared::attention::paged::default_kv_page_size;
use crate::models::shared::attention::physical::PhysicalPagedKvCache;
use crate::models::shared::weights::staged;
use crate::tokenizer::IncrementalDecoder;

use super::checkpoint::{
    check_cohere_transcribe2_census, cohere_transcribe2_tensor_plan,
    ensure_cohere_transcribe2_artifacts, read_safetensors_header,
};
use super::config::{
    CohereTranscribe2Config, CohereTranscribe2GenerationConfig, CohereTranscribe2ProcessorConfig,
};
use super::decoder::{CrossMemory, DecodeState, Decoder};
use super::encoder::{Encoder, EncoderOutput};
use super::frontend::{
    CohereTranscribe2Features, CohereTranscribe2Frontend, COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS,
    COHERE_TRANSCRIBE2_SAMPLE_RATE,
};
use super::gauge::StreamGauge;
use super::linear::WeightSource;
use super::precision::{cohere_transcribe2_load_precision, LoadPrecision, WeightForm};
use super::prompt::{
    build_cohere_transcribe2_prompt, join_cohere_transcribe2_chunks,
    resolve_cohere_transcribe2_language, CohereTranscribe2Prompt, CohereTranscribe2PromptOptions,
    CohereTranscribe2TranscriptMode, COHERE_TRANSCRIBE2_PROMPT_TOKENS,
};
use super::state::{
    cohere_transcribe2_invocation_contract, cohere_transcribe2_physical_state_spec,
    CohereTranscribe2PhysicalStateSpec,
};
use super::tokenizer::CohereTranscribe2Tokenizer;

/// Pieces of one long request encoded and decoded together.
const LONG_AUDIO_BATCH_ROWS: usize = 4;

static NEXT_MODEL_IDENTITY: AtomicU64 = AtomicU64::new(1);

/// What a request asks of the model beyond its audio.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CohereTranscribe2RequestOptions {
    /// The spoken language, when the caller knows it; `None` or `auto`
    /// lets the model detect it.
    pub language: Option<String>,
    pub mode: CohereTranscribe2TranscriptMode,
}

impl CohereTranscribe2RequestOptions {
    /// A request's language and transcript style as this model takes them.
    /// The model has one style switch: `verbatim: false` or `filler: false`
    /// asks for the clean transcript (fillers, repetitions and false starts
    /// removed); it cannot choose how numbers are written.
    pub fn from_request(language: Option<&str>, style: &AsrTranscriptStyle) -> Result<Self> {
        if style.digits.is_some() {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 has no `digits` setting; its transcript style is `verbatim` or `filler`".into(),
            ));
        }
        let clean = style.verbatim == Some(false) || style.filler == Some(false);
        if clean && (style.verbatim == Some(true) || style.filler == Some(true)) {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 transcribes verbatim or clean: `verbatim` and `filler` cannot disagree".into(),
            ));
        }
        let options = Self {
            language: language.map(str::to_string),
            mode: if clean {
                CohereTranscribe2TranscriptMode::Clean
            } else {
                CohereTranscribe2TranscriptMode::Verbatim
            },
        };
        resolve_cohere_transcribe2_language(options.language.as_deref())?;
        Ok(options)
    }

    pub fn prompt_options(&self) -> CohereTranscribe2PromptOptions {
        CohereTranscribe2PromptOptions {
            language: self.language.clone(),
            mode: self.mode,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CohereTranscribe2GenerationOptions {
    /// Generated tokens per piece; `None` is the checkpoint's limit (its
    /// `max_length` less the prompt).
    pub max_new_tokens: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CohereTranscribe2Transcription {
    pub text: String,
    /// The forced language. The model does not report a detected one.
    pub language: Option<String>,
    pub diagnostics: Option<serde_json::Value>,
}

/// One decoded row: its generated ids (no prompt, no end token) and how it
/// ended.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DecodedRow {
    pub(crate) ids: Vec<u32>,
    /// False when the row hit the position limit before the end token.
    pub(crate) finished: bool,
    /// The smallest margin between a step's pick and its runner-up.
    pub(crate) min_margin: f32,
}

pub struct CohereTranscribe2AsrModel {
    model_identity: u64,
    model_dir: PathBuf,
    device: DeviceProfile,
    config: CohereTranscribe2Config,
    processor: CohereTranscribe2ProcessorConfig,
    tokenizer: CohereTranscribe2Tokenizer,
    frontend: CohereTranscribe2Frontend,
    encoder: Encoder,
    decoder: Decoder,
    gauge: StreamGauge,
    weights: WeightForm,
    max_length: usize,
}

impl CohereTranscribe2AsrModel {
    pub fn load(model_dir: &Path, device: DeviceProfile) -> Result<Self> {
        Self::load_with_precision(model_dir, device, None)
    }

    /// Loads with `forced` in place of the backend's default precision.
    pub(crate) fn load_with_precision(
        model_dir: &Path,
        device: DeviceProfile,
        forced: Option<LoadPrecision>,
    ) -> Result<Self> {
        let started = Instant::now();
        let weights = ensure_cohere_transcribe2_artifacts(model_dir)?;
        let config = CohereTranscribe2Config::load(model_dir)?;
        let processor = CohereTranscribe2ProcessorConfig::load(model_dir)?;
        let generation = CohereTranscribe2GenerationConfig::load(model_dir)?;
        if processor.feature_extractor.feature_size != config.encoder_config.num_mel_bins {
            return Err(Error::ModelLoadError(format!(
                "Cohere Transcribe 2 front end emits {} mel bins, but the encoder takes {}",
                processor.feature_extractor.feature_size, config.encoder_config.num_mel_bins
            )));
        }
        let header = read_safetensors_header(&weights)?;
        check_cohere_transcribe2_census(&cohere_transcribe2_tensor_plan(&config), &header)?;
        let tokenizer = CohereTranscribe2Tokenizer::load(model_dir, &config, &processor)?;
        let frontend = CohereTranscribe2Frontend::new(&processor)?;
        // The declared scale is read on every backend, so that a malformed
        // one fails the load everywhere.
        let declared = header.residual_stream_scale()?;
        let precision = match forced {
            Some(forced) => forced,
            None => cohere_transcribe2_load_precision(&device, declared)?,
        };
        let gauge = precision.gauge;
        if generation.max_length <= COHERE_TRANSCRIBE2_PROMPT_TOKENS {
            return Err(Error::ModelLoadError(format!(
                "Cohere Transcribe 2 generation config: max_length {} leaves no room after the prompt",
                generation.max_length
            )));
        }

        // SAFETY: the mapped checkpoint is a read-only file.
        let vb: VarBuilder<'static> = unsafe {
            staged::metal_synced_safetensors(
                std::slice::from_ref(&weights),
                DType::F32,
                &device.device,
            )?
        };
        // F16 projections are read and converted on the host; see
        // `WeightSource`.
        let dense = match precision.weights {
            WeightForm::F16 if !device.device.is_cpu() => {
                // SAFETY: as above.
                unsafe {
                    VarBuilder::from_mmaped_safetensors(
                        std::slice::from_ref(&weights),
                        DType::F32,
                        &Device::Cpu,
                    )?
                }
            }
            _ => vb.clone(),
        };
        let source = WeightSource::new(vb, dense);
        let encoder = Encoder::load(&config, source.clone(), precision)?;
        let decoder = Decoder::load(&config, source, precision, generation.max_length)?;
        info!(
            "Loaded Cohere Transcribe 2 from {:?} on {:?} in {:.1} s ({} encoder blocks, {:.2} GiB resident, {} weights, stream gauge {})",
            model_dir,
            device.kind,
            started.elapsed().as_secs_f64(),
            encoder.blocks(),
            (encoder.resident_bytes() + decoder.resident_bytes()) as f64 / (1u64 << 30) as f64,
            precision.weights.as_str(),
            gauge.scale()
        );
        Ok(Self {
            model_identity: NEXT_MODEL_IDENTITY.fetch_add(1, Ordering::Relaxed),
            model_dir: model_dir.to_path_buf(),
            device,
            config,
            processor,
            tokenizer,
            frontend,
            encoder,
            max_length: generation.max_length.min(decoder.max_positions()),
            decoder,
            gauge,
            weights: precision.weights,
        })
    }

    pub fn config(&self) -> &CohereTranscribe2Config {
        &self.config
    }

    pub fn processor_config(&self) -> &CohereTranscribe2ProcessorConfig {
        &self.processor
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub(crate) fn model_identity(&self) -> u64 {
        self.model_identity
    }

    pub(crate) fn device(&self) -> &DeviceProfile {
        &self.device
    }

    pub(crate) fn tokenizer(&self) -> &CohereTranscribe2Tokenizer {
        &self.tokenizer
    }

    pub(crate) fn frontend(&self) -> &CohereTranscribe2Frontend {
        &self.frontend
    }

    pub(crate) fn encoder(&self) -> &Encoder {
        &self.encoder
    }

    pub(crate) fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    pub(crate) fn gauge(&self) -> StreamGauge {
        self.gauge
    }

    /// The form the dense projections are kept in.
    pub(crate) fn weight_form(&self) -> WeightForm {
        self.weights
    }

    /// The decoder's self-attention KV with invocation scope, in F32.
    pub(crate) fn invocation_contract(&self) -> Result<InferenceStateContract> {
        cohere_transcribe2_invocation_contract(
            &self.config.decoder_config,
            DType::F32,
            default_kv_page_size(),
        )
    }

    /// The state for the loaded ASR capability's stage graphs: one paged
    /// decoder cache of [`Self::sequence_tokens`] per invocation.
    pub(crate) fn physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<CohereTranscribe2PhysicalStateSpec> {
        cohere_transcribe2_physical_state_spec(
            stage_graphs,
            self.invocation_contract()?,
            self.sequence_tokens(),
        )
    }

    /// Weight bytes this load keeps resident.
    pub fn resident_bytes(&self) -> usize {
        self.encoder.resident_bytes() + self.decoder.resident_bytes()
    }

    pub fn max_audio_seconds_hint(&self) -> Option<f32> {
        Some(COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS)
    }

    /// Decoder positions one piece may occupy, prompt included.
    pub fn sequence_tokens(&self) -> usize {
        self.max_length
    }

    /// The most tokens one piece generates.
    pub fn max_new_tokens(&self, options: &CohereTranscribe2GenerationOptions) -> usize {
        let limit = self.max_length - COHERE_TRANSCRIBE2_PROMPT_TOKENS;
        options
            .max_new_tokens
            .map_or(limit, |requested| requested.min(limit))
    }

    pub fn build_prompt(
        &self,
        options: &CohereTranscribe2RequestOptions,
    ) -> Result<CohereTranscribe2Prompt> {
        build_cohere_transcribe2_prompt(self.tokenizer.specials(), &options.prompt_options())
    }

    /// Host features of one piece of at most 35 s.
    pub fn prepare_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<CohereTranscribe2Features> {
        if sample_rate != COHERE_TRANSCRIBE2_SAMPLE_RATE {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 takes {COHERE_TRANSCRIBE2_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
            )));
        }
        self.frontend.extract(audio)
    }

    /// One padded encoder pass over `rows`.
    pub(crate) fn encode(
        &self,
        rows: &[&CohereTranscribe2Features],
        taps: &[usize],
    ) -> Result<EncoderOutput> {
        self.encoder.encode(rows, taps)
    }

    /// Each layer's cross-attention keys and values for an encoded batch.
    pub(crate) fn cross_memory(&self, encoded: &EncoderOutput) -> Result<CrossMemory> {
        self.decoder.cross_memory(&encoded.hidden, &encoded.frames)
    }

    /// Greedy decode of a batch in lockstep: every row starts from its
    /// six-token prompt and stops at the end token; a finished row keeps
    /// its slot until the last row ends.
    pub(crate) fn decode_greedy(
        &self,
        memory: &CrossMemory,
        prompts: &[&CohereTranscribe2Prompt],
        max_new_tokens: usize,
    ) -> Result<Vec<DecodedRow>> {
        let rows = memory.rows();
        if prompts.len() != rows
            || prompts
                .iter()
                .any(|prompt| prompt.ids.len() != COHERE_TRANSCRIBE2_PROMPT_TOKENS)
        {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 decode: {} prompts for {rows} rows",
                prompts.len()
            )));
        }
        let end = self.tokenizer.specials().end_of_text;
        let mut tokens = Vec::with_capacity(rows * COHERE_TRANSCRIBE2_PROMPT_TOKENS);
        for prompt in prompts {
            tokens.extend_from_slice(&prompt.ids);
        }
        let mut state = DecodeState::default();
        let mut decoded = vec![
            DecodedRow {
                ids: Vec::new(),
                finished: false,
                min_margin: f32::INFINITY,
            };
            rows
        ];
        let mut logits = self.decoder.step(&tokens, &mut state, memory)?;
        let budget = max_new_tokens.min(self.max_length - COHERE_TRANSCRIBE2_PROMPT_TOKENS);
        for generated in 0..=budget {
            let picks = greedy(&logits)?;
            let mut next = Vec::with_capacity(rows);
            for (row, (id, margin)) in decoded.iter_mut().zip(picks) {
                if row.finished {
                    next.push(end);
                    continue;
                }
                row.min_margin = row.min_margin.min(margin);
                if id == end {
                    row.finished = true;
                } else if generated < budget {
                    row.ids.push(id);
                }
                next.push(id);
            }
            if generated == budget || decoded.iter().all(|row| row.finished) {
                break;
            }
            logits = self.decoder.step(&next, &mut state, memory)?;
        }
        Ok(decoded)
    }

    /// Transcribes pieces of at most 35 s each in one batch: one padded
    /// encoder pass, one lockstep decode.
    pub(crate) fn transcribe_pieces(
        &self,
        features: &[&CohereTranscribe2Features],
        prompts: &[&CohereTranscribe2Prompt],
        generation: &CohereTranscribe2GenerationOptions,
    ) -> Result<Vec<(String, DecodedRow)>> {
        let encoded = self.encode(features, &[])?;
        let memory = self.cross_memory(&encoded)?;
        let decoded = self.decode_greedy(&memory, prompts, self.max_new_tokens(generation))?;
        decoded
            .into_iter()
            .map(|row| Ok((self.tokenizer.decode(&row.ids)?, row)))
            .collect()
    }

    /// Transcribes one piece of at most 35 s with the decoder's
    /// self-attention keys and values in `cache`, an empty paged cache of
    /// [`Self::sequence_tokens`] positions the engine leases for the
    /// invocation. `on_delta` receives the text as it decodes. Longer audio
    /// is cut by the caller.
    pub(crate) fn transcribe_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        options: &CohereTranscribe2RequestOptions,
        generation: &CohereTranscribe2GenerationOptions,
        cache: &mut PhysicalPagedKvCache,
        mut on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<CohereTranscribe2Transcription> {
        if sample_rate != COHERE_TRANSCRIBE2_SAMPLE_RATE {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 takes {COHERE_TRANSCRIBE2_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
            )));
        }
        if audio.len() > self.frontend.max_chunk_samples() {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 takes at most {COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS} s per invocation, got {:.1} s",
                audio.len() as f64 / f64::from(sample_rate)
            )));
        }
        if cache.context_len() != 0 {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 invocation cache already holds {} positions",
                cache.context_len()
            )));
        }
        let prompt = self.build_prompt(options)?;
        if cache.capacity_tokens() <= COHERE_TRANSCRIBE2_PROMPT_TOKENS {
            return Err(Error::InferenceError(format!(
                "Cohere Transcribe 2 invocation cache holds {} positions, fewer than the prompt needs",
                cache.capacity_tokens()
            )));
        }
        // A load that fitted a shorter decoder context narrows the budget.
        let budget = self
            .max_new_tokens(generation)
            .min(cache.capacity_tokens() - COHERE_TRANSCRIBE2_PROMPT_TOKENS);
        let started = Instant::now();
        let features = self.frontend.extract(audio)?;
        let features_ms = started.elapsed().as_secs_f64() * 1e3;
        let encode_started = Instant::now();
        let encoded = self.encode(&[&features], &[])?;
        let memory = self.cross_memory(&encoded)?;
        let encode_ms = encode_started.elapsed().as_secs_f64() * 1e3;

        let decode_started = Instant::now();
        let end = self.tokenizer.specials().end_of_text;
        let mut ids = Vec::new();
        let mut finished = false;
        let mut min_margin = f32::INFINITY;
        let mut incremental = IncrementalDecoder::new(true);
        let mut streamed = String::new();
        let mut logits = self.decoder.step_physical(&prompt.ids, cache, &memory)?;
        for generated in 0..=budget {
            let (id, margin) = greedy(&logits)?.pop().ok_or_else(|| {
                Error::InferenceError("Cohere Transcribe 2 decode lost its row".into())
            })?;
            min_margin = min_margin.min(margin);
            if id == end {
                finished = true;
                break;
            }
            if generated == budget {
                break;
            }
            ids.push(id);
            if let Some(on_delta) = on_delta.as_deref_mut() {
                let delta = self.tokenizer.decode_incrementally(&mut incremental, id)?;
                // The transcript is trimmed, so leading space never streams.
                let delta = if streamed.is_empty() {
                    delta.trim_start()
                } else {
                    delta.as_str()
                };
                if !delta.is_empty() {
                    streamed.push_str(delta);
                    on_delta(delta);
                }
            }
            logits = self.decoder.step_physical(&[id], cache, &memory)?;
        }
        let text = self.tokenizer.decode(&ids)?;
        if let Some(on_delta) = on_delta {
            // Whatever the incremental decoder held back, so that the
            // stream adds up to the transcript.
            if let Some(tail) = text.strip_prefix(streamed.as_str()) {
                if !tail.is_empty() {
                    on_delta(tail);
                }
            }
        }
        Ok(CohereTranscribe2Transcription {
            text,
            language: prompt.language.map(str::to_string),
            diagnostics: Some(json!({
                "pieces": 1,
                "generated_tokens": ids.len(),
                "pieces_at_token_limit": usize::from(!finished),
                "min_greedy_margin": if min_margin.is_finite() { Some(min_margin) } else { None },
                "transcript_mode": prompt.mode.as_str(),
                "language": prompt.language,
                "encoder_frames": encoded.frames.first().copied(),
                "features_ms": features_ms,
                "encode_ms": encode_ms,
                "decode_ms": decode_started.elapsed().as_secs_f64() * 1e3,
            })),
        })
    }

    /// Transcribes one request's audio of any length. Audio of up to 35 s
    /// is one piece; longer audio is cut at quiet points with no overlap
    /// and its pieces are transcribed in small batches and joined.
    pub fn transcribe(
        &self,
        audio: &[f32],
        sample_rate: u32,
        options: &CohereTranscribe2RequestOptions,
        generation: &CohereTranscribe2GenerationOptions,
    ) -> Result<CohereTranscribe2Transcription> {
        if sample_rate != COHERE_TRANSCRIBE2_SAMPLE_RATE {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 takes {COHERE_TRANSCRIBE2_SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
            )));
        }
        let prompt = self.build_prompt(options)?;
        let started = Instant::now();
        let chunks = self.frontend.plan_chunks(audio);
        let mut texts = Vec::with_capacity(chunks.len());
        let mut tokens = 0usize;
        let mut unfinished = 0usize;
        let mut min_margin = f32::INFINITY;
        for batch in chunks.chunks(LONG_AUDIO_BATCH_ROWS) {
            let features = batch
                .iter()
                .map(|range| self.frontend.extract(&audio[range.clone()]))
                .collect::<Result<Vec<_>>>()?;
            let rows = features.iter().collect::<Vec<_>>();
            let prompts = vec![&prompt; rows.len()];
            for (text, row) in self.transcribe_pieces(&rows, &prompts, generation)? {
                tokens += row.ids.len();
                unfinished += usize::from(!row.finished);
                min_margin = min_margin.min(row.min_margin);
                texts.push(text);
            }
        }
        let text = join_cohere_transcribe2_chunks(&texts, prompt.language);
        Ok(CohereTranscribe2Transcription {
            text,
            language: prompt.language.map(str::to_string),
            diagnostics: Some(json!({
                "pieces": chunks.len(),
                "generated_tokens": tokens,
                "pieces_at_token_limit": unfinished,
                "min_greedy_margin": if min_margin.is_finite() { Some(min_margin) } else { None },
                "transcript_mode": prompt.mode.as_str(),
                "elapsed_ms": started.elapsed().as_secs_f64() * 1e3,
            })),
        })
    }
}
