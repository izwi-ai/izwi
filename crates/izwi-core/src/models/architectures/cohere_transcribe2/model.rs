//! The loaded Cohere Transcribe 2 model: checkpoint load, batched encode and
//! greedy decode, and whole-request transcription with long audio cut into
//! pieces.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use serde_json::json;
use tracing::info;

use crate::backends::{backend_kind_for_device, DeviceProfile};
use crate::engine::{AsrTranscriptStyle, StageDescriptor};
use crate::error::{Error, Result};
use crate::kernels::greedy::greedy;
use crate::kv::v2::InferenceStateContract;
use crate::models::shared::attention::paged::default_kv_page_size;
use crate::models::shared::attention::physical::PhysicalPagedKvCache;
use crate::models::shared::weights::staged;
use crate::tokenizer::IncrementalDecoder;

use super::alignment::{
    is_chinese_or_japanese_script, time_words, AlignmentInputs, TimedWord, WordTimes,
};
use super::checkpoint::{
    check_cohere_transcribe2_census, cohere_transcribe2_tensor_plan,
    ensure_cohere_transcribe2_artifacts, read_safetensors_header,
};
use super::config::{
    cohere_transcribe2_encoder_frames, CohereTranscribe2Config, CohereTranscribe2GenerationConfig,
    CohereTranscribe2ProcessorConfig,
};
use super::decoder::{CrossMemory, DecodeState, Decoder, LanguageSlot};
use super::encoder::{Encoder, EncoderOutput};
use super::frontend::{
    CohereTranscribe2Features, CohereTranscribe2Frontend, COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS,
    COHERE_TRANSCRIBE2_SAMPLE_RATE,
};
use super::gauge::StreamGauge;
use super::heads::AlignmentHeads;
use super::linear::WeightSource;
use super::precision::{cohere_transcribe2_load_precision, LoadPrecision, WeightForm};
use super::prompt::{
    build_cohere_transcribe2_prompt, join_cohere_transcribe2_chunks,
    resolve_cohere_transcribe2_language, CohereTranscribe2Prompt, CohereTranscribe2PromptOptions,
    CohereTranscribe2TranscriptMode, COHERE_TRANSCRIBE2_LANGUAGES,
    COHERE_TRANSCRIBE2_PROMPT_TOKENS,
};
use super::state::{
    cohere_transcribe2_invocation_contract, cohere_transcribe2_physical_state_spec,
    cohere_transcribe2_retained_contract, CohereTranscribe2PhysicalStateSpec,
};
use super::tokenizer::{CohereTranscribe2Tokenizer, CohereTranscribe2WordSplitter};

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
    /// Time each word from the encoder pass (`timestamp_words` in the
    /// diagnostics).
    pub word_timestamps: bool,
}

/// A word with its start and end in seconds.
pub type CohereTranscribe2TimedWord = TimedWord;

/// The `timestamp_words` diagnostics schema the API reads word times from.
pub(super) fn timestamp_words_json(words: &[TimedWord]) -> serde_json::Value {
    serde_json::Value::Array(
        words
            .iter()
            .map(|word| {
                json!({
                    "word": word.word,
                    "start_time_seconds": word.start,
                    "end_time_seconds": word.end,
                })
            })
            .collect(),
    )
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
    /// The row's language: the request's, or the one the decoder heard.
    pub(crate) language: Option<&'static str>,
}

/// The language tokens the decoder scores at the prompt's language slot,
/// `[languages]` U32 on the model's device, and their codes in that order.
struct LanguageTokens {
    tokens: Tensor,
    codes: Vec<&'static str>,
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
    heads: AlignmentHeads,
    splitter: CohereTranscribe2WordSplitter,
    gauge: StreamGauge,
    weights: WeightForm,
    max_length: usize,
    languages: LanguageTokens,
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
        let heads = AlignmentHeads::load(&config, &source, precision)?;
        let splitter = CohereTranscribe2WordSplitter::load(model_dir, &config, &processor)?;
        let decoder = Decoder::load(&config, source, precision, generation.max_length)?;
        info!(
            "Loaded Cohere Transcribe 2 from {:?} on {:?} in {:.1} s ({} encoder blocks, {:.2} GiB resident, {} weights, stream gauge {})",
            model_dir,
            device.kind,
            started.elapsed().as_secs_f64(),
            encoder.blocks(),
            (encoder.resident_bytes() + decoder.resident_bytes() + heads.resident_bytes()) as f64
                / (1u64 << 30) as f64,
            precision.weights.as_str(),
            gauge.scale()
        );
        let (codes, ids): (Vec<_>, Vec<_>) = COHERE_TRANSCRIBE2_LANGUAGES
            .iter()
            .filter_map(|(code, _)| Some((*code, *tokenizer.specials().languages.get(*code)?)))
            .unzip();
        let languages = LanguageTokens {
            tokens: Tensor::from_vec(ids, codes.len(), &device.device)?,
            codes,
        };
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
            heads,
            splitter,
            gauge,
            weights: precision.weights,
            languages,
        })
    }

    /// The language read for a step over prompt tokens
    /// `span_start..span_end`: set when the request asked for detection and
    /// the span holds the token before the language slot. The decoder
    /// scores the language token there from what it hears, whatever the
    /// slot is then fed (28 of 28 reference clips, margins of 8 logits and
    /// more).
    pub(crate) fn language_slot(
        &self,
        prompt: &CohereTranscribe2Prompt,
        span_start: usize,
        span_end: usize,
    ) -> Option<LanguageSlot<'_>> {
        let before = COHERE_TRANSCRIBE2_PROMPT_TOKENS - 2;
        (prompt.language.is_none()
            && !self.languages.codes.is_empty()
            && (span_start..span_end).contains(&before))
        .then(|| LanguageSlot {
            before: before - span_start,
            tokens: &self.languages.tokens,
        })
    }

    /// The language codes a language read picked, one per row.
    pub(crate) fn picked_languages(&self, picked: &Tensor) -> Result<Vec<Option<&'static str>>> {
        Ok(picked
            .to_vec1::<u32>()?
            .into_iter()
            .map(|index| self.languages.codes.get(index as usize).copied())
            .collect())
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

    /// A retained row's state: its paged self-attention KV in F32 and its
    /// static cross-attention memory of at most a 35 s piece's frames.
    pub(crate) fn retained_contract(&self) -> Result<InferenceStateContract> {
        let longest = self.frontend.frames_for(self.frontend.max_chunk_samples());
        cohere_transcribe2_retained_contract(
            &self.config.decoder_config,
            self.decoder.cross_state_dtype(),
            backend_kind_for_device(&self.device.device),
            cohere_transcribe2_encoder_frames(longest),
            default_kv_page_size(),
        )
    }

    /// The state for the loaded ASR capability's stage graphs: a retained
    /// row's pages and cross-attention slot, and one paged decoder cache of
    /// [`Self::sequence_tokens`] per atomic invocation.
    pub(crate) fn physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<CohereTranscribe2PhysicalStateSpec> {
        cohere_transcribe2_physical_state_spec(
            stage_graphs,
            self.retained_contract()?,
            self.invocation_contract()?,
            self.sequence_tokens(),
        )
    }

    pub fn resident_bytes(&self) -> usize {
        self.encoder.resident_bytes() + self.decoder.resident_bytes() + self.heads.resident_bytes()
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

    /// The encoder blocks a pass must tap for `generation`: the timestamp
    /// heads' two when words are timed.
    pub(super) fn taps(&self, generation: &CohereTranscribe2GenerationOptions) -> Vec<usize> {
        if generation.word_timestamps {
            self.heads.taps().to_vec()
        } else {
            Vec::new()
        }
    }

    /// The word times of `text` on row `row` of an encoder pass that tapped
    /// [`AlignmentHeads::taps`]. `language` is the forced language; without
    /// one, a transcript mostly in Chinese characters or kana is timed per
    /// token.
    pub(crate) fn word_times(
        &self,
        text: &str,
        language: Option<&str>,
        features: &CohereTranscribe2Features,
        encoded: &EncoderOutput,
        row: usize,
    ) -> Result<WordTimes> {
        let [ctc_stream, boundary_stream] = encoded.taps.as_slice() else {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 word times need the timestamp heads' encoder taps".into(),
            ));
        };
        let frames = *encoded.frames.get(row).ok_or_else(|| {
            Error::InferenceError(format!("Cohere Transcribe 2 encoder pass has no row {row}"))
        })?;
        self.word_times_of_row(
            text,
            language,
            features,
            &ctc_stream.get(row)?,
            &boundary_stream.get(row)?,
            frames,
        )
    }

    /// [`Self::word_times`] on one row's tapped streams, `[time, width]`
    /// each, of which the first `frames` are the row's own.
    pub(crate) fn word_times_of_row(
        &self,
        text: &str,
        language: Option<&str>,
        features: &CohereTranscribe2Features,
        ctc_stream: &Tensor,
        boundary_stream: &Tensor,
        frames: usize,
    ) -> Result<WordTimes> {
        let no_space = match language {
            Some(language) => matches!(language, "ja" | "zh"),
            None => is_chinese_or_japanese_script(text),
        };
        let words = self.splitter.words(text, no_space)?;
        // The classes the transcript uses, then the blank: the only columns
        // of the head read back.
        let mut columns = words
            .iter()
            .flat_map(|(_, labels)| labels.iter().copied())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        if columns.is_empty() {
            return Ok(WordTimes::default());
        }
        columns.push(self.splitter.blank());
        let words = words
            .into_iter()
            .map(|(word, labels)| {
                let labels = labels
                    .into_iter()
                    .map(|label| columns.binary_search(&label).unwrap_or(0))
                    .collect();
                (word, labels)
            })
            .collect::<Vec<_>>();
        let subsampling = self.heads.subsampling();
        let ctc_frames = features.frames.div_ceil(subsampling).min(frames);
        let ctc_log_probs = self
            .heads
            .ctc_log_probs(&ctc_stream.narrow(0, 0, ctc_frames)?, &columns)?;
        let boundary_logits = self
            .heads
            .boundary_logits(&boundary_stream.narrow(0, 0, frames)?, features)?;
        let extractor = &self.processor.feature_extractor;
        time_words(&AlignmentInputs {
            words: &words,
            ctc_log_probs: &ctc_log_probs,
            classes: columns.len(),
            boundary_logits: Some(&boundary_logits),
            mel_frames: features.frames,
            subsampling,
            hop_seconds: extractor.hop_length as f64 / extractor.sampling_rate as f64,
            window_frames: self.processor.word_boundary_window_frames,
            penalty: self.processor.word_boundary_penalty,
            min_duration_frames: self.processor.word_boundary_min_duration_frames,
        })
    }

    /// Times the words of a given `text` on `audio` of at most 35 s with
    /// the timestamp heads alone: one encoder pass, no decode.
    pub fn force_align(
        &self,
        audio: &[f32],
        sample_rate: u32,
        text: &str,
        language: Option<&str>,
    ) -> Result<Vec<CohereTranscribe2TimedWord>> {
        if audio.len() > self.frontend.max_chunk_samples() {
            return Err(Error::InvalidInput(format!(
                "Cohere Transcribe 2 aligns at most {COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS} s per pass, got {:.1} s",
                audio.len() as f64 / f64::from(sample_rate.max(1))
            )));
        }
        let language = resolve_cohere_transcribe2_language(language)?;
        let features = self.prepare_features(audio, sample_rate)?;
        let encoded = self.encode(&[&features], &self.heads.taps())?;
        Ok(self
            .word_times(text.trim(), language, &features, &encoded, 0)?
            .words)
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
                language: None,
            };
            rows
        ];
        // One read serves every row that asked for detection.
        let slot = prompts
            .iter()
            .find_map(|prompt| self.language_slot(prompt, 0, prompt.ids.len()));
        let (mut logits, picked) = self
            .decoder
            .step_with_language(&tokens, &mut state, memory, slot)?;
        let heard = match &picked {
            Some(picked) => self.picked_languages(picked)?,
            None => vec![None; rows],
        };
        for ((row, prompt), heard) in decoded.iter_mut().zip(prompts).zip(heard) {
            row.language = prompt.language.or(heard);
        }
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

    /// Transcribes one piece of at most 35 s on the lockstep route and
    /// times its words: the transcript and the word times.
    #[cfg(test)]
    pub(crate) fn transcribe_piece_with_words(
        &self,
        features: &CohereTranscribe2Features,
        prompt: &CohereTranscribe2Prompt,
        generation: &CohereTranscribe2GenerationOptions,
    ) -> Result<(String, WordTimes)> {
        let encoded = self.encode(&[features], &self.heads.taps())?;
        let memory = self.cross_memory(&encoded)?;
        let row = self
            .decode_greedy(&memory, &[prompt], self.max_new_tokens(generation))?
            .pop()
            .ok_or_else(|| {
                Error::InferenceError("Cohere Transcribe 2 decode lost its row".into())
            })?;
        let text = self.tokenizer.decode(&row.ids)?;
        let timed = self.word_times(&text, prompt.language, features, &encoded, 0)?;
        Ok((text, timed))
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
        let encoded = self.encode(&[&features], &self.taps(generation))?;
        let memory = self.cross_memory(&encoded)?;
        let encode_ms = encode_started.elapsed().as_secs_f64() * 1e3;

        let decode_started = Instant::now();
        let end = self.tokenizer.specials().end_of_text;
        let mut ids = Vec::new();
        let mut finished = false;
        let mut min_margin = f32::INFINITY;
        let mut incremental = IncrementalDecoder::new(true);
        let mut streamed = String::new();
        let (mut logits, picked) = self.decoder.step_physical_with_language(
            &prompt.ids,
            cache,
            &memory,
            self.language_slot(&prompt, 0, prompt.ids.len()),
        )?;
        let language = match (prompt.language, &picked) {
            (None, Some(picked)) => self.picked_languages(picked)?.pop().flatten(),
            (language, _) => language,
        };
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
        let decode_ms = decode_started.elapsed().as_secs_f64() * 1e3;
        let mut diagnostics = json!({
            "pieces": 1,
            "generated_tokens": ids.len(),
            "pieces_at_token_limit": usize::from(!finished),
            "min_greedy_margin": if min_margin.is_finite() { Some(min_margin) } else { None },
            "transcript_mode": prompt.mode.as_str(),
            "language": language,
            "encoder_frames": encoded.frames.first().copied(),
            "features_ms": features_ms,
            "encode_ms": encode_ms,
            "decode_ms": decode_ms,
        });
        if generation.word_timestamps {
            let timing_started = Instant::now();
            let timed = self.word_times(&text, prompt.language, &features, &encoded, 0)?;
            diagnostics["timestamp_words"] = timestamp_words_json(&timed.words);
            diagnostics["word_timestamps_note"] = json!(timed.note);
            diagnostics["word_timestamps_ms"] = json!(timing_started.elapsed().as_secs_f64() * 1e3);
        }
        Ok(CohereTranscribe2Transcription {
            text,
            language: language.map(str::to_string),
            diagnostics: Some(diagnostics),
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
        // A request without a language reports its first piece's.
        let mut language = prompt.language;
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
                language = language.or(row.language);
                texts.push(text);
            }
        }
        let text = join_cohere_transcribe2_chunks(&texts, prompt.language);
        Ok(CohereTranscribe2Transcription {
            text,
            language: language.map(str::to_string),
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
