//! Cohere Transcribe 2's text tokenizer: the published `tokenizer.json`
//! (a 16,384-piece BPE vocabulary with byte fallback) and the ids the prompt
//! and the decode loop use. Every id is resolved by name and checked against
//! `config.json`.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::tokenizer::{IncrementalDecoder, Tokenizer};

use super::config::{CohereTranscribe2Config, CohereTranscribe2ProcessorConfig};

/// The ids of one loaded checkpoint's prompt and stop tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereTranscribe2SpecialTokens {
    /// `▁`, the decoder start token.
    pub decoder_start: u32,
    pub start_of_context: u32,
    pub start_of_transcript: u32,
    pub punctuation: u32,
    pub verbatim: u32,
    pub clean: u32,
    /// Asks the model to detect the language.
    pub unknown_language: u32,
    pub end_of_text: u32,
    pub pad: u32,
    /// Language code to its `<|xx|>` token, for the languages the processor
    /// config lists.
    pub languages: BTreeMap<String, u32>,
}

pub struct CohereTranscribe2Tokenizer {
    inner: Tokenizer,
    specials: CohereTranscribe2SpecialTokens,
    vocab_size: usize,
}

impl CohereTranscribe2Tokenizer {
    pub fn load(
        model_dir: &Path,
        config: &CohereTranscribe2Config,
        processor: &CohereTranscribe2ProcessorConfig,
    ) -> Result<Self> {
        let inner = Tokenizer::from_path_requiring_tokenizer_json(model_dir)?;
        Self::from_tokenizer(inner, config, processor)
    }

    pub(crate) fn from_tokenizer(
        inner: Tokenizer,
        config: &CohereTranscribe2Config,
        processor: &CohereTranscribe2ProcessorConfig,
    ) -> Result<Self> {
        let vocab_size = config.vocab_size;
        let id_for = |token: &str| -> Result<u32> {
            let id = inner.token_to_id(token).ok_or_else(|| {
                Error::TokenizationError(format!(
                    "Cohere Transcribe 2 tokenizer has no {token} token"
                ))
            })?;
            if id as usize >= vocab_size {
                return Err(Error::TokenizationError(format!(
                    "Cohere Transcribe 2 token {token} has id {id}, outside the {vocab_size}-token vocabulary"
                )));
            }
            Ok(id)
        };
        let mut languages = BTreeMap::new();
        for language in &processor.prompt_slots.language.values {
            languages.insert(language.clone(), id_for(&format!("<|{language}|>"))?);
        }
        let specials = CohereTranscribe2SpecialTokens {
            decoder_start: id_for(&processor.prompt_template[0])?,
            start_of_context: id_for("<|startofcontext|>")?,
            start_of_transcript: id_for("<|startoftranscript|>")?,
            punctuation: id_for("<|pnc|>")?,
            verbatim: id_for("<|verbatim|>")?,
            clean: id_for("<|clean|>")?,
            unknown_language: id_for(&format!("<|{}|>", processor.prompt_slots.language.auto))?,
            end_of_text: id_for("<|endoftext|>")?,
            pad: id_for("<pad>")?,
            languages,
        };
        for (name, tokenizer_id, config_id) in [
            (
                "the decoder start token",
                specials.decoder_start,
                config.decoder_start_token_id,
            ),
            (
                "<|startoftranscript|>",
                specials.start_of_transcript,
                config.bos_token_id,
            ),
            ("<|endoftext|>", specials.end_of_text, config.eos_token_id),
            ("<pad>", specials.pad, config.pad_token_id),
        ] {
            if tokenizer_id != config_id {
                return Err(Error::TokenizationError(format!(
                    "Cohere Transcribe 2 tokenizer maps {name} to {tokenizer_id}, but config.json says {config_id}"
                )));
            }
        }
        Ok(Self {
            inner,
            specials,
            vocab_size,
        })
    }

    pub fn specials(&self) -> &CohereTranscribe2SpecialTokens {
        &self.specials
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Text of generated ids. Special tokens and ids outside the vocabulary
    /// are dropped, and the text is trimmed, as the reference processor
    /// does.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let kept = ids
            .iter()
            .copied()
            .filter(|id| (*id as usize) < self.vocab_size)
            .collect::<Vec<_>>();
        Ok(self.inner.decode(&kept)?.trim().to_string())
    }

    /// The next UTF-8-safe text delta for one generated id.
    pub fn decode_incrementally(
        &self,
        decoder: &mut IncrementalDecoder,
        id: u32,
    ) -> Result<String> {
        if (id as usize) >= self.vocab_size {
            return Ok(String::new());
        }
        self.inner.decode_incrementally(decoder, id)
    }

    pub fn finish_incremental_decode(&self, decoder: &mut IncrementalDecoder) -> Result<String> {
        self.inner.finish_incremental_decode(decoder)
    }
}

/// Splits a transcript into the words the timestamp heads time and gives
/// each word its CTC labels.
///
/// Words are the pieces of the text tokenizer's normalised text between
/// word-start markers; text written without spaces (Chinese and Japanese)
/// is timed per token instead. A word's labels come from the alignment
/// tokenizer (`alignment_tokenizer/tokenizer.json`), which drops
/// punctuation, after NFKC and case folding, as in the head's training.
pub(crate) struct CohereTranscribe2WordSplitter {
    text: tokenizers::Tokenizer,
    labels: tokenizers::Tokenizer,
    /// The word-start marker, `▁`.
    marker: String,
    /// The marker's id in the alignment vocabulary: the CTC blank.
    blank: u32,
}

impl CohereTranscribe2WordSplitter {
    pub(crate) fn load(
        model_dir: &Path,
        config: &CohereTranscribe2Config,
        processor: &CohereTranscribe2ProcessorConfig,
    ) -> Result<Self> {
        let read = |path: std::path::PathBuf| {
            tokenizers::Tokenizer::from_file(&path).map_err(|error| {
                Error::TokenizationError(format!("Failed to parse {}: {error}", path.display()))
            })
        };
        let text = read(model_dir.join("tokenizer.json"))?;
        let labels = read(model_dir.join("alignment_tokenizer").join("tokenizer.json"))?;
        let marker = processor.prompt_template[0].clone();
        let blank = labels.token_to_id(&marker).ok_or_else(|| {
            Error::TokenizationError(format!(
                "Cohere Transcribe 2 alignment tokenizer has no {marker} token"
            ))
        })?;
        if blank != config.ctc_blank_id() {
            return Err(Error::TokenizationError(format!(
                "Cohere Transcribe 2 alignment tokenizer maps the blank to {blank}, but the CTC head's is {}",
                config.ctc_blank_id()
            )));
        }
        Ok(Self {
            text,
            labels,
            marker,
            blank,
        })
    }

    /// The CTC blank's class.
    pub(crate) fn blank(&self) -> u32 {
        self.blank
    }

    fn fail(error: impl std::fmt::Display) -> Error {
        Error::TokenizationError(format!("Cohere Transcribe 2 word split: {error}"))
    }

    /// The words of `text` in order. `no_space` splits per token.
    fn split(&self, text: &str, no_space: bool) -> Result<Vec<String>> {
        use tokenizers::{Decoder, NormalizedString, Normalizer};
        if no_space {
            let encoding = self.text.encode(text, false).map_err(Self::fail)?;
            return encoding
                .get_tokens()
                .iter()
                .map(|token| match self.text.get_decoder() {
                    Some(decoder) => decoder.decode(vec![token.clone()]).map_err(Self::fail),
                    None => Ok(token.clone()),
                })
                .collect();
        }
        let mut normalized = NormalizedString::from(text);
        if let Some(normalizer) = self.text.get_normalizer() {
            normalizer.normalize(&mut normalized).map_err(Self::fail)?;
        }
        let normalized = normalized.get().replace(' ', &self.marker);
        // Each piece starts at a marker; the marker reads as one space,
        // which a word drops.
        let mut words = Vec::new();
        let mut rest = normalized.as_str();
        while !rest.is_empty() {
            let after = rest.strip_prefix(self.marker.as_str()).unwrap_or(rest);
            let length = after.find(self.marker.as_str()).unwrap_or(after.len());
            words.push(after[..length].to_string());
            rest = &after[length..];
        }
        Ok(words)
    }

    /// Each word of `text` with its CTC labels (none for a word of
    /// punctuation only).
    pub(crate) fn words(&self, text: &str, no_space: bool) -> Result<Vec<(String, Vec<u32>)>> {
        use tokenizers::NormalizedString;
        self.split(text, no_space)?
            .into_iter()
            .map(|word| {
                let mut folded = NormalizedString::from(word.as_str());
                folded.nfkc();
                let folded = super::alignment::case_fold(folded.get());
                let encoding = self.labels.encode(folded, false).map_err(Self::fail)?;
                let labels = encoding
                    .get_ids()
                    .iter()
                    .copied()
                    .filter(|label| *label != self.blank)
                    .collect();
                Ok((word, labels))
            })
            .collect()
    }
}
