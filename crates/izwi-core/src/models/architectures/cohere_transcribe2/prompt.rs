//! Cohere Transcribe 2's decoder prompt: six fixed tokens, no free text.
//!
//! `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>`, then
//! `<|verbatim|>` or `<|clean|>`, then the language token or `<|unklang|>`
//! for detection. Verbatim keeps fillers and repeated words; clean drops
//! both. The model does not report which language it detected.

use crate::error::{Error, Result};

use super::tokenizer::CohereTranscribe2SpecialTokens;

/// Tokens of every prompt.
pub const COHERE_TRANSCRIBE2_PROMPT_TOKENS: usize = 6;

/// The languages the model transcribes, as (code, English name).
pub const COHERE_TRANSCRIBE2_LANGUAGES: &[(&str, &str)] = &[
    ("ar", "Arabic"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("vi", "Vietnamese"),
    ("zh", "Chinese"),
];

/// Languages whose chunks and words are joined without a space.
const NO_SPACE_LANGUAGES: &[&str] = &["zh", "ja"];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CohereTranscribe2TranscriptMode {
    /// Keeps fillers and repeated words.
    #[default]
    Verbatim,
    /// Drops fillers and repeated words.
    Clean,
}

impl CohereTranscribe2TranscriptMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Clean => "clean",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CohereTranscribe2PromptOptions {
    /// The spoken language, when the caller knows it: a code or an English
    /// name. `None` and `auto` let the model detect it.
    pub language: Option<String>,
    pub mode: CohereTranscribe2TranscriptMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereTranscribe2Prompt {
    pub ids: Vec<u32>,
    /// The forced language's code; `None` when the model detects it.
    pub language: Option<&'static str>,
    pub mode: CohereTranscribe2TranscriptMode,
}

impl CohereTranscribe2Prompt {
    /// Whether chunks and words of this request join without a space when
    /// the language is forced.
    pub fn joins_without_space(&self) -> bool {
        self.language
            .is_some_and(|language| NO_SPACE_LANGUAGES.contains(&language))
    }
}

/// The model's code for a requested language: `Ok(None)` for no language or
/// `auto`, an error for a language the model does not transcribe. Accepts a
/// code (`en`), a regional code (`en-US`, `pt_BR`) or an English name.
pub fn resolve_cohere_transcribe2_language(raw: Option<&str>) -> Result<Option<&'static str>> {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(None);
    };
    let lowered = raw.to_lowercase();
    if lowered == "auto" {
        return Ok(None);
    }
    let primary = lowered.split(['-', '_']).next().unwrap_or(&lowered);
    COHERE_TRANSCRIBE2_LANGUAGES
        .iter()
        .find(|(code, name)| *code == primary || name.to_lowercase() == lowered)
        .map(|(code, _)| Some(*code))
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "Cohere Transcribe 2 does not transcribe {raw:?}; supported languages: {}",
                COHERE_TRANSCRIBE2_LANGUAGES
                    .iter()
                    .map(|(code, _)| *code)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })
}

pub fn build_cohere_transcribe2_prompt(
    specials: &CohereTranscribe2SpecialTokens,
    options: &CohereTranscribe2PromptOptions,
) -> Result<CohereTranscribe2Prompt> {
    let language = resolve_cohere_transcribe2_language(options.language.as_deref())?;
    let language_id = match language {
        None => specials.unknown_language,
        Some(code) => *specials.languages.get(code).ok_or_else(|| {
            Error::InvalidInput(format!(
                "this Cohere Transcribe 2 checkpoint has no prompt token for {code:?}"
            ))
        })?,
    };
    let mode_id = match options.mode {
        CohereTranscribe2TranscriptMode::Verbatim => specials.verbatim,
        CohereTranscribe2TranscriptMode::Clean => specials.clean,
    };
    Ok(CohereTranscribe2Prompt {
        ids: vec![
            specials.decoder_start,
            specials.start_of_context,
            specials.start_of_transcript,
            specials.punctuation,
            mode_id,
            language_id,
        ],
        language,
        mode: options.mode,
    })
}

/// Whether text is mostly Chinese characters or kana: how the reference
/// decides to join the chunks of a language-detected request without
/// spaces.
pub fn is_chinese_or_japanese_script(text: &str) -> bool {
    let letters = text
        .chars()
        .filter(|ch| ch.is_alphabetic())
        .collect::<Vec<_>>();
    if letters.is_empty() {
        return false;
    }
    let cjk = letters
        .iter()
        .filter(|ch| is_chinese_or_japanese_char(**ch))
        .count();
    cjk * 2 > letters.len()
}

pub(crate) fn is_chinese_or_japanese_char(ch: char) -> bool {
    matches!(ch as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F
        | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F
        // Hiragana, katakana, its phonetic extensions, half-width katakana.
        | 0x3040..=0x30FF
        | 0x31F0..=0x31FF
        | 0xFF66..=0xFF9F
    )
}

/// Join the transcripts of a long request's chunks: empty chunks dropped,
/// one space between the rest, or none for Chinese and Japanese.
pub fn join_cohere_transcribe2_chunks(texts: &[String], prompt_language: Option<&str>) -> String {
    let parts = texts
        .iter()
        .map(|text| text.trim())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>();
    let unspaced = parts.concat();
    let no_space = match prompt_language {
        Some(language) => NO_SPACE_LANGUAGES.contains(&language),
        None => is_chinese_or_japanese_script(&unspaced),
    };
    if no_space {
        unspaced
    } else {
        parts.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn specials() -> CohereTranscribe2SpecialTokens {
        let languages = [("ar", 28), ("en", 62), ("ja", 98), ("zh", 50)]
            .into_iter()
            .map(|(code, id)| (code.to_string(), id))
            .collect::<BTreeMap<_, _>>();
        CohereTranscribe2SpecialTokens {
            decoder_start: 13_764,
            start_of_context: 7,
            start_of_transcript: 4,
            punctuation: 5,
            verbatim: 221,
            clean: 222,
            unknown_language: 21,
            end_of_text: 3,
            pad: 2,
            languages,
        }
    }

    #[test]
    fn the_prompt_is_the_published_six_tokens() {
        // `decoder_prompt_ids` of the bundled reference outputs.
        let prompt = build_cohere_transcribe2_prompt(
            &specials(),
            &CohereTranscribe2PromptOptions {
                language: Some("ar".into()),
                mode: CohereTranscribe2TranscriptMode::Verbatim,
            },
        )
        .unwrap();
        assert_eq!(prompt.ids, [13_764, 7, 4, 5, 221, 28]);
        assert_eq!(prompt.ids.len(), COHERE_TRANSCRIBE2_PROMPT_TOKENS);
        assert_eq!(prompt.language, Some("ar"));

        let prompt = build_cohere_transcribe2_prompt(
            &specials(),
            &CohereTranscribe2PromptOptions {
                language: None,
                mode: CohereTranscribe2TranscriptMode::Clean,
            },
        )
        .unwrap();
        assert_eq!(prompt.ids, [13_764, 7, 4, 5, 222, 21]);
        assert_eq!(prompt.language, None);
    }

    #[test]
    fn languages_resolve_by_code_region_and_name() {
        assert_eq!(
            resolve_cohere_transcribe2_language(Some("EN")).unwrap(),
            Some("en")
        );
        assert_eq!(
            resolve_cohere_transcribe2_language(Some("pt-BR")).unwrap(),
            Some("pt")
        );
        assert_eq!(
            resolve_cohere_transcribe2_language(Some("Japanese")).unwrap(),
            Some("ja")
        );
        assert_eq!(
            resolve_cohere_transcribe2_language(Some(" auto ")).unwrap(),
            None
        );
        assert_eq!(resolve_cohere_transcribe2_language(None).unwrap(), None);
        let error = resolve_cohere_transcribe2_language(Some("sw"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("supported languages"), "{error}");
    }

    #[test]
    fn chunks_join_by_language_or_script() {
        let texts = vec![
            "Hello there. ".to_string(),
            String::new(),
            " And more.".into(),
        ];
        assert_eq!(
            join_cohere_transcribe2_chunks(&texts, Some("en")),
            "Hello there. And more."
        );
        let texts = vec!["今日は".to_string(), "いい天気です。".to_string()];
        assert_eq!(
            join_cohere_transcribe2_chunks(&texts, Some("ja")),
            "今日はいい天気です。"
        );
        assert_eq!(
            join_cohere_transcribe2_chunks(&texts, None),
            "今日はいい天気です。"
        );
        let texts = vec!["Bonjour".to_string(), "le monde".to_string()];
        assert_eq!(
            join_cohere_transcribe2_chunks(&texts, None),
            "Bonjour le monde"
        );
    }
}
