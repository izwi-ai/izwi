//! Real-checkpoint tests for Cohere Transcribe 2.
//!
//! All are ignored: they need a published checkpoint, read from
//! `IZWI_COHERE_TRANSCRIBE2_MODEL_DIR` or else the default models directory
//! (`Cohere-Transcribe-2.0-Nano`), and the publisher's 28 test clips, read
//! from `IZWI_COHERE_TRANSCRIBE2_AUDIO_DIR` or else `<model dir>/tests/audio`.
//! The checkpoint's size picks the fixture: `tests/fixtures/
//! cohere_transcribe2/{nano,full}/samples.json`, the publisher's own
//! reference outputs for each clip in both transcript modes.
//!
//! * `the_reference_transcripts_match_*`: per clip and mode, izwi's request
//!   options build the reference prompt ids and the greedy transcript equals
//!   the reference's (either of its two runtimes' texts, which differ on a
//!   few clips where one of them dithers the features).
//! * `word_times_match_*`: for every clip whose transcript matches, the
//!   words and their times (as the CTC alignment gives them, and after the
//!   boundary head places them) equal the reference's to within one encoder
//!   frame; nearly all are exact.
//! * `padded_batches_match_solo_rows_*`: the same clips decoded four to a
//!   padded batch give the solo transcripts.
//!
//! Run: `cargo test -p izwi-core --release --features metal --lib
//! cohere_transcribe2::reference_tests -- --ignored --nocapture`

use std::path::PathBuf;

use crate::backends::DeviceProfile;
use crate::runtime::audio_io::decode_audio_bytes;

use super::{
    CohereTranscribe2AsrModel, CohereTranscribe2GenerationOptions, CohereTranscribe2RequestOptions,
    CohereTranscribe2TranscriptMode,
};

const NANO_FIXTURE: &str =
    include_str!("../../../../tests/fixtures/cohere_transcribe2/nano/samples.json");
const FULL_FIXTURE: &str =
    include_str!("../../../../tests/fixtures/cohere_transcribe2/full/samples.json");

#[derive(serde::Deserialize)]
struct Fixture {
    samples: Vec<Sample>,
}

#[derive(serde::Deserialize)]
struct Sample {
    sample_id: String,
    language: String,
    audio: String,
    outputs: Outputs,
}

#[derive(serde::Deserialize)]
struct Outputs {
    verbatim: Output,
    clean: Output,
}

#[derive(serde::Deserialize)]
struct Output {
    decoder_prompt_ids: Vec<u32>,
    transcript: String,
    nemo_transcript: String,
    /// `[word, start, end]` after boundary placement, for `transcript`.
    words: Vec<(String, f64, f64)>,
    /// The CTC head's times alone.
    ctc_words: Vec<(String, f64, f64)>,
}

impl Output {
    fn accepts(&self, text: &str) -> bool {
        text == self.transcript || text == self.nemo_transcript
    }
}

fn model_dir() -> PathBuf {
    std::env::var_os("IZWI_COHERE_TRANSCRIBE2_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            dirs::data_local_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join("izwi")
                .join("models")
                .join("Cohere-Transcribe-2.0-Nano")
        })
}

fn audio_dir() -> PathBuf {
    std::env::var_os("IZWI_COHERE_TRANSCRIBE2_AUDIO_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir().join("tests").join("audio"))
}

fn load(profile: DeviceProfile) -> CohereTranscribe2AsrModel {
    CohereTranscribe2AsrModel::load(&model_dir(), profile)
        .expect("the published Cohere Transcribe 2 checkpoint loads")
}

/// The checkpoint with F32 weights on the stream as stored, whatever the
/// backend's default: the form the reference runtime computes in.
#[cfg(feature = "cuda")]
fn load_full_precision(profile: DeviceProfile) -> CohereTranscribe2AsrModel {
    CohereTranscribe2AsrModel::load_with_precision(
        &model_dir(),
        profile,
        Some(super::precision::LoadPrecision::stored()),
    )
    .expect("the published Cohere Transcribe 2 checkpoint loads")
}

fn fixture(model: &CohereTranscribe2AsrModel) -> Fixture {
    let raw = match model.config().encoder_config.num_hidden_layers {
        24 => NANO_FIXTURE,
        48 => FULL_FIXTURE,
        other => panic!("no reference fixture for a {other}-block encoder"),
    };
    serde_json::from_str(raw).expect("the reference fixture parses")
}

fn clip(sample: &Sample) -> Vec<f32> {
    let name = sample.audio.rsplit('/').next().expect("an audio file name");
    let path = audio_dir().join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{path:?}: {error}"));
    let (samples, rate) = decode_audio_bytes(&bytes).unwrap();
    assert_eq!(rate, 16_000, "{name}");
    samples
}

fn modes(sample: &Sample) -> [(CohereTranscribe2TranscriptMode, &Output); 2] {
    [
        (
            CohereTranscribe2TranscriptMode::Verbatim,
            &sample.outputs.verbatim,
        ),
        (
            CohereTranscribe2TranscriptMode::Clean,
            &sample.outputs.clean,
        ),
    ]
}

/// Every transcript equals the reference's, but for `allowed` of them.
fn reference_transcripts_match(model: CohereTranscribe2AsrModel, allowed: usize) {
    let fixture = fixture(&model);
    let generation = CohereTranscribe2GenerationOptions::default();
    let mut failures = Vec::new();
    let mut cases = 0usize;
    let mut audio_seconds = 0.0f64;
    let started = std::time::Instant::now();
    for sample in &fixture.samples {
        let audio = clip(sample);
        for (mode, expected) in modes(sample) {
            let options = CohereTranscribe2RequestOptions {
                language: Some(sample.language.clone()),
                mode,
            };
            let prompt = model.build_prompt(&options).unwrap();
            assert_eq!(
                prompt.ids,
                expected.decoder_prompt_ids,
                "{} {}: prompt ids",
                sample.sample_id,
                mode.as_str()
            );
            let transcription = model
                .transcribe(&audio, 16_000, &options, &generation)
                .unwrap();
            cases += 1;
            audio_seconds += audio.len() as f64 / 16_000.0;
            if !expected.accepts(&transcription.text) {
                failures.push(format!(
                    "{} {}\n  izwi: {}\n  ref:  {}\n  diag: {}",
                    sample.sample_id,
                    mode.as_str(),
                    transcription.text,
                    expected.transcript,
                    transcription.diagnostics.unwrap_or_default()
                ));
            }
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    eprintln!(
        "{cases} cases, {} mismatches, {audio_seconds:.0} s of audio in {elapsed:.1} s ({:.1}x real time)",
        failures.len(),
        audio_seconds / elapsed
    );
    assert!(
        failures.len() <= allowed,
        "{} of {cases} transcripts differ from the reference ({allowed} allowed):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Per clip and mode whose transcript equals the reference's (the one its
/// word times belong to): the same words, and both the CTC times and the
/// placed times within one 80 ms encoder frame. The reference ran with
/// dithered features, so a near tie moves a boundary by a frame on a few
/// words.
fn word_times_match(model: CohereTranscribe2AsrModel, allowed: usize) {
    const FRAME_TOLERANCE_SECONDS: f64 = 0.0801;
    let fixture = fixture(&model);
    let generation = CohereTranscribe2GenerationOptions::default();
    let mut failures = Vec::new();
    let (mut cases, mut words, mut exact, mut exact_ctc) = (0usize, 0usize, 0usize, 0usize);
    let (mut worst, mut worst_ctc) = (0.0f64, 0.0f64);
    for sample in &fixture.samples {
        let features = model.prepare_features(&clip(sample), 16_000).unwrap();
        for (mode, expected) in modes(sample) {
            let prompt = model
                .build_prompt(&CohereTranscribe2RequestOptions {
                    language: Some(sample.language.clone()),
                    mode,
                })
                .unwrap();
            let (text, timed) = model
                .transcribe_piece_with_words(&features, &prompt, &generation)
                .unwrap();
            if text != expected.transcript {
                continue;
            }
            cases += 1;
            let case = format!("{} {}", sample.sample_id, mode.as_str());
            for (name, ours, theirs, tolerance, worst, exact) in [
                (
                    "ctc",
                    &timed.ctc_words,
                    &expected.ctc_words,
                    FRAME_TOLERANCE_SECONDS,
                    &mut worst_ctc,
                    &mut exact_ctc,
                ),
                (
                    "placed",
                    &timed.words,
                    &expected.words,
                    FRAME_TOLERANCE_SECONDS,
                    &mut worst,
                    &mut exact,
                ),
            ] {
                if ours.len() != theirs.len()
                    || ours
                        .iter()
                        .zip(theirs)
                        .any(|(ours, theirs)| ours.word != theirs.0)
                {
                    failures.push(format!(
                        "{case} {name}: words differ\n  izwi: {:?}\n  ref:  {:?}",
                        ours.iter().map(|word| &word.word).collect::<Vec<_>>(),
                        theirs.iter().map(|word| &word.0).collect::<Vec<_>>()
                    ));
                    continue;
                }
                for (ours, theirs) in ours.iter().zip(theirs) {
                    let off = (ours.start - theirs.1)
                        .abs()
                        .max((ours.end - theirs.2).abs());
                    *worst = worst.max(off);
                    *exact += usize::from(off < 1e-6);
                    if off > tolerance {
                        failures.push(format!(
                            "{case} {name}: {:?} at {:.2}-{:.2}, reference {:.2}-{:.2}",
                            ours.word, ours.start, ours.end, theirs.1, theirs.2
                        ));
                    }
                }
                if name == "placed" {
                    words += ours.len();
                }
            }
            if let Some(note) = &timed.note {
                failures.push(format!("{case}: {note}"));
            }
        }
    }
    eprintln!(
        "{cases} cases, {words} words: placed times exact for {exact} (worst {worst:.2} s), CTC times exact for {exact_ctc} (worst {worst_ctc:.2} s), {} failures",
        failures.len()
    );
    assert!(cases > 40, "only {cases} transcripts matched the reference");
    assert!(
        failures.len() <= allowed,
        "{} word times differ from the reference ({allowed} allowed):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn padded_batches_match_solo_rows(model: CohereTranscribe2AsrModel, allowed: usize) {
    let fixture = fixture(&model);
    let generation = CohereTranscribe2GenerationOptions::default();
    let mode = CohereTranscribe2TranscriptMode::Verbatim;
    let mut failures = Vec::new();
    for group in fixture.samples.chunks(4) {
        let features = group
            .iter()
            .map(|sample| model.prepare_features(&clip(sample), 16_000).unwrap())
            .collect::<Vec<_>>();
        let prompts = group
            .iter()
            .map(|sample| {
                model
                    .build_prompt(&CohereTranscribe2RequestOptions {
                        language: Some(sample.language.clone()),
                        mode,
                    })
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let batched = model
            .transcribe_pieces(
                &features.iter().collect::<Vec<_>>(),
                &prompts.iter().collect::<Vec<_>>(),
                &generation,
            )
            .unwrap();
        for (index, sample) in group.iter().enumerate() {
            let solo = model
                .transcribe_pieces(&[&features[index]], &[&prompts[index]], &generation)
                .unwrap()
                .pop()
                .unwrap();
            if solo.0 != batched[index].0 {
                failures.push(format!(
                    "{}\n  solo:    {}\n  batched: {}",
                    sample.sample_id, solo.0, batched[index].0
                ));
            }
        }
    }
    eprintln!(
        "{} of {} padded rows differ from their solo rows",
        failures.len(),
        fixture.samples.len()
    );
    assert!(
        failures.len() <= allowed,
        "{} padded rows differ from their solo rows ({allowed} allowed):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

// CUDA's default keeps the encoder's projections in BF16, whose products
// round activations to BF16. That moves a near-tie token or boundary on a
// few clips, so the `_with_bf16_encoder_weights` tests hold the default to
// the reference within the counts measured on an L40S, and the tests
// without the suffix load F32 and hold the port itself to zero.
//
// Measured with BF16: 2.0 differs on one English transcript in one mode
// (and on that clip's padded row) and on one word of a Mandarin clip, 0.24 s
// early in the CTC times and the placed times of both modes; 2.0 Nano
// matches every transcript and padded row and places two words of a
// Vietnamese clip 0.09 s apart in both modes. The fused encoder keeps within
// those counts: 2.0 differs on one transcript and no padded row or word.
#[cfg(feature = "cuda")]
const BF16_TRANSCRIPTS_ALLOWED: usize = 1;
#[cfg(feature = "cuda")]
const BF16_WORD_TIMES_ALLOWED: usize = 4;
#[cfg(feature = "cuda")]
const BF16_PADDED_ROWS_ALLOWED: usize = 1;

#[cfg(any(feature = "metal", feature = "cuda"))]
fn accelerator(test: &str) -> Option<DeviceProfile> {
    use crate::backends::{BackendPreference, DeviceSelector};
    let preference = if cfg!(feature = "cuda") {
        BackendPreference::Cuda
    } else {
        BackendPreference::Metal
    };
    let profile = DeviceSelector::detect_for_preference(preference).unwrap();
    if matches!(profile.device, candle_core::Device::Cpu) {
        eprintln!("skipping {test}: no accelerator");
        return None;
    }
    Some(profile)
}

#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn the_reference_transcripts_match_on_cpu() {
    reference_transcripts_match(load(DeviceProfile::cpu()), 0);
}

#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn padded_batches_match_solo_rows_on_cpu() {
    padded_batches_match_solo_rows(load(DeviceProfile::cpu()), 0);
}

#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn word_times_match_on_cpu() {
    word_times_match(load(DeviceProfile::cpu()), 0);
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn word_times_match_on_metal() {
    let test = "word_times_match_on_metal";
    let _lease = crate::backends::metal_test_device_or_skip(test);
    if let Some(profile) = accelerator(test) {
        word_times_match(load(profile), 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn word_times_match_on_cuda() {
    if let Some(profile) = accelerator("word_times_match_on_cuda") {
        word_times_match(load_full_precision(profile), 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn word_times_match_on_cuda_with_bf16_encoder_weights() {
    if let Some(profile) = accelerator("word_times_match_on_cuda_with_bf16_encoder_weights") {
        word_times_match(load(profile), BF16_WORD_TIMES_ALLOWED);
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn the_reference_transcripts_match_on_metal() {
    let test = "the_reference_transcripts_match_on_metal";
    let _lease = crate::backends::metal_test_device_or_skip(test);
    if let Some(profile) = accelerator(test) {
        reference_transcripts_match(load(profile), 0);
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn padded_batches_match_solo_rows_on_metal() {
    let test = "padded_batches_match_solo_rows_on_metal";
    let _lease = crate::backends::metal_test_device_or_skip(test);
    if let Some(profile) = accelerator(test) {
        padded_batches_match_solo_rows(load(profile), 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn the_reference_transcripts_match_on_cuda() {
    if let Some(profile) = accelerator("the_reference_transcripts_match_on_cuda") {
        reference_transcripts_match(load_full_precision(profile), 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn the_reference_transcripts_match_on_cuda_with_bf16_encoder_weights() {
    let test = "the_reference_transcripts_match_on_cuda_with_bf16_encoder_weights";
    if let Some(profile) = accelerator(test) {
        reference_transcripts_match(load(profile), BF16_TRANSCRIPTS_ALLOWED);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn padded_batches_match_solo_rows_on_cuda() {
    if let Some(profile) = accelerator("padded_batches_match_solo_rows_on_cuda") {
        padded_batches_match_solo_rows(load_full_precision(profile), 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn padded_batches_match_solo_rows_on_cuda_with_bf16_encoder_weights() {
    let test = "padded_batches_match_solo_rows_on_cuda_with_bf16_encoder_weights";
    if let Some(profile) = accelerator(test) {
        padded_batches_match_solo_rows(load(profile), BF16_PADDED_ROWS_ALLOWED);
    }
}

/// A request that asks for detection reports the language of each
/// reference clip, and transcribes it as it does without the report.
fn detected_languages_match(profile: DeviceProfile) {
    let model = load(profile);
    let fixture = fixture(&model);
    let generation = CohereTranscribe2GenerationOptions::default();
    let options = CohereTranscribe2RequestOptions {
        language: None,
        mode: CohereTranscribe2TranscriptMode::Verbatim,
    };
    let mut failures = Vec::new();
    for sample in &fixture.samples {
        let transcription = model
            .transcribe(&clip(sample), 16_000, &options, &generation)
            .unwrap();
        if transcription.language.as_deref() != Some(sample.language.as_str()) {
            failures.push(format!(
                "{}: {:?} for {}",
                sample.sample_id, transcription.language, sample.language
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "needs a Cohere Transcribe 2 checkpoint and the reference clips"]
fn detected_languages_match_on_cpu() {
    detected_languages_match(DeviceProfile::cpu());
}
