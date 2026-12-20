//! CPU tests on the synthetic checkpoint: the loader and its folds, padded
//! batches, the decode cache, the stream gauge and whole-request
//! transcription.

use candle_core::Tensor;

use crate::backends::DeviceProfile;

use super::decoder::DecodeState;
use super::frontend::CohereTranscribe2Features;
use super::gauge::StreamGauge;
use super::model::{
    CohereTranscribe2AsrModel, CohereTranscribe2GenerationOptions, CohereTranscribe2RequestOptions,
};
use super::precision::{LoadPrecision, WeightForm};
use super::prompt::CohereTranscribe2TranscriptMode;
use super::synthetic::{synthetic_token_id, SyntheticCohereTranscribe2Checkpoint};

fn load_with(
    checkpoint: &SyntheticCohereTranscribe2Checkpoint,
    weights: WeightForm,
    scale: f64,
) -> CohereTranscribe2AsrModel {
    CohereTranscribe2AsrModel::load_with_precision(
        checkpoint.path(),
        DeviceProfile::cpu(),
        Some(LoadPrecision {
            weights,
            gauge: StreamGauge::scaled(scale).unwrap(),
        }),
    )
    .unwrap()
}

fn load(checkpoint: &SyntheticCohereTranscribe2Checkpoint) -> CohereTranscribe2AsrModel {
    CohereTranscribe2AsrModel::load(checkpoint.path(), DeviceProfile::cpu()).unwrap()
}

/// The state the synthetic checkpoint's model authors for `stage_graphs`,
/// for the tests of the loaded adapter that declares them.
pub(crate) fn cohere_transcribe2_test_physical_state_spec(
    stage_graphs: &[&[crate::engine::StageDescriptor]],
) -> crate::error::Result<super::CohereTranscribe2PhysicalStateSpec> {
    load(&SyntheticCohereTranscribe2Checkpoint::write()).physical_state_spec(stage_graphs)
}

/// A deterministic clip: two tones and a little noise.
fn clip(samples: usize, seed: usize) -> Vec<f32> {
    (0..samples)
        .map(|index| {
            let t = index as f32 / 16_000.0;
            (2.0 * std::f32::consts::PI * (180.0 + 40.0 * seed as f32) * t).sin() * 0.25
                + (2.0 * std::f32::consts::PI * 950.0 * t).sin() * 0.1
                + (((index * 7919 + seed * 104_729) % 211) as f32 / 211.0 - 0.5) * 0.05
        })
        .collect()
}

fn features(
    model: &CohereTranscribe2AsrModel,
    samples: usize,
    seed: usize,
) -> CohereTranscribe2Features {
    model
        .prepare_features(&clip(samples, seed), 16_000)
        .unwrap()
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn max_abs_difference(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(l, r)| (l - r).abs())
        .fold(0.0, f32::max)
}

#[test]
fn the_synthetic_checkpoint_loads_and_transcribes_deterministically() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    assert_eq!(model.sequence_tokens(), 24);
    assert_eq!(model.encoder().blocks(), 3);
    let options = CohereTranscribe2RequestOptions {
        language: Some("en".into()),
        mode: CohereTranscribe2TranscriptMode::Verbatim,
    };
    let generation = CohereTranscribe2GenerationOptions::default();
    let audio = clip(16_000 * 2, 1);
    let first = model
        .transcribe(&audio, 16_000, &options, &generation)
        .unwrap();
    let second = model
        .transcribe(&audio, 16_000, &options, &generation)
        .unwrap();
    assert_eq!(first.text, second.text);
    assert_eq!(first.language.as_deref(), Some("en"));
    let diagnostics = first.diagnostics.unwrap();
    assert_eq!(diagnostics["pieces"], 1);
    assert!(diagnostics["generated_tokens"].as_u64().unwrap() <= 18);

    let detected = model
        .transcribe(
            &audio,
            16_000,
            &CohereTranscribe2RequestOptions::default(),
            &generation,
        )
        .unwrap();
    // The language the decoder hears, of the two this checkpoint knows.
    assert!(matches!(detected.language.as_deref(), Some("en" | "ja")));
}

#[test]
fn requests_the_model_cannot_serve_are_refused() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let generation = CohereTranscribe2GenerationOptions::default();
    let error = model
        .transcribe(
            &clip(8_000, 0),
            8_000,
            &CohereTranscribe2RequestOptions::default(),
            &generation,
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("16000 Hz"), "{error}");
    let error = model
        .transcribe(
            &clip(8_000, 0),
            16_000,
            &CohereTranscribe2RequestOptions {
                language: Some("sw".into()),
                ..Default::default()
            },
            &generation,
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("supported languages"), "{error}");
    // A language the model lists but this checkpoint's prompt does not.
    let error = model
        .transcribe(
            &clip(8_000, 0),
            16_000,
            &CohereTranscribe2RequestOptions {
                language: Some("de".into()),
                ..Default::default()
            },
            &generation,
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("no prompt token"), "{error}");
}

#[test]
fn a_truncated_or_relaid_checkpoint_fails_by_tensor_name() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write_with(|tensors| {
        tensors.remove("encoder.layers.1.conv.batch_norm.running_var");
    });
    let error = CohereTranscribe2AsrModel::load(checkpoint.path(), DeviceProfile::cpu())
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("layers.1.conv.batch_norm.running_var"),
        "{error}"
    );
}

/// A row encodes to the same values alone and padded beside a longer row,
/// and decodes to the same tokens.
#[test]
fn a_padded_batch_matches_each_row_alone() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let long = features(&model, 16_000 * 3, 1);
    let short = features(&model, 16_000 + 1_234, 2);
    let tiny = features(&model, 4_000, 3);
    let taps = [0, 1];

    let batched = model.encode(&[&long, &short, &tiny], &taps).unwrap();
    assert_eq!(batched.frames, [38, 14, 4]);
    let (_, time, width) = batched.hidden.dims3().unwrap();
    assert_eq!(time, 38);
    for (row, alone) in [&long, &short, &tiny].into_iter().enumerate() {
        let solo = model.encode(&[alone], &taps).unwrap();
        let frames = solo.frames[0];
        assert_eq!(frames, batched.frames[row]);
        let pairs = std::iter::once((&solo.hidden, &batched.hidden))
            .chain(solo.taps.iter().zip(batched.taps.iter()));
        for (solo_tensor, batched_tensor) in pairs {
            let padded = batched_tensor
                .narrow(0, row, 1)
                .unwrap()
                .narrow(1, 0, frames)
                .unwrap();
            let difference = max_abs_difference(&values(solo_tensor), &values(&padded));
            assert!(difference < 2e-5, "row {row} differs by {difference}");
        }
        assert_eq!(solo.hidden.dims3().unwrap().2, width);
    }

    let prompt = model
        .build_prompt(&CohereTranscribe2RequestOptions::default())
        .unwrap();
    let memory = model.cross_memory(&batched).unwrap();
    let batched_rows = model
        .decode_greedy(&memory, &[&prompt, &prompt, &prompt], 18)
        .unwrap();
    for (row, alone) in [&long, &short, &tiny].into_iter().enumerate() {
        let solo = model.encode(&[alone], &[]).unwrap();
        let memory = model.cross_memory(&solo).unwrap();
        let solo_rows = model.decode_greedy(&memory, &[&prompt], 18).unwrap();
        assert_eq!(solo_rows[0].ids, batched_rows[row].ids, "row {row}");
        assert_eq!(solo_rows[0].finished, batched_rows[row].finished);
    }
}

/// Decoding token by token on the cache gives the logits of running the
/// whole prefix at once.
#[test]
fn cached_steps_match_one_pass_over_the_prefix() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let clip = features(&model, 16_000 * 2, 4);
    let encoded = model.encode(&[&clip], &[]).unwrap();
    let memory = model.cross_memory(&encoded).unwrap();
    let prompt = model
        .build_prompt(&CohereTranscribe2RequestOptions::default())
        .unwrap();
    let mut sequence = prompt.ids.clone();
    sequence.extend([20, 31, 14, 45, 22]);

    let mut whole = DecodeState::default();
    let reference = model
        .decoder()
        .step(&sequence, &mut whole, &memory)
        .unwrap();
    assert_eq!(whole.tokens(), sequence.len());

    let mut stepped = DecodeState::default();
    let mut logits = model
        .decoder()
        .step(&sequence[..6], &mut stepped, &memory)
        .unwrap();
    for token in &sequence[6..] {
        logits = model
            .decoder()
            .step(&[*token], &mut stepped, &memory)
            .unwrap();
    }
    let difference = max_abs_difference(&values(&reference), &values(&logits));
    assert!(difference < 2e-5, "cached decode differs by {difference}");
}

/// Multiplying the residual stream by a power of two (and its epsilons and
/// raw readers to match) changes no output bit.
#[test]
fn a_regauged_stream_gives_identical_outputs() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let stored = load_with(&checkpoint, WeightForm::F32, 1.0);
    let regauged = load_with(&checkpoint, WeightForm::F32, 64.0);
    assert!(stored.gauge().is_stored());
    assert_eq!(regauged.gauge().scale(), 64.0);
    let clip = features(&stored, 16_000 * 2, 5);
    let prompt = stored
        .build_prompt(&CohereTranscribe2RequestOptions::default())
        .unwrap();

    let stored_encoded = stored.encode(&[&clip], &[1]).unwrap();
    let regauged_encoded = regauged.encode(&[&clip], &[1]).unwrap();
    // The normalised output is the same bits; the raw stream is 64 times
    // larger, exactly.
    assert_eq!(
        values(&stored_encoded.hidden),
        values(&regauged_encoded.hidden)
    );
    let scaled_tap = values(&stored_encoded.taps[0])
        .into_iter()
        .map(|value| value * 64.0)
        .collect::<Vec<_>>();
    assert_eq!(scaled_tap, values(&regauged_encoded.taps[0]));

    let stored_memory = stored.cross_memory(&stored_encoded).unwrap();
    let regauged_memory = regauged.cross_memory(&regauged_encoded).unwrap();
    let mut stored_state = DecodeState::default();
    let mut regauged_state = DecodeState::default();
    let stored_logits = stored
        .decoder()
        .step(&prompt.ids, &mut stored_state, &stored_memory)
        .unwrap();
    let regauged_logits = regauged
        .decoder()
        .step(&prompt.ids, &mut regauged_state, &regauged_memory)
        .unwrap();
    assert_eq!(values(&stored_logits), values(&regauged_logits));
}

#[test]
fn long_audio_is_transcribed_in_pieces_and_joined() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let audio = clip(16_000 * 80, 6);
    let transcription = model
        .transcribe(
            &audio,
            16_000,
            &CohereTranscribe2RequestOptions {
                language: Some("en".into()),
                mode: CohereTranscribe2TranscriptMode::Clean,
            },
            &CohereTranscribe2GenerationOptions {
                max_new_tokens: Some(4),
                word_timestamps: false,
            },
        )
        .unwrap();
    let diagnostics = transcription.diagnostics.unwrap();
    assert_eq!(diagnostics["pieces"], 3);
    assert_eq!(diagnostics["transcript_mode"], "clean");
    assert!(diagnostics["generated_tokens"].as_u64().unwrap() <= 12);
}

#[test]
fn the_prompt_uses_the_checkpoints_own_token_ids() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let prompt = model
        .build_prompt(&CohereTranscribe2RequestOptions {
            language: Some("ja".into()),
            mode: CohereTranscribe2TranscriptMode::Clean,
        })
        .unwrap();
    assert_eq!(
        prompt.ids,
        [
            model.tokenizer().specials().decoder_start,
            synthetic_token_id("<|startofcontext|>"),
            synthetic_token_id("<|startoftranscript|>"),
            synthetic_token_id("<|pnc|>"),
            synthetic_token_id("<|clean|>"),
            synthetic_token_id("<|ja|>"),
        ]
    );
    assert!(prompt.joins_without_space());
}

/// The engine's route (one row, self-attention in a paged cache) emits what
/// the lockstep route does, and streams text that adds up to it.
#[test]
fn the_paged_route_matches_the_lockstep_route() {
    use crate::models::shared::attention::physical::test_physical_caches_on;

    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let decoder = &model.config().decoder_config;
    let generation = CohereTranscribe2GenerationOptions::default();
    for (seed, mode) in [
        (1, CohereTranscribe2TranscriptMode::Verbatim),
        (2, CohereTranscribe2TranscriptMode::Clean),
    ] {
        let audio = clip(16_000 + 4_000 * seed, seed);
        let options = CohereTranscribe2RequestOptions {
            language: Some("en".into()),
            mode,
        };
        let expected = model
            .transcribe(&audio, 16_000, &options, &generation)
            .unwrap();
        let mut cache = test_physical_caches_on(
            &model.device().device,
            decoder.num_hidden_layers,
            decoder.num_key_value_heads,
            decoder.head_dim,
            model.sequence_tokens(),
            1,
        )
        .pop()
        .unwrap();
        let mut streamed = String::new();
        let mut on_delta = |delta: &str| streamed.push_str(delta);
        let paged = model
            .transcribe_physical(
                &audio,
                16_000,
                &options,
                &generation,
                &mut cache,
                Some(&mut on_delta),
            )
            .unwrap();
        assert_eq!(paged.text, expected.text);
        assert_eq!(paged.language, expected.language);
        assert_eq!(streamed, paged.text);
        assert_eq!(
            paged.diagnostics.as_ref().unwrap()["generated_tokens"],
            expected.diagnostics.as_ref().unwrap()["generated_tokens"]
        );
        // A used cache is refused rather than decoded over.
        assert!(model
            .transcribe_physical(&audio, 16_000, &options, &generation, &mut cache, None)
            .is_err());
    }
}

/// F16 weights on the regauged stream halve the dense projections and
/// leave the transcript alone.
#[test]
fn f16_weights_keep_the_transcript_and_halve_the_projections() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let full = load_with(&checkpoint, WeightForm::F32, 1.0);
    let half = load_with(&checkpoint, WeightForm::F16, 64.0);
    assert_eq!(half.weight_form(), WeightForm::F16);
    assert!(half.resident_bytes() < full.resident_bytes());
    let clip = features(&full, 16_000 * 2, 3);
    let full_encoded = full.encode(&[&clip], &[]).unwrap();
    let half_encoded = half.encode(&[&clip], &[]).unwrap();
    // The encoder output is normalised, so it is the same in either gauge.
    let difference =
        max_abs_difference(&values(&full_encoded.hidden), &values(&half_encoded.hidden));
    assert!(
        difference < 2e-2,
        "F16 weights moved the encoder output by {difference}"
    );
    let options = CohereTranscribe2RequestOptions::default();
    let generation = CohereTranscribe2GenerationOptions::default();
    let audio = clip_audio();
    assert_eq!(
        half.transcribe(&audio, 16_000, &options, &generation)
            .unwrap()
            .text,
        full.transcribe(&audio, 16_000, &options, &generation)
            .unwrap()
            .text
    );
}

fn clip_audio() -> Vec<f32> {
    clip(16_000 * 2, 3)
}

#[test]
fn a_request_style_maps_to_the_models_two_modes() {
    use crate::engine::AsrTranscriptStyle;

    let style = |digits, filler, verbatim| AsrTranscriptStyle {
        digits,
        filler,
        verbatim,
    };
    let mode = |style: &AsrTranscriptStyle| {
        CohereTranscribe2RequestOptions::from_request(Some("en"), style).map(|options| options.mode)
    };
    let verbatim = CohereTranscribe2TranscriptMode::Verbatim;
    let clean = CohereTranscribe2TranscriptMode::Clean;
    assert_eq!(mode(&style(None, None, None)).unwrap(), verbatim);
    assert_eq!(
        mode(&style(None, Some(true), Some(true))).unwrap(),
        verbatim
    );
    assert_eq!(mode(&style(None, Some(false), None)).unwrap(), clean);
    assert_eq!(mode(&style(None, None, Some(false))).unwrap(), clean);
    assert!(mode(&style(Some(true), None, None)).is_err());
    assert!(mode(&style(None, Some(true), Some(false))).is_err());
    assert!(
        CohereTranscribe2RequestOptions::from_request(Some("sw"), &style(None, None, None))
            .is_err()
    );
    assert!(CohereTranscribe2RequestOptions::from_request(None, &style(None, None, None)).is_ok());
}

/// Rows decoded together as retained rows (each with its cross-attention
/// memory in a static slot, joining and finishing at different steps) give
/// what each gives through the atomic paged route: text, token count,
/// streamed text and word times. Encoded one row a pass, the word times
/// are the atomic route's exactly; encoded in one padded pass they are
/// within an encoder frame (a padded pass differs from a solo one in the
/// last bits, and this checkpoint's random boundary scores are nearly
/// flat).
#[test]
fn retained_rows_match_the_atomic_route() {
    retained_rows_against_the_atomic_route(false, 1);
    retained_rows_against_the_atomic_route(true, 1);
}

/// A quantum of several steps, rows granted different counts, decodes what
/// single steps decode: the same transcripts, streams and diagnostics.
#[test]
fn retained_rows_decode_the_same_in_quanta_of_several_steps() {
    retained_rows_against_the_atomic_route(false, 3);
    retained_rows_against_the_atomic_route(true, 4);
}

fn retained_rows_against_the_atomic_route(one_encoder_pass: bool, quantum: usize) {
    use std::sync::Arc;

    use crate::engine::test_retained_static_runtime;
    use crate::kv::v2::StateDType;
    use crate::models::shared::attention::physical::test_physical_caches_on;

    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let decoder = &model.config().decoder_config;
    // (samples, seed, mode, word times, the step the row joins at)
    let rows = [
        (
            16_000,
            1,
            CohereTranscribe2TranscriptMode::Verbatim,
            true,
            0,
        ),
        (41_000, 2, CohereTranscribe2TranscriptMode::Clean, false, 0),
        (
            27_500,
            3,
            CohereTranscribe2TranscriptMode::Verbatim,
            true,
            3,
        ),
    ];
    let mut caches = test_physical_caches_on(
        &model.device().device,
        decoder.num_hidden_layers,
        decoder.num_key_value_heads,
        decoder.head_dim,
        model.sequence_tokens(),
        2 * rows.len(),
    );
    let runtime = Arc::new(test_retained_static_runtime(
        &model.device().device,
        StateDType::F32,
        &(0..decoder.num_hidden_layers as u32).collect::<Vec<_>>(),
        decoder.num_attention_heads as u32,
        decoder.head_dim as u32,
        512,
        rows.len() as u32,
    ));

    let mut expected = Vec::new();
    let mut host = Vec::new();
    let mut requests = Vec::new();
    for (samples, seed, mode, word_timestamps, _) in rows {
        let audio = clip(samples, seed);
        let options = CohereTranscribe2RequestOptions {
            language: Some("en".into()),
            mode,
        };
        let generation = CohereTranscribe2GenerationOptions {
            // One row stops at a budget: it must end in the step that
            // emits the budget's last token, as the atomic route does.
            max_new_tokens: (seed == 2).then_some(3),
            word_timestamps,
        };
        let mut cache = caches.pop().unwrap();
        expected.push(
            model
                .transcribe_physical(&audio, 16_000, &options, &generation, &mut cache, None)
                .unwrap(),
        );
        host.push(
            model
                .prepare_host_features(&audio, 16_000, word_timestamps)
                .unwrap(),
        );
        requests.push((options, generation));
    }
    let windows = if !one_encoder_pass {
        host.iter()
            .map(|row| {
                model
                    .prepare_window_batch_from_features(&[row])
                    .unwrap()
                    .pop()
                    .unwrap()
            })
            .collect()
    } else {
        model
            .prepare_window_batch_from_features(&host.iter().collect::<Vec<_>>())
            .unwrap()
    };
    assert_eq!(windows.len(), rows.len());
    assert!(windows[0].cross_memory_tokens() < windows[1].cross_memory_tokens());
    assert!(windows[0].times_words() && !windows[1].times_words());

    let mut states = Vec::new();
    for (window, (options, generation)) in windows.iter().zip(&requests) {
        let sequence = runtime.register_sequence().unwrap();
        let mut state = model
            .begin_resumable_prefill_from_prepared_window(
                window,
                options,
                generation,
                caches.pop().unwrap(),
                Arc::clone(&runtime),
                sequence,
            )
            .unwrap();
        assert_eq!(state.prefill_token_count(), 6);
        // The prompt in two spans, as a scheduler may split it.
        assert!(!model.continue_resumable_prefill(&mut state, 0, 4).unwrap());
        assert!(model.continue_resumable_prefill(&mut state, 4, 6).unwrap());
        state.take_managed_write_completions();
        states.push(state);
    }
    let mut streamed = vec![String::new(); rows.len()];
    let mut finished: Vec<Option<String>> = vec![None; rows.len()];
    for step in (0..model.sequence_tokens() + 2).step_by(quantum) {
        let mut batch = Vec::new();
        let mut members = Vec::new();
        for (index, state) in states.iter_mut().enumerate() {
            if rows[index].4 <= step && finished[index].is_none() {
                members.push(index);
                batch.push(state);
            }
        }
        if batch.is_empty() {
            if finished.iter().all(Option::is_some) {
                break;
            }
            continue;
        }
        // Rows are granted different step counts, as a scheduler may.
        let steps = members
            .iter()
            .map(|index| quantum.saturating_sub(index % 2).max(1))
            .collect::<Vec<_>>();
        let stepped = if quantum == 1 {
            model.decode_step_retained_batch(&mut batch).unwrap()
        } else {
            model
                .decode_quantum_retained_batch(&mut batch, &steps)
                .unwrap()
        };
        for (index, step) in members.into_iter().zip(stepped) {
            streamed[index].push_str(&step.delta);
            if step.finished {
                finished[index] = Some(step.text);
            }
        }
        for state in &mut states {
            state.take_managed_write_completions();
        }
    }
    for (index, state) in states.iter().enumerate() {
        let text = finished[index].as_ref().expect("every row finishes");
        let want = &expected[index];
        assert_eq!(text, &want.text, "row {index}");
        assert_eq!(&streamed[index], text, "row {index} stream");
        let diagnostics = model.retained_terminal_diagnostics(state).unwrap();
        let reference = want.diagnostics.as_ref().unwrap();
        for key in [
            "generated_tokens",
            "pieces_at_token_limit",
            "encoder_frames",
        ] {
            assert_eq!(diagnostics[key], reference[key], "row {index} {key}");
        }
        let words = |value: &serde_json::Value| {
            value
                .get("timestamp_words")
                .and_then(|words| words.as_array())
                .map(|words| {
                    words
                        .iter()
                        .map(|word| {
                            (
                                word["word"].as_str().unwrap().to_string(),
                                word["start_time_seconds"].as_f64().unwrap(),
                                word["end_time_seconds"].as_f64().unwrap(),
                            )
                        })
                        .collect::<Vec<_>>()
                })
        };
        let (got, want) = (words(&diagnostics), words(reference));
        assert_eq!(got.is_some(), rows[index].3, "row {index} times words");
        if !one_encoder_pass {
            assert_eq!(got, want, "row {index} word times");
        } else if let (Some(got), Some(want)) = (got, want) {
            assert_eq!(got.len(), want.len());
            for (got, want) in got.iter().zip(&want) {
                assert_eq!(got.0, want.0);
                assert!((got.1 - want.1).abs() < 0.0801 && (got.2 - want.2).abs() < 0.0801);
            }
        }
    }
    // A finished row frees its slot.
    drop(states);
    for _ in 0..rows.len() {
        runtime.register_sequence().unwrap();
    }
}

/// A pass's workspace is priced for the encoder rows of the longest window.
/// A bucket of shorter rows takes more of them, never past that workspace
/// whatever rows of the bucket arrive, and the longest bucket keeps the
/// encoder rows.
#[test]
fn an_encoder_pass_takes_more_rows_of_a_shorter_bucket_in_the_same_workspace() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let hop = model.frontend().hop();
    let longest = model.frontend().max_chunk_samples();
    let (encoder_rows, pass_rows) = (8, 32);
    let budget = model
        .window_max_batch_workspace_bytes(encoder_rows)
        .unwrap();
    let mut widths = Vec::new();
    for words in [false, true] {
        let mut samples = hop;
        loop {
            let samples_here = samples.min(longest);
            let row = model
                .window_preparation_geometry(samples_here, 16_000, words)
                .unwrap();
            let rows = model
                .encoder_pass_rows_for_bucket(row.batch_bucket(), pass_rows, budget)
                .unwrap();
            assert!((1..=pass_rows).contains(&rows));
            let batch = model
                .window_preparation_batch_geometry(&vec![row; rows])
                .unwrap();
            assert!(
                batch.workspace_bytes <= budget,
                "{} mel frames at {rows} rows: {} of {budget} bytes",
                row.mel_frames,
                batch.workspace_bytes
            );
            widths.push((row.mel_frames, words, rows));
            if samples_here == longest {
                // The longest window is what the workspace is priced for.
                assert!(rows >= encoder_rows, "{rows} rows of the longest window");
                if words {
                    assert_eq!(rows, encoder_rows);
                }
                break;
            }
            samples += (samples / 5).max(hop);
        }
    }
    // Shorter rows never get a narrower pass, and the shortest fill it.
    for pair in widths.windows(2) {
        if pair[0].1 == pair[1].1 {
            assert!(pair[0].2 >= pair[1].2, "{pair:?}");
        }
    }
    assert_eq!(widths[0].2, pass_rows);
    // A budget below one row still passes a row.
    assert_eq!(
        model
            .encoder_pass_rows_for_bucket(40, pass_rows, 1)
            .unwrap(),
        1
    );
}

/// A batch whose padding exceeds its useful work is refused whole by the
/// preparation stage (`max_padding_basis_points`), so the batcher's bucket
/// must rule such batches out: any rows of one bucket, at any width.
#[test]
fn rows_of_one_encoder_bucket_never_pad_past_their_useful_work() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let hop = model.frontend().hop();
    let longest = model.frontend().max_chunk_samples();
    let mut geometries = Vec::new();
    for words in [false, true] {
        let mut samples = hop;
        while samples <= longest {
            for offset in [0, hop, 7 * hop] {
                if samples + offset <= longest {
                    geometries.push(
                        model
                            .window_preparation_geometry(samples + offset, 16_000, words)
                            .unwrap(),
                    );
                }
            }
            samples += (samples / 9).max(hop);
        }
        geometries.push(
            model
                .window_preparation_geometry(longest, 16_000, words)
                .unwrap(),
        );
    }
    let mut buckets = std::collections::BTreeMap::<usize, Vec<_>>::new();
    for geometry in geometries {
        buckets
            .entry(geometry.batch_bucket())
            .or_default()
            .push(geometry);
    }
    assert!(buckets.len() > 4, "the sweep covers several buckets");
    for rows in buckets.values() {
        let shortest = *rows.iter().min_by_key(|row| row.mel_frames).unwrap();
        let longest = *rows.iter().max_by_key(|row| row.mel_frames).unwrap();
        // The worst batch of a bucket: one longest row, the rest shortest.
        for width in [2, 8, 32, 64] {
            let mut batch = vec![shortest; width - 1];
            batch.push(longest);
            let geometry = model.window_preparation_batch_geometry(&batch).unwrap();
            let useful: u64 = batch.iter().map(|row| row.useful_tensor_elements).sum();
            let materialized = geometry.materialized_tensor_elements_per_row * width as u64;
            assert!(
                materialized - useful <= useful,
                "{} and {} mel frames at width {width}: {materialized} materialized for {useful} useful",
                shortest.mel_frames,
                longest.mel_frames
            );
        }
    }
}

/// A request that asks for detection reports a language the model knows,
/// the one its decoder scores highest at the prompt's language slot; a
/// request that names its language reports that one.
#[test]
fn a_request_without_a_language_reports_the_one_the_decoder_hears() {
    let checkpoint = SyntheticCohereTranscribe2Checkpoint::write();
    let model = load(&checkpoint);
    let audio = (0..16_000 * 2)
        .map(|index| (index as f32 * 0.02).sin() * 0.3)
        .collect::<Vec<_>>();
    let generation = CohereTranscribe2GenerationOptions::default();
    let transcribe = |language: Option<&str>| {
        model
            .transcribe(
                &audio,
                16_000,
                &CohereTranscribe2RequestOptions {
                    language: language.map(str::to_string),
                    mode: CohereTranscribe2TranscriptMode::Verbatim,
                },
                &generation,
            )
            .unwrap()
    };
    let heard = transcribe(None);
    let language = heard.language.as_deref().expect("a detected language");
    assert!(["en", "ja"].contains(&language), "{language}");
    // `auto` is the same request.
    let auto = transcribe(Some("auto"));
    assert_eq!(
        (auto.text, auto.language),
        (heard.text.clone(), heard.language.clone())
    );
    assert_eq!(transcribe(Some("ja")).language.as_deref(), Some("ja"));
}
