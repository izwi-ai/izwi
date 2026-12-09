//! Golden parity of the host trunk against the reference implementation on
//! the tiny checkpoint (`tests/fixtures/qwen4_golden`, F64 reference
//! outputs): every layer's residual, the final hidden state and the logits,
//! for a full prefill, a cached decode, a chunked prefill that crosses the
//! sparse-attention threshold, and decode rows batched across sequences.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use safetensors::tensor::Dtype;
use safetensors::SafeTensors;

use super::checkpoint::Qwen4Checkpoint;
use super::config::Qwen4Config;
use super::linear::KernelPhase;
use super::rope::PositionPlan;
use super::state::Qwen4SequenceState;
use super::trunk::{kv_layers, Qwen4CpuPrecision, Qwen4Trunk, Segment};
use crate::backends::kv::{CpuKvArena, KvArena, KvArenaConfig, KvLayerConfig};
use crate::backends::BackendKind;
use crate::engine::ModelInstanceId;
use crate::kv::{CacheBlockRef, KvArenaId, KvGroupId, KvLayerBinding};
use crate::models::shared::attention::physical::PhysicalPagedKvCache;

pub(crate) fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4_golden")
}

pub(crate) struct Golden {
    bytes: Vec<u8>,
}

impl Golden {
    pub(crate) fn load() -> Self {
        Self::load_file("golden.safetensors")
    }

    /// Another golden file of the fixture (`golden_mtp.safetensors`).
    pub(crate) fn load_file(name: &str) -> Self {
        Self {
            bytes: std::fs::read(golden_dir().join(name)).unwrap(),
        }
    }

    fn tensors(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).unwrap()
    }

    pub(crate) fn f32(&self, name: &str) -> Vec<f32> {
        let tensors = self.tensors();
        let view = tensors.tensor(name).unwrap();
        assert_eq!(view.dtype(), Dtype::F32, "{name}");
        view.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    pub(crate) fn i64(&self, name: &str) -> Vec<i64> {
        let tensors = self.tensors();
        let view = tensors.tensor(name).unwrap();
        assert_eq!(view.dtype(), Dtype::I64, "{name}");
        view.data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect()
    }

    pub(crate) fn tokens(&self, name: &str) -> Vec<u32> {
        self.i64(name).into_iter().map(|t| t as u32).collect()
    }
}

/// Independent F32 caches of `capacity` tokens for `rows` sequences in one
/// CPU arena with the family's paged layers.
pub(crate) fn test_caches(
    config: &Qwen4Config,
    capacity: usize,
    rows: usize,
) -> Vec<PhysicalPagedKvCache> {
    test_caches_on(
        config,
        capacity,
        rows,
        &candle_core::Device::Cpu,
        candle_core::DType::F32,
    )
}

/// [`test_caches`] in one `dtype` arena on `device`.
pub(crate) fn test_caches_on(
    config: &Qwen4Config,
    capacity: usize,
    rows: usize,
    device: &candle_core::Device,
    dtype: candle_core::DType,
) -> Vec<PhysicalPagedKvCache> {
    test_caches_with(&kv_layers(config), capacity, rows, device, dtype)
}

/// [`test_caches_on`] binding `layers` (`(model_layer, kv_heads, key_dim,
/// value_dim)`, as [`kv_layers`] lists them).
pub(crate) fn test_caches_with(
    layers: &[(u32, usize, usize, usize)],
    capacity: usize,
    rows: usize,
    device: &candle_core::Device,
    dtype: candle_core::DType,
) -> Vec<PhysicalPagedKvCache> {
    // The CUDA paged kernels take pages of 16, 32 or 64 tokens (as the
    // server negotiates); the CPU and Metal arenas keep the small page.
    let page_tokens = if device.is_cuda() { 16usize } else { 8usize };
    let pages = capacity.div_ceil(page_tokens);
    let id = KvArenaId {
        model_instance: ModelInstanceId::new(4_004),
        backend: match device {
            candle_core::Device::Cpu => BackendKind::Cpu,
            candle_core::Device::Metal(_) => BackendKind::Metal,
            candle_core::Device::Cuda(_) => BackendKind::Cuda,
        },
        device_ordinal: (!device.is_cpu()).then_some(0),
        generation: 1,
    };
    let group = KvGroupId::new(1);
    let bindings = layers
        .iter()
        .enumerate()
        .map(|(physical, layer)| KvLayerBinding {
            model_layer: layer.0,
            physical_layer: physical as u32,
        })
        .collect::<Vec<_>>();
    let config = KvArenaConfig {
        id,
        group,
        page_tokens: page_tokens as u32,
        capacity_pages: (pages * rows) as u32,
        growth: None,
        dtype,
        layers: bindings
            .iter()
            .zip(layers)
            .map(|(&binding, &(_, heads, key, value))| KvLayerConfig {
                binding,
                num_kv_heads: heads as u32,
                key_head_dim: key as u32,
                value_head_dim: value as u32,
            })
            .collect(),
    };
    let arena: Arc<dyn KvArena> = if device.is_cpu() {
        Arc::new(CpuKvArena::new(config).unwrap())
    } else {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            Arc::new(
                crate::backends::kv::CandleAcceleratorKvArena::new_mutation_only(
                    config,
                    device.clone(),
                )
                .unwrap(),
            )
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        unreachable!("no accelerator in this build")
    };
    (0..rows)
        .map(|row| {
            let blocks = (row * pages..(row + 1) * pages)
                .map(|index| CacheBlockRef {
                    arena: id,
                    group,
                    index: index as u32,
                    slot_generation: 1,
                })
                .collect();
            PhysicalPagedKvCache::new(arena.clone(), bindings.clone(), blocks, 0).unwrap()
        })
        .collect()
}

pub(crate) fn tiny() -> (Qwen4Config, Qwen4Trunk) {
    tiny_in(Qwen4CpuPrecision::F32)
}

pub(crate) fn tiny_in(precision: Qwen4CpuPrecision) -> (Qwen4Config, Qwen4Trunk) {
    let dir = golden_dir();
    let config = Qwen4Config::load(&dir).unwrap();
    let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
    let trunk = Qwen4Trunk::load(&checkpoint, &config, precision).unwrap();
    (config, trunk)
}

/// The tiny trunk (F32) on a geometry that serves the MTP head.
pub(crate) fn tiny_serving_mtp() -> (Qwen4Config, Qwen4Trunk) {
    let dir = golden_dir();
    let config = Qwen4Config::load(&dir).unwrap().serving_mtp().unwrap();
    let checkpoint = Qwen4Checkpoint::open(&dir, &config).unwrap();
    let trunk = Qwen4Trunk::load(&checkpoint, &config, Qwen4CpuPrecision::F32).unwrap();
    (config, trunk)
}

/// Worst absolute difference relative to the reference's largest magnitude.
pub(crate) fn relative_max(ours: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(ours.len(), reference.len());
    let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    ours.iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
        / scale
}

fn rows(values: &[f32], width: usize, range: std::ops::Range<usize>) -> &[f32] {
    &values[range.start * width..range.end * width]
}

const TOLERANCE: f32 = 2e-5;

#[test]
fn ngram_rows_match_the_reference() {
    let golden = Golden::load();
    let (config, trunk) = tiny();
    let tokens = golden.tokens("text.input_ids");
    let ple_index = 0;
    let hasher = super::ngram::NgramHasher::new(&config.ple, config.vocab, ple_index);
    let start = super::ngram::NgramContext::start(config.ple.context(), config.ple.segment_token);
    let ours = hasher.rows(&start, &tokens);
    let expected = golden
        .i64("text.ngram_rows")
        .into_iter()
        .map(|r| r as u64)
        .collect::<Vec<_>>();
    assert_eq!(ours, expected);
    // The fixture puts the segment token inside the sequence.
    assert!(tokens.contains(&config.ple.segment_token));
    drop(trunk);
}

#[test]
fn a_full_prefill_matches_every_layer_and_the_logits() {
    let golden = Golden::load();
    let (config, trunk) = tiny();
    let tokens = golden.tokens("text.input_ids");
    let n = tokens.len();
    let mut caches = test_caches(&config, 64, 1);
    let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
    let mut trace = Vec::new();
    let hidden = trunk
        .forward(
            &mut [Segment {
                tokens: &tokens,
                embeds: None,
                state: &mut state,
                cache: &mut caches[0],
            }],
            KernelPhase::Span,
            Some(&mut trace),
        )
        .unwrap();
    assert_eq!(trace.len(), config.layer_count());
    // hidden.0 is the input; hidden.{l + 1} the output of layer l (the last
    // layer's output is not recorded: hidden.8 is the final hidden state).
    let input = golden.f32("text.hidden.0");
    assert_eq!(input.len(), n * config.stream_width());
    for layer in 0..config.layer_count() - 1 {
        let expected = golden.f32(&format!("text.hidden.{}", layer + 1));
        let error = relative_max(&trace[layer], &expected);
        assert!(error < TOLERANCE, "layer {layer}: {error}");
    }
    let error = relative_max(&hidden, &golden.f32("text.mixer"));
    assert!(error < TOLERANCE, "final hidden: {error}");
    let logits = trunk.logits(&hidden, n, KernelPhase::Span).unwrap();
    let error = relative_max(&logits, &golden.f32("text.logits"));
    assert!(error < TOLERANCE, "logits: {error}");
    assert_eq!(state.position, n);
    assert_eq!(caches[0].context_len(), n);
}

/// A prompt, then one token at a time: the reference's cached path.
#[test]
fn a_cached_decode_matches_the_reference_cache() {
    let golden = Golden::load();
    let (config, trunk) = tiny();
    let tokens = golden.tokens("text.input_ids");
    let expected = golden.f32("text.cached_logits");
    let prompt = 13;
    let vocab = config.vocab;
    let mut caches = test_caches(&config, 64, 1);
    let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
    let hidden = trunk
        .forward(
            &mut [Segment {
                tokens: &tokens[..prompt],
                embeds: None,
                state: &mut state,
                cache: &mut caches[0],
            }],
            KernelPhase::Span,
            None,
        )
        .unwrap();
    let logits = trunk.logits(&hidden, prompt, KernelPhase::Span).unwrap();
    let error = relative_max(&logits, rows(&expected, vocab, 0..prompt));
    assert!(error < 1e-4, "prompt: {error}");
    for t in prompt..tokens.len() {
        let hidden = trunk
            .forward(
                &mut [Segment {
                    tokens: &tokens[t..t + 1],
                    embeds: None,
                    state: &mut state,
                    cache: &mut caches[0],
                }],
                KernelPhase::Step,
                None,
            )
            .unwrap();
        let logits = trunk.logits(&hidden, 1, KernelPhase::Step).unwrap();
        let error = relative_max(&logits, rows(&expected, vocab, t..t + 1));
        assert!(error < 1e-4, "token {t}: {error}");
    }
}

/// Chunks of a prefill reach the same logits as one span, across the point
/// where the selection stops being dense (12 tokens here).
#[test]
fn a_chunked_prefill_crossing_the_sparse_threshold_matches_one_span() {
    let golden = Golden::load();
    let (config, trunk) = tiny();
    let tokens = golden.tokens("text.input_ids");
    let expected = golden.f32("text.logits");
    let vocab = config.vocab;
    assert!(config.qsa.dense_context() < tokens.len());
    for chunks in [vec![5usize, 6, 29], vec![11, 1, 3, 25], vec![2, 38]] {
        let mut caches = test_caches(&config, 64, 1);
        let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
        let mut at = 0;
        for len in chunks.iter().copied() {
            let hidden = trunk
                .forward(
                    &mut [Segment {
                        tokens: &tokens[at..at + len],
                        embeds: None,
                        state: &mut state,
                        cache: &mut caches[0],
                    }],
                    KernelPhase::Span,
                    None,
                )
                .unwrap();
            let logits = trunk.logits(&hidden, len, KernelPhase::Span).unwrap();
            let error = relative_max(&logits, rows(&expected, vocab, at..at + len));
            assert!(error < 1e-4, "{chunks:?} at {at}: {error}");
            at += len;
        }
    }
}

/// Two sequences decoding in one forward get the bits each gets alone, in
/// both CPU forms.
#[test]
fn decode_rows_batched_across_sequences_match_each_alone() {
    for precision in [Qwen4CpuPrecision::F32, Qwen4CpuPrecision::Q8_0] {
        batched_decode_matches_alone(precision);
    }
}

fn batched_decode_matches_alone(precision: Qwen4CpuPrecision) {
    let golden = Golden::load();
    let (config, trunk) = tiny_in(precision);
    let tokens = golden.tokens("text.input_ids");
    let mut caches = test_caches(&config, 64, 3);
    let (first, rest) = caches.split_at_mut(1);
    let (second, third) = rest.split_at_mut(1);
    let mut a = Qwen4SequenceState::new(&config, PositionPlan::text());
    let mut b = Qwen4SequenceState::new(&config, PositionPlan::text());
    let mut alone = Qwen4SequenceState::new(&config, PositionPlan::text());
    for (state, cache, prompt) in [
        (&mut a, &mut first[0], &tokens[..14]),
        (&mut b, &mut second[0], &tokens[3..9]),
        (&mut alone, &mut third[0], &tokens[3..9]),
    ] {
        trunk
            .forward(
                &mut [Segment {
                    tokens: prompt,
                    embeds: None,
                    state,
                    cache,
                }],
                KernelPhase::Span,
                None,
            )
            .unwrap();
    }
    for step in 0..4 {
        let ta = [tokens[14 + step]];
        let tb = [tokens[20 + step]];
        let batched = trunk
            .forward(
                &mut [
                    Segment {
                        tokens: &ta,
                        embeds: None,
                        state: &mut a,
                        cache: &mut first[0],
                    },
                    Segment {
                        tokens: &tb,
                        embeds: None,
                        state: &mut b,
                        cache: &mut second[0],
                    },
                ],
                KernelPhase::Step,
                None,
            )
            .unwrap();
        let single = trunk
            .forward(
                &mut [Segment {
                    tokens: &tb,
                    embeds: None,
                    state: &mut alone,
                    cache: &mut third[0],
                }],
                KernelPhase::Step,
                None,
            )
            .unwrap();
        let h = config.hidden;
        assert_eq!(&batched[h..], &single[..], "{precision:?} step {step}");
    }
}

/// A forward that fails leaves the state and the KV where they were.
#[test]
fn a_failed_forward_changes_nothing() {
    let golden = Golden::load();
    let (config, trunk) = tiny();
    let tokens = golden.tokens("text.input_ids");
    let mut caches = test_caches(&config, 16, 1);
    let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
    trunk
        .forward(
            &mut [Segment {
                tokens: &tokens[..10],
                embeds: None,
                state: &mut state,
                cache: &mut caches[0],
            }],
            KernelPhase::Span,
            None,
        )
        .unwrap();
    let before = state.clone();
    let bad = [config.vocab as u32 + 5];
    assert!(trunk
        .forward(
            &mut [Segment {
                tokens: &bad,
                embeds: None,
                state: &mut state,
                cache: &mut caches[0],
            }],
            KernelPhase::Step,
            None,
        )
        .is_err());
    assert_eq!(state, before);
    assert_eq!(caches[0].context_len(), 10);
}

/// Relative L2 distance of `ours` from `reference`.
fn relative_l2(ours: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(ours.len(), reference.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in ours.iter().zip(reference) {
        num += (*a as f64 - *b as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// The served CPU form (Q8_0 experts, dense projections and LM head) keeps
/// the first layer within Q8_0 rounding of the reference. (The tiny random
/// model amplifies rounding layer over layer, so deeper layers say little
/// about the form; real-weight accuracy is the P9 parity script's job.)
#[test]
fn the_q8_0_form_keeps_the_first_layer_near_the_reference() {
    let golden = Golden::load();
    let (config, trunk) = tiny_in(Qwen4CpuPrecision::Q8_0);
    let tokens = golden.tokens("text.input_ids");
    let mut caches = test_caches(&config, 64, 1);
    let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
    let mut trace = Vec::new();
    trunk
        .forward(
            &mut [Segment {
                tokens: &tokens,
                embeds: None,
                state: &mut state,
                cache: &mut caches[0],
            }],
            KernelPhase::Span,
            Some(&mut trace),
        )
        .unwrap();
    let error = relative_l2(&trace[0], &golden.f32("text.hidden.1"));
    assert!(error < 0.02, "layer 0: {error}");
}

/// One forward of `tokens` at the end of `cache` (committed), returning
/// the last row's logits.
fn step_logits(
    trunk: &Qwen4Trunk,
    tokens: &[u32],
    state: &mut Qwen4SequenceState,
    cache: &mut PhysicalPagedKvCache,
) -> Vec<f32> {
    let phase = if tokens.len() == 1 {
        KernelPhase::Step
    } else {
        KernelPhase::Span
    };
    let hidden = trunk
        .forward(
            &mut [Segment {
                tokens,
                embeds: None,
                state,
                cache,
            }],
            phase,
            None,
        )
        .unwrap();
    let h = trunk.config().hidden;
    trunk
        .logits(&hidden[hidden.len() - h..], 1, KernelPhase::Step)
        .unwrap()
}

/// A recorded step over three tokens past the dense context, keeping any
/// prefix, leaves the sequence where single steps of that prefix would:
/// the same state, the same KV, the same logits for the token after.
#[test]
fn a_recorded_span_keeps_any_prefix_as_single_steps_would() {
    use super::trunk::close;
    let (config, trunk) = tiny();
    let prompt = (0..12u32).map(|t| (t * 29 + 3) % 300).collect::<Vec<_>>();
    let span = [41u32, 7, 266];
    for kept in 1..=span.len() {
        let mut caches = test_caches(&config, 32, 2);
        let (ours, theirs) = caches.split_at_mut(1);
        let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
        step_logits(&trunk, &prompt, &mut state, &mut ours[0]);
        let mut segments = [Segment {
            tokens: &span,
            embeds: None,
            state: &mut state,
            cache: &mut ours[0],
        }];
        let pass = trunk.open(&mut segments, KernelPhase::Step, true).unwrap();
        close(&mut segments, pass, Some(kept)).unwrap();
        assert_eq!(ours[0].context_len(), prompt.len() + kept);

        let mut reference = Qwen4SequenceState::new(&config, PositionPlan::text());
        step_logits(&trunk, &prompt, &mut reference, &mut theirs[0]);
        for token in &span[..kept] {
            step_logits(&trunk, &[*token], &mut reference, &mut theirs[0]);
        }
        assert_eq!(state.position, reference.position);
        assert_eq!(state.ngram, reference.ngram);
        assert!(
            state.deltanet == reference.deltanet,
            "DeltaNet state after {kept}"
        );
        assert!(state.ple == reference.ple, "PLE history after {kept}");
        let after = step_logits(&trunk, &[19], &mut state, &mut ours[0]);
        let expected = step_logits(&trunk, &[19], &mut reference, &mut theirs[0]);
        let error = relative_max(&after, &expected);
        assert!(error < 1e-5, "logits after keeping {kept}: {error}");
    }
}
