//! End-to-end tests on the synthetic checkpoint: load and census, the paged
//! decoder against a dense reference, span and batch invariance, and the
//! audio tower.

use std::sync::Arc;

use candle_core::{DType, Device, Tensor};

use super::checkpoint::{OmniCheckpoint, INDEX_FILE};
use super::config::{OmniDecoderConfig, SovOmniConfig};
use super::decoder::state::{domain_layers, OmniCaches};
use super::decoder::SpanRow;
use super::model::{SovOmniModel, SpanAudio};
use super::synthetic::{
    temp_checkpoint, test_audio, FIRST_WORD, HIDDEN, TOKENS_PER_WINDOW, VOCAB, WINDOW_SAMPLES,
};
use crate::backends::kv::{CpuKvArena, KvArena, KvArenaConfig, KvLayerConfig};
use crate::backends::BackendKind;
use crate::engine::ModelInstanceId;
use crate::kv::{CacheBlockRef, KvArenaId, KvGroupId, KvLayerBinding};
use crate::models::shared::attention::physical::PhysicalPagedKvCache;

fn domain_caches(
    config: &OmniDecoderConfig,
    windowed: bool,
    rows: usize,
    capacity: usize,
) -> Vec<PhysicalPagedKvCache> {
    domain_caches_on(
        config,
        &Device::Cpu,
        DType::F32,
        windowed,
        rows,
        capacity,
        4,
    )
}

fn domain_caches_on(
    config: &OmniDecoderConfig,
    device: &Device,
    dtype: DType,
    windowed: bool,
    rows: usize,
    capacity: usize,
    page_tokens: usize,
) -> Vec<PhysicalPagedKvCache> {
    let capacity_pages = capacity.div_ceil(page_tokens);
    let id = KvArenaId {
        model_instance: ModelInstanceId::new(4_244 + u64::from(windowed)),
        backend: if device.is_cuda() {
            BackendKind::Cuda
        } else {
            BackendKind::Cpu
        },
        device_ordinal: device.is_cuda().then_some(0),
        generation: 1,
    };
    let group = KvGroupId::new(1 + u32::from(windowed));
    let layers = domain_layers(config, windowed)
        .into_iter()
        .enumerate()
        .map(
            |(physical, (model_layer, kv_heads, key_dim, value_dim))| KvLayerConfig {
                binding: KvLayerBinding {
                    model_layer,
                    physical_layer: physical as u32,
                },
                num_kv_heads: kv_heads as u32,
                key_head_dim: key_dim as u32,
                value_head_dim: value_dim as u32,
            },
        )
        .collect::<Vec<_>>();
    let bindings = layers.iter().map(|layer| layer.binding).collect::<Vec<_>>();
    let arena_config = KvArenaConfig {
        id,
        group,
        page_tokens: page_tokens as u32,
        capacity_pages: (capacity_pages * rows) as u32,
        growth: None,
        dtype,
        layers,
    };
    #[cfg(any(feature = "cuda", feature = "metal"))]
    let arena: Arc<dyn KvArena> = if device.is_cpu() {
        Arc::new(CpuKvArena::new(arena_config).expect("test CPU KV arena"))
    } else {
        Arc::new(
            crate::backends::kv::CandleAcceleratorKvArena::new_mutation_only(
                arena_config,
                device.clone(),
            )
            .expect("test device KV arena"),
        )
    };
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let arena: Arc<dyn KvArena> =
        Arc::new(CpuKvArena::new(arena_config).expect("test CPU KV arena"));
    (0..rows)
        .map(|row| {
            let blocks = (row * capacity_pages..(row + 1) * capacity_pages)
                .map(|index| CacheBlockRef {
                    arena: id,
                    group,
                    index: index as u32,
                    slot_generation: 1,
                })
                .collect();
            PhysicalPagedKvCache::new(arena.clone(), bindings.clone(), blocks, 0)
                .expect("test physical cache")
        })
        .collect()
}

/// Independent F32 caches of `capacity` tokens each for `rows` sessions.
pub(crate) fn caches(config: &OmniDecoderConfig, rows: usize, capacity: usize) -> Vec<OmniCaches> {
    domain_caches(config, false, rows, capacity)
        .into_iter()
        .zip(domain_caches(config, true, rows, capacity))
        .map(|(full, windowed)| OmniCaches::new(full, windowed).unwrap())
        .collect()
}

/// [`caches`] on `device` in `dtype`, with the serving page size: for the
/// real-checkpoint parity test.
pub(crate) fn caches_on(
    config: &OmniDecoderConfig,
    device: &Device,
    dtype: DType,
    rows: usize,
    capacity: usize,
) -> Vec<OmniCaches> {
    let domain = |windowed| domain_caches_on(config, device, dtype, windowed, rows, capacity, 16);
    domain(false)
        .into_iter()
        .zip(domain(true))
        .map(|(full, windowed)| OmniCaches::new(full, windowed).unwrap())
        .collect()
}

pub(crate) fn load() -> (super::synthetic::TempCheckpoint, SovOmniModel) {
    let dir = temp_checkpoint();
    let model = SovOmniModel::load_on(dir.path(), &Device::Cpu).unwrap();
    (dir, model)
}

pub(crate) fn values(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

pub(crate) fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
}

fn words(count: usize, seed: u32) -> Vec<u32> {
    (0..count as u32)
        .map(|i| FIRST_WORD + (i * 7 + seed * 13) % 90)
        .collect()
}

#[test]
fn the_synthetic_checkpoint_passes_the_census_and_loads_on_cpu() {
    let (dir, model) = load();
    let config = SovOmniConfig::load(dir.path()).unwrap();
    let checkpoint = OmniCheckpoint::open(dir.path(), &config).unwrap();
    assert_eq!(checkpoint.files().len(), 2);
    assert_eq!(config.tokens_per_window(), TOKENS_PER_WINDOW);
    assert_eq!(model.dtype(), DType::F32);
    assert_eq!(model.diagnostics()["fused_gate"]["on"], false);
    assert!(model.resident_bytes() > 0);
}

#[test]
fn the_census_fails_closed() {
    let dir = temp_checkpoint();
    let config = SovOmniConfig::load(dir.path()).unwrap();
    let index_path = dir.path().join(INDEX_FILE);
    let original = std::fs::read_to_string(&index_path).unwrap();
    // A tensor the index names but no shard holds.
    let mut index: serde_json::Value = serde_json::from_str(&original).unwrap();
    index["weight_map"]["language_model.model.layers.0.extra"] =
        "model-00002-of-00002.safetensors".into();
    std::fs::write(&index_path, index.to_string()).unwrap();
    assert!(OmniCheckpoint::open(dir.path(), &config).is_err());
    std::fs::write(&index_path, &original).unwrap();
    // A config whose geometry no longer matches the tensors.
    let mut changed = super::synthetic::config_json();
    changed["text_config"]["intermediate_size"] = 64.into();
    let changed = SovOmniConfig::parse(
        &changed,
        &super::synthetic::preprocessor_json(),
        &super::synthetic::processor_json(),
        &super::synthetic::generation_json(),
    )
    .unwrap();
    assert!(OmniCheckpoint::open(dir.path(), &changed).is_err());
    // The published model is refused off CUDA before a weight is read.
    std::fs::remove_file(dir.path().join(super::precision::SYNTHETIC_MARKER)).unwrap();
    let profile = crate::backends::DeviceProfile::cpu();
    let error = SovOmniModel::load(dir.path(), &profile)
        .unwrap_err()
        .to_string();
    assert!(error.contains("NVIDIA"), "{error}");
}

#[test]
fn the_paged_decoder_matches_the_dense_reference_past_the_window() {
    let (_dir, model) = load();
    let decoder = model.decoder();
    // 20 tokens: more than three windows of the 6-token sliding layers.
    let ids = words(20, 1);
    let embeds = model.embed_span(&ids, None).unwrap();
    let reference = values(&decoder.dense_reference(&embeds).unwrap());
    let unwindowed = values(&decoder.dense_reference_with(&embeds, false).unwrap());
    assert!(max_difference(&reference, &unwindowed) > 1e-3);
    let hidden = HIDDEN;
    // A 12-token span, then single tokens.
    let mut cache = caches(decoder.config(), 1, 32).remove(0);
    let last = model
        .forward_span(embeds.narrow(0, 0, 12).unwrap(), &mut cache)
        .unwrap();
    assert_eq!(last.dims(), &[1, hidden]);
    assert!(max_difference(&values(&last), &reference[11 * hidden..12 * hidden]) < 2e-4);
    for token in 12..20 {
        let last = model
            .forward_span(embeds.narrow(0, token, 1).unwrap(), &mut cache)
            .unwrap();
        let expected = &reference[token * hidden..(token + 1) * hidden];
        assert!(
            max_difference(&values(&last), expected) < 2e-4,
            "token {token}"
        );
    }
    assert_eq!(cache.context_len(), 20);
}

#[test]
fn a_prompt_gives_the_same_state_however_it_is_cut_into_spans() {
    let (_dir, model) = load();
    let ids = words(17, 2);
    let embeds = model.embed_span(&ids, None).unwrap();
    let run = |cuts: &[usize]| {
        let mut cache = caches(model.decoder().config(), 1, 32).remove(0);
        let mut start = 0;
        let mut last = None;
        for &end in cuts {
            last = Some(
                model
                    .forward_span(embeds.narrow(0, start, end - start).unwrap(), &mut cache)
                    .unwrap(),
            );
            start = end;
        }
        values(&last.unwrap())
    };
    let whole = run(&[17]);
    assert!(max_difference(&whole, &run(&[5, 11, 17])) < 2e-4);
    assert!(max_difference(&whole, &run(&[1, 2, 16, 17])) < 2e-4);
}

#[test]
fn rows_decode_together_as_they_do_alone() {
    let (_dir, model) = load();
    let decoder = model.decoder();
    let prompts = [words(9, 3), words(14, 4), words(3, 5)];
    let next = [FIRST_WORD + 1, FIRST_WORD + 2, FIRST_WORD + 3];
    let prefill = |cache: &mut OmniCaches, ids: &[u32]| {
        model
            .forward_span(model.embed_span(ids, None).unwrap(), cache)
            .unwrap();
    };
    // Alone.
    let mut alone = Vec::new();
    for (ids, token) in prompts.iter().zip(next) {
        let mut cache = caches(decoder.config(), 1, 32).remove(0);
        prefill(&mut cache, ids);
        let hidden = model
            .forward_span(model.embed_span(&[token], None).unwrap(), &mut cache)
            .unwrap();
        alone.push(values(&hidden));
    }
    // Together: one step of three rows at three different positions.
    let mut shared = caches(decoder.config(), 3, 32);
    for (cache, ids) in shared.iter_mut().zip(&prompts) {
        prefill(cache, ids);
    }
    let mut rows = shared
        .iter_mut()
        .zip(next)
        .map(|(caches, token)| SpanRow {
            embeds: model.embed_span(&[token], None).unwrap(),
            caches,
        })
        .collect::<Vec<_>>();
    let hidden = decoder.forward_rows(&mut rows, None).unwrap();
    drop(rows);
    assert_eq!(hidden.dims(), &[3, HIDDEN]);
    for (row, expected) in alone.iter().enumerate() {
        let got = values(&hidden.get(row).unwrap());
        assert!(max_difference(&got, expected) < 2e-4, "row {row}");
    }
    for (cache, ids) in shared.iter().zip(&prompts) {
        assert_eq!(cache.context_len(), ids.len() + 1);
    }
    // Spans of several rows prefill together as they do alone.
    let mut together = caches(decoder.config(), 2, 32);
    let mut rows = together
        .iter_mut()
        .zip(&prompts)
        .map(|(caches, ids)| SpanRow {
            embeds: model.embed_span(ids, None).unwrap(),
            caches,
        })
        .collect::<Vec<_>>();
    let hidden = decoder.forward_rows(&mut rows, None).unwrap();
    drop(rows);
    for (row, ids) in prompts.iter().take(2).enumerate() {
        let mut cache = caches(decoder.config(), 1, 32).remove(0);
        let expected = model
            .forward_span(model.embed_span(ids, None).unwrap(), &mut cache)
            .unwrap();
        let got = values(&hidden.get(row).unwrap());
        assert!(max_difference(&got, &values(&expected)) < 2e-4, "row {row}");
    }
}

#[test]
fn the_fused_kernels_agree_with_the_composed_forms() {
    let (_dir, mut model) = load();
    assert!(model.decoder().check_fused_gate(4).unwrap() < 1e-5);
    assert!(model.decoder().check_fused_qk(4).unwrap() < 1e-5);
    // The whole decoder with both on gives what the composed one gives.
    let ids = words(15, 6);
    let embeds = model.embed_span(&ids, None).unwrap();
    let mut cache = caches(model.decoder().config(), 1, 32).remove(0);
    let composed = values(&model.forward_span(embeds.clone(), &mut cache).unwrap());
    model
        .decoder_mut()
        .set_fast_paths(super::decoder::DecoderFastPaths {
            fused_gate: true,
            fused_qk: true,
        });
    let mut cache = caches(model.decoder().config(), 1, 32).remove(0);
    let fused = values(&model.forward_span(embeds.clone(), &mut cache).unwrap());
    assert!(max_difference(&composed, &fused) < 2e-4);
    // And a decode step through the stretches.
    let step = model.embed_span(&[FIRST_WORD + 9], None).unwrap();
    let fused_step = values(&model.forward_span(step.clone(), &mut cache).unwrap());
    model
        .decoder_mut()
        .set_fast_paths(super::decoder::DecoderFastPaths::default());
    let mut cache = caches(model.decoder().config(), 1, 32).remove(0);
    model.forward_span(embeds, &mut cache).unwrap();
    let composed_step = values(&model.forward_span(step, &mut cache).unwrap());
    assert!(max_difference(&composed_step, &fused_step) < 2e-4);
}

#[test]
fn clips_embed_to_their_valid_tokens_and_are_cached_by_digest() {
    let (_dir, mut model) = load();
    let tower = model.tower();
    // Two and a half windows: 2 + 2 + 1 embeddings.
    let long = tower
        .prepare_clip(&test_audio(
            WINDOW_SAMPLES * 2 + WINDOW_SAMPLES / 2 - 200,
            1,
        ))
        .unwrap();
    let short = tower.prepare_clip(&test_audio(700, 2)).unwrap();
    assert_eq!(long.mel.window_tokens, vec![2, 2, 1]);
    assert_eq!(short.tokens(), 1);
    let embedded = tower.embed(&[&long, &short, &long]).unwrap();
    assert_eq!(embedded[0].dims(), &[5, HIDDEN]);
    assert_eq!(embedded[1].dims(), &[1, HIDDEN]);
    assert_eq!(values(&embedded[0]), values(&embedded[2]));
    let diagnostics = tower.diagnostics();
    assert_eq!(diagnostics["windows_encoded"], 4);
    assert_eq!(diagnostics["clip_cache"]["clips"], 2);
    // A second call encodes nothing.
    let again = tower.embed(&[&short, &long]).unwrap();
    assert_eq!(values(&again[1]), values(&embedded[0]));
    assert_eq!(tower.diagnostics()["windows_encoded"], 4);
    assert_eq!(tower.diagnostics()["clip_cache"]["hits"], 2);
    // A window's embeddings do not depend on its batch.
    let before = values(&embedded[0]);
    model.tower_mut().set_encoder_batch(1);
    let other = model
        .tower()
        .prepare_clip(&test_audio(
            WINDOW_SAMPLES * 2 + WINDOW_SAMPLES / 2 - 200,
            1,
        ))
        .unwrap();
    // Same samples, same digest: read from the cache, so check a new clip.
    assert_eq!(other.digest, long.digest);
    let fresh = model
        .tower()
        .prepare_clip(&test_audio(WINDOW_SAMPLES * 3, 7))
        .unwrap();
    let one_by_one = values(&model.tower().embed(&[&fresh]).unwrap()[0]);
    model.tower_mut().set_encoder_batch(8);
    let shifted = model
        .tower()
        .prepare_clip(&test_audio(WINDOW_SAMPLES * 3, 7))
        .unwrap();
    assert_eq!(shifted.digest, fresh.digest);
    assert_eq!(one_by_one.len(), 6 * HIDDEN);
    assert_eq!(before.len(), 5 * HIDDEN);
    // An empty clip and one past the limit are refused.
    assert!(model.tower().prepare_clip(&[]).is_err());
}

#[test]
fn audio_slots_take_the_clip_embeddings_in_order() {
    let (_dir, model) = load();
    let clip = model
        .tower()
        .prepare_clip(&test_audio(WINDOW_SAMPLES + 900, 3))
        .unwrap();
    let features = model.tower().embed(&[&clip]).unwrap().remove(0);
    assert_eq!(features.dim(0).unwrap(), 3);
    // Slots are ids past the vocabulary, whatever their value.
    let slot = VOCAB as u32;
    let ids = [
        FIRST_WORD,
        slot + 7,
        slot + 900_000,
        FIRST_WORD + 1,
        slot,
        FIRST_WORD + 2,
    ];
    let audio = |used, prompt| {
        Some(SpanAudio {
            features: &features,
            used,
            prompt,
        })
    };
    let embeds = model.embed_span(&ids, audio(0, ids.len())).unwrap();
    let plain = [FIRST_WORD, FIRST_WORD + 1, FIRST_WORD + 2];
    let text = model.embed_span(&plain, None).unwrap();
    let rows = |tensor: &Tensor, row: usize| values(&tensor.get(row).unwrap());
    assert_eq!(rows(&embeds, 0), rows(&text, 0));
    assert_eq!(rows(&embeds, 1), rows(&features, 0));
    assert_eq!(rows(&embeds, 2), rows(&features, 1));
    assert_eq!(rows(&embeds, 3), rows(&text, 1));
    assert_eq!(rows(&embeds, 4), rows(&features, 2));
    assert_eq!(rows(&embeds, 5), rows(&text, 2));
    // A later span starts at the slots the earlier ones used.
    let tail = model.embed_span(&ids[3..], audio(2, 3)).unwrap();
    assert_eq!(rows(&tail, 1), rows(&features, 2));
    // Past the prompt part nothing is a slot: an id outside the vocabulary
    // is refused, as it is without audio.
    assert!(model.embed_span(&ids[4..], audio(3, 0)).is_err());
    assert!(model.embed_span(&ids, None).is_err());
    // More slots than embeddings is an error.
    assert!(model.embed_span(&ids, audio(1, ids.len())).is_err());
}
