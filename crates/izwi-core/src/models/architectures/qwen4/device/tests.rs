//! The device trunk against the host trunk (F32), on the golden checkpoint
//! (whose widths take the fallbacks) and on a generated checkpoint in the
//! fused kernels' geometry: exactly on the CPU, where the shared kernels run
//! their references, and in F16 on Metal.

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{json, Value};

use super::super::checkpoint::{expected_census, Qwen4Checkpoint, Stored};
use super::super::config::Qwen4Config;
use super::super::linear::KernelPhase;
use super::super::mtp::{MtpSegment, Qwen4MtpHead};
use super::super::rope::PositionPlan;
use super::super::state::{Qwen4SequenceState, StateBuffer};
use super::super::synthetic::TempDir;
use super::super::tests::{golden_dir, test_caches_on};
use super::super::trunk::{close, Qwen4CpuPrecision, Qwen4Trunk, Segment};
use super::{DeviceForms, DeviceMtpHead, DeviceMtpSegment, DeviceTrunk};
use crate::models::shared::attention::physical::PhysicalPagedKvCache;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// A checkpoint with the golden fixture's layout and n-gram constants in the
/// fused kernels' geometry: hidden 128, 128-wide DeltaNet heads, expert
/// widths of 128 and 128x128 FP8 blocks, random weights.
fn kernel_checkpoint() -> TempDir {
    let golden = golden_dir();
    let dir = std::env::temp_dir().join(format!("izwi-qwen4-kernel-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let dir = TempDir(dir);
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(golden.join("config.json")).unwrap()).unwrap();
    let text = &mut config["text_config"];
    for (key, value) in [
        ("hidden_size", json!(128)),
        ("linear_key_head_dim", json!(128)),
        ("linear_value_head_dim", json!(128)),
        ("linear_num_key_heads", json!(1)),
        ("linear_num_value_heads", json!(2)),
        ("head_dim", json!(128)),
        ("num_attention_heads", json!(2)),
        ("num_key_value_heads", json!(1)),
        ("indexer_head_dim", json!(64)),
        ("moe_intermediate_size", json!(128)),
        ("shared_expert_intermediate_size", json!(128)),
    ] {
        text[key] = value;
    }
    text["rope_parameters"]["mrope_section"] = json!([6, 5, 5]);
    config["quantization_config"]["weight_block_size"] = json!([128, 128]);
    config["vision_config"]["out_hidden_size"] = json!(128);
    std::fs::write(dir.0.join("config.json"), config.to_string()).unwrap();

    let golden_config = Qwen4Config::load(&golden).unwrap();
    let golden_checkpoint = Qwen4Checkpoint::open(&golden, &golden_config).unwrap();
    let config = Qwen4Config::load(&dir.0).unwrap();
    let mut rng = Rng(0x5EED_1234_ABCD_0001);
    let mut tensors = Vec::new();
    for entry in expected_census(&config).unwrap() {
        let count = entry.shape.iter().product::<usize>();
        let cols = *entry.shape.last().unwrap();
        let (dtype, bytes) = match entry.stored {
            Stored::Bf16 => {
                // Matrices ~ 1/sqrt(cols); vectors (norms, biases) small.
                let scale = if entry.shape.len() > 1 {
                    1.0 / (cols as f32).sqrt()
                } else {
                    0.2
                };
                let bytes = (0..count)
                    .flat_map(|_| half::bf16::from_f32(rng.unit() * scale).to_le_bytes())
                    .collect::<Vec<_>>();
                (Dtype::BF16, bytes)
            }
            Stored::F32 => {
                // FP8 block scales: the codes below span +-1.875.
                let bytes = (0..count)
                    .flat_map(|_| {
                        ((1.0 + 0.5 * rng.unit()) / (cols as f32 * 128.0).sqrt()).to_le_bytes()
                    })
                    .collect::<Vec<_>>();
                (Dtype::F32, bytes)
            }
            Stored::Fp8 => {
                let bytes = (0..count)
                    .map(|_| {
                        let r = rng.next();
                        ((r >> 20) % 0x40) as u8 | if r & 1 == 1 { 0x80 } else { 0 }
                    })
                    .collect::<Vec<_>>();
                (Dtype::F8_E4M3, bytes)
            }
            Stored::I64 => {
                let values = golden_checkpoint.i64_values(&entry.name).unwrap();
                assert_eq!(values.len(), count, "{}", entry.name);
                (
                    Dtype::I64,
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
            }
        };
        tensors.push((entry.name, dtype, entry.shape, bytes));
    }
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            (
                name.clone(),
                TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    safetensors::serialize_to_file(views, None, &dir.0.join("model.safetensors")).unwrap();
    dir
}

/// Logits after the prompt and after each of the following tokens, one
/// token at a time.
type Run = Vec<Vec<f32>>;

fn host_run(dir: &Path, tokens: &[u32], prompt: usize) -> Run {
    let config = Qwen4Config::load(dir).unwrap();
    let checkpoint = Qwen4Checkpoint::open(dir, &config).unwrap();
    let trunk = Qwen4Trunk::load(&checkpoint, &config, Qwen4CpuPrecision::F32).unwrap();
    let mut cache =
        test_caches_on(&config, tokens.len() + 8, 1, &Device::Cpu, DType::F32).remove(0);
    let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
    let mut out = Vec::new();
    let mut at = 0;
    for len in std::iter::once(prompt).chain(std::iter::repeat_n(1, tokens.len() - prompt)) {
        let phase = if len == 1 {
            KernelPhase::Step
        } else {
            KernelPhase::Span
        };
        let hidden = trunk
            .forward(
                &mut [Segment {
                    tokens: &tokens[at..at + len],
                    embeds: None,
                    state: &mut state,
                    cache: &mut cache,
                }],
                phase,
                None,
            )
            .unwrap();
        let h = config.hidden;
        out.push(trunk.logits(&hidden[hidden.len() - h..], 1, phase).unwrap());
        at += len;
    }
    out
}

fn host_values(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn load_device(dir: &Path, device: &Device, forms: DeviceForms) -> (Qwen4Config, DeviceTrunk) {
    let config = Qwen4Config::load(dir).unwrap();
    let checkpoint = Qwen4Checkpoint::open(dir, &config).unwrap();
    let trunk = DeviceTrunk::load(&checkpoint, &config, device, forms).unwrap();
    (config, trunk)
}

fn device_forward(
    trunk: &DeviceTrunk,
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
        )
        .unwrap();
    let last = hidden.narrow(0, tokens.len() - 1, 1).unwrap();
    host_values(&trunk.logits(&last, phase).unwrap())
}

fn device_run(
    dir: &Path,
    device: &Device,
    forms: DeviceForms,
    tokens: &[u32],
    prompt: usize,
) -> Run {
    let (config, trunk) = load_device(dir, device, forms);
    run_trunk(&config, &trunk, tokens, prompt)
}

/// The prompt as one span, then each later token as a step.
fn run_trunk(config: &Qwen4Config, trunk: &DeviceTrunk, tokens: &[u32], prompt: usize) -> Run {
    let device = trunk.device();
    let kv = if device.is_cpu() {
        DType::F32
    } else {
        trunk.forms().dtype
    };
    let mut cache = test_caches_on(config, tokens.len() + 8, 1, device, kv).remove(0);
    let mut state = Qwen4SequenceState::new(config, PositionPlan::text());
    let mut out = vec![device_forward(
        trunk,
        &tokens[..prompt],
        &mut state,
        &mut cache,
    )];
    for t in prompt..tokens.len() {
        out.push(device_forward(
            trunk,
            &tokens[t..t + 1],
            &mut state,
            &mut cache,
        ));
    }
    assert!(
        matches!(state.deltanet[0].recurrent, StateBuffer::Device(_))
            || !trunk.layers.iter().any(
                |l| matches!(&l.mixer, super::DeviceMixer::DeltaNet { net, .. } if net.is_fused())
            )
    );
    out
}

/// The worst difference of any position's logits, over the reference's
/// largest magnitude at that position.
fn worst(ours: &Run, reference: &Run) -> f32 {
    assert_eq!(ours.len(), reference.len());
    ours.iter()
        .zip(reference)
        .map(|(a, b)| {
            let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
                / scale
        })
        .fold(0f32, f32::max)
}

fn tokens(n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + 11) % vocab) as u32).collect()
}

#[test]
fn the_golden_checkpoint_matches_the_host_trunk_on_the_fallbacks() {
    let dir = golden_dir();
    let config = Qwen4Config::load(&dir).unwrap();
    // 23 tokens: past the dense context of 11, so the sparse path runs.
    let tokens = tokens(23, config.vocab);
    let host = host_run(&dir, &tokens, 17);
    let device = device_run(&dir, &Device::Cpu, DeviceForms::exact(), &tokens, 17);
    let error = worst(&device, &host);
    assert!(error < 1e-4, "relative logit error {error}");
}

#[test]
fn the_fused_kernels_match_the_host_trunk() {
    let dir = kernel_checkpoint();
    let config = Qwen4Config::load(&dir.0).unwrap();
    let tokens = tokens(23, config.vocab);
    let host = host_run(&dir.0, &tokens, 17);
    let (_, trunk) = load_device(&dir.0, &Device::Cpu, DeviceForms::exact());
    assert_eq!(trunk.fused_deltanet_layers(), config.deltanet_layer_count());
    assert_eq!(trunk.fused_moe_layers(), config.layer_count());
    drop(trunk);
    let device = device_run(&dir.0, &Device::Cpu, DeviceForms::exact(), &tokens, 17);
    let error = worst(&device, &host);
    assert!(error < 1e-4, "relative logit error {error}");
}

/// A row of a batched step equals the same row stepped alone, and the
/// batch leaves every sequence where stepping it alone does.
fn batched_steps_are_row_invariant(dir: &Path, device: &Device, forms: DeviceForms) {
    let (config, trunk) = load_device(dir, device, forms);
    let kv = if device.is_cpu() {
        DType::F32
    } else {
        forms.dtype
    };
    let prompts = [
        tokens(9, config.vocab),
        tokens(14, config.vocab)[2..].to_vec(),
    ];
    let mut caches = test_caches_on(&config, 32, 3, device, kv);
    let mut states = (0..3)
        .map(|_| Qwen4SequenceState::new(&config, PositionPlan::text()))
        .collect::<Vec<_>>();
    let (alone_cache, rest) = caches.split_last_mut().unwrap();
    let (alone_state, rest_states) = states.split_last_mut().unwrap();
    for ((prompt, cache), state) in prompts
        .iter()
        .zip(rest.iter_mut())
        .zip(rest_states.iter_mut())
    {
        device_forward(&trunk, prompt, state, cache);
    }
    device_forward(&trunk, &prompts[1], alone_state, alone_cache);
    for step in 0..3u32 {
        let next = [[5 + step], [9 + step]];
        let hidden = {
            let mut segments = rest
                .iter_mut()
                .zip(rest_states.iter_mut())
                .zip(&next)
                .map(|((cache, state), token)| Segment {
                    tokens: token,
                    embeds: None,
                    state,
                    cache,
                })
                .collect::<Vec<_>>();
            trunk.forward(&mut segments, KernelPhase::Step).unwrap()
        };
        let batched = host_values(&trunk.logits(&hidden, KernelPhase::Step).unwrap());
        let alone = device_forward(&trunk, &next[1], alone_state, alone_cache);
        let diff = batched[config.vocab..]
            .iter()
            .zip(&alone)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert_eq!(
            &batched[config.vocab..],
            &alone[..],
            "step {step}: max diff {diff}"
        );
    }
}

#[test]
fn batched_cpu_steps_are_row_invariant() {
    let dir = kernel_checkpoint();
    batched_steps_are_row_invariant(&dir.0, &Device::Cpu, DeviceForms::exact());
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;

    #[test]
    fn metal_f16_tracks_the_host_trunk() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_f16_tracks_the_host_trunk")
        else {
            return;
        };
        let dir = kernel_checkpoint();
        let config = Qwen4Config::load(&dir.0).unwrap();
        let tokens = tokens(23, config.vocab);
        let host = host_run(&dir.0, &tokens, 17);
        let forms = DeviceForms::for_device(&device).unwrap();
        let ours = device_run(&dir.0, &device, forms, &tokens, 17);
        let error = worst(&ours, &host);
        eprintln!("Metal F16 relative logit error {error}");
        assert!(error < 3e-2, "relative logit error {error}");
    }

    /// The fallbacks on Metal, in F32 so the check is exact: the golden
    /// checkpoint's random weights sit outside F16's comfortable range (the
    /// CPU in F16 is as far off as Metal in F16).
    #[test]
    fn metal_fallbacks_match_the_host_trunk() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_fallbacks_match_the_host_trunk")
        else {
            return;
        };
        let golden = golden_dir();
        let config = Qwen4Config::load(&golden).unwrap();
        let tokens = tokens(23, config.vocab);
        let host = host_run(&golden, &tokens, 17);
        let ours = device_run(&golden, &device, DeviceForms::exact(), &tokens, 17);
        let error = worst(&ours, &host);
        assert!(error < 1e-4, "relative logit error {error}");
    }

    #[test]
    fn metal_mtp_head_tracks_the_host_head() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_mtp_head_tracks_the_host_head")
        else {
            return;
        };
        let golden = golden_dir();
        let config = Qwen4Config::load(&golden).unwrap();
        let (tokens, following) = mtp_inputs(config.vocab);
        let host = host_mtp_run(&golden, &tokens, &following, 9);
        let ours = device_mtp_run(
            &golden,
            &device,
            DeviceForms::exact(),
            &tokens,
            &following,
            9,
        );
        let error = worst(&ours, &host);
        assert!(error < 1e-4, "Metal F32 relative MTP logit error {error}");

        let dir = kernel_checkpoint();
        let host = host_mtp_run(&dir.0, &tokens, &following, 9);
        let forms = DeviceForms::for_device(&device).unwrap();
        let ours = device_mtp_run(&dir.0, &device, forms, &tokens, &following, 9);
        let error = worst(&ours, &host);
        eprintln!("Metal F16 relative MTP logit error {error}");
        assert!(error < 3e-2, "Metal F16 relative MTP logit error {error}");
    }

    #[test]
    fn batched_metal_steps_are_row_invariant() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("batched_metal_steps_are_row_invariant")
        else {
            return;
        };
        let dir = kernel_checkpoint();
        let forms = DeviceForms::for_device(&device).unwrap();
        batched_steps_are_row_invariant(&dir.0, &device, forms);
    }
}

/// The same checks on a CUDA GPU (SM80+ for the BF16 forms): compiled here,
/// run on the H100 (docs/dev/qwen4.md, "Bringing it up on an H100").
#[cfg(feature = "cuda")]
mod cuda {
    use super::*;

    fn bf16_forms(device: &Device) -> Option<DeviceForms> {
        let forms = DeviceForms::for_device(device);
        if forms.is_none() {
            eprintln!("skipping: the CUDA device is older than SM80");
        }
        forms
    }

    #[test]
    fn cuda_bf16_tracks_the_host_trunk() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let Some(forms) = bf16_forms(&device) else {
            return;
        };
        let dir = kernel_checkpoint();
        let config = Qwen4Config::load(&dir.0).unwrap();
        let tokens = tokens(23, config.vocab);
        let host = host_run(&dir.0, &tokens, 17);
        let ours = device_run(&dir.0, &device, forms, &tokens, 17);
        let error = worst(&ours, &host);
        eprintln!("CUDA BF16 relative logit error {error}");
        assert!(error < 6e-2, "relative logit error {error}");
    }

    /// The fallbacks on CUDA in F32, where the check is exact.
    #[test]
    fn cuda_fallbacks_match_the_host_trunk() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let golden = golden_dir();
        let config = Qwen4Config::load(&golden).unwrap();
        let tokens = tokens(23, config.vocab);
        let host = host_run(&golden, &tokens, 17);
        let ours = device_run(&golden, &device, DeviceForms::exact(), &tokens, 17);
        let error = worst(&ours, &host);
        assert!(error < 1e-4, "relative logit error {error}");
    }

    #[test]
    fn cuda_mtp_head_tracks_the_host_head() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let golden = golden_dir();
        let config = Qwen4Config::load(&golden).unwrap();
        let (tokens, following) = mtp_inputs(config.vocab);
        let host = host_mtp_run(&golden, &tokens, &following, 9);
        let ours = device_mtp_run(
            &golden,
            &device,
            DeviceForms::exact(),
            &tokens,
            &following,
            9,
        );
        let error = worst(&ours, &host);
        assert!(error < 1e-4, "CUDA F32 relative MTP logit error {error}");

        let Some(forms) = bf16_forms(&device) else {
            return;
        };
        let dir = kernel_checkpoint();
        let host = host_mtp_run(&dir.0, &tokens, &following, 9);
        let ours = device_mtp_run(&dir.0, &device, forms, &tokens, &following, 9);
        let error = worst(&ours, &host);
        eprintln!("CUDA BF16 relative MTP logit error {error}");
        assert!(error < 6e-2, "CUDA BF16 relative MTP logit error {error}");
    }

    #[test]
    fn batched_cuda_steps_are_row_invariant() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let Some(forms) = bf16_forms(&device) else {
            return;
        };
        let dir = kernel_checkpoint();
        batched_steps_are_row_invariant(&dir.0, &device, forms);
    }
}

/// The MTP head's draft logits for a 23-token prompt (every row, written in
/// the trunk's append; the sparse path past 11 tokens), then for one
/// chained draft from its own streams: `[n + 1][vocab]`.
fn host_mtp_run(dir: &Path, tokens: &[u32], following: &[u32], chain: u32) -> Run {
    let config = Qwen4Config::load(dir).unwrap().serving_mtp().unwrap();
    let checkpoint = Qwen4Checkpoint::open(dir, &config).unwrap();
    let trunk = Qwen4Trunk::load(&checkpoint, &config, Qwen4CpuPrecision::F32).unwrap();
    let head = Qwen4MtpHead::load(&checkpoint, &config, &trunk.precision_report().forms).unwrap();
    let n = tokens.len();
    let mut cache = test_caches_on(&config, n + 8, 1, &Device::Cpu, DType::F32).remove(0);
    let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
    let positions = PositionPlan::text();
    let mut segments = [Segment {
        tokens,
        embeds: None,
        state: &mut state,
        cache: &mut cache,
    }];
    let mut pass = trunk.open(&mut segments, KernelPhase::Span, false).unwrap();
    let streams = std::mem::take(&mut pass.streams);
    let rows = head
        .forward(
            &[MtpSegment {
                streams: &streams,
                embeds: &trunk.embed_rows(following).unwrap(),
                positions: &positions,
                cache: segments[0].cache,
            }],
            pass.prepared_mut(),
            trunk.rope(),
            KernelPhase::Span,
        )
        .unwrap();
    close(&mut segments, pass, None).unwrap();
    let logits = trunk.logits(&rows.hidden, n, KernelPhase::Span).unwrap();
    let width = config.stream_width();
    let chained = head
        .draft_step(
            &rows.streams[(n - 1) * width..],
            &trunk.embed_rows(&[chain]).unwrap(),
            &positions,
            &mut cache,
            trunk.rope(),
        )
        .unwrap();
    let mut out = logits
        .chunks_exact(config.vocab)
        .map(<[f32]>::to_vec)
        .collect::<Vec<_>>();
    out.push(trunk.logits(&chained.hidden, 1, KernelPhase::Step).unwrap());
    out
}

fn device_mtp_run(
    dir: &Path,
    device: &Device,
    forms: DeviceForms,
    tokens: &[u32],
    following: &[u32],
    chain: u32,
) -> Run {
    let config = Qwen4Config::load(dir).unwrap().serving_mtp().unwrap();
    let checkpoint = Qwen4Checkpoint::open(dir, &config).unwrap();
    let trunk = DeviceTrunk::load(&checkpoint, &config, device, forms).unwrap();
    let head = DeviceMtpHead::load(&checkpoint, &trunk).unwrap();
    let kv = if device.is_cpu() {
        DType::F32
    } else {
        forms.dtype
    };
    let n = tokens.len();
    let mut cache = test_caches_on(&config, n + 8, 1, device, kv).remove(0);
    let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
    let positions = PositionPlan::text();
    let rope = super::super::rope::Qwen4Rope::new(&config);
    let mut segments = [Segment {
        tokens,
        embeds: None,
        state: &mut state,
        cache: &mut cache,
    }];
    let mut pass = trunk.open(&mut segments, KernelPhase::Span, false).unwrap();
    let streams = pass.streams.clone();
    let rows = head
        .forward(
            &streams,
            &trunk.embed_rows(following).unwrap(),
            &[DeviceMtpSegment {
                rows: n,
                positions: &positions,
                cache: segments[0].cache,
            }],
            pass.prepared_mut(),
            &rope,
            KernelPhase::Span,
        )
        .unwrap();
    close(&mut segments, pass, None).unwrap();
    let logits = host_values(&trunk.logits(&rows.hidden, KernelPhase::Span).unwrap());
    let chained = head
        .draft_step(
            &rows.streams.narrow(0, n - 1, 1).unwrap(),
            &trunk.embed_rows(&[chain]).unwrap(),
            &positions,
            &mut cache,
            &rope,
        )
        .unwrap();
    assert_eq!(cache.context_len(), n);
    let mut out = logits
        .chunks_exact(config.vocab)
        .map(<[f32]>::to_vec)
        .collect::<Vec<_>>();
    out.push(host_values(
        &trunk.logits(&chained.hidden, KernelPhase::Step).unwrap(),
    ));
    out
}

fn mtp_inputs(vocab: usize) -> (Vec<u32>, Vec<u32>) {
    let tokens = tokens(23, vocab);
    let mut following = tokens[1..].to_vec();
    following.push(5);
    (tokens, following)
}

#[test]
fn the_device_mtp_head_matches_the_host_head() {
    for dir in [golden_dir(), kernel_checkpoint().0.clone()] {
        let config = Qwen4Config::load(&dir).unwrap();
        let (tokens, following) = mtp_inputs(config.vocab);
        let host = host_mtp_run(&dir, &tokens, &following, 9);
        let ours = device_mtp_run(
            &dir,
            &Device::Cpu,
            DeviceForms::exact(),
            &tokens,
            &following,
            9,
        );
        let error = worst(&ours, &host);
        assert!(error < 1e-4, "relative MTP logit error {error}");
    }
}

/// The census prices exactly what the device trunk holds when every layer
/// runs on the fused kernels, as the published geometry does.
#[test]
fn the_census_prices_what_the_device_trunk_holds() {
    let dir = kernel_checkpoint();
    let (config, trunk) = load_device(&dir.0, &Device::Cpu, DeviceForms { dtype: DType::F16 });
    assert_eq!(trunk.fused_deltanet_layers(), config.deltanet_layer_count());
    assert_eq!(trunk.fused_moe_layers(), config.layer_count());
    let footprint = super::super::memory::Qwen4Footprint::on_device(&config).unwrap();
    assert_eq!(footprint.resident_bytes, trunk.bytes() as u64);
}

/// A load that serves the MTP head prices it as the device head holds it
/// (on the fused kernels' shapes, as the trunk's own price is held).
#[test]
fn the_census_prices_the_served_device_head() {
    let dir = kernel_checkpoint();
    let plain = Qwen4Config::load(&dir.0).unwrap();
    let config = plain.clone().serving_mtp().unwrap();
    let checkpoint = Qwen4Checkpoint::open(&dir.0, &config).unwrap();
    let forms = DeviceForms { dtype: DType::F16 };
    let trunk = DeviceTrunk::load(&checkpoint, &config, &Device::Cpu, forms).unwrap();
    let head = DeviceMtpHead::load(&checkpoint, &trunk).unwrap();
    let price = |config: &Qwen4Config| {
        super::super::memory::Qwen4Footprint::on_device(config)
            .unwrap()
            .resident_bytes
    };
    assert_eq!(price(&config) - price(&plain), head.bytes() as u64);
}

/// The CUDA causal conv over a span, on the CPU.
fn reference_conv(input: &Tensor, weight: &Tensor, history: &Tensor) -> Option<(Tensor, Tensor)> {
    let run = || -> candle_core::Result<(Tensor, Tensor)> {
        let (_, n, c) = input.dims3()?;
        let taps = weight.dim(1)?;
        let padded = Tensor::cat(&[history.t()?, input.reshape((n, c))?], 0)?;
        let mut sum = Tensor::zeros((n, c), DType::F32, input.device())?;
        for tap in 0..taps {
            let w = weight.narrow(1, tap, 1)?.t()?;
            sum = (sum + padded.narrow(0, tap, n)?.broadcast_mul(&w)?)?;
        }
        let next = padded.narrow(0, n, taps - 1)?.t()?.contiguous()?;
        Ok((sum.silu()?.reshape((1, n, c))?, next))
    };
    Some(run().unwrap())
}

/// The CUDA chunked delta rule's result, token by token on the CPU.
fn reference_delta_rule(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial: &Tensor,
) -> Option<(Tensor, Tensor)> {
    let run = || -> candle_core::Result<(Tensor, Tensor)> {
        let (_, n, heads, dk) = q.dims4()?;
        let dv = v.dim(3)?;
        let flat = |t: &Tensor| t.flatten_all()?.to_vec1::<f32>();
        let (q, k, v, g, beta) = (flat(q)?, flat(k)?, flat(v)?, flat(g)?, flat(beta)?);
        let mut state = flat(initial)?;
        let mut out = vec![0f32; n * heads * dv];
        let scale = 1.0 / (dk as f32).sqrt();
        for t in 0..n {
            for head in 0..heads {
                let th = t * heads + head;
                let s = &mut state[head * dk * dv..(head + 1) * dk * dv];
                let decay = g[th].exp();
                s.iter_mut().for_each(|x| *x *= decay);
                for j in 0..dv {
                    let recalled = (0..dk).map(|i| k[th * dk + i] * s[i * dv + j]).sum::<f32>();
                    let delta = (v[th * dv + j] - recalled) * beta[th];
                    for i in 0..dk {
                        s[i * dv + j] += k[th * dk + i] * delta;
                    }
                    out[th * dv + j] = (0..dk)
                        .map(|i| q[th * dk + i] * scale * s[i * dv + j])
                        .sum::<f32>();
                }
            }
        }
        Ok((
            Tensor::from_vec(out, (1, n, heads, dv), &Device::Cpu)?,
            Tensor::from_vec(state, (1, heads, dk, dv), &Device::Cpu)?,
        ))
    };
    Some(run().unwrap())
}

/// A long span through the chunked path (CUDA's sequence kernels, here
/// their CPU references) leaves the trunk where the host trunk is: the
/// conv history's layout, the heads' grouping, the decay and the gates.
#[test]
fn chunked_spans_match_the_host_trunk() {
    let dir = kernel_checkpoint();
    let config = Qwen4Config::load(&dir.0).unwrap();
    let tokens = tokens(super::deltanet::CHUNKED_MIN_ROWS + 9, config.vocab);
    let prompt = super::deltanet::CHUNKED_MIN_ROWS + 4;
    let host = host_run(&dir.0, &tokens, prompt);
    let (config, mut trunk) = load_device(&dir.0, &Device::Cpu, DeviceForms::exact());
    let kernels = super::deltanet::SequenceKernels {
        conv: reference_conv,
        delta_rule: reference_delta_rule,
    };
    for layer in &mut trunk.layers {
        if let super::DeviceMixer::DeltaNet { net, .. } = &mut layer.mixer {
            net.set_chunked(Some(kernels));
        }
    }
    let ours = run_trunk(&config, &trunk, &tokens, prompt);
    // The prompt ran chunked in every DeltaNet layer; the steps did not.
    assert_eq!(
        trunk.chunked_deltanet_spans(),
        config.deltanet_layer_count() as u64
    );
    let error = worst(&ours, &host);
    assert!(error < 1e-4, "relative logit error {error}");
}
