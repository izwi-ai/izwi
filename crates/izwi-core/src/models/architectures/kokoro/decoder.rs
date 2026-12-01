#[cfg(feature = "metal")]
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fmt;
use std::sync::Arc;
#[cfg(feature = "metal")]
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(feature = "metal")]
use candle_core::CustomOp3;
#[cfg(feature = "metal")]
use candle_core::{backend::BackendStorage, MetalStorage};
use candle_core::{CpuStorage, CustomOp2, DType, Layout, Result as CandleResult, Shape, Tensor};
#[cfg(feature = "metal")]
use candle_metal_kernels::metal::{ComputePipeline, Device as MetalDevice};
use candle_nn::{
    ops, Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, Module, VarBuilder,
};
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::Distribution;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::error::{Error, Result};
use crate::kernels::conv1d_direct::DirectConvTranspose1d;
#[cfg(feature = "metal")]
use crate::kernels::metal_conv1d::MetalConvTranspose1d;
#[cfg(feature = "metal")]
use crate::kernels::metal_encoder::IzwiMetalCommandEncoderExt;

use super::config::{KokoroConfig, KokoroIstftNetConfig};
use super::prosody::{
    kokoro_cpu_direct_conv_enabled, load_plain_conv1d, load_weight_norm_conv1d,
    load_weight_norm_conv1d_no_bias, load_weight_norm_conv_transpose1d, masked, AdaIN1d,
    AdainResBlk1d, KokoroConv1d, RowMask,
};
use super::{
    KOKORO_ACTIVATION_DTYPE_BYTES, KOKORO_DECODER_TIME_EXPANSION,
    KOKORO_GENERATOR_RESBLOCK_KERNELS, KOKORO_GENERATOR_UPSAMPLE_INITIAL_CHANNELS,
    KOKORO_GENERATOR_UPSAMPLE_RATES,
};

#[cfg(feature = "metal")]
const KOKORO_DECODER_METAL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void kokoro_conv_transpose1d_stride_f32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& l_in [[buffer(7)]],
    constant uint& l_out [[buffer(8)]],
    constant uint& k_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& padding [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = batch * c_out * l_out;
    if (gid >= total) {
        return;
    }

    const uint out_t = gid % l_out;
    const uint out_c = (gid / l_out) % c_out;
    const uint b = gid / (l_out * c_out);
    const uint padded_t = out_t + padding;
    const uint first_k = padded_t % stride;

    float acc = bias[out_c];
    for (uint in_c = 0; in_c < c_in; ++in_c) {
        const uint input_base = (b * c_in + in_c) * l_in;
        const uint weight_base = (in_c * c_out + out_c) * k_size;
        for (uint k = first_k; k < k_size; k += stride) {
            const uint numerator = padded_t - k;
            const uint in_t = numerator / stride;
            if (in_t < l_in) {
                acc += input[input_base + in_t] * weight[weight_base + k];
            }
        }
    }
    output[gid] = acc;
}
"#;

fn kokoro_profile_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_PROFILE", false));
    ENABLED.get()
}

fn kokoro_profile_sync_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_PROFILE_SYNC", false));
    ENABLED.get()
}

fn sync_kokoro_profile_tensor(tensor: &Tensor) {
    if kokoro_profile_sync_enabled() {
        let _ = tensor.device().synchronize();
    }
}

fn log_kokoro_profile(stage: &str, dur: Duration) {
    if kokoro_profile_enabled() {
        eprintln!(
            "kokoro profile: {stage} = {:.2} ms",
            dur.as_secs_f64() * 1_000.0
        );
    }
}

fn kokoro_cpu_resblocks_parallel_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_CPU_RESBLOCKS", true));
    ENABLED.get()
}

fn kokoro_cpu_stage_branches_parallel_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_KOKORO_CPU_STAGE_BRANCHES", true));
    ENABLED.get()
}

/// `IZWI_KOKORO_DEVICE_ISTFT` (default on CUDA only): run the generator's
/// inverse STFT on the logits' device and read back only the waveform.
fn kokoro_device_istft_enabled(device: &candle_core::Device) -> bool {
    static OVERRIDE: crate::env::ReadOnce<Option<bool>> =
        crate::env::ReadOnce::new(|| crate::env::flag("IZWI_KOKORO_DEVICE_ISTFT"));
    OVERRIDE.get().unwrap_or_else(|| device.is_cuda())
}

fn kokoro_metal_harmonic_overlap_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> = crate::env::ReadOnce::new(|| {
        crate::env::flag_or("IZWI_KOKORO_METAL_HARMONIC_OVERLAP", true)
    });
    ENABLED.get()
}

/// The im2col bound of every generator conv1d (KOK-9): a conv whose
/// Candle im2col would exceed it runs in output-time tiles
/// (`kernels::conv_tiling`). 16 MiB is about 25 duration frames of the final
/// stage's k=11 convs, so a chunk tiles into tens of launches per conv.
pub(crate) const KOKORO_IM2COL_TILE_BYTES: u64 = 16 << 20;

/// The decoder's peak im2col working set for one chunk of `frames`
/// duration frames, with tiling: `(cpu, accelerator)` bytes. The final
/// generator stage dominates (128 channels, 120 steps per frame; earlier
/// stages and `conv_post` need less per conv). A conv over the tile bound
/// holds one tile's im2col plus its tile outputs until they are
/// concatenated (one stage buffer); a conv within it holds its whole
/// im2col. The CPU runs the three resblock branches concurrently (all
/// kernels live), accelerators one at a time (the largest). Admission
/// should price this per chunk in place of the untiled im2col
/// (`admission::kokoro_im2col_bytes`), keeping its Metal power-of-two
/// rounding.
pub(crate) fn kokoro_decoder_im2col_bytes(frames: u64) -> Result<(u64, u64)> {
    let overflow = || Error::Overloaded("Kokoro decoder im2col price overflowed".to_string());
    let steps = KOKORO_GENERATOR_UPSAMPLE_RATES
        .iter()
        .try_fold(KOKORO_DECODER_TIME_EXPANSION as u64, |scale, rate| {
            scale.checked_mul(*rate as u64)
        })
        .and_then(|per_frame| per_frame.checked_mul(frames))
        .ok_or_else(overflow)?;
    let channels = (KOKORO_GENERATOR_UPSAMPLE_INITIAL_CHANNELS
        >> KOKORO_GENERATOR_UPSAMPLE_RATES.len()) as u64;
    let elem = KOKORO_ACTIVATION_DTYPE_BYTES;
    let mut cpu = 0u64;
    let mut accelerator = 0u64;
    for kernel in KOKORO_GENERATOR_RESBLOCK_KERNELS {
        let kernel = kernel as u64;
        let full = channels
            .checked_mul(kernel)
            .and_then(|n| n.checked_mul(steps))
            .and_then(|n| n.checked_mul(elem))
            .ok_or_else(overflow)?;
        let held = if full <= KOKORO_IM2COL_TILE_BYTES {
            full
        } else {
            let tile = channels * kernel * elem;
            let tile_bytes = (KOKORO_IM2COL_TILE_BYTES / tile).max(1) * tile;
            let outputs = channels
                .checked_mul(steps)
                .and_then(|n| n.checked_mul(elem))
                .ok_or_else(overflow)?;
            tile_bytes.checked_add(outputs).ok_or_else(overflow)?
        };
        cpu = cpu.checked_add(held).ok_or_else(overflow)?;
        accelerator = accelerator.max(held);
    }
    Ok((cpu, accelerator))
}

#[derive(Debug)]
pub struct KokoroDecoder {
    f0_conv: Conv1d,
    n_conv: Conv1d,
    asr_res: Conv1d,
    encode: AdainResBlk1d,
    decode: Vec<AdainResBlk1d>,
    generator: KokoroIstftGenerator,
}

impl KokoroDecoder {
    pub fn load(cfg: &KokoroConfig, vb: VarBuilder) -> Result<Self> {
        let root = vb.pp("module");
        let style_dim = cfg.style_dim;
        let encode = AdainResBlk1d::load(
            cfg.hidden_dim + 2,
            1024,
            style_dim,
            false,
            root.pp("encode"),
        )?;

        let decode = vec![
            AdainResBlk1d::load(1024 + 2 + 64, 1024, style_dim, false, root.pp("decode.0"))?,
            AdainResBlk1d::load(1024 + 2 + 64, 1024, style_dim, false, root.pp("decode.1"))?,
            AdainResBlk1d::load(1024 + 2 + 64, 1024, style_dim, false, root.pp("decode.2"))?,
            AdainResBlk1d::load(1024 + 2 + 64, 512, style_dim, true, root.pp("decode.3"))?,
        ];

        let conv_stride2_cfg = Conv1dConfig {
            padding: 1,
            stride: 2,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let f0_conv = load_weight_norm_conv1d(root.pp("F0_conv"), conv_stride2_cfg)?;
        let n_conv = load_weight_norm_conv1d(root.pp("N_conv"), conv_stride2_cfg)?;
        let asr_res = load_weight_norm_conv1d(root.pp("asr_res.0"), Conv1dConfig::default())?;
        let generator = KokoroIstftGenerator::load(&cfg.istftnet, style_dim, root.pp("generator"))?;

        Ok(Self {
            f0_conv,
            n_conv,
            asr_res,
            encode,
            decode,
            generator,
        })
    }

    pub fn forward(
        &self,
        asr: &Tensor,      // [B, 512, T]
        f0_curve: &Tensor, // [B, 2T]
        n_curve: &Tensor,  // [B, 2T]
        style: &Tensor,    // [B, 128]
    ) -> Result<Vec<f32>> {
        self.forward_with_seed(asr, f0_curve, n_curve, style, None)
    }

    /// Replaces the sine source's noise with `noise` (`[T, 9]` normals) and
    /// zeroes its initial phase (upstream parity test).
    #[cfg(test)]
    pub(crate) fn inject_source_noise(&mut self, noise: Vec<f32>) {
        self.generator.injected_noise = Some(Arc::new(noise));
    }

    /// The sine source for one row's F0 curve (upstream parity test).
    #[cfg(test)]
    pub(crate) fn harmonic_source_for_test(&self, f0_curve: &[f32]) -> Vec<f32> {
        let generator = &self.generator;
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        synth_harmonic_source_kokoro(
            &repeat_nearest(f0_curve, generator.total_scale),
            generator.harmonic_num,
            generator.total_scale,
            generator.sine_amp,
            generator.noise_std,
            generator.voiced_threshold,
            &generator.source_linear_w,
            generator.source_linear_b,
            KokoroConfig::TARGET_SAMPLE_RATE as f32,
            generator
                .injected_noise
                .as_ref()
                .map(|noise| noise.as_slice()),
            &mut rng,
        )
    }

    pub(crate) fn forward_with_seed(
        &self,
        asr: &Tensor,      // [B, 512, T]
        f0_curve: &Tensor, // [B, 2T]
        n_curve: &Tensor,  // [B, 2T]
        style: &Tensor,    // [B, 128]
        rng_seed: Option<u64>,
    ) -> Result<Vec<f32>> {
        let mut rows = self.forward_batch(asr, f0_curve, n_curve, style, &[rng_seed], None)?;
        rows.pop().ok_or_else(|| {
            Error::InferenceError("Kokoro decoder returned an empty scalar batch".to_string())
        })
    }

    pub(crate) fn forward_batch(
        &self,
        asr: &Tensor,      // [B, 512, T]
        f0_curve: &Tensor, // [B, 2T]
        n_curve: &Tensor,  // [B, 2T]
        style: &Tensor,    // [B, 128]
        rng_seeds: &[Option<u64>],
        frames: Option<&[usize]>,
    ) -> Result<Vec<Vec<f32>>> {
        let (batch, _, asr_frames) = asr.dims3().map_err(Error::from)?;
        // Rows of different frame counts (`frames`) share the batch, each
        // masked to its own length at every rate.
        let frame_mask = match frames {
            Some(frames) => RowMask::new(frames, asr_frames, asr.device())?,
            None => None,
        };
        let curve_lengths = frame_mask
            .as_ref()
            .map(|mask| mask.lengths().iter().map(|&f| f * 2).collect::<Vec<_>>());
        let curve_lengths = curve_lengths.as_deref();
        if batch == 0 || rng_seeds.len() != batch {
            return Err(Error::InvalidInput(format!(
                "Kokoro decoder batch has {batch} rows but {} RNG seeds",
                rng_seeds.len()
            )));
        }
        thread::scope(|scope| {
            let profile = kokoro_profile_enabled();
            let t0 = Instant::now();
            let overlap_harmonic =
                asr.device().is_metal() && kokoro_metal_harmonic_overlap_enabled();
            let harmonic_handle = if overlap_harmonic {
                let generator = &self.generator;
                Some(scope.spawn(move || {
                    generator
                        .harmonic_features_batch(
                            f0_curve,
                            f0_curve.device(),
                            rng_seeds,
                            curve_lengths,
                        )
                        .map_err(|e| e.to_string())
                }))
            } else {
                None
            };

            // Each conv's bias fills a short row's padding: zero it again.
            let f0 = masked(
                self.f0_conv
                    .forward(&f0_curve.unsqueeze(1).map_err(Error::from)?)
                    .map_err(Error::from)?,
                frame_mask.as_ref(),
            )?;
            let n = masked(
                self.n_conv
                    .forward(&n_curve.unsqueeze(1).map_err(Error::from)?)
                    .map_err(Error::from)?,
                frame_mask.as_ref(),
            )?;
            if profile {
                log_kokoro_profile("decoder.f0n_conv", t0.elapsed());
            }

            let (_, _, asr_time) = asr.dims3().map_err(Error::from)?;
            let (_, _, f0_time) = f0.dims3().map_err(Error::from)?;
            let (_, _, n_time) = n.dims3().map_err(Error::from)?;
            if f0_time != asr_time || n_time != asr_time {
                return Err(Error::InferenceError(format!(
                    "Kokoro decoder conditioning time mismatch: asr={:?}, f0_curve={:?}, n_curve={:?}, f0_conv={:?}, n_conv={:?}",
                    asr.dims(),
                    f0_curve.dims(),
                    n_curve.dims(),
                    f0.dims(),
                    n.dims()
                )));
            }

            let t1 = Instant::now();
            let x = Tensor::cat(&[asr.clone(), f0.clone(), n.clone()], 1).map_err(Error::from)?;
            let (mut x, mut x_mask) = self.encode.forward_masked(&x, style, frame_mask.as_ref())?;
            let asr_res = masked(
                self.asr_res.forward(asr).map_err(Error::from)?,
                frame_mask.as_ref(),
            )?;

            let mut still_concat_res = true;
            for block in &self.decode {
                if still_concat_res {
                    x = Tensor::cat(&[x, asr_res.clone(), f0.clone(), n.clone()], 1)
                        .map_err(Error::from)?;
                }
                (x, x_mask) = block.forward_masked(&x, style, x_mask.as_ref())?;
                let (_b, _c, t) = x.dims3().map_err(Error::from)?;
                let (_, _, asr_t) = asr_res.dims3().map_err(Error::from)?;
                if t > asr_t {
                    still_concat_res = false;
                }
            }
            if profile {
                log_kokoro_profile("decoder.encode_decode_blocks", t1.elapsed());
            }

            let t2 = Instant::now();
            let out = if let Some(handle) = harmonic_handle {
                let t_join = if profile { Some(Instant::now()) } else { None };
                let har = match handle.join() {
                    Ok(Ok(t)) => t,
                    Ok(Err(msg)) => return Err(Error::InferenceError(msg)),
                    Err(_) => {
                        return Err(Error::InferenceError(
                            "Kokoro harmonic feature worker thread panicked".to_string(),
                        ))
                    }
                };
                if let Some(t) = t_join {
                    log_kokoro_profile("decoder.harmonic_overlap_join", t.elapsed());
                }
                self.generator
                    .forward_with_harmonic(&x, style, &har, x_mask.as_ref())?
            } else {
                self.generator.forward_batch(
                    &x,
                    style,
                    f0_curve,
                    rng_seeds,
                    curve_lengths,
                    x_mask.as_ref(),
                )?
            };
            if profile {
                log_kokoro_profile("decoder.generator_total", t2.elapsed());
                log_kokoro_profile("decoder.total", t0.elapsed());
            }
            Ok(out)
        })
    }
}

#[derive(Debug)]
struct KokoroIstftGenerator {
    cfg: KokoroIstftNetConfig,
    num_kernels: usize,
    num_upsamples: usize,
    total_scale: usize,
    harmonic_num: usize,
    sine_amp: f32,
    noise_std: f32,
    voiced_threshold: f32,
    /// The upstream parity test's sine-source noise (`[T, 9]` normals,
    /// with a zero initial phase), in place of the seeded draws.
    injected_noise: Option<Arc<Vec<f32>>>,
    ups: Vec<KokoroUpsample>,
    resblocks: Vec<AdaInResBlock1>,
    noise_convs: Vec<KokoroConv1d>,
    noise_res: Vec<AdaInResBlock1>,
    conv_post: KokoroConv1d,
    source_linear_w: [f32; 9],
    source_linear_b: f32,
    stft: KokoroStft,
}

impl KokoroIstftGenerator {
    fn load(cfg: &KokoroIstftNetConfig, style_dim: usize, vb: VarBuilder) -> Result<Self> {
        if cfg.resblock_kernel_sizes.is_empty() || cfg.upsample_rates.is_empty() {
            return Err(Error::ModelLoadError(
                "Kokoro ISTFTNet config missing kernels/upsample rates".to_string(),
            ));
        }
        let num_kernels = cfg.resblock_kernel_sizes.len();
        let num_upsamples = cfg.upsample_rates.len();
        let total_scale = cfg
            .upsample_rates
            .iter()
            .copied()
            .product::<usize>()
            .saturating_mul(cfg.gen_istft_hop_size);

        let mut ups = Vec::with_capacity(num_upsamples);
        for (i, (&u, &k)) in cfg
            .upsample_rates
            .iter()
            .zip(cfg.upsample_kernel_sizes.iter())
            .enumerate()
        {
            let padding = (k.saturating_sub(u)) / 2;
            let ct = load_weight_norm_conv_transpose1d(
                vb.pp(format!("ups.{i}")),
                ConvTranspose1dConfig {
                    padding,
                    output_padding: 0,
                    stride: u,
                    dilation: 1,
                    groups: 1,
                },
            )?;
            ups.push(KokoroUpsample::new(ct)?);
        }

        let mut resblocks = Vec::with_capacity(num_upsamples * num_kernels);
        for i in 0..num_upsamples {
            let ch = cfg.upsample_initial_channel / (1usize << (i + 1));
            for (j, (&kernel, dils)) in cfg
                .resblock_kernel_sizes
                .iter()
                .zip(cfg.resblock_dilation_sizes.iter())
                .enumerate()
            {
                resblocks.push(AdaInResBlock1::load(
                    ch,
                    kernel,
                    dils,
                    style_dim,
                    vb.pp(format!("resblocks.{}", i * num_kernels + j)),
                )?);
            }
        }

        let mut noise_convs = Vec::with_capacity(num_upsamples);
        let mut noise_res = Vec::with_capacity(num_upsamples);
        for i in 0..num_upsamples {
            let c_cur = cfg.upsample_initial_channel / (1usize << (i + 1));
            if i + 1 < num_upsamples {
                let stride_f0 = cfg.upsample_rates[i + 1..]
                    .iter()
                    .copied()
                    .product::<usize>();
                let padding = stride_f0.div_ceil(2);
                noise_convs.push(KokoroConv1d::new(load_plain_conv1d(
                    vb.pp(format!("noise_convs.{i}")),
                    Conv1dConfig {
                        padding,
                        stride: stride_f0,
                        dilation: 1,
                        groups: 1,
                        cudnn_fwd_algo: None,
                    },
                )?)?);
                noise_res.push(AdaInResBlock1::load(
                    c_cur,
                    7,
                    &[1, 3, 5],
                    style_dim,
                    vb.pp(format!("noise_res.{i}")),
                )?);
            } else {
                noise_convs.push(KokoroConv1d::new(load_plain_conv1d(
                    vb.pp(format!("noise_convs.{i}")),
                    Conv1dConfig::default(),
                )?)?);
                noise_res.push(AdaInResBlock1::load(
                    c_cur,
                    11,
                    &[1, 3, 5],
                    style_dim,
                    vb.pp(format!("noise_res.{i}")),
                )?);
            }
        }

        let conv_post = KokoroConv1d::new(load_weight_norm_conv1d(
            vb.pp("conv_post"),
            Conv1dConfig {
                padding: 3,
                stride: 1,
                dilation: 1,
                groups: 1,
                cudnn_fwd_algo: None,
            },
        )?)?;

        let source_linear_w_t = vb
            .pp("m_source.l_linear")
            .get_unchecked_dtype("weight", DType::F32)
            .map_err(Error::from)?;
        let source_linear_b_t = vb
            .pp("m_source.l_linear")
            .get_unchecked_dtype("bias", DType::F32)
            .map_err(Error::from)?;
        let source_linear_w_v = source_linear_w_t.to_vec2::<f32>().map_err(Error::from)?;
        let source_linear_b_v = source_linear_b_t.to_vec1::<f32>().map_err(Error::from)?;
        if source_linear_w_v.len() != 1
            || source_linear_w_v[0].len() != 9
            || source_linear_b_v.len() != 1
        {
            return Err(Error::ModelLoadError(format!(
                "Unexpected Kokoro source linear shapes: weight={:?}, bias={:?}",
                source_linear_w_t.shape().dims(),
                source_linear_b_t.shape().dims(),
            )));
        }
        let mut source_linear_w = [0.0f32; 9];
        source_linear_w.copy_from_slice(&source_linear_w_v[0]);
        let source_linear_b = source_linear_b_v[0];
        let stft = KokoroStft::new(cfg.gen_istft_n_fft, cfg.gen_istft_hop_size);

        Ok(Self {
            cfg: cfg.clone(),
            num_kernels,
            num_upsamples,
            total_scale,
            harmonic_num: 8,
            sine_amp: 0.1,
            noise_std: 0.003,
            voiced_threshold: 10.0,
            injected_noise: None,
            ups,
            resblocks,
            noise_convs,
            noise_res,
            conv_post,
            source_linear_w,
            source_linear_b,
            stft,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        style: &Tensor,
        f0_curve: &Tensor,
        rng_seed: Option<u64>,
    ) -> Result<Vec<f32>> {
        let mut rows = self.forward_batch(x, style, f0_curve, &[rng_seed], None, None)?;
        rows.pop().ok_or_else(|| {
            Error::InferenceError("Kokoro generator returned an empty scalar batch".to_string())
        })
    }

    fn forward_batch(
        &self,
        x: &Tensor,
        style: &Tensor,
        f0_curve: &Tensor,
        rng_seeds: &[Option<u64>],
        curve_lengths: Option<&[usize]>,
        mask: Option<&RowMask>,
    ) -> Result<Vec<Vec<f32>>> {
        let profile = kokoro_profile_enabled();
        let t0 = Instant::now();
        let har = self.harmonic_features_batch(f0_curve, x.device(), rng_seeds, curve_lengths)?; // [B, n_fft+2, T_har]
        if profile {
            log_kokoro_profile("generator.harmonic_features", t0.elapsed());
        }
        let out = self.forward_with_harmonic(x, style, &har, mask)?;
        if profile {
            log_kokoro_profile("generator.total", t0.elapsed());
        }
        Ok(out)
    }

    /// `mask` holds each row's valid steps of `x` (twice its frame count)
    /// when the batch is padded.
    fn forward_with_harmonic(
        &self,
        x: &Tensor,
        style: &Tensor,
        har: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<Vec<Vec<f32>>> {
        // Stage `i` runs at the input rate times its upsample rates; the
        // last stage's reflection pad adds one step.
        let mut stage_masks = Vec::with_capacity(self.num_upsamples);
        let mut scale = 1usize;
        for i in 0..self.num_upsamples {
            scale *= self.cfg.upsample_rates[i];
            let extra = usize::from(i + 1 == self.num_upsamples);
            stage_masks.push(match mask {
                Some(mask) => Some(mask.rescaled(scale, extra)?),
                None => None,
            });
        }
        let stage_masks = &stage_masks;
        if x.device().is_cpu() && kokoro_cpu_stage_branches_parallel_enabled() {
            // Every stage's noise branch reads only the harmonic features and
            // the style, so on the CPU all of them start now, on their own
            // threads, and each stage joins its own after its upsample.
            return thread::scope(|scope| {
                let mut sources = (0..self.num_upsamples)
                    .map(|i| {
                        scope.spawn(move || {
                            self.source_branch(i, har, style, stage_masks[i].as_ref())
                                .map_err(|e| e.to_string())
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter();
                self.forward_stages(x, style, stage_masks, &mut |i, x| {
                    let profile = kokoro_profile_enabled();
                    let t0 = if profile { Some(Instant::now()) } else { None };
                    let x_up = self.ups[i].forward(x)?;
                    if let Some(t) = t0 {
                        log_kokoro_profile(
                            &format!("generator.stage.{i}.branch.upsample"),
                            t.elapsed(),
                        );
                    }
                    let t1 = if profile { Some(Instant::now()) } else { None };
                    let x_source = match sources.next().map(|handle| handle.join()) {
                        Some(Ok(Ok(source))) => source,
                        Some(Ok(Err(message))) => return Err(Error::InferenceError(message)),
                        _ => {
                            return Err(Error::InferenceError(
                                "Kokoro generator source branch worker thread panicked".to_string(),
                            ))
                        }
                    };
                    if let Some(t) = t1 {
                        log_kokoro_profile(
                            &format!("generator.stage.{i}.branch.source_wait"),
                            t.elapsed(),
                        );
                    }
                    Ok((x_up, x_source))
                })
            });
        }
        self.forward_stages(x, style, stage_masks, &mut |i, x| {
            let x_source = self.source_branch(i, har, style, stage_masks[i].as_ref())?;
            let profile = kokoro_profile_enabled();
            let t0 = if profile { Some(Instant::now()) } else { None };
            let x_up = self.ups[i].forward(x)?;
            if let Some(t) = t0 {
                sync_kokoro_profile_tensor(&x_up);
                log_kokoro_profile(&format!("generator.stage.{i}.branch.upsample"), t.elapsed());
            }
            Ok((x_up, x_source))
        })
    }

    /// The upsample stages, `conv_post` and the inverse STFT. `branches`
    /// gives stage `i` its upsampled input and its noise-branch features.
    fn forward_stages(
        &self,
        x: &Tensor,
        style: &Tensor,
        stage_masks: &[Option<RowMask>],
        branches: &mut dyn FnMut(usize, &Tensor) -> Result<(Tensor, Tensor)>,
    ) -> Result<Vec<Vec<f32>>> {
        let profile = kokoro_profile_enabled();
        let t1 = Instant::now();
        let mut x = x.clone();
        for i in 0..self.num_upsamples {
            let stage_t0 = if profile { Some(Instant::now()) } else { None };
            let t_stage_leaky = if profile { Some(Instant::now()) } else { None };
            x = ops::leaky_relu(&x, 0.1).map_err(Error::from)?;
            if let Some(t) = t_stage_leaky {
                sync_kokoro_profile_tensor(&x);
                log_kokoro_profile(&format!("generator.stage.{i}.leaky_relu"), t.elapsed());
            }
            let t_stage_branches = if profile { Some(Instant::now()) } else { None };
            let (x_up, x_source) = branches(i, &x)?;
            if let Some(t) = t_stage_branches {
                sync_kokoro_profile_tensor(&x_up);
                sync_kokoro_profile_tensor(&x_source);
                log_kokoro_profile(&format!("generator.stage.{i}.branches"), t.elapsed());
            }
            x = x_up;
            let t_stage_add = if profile { Some(Instant::now()) } else { None };
            x = if i + 1 == self.num_upsamples {
                reflection_pad_left1_match_time_add(&x, &x_source)?
            } else {
                match_time_add(&x, &x_source)?
            };
            if let Some(t) = t_stage_add {
                sync_kokoro_profile_tensor(&x);
                log_kokoro_profile(&format!("generator.stage.{i}.pad_add"), t.elapsed());
            }

            let base = i * self.num_kernels;
            let t_stage_resblocks = if profile { Some(Instant::now()) } else { None };
            let xs = self.run_stage_resblocks(base, &x, style, stage_masks[i].as_ref())?;
            if let Some(t) = t_stage_resblocks {
                sync_kokoro_profile_tensor(&xs);
                log_kokoro_profile(&format!("generator.stage.{i}.resblocks"), t.elapsed());
            }
            let t_stage_avg = if profile { Some(Instant::now()) } else { None };
            x = (xs / self.num_kernels as f64).map_err(Error::from)?;
            if let Some(t) = t_stage_avg {
                sync_kokoro_profile_tensor(&x);
                log_kokoro_profile(&format!("generator.stage.{i}.average"), t.elapsed());
            }
            if let Some(t) = stage_t0 {
                log_kokoro_profile(&format!("generator.stage.{i}.total"), t.elapsed());
            }
        }
        if profile {
            log_kokoro_profile("generator.neural_upsample", t1.elapsed());
        }

        let t2 = Instant::now();
        x = ops::leaky_relu(&x, 0.01).map_err(Error::from)?;
        x = self
            .conv_post
            .forward_bounded(&x, KOKORO_IM2COL_TILE_BYTES)
            .map_err(Error::from)?;
        if profile {
            sync_kokoro_profile_tensor(&x);
        }
        let (_b, c, _t) = x.dims3().map_err(Error::from)?;
        let n_bins = self.cfg.gen_istft_n_fft / 2 + 1;
        if c < n_bins * 2 {
            return Err(Error::InferenceError(format!(
                "Kokoro generator conv_post output channels {} < required {}",
                c,
                n_bins * 2
            )));
        }
        let spec = x
            .narrow(1, 0, n_bins)
            .map_err(Error::from)?
            .exp()
            .map_err(Error::from)?;
        let phase = x
            .narrow(1, n_bins, n_bins)
            .map_err(Error::from)?
            .sin()
            .map_err(Error::from)?;
        if profile {
            sync_kokoro_profile_tensor(&spec);
            sync_kokoro_profile_tensor(&phase);
            log_kokoro_profile("generator.conv_post_spec_phase", t2.elapsed());
        }
        let t3 = Instant::now();
        let inverse = |spec: &Tensor, phase: &Tensor| {
            if kokoro_device_istft_enabled(spec.device()) {
                self.stft.inverse_on_device(spec, phase)
            } else {
                self.stft.inverse(spec, phase)
            }
        };
        let audio = match stage_masks.last().and_then(Option::as_ref) {
            // A padded batch: each row's inverse STFT over its own frames,
            // so its last samples see the end of a signal, as when alone.
            Some(mask) => mask
                .lengths()
                .iter()
                .enumerate()
                .map(|(row, &frames)| {
                    let rows = inverse(
                        &spec
                            .narrow(0, row, 1)
                            .and_then(|spec| spec.narrow(2, 0, frames))
                            .and_then(|spec| spec.contiguous())
                            .map_err(Error::from)?,
                        &phase
                            .narrow(0, row, 1)
                            .and_then(|phase| phase.narrow(2, 0, frames))
                            .and_then(|phase| phase.contiguous())
                            .map_err(Error::from)?,
                    )?;
                    rows.into_iter().next().ok_or_else(|| {
                        Error::InferenceError("Kokoro iSTFT returned no row".to_string())
                    })
                })
                .collect::<Result<Vec<_>>>(),
            None => inverse(&spec, &phase),
        };
        audio.inspect(|_| {
            if profile {
                log_kokoro_profile("generator.istft_inverse", t3.elapsed());
            }
        })
    }

    fn harmonic_features(
        &self,
        f0_curve: &Tensor,
        device: &candle_core::Device,
        rng_seed: Option<u64>,
    ) -> Result<Tensor> {
        self.harmonic_features_batch(f0_curve, device, &[rng_seed], None)
    }

    fn harmonic_features_batch(
        &self,
        f0_curve: &Tensor,
        device: &candle_core::Device,
        rng_seeds: &[Option<u64>],
        curve_lengths: Option<&[usize]>,
    ) -> Result<Tensor> {
        let profile = kokoro_profile_enabled();
        let t0 = Instant::now();
        let (batch, _) = f0_curve.dims2().map_err(Error::from)?;
        if batch == 0 || rng_seeds.len() != batch {
            return Err(Error::InvalidInput(format!(
                "Kokoro harmonic batch has {batch} rows but {} RNG seeds",
                rng_seeds.len()
            )));
        }
        // Candle does not currently expose an exact device STFT/phase-accumulation
        // primitive on every supported backend. Download the complete cohort once,
        // then upload one stacked harmonic tensor rather than synchronizing per row.
        let mut f0_rows = f0_curve.to_vec2::<f32>().map_err(Error::from)?;
        // A padded row's source covers its own curve; its features are
        // zero past it, as the stage convolutions expect.
        if let Some(lengths) = curve_lengths {
            for (row, &length) in f0_rows.iter_mut().zip(lengths) {
                row.truncate(length);
            }
        }
        if profile {
            log_kokoro_profile("generator.harmonic.f0_download", t0.elapsed());
        }
        if f0_rows.iter().any(Vec::is_empty) {
            return Err(Error::InferenceError(
                "Kokoro generator received empty F0 curve".to_string(),
            ));
        }
        let t1 = Instant::now();
        let harmonic_rows = f0_rows
            .par_iter()
            .zip(rng_seeds.par_iter())
            .map(|(f0, rng_seed)| {
                let upsampled_f0 = repeat_nearest(f0, self.total_scale);
                let seed = rng_seed.unwrap_or_else(rand::random::<u64>);
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                synth_harmonic_source_kokoro(
                    &upsampled_f0,
                    self.harmonic_num,
                    self.total_scale,
                    self.sine_amp,
                    self.noise_std,
                    self.voiced_threshold,
                    &self.source_linear_w,
                    self.source_linear_b,
                    KokoroConfig::TARGET_SAMPLE_RATE as f32,
                    self.injected_noise.as_ref().map(|noise| noise.as_slice()),
                    &mut rng,
                )
            })
            .collect::<Vec<_>>();
        if profile {
            log_kokoro_profile("generator.harmonic.source", t1.elapsed());
        }
        let t2 = Instant::now();
        let spectra = harmonic_rows
            .iter()
            .map(|source| self.stft.transform(source))
            .collect::<Result<Vec<_>>>()?;
        if profile {
            log_kokoro_profile("generator.harmonic.stft", t2.elapsed());
        }
        let n_bins = self.cfg.gen_istft_n_fft / 2 + 1;
        let frames = spectra
            .iter()
            .map(|(mag, _)| mag.len().checked_div(n_bins).unwrap_or(0))
            .max()
            .unwrap_or(0);
        let mut har = vec![0.0f32; batch * n_bins * 2 * frames];
        for (batch_index, (mag, phase)) in spectra.iter().enumerate() {
            let row_frames = mag.len().checked_div(n_bins).unwrap_or(0);
            if phase.len() != mag.len() || (curve_lengths.is_none() && row_frames != frames) {
                return Err(Error::InferenceError(
                    "Kokoro duration bucket produced mismatched harmonic widths".to_string(),
                ));
            }
            let row_base = batch_index * n_bins * 2 * frames;
            for k in 0..n_bins {
                for t in 0..row_frames {
                    har[row_base + k * frames + t] = mag[t * n_bins + k];
                    har[row_base + (n_bins + k) * frames + t] = phase[t * n_bins + k];
                }
            }
        }
        let t3 = Instant::now();
        let har_t =
            Tensor::from_vec(har, (batch, n_bins * 2, frames), device).map_err(Error::from)?;
        if profile {
            log_kokoro_profile("generator.harmonic.tensor_upload", t3.elapsed());
            log_kokoro_profile("generator.harmonic.total", t0.elapsed());
        }
        Ok(har_t)
    }

    /// Stage `i`'s noise branch: the harmonic features through the stage's
    /// source conv and its residual block.
    fn source_branch(
        &self,
        i: usize,
        har: &Tensor,
        style: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<Tensor> {
        let profile = kokoro_profile_enabled();
        let t0 = if profile { Some(Instant::now()) } else { None };
        let mut x_source = self.noise_convs[i].forward(har).map_err(Error::from)?;
        if let Some(t) = t0 {
            sync_kokoro_profile_tensor(&x_source);
            log_kokoro_profile(
                &format!("generator.stage.{i}.branch.source_conv"),
                t.elapsed(),
            );
        }
        let t1 = if profile { Some(Instant::now()) } else { None };
        let source_res_prefix = if profile {
            Some(format!("generator.stage.{i}.branch.source_res"))
        } else {
            None
        };
        x_source = self.noise_res[i].forward_profiled(
            &x_source,
            style,
            source_res_prefix.as_deref(),
            mask,
        )?;
        if let Some(t) = t1 {
            sync_kokoro_profile_tensor(&x_source);
            log_kokoro_profile(
                &format!("generator.stage.{i}.branch.source_res"),
                t.elapsed(),
            );
        }
        Ok(x_source)
    }

    fn run_stage_resblocks(
        &self,
        base: usize,
        x: &Tensor,
        style: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<Tensor> {
        if x.device().is_cpu() && self.num_kernels > 1 && kokoro_cpu_resblocks_parallel_enabled() {
            return self.run_stage_resblocks_parallel_cpu(base, x, style, mask);
        }
        let profile = kokoro_profile_enabled();
        let mut xs = if profile {
            self.resblocks[base].forward_profiled(
                x,
                style,
                Some(&format!("generator.resblock.{base}")),
                mask,
            )?
        } else {
            self.resblocks[base].forward(x, style, mask)?
        };
        for j in 1..self.num_kernels {
            let idx = base + j;
            let y = if profile {
                self.resblocks[idx].forward_profiled(
                    x,
                    style,
                    Some(&format!("generator.resblock.{idx}")),
                    mask,
                )?
            } else {
                self.resblocks[idx].forward(x, style, mask)?
            };
            xs = (xs + y).map_err(Error::from)?;
        }
        Ok(xs)
    }

    fn run_stage_resblocks_parallel_cpu(
        &self,
        base: usize,
        x: &Tensor,
        style: &Tensor,
        mask: Option<&RowMask>,
    ) -> Result<Tensor> {
        let mut outputs = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.num_kernels);
            for j in 0..self.num_kernels {
                let block = &self.resblocks[base + j];
                let xj = x.clone();
                let sj = style.clone();
                handles.push(
                    scope.spawn(move || block.forward(&xj, &sj, mask).map_err(|e| e.to_string())),
                );
            }
            let mut outs = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(Ok(t)) => outs.push(t),
                    Ok(Err(msg)) => return Err(Error::InferenceError(msg)),
                    Err(_) => {
                        return Err(Error::InferenceError(
                            "Kokoro generator resblock worker thread panicked".to_string(),
                        ))
                    }
                }
            }
            Ok::<Vec<Tensor>, Error>(outs)
        })?;
        let mut acc = outputs.remove(0);
        for y in outputs {
            acc = (acc + y).map_err(Error::from)?;
        }
        Ok(acc)
    }
}

/// A generator upsample layer: the CPU's direct transposed conv when it
/// applies (`kernels::conv1d_direct`), the Metal stride kernel, else Candle's.
#[derive(Debug)]
struct KokoroUpsample {
    conv: ConvTranspose1d,
    direct: Option<DirectConvTranspose1d>,
    #[cfg(feature = "metal")]
    phase: Option<MetalConvTranspose1d>,
    /// On CUDA: the same layer with no padding, whose output is trimmed.
    unpadded: Option<ConvTranspose1d>,
}

/// `conv` with its padding removed: Candle's transposed conv takes its
/// matmul + col2im path only without padding (with padding it runs one
/// thread per output sample), and padding `p` only trims `p` samples from
/// each end of the unpadded output.
fn unpadded_conv_transpose1d(conv: &ConvTranspose1d) -> Option<ConvTranspose1d> {
    let cfg = *conv.config();
    (cfg.padding > 0 && cfg.output_padding == 0 && cfg.dilation == 1 && cfg.groups == 1).then(
        || {
            ConvTranspose1d::new(
                conv.weight().clone(),
                conv.bias().cloned(),
                ConvTranspose1dConfig { padding: 0, ..cfg },
            )
        },
    )
}

/// `unpadded`'s output trimmed to what the layer with `padding` returns.
fn trimmed_unpadded_conv_transpose1d(
    unpadded: &ConvTranspose1d,
    padding: usize,
    x: &Tensor,
) -> CandleResult<Tensor> {
    // One row at a time: Candle's col2im path broadcasts the kernel over the
    // batch through a zero stride, which its CPU GEMM reads wrongly for a
    // second row (measured: batch 2 differs by 1.8 from the padded layer),
    // so no backend is trusted with a batch here.
    let batch = x.dim(0)?;
    let rows = (0..batch)
        .map(|row| {
            let full = unpadded.forward(&x.narrow(0, row, 1)?.contiguous()?)?;
            let length = full.dim(2)?;
            full.narrow(2, padding, length - 2 * padding)
        })
        .collect::<CandleResult<Vec<_>>>()?;
    Tensor::cat(&rows, 0)?.contiguous()
}

impl KokoroUpsample {
    fn new(conv: ConvTranspose1d) -> Result<Self> {
        let direct = if kokoro_cpu_direct_conv_enabled() {
            DirectConvTranspose1d::from_conv(&conv).map_err(Error::from)?
        } else {
            None
        };
        #[cfg(feature = "metal")]
        let phase = if super::prosody::kokoro_metal_tile_conv_enabled() {
            MetalConvTranspose1d::from_conv(&conv).map_err(Error::from)?
        } else {
            None
        };
        let unpadded = conv
            .weight()
            .device()
            .is_cuda()
            .then(|| unpadded_conv_transpose1d(&conv))
            .flatten();
        Ok(Self {
            conv,
            direct,
            #[cfg(feature = "metal")]
            phase,
            unpadded,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(direct) = self.direct.as_ref().filter(|direct| direct.accepts(x)) {
            return direct.forward(x).map_err(Error::from);
        }
        #[cfg(feature = "metal")]
        if let Some(phase) = self.phase.as_ref().filter(|phase| phase.accepts(x)) {
            return phase.forward(x).map_err(Error::from);
        }
        if let Some(unpadded) = self.unpadded.as_ref().filter(|_| x.device().is_cuda()) {
            return trimmed_unpadded_conv_transpose1d(unpadded, self.conv.config().padding, x)
                .map_err(Error::from);
        }
        kokoro_upsample_conv_transpose1d(&self.conv, x)
    }
}

fn kokoro_upsample_conv_transpose1d(up: &ConvTranspose1d, x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    {
        let cfg = *up.config();
        if x.device().is_metal()
            && x.dtype() == DType::F32
            && cfg.groups == 1
            && cfg.dilation == 1
            && cfg.output_padding == 0
            && matches!((cfg.stride, cfg.padding), (10, 5) | (6, 3))
        {
            if let Some(bias) = up.bias() {
                let op = KokoroConvTranspose1dStrideMetalOp {
                    stride: cfg.stride,
                    padding: cfg.padding,
                };
                if let Ok(out) = x.apply_op3_no_bwd(up.weight(), bias, &op) {
                    return Ok(out);
                }
            }
        }
    }

    up.forward(x).map_err(Error::from)
}

#[cfg(feature = "metal")]
#[derive(Debug, Clone, Copy)]
struct KokoroConvTranspose1dStrideMetalOp {
    stride: usize,
    padding: usize,
}

#[cfg(feature = "metal")]
impl CustomOp3 for KokoroConvTranspose1dStrideMetalOp {
    fn name(&self) -> &'static str {
        "kokoro-conv-transpose1d-stride-metal"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        candle_core::bail!("kokoro-conv-transpose1d-stride-metal requires Metal tensors")
    }

    fn metal_fwd(
        &self,
        input_storage: &MetalStorage,
        input_layout: &Layout,
        weight_storage: &MetalStorage,
        weight_layout: &Layout,
        bias_storage: &MetalStorage,
        bias_layout: &Layout,
    ) -> CandleResult<(MetalStorage, Shape)> {
        if input_storage.dtype() != DType::F32
            || weight_storage.dtype() != DType::F32
            || bias_storage.dtype() != DType::F32
        {
            candle_core::bail!("kokoro-conv-transpose1d-stride-metal only supports F32 tensors")
        }
        if !input_layout.is_contiguous()
            || !weight_layout.is_contiguous()
            || !bias_layout.is_contiguous()
        {
            candle_core::bail!("kokoro-conv-transpose1d-stride-metal requires contiguous tensors")
        }
        let input_dims = input_layout.shape().dims();
        let weight_dims = weight_layout.shape().dims();
        let bias_dims = bias_layout.shape().dims();
        if input_dims.len() != 3 || weight_dims.len() != 3 {
            candle_core::bail!("kokoro-conv-transpose1d-stride-metal expects rank-3 tensors")
        }
        let batch = input_dims[0];
        let c_in = input_dims[1];
        let l_in = input_dims[2];
        let weight_c_in = weight_dims[0];
        let c_out = weight_dims[1];
        let k_size = weight_dims[2];
        if weight_c_in != c_in {
            candle_core::bail!(
                "kokoro-conv-transpose1d-stride-metal channel mismatch: input={c_in}, weight={weight_c_in}"
            )
        }
        match bias_dims {
            [b] if *b == c_out => {}
            other => candle_core::bail!(
                "kokoro-conv-transpose1d-stride-metal bias shape {:?} does not match c_out={c_out}",
                other
            ),
        }
        if !matches!(
            (self.stride, self.padding, k_size),
            (10, 5, 20) | (6, 3, 12)
        ) {
            candle_core::bail!(
                "kokoro-conv-transpose1d-stride-metal unsupported stride/padding/kernel: {}/{}/{}",
                self.stride,
                self.padding,
                k_size
            )
        }
        let l_out = (l_in - 1)
            .saturating_mul(self.stride)
            .saturating_sub(2 * self.padding)
            .saturating_add(k_size);
        let elem_count = batch.saturating_mul(c_out).saturating_mul(l_out);
        if elem_count > u32::MAX as usize
            || batch > u32::MAX as usize
            || c_in > u32::MAX as usize
            || c_out > u32::MAX as usize
            || l_in > u32::MAX as usize
            || l_out > u32::MAX as usize
            || k_size > u32::MAX as usize
        {
            candle_core::bail!("kokoro-conv-transpose1d-stride-metal tensor is too large")
        }

        let device = input_storage.device().clone();
        let output = device.new_buffer(elem_count, DType::F32, "kokoro-conv-transpose1d")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("kokoro-conv-transpose1d");
        let pipeline = kokoro_conv_transpose1d_stride_pipeline(device.metal_device())?;
        encoder.set_compute_pipeline_state(&pipeline);

        encoder.set_input_buffer(
            0,
            Some(input_storage.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder.set_input_buffer(
            1,
            Some(weight_storage.buffer()),
            weight_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder.set_input_buffer(
            2,
            Some(bias_storage.buffer()),
            bias_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder.set_output_buffer(3, Some(&output), 0);
        encoder.set_bytes(4, &(batch as u32));
        encoder.set_bytes(5, &(c_in as u32));
        encoder.set_bytes(6, &(c_out as u32));
        encoder.set_bytes(7, &(l_in as u32));
        encoder.set_bytes(8, &(l_out as u32));
        encoder.set_bytes(9, &(k_size as u32));
        encoder.set_bytes(10, &(self.stride as u32));
        encoder.set_bytes(11, &(self.padding as u32));

        let threads_per_threadgroup = pipeline.max_total_threads_per_threadgroup().clamp(1, 256);
        encoder.dispatch_threads(
            objc2_metal::MTLSize {
                width: elem_count,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: threads_per_threadgroup,
                height: 1,
                depth: 1,
            },
        );

        drop(encoder);

        Ok((
            MetalStorage::new(output, device, elem_count, DType::F32),
            Shape::from((batch, c_out, l_out)),
        ))
    }
}

#[cfg(feature = "metal")]
fn kokoro_conv_transpose1d_stride_pipeline(device: &MetalDevice) -> CandleResult<ComputePipeline> {
    static PIPELINES: OnceLock<Mutex<HashMap<u64, ComputePipeline>>> = OnceLock::new();
    let registry_id = device.registry_id();
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));

    if let Some(pipeline) = pipelines
        .lock()
        .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        .get(&registry_id)
        .cloned()
    {
        return Ok(pipeline);
    }

    let library = device
        .new_library_with_source(KOKORO_DECODER_METAL_SOURCE, None)
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function("kokoro_conv_transpose1d_stride_f32", None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;

    pipelines
        .lock()
        .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        .insert(registry_id, pipeline.clone());

    Ok(pipeline)
}

#[derive(Debug)]
struct AdaInResBlock1 {
    convs1: Vec<KokoroConv1d>,
    convs2: Vec<KokoroConv1d>,
    adain1: Vec<AdaIN1d>,
    adain2: Vec<AdaIN1d>,
    alpha1: Vec<Tensor>,
    alpha2: Vec<Tensor>,
}

impl AdaInResBlock1 {
    fn load(
        channels: usize,
        kernel_size: usize,
        dilations: &[usize],
        style_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        if dilations.len() != 3 {
            return Err(Error::ModelLoadError(format!(
                "Kokoro AdaInResBlock1 expects 3 dilations, got {}",
                dilations.len()
            )));
        }
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);
        let mut adain1 = Vec::with_capacity(3);
        let mut adain2 = Vec::with_capacity(3);
        let mut alpha1 = Vec::with_capacity(3);
        let mut alpha2 = Vec::with_capacity(3);
        for j in 0..3 {
            let d1 = dilations[j];
            convs1.push(KokoroConv1d::new(load_weight_norm_conv1d_no_bias(
                vb.pp(format!("convs1.{j}")),
                Conv1dConfig {
                    padding: get_padding(kernel_size, d1),
                    stride: 1,
                    dilation: d1,
                    groups: 1,
                    cudnn_fwd_algo: None,
                },
            )?)?);
            convs2.push(KokoroConv1d::new(load_weight_norm_conv1d(
                vb.pp(format!("convs2.{j}")),
                Conv1dConfig {
                    padding: get_padding(kernel_size, 1),
                    stride: 1,
                    dilation: 1,
                    groups: 1,
                    cudnn_fwd_algo: None,
                },
            )?)?);
            adain1.push(AdaIN1d::load(
                style_dim,
                channels,
                vb.pp(format!("adain1.{j}")),
            )?);
            adain2.push(AdaIN1d::load(
                style_dim,
                channels,
                vb.pp(format!("adain2.{j}")),
            )?);
            alpha1.push(
                vb.get_unchecked_dtype(&format!("alpha1.{j}"), DType::F32)
                    .map_err(Error::from)?,
            );
            alpha2.push(
                vb.get_unchecked_dtype(&format!("alpha2.{j}"), DType::F32)
                    .map_err(Error::from)?,
            );
        }
        Ok(Self {
            convs1,
            convs2,
            adain1,
            adain2,
            alpha1,
            alpha2,
        })
    }

    fn forward(&self, x: &Tensor, style: &Tensor, mask: Option<&RowMask>) -> Result<Tensor> {
        self.forward_profiled(x, style, None, mask)
    }

    /// With a mask (a padded batch) the input's padding may hold anything:
    /// both AdaINs take their statistics over a row's valid steps and zero
    /// its padding, so each conv reads zeros past the row's end, and the
    /// output's padding is zeroed.
    fn forward_profiled(
        &self,
        x: &Tensor,
        style: &Tensor,
        profile_prefix: Option<&str>,
        mask: Option<&RowMask>,
    ) -> Result<Tensor> {
        let profile = profile_prefix.is_some() && kokoro_profile_enabled();
        let mut x = x.clone();
        for j in 0..3 {
            let t_adain1 = if profile { Some(Instant::now()) } else { None };
            let mut xt = self.adain1[j].forward_snake_masked(&x, style, &self.alpha1[j], mask)?;
            if let (Some(prefix), Some(t)) = (profile_prefix, t_adain1) {
                sync_kokoro_profile_tensor(&xt);
                log_kokoro_profile(&format!("{prefix}.iter.{j}.adain1_snake"), t.elapsed());
            }
            let t_conv1 = if profile { Some(Instant::now()) } else { None };
            xt = self.convs1[j]
                .forward_bounded(&xt, KOKORO_IM2COL_TILE_BYTES)
                .map_err(Error::from)?;
            if let (Some(prefix), Some(t)) = (profile_prefix, t_conv1) {
                sync_kokoro_profile_tensor(&xt);
                log_kokoro_profile(&format!("{prefix}.iter.{j}.conv1"), t.elapsed());
            }
            let t_adain2 = if profile { Some(Instant::now()) } else { None };
            xt = self.adain2[j].forward_snake_masked(&xt, style, &self.alpha2[j], mask)?;
            if let (Some(prefix), Some(t)) = (profile_prefix, t_adain2) {
                sync_kokoro_profile_tensor(&xt);
                log_kokoro_profile(&format!("{prefix}.iter.{j}.adain2_snake"), t.elapsed());
            }
            let t_conv2 = if profile { Some(Instant::now()) } else { None };
            xt = self.convs2[j]
                .forward_bounded(&xt, KOKORO_IM2COL_TILE_BYTES)
                .map_err(Error::from)?;
            if let (Some(prefix), Some(t)) = (profile_prefix, t_conv2) {
                sync_kokoro_profile_tensor(&xt);
                log_kokoro_profile(&format!("{prefix}.iter.{j}.conv2"), t.elapsed());
            }
            let t_add = if profile { Some(Instant::now()) } else { None };
            x = (xt + x).map_err(Error::from)?;
            if let (Some(prefix), Some(t)) = (profile_prefix, t_add) {
                sync_kokoro_profile_tensor(&x);
                log_kokoro_profile(&format!("{prefix}.iter.{j}.residual_add"), t.elapsed());
            }
        }
        masked(x, mask)
    }
}

struct KokoroStft {
    n_fft: usize,
    hop: usize,
    window: Vec<f32>,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,
    /// The device iSTFT's synthesis and squared-window kernels, built on
    /// first use on the logits' device.
    device_kernels: Arc<std::sync::OnceLock<(Tensor, Tensor)>>,
}

impl fmt::Debug for KokoroStft {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KokoroStft")
            .field("n_fft", &self.n_fft)
            .field("hop", &self.hop)
            .field("window_len", &self.window.len())
            .finish()
    }
}

impl Clone for KokoroStft {
    fn clone(&self) -> Self {
        Self {
            n_fft: self.n_fft,
            hop: self.hop,
            window: self.window.clone(),
            fft_fwd: self.fft_fwd.clone(),
            fft_inv: self.fft_inv.clone(),
            device_kernels: self.device_kernels.clone(),
        }
    }
}

impl KokoroStft {
    fn new(n_fft: usize, hop: usize) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        Self {
            n_fft,
            hop,
            window: hann_window_periodic(n_fft),
            fft_fwd: planner.plan_fft_forward(n_fft.max(1)),
            fft_inv: planner.plan_fft_inverse(n_fft.max(1)),
            device_kernels: Arc::new(std::sync::OnceLock::new()),
        }
    }

    /// `[2 * bins, 1, n_fft]` synthesis kernel (the real inverse DFT of each
    /// bin's real and imaginary part, windowed: DC and Nyquist once, the
    /// other bins twice, over `n_fft`) and the `[1, 1, n_fft]` squared
    /// window, on `device`.
    fn device_kernels(&self, device: &candle_core::Device) -> Result<&(Tensor, Tensor)> {
        if let Some(kernels) = self.device_kernels.get() {
            return Ok(kernels);
        }
        let n = self.n_fft;
        let bins = n / 2 + 1;
        let mut synthesis = vec![0f32; 2 * bins * n];
        for k in 0..bins {
            let weight = if k == 0 || 2 * k == n { 1.0 } else { 2.0 } / n as f64;
            for i in 0..n {
                let angle = 2.0 * std::f64::consts::PI * ((k * i) % n) as f64 / n as f64;
                let window = f64::from(self.window[i]);
                synthesis[k * n + i] = (weight * angle.cos() * window) as f32;
                // The DC and Nyquist bins' imaginary parts never reach the
                // real output.
                if k != 0 && 2 * k != n {
                    synthesis[(bins + k) * n + i] = (-weight * angle.sin() * window) as f32;
                }
            }
        }
        let window_sq = self.window.iter().map(|w| w * w).collect::<Vec<_>>();
        let kernels = (
            Tensor::from_vec(synthesis, (2 * bins, 1, n), device)?,
            Tensor::from_vec(window_sq, (1, 1, n), device)?,
        );
        let _ = self.device_kernels.set(kernels);
        self.device_kernels
            .get()
            .ok_or_else(|| Error::InferenceError("Kokoro iSTFT kernels were not kept".into()))
    }

    /// [`Self::inverse`] on the tensors' device: the spectrum's overlap-add
    /// is one transposed convolution with the synthesis kernel, normalised by
    /// the squared-window envelope (the same transposed convolution of ones),
    /// with the same zero-envelope, non-finite, centre-trim and clamp rules;
    /// only the waveforms come back, in one copy (the host path reads back
    /// the magnitude and phase, twice as many values, and runs a small FFT
    /// per frame). Rows are independent, so a row's audio does not depend on
    /// the batch.
    fn inverse_on_device(&self, magnitude: &Tensor, phase: &Tensor) -> Result<Vec<Vec<f32>>> {
        let (b, n_bins, frames) = magnitude.dims3().map_err(Error::from)?;
        if b == 0 || phase.dims() != magnitude.dims() || n_bins != self.n_fft / 2 + 1 {
            return Err(Error::InferenceError(format!(
                "Kokoro iSTFT expects matching non-empty [B,{},frames] tensors, got mag={:?}, phase={:?}",
                self.n_fft / 2 + 1,
                magnitude.shape().dims(),
                phase.shape().dims(),
            )));
        }
        if frames == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        let device = magnitude.device();
        let (synthesis, window_sq) = self.device_kernels(device)?;
        let magnitude = magnitude.to_dtype(DType::F32)?.relu()?;
        let phase = phase.to_dtype(DType::F32)?;
        let spectrum = Tensor::cat(
            &[(&magnitude * phase.cos()?)?, (&magnitude * phase.sin()?)?],
            1,
        )?;
        // The centre padding is trimmed by the transposed convolutions'
        // padding, as the host drops it after the overlap-add.
        let length = (frames - 1) * self.hop + self.n_fft;
        let pad = if length > self.n_fft / 2 * 2 {
            self.n_fft / 2
        } else {
            0
        };
        let output = spectrum.conv_transpose1d(synthesis, pad, 0, self.hop, 1, 1)?;
        let envelope = Tensor::ones((1, 1, frames), DType::F32, device)?
            .conv_transpose1d(window_sq, pad, 0, self.hop, 1, 1)?;
        // Where the envelope vanishes the host leaves the sample as it is:
        // dividing it by one does the same.
        let envelope = envelope
            .gt(1e-8)?
            .where_cond(&envelope, &envelope.ones_like()?)?;
        let output = output.broadcast_div(&envelope)?;
        let finite = output
            .eq(&output)?
            .broadcast_mul(&output.abs()?.le(f32::MAX as f64)?)?;
        finite
            .where_cond(&output, &output.zeros_like()?)?
            .clamp(-1f32, 1f32)?
            .squeeze(1)?
            .to_vec2::<f32>()
            .map_err(Error::from)
    }

    fn transform(&self, input: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if input.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.n_fft == 0 || self.hop == 0 {
            return Err(Error::InferenceError(
                "Invalid Kokoro STFT n_fft/hop".to_string(),
            ));
        }
        let pad = self.n_fft / 2;
        let padded = reflect_pad_1d_center(input, pad)?;
        if padded.len() < self.n_fft {
            return Ok((Vec::new(), Vec::new()));
        }
        let n_bins = self.n_fft / 2 + 1;
        let frames = (padded.len() - self.n_fft) / self.hop + 1;
        let mut mag = vec![0.0f32; frames * n_bins];
        let mut phase = vec![0.0f32; frames * n_bins];
        // Frames are independent: blocks of them run on the rayon pool.
        const FRAME_BLOCK: usize = 1_024;
        mag.par_chunks_mut(FRAME_BLOCK * n_bins)
            .zip(phase.par_chunks_mut(FRAME_BLOCK * n_bins))
            .enumerate()
            .for_each_init(
                || vec![Complex32::new(0.0, 0.0); self.n_fft],
                |buf, (block, (mag_block, phase_block))| {
                    for (frame, (mag_frame, phase_frame)) in mag_block
                        .chunks_mut(n_bins)
                        .zip(phase_block.chunks_mut(n_bins))
                        .enumerate()
                    {
                        let start = (block * FRAME_BLOCK + frame) * self.hop;
                        for i in 0..self.n_fft {
                            buf[i] = Complex32::new(padded[start + i] * self.window[i], 0.0);
                        }
                        self.fft_fwd.process(buf);
                        for k in 0..n_bins {
                            mag_frame[k] = buf[k].norm();
                            phase_frame[k] = buf[k].arg();
                        }
                    }
                },
            );
        Ok((mag, phase))
    }

    fn inverse(&self, magnitude: &Tensor, phase: &Tensor) -> Result<Vec<Vec<f32>>> {
        let (b, n_bins, frames) = magnitude.dims3().map_err(Error::from)?;
        let (b2, n_bins2, frames2) = phase.dims3().map_err(Error::from)?;
        if b == 0 || b != b2 || n_bins != n_bins2 || frames != frames2 {
            return Err(Error::InferenceError(format!(
                "Kokoro iSTFT expects matching non-empty [B,n_bins,frames] tensors, got mag={:?}, phase={:?}",
                magnitude.shape().dims(),
                phase.shape().dims(),
            )));
        }
        let mag = magnitude
            .flatten_all()
            .map_err(Error::from)?
            .to_vec1::<f32>()
            .map_err(Error::from)?;
        let ph = phase
            .flatten_all()
            .map_err(Error::from)?
            .to_vec1::<f32>()
            .map_err(Error::from)?;

        if frames == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        let output_len = (frames - 1) * self.hop + self.n_fft;
        let mut outputs = Vec::with_capacity(b);
        for batch_index in 0..b {
            let mut output = vec![0.0f32; output_len];
            let mut envelope = vec![0.0f32; output_len];
            let mut spectrum = vec![Complex32::new(0.0, 0.0); self.n_fft];
            let batch_base = batch_index * n_bins * frames;

            for frame_idx in 0..frames {
                spectrum.fill(Complex32::new(0.0, 0.0));
                for k in 0..n_bins {
                    let idx = batch_base + k * frames + frame_idx;
                    let m = mag[idx].max(0.0);
                    let p = ph[idx];
                    spectrum[k] = Complex32::from_polar(m, p);
                }
                for k in 1..(n_bins.saturating_sub(1)) {
                    spectrum[self.n_fft - k] = spectrum[k].conj();
                }
                self.fft_inv.process(&mut spectrum);
                let start = frame_idx * self.hop;
                for n in 0..self.n_fft {
                    let sample = (spectrum[n].re / self.n_fft as f32) * self.window[n];
                    let idx = start + n;
                    output[idx] += sample;
                    envelope[idx] += self.window[n] * self.window[n];
                }
            }

            for (y, env) in output.iter_mut().zip(envelope.iter()) {
                if *env > 1e-8 {
                    *y /= *env;
                }
                if !y.is_finite() {
                    *y = 0.0;
                }
            }
            let pad = self.n_fft / 2;
            let mut trimmed = if output.len() > pad * 2 {
                output[pad..output.len() - pad].to_vec()
            } else {
                output
            };
            for sample in &mut trimmed {
                *sample = sample.clamp(-1.0, 1.0);
            }
            outputs.push(trimmed);
        }
        Ok(outputs)
    }
}

fn get_padding(kernel_size: usize, dilation: usize) -> usize {
    (kernel_size
        .saturating_mul(dilation)
        .saturating_sub(dilation))
        / 2
}

fn upsample_nearest_1d(x: &Tensor, factor: usize) -> Result<Tensor> {
    if factor <= 1 {
        return Ok(x.clone());
    }
    let (b, c, t) = x.dims3().map_err(Error::from)?;
    x.unsqueeze(3)
        .map_err(Error::from)?
        .broadcast_as((b, c, t, factor))
        .map_err(Error::from)?
        .reshape((b, c, t * factor))
        .map_err(Error::from)
}

fn reflection_pad_left1(x: &Tensor) -> Result<Tensor> {
    let (_b, _c, t) = x.dims3().map_err(Error::from)?;
    if t < 2 {
        return Err(Error::InferenceError(
            "Kokoro reflection pad requires time length >= 2".to_string(),
        ));
    }
    let left = x.narrow(2, 1, 1).map_err(Error::from)?;
    Tensor::cat(&[left, x.clone()], 2).map_err(Error::from)
}

fn reflection_pad_left1_match_time_add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.device().is_cpu() {
        if let Ok(out) = a.apply_op2_no_bwd(b, &ReflectionPadLeft1AddCpuOp) {
            return Ok(out);
        }
    }
    let padded = reflection_pad_left1(a)?;
    match_time_add(&padded, b)
}

#[derive(Debug, Clone, Copy)]
struct ReflectionPadLeft1AddCpuOp;

impl CustomOp2 for ReflectionPadLeft1AddCpuOp {
    fn name(&self) -> &'static str {
        "kokoro-reflection-pad-left1-add-cpu"
    }

    fn cpu_fwd(
        &self,
        a_storage: &CpuStorage,
        a_layout: &Layout,
        b_storage: &CpuStorage,
        b_layout: &Layout,
    ) -> CandleResult<(CpuStorage, Shape)> {
        let a = match a_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-reflection-pad-left1-add-cpu only supports F32 lhs"),
        };
        let b = match b_storage {
            CpuStorage::F32(values) => values,
            _ => candle_core::bail!("kokoro-reflection-pad-left1-add-cpu only supports F32 rhs"),
        };
        let a = match a_layout.contiguous_offsets() {
            Some((start, end)) => &a[start..end],
            None => {
                candle_core::bail!("kokoro-reflection-pad-left1-add-cpu requires contiguous lhs")
            }
        };
        let b = match b_layout.contiguous_offsets() {
            Some((start, end)) => &b[start..end],
            None => {
                candle_core::bail!("kokoro-reflection-pad-left1-add-cpu requires contiguous rhs")
            }
        };

        let a_dims = a_layout.shape().dims();
        let b_dims = b_layout.shape().dims();
        if a_dims.len() != 3 || b_dims.len() != 3 {
            candle_core::bail!("kokoro-reflection-pad-left1-add-cpu expects [B,C,T] tensors")
        }
        let batch = a_dims[0];
        let channels = a_dims[1];
        let a_time = a_dims[2];
        let b_time = b_dims[2];
        if b_dims[0] != batch || b_dims[1] != channels {
            candle_core::bail!(
                "kokoro-reflection-pad-left1-add-cpu shape mismatch {:?} vs {:?}",
                a_dims,
                b_dims
            )
        }
        if a_time < 2 {
            candle_core::bail!("kokoro-reflection-pad-left1-add-cpu requires lhs time >= 2")
        }
        let out_time = (a_time + 1).min(b_time);
        if out_time == 0 {
            candle_core::bail!("kokoro-reflection-pad-left1-add-cpu requires non-empty output")
        }
        let expected_a = batch * channels * a_time;
        let expected_b = batch * channels * b_time;
        if a.len() != expected_a || b.len() != expected_b {
            candle_core::bail!(
                "kokoro-reflection-pad-left1-add-cpu storage length mismatch: lhs={}, rhs={}, expected lhs={}, rhs={}",
                a.len(),
                b.len(),
                expected_a,
                expected_b
            )
        }

        let mut out = vec![0.0f32; batch * channels * out_time];
        out.par_chunks_mut(out_time)
            .enumerate()
            .for_each(|(row, out_row)| {
                let a_base = row * a_time;
                let b_base = row * b_time;
                for t in 0..out_time {
                    let a_t = if t == 0 { 1 } else { t - 1 };
                    out_row[t] = a[a_base + a_t] + b[b_base + t];
                }
            });

        Ok((
            CpuStorage::F32(out),
            Shape::from((batch, channels, out_time)),
        ))
    }
}

fn match_time_add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (ba, ca, ta) = a.dims3().map_err(Error::from)?;
    let (bb, cb, tb) = b.dims3().map_err(Error::from)?;
    if ba != bb || ca != cb {
        return Err(Error::InferenceError(format!(
            "Kokoro generator add shape mismatch {:?} vs {:?}",
            a.shape().dims(),
            b.shape().dims()
        )));
    }
    if ta == tb {
        return (a + b).map_err(Error::from);
    }
    let t = ta.min(tb);
    let a2 = a.narrow(2, 0, t).map_err(Error::from)?;
    let b2 = b.narrow(2, 0, t).map_err(Error::from)?;
    (a2 + b2).map_err(Error::from)
}

fn repeat_nearest(input: &[f32], factor: usize) -> Vec<f32> {
    if factor <= 1 {
        return input.to_vec();
    }
    let mut out = Vec::with_capacity(input.len().saturating_mul(factor));
    for &v in input {
        for _ in 0..factor {
            out.push(v);
        }
    }
    out
}

/// Samples per block of the harmonic source: each block draws its noise
/// from its own ChaCha stream, so blocks run on the rayon pool and a seed
/// still fixes every sample.
const HARMONIC_NOISE_BLOCK: usize = 4_096;

fn synth_harmonic_source_kokoro(
    upsampled_f0: &[f32],
    harmonic_num: usize,
    upsample_scale: usize,
    sine_amp: f32,
    noise_std: f32,
    voiced_threshold: f32,
    linear_w: &[f32; 9],
    linear_b: f32,
    sample_rate: f32,
    injected_noise: Option<&[f32]>,
    rng: &mut ChaCha8Rng,
) -> Vec<f32> {
    let t = upsampled_f0.len();
    if t == 0 {
        return Vec::new();
    }
    let dim = harmonic_num + 1;
    debug_assert_eq!(dim, 9);

    // Harmonic frequencies, as upstream's `f0 * [1..=9]`: a negative F0 (an
    // unvoiced frame of the predictor) is kept, and wraps in the phase.
    let mut f0_values = vec![0.0f32; t * dim];
    f0_values
        .par_chunks_mut(dim)
        .zip(upsampled_f0.par_iter())
        .for_each(|(row, &f0)| {
            let base = if f0.is_finite() { f0 } else { 0.0 };
            for (h, value) in row.iter_mut().enumerate() {
                *value = base * (h + 1) as f32;
            }
        });

    let sine_waves = sinegen_f02sine(
        &f0_values,
        t,
        dim,
        sample_rate,
        upsample_scale,
        injected_noise.is_none(),
        rng,
    );
    drop(f0_values);
    let noise_base = rng.clone();
    let mut out = vec![0.0f32; t];
    out.par_chunks_mut(HARMONIC_NOISE_BLOCK)
        .enumerate()
        .for_each(|(block, out_block)| {
            let mut noise_rng = noise_base.clone();
            noise_rng.set_stream(block as u64 + 1);
            noise_rng.set_word_pos(0);
            let start = block * HARMONIC_NOISE_BLOCK;
            for (offset, sample) in out_block.iter_mut().enumerate() {
                let ti = start + offset;
                let f0 = upsampled_f0[ti];
                let uv = if f0.is_finite() && f0 > voiced_threshold {
                    1.0f32
                } else {
                    0.0
                };
                let noise_amp = uv * noise_std + (1.0 - uv) * (sine_amp / 3.0);
                let mut acc = linear_b;
                for h in 0..dim {
                    let z: f32 = match injected_noise {
                        Some(noise) => noise[ti * dim + h],
                        None => StandardNormal.sample(&mut noise_rng),
                    };
                    let wave = sine_waves[ti * dim + h] * sine_amp * uv + noise_amp * z;
                    acc += linear_w[h] * wave;
                }
                *sample = acc.tanh();
            }
        });
    out
}

fn sinegen_f02sine(
    f0_values: &[f32], // [T, D]
    t: usize,
    dim: usize,
    sample_rate: f32,
    upsample_scale: usize,
    random_initial_phase: bool,
    rng: &mut ChaCha8Rng,
) -> Vec<f32> {
    if t == 0 || dim == 0 {
        return Vec::new();
    }
    let mut rad_values = vec![0.0f32; f0_values.len()];
    let inv_sr = 1.0f32 / sample_rate.max(1.0);
    rad_values
        .par_iter_mut()
        .zip(f0_values.par_iter())
        .for_each(|(rad, f0)| *rad = (f0 * inv_sr).rem_euclid(1.0));
    for h in 0..dim {
        let init = if h == 0 || !random_initial_phase {
            0.0
        } else {
            rng.random::<f32>()
        };
        rad_values[h] += init;
    }

    let down_t = (t / upsample_scale.max(1)).max(1);
    let rad_down = linear_resample_time_time_major(&rad_values, t, down_t, dim);
    drop(rad_values);
    // `torch.cumsum(rad_values, dim=1) * 2 * torch.pi`: Torch's CPU cumsum
    // accumulates F32 in f64 and stores each prefix as F32.
    let mut phase_down = vec![0.0f32; rad_down.len()];
    for h in 0..dim {
        let mut acc = 0.0f64;
        for ti in 0..down_t {
            let idx = ti * dim + h;
            acc += f64::from(rad_down[idx]);
            phase_down[idx] = (acc as f32) * (2.0 * PI);
        }
    }
    let scale = upsample_scale.max(1) as f32;
    for v in &mut phase_down {
        *v *= scale;
    }
    let mut phase = linear_resample_time_time_major(&phase_down, down_t, t, dim);
    phase
        .par_chunks_mut(HARMONIC_NOISE_BLOCK)
        .for_each(super::prosody::sin_in_place);
    phase
}

fn linear_resample_time_time_major(
    input: &[f32],
    in_t: usize,
    out_t: usize,
    channels: usize,
) -> Vec<f32> {
    if in_t == 0 || out_t == 0 || channels == 0 {
        return Vec::new();
    }
    if in_t == out_t {
        return input.to_vec();
    }
    let mut out = vec![0.0f32; out_t * channels];
    let scale = in_t as f32 / out_t as f32;
    let max_x = (in_t - 1) as f32;
    out.par_chunks_mut(channels)
        .enumerate()
        .for_each(|(ot, out_row)| {
            let mut x = (ot as f32 + 0.5) * scale - 0.5;
            if !x.is_finite() {
                x = 0.0;
            }
            x = x.clamp(0.0, max_x);
            let x0 = x.floor() as usize;
            let x1 = (x0 + 1).min(in_t - 1);
            let w1 = (x - x0 as f32).clamp(0.0, 1.0);
            let w0 = 1.0 - w1;
            let in0 = x0 * channels;
            let in1 = x1 * channels;
            for (c, value) in out_row.iter_mut().enumerate() {
                *value = input[in0 + c] * w0 + input[in1 + c] * w1;
            }
        });
    out
}

fn reflect_pad_1d_center(input: &[f32], pad: usize) -> Result<Vec<f32>> {
    if pad == 0 {
        return Ok(input.to_vec());
    }
    if input.len() <= 1 || pad >= input.len() {
        return Err(Error::InferenceError(format!(
            "Kokoro STFT reflect pad invalid for len={} pad={}",
            input.len(),
            pad
        )));
    }
    let mut out = Vec::with_capacity(input.len() + pad * 2);
    for i in 0..pad {
        out.push(input[pad - i]);
    }
    out.extend_from_slice(input);
    for i in 0..pad {
        out.push(input[input.len() - 2 - i]);
    }
    Ok(out)
}

fn hann_window_periodic(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// KOK-9: with tiling, a 45-word stream chunk (180 characters at the
    /// planning pace, 720 frames) holds a bounded im2col: one 16 MiB tile
    /// plus one stage buffer per live conv, against 487 MB untiled on an
    /// accelerator. Small chunks (under the bound) are priced untiled.
    #[test]
    fn decoder_im2col_price_is_bounded_by_tiling() {
        let frames = 720u64;
        let (cpu, accelerator) = kokoro_decoder_im2col_bytes(frames).unwrap();
        let untiled_widest = 128 * 11 * 120 * frames * 4;
        let stage_buffer = 128 * 120 * frames * 4;
        assert_eq!(untiled_widest, 486_604_800);
        assert!(accelerator <= KOKORO_IM2COL_TILE_BYTES + stage_buffer);
        assert!(accelerator < 64 << 20, "{accelerator}");
        assert!(
            cpu <= 3 * (KOKORO_IM2COL_TILE_BYTES + stage_buffer),
            "{cpu}"
        );
        let (small_cpu, small_accelerator) = kokoro_decoder_im2col_bytes(2).unwrap();
        assert_eq!(small_accelerator, 128 * 11 * 120 * 2 * 4);
        assert_eq!(small_cpu, 128 * (3 + 7 + 11) * 120 * 2 * 4);
    }

    #[test]
    fn kokoro_hann_window_periodic_smoke() {
        let w = hann_window_periodic(20);
        assert_eq!(w.len(), 20);
        assert!(w.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn kokoro_repeat_nearest_scales_len() {
        let x = vec![1.0f32, 2.0, 3.0];
        let y = repeat_nearest(&x, 4);
        assert_eq!(y.len(), 12);
        assert_eq!(y[0], 1.0);
        assert_eq!(y[4], 2.0);
        assert_eq!(y[8], 3.0);
    }

    #[test]
    fn kokoro_stft_roundtrip_smoke() {
        let stft = KokoroStft::new(20, 5);
        let mut x = Vec::with_capacity(600);
        for i in 0..600 {
            x.push((i as f32 * 0.01).sin() * 0.2);
        }
        let (mag, phase) = stft.transform(&x).expect("stft transform");
        let n_bins = 20 / 2 + 1;
        let frames = mag.len() / n_bins;
        let device = candle_core::Device::Cpu;
        let mut mag_ch = vec![0.0f32; n_bins * frames];
        let mut phase_ch = vec![0.0f32; n_bins * frames];
        for t in 0..frames {
            for k in 0..n_bins {
                mag_ch[k * frames + t] = mag[t * n_bins + k];
                phase_ch[k * frames + t] = phase[t * n_bins + k];
            }
        }
        let mag_t = Tensor::from_vec(mag_ch, (1, n_bins, frames), &device).expect("mag tensor");
        let phase_t =
            Tensor::from_vec(phase_ch, (1, n_bins, frames), &device).expect("phase tensor");
        let y = stft.inverse(&mag_t, &phase_t).expect("istft inverse");
        assert_eq!(y.len(), 1);
        assert!(!y[0].is_empty());
        assert!(y.iter().flatten().all(|v| v.is_finite()));
    }

    /// The device iSTFT is the host iSTFT's math (to f32 rounding: a direct
    /// overlap-add sum against an FFT), on random spectra wide enough to hit
    /// the clamp, and a row's audio is the same alone as in a batch.
    #[test]
    fn kokoro_device_istft_matches_the_host_inverse() {
        use crate::kernels::numeric_check::{max_abs_diff, xorshift_tensor};

        let stft = KokoroStft::new(20, 5);
        let device = candle_core::Device::Cpu;
        let (rows, frames) = (3, 57);
        let magnitude = xorshift_tensor(&[rows, 11, frames], 5, 3.0, &device)
            .unwrap()
            .exp()
            .unwrap();
        let phase = xorshift_tensor(&[rows, 11, frames], 9, 3.0, &device)
            .unwrap()
            .sin()
            .unwrap();
        let host = stft.inverse(&magnitude, &phase).unwrap();
        let on_device = stft.inverse_on_device(&magnitude, &phase).unwrap();
        assert_eq!(on_device.len(), rows);
        assert!(host.iter().flatten().any(|sample| sample.abs() == 1.0));
        for (row, (device_row, host_row)) in on_device.iter().zip(&host).enumerate() {
            let diff = max_abs_diff(device_row, host_row);
            assert!(diff <= 2e-5, "row {row}: |diff| {diff}");
            let alone = stft
                .inverse_on_device(
                    &magnitude.narrow(0, row, 1).unwrap(),
                    &phase.narrow(0, row, 1).unwrap(),
                )
                .unwrap();
            assert_eq!(&alone[0], device_row, "row {row} alone");
        }
    }

    #[test]
    fn kokoro_stft_inverse_executes_native_two_row_output() {
        let stft = KokoroStft::new(20, 5);
        let device = candle_core::Device::Cpu;
        let magnitude = Tensor::ones((2, 11, 4), DType::F32, &device).expect("magnitude");
        let phase = Tensor::zeros((2, 11, 4), DType::F32, &device).expect("phase");
        let rows = stft.inverse(&magnitude, &phase).expect("batched inverse");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].len(), rows[1].len());
        assert!(rows.iter().flatten().all(|value| value.is_finite()));
    }

    #[test]
    fn kokoro_linear_resample_time_major_preserves_constant() {
        let input = vec![1.25f32; 8 * 3];
        let down = linear_resample_time_time_major(&input, 8, 2, 3);
        let up = linear_resample_time_time_major(&down, 2, 8, 3);
        assert!(up.iter().all(|v| (*v - 1.25).abs() < 1e-5));
    }

    #[test]
    fn kokoro_reflection_pad_left1_add_cpu_matches_expression() {
        let device = candle_core::Device::Cpu;
        let a_values = (0..2 * 3 * 4).map(|v| v as f32 * 0.25).collect::<Vec<_>>();
        let b_values = (0..2 * 3 * 5)
            .map(|v| 10.0 + v as f32 * 0.5)
            .collect::<Vec<_>>();
        let a = Tensor::from_vec(a_values, (2, 3, 4), &device).expect("lhs");
        let b = Tensor::from_vec(b_values, (2, 3, 5), &device).expect("rhs");

        let reference = match_time_add(&reflection_pad_left1(&a).expect("pad"), &b)
            .expect("reference")
            .flatten_all()
            .expect("flatten reference")
            .to_vec1::<f32>()
            .expect("reference values");
        let fused = reflection_pad_left1_match_time_add(&a, &b)
            .expect("fused")
            .flatten_all()
            .expect("flatten fused")
            .to_vec1::<f32>()
            .expect("fused values");

        assert_eq!(fused, reference);
    }

    /// KOK-17: the sine phase is a cumulative sum accumulated in f64 and
    /// stored as F32 (Torch's CPU cumsum), so it does not drift over a long
    /// chunk; an F32 accumulator drifts by far more than the tolerance here.
    #[test]
    fn sine_phase_accumulates_in_f64_like_torch_cumsum() {
        let t = 200_000;
        let f0 = vec![2_962.963f32; t];
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let sines = sinegen_f02sine(&f0, t, 1, 24_000.0, 1, true, &mut rng);
        let rad = (2_962.963f32 * (1.0f32 / 24_000.0)).rem_euclid(1.0);
        let mut acc = 0.0f64;
        let mut worst = 0.0f32;
        for (index, sine) in sines.iter().enumerate() {
            acc += f64::from(rad);
            let expected = ((acc as f32) * (2.0 * PI)).sin();
            worst = worst.max((sine - expected).abs());
            assert!(worst.is_finite() && worst < 1e-3, "sample {index}: {worst}");
        }
    }

    /// Unvoiced frames with a negative predicted F0 keep it, as upstream
    /// does: the phase wraps (`(f0 / sr) % 1`), so harmonics of a later
    /// voiced segment start from the phase upstream gives them, not from
    /// the phase a zero F0 would leave.
    #[test]
    fn negative_f0_wraps_in_the_sine_phase_like_torch_modulo() {
        let scale = 4usize;
        let mut f0 = vec![-40.0f32; 8 * scale];
        f0.extend(vec![220.0f32; 8 * scale]);
        let clamped = f0.iter().map(|v| v.max(0.0)).collect::<Vec<_>>();
        let sines = |values: &[f32]| {
            let mut rng = ChaCha8Rng::seed_from_u64(3);
            sinegen_f02sine(values, values.len(), 1, 24_000.0, scale, true, &mut rng)
        };
        let (kept, zeroed) = (sines(&f0), sines(&clamped));
        let voiced = 8 * scale + scale..;
        let differs = kept[voiced.clone()]
            .iter()
            .zip(&zeroed[voiced])
            .any(|(a, b)| (a - b).abs() > 1e-3);
        assert!(differs, "a negative F0 must advance the phase");
        // The wrapped value is torch's `%`: -40/24000 % 1 = 1 - 40/24000.
        let rad = (-40.0f32 / 24_000.0).rem_euclid(1.0);
        assert!((rad - (1.0 - 40.0 / 24_000.0)).abs() < 1e-6);
    }

    /// The harmonic source draws each block's noise from its own stream:
    /// a long row is repeatable, and its blocks do not repeat each other.
    #[test]
    fn harmonic_noise_blocks_are_seeded_and_distinct() {
        let f0 = vec![0.0f32; 3 * HARMONIC_NOISE_BLOCK];
        let weights = [0.1f32; 9];
        let run = |seed| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            synth_harmonic_source_kokoro(
                &f0, 8, 300, 0.1, 0.003, 10.0, &weights, 0.0, 24_000.0, None, &mut rng,
            )
        };
        let (a, b) = (run(5), run(5));
        assert_eq!(a, b);
        assert_ne!(a, run(6));
        assert_ne!(
            a[..HARMONIC_NOISE_BLOCK],
            a[HARMONIC_NOISE_BLOCK..2 * HARMONIC_NOISE_BLOCK]
        );
    }

    /// The CUDA upsample form: the layer without padding, trimmed, equals
    /// the padded layer for one row and for a batch (checked here on the
    /// CPU, where both paths exist).
    #[test]
    fn unpadded_trimmed_upsample_matches_the_padded_layer() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};
        let device = candle_core::Device::Cpu;
        for (stride, time) in [(10usize, 23usize), (6, 40), (2, 1)] {
            let conv = ConvTranspose1d::new(
                xorshift_tensor(&[5, 4, 2 * stride], 77, 0.3, &device).unwrap(),
                Some(xorshift_tensor(&[4], 78, 0.3, &device).unwrap()),
                ConvTranspose1dConfig {
                    padding: stride / 2,
                    output_padding: 0,
                    stride,
                    dilation: 1,
                    groups: 1,
                },
            );
            for batch in [1usize, 2, 3] {
                let x = xorshift_tensor(&[batch, 5, time], 79, 1.0, &device).unwrap();
                let unpadded = unpadded_conv_transpose1d(&conv).expect("a padded layer");
                let trimmed = trimmed_unpadded_conv_transpose1d(&unpadded, stride / 2, &x).unwrap();
                let expected = conv.forward(&x).unwrap();
                assert_eq!(trimmed.dims(), expected.dims());
                let diff =
                    max_abs_diff(&host_f32(&trimmed).unwrap(), &host_f32(&expected).unwrap());
                assert!(diff < 1e-4, "stride {stride} batch {batch}: {diff}");
            }
        }
    }

    #[test]
    fn kokoro_seeded_harmonic_source_is_repeatable() {
        let f0 = vec![110.0f32; 32];
        let weights = [0.1f32; 9];
        let mut rng_a1 = ChaCha8Rng::seed_from_u64(12345);
        let mut rng_a2 = ChaCha8Rng::seed_from_u64(12345);
        let mut rng_b = ChaCha8Rng::seed_from_u64(54321);
        let a1 = synth_harmonic_source_kokoro(
            &f0,
            8,
            5,
            0.1,
            0.003,
            10.0,
            &weights,
            0.0,
            24_000.0,
            None,
            &mut rng_a1,
        );
        let a2 = synth_harmonic_source_kokoro(
            &f0,
            8,
            5,
            0.1,
            0.003,
            10.0,
            &weights,
            0.0,
            24_000.0,
            None,
            &mut rng_a2,
        );
        let b = synth_harmonic_source_kokoro(
            &f0, 8, 5, 0.1, 0.003, 10.0, &weights, 0.0, 24_000.0, None, &mut rng_b,
        );
        assert_eq!(a1.len(), f0.len());
        assert_eq!(a1, a2);
        assert_ne!(a1, b);
    }
}
