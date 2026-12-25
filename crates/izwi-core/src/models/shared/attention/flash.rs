//! Optional fused attention helpers.
//!
//! This module provides a single integration point for:
//! - CUDA FlashAttention2 via `candle-flash-attn` (when compiled with `flash-attn`)
//! - Metal fused SDPA via `candle_nn::ops::sdpa`
//!
//! Callers should treat these paths as opportunistic accelerations and always keep
//! a numerically equivalent fallback path.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};
use crate::models::shared::telemetry::{
    record_fused_attention_attempt, record_fused_attention_fallback,
    record_fused_attention_masked_attempt, record_fused_attention_masked_fallback,
    record_fused_attention_masked_success, record_fused_attention_success, report_kernel_fallback,
    AttentionFallbackReason,
};

/// Runtime policy for CUDA FlashAttention.
///
/// `Auto` retains the historical opportunistic behavior. `Force` is intended
/// for external CUDA certification and fails instead of silently using the
/// portable attention graph. The shipping default is capability-gated `Auto`;
/// `Off` remains the explicit rollback mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttentionMode {
    Off,
    Auto,
    Force,
}

impl FlashAttentionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Force => "force",
        }
    }

    const fn requested(self) -> bool {
        !matches!(self, Self::Off)
    }
}

const FLASH_ATTENTION_ENV: &str = "IZWI_USE_FLASH_ATTENTION";

/// `force`, `auto` or a boolean (true means `auto`); unset or empty means
/// `auto`, and anything else turns flash attention off.
fn parse_flash_attention_mode(value: Option<&str>) -> FlashAttentionMode {
    let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) else {
        return FlashAttentionMode::Auto;
    };
    if value.eq_ignore_ascii_case("force") {
        FlashAttentionMode::Force
    } else if value.eq_ignore_ascii_case("auto")
        || matches!(izwi_env::parse_bool(FLASH_ATTENTION_ENV, value), Ok(true))
    {
        FlashAttentionMode::Auto
    } else {
        FlashAttentionMode::Off
    }
}

pub fn flash_attention_mode() -> FlashAttentionMode {
    // Read once per process: this runs for every attention call, and an env
    // read takes the process environment lock and allocates.
    static MODE: crate::env::ReadOnce<FlashAttentionMode> = crate::env::ReadOnce::new(|| {
        parse_flash_attention_mode(crate::env::value(FLASH_ATTENTION_ENV).as_deref())
    });
    MODE.get()
}

/// Compatibility predicate for model diagnostics and existing call sites.
pub fn flash_attention_requested() -> bool {
    flash_attention_mode().requested()
}

/// Whether the build includes CUDA FlashAttention2 support.
pub const fn flash_attention_compiled() -> bool {
    cfg!(feature = "flash-attn")
}

/// Candle 0.10's CUDA FlashAttention wrapper accepts head dimensions up to 512.
pub const CUDA_FLASH_ATTENTION_MAX_HEAD_DIM: usize = 512;

/// FlashAttention kernels require the head dimension to be aligned for vectorized loads.
pub const CUDA_FLASH_ATTENTION_HEAD_DIM_MULTIPLE: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaFlashAttentionCapabilities {
    pub compiled: bool,
    pub max_head_dim: usize,
    pub head_dim_multiple: usize,
    pub supports_windowed: bool,
    pub supports_alibi: bool,
    pub supports_softcap: bool,
    pub supports_varlen: bool,
}

pub const fn cuda_flash_attention_capabilities() -> CudaFlashAttentionCapabilities {
    CudaFlashAttentionCapabilities {
        compiled: flash_attention_compiled(),
        max_head_dim: CUDA_FLASH_ATTENTION_MAX_HEAD_DIM,
        head_dim_multiple: CUDA_FLASH_ATTENTION_HEAD_DIM_MULTIPLE,
        supports_windowed: true,
        supports_alibi: true,
        supports_softcap: true,
        supports_varlen: true,
    }
}

pub const fn cuda_flash_attention_head_dim_supported(head_dim: usize) -> bool {
    head_dim > 0
        && head_dim <= CUDA_FLASH_ATTENTION_MAX_HEAD_DIM
        && head_dim.is_multiple_of(CUDA_FLASH_ATTENTION_HEAD_DIM_MULTIPLE)
}

pub const fn cuda_flash_attention_compute_capability_supported(
    compute_capability: Option<(u32, u32)>,
) -> bool {
    matches!(compute_capability, Some((major, _)) if major >= 8)
}

fn observed_cuda_compute_capability(device: &candle_core::Device) -> Option<(u32, u32)> {
    #[cfg(feature = "cuda")]
    if let candle_core::Device::Cuda(device) = device {
        return device
            .cuda_stream()
            .context()
            .compute_capability()
            .ok()
            .map(|(major, minor)| (major.max(0) as u32, minor.max(0) as u32));
    }
    let _ = device;
    None
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaFlashAttentionOptions<'a> {
    pub window_size_left: Option<usize>,
    pub window_size_right: Option<usize>,
    pub alibi_slopes: Option<&'a Tensor>,
    pub softcap: Option<f32>,
}

fn cuda_flash_attention_window(
    causal: bool,
    options: CudaFlashAttentionOptions<'_>,
) -> (Option<usize>, Option<usize>) {
    (
        options.window_size_left,
        options
            .window_size_right
            .or(if causal { Some(0) } else { None }),
    )
}

/// Runtime check used by models that wire Candle's `use_flash_attn` flag.
pub fn should_enable_flash_attention_v2(device: &candle_core::Device) -> bool {
    flash_attention_requested()
        && device.is_cuda()
        && flash_attention_compiled()
        && cuda_flash_attention_compute_capability_supported(observed_cuda_compute_capability(
            device,
        ))
}

fn forced_cuda_flash_attention_error(reason: AttentionFallbackReason) -> Error {
    Error::ConfigError(format!(
        "forced CUDA FlashAttention is unavailable: {}",
        reason.as_label()
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CudaFlashAttentionDecision {
    Try,
    Skip(AttentionFallbackReason),
}

fn should_try_cuda_flash_attention(
    requested: bool,
    compiled: bool,
    masked: bool,
    head_dim: usize,
    q_dtype: DType,
    k_dtype: DType,
    v_dtype: DType,
    compute_capability: Option<(u32, u32)>,
) -> CudaFlashAttentionDecision {
    if !requested {
        return CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashNotRequested);
    }
    if !compiled {
        return CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashNotCompiled);
    }
    if masked {
        return CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashMaskUnsupported);
    }
    if !dtype_supported_for_flash(q_dtype) {
        return CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashDTypeUnsupported);
    }
    if q_dtype != k_dtype || k_dtype != v_dtype {
        return CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashDTypeMismatch);
    }
    if !cuda_flash_attention_compute_capability_supported(compute_capability) {
        return CudaFlashAttentionDecision::Skip(
            AttentionFallbackReason::FlashComputeCapabilityUnsupported,
        );
    }
    if !cuda_flash_attention_head_dim_supported(head_dim) {
        return CudaFlashAttentionDecision::Skip(AttentionFallbackReason::UnsupportedBackend);
    }

    CudaFlashAttentionDecision::Try
}

/// Try a fused self-attention kernel and return `None` when unsupported.
///
/// Input/output layout: `[batch, heads, seq, head_dim]`.
pub fn try_fused_self_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    causal: bool,
) -> Result<Option<Tensor>> {
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    try_fused_self_attention_scaled(q, k, v, mask, head_dim, causal, scale)
}

/// Try fused self-attention without lowering F32 inputs to F16.
///
/// Candle's Metal SDPA implementation cannot safely execute every long F32
/// prefill shape. For those shapes this contract returns `None`, allowing a
/// model-specific correctness-preserving F32 fallback instead of silently
/// narrowing activations.
pub fn try_fused_self_attention_preserve_dtype(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    causal: bool,
) -> Result<Option<Tensor>> {
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    try_fused_self_attention_with_options_and_scale(
        q,
        k,
        v,
        mask,
        head_dim,
        causal,
        scale,
        CudaFlashAttentionOptions::default(),
        false,
    )
}

/// Try a fused self-attention kernel with an explicit attention score scale.
///
/// Input/output layout: `[batch, heads, seq, head_dim]`.
pub fn try_fused_self_attention_scaled(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    causal: bool,
    scale: f32,
) -> Result<Option<Tensor>> {
    try_fused_self_attention_with_options_and_scale(
        q,
        k,
        v,
        mask,
        head_dim,
        causal,
        scale,
        CudaFlashAttentionOptions::default(),
        true,
    )
}

/// Try a fused self-attention kernel with CUDA-specific Candle FlashAttention options.
///
/// Input/output layout: `[batch, heads, seq, head_dim]`. Extended options are only
/// consulted by the CUDA FlashAttention path; Metal SDPA and unfused fallbacks keep
/// the same behavior as `try_fused_self_attention`.
pub fn try_fused_self_attention_with_options(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    causal: bool,
    cuda_options: CudaFlashAttentionOptions<'_>,
) -> Result<Option<Tensor>> {
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    try_fused_self_attention_with_options_and_scale(
        q,
        k,
        v,
        mask,
        head_dim,
        causal,
        scale,
        cuda_options,
        true,
    )
}

fn try_fused_self_attention_with_options_and_scale(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    head_dim: usize,
    causal: bool,
    scale: f32,
    cuda_options: CudaFlashAttentionOptions<'_>,
    allow_metal_f32_prefill_f16_cast: bool,
) -> Result<Option<Tensor>> {
    let masked = mask.is_some();
    record_fused_attention_attempt();
    if masked {
        record_fused_attention_masked_attempt();
    }
    #[cfg(not(feature = "flash-attn"))]
    let _ = cuda_options;
    let mut fallback_reason = AttentionFallbackReason::UnsupportedBackend;

    if q.device().is_cuda() {
        let mode = flash_attention_mode();
        let cuda_decision = should_try_cuda_flash_attention(
            mode.requested(),
            flash_attention_compiled(),
            masked,
            head_dim,
            q.dtype(),
            k.dtype(),
            v.dtype(),
            observed_cuda_compute_capability(q.device()),
        );

        match cuda_decision {
            CudaFlashAttentionDecision::Try => {
                #[cfg(feature = "flash-attn")]
                {
                    record_flash_layout_copies();
                    let (q, k, v) = (token_major(q)?, token_major(k)?, token_major(v)?);
                    let flash_result =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            run_cuda_flash_attention(&q, &k, &v, scale, causal, cuda_options)
                        }));
                    match flash_result {
                        Ok(Ok(out)) => {
                            record_fused_attention_success();
                            if masked {
                                record_fused_attention_masked_success();
                            }
                            return Ok(Some(out.transpose(1, 2)?));
                        }
                        failure => {
                            report_kernel_fallback("cuda.flash_attention", &failure);
                            fallback_reason = AttentionFallbackReason::FlashRuntimeError;
                        }
                    }
                }
            }
            CudaFlashAttentionDecision::Skip(reason) => {
                fallback_reason = reason;
            }
        }

        if mode == FlashAttentionMode::Force {
            record_fused_attention_fallback(fallback_reason);
            if masked {
                record_fused_attention_masked_fallback();
            }
            return Err(forced_cuda_flash_attention_error(fallback_reason));
        }
    }

    if q.device().is_metal() {
        match should_try_metal_sdpa(q, k, v, mask, allow_metal_f32_prefill_f16_cast)? {
            MetalSdpaDecision::Try => {
                let q_seq = q.dim(2)?;
                let use_f16_cast = allow_metal_f32_prefill_f16_cast
                    && mask.is_none()
                    && should_use_metal_sdpa_f16_cast(q.dtype(), q_seq);
                let pad = metal_causal_sdpa_pad_rows(q_seq, causal, masked);
                let run = |q: &Tensor, k: &Tensor, v: &Tensor| {
                    if use_f16_cast {
                        run_metal_sdpa_with_f16_inputs(q, k, v, mask, causal, scale)
                    } else {
                        candle_nn::ops::sdpa(q, k, v, mask, causal, scale, 1.0)
                    }
                };
                let sdpa_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if pad == 0 {
                        return run(q, k, v);
                    }
                    run(
                        &q.pad_with_zeros(2, 0, pad)?,
                        &k.pad_with_zeros(2, 0, pad)?,
                        &v.pad_with_zeros(2, 0, pad)?,
                    )?
                    .narrow(2, 0, q_seq)
                }));
                match sdpa_result {
                    Ok(Ok(out)) => {
                        record_fused_attention_success();
                        if masked {
                            record_fused_attention_masked_success();
                        }
                        return Ok(Some(out));
                    }
                    failure => {
                        report_kernel_fallback("metal.sdpa", &failure);
                        fallback_reason = AttentionFallbackReason::MetalSdpaRuntimeError;
                    }
                }
            }
            MetalSdpaDecision::Skip(reason) => {
                fallback_reason = reason;
            }
        }
    }

    record_fused_attention_fallback(fallback_reason);
    if masked {
        record_fused_attention_masked_fallback();
    }
    Ok(None)
}

/// Head-major `x` `[batch, heads, tokens, d]` as FlashAttention takes it,
/// `[batch, tokens, heads, d]`. A view into wider token-major rows (one of q,
/// k and v in a packed projection) is read where it lies; any other layout
/// is copied.
#[cfg(any(test, feature = "flash-attn"))]
fn token_major(x: &Tensor) -> candle_core::Result<Tensor> {
    let x = x.transpose(1, 2)?;
    let (_, tokens, heads, d) = x.dims4()?;
    if let [batch_stride, token_stride, head_stride, 1] = *x.stride() {
        if head_stride >= d
            && token_stride >= heads * head_stride
            && batch_stride >= tokens * token_stride
        {
            return Ok(x);
        }
    }
    x.contiguous()
}

#[cfg(feature = "flash-attn")]
fn record_flash_layout_copies() {
    for _ in 0..3 {
        crate::models::shared::telemetry::record_layout_copy();
    }
}

/// Try CUDA FlashAttention varlen for packed independent attention spans.
///
/// Input/output layout: `[1, heads, total_seq, head_dim]`. The cumulative
/// sequence lengths are CUDA-side FlashAttention metadata and this helper is a
/// no-op on non-CUDA devices.
pub fn try_fused_varlen_self_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cu_seqlens: &[u32],
    max_seqlen: usize,
    head_dim: usize,
    causal: bool,
) -> Result<Option<Tensor>> {
    try_fused_varlen_self_attention_with_options(
        q,
        k,
        v,
        cu_seqlens,
        max_seqlen,
        head_dim,
        causal,
        CudaFlashAttentionOptions::default(),
    )
}

/// [`try_fused_varlen_self_attention`] with a sliding window: every span
/// attends within `options`' window, resolved as the dense helper resolves it
/// (a causal span's right window is 0). ALiBi and softcap are not supported
/// here and decline to the caller's fallback.
#[allow(clippy::too_many_arguments)]
pub fn try_fused_varlen_self_attention_with_options(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cu_seqlens: &[u32],
    max_seqlen: usize,
    head_dim: usize,
    causal: bool,
    options: CudaFlashAttentionOptions<'_>,
) -> Result<Option<Tensor>> {
    if !q.device().is_cuda() || options.alibi_slopes.is_some() || options.softcap.is_some() {
        return Ok(None);
    }

    record_fused_attention_attempt();
    let mode = flash_attention_mode();
    let mut fallback_reason = AttentionFallbackReason::UnsupportedBackend;
    if cu_seqlens.len() < 2 || max_seqlen == 0 {
        record_fused_attention_fallback(fallback_reason);
        if mode == FlashAttentionMode::Force {
            return Err(forced_cuda_flash_attention_error(fallback_reason));
        }
        return Ok(None);
    }

    let cuda_decision = should_try_cuda_flash_attention(
        mode.requested(),
        flash_attention_compiled(),
        false,
        head_dim,
        q.dtype(),
        k.dtype(),
        v.dtype(),
        observed_cuda_compute_capability(q.device()),
    );

    match cuda_decision {
        CudaFlashAttentionDecision::Try => {
            #[cfg(feature = "flash-attn")]
            {
                let device = q.device();
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let flash_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    record_flash_layout_copies();
                    let q = q.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                    let k = k.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                    let v = v.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                    let seqlens = Tensor::new(cu_seqlens, device)?;
                    let (window_left, window_right) = cuda_flash_attention_window(causal, options);
                    if (window_left, window_right) == (None, if causal { Some(0) } else { None }) {
                        candle_flash_attn::flash_attn_varlen(
                            &q, &k, &v, &seqlens, &seqlens, max_seqlen, max_seqlen, scale, causal,
                        )
                    } else {
                        candle_flash_attn::flash_attn_varlen_windowed(
                            &q,
                            &k,
                            &v,
                            &seqlens,
                            &seqlens,
                            max_seqlen,
                            max_seqlen,
                            scale,
                            window_left,
                            window_right,
                        )
                    }
                }));
                match flash_result {
                    Ok(Ok(out)) => {
                        record_fused_attention_success();
                        return Ok(Some(out.transpose(0, 1)?.unsqueeze(0)?));
                    }
                    failure => {
                        report_kernel_fallback("cuda.flash_attention", &failure);
                        fallback_reason = AttentionFallbackReason::FlashRuntimeError;
                    }
                }
            }
            #[cfg(not(feature = "flash-attn"))]
            let _ = (causal, options);
        }
        CudaFlashAttentionDecision::Skip(reason) => {
            fallback_reason = reason;
        }
    }

    record_fused_attention_fallback(fallback_reason);
    if mode == FlashAttentionMode::Force {
        return Err(forced_cuda_flash_attention_error(fallback_reason));
    }
    Ok(None)
}

#[cfg(feature = "flash-attn")]
fn run_cuda_flash_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
    options: CudaFlashAttentionOptions<'_>,
) -> candle_core::Result<Tensor> {
    let (window_size_left, window_size_right) = cuda_flash_attention_window(causal, options);
    let default_window = (None, if causal { Some(0) } else { None });
    let custom_window = (window_size_left, window_size_right) != default_window;

    match (options.alibi_slopes, options.softcap) {
        (_, Some(softcap)) => candle_flash_attn::flash_attn_alibi_windowed_softcap(
            q,
            k,
            v,
            options.alibi_slopes,
            scale,
            window_size_left,
            window_size_right,
            softcap,
        ),
        (Some(alibi_slopes), None) if custom_window => {
            candle_flash_attn::flash_attn_alibi_windowed(
                q,
                k,
                v,
                alibi_slopes,
                scale,
                window_size_left,
                window_size_right,
            )
        }
        (Some(alibi_slopes), None) => {
            candle_flash_attn::flash_attn_alibi(q, k, v, alibi_slopes, scale, causal)
        }
        (None, None) if custom_window => candle_flash_attn::flash_attn_windowed(
            q,
            k,
            v,
            scale,
            window_size_left,
            window_size_right,
        ),
        (None, None) => candle_flash_attn::flash_attn(q, k, v, scale, causal),
    }
}

/// Conservative preflight for Metal SDPA.
///
/// This gate mirrors Candle's shape support checks, while keeping F32 full-SDPA
/// behind a guarded cast route to avoid known threadgroup-memory failures.
enum MetalSdpaDecision {
    Try,
    Skip(AttentionFallbackReason),
}

fn should_try_metal_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    allow_f32_prefill_f16_cast: bool,
) -> Result<MetalSdpaDecision> {
    if let Some(mask) = mask {
        return should_try_metal_sdpa_masked(q, k, v, mask);
    }

    let q_heads = q.dim(1)?;
    let kv_heads = k.dim(1)?;
    let v_heads = v.dim(1)?;
    let q_seq = q.dim(2)?;
    let k_seq = k.dim(2)?;
    let q_head = q.dim(3)?;
    let k_head = k.dim(3)?;

    if q.dtype() != k.dtype() || k.dtype() != v.dtype() {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::UnsupportedBackend,
        ));
    }
    let dtype_supported = matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32);
    if !dtype_supported {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::UnsupportedBackend,
        ));
    }

    if !metal_sdpa_shape_supported(q_heads, kv_heads, v_heads, q_seq, k_seq, q_head, k_head) {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::UnsupportedBackend,
        ));
    }

    // F32 + full-SDPA prefill has triggered oversized threadgroup plans on some
    // Apple GPUs. We only enable this shape when the guarded F16-cast route is on.
    if q_seq > 8
        && q.dtype() == DType::F32
        && !(allow_f32_prefill_f16_cast && metal_sdpa_f32_prefill_cast_enabled())
    {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::UnsupportedBackend,
        ));
    }

    Ok(MetalSdpaDecision::Try)
}

fn should_try_metal_sdpa_masked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &Tensor,
) -> Result<MetalSdpaDecision> {
    if !metal_sdpa_masked_enabled() {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::MetalSdpaMaskPolicyDisabled,
        ));
    }

    let q_batch = q.dim(0)?;
    let q_heads = q.dim(1)?;
    let kv_heads = k.dim(1)?;
    let v_heads = v.dim(1)?;
    let q_seq = q.dim(2)?;
    let k_seq = k.dim(2)?;
    let q_head = q.dim(3)?;
    let k_head = k.dim(3)?;

    if q.dtype() != k.dtype() || k.dtype() != v.dtype() {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::MetalSdpaMaskDTypeUnsupported,
        ));
    }
    let dtype_supported = matches!(q.dtype(), DType::F16 | DType::BF16);
    if !dtype_supported {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::MetalSdpaMaskDTypeUnsupported,
        ));
    }
    if !metal_sdpa_shape_supported(q_heads, kv_heads, v_heads, q_seq, k_seq, q_head, k_head) {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::MetalSdpaMaskShapeUnsupported,
        ));
    }
    if !metal_sdpa_mask_shape_supported(mask, q_batch, q_heads, q_seq, k_seq)? {
        return Ok(MetalSdpaDecision::Skip(
            AttentionFallbackReason::MetalSdpaMaskShapeUnsupported,
        ));
    }

    Ok(MetalSdpaDecision::Try)
}

fn metal_sdpa_shape_supported(
    q_heads: usize,
    kv_heads: usize,
    v_heads: usize,
    q_seq: usize,
    k_seq: usize,
    q_head: usize,
    k_head: usize,
) -> bool {
    if kv_heads == 0 {
        return false;
    }
    if q_head != k_head {
        return false;
    }
    if v_heads != kv_heads {
        return false;
    }
    if !q_heads.is_multiple_of(kv_heads) {
        return false;
    }
    if q_seq > k_seq {
        return false;
    }

    let supported_head_dim = matches!(q_head, 32 | 64 | 72 | 80 | 96 | 128 | 256);
    if !supported_head_dim {
        return false;
    }

    true
}

fn metal_sdpa_mask_shape_supported(
    mask: &Tensor,
    q_batch: usize,
    q_heads: usize,
    q_seq: usize,
    k_seq: usize,
) -> Result<bool> {
    if mask.rank() != 4 {
        return Ok(false);
    }
    let (mask_batch, mask_heads, mask_q, mask_k) = mask.dims4()?;
    if mask_q != q_seq || mask_k != k_seq {
        return Ok(false);
    }
    if !(mask_batch == 1 || mask_batch == q_batch) {
        return Ok(false);
    }
    if !(mask_heads == 1 || mask_heads == q_heads) {
        return Ok(false);
    }
    Ok(true)
}

fn run_metal_sdpa_with_f16_inputs(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    scale: f32,
) -> candle_core::Result<Tensor> {
    let q_f16 = q.to_dtype(DType::F16)?;
    let k_f16 = k.to_dtype(DType::F16)?;
    let v_f16 = v.to_dtype(DType::F16)?;
    let out = candle_nn::ops::sdpa(&q_f16, &k_f16, &v_f16, mask, causal, scale, 1.0)?;
    out.to_dtype(q.dtype())
}

/// Query rows of one Candle Metal steel-attention block (`BQ`) for every head
/// dim `metal_sdpa_shape_supported` routes to SDPA.
const METAL_SDPA_QUERY_BLOCK: usize = 32;

/// Zero rows to append to Q, K and V before a causal Metal SDPA call.
///
/// Candle 0.11's steel attention kernel does not clamp the causal `kb_lim` to
/// `NK` (MLX does: `kb_lim = min(NK, kb_lim)`), so the last partial query block
/// can read K/V blocks past `kL`; `0 * NaN` there turns real rows into NaN.
/// Padding Q and K/V by the same count keeps `qL_off = kL - qL` and makes every
/// block's last query row `<= kL'`, so `kb_lim <= NK`. The padded keys sit
/// above the diagonal of every real row, so the narrowed output is exact for
/// any `q_seq <= k_seq`. `q_seq == 1` takes the vector kernel, which is safe.
/// Drop this once the pinned Candle clamps `kb_lim`.
fn metal_causal_sdpa_pad_rows(q_seq: usize, causal: bool, masked: bool) -> usize {
    if !causal || masked || q_seq <= 1 {
        return 0;
    }
    (METAL_SDPA_QUERY_BLOCK - q_seq % METAL_SDPA_QUERY_BLOCK) % METAL_SDPA_QUERY_BLOCK
}

fn should_use_metal_sdpa_f16_cast(dtype: DType, q_seq: usize) -> bool {
    q_seq > 8 && dtype == DType::F32 && metal_sdpa_f32_prefill_cast_enabled()
}

fn metal_sdpa_f32_prefill_cast_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_METAL_SDPA_F32_PREFILL_F16", true));
    ENABLED.get()
}

fn metal_sdpa_masked_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_METAL_SDPA_MASKED", false));
    ENABLED.get()
}

#[inline]
fn dtype_supported_for_flash(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16)
}

#[cfg(test)]
mod tests {
    use super::{
        cuda_flash_attention_capabilities, cuda_flash_attention_compute_capability_supported,
        cuda_flash_attention_head_dim_supported, cuda_flash_attention_window,
        metal_sdpa_mask_shape_supported, metal_sdpa_shape_supported, parse_flash_attention_mode,
        should_try_cuda_flash_attention, should_try_metal_sdpa, should_use_metal_sdpa_f16_cast,
        token_major, CudaFlashAttentionDecision, CudaFlashAttentionOptions, FlashAttentionMode,
        MetalSdpaDecision, CUDA_FLASH_ATTENTION_HEAD_DIM_MULTIPLE,
        CUDA_FLASH_ATTENTION_MAX_HEAD_DIM,
    };
    use crate::models::shared::telemetry::AttentionFallbackReason;
    use candle_core::DType;
    use candle_core::{Device, Tensor};

    #[test]
    fn a_packed_projection_is_attended_in_place_and_other_layouts_are_copied() {
        let (batch, tokens, heads, d) = (2usize, 3usize, 4usize, 5usize);
        let packed = Tensor::arange(0f32, 360.0, &Device::Cpu)
            .and_then(|x| x.reshape((batch, tokens, 3, heads, d)))
            .unwrap();
        let part = packed.narrow(2, 1, 1).unwrap().squeeze(2).unwrap();
        let view = token_major(&part.transpose(1, 2).unwrap()).unwrap();
        assert_eq!(view.dims(), [batch, tokens, heads, d]);
        assert_eq!(view.stride(), [180, 60, 5, 1]);
        // Contiguous head-major rows are laid out anew.
        let head_major = part.transpose(1, 2).unwrap().contiguous().unwrap();
        let copy = token_major(&head_major).unwrap();
        assert!(copy.is_contiguous());
        let values = |x: &Tensor| x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(values(&copy), values(&view));
    }

    #[test]
    fn flash_attention_mode_defaults_to_auto_with_explicit_rollback() {
        assert_eq!(parse_flash_attention_mode(None), FlashAttentionMode::Auto);
        assert_eq!(
            parse_flash_attention_mode(Some(" ")),
            FlashAttentionMode::Auto
        );
        for value in ["off", "0", "false", "no", "OFF", "invalid"] {
            assert_eq!(
                parse_flash_attention_mode(Some(value)),
                FlashAttentionMode::Off
            );
        }
        for value in ["auto", "1", "true", "yes", "on", " AUTO ", "On"] {
            assert_eq!(
                parse_flash_attention_mode(Some(value)),
                FlashAttentionMode::Auto
            );
        }
        assert_eq!(
            parse_flash_attention_mode(Some(" force ")),
            FlashAttentionMode::Force
        );
    }

    #[test]
    fn metal_sdpa_shape_gate_accepts_supported_shapes() {
        assert!(metal_sdpa_shape_supported(32, 8, 8, 1, 128, 128, 128));
        assert!(metal_sdpa_shape_supported(32, 8, 8, 23, 23, 128, 128));
    }

    #[test]
    fn metal_sdpa_shape_gate_rejects_invalid_shapes() {
        assert!(!metal_sdpa_shape_supported(32, 8, 8, 24, 23, 128, 128));
        assert!(!metal_sdpa_shape_supported(30, 8, 8, 8, 8, 128, 128));
        assert!(!metal_sdpa_shape_supported(32, 8, 7, 8, 8, 128, 128));
        assert!(!metal_sdpa_shape_supported(32, 8, 8, 8, 8, 120, 120));
    }

    #[test]
    fn metal_sdpa_f16_cast_policy_only_applies_to_f32_prefill() {
        let _guard = crate::env_test_lock().lock().expect("env lock");

        std::env::remove_var("IZWI_METAL_SDPA_F32_PREFILL_F16");
        assert!(should_use_metal_sdpa_f16_cast(DType::F32, 23));
        assert!(!should_use_metal_sdpa_f16_cast(DType::F16, 23));
        assert!(!should_use_metal_sdpa_f16_cast(DType::F32, 8));

        std::env::set_var("IZWI_METAL_SDPA_F32_PREFILL_F16", "0");
        assert!(!should_use_metal_sdpa_f16_cast(DType::F32, 23));

        std::env::remove_var("IZWI_METAL_SDPA_F32_PREFILL_F16");
    }

    #[test]
    fn preserve_dtype_policy_rejects_long_f32_metal_sdpa_shape() {
        let _guard = crate::env_test_lock().lock().expect("env lock");
        std::env::remove_var("IZWI_METAL_SDPA_F32_PREFILL_F16");

        let q = Tensor::zeros((1, 4, 9, 256), DType::F32, &Device::Cpu).unwrap();
        let k = Tensor::zeros((1, 1, 9, 256), DType::F32, &Device::Cpu).unwrap();
        let v = Tensor::zeros((1, 1, 9, 256), DType::F32, &Device::Cpu).unwrap();

        assert!(matches!(
            should_try_metal_sdpa(&q, &k, &v, None, false).unwrap(),
            MetalSdpaDecision::Skip(AttentionFallbackReason::UnsupportedBackend)
        ));
        assert!(matches!(
            should_try_metal_sdpa(&q, &k, &v, None, true).unwrap(),
            MetalSdpaDecision::Try
        ));
    }

    /// The Qwen3-ASR audio tower's attention windows (head_dim 64: 896/14
    /// and 1024/16) take FlashAttention-2 on an H100 once the GGUF tower runs
    /// in BF16 on CUDA, and fell back to the eager per-window loop in F32.
    #[test]
    fn qwen3_asr_audio_windows_take_flash_attention_only_below_f32() {
        let decide = |dtype| {
            should_try_cuda_flash_attention(
                true,
                true,
                false,
                64,
                dtype,
                dtype,
                dtype,
                Some((9, 0)),
            )
        };
        assert_eq!(decide(DType::BF16), CudaFlashAttentionDecision::Try);
        assert_eq!(
            decide(DType::F32),
            CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashDTypeUnsupported)
        );
    }

    #[test]
    fn cuda_flash_attention_policy_has_explicit_fallback_reasons() {
        assert_eq!(
            should_try_cuda_flash_attention(
                false,
                true,
                false,
                128,
                DType::F16,
                DType::F16,
                DType::F16,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashNotRequested)
        );
        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                false,
                false,
                128,
                DType::F16,
                DType::F16,
                DType::F16,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashNotCompiled)
        );
        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                true,
                true,
                128,
                DType::F16,
                DType::F16,
                DType::F16,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashMaskUnsupported)
        );
        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                true,
                false,
                128,
                DType::F32,
                DType::F32,
                DType::F32,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashDTypeUnsupported)
        );
        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                true,
                false,
                128,
                DType::F16,
                DType::BF16,
                DType::F16,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Skip(AttentionFallbackReason::FlashDTypeMismatch)
        );
        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                true,
                false,
                128,
                DType::F16,
                DType::F16,
                DType::F16,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Try
        );
    }

    #[test]
    fn cuda_flash_attention_shape_policy_matches_candle_limit() {
        let capabilities = cuda_flash_attention_capabilities();
        assert_eq!(capabilities.max_head_dim, CUDA_FLASH_ATTENTION_MAX_HEAD_DIM);
        assert_eq!(
            capabilities.head_dim_multiple,
            CUDA_FLASH_ATTENTION_HEAD_DIM_MULTIPLE
        );
        assert!(capabilities.supports_windowed);
        assert!(capabilities.supports_alibi);
        assert!(capabilities.supports_softcap);
        assert!(capabilities.supports_varlen);

        assert!(cuda_flash_attention_head_dim_supported(128));
        assert!(cuda_flash_attention_head_dim_supported(
            CUDA_FLASH_ATTENTION_MAX_HEAD_DIM
        ));
        assert!(!cuda_flash_attention_head_dim_supported(0));
        assert!(!cuda_flash_attention_head_dim_supported(
            CUDA_FLASH_ATTENTION_MAX_HEAD_DIM + CUDA_FLASH_ATTENTION_HEAD_DIM_MULTIPLE
        ));
        assert!(!cuda_flash_attention_head_dim_supported(127));

        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                true,
                false,
                CUDA_FLASH_ATTENTION_MAX_HEAD_DIM,
                DType::BF16,
                DType::BF16,
                DType::BF16,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Try
        );
        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                true,
                false,
                CUDA_FLASH_ATTENTION_MAX_HEAD_DIM + CUDA_FLASH_ATTENTION_HEAD_DIM_MULTIPLE,
                DType::F16,
                DType::F16,
                DType::F16,
                Some((8, 0))
            ),
            CudaFlashAttentionDecision::Skip(AttentionFallbackReason::UnsupportedBackend)
        );
    }

    #[test]
    fn cuda_flash_attention_requires_observed_sm80_or_newer() {
        assert!(!cuda_flash_attention_compute_capability_supported(None));
        assert!(!cuda_flash_attention_compute_capability_supported(Some((
            7, 5
        ))));
        assert!(cuda_flash_attention_compute_capability_supported(Some((
            8, 0
        ))));
        assert!(cuda_flash_attention_compute_capability_supported(Some((
            9, 0
        ))));

        assert_eq!(
            should_try_cuda_flash_attention(
                true,
                true,
                false,
                128,
                DType::F16,
                DType::F16,
                DType::F16,
                None,
            ),
            CudaFlashAttentionDecision::Skip(
                AttentionFallbackReason::FlashComputeCapabilityUnsupported
            )
        );
    }

    #[test]
    fn cuda_flash_attention_options_resolve_causal_window() {
        assert_eq!(
            cuda_flash_attention_window(true, CudaFlashAttentionOptions::default()),
            (None, Some(0))
        );
        assert_eq!(
            cuda_flash_attention_window(false, CudaFlashAttentionOptions::default()),
            (None, None)
        );
        assert_eq!(
            cuda_flash_attention_window(
                true,
                CudaFlashAttentionOptions {
                    window_size_left: Some(512),
                    ..CudaFlashAttentionOptions::default()
                }
            ),
            (Some(512), Some(0))
        );
        assert_eq!(
            cuda_flash_attention_window(
                true,
                CudaFlashAttentionOptions {
                    window_size_left: Some(128),
                    window_size_right: Some(16),
                    ..CudaFlashAttentionOptions::default()
                }
            ),
            (Some(128), Some(16))
        );
    }

    #[test]
    fn metal_sdpa_mask_shape_gate_accepts_supported_broadcast_masks() {
        let device = Device::Cpu;
        let mask = Tensor::zeros((1, 1, 32, 32), DType::F32, &device).expect("mask");
        assert!(metal_sdpa_mask_shape_supported(&mask, 1, 8, 32, 32).expect("shape check"));

        let per_head = Tensor::zeros((1, 8, 32, 64), DType::F32, &device).expect("mask");
        assert!(metal_sdpa_mask_shape_supported(&per_head, 1, 8, 32, 64).expect("shape check"));
    }

    #[test]
    fn metal_sdpa_mask_shape_gate_rejects_invalid_masks() {
        let device = Device::Cpu;
        let bad_rank = Tensor::zeros((32, 32), DType::F32, &device).expect("mask");
        assert!(!metal_sdpa_mask_shape_supported(&bad_rank, 1, 8, 32, 32).expect("shape check"));

        let bad_dims = Tensor::zeros((2, 8, 32, 32), DType::F32, &device).expect("mask");
        assert!(!metal_sdpa_mask_shape_supported(&bad_dims, 1, 8, 32, 32).expect("shape check"));
    }

    #[test]
    fn metal_causal_sdpa_pad_covers_whole_query_blocks() {
        use super::metal_causal_sdpa_pad_rows;

        assert_eq!(metal_causal_sdpa_pad_rows(77, true, false), 19);
        assert_eq!(metal_causal_sdpa_pad_rows(65, true, false), 31);
        assert_eq!(metal_causal_sdpa_pad_rows(96, true, false), 0);
        // The vector kernel (one query row), non-causal calls and explicit
        // masks never take the over-reading causal block limit.
        assert_eq!(metal_causal_sdpa_pad_rows(1, true, false), 0);
        assert_eq!(metal_causal_sdpa_pad_rows(77, false, false), 0);
        assert_eq!(metal_causal_sdpa_pad_rows(77, true, true), 0);
    }

    /// F32 causal attention on the host; `q` is `[heads, q_len, d]`, `k`/`v`
    /// are `[kv_heads, k_len, d]`, and query `i` sits at key `i + k_len - q_len`.
    #[cfg(feature = "metal")]
    fn causal_attention_reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        (heads, kv_heads, q_len, k_len, d): (usize, usize, usize, usize, usize),
    ) -> Vec<f32> {
        let scale = 1.0 / (d as f32).sqrt();
        let offset = k_len - q_len;
        let mut out = vec![0f32; heads * q_len * d];
        for h in 0..heads {
            let kv = h / (heads / kv_heads);
            for i in 0..q_len {
                let q_row = &q[(h * q_len + i) * d..][..d];
                let visible = i + offset + 1;
                let scores: Vec<f32> = (0..visible)
                    .map(|j| {
                        let k_row = &k[(kv * k_len + j) * d..][..d];
                        scale * q_row.iter().zip(k_row).map(|(a, b)| a * b).sum::<f32>()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f32 = weights.iter().sum();
                let out_row = &mut out[(h * q_len + i) * d..][..d];
                for (j, w) in weights.iter().enumerate() {
                    let v_row = &v[(kv * k_len + j) * d..][..d];
                    for (o, x) in out_row.iter_mut().zip(v_row) {
                        *o += w / total * x;
                    }
                }
            }
        }
        out
    }

    /// Candle 0.11's causal steel attention reads one K/V block past `kL` for
    /// the last partial query block (`L % 32` in 1..=16 at head dim 128). K/V
    /// here are views of buffers that are NaN past `kL`, so any over-read shows
    /// up as NaN rows; head dim 64 (32-row K blocks) is the control.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_causal_sdpa_never_reads_past_kv_len() {
        use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_values};

        // The Metal lease first, then the env lock, as every Metal test that
        // takes both does: the other order deadlocks against them. The env
        // lock keeps the F32 leg on the default F16-cast route.
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_causal_sdpa_never_reads_past_kv_len")
        else {
            return;
        };
        let _guard = crate::env_test_lock().lock().expect("env lock");
        const HEADS: usize = 16;
        const KV_HEADS: usize = 8;
        const POISON_ROWS: usize = 64;

        // (dtype, head_dim, q_len, k_len)
        let mut cases = Vec::new();
        for len in [65, 70, 77, 80, 97, 112, 64, 81, 96] {
            cases.push((DType::F16, 128, len, len));
        }
        cases.extend([(DType::F16, 128, 45, 77), (DType::F16, 128, 13, 77)]);
        for len in [65, 77, 80] {
            cases.push((DType::F16, 64, len, len));
        }
        // F32 prefill casts to F16 inside the fused call; cover pad + cast.
        cases.push((DType::F32, 128, 77, 77));

        let mut failures = Vec::new();
        for (case, &(dtype, d, q_len, k_len)) in cases.iter().enumerate() {
            let seed = case as u64 * 3;
            let to_f16 = |values: Vec<f32>, shape: (usize, usize, usize, usize)| {
                Tensor::from_vec(values, shape, &Device::Cpu)
                    .and_then(|t| t.to_dtype(DType::F16))
                    .expect("host tensor")
            };
            let q = to_f16(
                xorshift_values(HEADS * q_len * d, seed, 1.0),
                (1, HEADS, q_len, d),
            );
            let poisoned = |seed| {
                let rows = k_len + POISON_ROWS;
                let mut values = xorshift_values(KV_HEADS * rows * d, seed, 1.0);
                for (index, value) in values.iter_mut().enumerate() {
                    if (index / d) % rows >= k_len {
                        *value = f32::NAN;
                    }
                }
                to_f16(values, (1, KV_HEADS, rows, d))
            };
            let k_full = poisoned(seed + 1);
            let v_full = poisoned(seed + 2);

            let clean = |t: &Tensor| {
                host_f32(&t.narrow(2, 0, k_len).unwrap().contiguous().unwrap()).unwrap()
            };
            let want = causal_attention_reference(
                &host_f32(&q).unwrap(),
                &clean(&k_full),
                &clean(&v_full),
                (HEADS, KV_HEADS, q_len, k_len, d),
            );

            let on_device = |t: &Tensor| t.to_dtype(dtype).unwrap().to_device(&device).unwrap();
            let q_dev = on_device(&q);
            let k_dev = on_device(&k_full).narrow(2, 0, k_len).unwrap();
            let v_dev = on_device(&v_full).narrow(2, 0, k_len).unwrap();
            let out = super::try_fused_self_attention(&q_dev, &k_dev, &v_dev, None, d, true)
                .expect("fused attention")
                .expect("Metal SDPA must engage for this shape");
            let got = host_f32(&out).unwrap();
            let non_finite = got.iter().filter(|value| !value.is_finite()).count();
            let err = max_abs_diff(&got, &want);
            eprintln!(
                "{dtype:?} d={d} qL={q_len} kL={k_len}: non-finite={non_finite} max|d|={err:e}"
            );
            if non_finite > 0 || err >= 2e-3 {
                failures.push(format!(
                    "{dtype:?} d={d} qL={q_len} kL={k_len}: {non_finite} non-finite, \
                     max|d|={err:e}"
                ));
            }
        }
        assert!(failures.is_empty(), "causal Metal SDPA: {failures:#?}");
    }
}
