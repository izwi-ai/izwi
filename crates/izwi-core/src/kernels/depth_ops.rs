//! Metal and CUDA kernels for a small per-frame depth decoder (Maya 2's):
//! each replaces a chain of generic launches that cost more in dispatch
//! than in arithmetic on short sequences.
//!
//! - [`split_heads`]: q, k and v `[B, H, T, d]` out of a packed projection
//!   `[B, T, 3, H, d]` in one launch (three strided copies before).
//! - [`causal_attention`]: causal self-attention over `T <= 64` positions
//!   of `d <= 64` wide heads, one threadgroup per query.
//! - [`topk_gumbel_argmax`]: temperature, top-k keeping ties and Gumbel-max
//!   of a logits row in one launch (two sorts and five element-wise
//!   launches before). The k-th largest is selected bit by bit over an
//!   order-preserving integer key, 32 counting passes over the row.
//!
//! Every output depends on its own row alone. Each function returns `None`
//! for a shape or dtype it has no form of, and the caller keeps its chain.
use candle_core::{Result, Tensor};

/// q, k and v `[B, H, T, d]` of `packed` `[B, T, 3, H, d]` (F32 or F16,
/// and BF16 on CUDA).
pub fn split_heads(packed: &Tensor) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    #[cfg(feature = "cuda")]
    if packed.device().is_cuda() {
        return cuda_impl::split_heads(packed);
    }
    #[cfg(feature = "metal")]
    if packed.device().is_metal() {
        return metal_impl::split_heads(packed);
    }
    let _ = packed;
    Ok(None)
}

/// Causal self-attention of `q`, `k`, `v` `[B, H, T, d]` (F32 or F16) with
/// scores scaled by `scale`: query `t` sees keys `0..=t`.
pub fn causal_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if q.device().is_cuda() {
        return cuda_impl::causal_attention(q, k, v, scale);
    }
    #[cfg(feature = "metal")]
    if q.device().is_metal() {
        return metal_impl::causal_attention(q, k, v, scale);
    }
    let _ = (q, k, v, scale);
    Ok(None)
}

/// Per row of `logits` `[rows, n]` (F32, `n <= 2048`): the index of the
/// largest `logit * inv_temperature + gumbel` among the elements at or
/// above the row's `top_k`-th largest scaled logit. `[rows]` U32.
pub fn topk_gumbel_argmax(
    logits: &Tensor,
    gumbel: &Tensor,
    inv_temperature: f32,
    top_k: usize,
) -> Result<Option<Tensor>> {
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        return cuda_impl::topk_gumbel_argmax(logits, gumbel, inv_temperature, top_k);
    }
    #[cfg(feature = "metal")]
    if logits.device().is_metal() {
        return metal_impl::topk_gumbel_argmax(logits, gumbel, inv_temperature, top_k);
    }
    let _ = (logits, gumbel, inv_temperature, top_k);
    Ok(None)
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Result, Shape, Storage, Tensor};
    use half::{bf16, f16};

    const MODULE: &str = "izwi_depth_ops";

    fn tag(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("f32"),
            DType::F16 => Some("f16"),
            DType::BF16 => Some("bf16"),
            _ => None,
        }
    }

    pub(super) fn split_heads(packed: &Tensor) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let dims = packed.dims().to_vec();
        let (Some(name), true) = (tag(packed.dtype()), dims.len() == 5 && dims[2] == 3) else {
            return Ok(None);
        };
        let (batch, tokens, heads, d) = (dims[0], dims[1], dims[3], dims[4]);
        let total = batch * heads * tokens * d;
        if total == 0 {
            return Ok(None);
        }
        let packed = packed.contiguous()?;
        let device = packed.device().as_cuda_device()?;
        let function = device.get_or_load_custom_func(
            &format!("izwi_depth_split_{name}"),
            MODULE,
            super::super::cuda::cuda_ptx_depth_ops(),
        )?;
        let (storage, layout) = packed.storage_and_layout();
        let Storage::Cuda(cuda) = &*storage else {
            candle_core::bail!("the CUDA head split needs a CUDA tensor")
        };
        let start = layout.start_offset();
        let config = LaunchConfig {
            grid_dim: (total.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let shape = Shape::from((batch, heads, tokens, d));
        macro_rules! go {
            ($t:ty) => {{
                let x = cuda.as_cuda_slice::<$t>()?.slice(start..start + 3 * total);
                // SAFETY: the kernel writes every element of each output.
                let (q, k, v) = unsafe {
                    (
                        device.alloc::<$t>(total)?,
                        device.alloc::<$t>(total)?,
                        device.alloc::<$t>(total)?,
                    )
                };
                let mut builder = function.builder();
                builder.arg(&x);
                builder.arg(&q);
                builder.arg(&k);
                builder.arg(&v);
                candle_core::builder_arg!(
                    builder,
                    tokens as i32,
                    heads as i32,
                    d as i32,
                    total as i64
                );
                // SAFETY: argument order and types match the kernel.
                unsafe { builder.launch(config) }.w()?;
                let wrap = |slice| {
                    Tensor::from_storage(
                        Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, device.clone())),
                        shape.clone(),
                        BackpropOp::none(),
                        false,
                    )
                };
                (wrap(q), wrap(k), wrap(v))
            }};
        }
        Ok(Some(match packed.dtype() {
            DType::F32 => go!(f32),
            DType::F16 => go!(f16),
            _ => go!(bf16),
        }))
    }

    pub(super) fn causal_attention(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Result<Option<Tensor>> {
        let dtype = q.dtype();
        let Some(name) = tag(dtype) else {
            return Ok(None);
        };
        if q.rank() != 4
            || k.dims() != q.dims()
            || v.dims() != q.dims()
            || k.dtype() != dtype
            || v.dtype() != dtype
        {
            return Ok(None);
        }
        let (batch, heads, tokens, d) = q.dims4()?;
        if tokens == 0 || tokens > 64 || d == 0 || d > 64 || batch * heads == 0 {
            return Ok(None);
        }
        if batch * heads > 65_535 {
            return Ok(None);
        }
        let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
        let device = q.device().as_cuda_device()?;
        let function = device.get_or_load_custom_func(
            &format!("izwi_depth_causal_{name}"),
            MODULE,
            super::super::cuda::cuda_ptx_depth_ops(),
        )?;
        let total = batch * heads * tokens * d;
        let storages = [&q, &k, &v].map(|t| t.storage_and_layout());
        let config = LaunchConfig {
            grid_dim: (tokens as u32, (batch * heads) as u32, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! go {
            ($t:ty) => {{
                let mut views = Vec::with_capacity(3);
                for (storage, layout) in &storages {
                    let Storage::Cuda(cuda) = &**storage else {
                        candle_core::bail!("the CUDA causal attention needs CUDA tensors")
                    };
                    let start = layout.start_offset();
                    views.push(cuda.as_cuda_slice::<$t>()?.slice(start..start + total));
                }
                // SAFETY: the kernel writes every output element.
                let out = unsafe { device.alloc::<$t>(total)? };
                let mut builder = function.builder();
                builder.arg(&views[0]);
                builder.arg(&views[1]);
                builder.arg(&views[2]);
                builder.arg(&out);
                candle_core::builder_arg!(builder, tokens as i32, d as i32, scale);
                // SAFETY: argument order and types match the kernel.
                unsafe { builder.launch(config) }.w()?;
                Tensor::from_storage(
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(out, device.clone())),
                    Shape::from((batch, heads, tokens, d)),
                    BackpropOp::none(),
                    false,
                )
            }};
        }
        Ok(Some(match dtype {
            DType::F32 => go!(f32),
            DType::F16 => go!(f16),
            _ => go!(bf16),
        }))
    }

    pub(super) fn topk_gumbel_argmax(
        logits: &Tensor,
        gumbel: &Tensor,
        inv_temperature: f32,
        top_k: usize,
    ) -> Result<Option<Tensor>> {
        if logits.dtype() != DType::F32
            || gumbel.dtype() != DType::F32
            || logits.rank() != 2
            || gumbel.dims() != logits.dims()
        {
            return Ok(None);
        }
        let (rows, n) = logits.dims2()?;
        if rows == 0 || n == 0 || n > 2048 {
            return Ok(None);
        }
        let (logits, gumbel) = (logits.contiguous()?, gumbel.contiguous()?);
        let device = logits.device().as_cuda_device()?;
        let function = device.get_or_load_custom_func(
            "izwi_depth_topk_gumbel",
            MODULE,
            super::super::cuda::cuda_ptx_depth_ops(),
        )?;
        let (l_storage, l_layout) = logits.storage_and_layout();
        let (g_storage, g_layout) = gumbel.storage_and_layout();
        let (Storage::Cuda(l), Storage::Cuda(g)) = (&*l_storage, &*g_storage) else {
            candle_core::bail!("the CUDA depth sampler needs CUDA tensors")
        };
        let total = rows * n;
        let l = l
            .as_cuda_slice::<f32>()?
            .slice(l_layout.start_offset()..l_layout.start_offset() + total);
        let g = g
            .as_cuda_slice::<f32>()?
            .slice(g_layout.start_offset()..g_layout.start_offset() + total);
        // SAFETY: thread 0 of every block writes its row's code.
        let out = unsafe { device.alloc::<u32>(rows)? };
        let mut builder = function.builder();
        builder.arg(&l);
        builder.arg(&g);
        builder.arg(&out);
        candle_core::builder_arg!(builder, n as i32, top_k.clamp(1, n) as i32, inv_temperature);
        let config = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order and types match the kernel.
        unsafe { builder.launch(config) }.w()?;
        Ok(Some(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, device.clone())),
            Shape::from(rows),
            BackpropOp::none(),
            false,
        )))
    }
}

#[cfg(feature = "metal")]
mod metal_impl {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use candle_core::backend::BackendStorage;
    use candle_core::op::BackpropOp;
    use candle_core::{DType, MetalStorage, Result, Shape, Storage, Tensor};
    use candle_metal_kernels::metal::{ComputePipeline, Device as MetalDevice};
    use objc2_metal::MTLSize;

    use crate::kernels::metal_encoder::IzwiMetalCommandEncoderExt;

    fn tag(dtype: DType) -> Option<&'static str> {
        match dtype {
            DType::F32 => Some("f32"),
            DType::F16 => Some("f16"),
            _ => None,
        }
    }

    fn size(width: usize, height: usize) -> MTLSize {
        MTLSize {
            width,
            height,
            depth: 1,
        }
    }

    pub(super) fn split_heads(packed: &Tensor) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let dims = packed.dims();
        let (Some(name), true) = (tag(packed.dtype()), dims.len() == 5 && dims[2] == 3) else {
            return Ok(None);
        };
        let (batch, tokens, heads, d) = (dims[0], dims[1], dims[3], dims[4]);
        let count = batch * heads * tokens * d;
        if count == 0 {
            return Ok(None);
        }
        let packed = packed.contiguous()?;
        let dtype = packed.dtype();
        let (storage, layout) = packed.storage_and_layout();
        let Storage::Metal(m) = &*storage else {
            candle_core::bail!("the Metal head split needs a Metal tensor")
        };
        let device = m.device().clone();
        let pipeline = pipeline(device.metal_device(), &format!("izwi_split_heads_{name}"))?;
        let outs = [
            device.new_buffer(count, dtype, "izwi-split-q")?,
            device.new_buffer(count, dtype, "izwi-split-k")?,
            device.new_buffer(count, dtype, "izwi-split-v")?,
        ];
        let params: [u32; 4] = [tokens as u32, heads as u32, d as u32, count as u32];
        let encoder = device.command_encoder()?;
        encoder.set_label("izwi-split-heads");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(
            0,
            Some(m.buffer()),
            layout.start_offset() * dtype.size_in_bytes(),
        );
        for (index, out) in outs.iter().enumerate() {
            encoder.set_output_buffer(1 + index, Some(out), 0);
        }
        encoder.set_bytes(4, &params);
        encoder.dispatch_thread_groups(size(count.div_ceil(256), 1), size(256, 1));
        drop(encoder);
        let [q, k, v] = outs.map(|buffer| {
            Tensor::from_storage(
                Storage::Metal(MetalStorage::new(buffer, device.clone(), count, dtype)),
                Shape::from((batch, heads, tokens, d)),
                BackpropOp::none(),
                false,
            )
        });
        Ok(Some((q, k, v)))
    }

    pub(super) fn causal_attention(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Result<Option<Tensor>> {
        let dtype = q.dtype();
        let Some(name) = tag(dtype) else {
            return Ok(None);
        };
        if q.rank() != 4 || k.dims() != q.dims() || v.dims() != q.dims() {
            return Ok(None);
        }
        if k.dtype() != dtype || v.dtype() != dtype {
            return Ok(None);
        }
        let (batch, heads, tokens, d) = q.dims4()?;
        if tokens == 0 || tokens > 64 || d == 0 || d > 64 || batch * heads == 0 {
            return Ok(None);
        }
        let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
        let storages = [&q, &k, &v].map(|t| t.storage_and_layout());
        let mut inputs = Vec::with_capacity(3);
        for (storage, layout) in &storages {
            let Storage::Metal(m) = &**storage else {
                candle_core::bail!("the Metal causal attention needs Metal tensors")
            };
            inputs.push((m, layout.start_offset() * dtype.size_in_bytes()));
        }
        let device = inputs[0].0.device().clone();
        let pipeline = pipeline(
            device.metal_device(),
            &format!("izwi_causal_attention_{name}"),
        )?;
        let count = batch * heads * tokens * d;
        let out = device.new_buffer(count, dtype, "izwi-causal-attention")?;
        let params: [u32; 3] = [tokens as u32, d as u32, scale.to_bits()];
        let encoder = device.command_encoder()?;
        encoder.set_label("izwi-causal-attention");
        encoder.set_compute_pipeline_state(&pipeline);
        for (index, (buffer, offset)) in inputs.iter().enumerate() {
            encoder.set_input_buffer(index, Some(buffer.buffer()), *offset);
        }
        encoder.set_output_buffer(3, Some(&out), 0);
        encoder.set_bytes(4, &params);
        // One threadgroup of 64 per (batch · head, query).
        encoder.dispatch_thread_groups(size(tokens, batch * heads), size(64, 1));
        drop(encoder);
        Ok(Some(Tensor::from_storage(
            Storage::Metal(MetalStorage::new(out, device.clone(), count, dtype)),
            Shape::from((batch, heads, tokens, d)),
            BackpropOp::none(),
            false,
        )))
    }

    pub(super) fn topk_gumbel_argmax(
        logits: &Tensor,
        gumbel: &Tensor,
        inv_temperature: f32,
        top_k: usize,
    ) -> Result<Option<Tensor>> {
        if logits.dtype() != DType::F32
            || gumbel.dtype() != DType::F32
            || logits.rank() != 2
            || gumbel.dims() != logits.dims()
        {
            return Ok(None);
        }
        let (rows, n) = logits.dims2()?;
        if rows == 0 || n == 0 || n > 2048 {
            return Ok(None);
        }
        let (logits, gumbel) = (logits.contiguous()?, gumbel.contiguous()?);
        let (l_storage, l_layout) = logits.storage_and_layout();
        let (g_storage, g_layout) = gumbel.storage_and_layout();
        let (Storage::Metal(l), Storage::Metal(g)) = (&*l_storage, &*g_storage) else {
            candle_core::bail!("the Metal depth sampler needs Metal tensors")
        };
        let device = l.device().clone();
        let pipeline = pipeline(device.metal_device(), "izwi_topk_gumbel_argmax")?;
        let out = device.new_buffer(rows, DType::U32, "izwi-topk-gumbel")?;
        let params: [u32; 3] = [
            n as u32,
            top_k.clamp(1, n) as u32,
            inv_temperature.to_bits(),
        ];
        let encoder = device.command_encoder()?;
        encoder.set_label("izwi-topk-gumbel");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_input_buffer(0, Some(l.buffer()), l_layout.start_offset() * 4);
        encoder.set_input_buffer(1, Some(g.buffer()), g_layout.start_offset() * 4);
        encoder.set_output_buffer(2, Some(&out), 0);
        encoder.set_bytes(3, &params);
        encoder.dispatch_thread_groups(size(rows, 1), size(1024, 1));
        drop(encoder);
        Ok(Some(Tensor::from_storage(
            Storage::Metal(MetalStorage::new(out, device.clone(), rows, DType::U32)),
            Shape::from(rows),
            BackpropOp::none(),
            false,
        )))
    }

    fn pipeline(device: &MetalDevice, function: &str) -> Result<ComputePipeline> {
        static PIPELINES: OnceLock<Mutex<HashMap<(u64, String), ComputePipeline>>> =
            OnceLock::new();
        let key = (device.registry_id(), function.to_string());
        let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(pipeline) = pipelines
            .lock()
            .map_err(|err| candle_core::Error::Msg(err.to_string()))?
            .get(&key)
            .cloned()
        {
            return Ok(pipeline);
        }
        let library = device
            .new_library_with_source(SOURCE, None)
            .map_err(candle_core::Error::wrap)?;
        let function = library
            .get_function(function, None)
            .map_err(candle_core::Error::wrap)?;
        let pipeline = device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)?;
        pipelines
            .lock()
            .map_err(|err| candle_core::Error::Msg(err.to_string()))?
            .insert(key, pipeline.clone());
        Ok(pipeline)
    }

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// packed [B, T, 3, H, d] -> q, k, v [B, H, T, d]; one thread per output
// element. params: T, H, d, B * H * T * d.
#define IZWI_SPLIT_HEADS(NAME, T)                                                 \
kernel void izwi_split_heads_##NAME(                                              \
    device const T* packed [[buffer(0)]],                                         \
    device T* q [[buffer(1)]],                                                    \
    device T* k [[buffer(2)]],                                                    \
    device T* v [[buffer(3)]],                                                    \
    constant uint* params [[buffer(4)]],                                          \
    uint2 local [[thread_position_in_threadgroup]],                               \
    uint2 group [[threadgroup_position_in_grid]]                                  \
) {                                                                               \
    const uint tokens = params[0], heads = params[1], d = params[2];              \
    const uint i = group.x * 256 + local.x;                                       \
    if (i >= params[3]) { return; }                                               \
    const uint j = i % d;                                                         \
    const uint t = (i / d) % tokens;                                              \
    const uint h = (i / (d * tokens)) % heads;                                    \
    const uint b = i / (d * tokens * heads);                                      \
    const ulong src = (ulong(b) * tokens + t) * 3 * heads * d + ulong(h) * d + j; \
    const ulong hd = ulong(heads) * d;                                            \
    q[i] = packed[src];                                                           \
    k[i] = packed[src + hd];                                                      \
    v[i] = packed[src + 2 * hd];                                                  \
}

IZWI_SPLIT_HEADS(f32, float)
IZWI_SPLIT_HEADS(f16, half)

// Causal attention over [B * H, T, d], T <= 64, d <= 64: one threadgroup of
// 64 per (query, batch * head). Thread u scores key u; then thread j writes
// output dim j. params: T, d, scale bits.
#define IZWI_CAUSAL_ATTENTION(NAME, T)                                            \
kernel void izwi_causal_attention_##NAME(                                         \
    device const T* q [[buffer(0)]],                                              \
    device const T* k [[buffer(1)]],                                              \
    device const T* v [[buffer(2)]],                                              \
    device T* out [[buffer(3)]],                                                  \
    constant uint* params [[buffer(4)]],                                          \
    uint2 local [[thread_position_in_threadgroup]],                               \
    uint2 group [[threadgroup_position_in_grid]]                                  \
) {                                                                               \
    threadgroup float scores[64];                                                 \
    const uint tokens = params[0], d = params[1];                                 \
    const float scale = as_type<float>(params[2]);                                \
    const uint tid = local.x, query = group.x;                                    \
    const ulong base = ulong(group.y) * tokens * d;                               \
    if (tid <= query) {                                                           \
        float acc = 0.0f;                                                         \
        for (uint i = 0; i < d; i++) {                                            \
            acc += float(q[base + ulong(query) * d + i]) *                        \
                   float(k[base + ulong(tid) * d + i]);                           \
        }                                                                         \
        scores[tid] = acc * scale;                                                \
    }                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                              \
    if (tid >= d) { return; }                                                     \
    float top = scores[0];                                                        \
    for (uint u = 1; u <= query; u++) { top = max(top, scores[u]); }              \
    float total = 0.0f, acc = 0.0f;                                               \
    for (uint u = 0; u <= query; u++) {                                           \
        const float w = precise::exp(scores[u] - top);                            \
        total += w;                                                               \
        acc += w * float(v[base + ulong(u) * d + tid]);                           \
    }                                                                             \
    out[base + ulong(query) * d + tid] = T(acc / total);                          \
}

IZWI_CAUSAL_ATTENTION(f32, float)
IZWI_CAUSAL_ATTENTION(f16, half)

// One threadgroup of 1024 per row of n <= 2048 logits. params: n, k,
// 1 / temperature bits. The k-th largest scaled logit is found bit by bit
// over an order-preserving integer key (32 counting passes); an element is
// kept when its key is at or above it. Ties in the final score go to the
// lower index.
static inline uint izwi_order_key(float x) {
    const uint bits = as_type<uint>(x);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

kernel void izwi_topk_gumbel_argmax(
    device const float* logits [[buffer(0)]],
    device const float* gumbel [[buffer(1)]],
    device uint* out [[buffer(2)]],
    constant uint* params [[buffer(3)]],
    uint2 local [[thread_position_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]
) {
    threadgroup float best[1024];
    threadgroup uint best_index[1024];
    threadgroup atomic_uint counter;
    threadgroup uint threshold;
    const uint n = params[0], top_k = params[1];
    const float inv_t = as_type<float>(params[2]);
    const uint tid = local.x;
    const ulong base = ulong(group.x) * n;
    const uint second = tid + 1024;
    const float x0 = tid < n ? logits[base + tid] * inv_t : 0.0f;
    const float x1 = second < n ? logits[base + second] * inv_t : 0.0f;
    const uint key0 = izwi_order_key(x0), key1 = izwi_order_key(x1);
    if (tid == 0) {
        threshold = 0u;
        atomic_store_explicit(&counter, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bit = 0x80000000u; bit != 0u; bit >>= 1) {
        const uint candidate = threshold | bit;
        const uint mine = ((tid < n && key0 >= candidate) ? 1u : 0u) +
                          ((second < n && key1 >= candidate) ? 1u : 0u);
        if (mine != 0u) {
            atomic_fetch_add_explicit(&counter, mine, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            if (atomic_load_explicit(&counter, memory_order_relaxed) >= top_k) {
                threshold = candidate;
            }
            atomic_store_explicit(&counter, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint kth = threshold;
    float mine = -INFINITY;
    uint mine_index = 0xffffffffu;
    if (tid < n && key0 >= kth) {
        mine = x0 + gumbel[base + tid];
        mine_index = tid;
    }
    if (second < n && key1 >= kth) {
        const float score = x1 + gumbel[base + second];
        if (mine_index == 0xffffffffu || score > mine) {
            mine = score;
            mine_index = second;
        }
    }
    best[tid] = mine;
    best_index[tid] = mine_index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 512; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float other = best[tid + stride];
            const uint other_index = best_index[tid + stride];
            const uint own_index = best_index[tid];
            const bool take = other_index != 0xffffffffu &&
                (own_index == 0xffffffffu || other > best[tid] ||
                 (other == best[tid] && other_index < own_index));
            if (take) {
                best[tid] = other;
                best_index[tid] = other_index;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out[group.x] = best_index[0] == 0xffffffffu ? 0u : best_index[0];
    }
}
"#;
}

#[cfg(all(test, any(feature = "metal", feature = "cuda")))]
mod tests {
    use super::*;
    use crate::kernels::numeric_check::xorshift_values;
    use candle_core::{DType, Device, D};

    fn random(shape: &[usize], seed: u64, scale: f32, dtype: DType, device: &Device) -> Tensor {
        let n = shape.iter().product();
        Tensor::from_vec(xorshift_values(n, seed, scale), shape, &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
            .to_device(device)
            .unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_matches_the_chains() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("depth_ops_metal_matches_the_chains")
        else {
            return;
        };
        split_heads_is_the_strided_copy(&device);
        causal_attention_matches_the_masked_reference(&device);
        topk_gumbel_argmax_draws_the_chains_code(&device);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_matches_the_chains() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        split_heads_is_the_strided_copy(&device);
        causal_attention_matches_the_masked_reference(&device);
        topk_gumbel_argmax_draws_the_chains_code(&device);
    }

    fn split_heads_is_the_strided_copy(device: &Device) {
        for dtype in [DType::F32, DType::F16] {
            let packed = random(&[3, 5, 3, 4, 8], 3, 2.0, dtype, device);
            let (q, k, v) = split_heads(&packed).unwrap().unwrap();
            for (index, got) in [q, k, v].iter().enumerate() {
                let want = packed
                    .narrow(2, index, 1)
                    .unwrap()
                    .squeeze(2)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap();
                assert_eq!(got.dims(), want.dims());
                assert_eq!(host(got), host(&want), "{dtype:?} part {index}");
            }
        }
    }

    fn causal_attention_matches_the_masked_reference(device: &Device) {
        for (dtype, bound) in [(DType::F32, 1e-5f32), (DType::F16, 5e-3)] {
            for tokens in [1usize, 2, 9, 32] {
                let shape = [2, 4, tokens, 64];
                let q = random(&shape, 5, 1.0, dtype, device);
                let k = random(&shape, 6, 1.0, dtype, device);
                let v = random(&shape, 7, 1.0, dtype, device);
                let got = causal_attention(&q, &k, &v, 0.125).unwrap().unwrap();
                let f = |t: &Tensor| t.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu);
                let (qc, kc, vc) = (f(&q).unwrap(), f(&k).unwrap(), f(&v).unwrap());
                let scores = (qc.matmul(&kc.t().unwrap()).unwrap() * 0.125).unwrap();
                let mask = (0..tokens)
                    .flat_map(|a| {
                        (0..tokens).map(move |b| if b > a { f32::NEG_INFINITY } else { 0.0 })
                    })
                    .collect::<Vec<_>>();
                let mask = Tensor::from_vec(mask, (tokens, tokens), &Device::Cpu).unwrap();
                let weights =
                    candle_nn::ops::softmax(&scores.broadcast_add(&mask).unwrap(), D::Minus1)
                        .unwrap();
                let want = weights.matmul(&vc).unwrap();
                for (a, e) in host(&got).iter().zip(&host(&want)) {
                    assert!((a - e).abs() <= bound, "{dtype:?} T={tokens}: {a} {e}");
                }
                // A row alone has the bits it has in the batch.
                let narrow = |t: &Tensor| t.narrow(0, 1, 1).unwrap();
                let alone = causal_attention(&narrow(&q), &narrow(&k), &narrow(&v), 0.125)
                    .unwrap()
                    .unwrap();
                let all = host(&got);
                assert_eq!(host(&alone)[..], all[all.len() / 2..]);
            }
        }
    }

    fn topk_gumbel_argmax_draws_the_chains_code(device: &Device) {
        for (n, top_k, seed) in [(2048usize, 50usize, 1u64), (2048, 1, 2), (700, 2048, 3)] {
            let rows = 5;
            let logits = xorshift_values(rows * n, seed, 6.0);
            let gumbel = xorshift_values(rows * n, seed + 50, 3.0);
            let inv_t = (1.0 / f64::from(0.8f32)) as f32;
            let got = topk_gumbel_argmax(
                &Tensor::from_vec(logits.clone(), (rows, n), device).unwrap(),
                &Tensor::from_vec(gumbel.clone(), (rows, n), device).unwrap(),
                inv_t,
                top_k,
            )
            .unwrap()
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
            for row in 0..rows {
                let scaled = logits[row * n..(row + 1) * n]
                    .iter()
                    .map(|x| x * inv_t)
                    .collect::<Vec<_>>();
                let mut sorted = scaled.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let kth = sorted[top_k.clamp(1, n) - 1];
                let want = (0..n)
                    .filter(|&i| scaled[i] >= kth)
                    .max_by(|&a, &b| {
                        (scaled[a] + gumbel[row * n + a])
                            .total_cmp(&(scaled[b] + gumbel[row * n + b]))
                            .then(b.cmp(&a))
                    })
                    .unwrap();
                assert_eq!(got[row] as usize, want, "n={n} k={top_k} row {row}");
            }
        }
    }
}
