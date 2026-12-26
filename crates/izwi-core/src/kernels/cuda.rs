//! CUDA kernel dispatch.
//!
//! This module wires CUDA-only fused-operation entry points to Candle CUDA
//! tensor kernels where Candle provides the primitive. These paths stay guarded
//! by `Device::is_cuda()` and fall back to the caller's existing implementation
//! when a shape, dtype, or build does not support the operation.

use candle_core::{CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Shape, Tensor, D};

#[cfg(feature = "cuda")]
use std::cell::RefCell;
#[cfg(feature = "cuda")]
use std::collections::VecDeque;

use crate::kernels::FusedSiluMulResult;

pub mod add_layer_norm;
pub mod bf16_gemm;
pub mod bias_rows;
pub mod conformer_step;
pub mod decode_step;
#[cfg(feature = "cuda")]
mod epilogues;
pub mod fp8;
pub mod gate;
pub mod gated_residual;
pub mod gdn;
pub mod graphs;
pub mod kquant;
pub mod kv_rows;
pub mod lt_linear;
pub mod moe;
pub mod norm;
pub mod readback;
pub mod rope;
pub mod rope_pairs;
pub mod row_gemv;
pub mod sampling;
pub mod segment_graph;
pub mod shape_graphs;
pub mod sigmoid_gate;
pub mod small_attention;
pub mod split_decode;
pub mod stretch_graphs;
pub mod tf32_gemm;
pub mod timing;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaKernelStatus {
    pub compiled: bool,
    pub available: bool,
    pub reason: &'static str,
}

pub fn cuda_kernels_compiled() -> bool {
    cfg!(feature = "cuda")
}

pub fn fused_kernels_available() -> bool {
    cuda_kernels_compiled()
}

pub fn status() -> CudaKernelStatus {
    if !cuda_kernels_compiled() {
        return CudaKernelStatus {
            compiled: false,
            available: false,
            reason: "binary was not built with CUDA support",
        };
    }

    CudaKernelStatus {
        compiled: true,
        available: true,
        reason: "Candle CUDA kernel dispatch is enabled",
    }
}

pub fn try_fused_silu_mul(gate: &Tensor, up: &Tensor) -> Option<Tensor> {
    try_fused_silu_mul_with_status(gate, up).map(|result| result.tensor)
}

pub fn try_fused_silu_mul_with_status(gate: &Tensor, up: &Tensor) -> Option<FusedSiluMulResult> {
    if !cuda_tensor_pair_supported(gate, up) {
        return None;
    }

    let silu_gate = candle_nn::ops::silu(gate).ok()?;
    let tensor = silu_gate.broadcast_mul(up).ok()?;
    Some(FusedSiluMulResult {
        tensor,
        used_custom_kernel: false,
    })
}

pub fn try_fused_l2_norm(input: &Tensor, eps: f64) -> Option<Tensor> {
    if !cuda_tensor_supported(input) || input.dtype() != DType::F32 {
        return None;
    }

    input
        .broadcast_div(
            &(input.sqr().ok()?.sum_keepdim(D::Minus1).ok()? + eps)
                .ok()?
                .sqrt()
                .ok()?,
        )
        .ok()
}

/// Single-launch SiLU-times-up for contiguous F32/F16/BF16 decode and verification rows.
pub fn try_qwen38_silu_mul_decode(gate: &Tensor, up: &Tensor) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(gate, up)
        || !matches!(gate.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || gate.dims() != up.dims()
        || gate.elem_count() == 0
    {
        return None;
    }
    gate.contiguous()
        .ok()?
        .apply_op2_no_bwd(&up.contiguous().ok()?, &CudaQwen38SiluMulDecodeOp)
        .ok()
}

/// Qwen3.8-only single-launch last-axis L2 normalization candidate for decode.
pub fn try_qwen38_l2_norm_decode(input: &Tensor, eps: f64) -> Option<Tensor> {
    if !cuda_tensor_supported(input)
        || !matches!(input.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || input.rank() == 0
        || input.elem_count() == 0
        || !eps.is_finite()
        || eps < 0.0
    {
        return None;
    }
    let hidden_dim = input.dim(D::Minus1).ok()?;
    let rows = input.elem_count().checked_div(hidden_dim)?;
    input
        .contiguous()
        .ok()?
        .apply_op1_no_bwd(&CudaQwen38L2NormDecodeOp {
            rows,
            hidden_dim,
            eps: eps as f32,
        })
        .ok()
}

/// Qwen3.8-only single-launch gated RMSNorm candidate for DeltaNet decode.
pub fn try_qwen38_gated_rms_norm_decode(
    hidden: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(hidden, gate)
        || !cuda_tensor_pair_supported(hidden, weight)
        || !matches!(hidden.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || hidden.dims() != gate.dims()
        || hidden.dims().len() != 2
        || hidden.elem_count() == 0
        || !eps.is_finite()
        || eps < 0.0
    {
        return None;
    }
    let hidden_dim = hidden.dim(D::Minus1).ok()?;
    let rows = hidden.elem_count().checked_div(hidden_dim)?;
    if weight.dims() != [hidden_dim] {
        return None;
    }
    hidden
        .contiguous()
        .ok()?
        .apply_op3_no_bwd(
            &gate.contiguous().ok()?,
            &weight.contiguous().ok()?,
            &CudaQwen38GatedRmsNormDecodeOp {
                rows,
                hidden_dim,
                eps: eps as f32,
            },
        )
        .ok()
}

pub fn try_fused_rms_norm(input: &Tensor, weight: &Tensor, eps: f64) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(input, weight) {
        return None;
    }

    candle_nn::ops::rms_norm(input, weight, eps as f32).ok()
}

pub fn try_fused_qk_rms_norm(
    q: &Tensor,
    k: &Tensor,
    qk_weight: &Tensor,
    eps: f64,
) -> Option<(Tensor, Tensor)> {
    if !cuda_tensor_pair_supported(q, k) || !cuda_tensor_pair_supported(q, qk_weight) {
        return None;
    }
    candle_qk_rms_norm(q, k, qk_weight, eps)
}

fn candle_qk_rms_norm(
    q: &Tensor,
    k: &Tensor,
    qk_weight: &Tensor,
    eps: f64,
) -> Option<(Tensor, Tensor)> {
    let (q_batch, q_sequence, _q_heads, head_dim) = q.dims4().ok()?;
    let (k_batch, k_sequence, _k_heads, k_head_dim) = k.dims4().ok()?;
    if q_batch != k_batch
        || q_sequence != k_sequence
        || head_dim == 0
        || head_dim != k_head_dim
        || q.dtype() != k.dtype()
        || q.dtype() != qk_weight.dtype()
        || q.device().location() != k.device().location()
        || q.device().location() != qk_weight.device().location()
        || qk_weight.dims() != [head_dim.checked_mul(2)?]
    {
        return None;
    }
    let q_weight = qk_weight.narrow(0, 0, head_dim).ok()?;
    let k_weight = qk_weight.narrow(0, head_dim, head_dim).ok()?;
    Some((
        candle_nn::ops::rms_norm(q, &q_weight, eps as f32).ok()?,
        candle_nn::ops::rms_norm(k, &k_weight, eps as f32).ok()?,
    ))
}

pub fn try_fused_rope_pair_bshd(
    q: &Tensor,
    k: &Tensor,
    cos_sin: &Tensor,
) -> Option<(Tensor, Tensor)> {
    if !cuda_tensor_pair_supported(q, k) || !cuda_tensor_pair_supported(q, cos_sin) {
        return None;
    }
    candle_rope_pair_bshd(q, k, cos_sin)
}

fn candle_rope_pair_bshd(q: &Tensor, k: &Tensor, cos_sin: &Tensor) -> Option<(Tensor, Tensor)> {
    let (q_batch, sequence, _q_heads, head_dim) = q.dims4().ok()?;
    let (k_batch, k_sequence, _k_heads, k_head_dim) = k.dims4().ok()?;
    if q_batch != k_batch
        || sequence == 0
        || sequence != k_sequence
        || head_dim == 0
        || head_dim % 2 != 0
        || head_dim != k_head_dim
        || q.dtype() != k.dtype()
        || q.dtype() != cos_sin.dtype()
        || q.device().location() != k.device().location()
        || q.device().location() != cos_sin.device().location()
        || cos_sin.dims() != [sequence, head_dim]
    {
        return None;
    }
    let half_dim = head_dim / 2;
    let cos = cos_sin
        .narrow(1, 0, half_dim)
        .ok()?
        .reshape((1, sequence, 1, half_dim))
        .ok()?;
    let sin = cos_sin
        .narrow(1, half_dim, half_dim)
        .ok()?
        .reshape((1, sequence, 1, half_dim))
        .ok()?;
    let rotate = |input: &Tensor| -> Option<Tensor> {
        let first = input.narrow(D::Minus1, 0, half_dim).ok()?;
        let second = input.narrow(D::Minus1, half_dim, half_dim).ok()?;
        let rotated_first = first
            .broadcast_mul(&cos)
            .ok()?
            .broadcast_sub(&second.broadcast_mul(&sin).ok()?)
            .ok()?;
        let rotated_second = first
            .broadcast_mul(&sin)
            .ok()?
            .broadcast_add(&second.broadcast_mul(&cos).ok()?)
            .ok()?;
        Tensor::cat(&[&rotated_first, &rotated_second], D::Minus1).ok()
    };
    Some((rotate(q)?, rotate(k)?))
}

pub fn try_fused_gated_rms_norm(
    hidden: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(hidden, gate) || !cuda_tensor_pair_supported(hidden, weight) {
        return None;
    }

    let normalized = try_fused_rms_norm(hidden, weight, eps)?;
    let silu_gate = candle_nn::ops::silu(gate).ok()?;
    normalized.broadcast_mul(&silu_gate).ok()
}

pub fn try_qwen35_causal_conv_sequence(
    input: &Tensor,
    weight: &Tensor,
    history: &Tensor,
) -> Option<(Tensor, Tensor)> {
    try_qwen_hybrid_causal_conv_sequence(input, weight, history)
}

pub fn try_qwen38_causal_conv_sequence(
    input: &Tensor,
    weight: &Tensor,
    history: &Tensor,
) -> Option<(Tensor, Tensor)> {
    try_qwen_hybrid_causal_conv_sequence(input, weight, history)
}

/// Qwen3.8 single-token causal conv. `input` is the QKV projection row in its
/// own dtype (F32, BF16 or F16: a 16-bit row skips the F32 cast); the weight
/// `[C, 4]` and the history `[C, 3]` are F32, and so are both outputs.
pub fn try_qwen38_causal_conv_decode(
    input: &Tensor,
    weight: &Tensor,
    history: &Tensor,
) -> Option<(Tensor, Tensor)> {
    if !cuda_tensor_supported(input)
        || !input.device().same_device(weight.device())
        || !input.device().same_device(history.device())
        || !matches!(input.dtype(), DType::F32 | DType::BF16 | DType::F16)
        || weight.dtype() != DType::F32
        || history.dtype() != DType::F32
    {
        return None;
    }
    let (batch, sequence, conv_dim) = input.dims3().ok()?;
    let (weight_channels, kernel_size) = weight.dims2().ok()?;
    let (history_channels, history_len) = history.dims2().ok()?;
    if batch != 1
        || sequence != 1
        || conv_dim == 0
        || kernel_size != 4
        || weight_channels != conv_dim
        || history_channels != conv_dim
        || history_len != 3
    {
        return None;
    }

    let input = input.contiguous().ok()?;
    let weight = weight.contiguous().ok()?;
    let history = history.contiguous().ok()?;
    let state_elements = conv_dim.checked_mul(history_len)?;
    let packed = input
        .apply_op3_no_bwd(
            &weight,
            &history,
            &CudaQwen38CausalConvDecodeOp { conv_dim },
        )
        .ok()?;
    let output = packed
        .narrow(0, 0, conv_dim)
        .ok()?
        .reshape((1, 1, conv_dim))
        .ok()?;
    let next_history = packed
        .narrow(0, conv_dim, state_elements)
        .ok()?
        .reshape((conv_dim, history_len))
        .ok()?;
    Some((output, next_history))
}

/// [`qwen38_causal_conv_decode_table`] for `rows` rows in one launch: row r
/// reads row r of `input` (`[rows, C]`) and its `[C, 3]` history from entry 0
/// of its six table entries starting at `table.first_entry + r * 6`, and
/// writes its next history to entry 3. Returns the activated outputs
/// `[rows, C]` F32. Each row runs the single-row kernel body.
#[cfg(feature = "cuda")]
pub fn qwen38_causal_conv_decode_rows(
    input: &Tensor,
    weight: &Tensor,
    table: gdn::RowsTable,
    rows: usize,
) -> candle_core::Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

    let conv_dim = input.elem_count() / rows.max(1);
    if rows == 0
        || input.elem_count() != rows * conv_dim
        || !cuda_tensor_supported(input)
        || !input.device().same_device(weight.device())
        || !matches!(input.dtype(), DType::F32 | DType::BF16 | DType::F16)
        || weight.dtype() != DType::F32
        || weight.dims() != [conv_dim, 4]
        || conv_dim == 0
        || conv_dim
            .checked_mul(4)
            .is_none_or(|elements| elements > i32::MAX as usize)
        || table.address == 0
        || table
            .first_entry
            .checked_add(rows * gdn::TABLE_ENTRIES)
            .is_none_or(|end| end > table.entries)
    {
        candle_core::bail!(
            "invalid Qwen3.8 rows conv decode contract: input {:?} {:?}, weight {:?}, {rows} rows",
            input.dims(),
            input.dtype(),
            weight.dims()
        )
    }
    let device = input.device().as_cuda_device()?;
    let input = input.contiguous()?;
    let weight = weight.contiguous()?;
    let (input_storage, input_layout) = input.storage_and_layout();
    let (weight_storage, weight_layout) = weight.storage_and_layout();
    let (candle_core::Storage::Cuda(input_storage), candle_core::Storage::Cuda(weight_storage)) =
        (&*input_storage, &*weight_storage)
    else {
        candle_core::bail!("Qwen3.8 rows conv decode needs CUDA tensors")
    };
    let CudaStorageSlice::F32(weight_slice) = &weight_storage.slice else {
        candle_core::bail!("Qwen3.8 rows conv decode weight must be F32")
    };
    let Some((weight_start, weight_end)) = weight_layout.contiguous_offsets() else {
        candle_core::bail!("Qwen3.8 rows conv decode weight must be contiguous")
    };
    let Some((input_start, input_end)) = input_layout.contiguous_offsets() else {
        candle_core::bail!("Qwen3.8 rows conv decode input must be contiguous")
    };
    let weight_view = weight_slice.slice(weight_start..weight_end);
    // SAFETY: one thread writes each output channel of each row.
    let output = unsafe { device.alloc::<f32>(rows * conv_dim)? };
    let config = LaunchConfig {
        grid_dim: (((conv_dim * 4) as u32).div_ceil(256), rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let address = table.address + (table.first_entry * std::mem::size_of::<u64>()) as u64;
    macro_rules! launch {
        ($slice:expr, $name:literal) => {{
            let input_view = $slice.slice(input_start..input_end);
            let function = device.get_or_load_custom_func(
                $name,
                "izwi_qwen38_causal_conv_decode",
                cuda_ptx::QWEN38,
            )?;
            let mut builder = function.builder();
            builder.arg(&input_view);
            candle_core::builder_arg!(builder, conv_dim as i64);
            builder.arg(&weight_view);
            candle_core::builder_arg!(builder, address, 0i32);
            builder.arg(&output);
            candle_core::builder_arg!(builder, conv_dim as i32);
            // SAFETY: argument order and types match the kernel; every row's
            // table entries are F32 buffers of the documented sizes.
            unsafe { builder.launch(config) }.w()?;
        }};
    }
    match &input_storage.slice {
        CudaStorageSlice::F32(slice) => launch!(slice, "qwen38_causal_conv_decode_rows_f32"),
        CudaStorageSlice::BF16(slice) => launch!(slice, "qwen38_causal_conv_decode_rows_bf16"),
        CudaStorageSlice::F16(slice) => launch!(slice, "qwen38_causal_conv_decode_rows_f16"),
        _ => candle_core::bail!("Qwen3.8 rows conv decode input must be F32, BF16 or F16"),
    }
    Ok(Tensor::from_storage(
        candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            output,
            device.clone(),
        )),
        (rows, conv_dim),
        candle_core::op::BackpropOp::none(),
        false,
    ))
}

/// [`try_qwen38_causal_conv_decode`] with the history in and out taken from a
/// device state table ([`gdn::StateTable`]: entry 0 is the `[C, 3]` F32
/// history, oldest first; entry 3 receives the next history): the CUDA-graph
/// form, whose captured launch does not bake per-step state addresses. Runs
/// the direct kernel's body. Returns the activated output `[C]` F32.
#[cfg(feature = "cuda")]
pub fn qwen38_causal_conv_decode_table(
    input: &Tensor,
    weight: &Tensor,
    table: gdn::StateTable,
) -> candle_core::Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

    let conv_dim = input.elem_count();
    if !cuda_tensor_supported(input)
        || !input.device().same_device(weight.device())
        || !matches!(input.dtype(), DType::F32 | DType::BF16 | DType::F16)
        || weight.dtype() != DType::F32
        || weight.dims() != [conv_dim, 4]
        || conv_dim == 0
        || conv_dim
            .checked_mul(4)
            .is_none_or(|elements| elements > i32::MAX as usize)
    {
        candle_core::bail!(
            "invalid Qwen3.8 table conv decode contract: input {:?} {:?}, weight {:?} {:?}",
            input.dims(),
            input.dtype(),
            weight.dims(),
            weight.dtype()
        )
    }
    let device = input.device().as_cuda_device()?;
    let input = input.contiguous()?;
    let weight = weight.contiguous()?;
    let (input_storage, input_layout) = input.storage_and_layout();
    let (weight_storage, weight_layout) = weight.storage_and_layout();
    let (candle_core::Storage::Cuda(input_storage), candle_core::Storage::Cuda(weight_storage)) =
        (&*input_storage, &*weight_storage)
    else {
        candle_core::bail!("Qwen3.8 table conv decode needs CUDA tensors")
    };
    let CudaStorageSlice::F32(weight_slice) = &weight_storage.slice else {
        candle_core::bail!("Qwen3.8 table conv decode weight must be F32")
    };
    let Some((weight_start, weight_end)) = weight_layout.contiguous_offsets() else {
        candle_core::bail!("Qwen3.8 table conv decode weight must be contiguous")
    };
    let Some((input_start, input_end)) = input_layout.contiguous_offsets() else {
        candle_core::bail!("Qwen3.8 table conv decode input must be contiguous")
    };
    let weight_view = weight_slice.slice(weight_start..weight_end);
    // SAFETY: one thread writes each output channel.
    let output = unsafe { device.alloc::<f32>(conv_dim)? };
    let config = LaunchConfig::for_num_elems((conv_dim * 4) as u32);
    macro_rules! launch {
        ($slice:expr, $name:literal) => {{
            let input_view = $slice.slice(input_start..input_end);
            let function = device.get_or_load_custom_func(
                $name,
                "izwi_qwen38_causal_conv_decode",
                cuda_ptx::QWEN38,
            )?;
            let mut builder = function.builder();
            builder.arg(&input_view);
            builder.arg(&weight_view);
            candle_core::builder_arg!(builder, table.address, table.slot as i32);
            builder.arg(&output);
            candle_core::builder_arg!(builder, conv_dim as i32);
            // SAFETY: argument order and types match the kernel; the table
            // entries are F32 buffers of the documented sizes.
            unsafe { builder.launch(config) }.w()?;
        }};
    }
    match &input_storage.slice {
        CudaStorageSlice::F32(slice) => launch!(slice, "qwen38_causal_conv_decode_table_f32"),
        CudaStorageSlice::BF16(slice) => launch!(slice, "qwen38_causal_conv_decode_table_bf16"),
        CudaStorageSlice::F16(slice) => launch!(slice, "qwen38_causal_conv_decode_table_f16"),
        _ => candle_core::bail!("Qwen3.8 table conv decode input must be F32, BF16 or F16"),
    }
    Ok(Tensor::from_storage(
        candle_core::Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(
            output,
            device.clone(),
        )),
        conv_dim,
        candle_core::op::BackpropOp::none(),
        false,
    ))
}

fn try_qwen_hybrid_causal_conv_sequence(
    input: &Tensor,
    weight: &Tensor,
    history: &Tensor,
) -> Option<(Tensor, Tensor)> {
    if !cuda_tensor_pair_supported(input, weight)
        || !cuda_tensor_pair_supported(input, history)
        || input.dtype() != DType::F32
    {
        return None;
    }
    let (batch, sequence, conv_dim) = input.dims3().ok()?;
    let (weight_channels, kernel_size) = weight.dims2().ok()?;
    let (history_channels, history_len) = history.dims2().ok()?;
    if batch != 1
        || sequence == 0
        || conv_dim == 0
        || kernel_size < 2
        || weight_channels != conv_dim
        || history_channels != conv_dim
        || history_len != kernel_size - 1
    {
        return None;
    }

    let input = input.contiguous().ok()?;
    let weight = weight.contiguous().ok()?;
    let history = history.contiguous().ok()?;
    let output_elements = sequence.checked_mul(conv_dim)?;
    let state_elements = history_len.checked_mul(conv_dim)?;
    let packed = input
        .apply_op3_no_bwd(
            &weight,
            &history,
            &CudaCausalConvSequenceOp {
                conv_dim,
                sequence,
                kernel_size,
            },
        )
        .ok()?;
    let output = packed
        .narrow(0, 0, output_elements)
        .ok()?
        .reshape((1, sequence, conv_dim))
        .ok()?;
    let final_history = packed
        .narrow(0, output_elements, state_elements)
        .ok()?
        .reshape((conv_dim, history_len))
        .ok()?;
    Some((output, final_history))
}

pub fn try_fused_gated_delta_recurrent(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &Tensor,
) -> Option<(Tensor, Tensor)> {
    if !cuda_tensor_pair_supported(query, key)
        || !cuda_tensor_pair_supported(query, value)
        || !cuda_tensor_pair_supported(query, g)
        || !cuda_tensor_pair_supported(query, beta)
        || !cuda_tensor_pair_supported(query, state)
        || query.dtype() != DType::F32
    {
        return None;
    }

    let queries = query.unsqueeze(1).ok()?;
    let keys = key.unsqueeze(1).ok()?;
    let values = value.unsqueeze(1).ok()?;
    let gates = g.unsqueeze(1).ok()?;
    let betas = beta.unsqueeze(1).ok()?;
    let (outputs, next_state) =
        cuda_gated_delta_sequence(&queries, &keys, &values, &gates, &betas, state, false)?;
    Some((outputs.squeeze(1).ok()?, next_state))
}

/// Qwen3.8-only CUDA candidate for a single DeltaNet decode step.
///
/// The kernel consumes Qwen3.8's native mixed-QKV projection layout and maps
/// value heads to key heads internally. This avoids decode-time Q/K expansion
/// and QKV concatenation while retaining the generic recurrence as fallback.
pub fn try_qwen38_deltanet_decode(
    mixed_qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial_state: &Tensor,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
) -> Option<(Tensor, Tensor)> {
    if !cuda_tensor_pair_supported(mixed_qkv, g)
        || !cuda_tensor_pair_supported(mixed_qkv, beta)
        || !cuda_tensor_pair_supported(mixed_qkv, initial_state)
        || mixed_qkv.dtype() != DType::F32
        || key_heads == 0
        || value_heads == 0
        || !value_heads.is_multiple_of(key_heads)
        || key_dim == 0
        || value_dim == 0
    {
        return None;
    }
    let mixed_width = key_heads
        .checked_mul(key_dim)?
        .checked_mul(2)?
        .checked_add(value_heads.checked_mul(value_dim)?)?;
    if mixed_qkv.dims3().ok()? != (1, 1, mixed_width)
        || g.dims2().ok()? != (1, value_heads)
        || beta.dims2().ok()? != (1, value_heads)
        || initial_state.dims4().ok()? != (1, value_heads, key_dim, value_dim)
    {
        return None;
    }

    // Candle custom ops accept at most three input tensors. Packing the two
    // per-head scalars is intentionally retained; it is tiny compared with the
    // Q/K expansion and full recurrent-state copy avoided by this candidate.
    let gates = Tensor::cat(
        &[
            &g.unsqueeze(D::Minus1).ok()?,
            &beta.unsqueeze(D::Minus1).ok()?,
        ],
        D::Minus1,
    )
    .ok()?
    .contiguous()
    .ok()?;
    let mixed_qkv = mixed_qkv.contiguous().ok()?;
    let initial_state = initial_state.contiguous().ok()?;
    let packed = mixed_qkv
        .apply_op3_no_bwd(
            &gates,
            &initial_state,
            &CudaQwen38DeltaNetDecodeOp {
                key_heads,
                value_heads,
                key_dim,
                value_dim,
            },
        )
        .ok()?;

    let output_elements = value_heads.checked_mul(value_dim)?;
    let state_elements = value_heads.checked_mul(key_dim)?.checked_mul(value_dim)?;
    let output = packed
        .narrow(0, 0, output_elements)
        .ok()?
        .reshape((1, value_heads, value_dim))
        .ok()?;
    let next_state = packed
        .narrow(0, output_elements, state_elements)
        .ok()?
        .reshape((1, value_heads, key_dim, value_dim))
        .ok()?;
    Some((output, next_state))
}

/// Key rows of the state the Qwen3.8 grouped DeltaNet sequence kernel holds
/// in registers (sixteen per lane, eight lanes per value column).
pub const QWEN38_DELTANET_SEQUENCE_KEY_DIM: usize = 128;
/// Value columns per block of that kernel (four per warp, four warps).
const QWEN38_DELTANET_SEQUENCE_COLUMNS: usize = 16;

/// Whether [`qwen38_deltanet_sequence`] serves a linear-attention layout:
/// 128-dim key heads, value heads grouped over key heads, and a value width
/// that is a multiple of 16.
pub fn qwen38_deltanet_sequence_supported(
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
) -> bool {
    key_dim == QWEN38_DELTANET_SEQUENCE_KEY_DIM
        && key_heads > 0
        && value_heads > 0
        && value_heads.is_multiple_of(key_heads)
        && value_dim > 0
        && value_dim.is_multiple_of(QWEN38_DELTANET_SEQUENCE_COLUMNS)
}

/// Qwen3.8 Gated DeltaNet prefill over one chunk, straight from the conv
/// output's native grouped layout: one launch on CUDA (`qwen38.cu`
/// `qwen38_deltanet_sequence_f32`, register-resident state, in-kernel q/k L2
/// norms, value head `v` reading key head `v / (value_heads / key_heads)`),
/// the same recurrence as a portable reference on the CPU. No expanded q/k
/// or concatenated qkv is made.
///
/// `mixed_qkv` is `[1, sequence, conv_dim]` F32 (q | k | v), `g` (the log
/// decay) and `beta` are `[1, sequence, value_heads]` F32, and
/// `initial_state` is `[1, value_heads, key_dim, value_dim]` F32. Returns the
/// output `[1, sequence, value_heads, value_dim]` and the final state
/// `[1, value_heads, key_dim, value_dim]`, both views of one packed buffer.
#[allow(clippy::too_many_arguments)]
pub fn qwen38_deltanet_sequence(
    mixed_qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial_state: &Tensor,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
) -> candle_core::Result<(Tensor, Tensor)> {
    let (batch, sequence, conv_dim) = mixed_qkv.dims3()?;
    let width = key_heads
        .checked_mul(key_dim)
        .and_then(|width| width.checked_mul(2))
        .and_then(|width| width.checked_add(value_heads.checked_mul(value_dim)?));
    let same = |tensor: &Tensor| {
        tensor.dtype() == DType::F32 && tensor.device().same_device(mixed_qkv.device())
    };
    if !qwen38_deltanet_sequence_supported(key_heads, value_heads, key_dim, value_dim)
        || batch != 1
        || sequence == 0
        || width != Some(conv_dim)
        || g.dims() != [1, sequence, value_heads]
        || beta.dims() != [1, sequence, value_heads]
        || initial_state.dims() != [1, value_heads, key_dim, value_dim]
        || ![mixed_qkv, g, beta, initial_state].into_iter().all(same)
    {
        candle_core::bail!(
            "invalid Qwen3.8 DeltaNet sequence contract: mixed {:?}, g {:?}, beta {:?}, state {:?}",
            mixed_qkv.dims(),
            g.dims(),
            beta.dims(),
            initial_state.dims()
        )
    }
    let gates = Tensor::cat(
        &[&g.unsqueeze(D::Minus1)?, &beta.unsqueeze(D::Minus1)?],
        D::Minus1,
    )?
    .contiguous()?;
    let packed = mixed_qkv.contiguous()?.apply_op3_no_bwd(
        &gates,
        &initial_state.contiguous()?,
        &Qwen38DeltaNetSequenceOp {
            sequence,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
        },
    )?;
    let output_elements = sequence * value_heads * value_dim;
    let state_elements = value_heads * key_dim * value_dim;
    Ok((
        packed
            .narrow(0, 0, output_elements)?
            .reshape((1, sequence, value_heads, value_dim))?,
        packed
            .narrow(0, output_elements, state_elements)?
            .reshape((1, value_heads, key_dim, value_dim))?,
    ))
}

struct Qwen38DeltaNetSequenceOp {
    sequence: usize,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
}

impl CustomOp3 for Qwen38DeltaNetSequenceOp {
    fn name(&self) -> &'static str {
        "qwen38-deltanet-sequence"
    }

    /// The portable reference: the kernel's recurrence in F32, per value
    /// head and token: decay the state, recall with the normalized key,
    /// update with the beta-scaled delta, read out with the normalized,
    /// 1/sqrt(key_dim)-scaled query.
    fn cpu_fwd(
        &self,
        qkv: &CpuStorage,
        qkv_layout: &Layout,
        gates: &CpuStorage,
        gates_layout: &Layout,
        state: &CpuStorage,
        state_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        fn slice<'a>(
            storage: &'a CpuStorage,
            layout: &Layout,
            name: &str,
        ) -> candle_core::Result<&'a [f32]> {
            let CpuStorage::F32(values) = storage else {
                candle_core::bail!("{name} must use F32 storage")
            };
            let Some((start, end)) = layout.contiguous_offsets() else {
                candle_core::bail!("{name} must be contiguous")
            };
            Ok(&values[start..end])
        }
        let qkv = slice(qkv, qkv_layout, "mixed_qkv")?;
        let gates = slice(gates, gates_layout, "gates")?;
        let state = slice(state, state_layout, "initial_state")?;
        let (dk, dv, hv) = (self.key_dim, self.value_dim, self.value_heads);
        let repeats = hv / self.key_heads;
        let key_width = self.key_heads * dk;
        let conv_dim = 2 * key_width + hv * dv;
        let query_scale = (dk as f32).sqrt().recip();
        let output_elements = self.sequence * hv * dv;
        let mut packed = vec![0f32; output_elements + hv * dk * dv];
        let (outputs, final_state) = packed.split_at_mut(output_elements);
        final_state.copy_from_slice(state);
        let norm = |values: &[f32]| {
            (values.iter().map(|v| v * v).sum::<f32>() + 1e-6)
                .sqrt()
                .recip()
        };
        for (value_head, head_state) in final_state.chunks_exact_mut(dk * dv).enumerate() {
            let key_head = value_head / repeats;
            for t in 0..self.sequence {
                let row = &qkv[t * conv_dim..(t + 1) * conv_dim];
                let query = &row[key_head * dk..(key_head + 1) * dk];
                let key = &row[key_width + key_head * dk..key_width + (key_head + 1) * dk];
                let value =
                    &row[2 * key_width + value_head * dv..2 * key_width + (value_head + 1) * dv];
                let (query_norm, key_norm) = (norm(query), norm(key));
                let gate = &gates[(t * hv + value_head) * 2..][..2];
                let (decay, beta) = (gate[0].exp(), gate[1]);
                head_state.iter_mut().for_each(|s| *s *= decay);
                for (column, value) in value.iter().enumerate() {
                    let recalled: f32 = key
                        .iter()
                        .enumerate()
                        .map(|(i, k)| k * head_state[i * dv + column])
                        .sum();
                    let update = (value - recalled * key_norm) * beta * key_norm;
                    let mut output = 0f32;
                    for (i, (k, q)) in key.iter().zip(query).enumerate() {
                        let s = &mut head_state[i * dv + column];
                        *s = k.mul_add(update, *s);
                        output = q.mul_add(*s, output);
                    }
                    outputs[(t * hv + value_head) * dv + column] =
                        output * query_norm * query_scale;
                }
            }
        }
        let elements = packed.len();
        Ok((CpuStorage::F32(packed), Shape::from_dims(&[elements])))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        qkv: &candle_core::CudaStorage,
        qkv_layout: &Layout,
        gates: &candle_core::CudaStorage,
        gates_layout: &Layout,
        state: &candle_core::CudaStorage,
        state_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        fn contiguous_slice<'a>(
            storage: &'a CudaStorageSlice,
            layout: &Layout,
            name: &str,
        ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>>
        {
            let CudaStorageSlice::F32(slice) = storage else {
                candle_core::bail!("{name} must use F32 storage")
            };
            let Some((start, end)) = layout.contiguous_offsets() else {
                candle_core::bail!("{name} must be contiguous")
            };
            Ok(slice.slice(start..end))
        }

        let conv_dim = 2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim;
        // The kernel reads q and k rows as 16-byte vectors.
        if !qkv_layout.start_offset().is_multiple_of(4) || !conv_dim.is_multiple_of(4) {
            candle_core::bail!("the Qwen3.8 DeltaNet sequence kernel needs 16-byte aligned rows")
        }
        if [
            self.sequence,
            self.key_heads,
            self.value_heads,
            self.value_dim,
        ]
        .iter()
        .any(|v| *v > i32::MAX as usize)
        {
            candle_core::bail!("Qwen3.8 DeltaNet sequence geometry overflow")
        }
        let qkv_slice = contiguous_slice(&qkv.slice, qkv_layout, "mixed_qkv")?;
        let gates_slice = contiguous_slice(&gates.slice, gates_layout, "gates")?;
        let state_slice = contiguous_slice(&state.slice, state_layout, "initial_state")?;
        let device = qkv.device();
        let output_elements = self.sequence * self.value_heads * self.value_dim;
        let state_elements = self.value_heads * self.key_dim * self.value_dim;
        // SAFETY: the kernel writes every output and final-state element.
        let output = unsafe { device.alloc::<f32>(output_elements + state_elements)? };
        let function = device.get_or_load_custom_func(
            "qwen38_deltanet_sequence_f32",
            "izwi_qwen38_deltanet_decode",
            cuda_ptx::QWEN38,
        )?;
        let config = LaunchConfig {
            grid_dim: (
                (self.value_dim / QWEN38_DELTANET_SEQUENCE_COLUMNS) as u32,
                self.value_heads as u32,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = function.builder();
        builder.arg(&qkv_slice);
        builder.arg(&gates_slice);
        builder.arg(&state_slice);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            self.sequence as i32,
            self.key_heads as i32,
            self.value_heads as i32,
            self.value_dim as i32
        );
        // SAFETY: argument types and launch dimensions match the kernel;
        // the geometry was validated by `qwen38_deltanet_sequence`.
        unsafe { builder.launch(config) }.w()?;
        Ok((
            candle_core::CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            Shape::from_dims(&[output_elements + state_elements]),
        ))
    }
}

pub fn try_tiled_deltanet_recurrence(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial_state: &Tensor,
    tile_size: usize,
) -> Option<(Tensor, Tensor)> {
    if tile_size == 0 {
        return None;
    }
    let seq_len = deltanet_recurrence_sequence(queries, keys, values, g, beta, initial_state)?;
    let tile_size = tile_size.min(seq_len.max(1));
    if tile_size >= seq_len {
        return cuda_gated_delta_sequence(queries, keys, values, g, beta, initial_state, false);
    }

    let mut outputs = Vec::with_capacity(seq_len.div_ceil(tile_size));
    let mut state = initial_state.clone();
    for token_start in (0..seq_len).step_by(tile_size) {
        let token_count = tile_size.min(seq_len - token_start);
        let query_tile = queries.narrow(1, token_start, token_count).ok()?;
        let key_tile = keys.narrow(1, token_start, token_count).ok()?;
        let value_tile = values.narrow(1, token_start, token_count).ok()?;
        let g_tile = g.narrow(1, token_start, token_count).ok()?;
        let beta_tile = beta.narrow(1, token_start, token_count).ok()?;
        let (output, next_state) = cuda_gated_delta_sequence(
            &query_tile,
            &key_tile,
            &value_tile,
            &g_tile,
            &beta_tile,
            &state,
            false,
        )?;
        outputs.push(output);
        state = next_state;
    }
    let output_refs = outputs.iter().collect::<Vec<_>>();
    Some((Tensor::cat(&output_refs, 1).ok()?, state))
}

/// Chunked Gated DeltaNet prefill (FLA's `chunk_gated_delta_rule`, chunk
/// 64): the same inputs and result as [`try_tiled_deltanet_recurrence`], but
/// the tokens of a chunk are resolved together (a 64-row forward substitution
/// and small matmuls) instead of one after another, and each head's state is
/// split across value-column blocks. `None` when the inputs or the geometry
/// (key dim a multiple of 32 up to 256, value dim a multiple of 16) do not
/// fit; the caller keeps the sequential kernel.
pub fn try_chunked_deltanet_recurrence(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial_state: &Tensor,
) -> Option<(Tensor, Tensor)> {
    deltanet_recurrence_sequence(queries, keys, values, g, beta, initial_state)?;
    let (_, _, _, key_dim) = queries.dims4().ok()?;
    let (_, _, _, value_dim) = values.dims4().ok()?;
    if !chunked_deltanet_supported(key_dim, value_dim) {
        return None;
    }
    cuda_gated_delta_sequence(queries, keys, values, g, beta, initial_state, true)
}

/// Head geometry the chunked DeltaNet kernels cover.
pub fn chunked_deltanet_supported(key_dim: usize, value_dim: usize) -> bool {
    key_dim > 0
        && key_dim.is_multiple_of(32)
        && key_dim <= 256
        && value_dim > 0
        && value_dim.is_multiple_of(16)
}

/// Run the chunked DeltaNet kernels on `device` against the sequential kernel
/// over three chunks (the last partial) at the given head geometry: outputs
/// and the final state must agree to float rounding.
pub fn verify_chunked_deltanet(
    device: &candle_core::Device,
    heads: usize,
    key_dim: usize,
    value_dim: usize,
) -> std::result::Result<(), String> {
    const SEQUENCE: usize = 150;
    let fail = |error: candle_core::Error| error.to_string();
    let wave = |n: usize, seed: f32, scale: f32| {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.754_877_7).sin() * scale)
            .collect::<Vec<_>>()
    };
    let unit = |seed: f32| -> std::result::Result<Tensor, String> {
        let raw = Tensor::from_vec(
            wave(SEQUENCE * heads * key_dim, seed, 1.0),
            (1, SEQUENCE, heads, key_dim),
            device,
        )
        .map_err(fail)?;
        let norm = raw
            .sqr()
            .and_then(|x| x.sum_keepdim(3))
            .and_then(|x| x.sqrt())
            .map_err(fail)?;
        raw.broadcast_div(&norm).map_err(fail)
    };
    let queries = unit(0.0)?;
    let keys = unit(7.0)?;
    let values = Tensor::from_vec(
        wave(SEQUENCE * heads * value_dim, 3.0, 0.5),
        (1, SEQUENCE, heads, value_dim),
        device,
    )
    .map_err(fail)?;
    let g = Tensor::from_vec(
        wave(SEQUENCE * heads, 11.0, 0.25)
            .into_iter()
            .map(|x| -x.abs() - 0.01)
            .collect(),
        (1, SEQUENCE, heads),
        device,
    )
    .map_err(fail)?;
    let beta = Tensor::from_vec(
        wave(SEQUENCE * heads, 5.0, 0.45)
            .into_iter()
            .map(|x| 0.5 + x)
            .collect(),
        (1, SEQUENCE, heads),
        device,
    )
    .map_err(fail)?;
    let initial = Tensor::from_vec(
        wave(heads * key_dim * value_dim, 13.0, 0.1),
        (1, heads, key_dim, value_dim),
        device,
    )
    .map_err(fail)?;
    let chunked = try_chunked_deltanet_recurrence(&queries, &keys, &values, &g, &beta, &initial)
        .ok_or("the chunked DeltaNet kernels refused the probe")?;
    let sequential =
        cuda_gated_delta_sequence(&queries, &keys, &values, &g, &beta, &initial, false)
            .ok_or("the sequential DeltaNet kernel refused the probe")?;
    let host = |tensor: &Tensor| -> std::result::Result<Vec<f32>, String> {
        tensor
            .flatten_all()
            .and_then(|x| x.to_vec1::<f32>())
            .map_err(fail)
    };
    for (name, actual, expected) in [
        ("output", &chunked.0, &sequential.0),
        ("state", &chunked.1, &sequential.1),
    ] {
        let (actual, expected) = (host(actual)?, host(expected)?);
        let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
        let error = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| {
                if (a - e).is_finite() {
                    (a - e).abs()
                } else {
                    f32::INFINITY
                }
            })
            .fold(0f32, f32::max);
        if !error.is_finite() || error > 1e-4 * scale {
            return Err(format!(
                "chunked DeltaNet {name} differs from the sequential kernel by {error} (max |ref| {scale})"
            ));
        }
    }
    Ok(())
}

/// The sequence length of a DeltaNet recurrence the CUDA sequence kernels
/// accept: F32 CUDA tensors, batch 1, matching shapes.
fn deltanet_recurrence_sequence(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial_state: &Tensor,
) -> Option<usize> {
    if !cuda_tensor_pair_supported(queries, keys)
        || !cuda_tensor_pair_supported(queries, values)
        || !cuda_tensor_pair_supported(queries, g)
        || !cuda_tensor_pair_supported(queries, beta)
        || !cuda_tensor_pair_supported(queries, initial_state)
        || queries.dtype() != DType::F32
    {
        return None;
    }

    let (batch, seq_len, num_heads, head_k_dim) = queries.dims4().ok()?;
    let (k_batch, k_seq_len, k_num_heads, k_head_k_dim) = keys.dims4().ok()?;
    let (v_batch, v_seq_len, v_num_heads, v_head_dim) = values.dims4().ok()?;
    let (g_batch, g_seq_len, g_heads) = g.dims3().ok()?;
    let (b_batch, b_seq_len, b_heads) = beta.dims3().ok()?;
    let (s_batch, s_heads, s_head_k_dim, s_head_v_dim) = initial_state.dims4().ok()?;

    if batch != 1
        || k_batch != batch
        || v_batch != batch
        || g_batch != batch
        || b_batch != batch
        || s_batch != batch
    {
        return None;
    }
    if k_seq_len != seq_len || v_seq_len != seq_len || g_seq_len != seq_len || b_seq_len != seq_len
    {
        return None;
    }
    if k_num_heads != num_heads || v_num_heads != num_heads || g_heads != num_heads {
        return None;
    }
    if b_heads != num_heads || k_head_k_dim != head_k_dim || s_heads != num_heads {
        return None;
    }
    if s_head_k_dim != head_k_dim || s_head_v_dim != v_head_dim {
        return None;
    }
    Some(seq_len)
}

fn validate_cuda_paged_decode_metadata(
    metadata: &[u32],
    batch: usize,
    page_tokens: usize,
    max_blocks: usize,
    capacity_pages: usize,
) -> candle_core::Result<()> {
    let expected_metadata = batch
        .checked_mul(2_usize.checked_add(max_blocks).ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
        })?)
        .ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
        })?;
    if metadata.len() != expected_metadata {
        candle_core::bail!(
            "CUDA paged decode metadata has {} entries, expected {expected_metadata}",
            metadata.len()
        )
    }
    if batch == 0 || page_tokens == 0 || max_blocks == 0 || capacity_pages == 0 {
        candle_core::bail!("CUDA paged decode metadata has invalid empty geometry")
    }

    let table_start = batch.checked_mul(2).ok_or_else(|| {
        candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
    })?;
    for row in 0..batch {
        let context_len = metadata[row] as usize;
        let first_page_offset = metadata[batch + row] as usize;
        if context_len == 0 || first_page_offset >= page_tokens {
            candle_core::bail!("CUDA paged decode metadata row {row} has an invalid context")
        }
        let physical_tokens = context_len.checked_add(first_page_offset).ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged decode context overflow".to_string())
        })?;
        if physical_tokens > u32::MAX as usize {
            candle_core::bail!(
                "CUDA paged decode metadata row {row} exceeds the unsigned 32-bit token index ABI"
            )
        }
        let required_pages = physical_tokens.div_ceil(page_tokens);
        if required_pages == 0 || required_pages > max_blocks {
            candle_core::bail!("CUDA paged decode metadata row {row} has an incomplete block table")
        }
        let row_start = table_start
            .checked_add(row.checked_mul(max_blocks).ok_or_else(|| {
                candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
            })?)
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
            })?;
        let row_end = row_start.checked_add(required_pages).ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
        })?;
        if metadata[row_start..row_end]
            .iter()
            .any(|&page| page as usize >= capacity_pages)
        {
            candle_core::bail!(
                "CUDA paged decode metadata row {row} contains an out-of-bounds physical page"
            )
        }
    }
    Ok(())
}

// This is deliberately a conservative, compile-time routing policy until a
// CUDA certification runner can establish model- and GPU-specific thresholds.
const CUDA_PAGED_DECODE_SPLIT_THRESHOLD_TOKENS: usize = 2_048;
const CUDA_PAGED_DECODE_PARTITION_TOKENS: usize = 1_024;
const CUDA_PAGED_DECODE_MAX_PARTITIONS: usize = u16::MAX as usize;
const CUDA_PAGED_DECODE_MAX_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CudaPagedDecodeStrategy {
    OnePass,
    Partitioned { partitions: usize },
}

fn cuda_paged_decode_strategy(
    max_context_len: usize,
    batch: usize,
    query_heads: usize,
    value_dim: usize,
    tuning: Option<(usize, usize)>,
) -> candle_core::Result<CudaPagedDecodeStrategy> {
    let Some((split_threshold, partition_tokens)) = tuning else {
        return Ok(CudaPagedDecodeStrategy::OnePass);
    };
    if split_threshold == 0 || partition_tokens == 0 {
        candle_core::bail!("CUDA paged decode tuning contains a zero threshold")
    }
    if max_context_len <= split_threshold {
        return Ok(CudaPagedDecodeStrategy::OnePass);
    }
    let partitions = max_context_len.div_ceil(partition_tokens);
    if partitions > CUDA_PAGED_DECODE_MAX_PARTITIONS {
        candle_core::bail!(
            "CUDA paged decode requires {partitions} partitions, exceeding the kernel grid limit"
        )
    }
    let workspace_bytes = batch
        .checked_mul(query_heads)
        .and_then(|value| value.checked_mul(partitions))
        .and_then(|value| value.checked_mul(value_dim.checked_add(2)?))
        .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
        .unwrap_or(usize::MAX);
    if workspace_bytes > CUDA_PAGED_DECODE_MAX_WORKSPACE_BYTES {
        return Ok(CudaPagedDecodeStrategy::OnePass);
    }
    Ok(CudaPagedDecodeStrategy::Partitioned { partitions })
}

fn cuda_paged_decode_page_tokens_supported(page_tokens: usize) -> bool {
    matches!(page_tokens, 16 | 32 | 64)
}

pub(crate) fn paged_prefill_attention(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    metadata: &Tensor,
    sequences: usize,
    total_queries: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
    window_tokens: Option<u32>,
) -> candle_core::Result<Tensor> {
    let dense_kv = queries.dtype() == keys.dtype() && queries.dtype() == values.dtype();
    if keys.dtype() == DType::F8E4M3 || values.dtype() == DType::F8E4M3 {
        candle_core::bail!(
            "CUDA FP8 KV is disabled until scaled storage, scale accounting, and NVIDIA evidence are complete"
        )
    }
    if !queries.device().is_cuda()
        || queries.device().location() != keys.device().location()
        || queries.device().location() != values.device().location()
        || !dense_kv
        || !matches!(queries.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        candle_core::bail!(
            "CUDA paged prefill requires matching F32/F16/BF16 tensors on one CUDA device"
        )
    }
    let capacity_pages = keys.dims().first().copied().unwrap_or(0);
    let metadata_len = sequences
        .checked_mul(4_usize.checked_add(max_blocks).ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged prefill metadata overflow".to_string())
        })?)
        .ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged prefill metadata overflow".to_string())
        })?;
    if queries.dims() != [total_queries, query_heads, key_dim]
        || keys.dims().len() != 4
        || values.dims().len() != 4
        || keys.dims()[1..] != [page_tokens, kv_heads, key_dim]
        || values.dims()[0] != capacity_pages
        || values.dims()[1..] != [page_tokens, kv_heads, value_dim]
        || sequences == 0
        || total_queries == 0
        || query_heads == 0
        || kv_heads == 0
        || !query_heads.is_multiple_of(kv_heads)
        || page_tokens == 0
        || max_blocks == 0
        || key_dim == 0
        || key_dim > 512
        || value_dim == 0
        || value_dim > 512
        || capacity_pages == 0
        || metadata.device().location() != queries.device().location()
        || metadata.dtype() != DType::U32
        || metadata.dims() != [metadata_len]
        || !metadata.layout().is_contiguous()
        || !softmax_scale.is_finite()
        || softmax_scale <= 0.0
        || softcap.is_some_and(|value| !value.is_finite() || value <= 0.0)
        || window_tokens == Some(0)
    {
        candle_core::bail!("CUDA paged prefill received invalid tensor or attention geometry")
    }
    let geometry = [
        sequences,
        total_queries,
        query_heads,
        kv_heads,
        page_tokens,
        max_blocks,
        key_dim,
        value_dim,
        capacity_pages,
        metadata_len,
        window_tokens.unwrap_or(0) as usize,
        queries.elem_count(),
        keys.elem_count(),
        values.elem_count(),
    ];
    if geometry.iter().any(|&value| value > i32::MAX as usize) {
        candle_core::bail!("CUDA paged prefill exceeds the signed 32-bit kernel index ABI")
    }
    queries.contiguous()?.apply_op3_no_bwd(
        &keys.contiguous()?,
        &values.contiguous()?,
        &CudaPagedPrefillOp {
            metadata: metadata.clone(),
            sequences,
            total_queries,
            query_heads,
            kv_heads,
            page_tokens,
            max_blocks,
            key_dim,
            value_dim,
            capacity_pages,
            window_tokens: window_tokens.unwrap_or(0) as usize,
            softmax_scale,
            softcap,
        },
    )
}

pub(crate) fn paged_decode_attention(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    metadata: &Tensor,
    batch: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
    max_context_len: usize,
    partition_tuning: Option<(usize, usize)>,
) -> candle_core::Result<Tensor> {
    paged_decode_attention_with_graph(
        queries,
        keys,
        values,
        metadata,
        batch,
        query_heads,
        kv_heads,
        page_tokens,
        max_blocks,
        key_dim,
        value_dim,
        softmax_scale,
        softcap,
        max_context_len,
        partition_tuning,
        false,
        0,
    )
    .map(|(output, _)| output)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CudaPagedDecodeGraphOutcome {
    Disabled,
    Warmed,
    WarmedAfterEviction,
    Captured,
    Replayed,
    Backoff,
    EagerFallback,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_decode_attention_with_graph(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    metadata: &Tensor,
    batch: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
    max_context_len: usize,
    partition_tuning: Option<(usize, usize)>,
    _allow_graph: bool,
    _backing_generation: u64,
) -> candle_core::Result<(Tensor, CudaPagedDecodeGraphOutcome)> {
    let dense_kv = queries.dtype() == keys.dtype() && queries.dtype() == values.dtype();
    if keys.dtype() == DType::F8E4M3 || values.dtype() == DType::F8E4M3 {
        candle_core::bail!(
            "CUDA FP8 KV is disabled until scaled storage, scale accounting, and NVIDIA evidence are complete"
        )
    }
    if !queries.device().is_cuda()
        || queries.device().location() != keys.device().location()
        || queries.device().location() != values.device().location()
        || !dense_kv
        || !matches!(queries.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        candle_core::bail!(
            "CUDA paged decode requires matching F32/F16/BF16 tensors on one CUDA device"
        )
    }
    if queries.dims() != [batch, query_heads, key_dim]
        || keys.dims().len() != 4
        || values.dims().len() != 4
        || keys.dims()[1..] != [page_tokens, kv_heads, key_dim]
        || values.dims()[0] != keys.dims()[0]
        || values.dims()[1..] != [page_tokens, kv_heads, value_dim]
        || batch == 0
        || query_heads == 0
        || kv_heads == 0
        || !query_heads.is_multiple_of(kv_heads)
        || key_dim == 0
        || key_dim > 512
        || value_dim == 0
        || value_dim > 512
        || !cuda_paged_decode_page_tokens_supported(page_tokens)
        || max_blocks == 0
        || !softmax_scale.is_finite()
        || softmax_scale <= 0.0
        || softcap.is_some_and(|softcap| !softcap.is_finite() || softcap <= 0.0)
    {
        candle_core::bail!("CUDA paged decode received invalid tensor or attention geometry")
    }
    let capacity_pages = keys.dims()[0];
    let metadata_len = batch
        .checked_mul(2_usize.checked_add(max_blocks).ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
        })?)
        .ok_or_else(|| {
            candle_core::Error::Msg("CUDA paged decode metadata overflow".to_string())
        })?;
    if metadata.device().location() != queries.device().location()
        || metadata.dtype() != DType::U32
        || metadata.dims() != [metadata_len]
        || !metadata.layout().is_contiguous()
    {
        candle_core::bail!("CUDA paged decode metadata must be contiguous U32 on the query device")
    }
    if max_context_len == 0 {
        candle_core::bail!("CUDA paged decode requires a non-empty validated context")
    }
    let strategy = cuda_paged_decode_strategy(
        max_context_len,
        batch,
        query_heads,
        value_dim,
        partition_tuning,
    )?;
    let kernel_geometry = [
        batch,
        query_heads,
        kv_heads,
        page_tokens,
        max_blocks,
        key_dim,
        value_dim,
        capacity_pages,
        metadata_len,
        queries.elem_count(),
        keys.elem_count(),
        values.elem_count(),
    ];
    if kernel_geometry
        .iter()
        .any(|&value| value > i32::MAX as usize)
    {
        candle_core::bail!("CUDA paged decode exceeds the signed 32-bit kernel index ABI")
    }
    let queries = queries.contiguous()?;
    let keys = keys.contiguous()?;
    let values = values.contiguous()?;
    #[cfg(feature = "cuda")]
    let graph_outcome = {
        if _allow_graph && dense_kv && strategy == CudaPagedDecodeStrategy::OnePass {
            let (output, outcome) = try_cuda_paged_decode_graph(
                &queries,
                &keys,
                &values,
                metadata,
                batch,
                query_heads,
                kv_heads,
                page_tokens,
                max_blocks,
                key_dim,
                value_dim,
                capacity_pages,
                softmax_scale,
                softcap,
                _backing_generation,
            )?;
            if let Some(output) = output {
                return Ok((output, outcome));
            }
            outcome
        } else {
            CudaPagedDecodeGraphOutcome::Disabled
        }
    };
    #[cfg(not(feature = "cuda"))]
    let graph_outcome = CudaPagedDecodeGraphOutcome::Disabled;
    let output = queries.apply_op3_no_bwd(
        &keys,
        &values,
        &CudaPagedDecodeOp {
            metadata: metadata.clone(),
            batch,
            query_heads,
            kv_heads,
            page_tokens,
            max_blocks,
            key_dim,
            value_dim,
            capacity_pages,
            softmax_scale,
            softcap,
            strategy,
            partition_tokens: partition_tuning.map(|(_, tokens)| tokens).unwrap_or(0),
        },
    )?;
    Ok((output, graph_outcome))
}

#[cfg(feature = "cuda")]
const CUDA_PAGED_DECODE_GRAPH_BUCKETS: usize = 64;

#[cfg(feature = "cuda")]
const CUDA_PAGED_DECODE_GRAPH_FAILURE_BACKOFF: u8 = 8;

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CudaPagedDecodeGraphKey {
    queries_dtype: DType,
    keys_id: candle_core::TensorId,
    values_id: candle_core::TensorId,
    metadata_id: candle_core::TensorId,
    backing_generation: u64,
    batch: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    capacity_pages: usize,
    softmax_scale_bits: u32,
    softcap_bits: Option<u32>,
}

#[cfg(feature = "cuda")]
enum CudaPagedDecodeGraphState {
    Warm {
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        metadata: Tensor,
        output: Tensor,
    },
    Captured {
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        metadata: Tensor,
        output: Tensor,
        graph: candle_core::cuda_backend::cudarc::driver::CudaGraph,
    },
    Backoff {
        remaining_calls: u8,
    },
}

#[cfg(feature = "cuda")]
thread_local! {
    // cudarc graph objects are explicitly not thread safe. Keeping each graph
    // in the worker thread that captured it also makes capture mode and replay
    // ownership unambiguous.
    static CUDA_PAGED_DECODE_GRAPHS: RefCell<VecDeque<(CudaPagedDecodeGraphKey, CudaPagedDecodeGraphState)>> =
        const { RefCell::new(VecDeque::new()) };
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_paged_decode_graph_key(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    metadata: &Tensor,
    batch: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    capacity_pages: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
    backing_generation: u64,
) -> CudaPagedDecodeGraphKey {
    CudaPagedDecodeGraphKey {
        queries_dtype: queries.dtype(),
        keys_id: keys.id(),
        values_id: values.id(),
        metadata_id: metadata.id(),
        backing_generation,
        batch,
        query_heads,
        kv_heads,
        page_tokens,
        max_blocks,
        key_dim,
        value_dim,
        capacity_pages,
        softmax_scale_bits: softmax_scale.to_bits(),
        softcap_bits: softcap.map(f32::to_bits),
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn try_cuda_paged_decode_graph(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    metadata: &Tensor,
    batch: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    capacity_pages: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
    backing_generation: u64,
) -> candle_core::Result<(Option<Tensor>, CudaPagedDecodeGraphOutcome)> {
    use candle_core::cuda_backend::cudarc::driver::sys::{
        CUgraphInstantiate_flags, CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    };

    let key = cuda_paged_decode_graph_key(
        queries,
        keys,
        values,
        metadata,
        batch,
        query_heads,
        kv_heads,
        page_tokens,
        max_blocks,
        key_dim,
        value_dim,
        capacity_pages,
        softmax_scale,
        softcap,
        backing_generation,
    );
    CUDA_PAGED_DECODE_GRAPHS.with(|cache| {
        let mut cache = cache.borrow_mut();
        let Some(index) = cache.iter().position(|(candidate, _)| *candidate == key) else {
            let stable_queries = Tensor::zeros(queries.shape(), queries.dtype(), queries.device())?;
            let output = Tensor::zeros(
                (batch, query_heads, value_dim),
                queries.dtype(),
                queries.device(),
            )?;
            let evicted = cache.len() == CUDA_PAGED_DECODE_GRAPH_BUCKETS;
            if evicted {
                cache.pop_front();
            }
            cache.push_back((
                key,
                CudaPagedDecodeGraphState::Warm {
                    queries: stable_queries,
                    keys: keys.clone(),
                    values: values.clone(),
                    metadata: metadata.clone(),
                    output,
                },
            ));
            return Ok((
                None,
                if evicted {
                    CudaPagedDecodeGraphOutcome::WarmedAfterEviction
                } else {
                    CudaPagedDecodeGraphOutcome::Warmed
                },
            ));
        };

        let (_, state) = cache.remove(index).expect("located CUDA graph bucket");
        let result = match state {
            CudaPagedDecodeGraphState::Captured {
                queries: stable_queries,
                keys,
                values,
                metadata,
                output,
                graph,
            } => {
                if stable_queries.slice_set(queries, 0, 0).is_err() || graph.launch().is_err() {
                    cache.push_back((
                        key,
                        CudaPagedDecodeGraphState::Backoff {
                            remaining_calls: CUDA_PAGED_DECODE_GRAPH_FAILURE_BACKOFF,
                        },
                    ));
                    return Ok((None, CudaPagedDecodeGraphOutcome::EagerFallback));
                }
                // The graph writes into one static output buffer, so a clone
                // would alias it: a second same-shape decode on this layer in
                // the same step would overwrite this result before it is read.
                let result = output.copy();
                cache.push_back((
                    key,
                    CudaPagedDecodeGraphState::Captured {
                        queries: stable_queries,
                        keys,
                        values,
                        metadata,
                        output,
                        graph,
                    },
                ));
                (Some(result?), CudaPagedDecodeGraphOutcome::Replayed)
            }
            CudaPagedDecodeGraphState::Warm {
                queries: stable_queries,
                keys,
                values,
                metadata,
                output,
            } => {
                if stable_queries.slice_set(queries, 0, 0).is_err() {
                    cache.push_back((
                        key,
                        CudaPagedDecodeGraphState::Backoff {
                            remaining_calls: CUDA_PAGED_DECODE_GRAPH_FAILURE_BACKOFF,
                        },
                    ));
                    return Ok((None, CudaPagedDecodeGraphOutcome::EagerFallback));
                }
                let device = queries.device().as_cuda_device()?;
                let stream = device.cuda_stream();
                let _htod_cache = device.enable_cuda_graph_htod_cache();
                if stream
                    .begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                    .is_err()
                {
                    cache.push_back((
                        key,
                        CudaPagedDecodeGraphState::Backoff {
                            remaining_calls: CUDA_PAGED_DECODE_GRAPH_FAILURE_BACKOFF,
                        },
                    ));
                    return Ok((None, CudaPagedDecodeGraphOutcome::EagerFallback));
                }
                let captured_launch = launch_cuda_paged_decode_one_pass_into(
                    &stable_queries,
                    &keys,
                    &values,
                    &metadata,
                    &output,
                    batch,
                    query_heads,
                    kv_heads,
                    page_tokens,
                    max_blocks,
                    key_dim,
                    value_dim,
                    capacity_pages,
                    softmax_scale,
                    softcap,
                );
                let captured_graph = stream.end_capture(
                    CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                );
                let Ok(()) = captured_launch else {
                    cache.push_back((
                        key,
                        CudaPagedDecodeGraphState::Backoff {
                            remaining_calls: CUDA_PAGED_DECODE_GRAPH_FAILURE_BACKOFF,
                        },
                    ));
                    return Ok((None, CudaPagedDecodeGraphOutcome::EagerFallback));
                };
                let Ok(Some(graph)) = captured_graph else {
                    cache.push_back((
                        key,
                        CudaPagedDecodeGraphState::Backoff {
                            remaining_calls: CUDA_PAGED_DECODE_GRAPH_FAILURE_BACKOFF,
                        },
                    ));
                    return Ok((None, CudaPagedDecodeGraphOutcome::EagerFallback));
                };
                if graph.launch().is_err() {
                    cache.push_back((
                        key,
                        CudaPagedDecodeGraphState::Backoff {
                            remaining_calls: CUDA_PAGED_DECODE_GRAPH_FAILURE_BACKOFF,
                        },
                    ));
                    return Ok((None, CudaPagedDecodeGraphOutcome::EagerFallback));
                }
                // The graph writes into one static output buffer, so a clone
                // would alias it: a second same-shape decode on this layer in
                // the same step would overwrite this result before it is read.
                let result = output.copy();
                cache.push_back((
                    key,
                    CudaPagedDecodeGraphState::Captured {
                        queries: stable_queries,
                        keys,
                        values,
                        metadata,
                        output,
                        graph,
                    },
                ));
                (Some(result?), CudaPagedDecodeGraphOutcome::Captured)
            }
            CudaPagedDecodeGraphState::Backoff { remaining_calls } => {
                if remaining_calls > 1 {
                    cache.push_back((
                        key,
                        CudaPagedDecodeGraphState::Backoff {
                            remaining_calls: remaining_calls - 1,
                        },
                    ));
                }
                (None, CudaPagedDecodeGraphOutcome::Backoff)
            }
        };
        Ok(result)
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_cuda_paged_decode_one_pass_into(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    metadata: &Tensor,
    output: &Tensor,
    batch: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    capacity_pages: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
) -> candle_core::Result<()> {
    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

    let (query_storage, query_layout) = queries.storage_and_layout();
    let (key_storage, key_layout) = keys.storage_and_layout();
    let (value_storage, value_layout) = values.storage_and_layout();
    let (metadata_storage, metadata_layout) = metadata.storage_and_layout();
    let (output_storage, output_layout) = output.storage_and_layout();
    let candle_core::Storage::Cuda(query_storage) = &*query_storage else {
        candle_core::bail!("CUDA graph query storage is not CUDA")
    };
    let candle_core::Storage::Cuda(key_storage) = &*key_storage else {
        candle_core::bail!("CUDA graph key storage is not CUDA")
    };
    let candle_core::Storage::Cuda(value_storage) = &*value_storage else {
        candle_core::bail!("CUDA graph value storage is not CUDA")
    };
    let candle_core::Storage::Cuda(metadata_storage) = &*metadata_storage else {
        candle_core::bail!("CUDA graph metadata storage is not CUDA")
    };
    let candle_core::Storage::Cuda(output_storage) = &*output_storage else {
        candle_core::bail!("CUDA graph output storage is not CUDA")
    };
    let CudaStorageSlice::U32(metadata_slice) = &metadata_storage.slice else {
        candle_core::bail!("CUDA graph metadata storage is not U32")
    };
    let Some((metadata_start, metadata_end)) = metadata_layout.contiguous_offsets() else {
        candle_core::bail!("CUDA graph metadata must be contiguous")
    };
    let metadata_view = metadata_slice.slice(metadata_start..metadata_end);
    let blocks =
        u32::try_from(batch.checked_mul(query_heads).ok_or_else(|| {
            candle_core::Error::Msg("CUDA graph decode grid overflow".to_string())
        })?)
        .map_err(|_| candle_core::Error::Msg("CUDA graph decode grid overflow".to_string()))?;
    let config = LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
    };
    let device = query_storage.device();

    macro_rules! launch {
        ($variant:ident, $function_name:literal) => {{
            let CudaStorageSlice::$variant(query_slice) = &query_storage.slice else {
                candle_core::bail!("CUDA graph query dtype mismatch")
            };
            let CudaStorageSlice::$variant(key_slice) = &key_storage.slice else {
                candle_core::bail!("CUDA graph key dtype mismatch")
            };
            let CudaStorageSlice::$variant(value_slice) = &value_storage.slice else {
                candle_core::bail!("CUDA graph value dtype mismatch")
            };
            let CudaStorageSlice::$variant(output_slice) = &output_storage.slice else {
                candle_core::bail!("CUDA graph output dtype mismatch")
            };
            let Some((query_start, query_end)) = query_layout.contiguous_offsets() else {
                candle_core::bail!("CUDA graph queries must be contiguous")
            };
            let Some((key_start, key_end)) = key_layout.contiguous_offsets() else {
                candle_core::bail!("CUDA graph keys must be contiguous")
            };
            let Some((value_start, value_end)) = value_layout.contiguous_offsets() else {
                candle_core::bail!("CUDA graph values must be contiguous")
            };
            let Some((output_start, output_end)) = output_layout.contiguous_offsets() else {
                candle_core::bail!("CUDA graph output must be contiguous")
            };
            let query_view = query_slice.slice(query_start..query_end);
            let key_view = key_slice.slice(key_start..key_end);
            let value_view = value_slice.slice(value_start..value_end);
            let output_view = output_slice.slice(output_start..output_end);
            let function = device.get_or_load_custom_func(
                $function_name,
                "izwi_physical_state",
                cuda_ptx::PHYSICAL_STATE,
            )?;
            let mut builder = function.builder();
            builder.arg(&query_view);
            builder.arg(&key_view);
            builder.arg(&value_view);
            builder.arg(&metadata_view);
            builder.arg(&output_view);
            candle_core::builder_arg!(
                builder,
                batch as i32,
                query_heads as i32,
                kv_heads as i32,
                page_tokens as i32,
                max_blocks as i32,
                key_dim as i32,
                value_dim as i32,
                capacity_pages as i32,
                softmax_scale,
                softcap.unwrap_or(0.0)
            );
            // SAFETY: the same validated geometry used by the eager custom op
            // binds these stable buffers for the complete graph lifetime.
            unsafe { builder.launch(config) }.w()?;
        }};
    }

    match &query_storage.slice {
        CudaStorageSlice::F32(_) => launch!(F32, "physical_paged_decode_f32"),
        CudaStorageSlice::F16(_) => launch!(F16, "physical_paged_decode_f16"),
        CudaStorageSlice::BF16(_) => launch!(BF16, "physical_paged_decode_bf16"),
        _ => candle_core::bail!("CUDA graph decode requires F32/F16/BF16 storage"),
    }
    Ok(())
}

pub fn try_lfm_shortconv_ring_sequence(
    ring: &Tensor,
    input: &Tensor,
    weight: &Tensor,
    expected_cursor: u64,
    valid_length: u64,
) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(ring, input)
        || !cuda_tensor_pair_supported(ring, weight)
        || ring.dtype() != DType::F32
        || !ring.layout().is_contiguous()
        || !input.layout().is_contiguous()
        || !weight.layout().is_contiguous()
    {
        return None;
    }
    let (capacity, batch, hidden) = ring.dims3().ok()?;
    let (input_batch, input_hidden, steps) = input.dims3().ok()?;
    let (weight_hidden, weight_capacity) = weight.dims2().ok()?;
    if capacity == 0
        || batch == 0
        || hidden == 0
        || steps == 0
        || input_batch != batch
        || input_hidden != hidden
        || weight_hidden != hidden
        || weight_capacity != capacity
        || valid_length > capacity as u64
        || valid_length > expected_cursor
    {
        return None;
    }
    ring.apply_op3_no_bwd(
        input,
        weight,
        &CudaPhysicalRingShortConvOp {
            batch,
            hidden,
            steps,
            capacity,
            expected_cursor,
            valid_length,
        },
    )
    .ok()
}

pub fn try_lfm_shortconv_decode3(cache: &Tensor, bx: &Tensor, conv: &Tensor) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(cache, bx) || !cuda_tensor_pair_supported(cache, conv) {
        return None;
    }
    candle_lfm_shortconv_decode3(cache, bx, conv)
}

fn candle_lfm_shortconv_decode3(cache: &Tensor, bx: &Tensor, conv: &Tensor) -> Option<Tensor> {
    let (batch, hidden, cache_len) = cache.dims3().ok()?;
    let (input_batch, input_hidden, input_len) = bx.dims3().ok()?;
    if cache_len != 3
        || input_len != 1
        || batch != input_batch
        || hidden != input_hidden
        || conv.dims() != [hidden, 3]
        || cache.dtype() != bx.dtype()
        || cache.dtype() != conv.dtype()
        || cache.device().location() != bx.device().location()
        || cache.device().location() != conv.device().location()
    {
        return None;
    }
    let state = candle_lfm_shortconv_update3(cache, bx)?;
    state
        .broadcast_mul(&conv.unsqueeze(0).ok()?)
        .ok()?
        .sum_keepdim(2)
        .ok()
}

pub fn try_lfm_shortconv_update3(cache: &Tensor, bx: &Tensor) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(cache, bx) {
        return None;
    }
    candle_lfm_shortconv_update3(cache, bx)
}

fn candle_lfm_shortconv_update3(cache: &Tensor, bx: &Tensor) -> Option<Tensor> {
    let (batch, hidden, cache_len) = cache.dims3().ok()?;
    let (input_batch, input_hidden, input_len) = bx.dims3().ok()?;
    if cache_len != 3
        || input_len != 1
        || batch != input_batch
        || hidden != input_hidden
        || cache.dtype() != bx.dtype()
        || cache.device().location() != bx.device().location()
    {
        return None;
    }
    Tensor::cat(&[&cache.narrow(2, 1, 2).ok()?, bx], 2).ok()
}

pub fn try_lfm_shortconv_sequence3(bx: &Tensor, conv: &Tensor) -> Option<Tensor> {
    if !cuda_tensor_pair_supported(bx, conv) {
        return None;
    }
    candle_lfm_shortconv_sequence3(bx, conv)
}

fn candle_lfm_shortconv_sequence3(bx: &Tensor, conv: &Tensor) -> Option<Tensor> {
    let (batch, hidden, sequence) = bx.dims3().ok()?;
    if sequence == 0
        || conv.dims() != [hidden, 3]
        || bx.dtype() != conv.dtype()
        || bx.device().location() != conv.device().location()
    {
        return None;
    }
    let zeros = Tensor::zeros((batch, hidden, 2), bx.dtype(), bx.device()).ok()?;
    let padded = Tensor::cat(&[&zeros, bx], 2).ok()?;
    let weights = conv.reshape((1, hidden, 3, 1)).ok()?;
    let windows = Tensor::stack(
        &[
            &padded.narrow(2, 0, sequence).ok()?,
            &padded.narrow(2, 1, sequence).ok()?,
            &padded.narrow(2, 2, sequence).ok()?,
        ],
        2,
    )
    .ok()?;
    windows.broadcast_mul(&weights).ok()?.sum(2).ok()
}

fn cuda_tensor_supported(tensor: &Tensor) -> bool {
    cuda_kernels_compiled() && tensor.device().is_cuda()
}

fn cuda_tensor_pair_supported(lhs: &Tensor, rhs: &Tensor) -> bool {
    cuda_tensor_supported(lhs)
        && lhs.device().same_device(rhs.device())
        && lhs.dtype() == rhs.dtype()
}

fn cuda_gated_delta_sequence(
    queries: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    initial_state: &Tensor,
    chunked: bool,
) -> Option<(Tensor, Tensor)> {
    let (batch, sequence, heads, key_dim) = queries.dims4().ok()?;
    let (key_batch, key_sequence, key_heads, key_width) = keys.dims4().ok()?;
    let (value_batch, value_sequence, value_heads, value_dim) = values.dims4().ok()?;
    let (g_batch, g_sequence, g_heads) = g.dims3().ok()?;
    let (beta_batch, beta_sequence, beta_heads) = beta.dims3().ok()?;
    let (state_batch, state_heads, state_key_dim, state_value_dim) = initial_state.dims4().ok()?;
    if sequence == 0 || heads == 0 || key_dim == 0 || value_dim == 0 {
        return None;
    }
    if (key_batch, key_sequence, key_heads, key_width) != (batch, sequence, heads, key_dim)
        || (value_batch, value_sequence, value_heads) != (batch, sequence, heads)
        || (g_batch, g_sequence, g_heads) != (batch, sequence, heads)
        || (beta_batch, beta_sequence, beta_heads) != (batch, sequence, heads)
        || (state_batch, state_heads, state_key_dim, state_value_dim)
            != (batch, heads, key_dim, value_dim)
    {
        return None;
    }

    let qkv = Tensor::cat(&[queries, keys, values], D::Minus1)
        .ok()?
        .contiguous()
        .ok()?;
    let gates = Tensor::cat(
        &[
            &g.unsqueeze(D::Minus1).ok()?,
            &beta.unsqueeze(D::Minus1).ok()?,
        ],
        D::Minus1,
    )
    .ok()?
    .contiguous()
    .ok()?;
    let initial_state = initial_state.contiguous().ok()?;
    let packed = qkv
        .apply_op3_no_bwd(
            &gates,
            &initial_state,
            &CudaGatedDeltaSequenceOp {
                batch,
                sequence,
                heads,
                key_dim,
                value_dim,
                chunked,
            },
        )
        .ok()?;

    let output_elements = batch * sequence * heads * value_dim;
    let state_elements = batch * heads * key_dim * value_dim;
    let outputs = packed
        .narrow(0, 0, output_elements)
        .ok()?
        .reshape((batch, sequence, heads, value_dim))
        .ok()?;
    let next_state = packed
        .narrow(0, output_elements, state_elements)
        .ok()?
        .reshape((batch, heads, key_dim, value_dim))
        .ok()?;
    Some((outputs, next_state))
}

struct CudaCausalConvSequenceOp {
    conv_dim: usize,
    sequence: usize,
    kernel_size: usize,
}

struct CudaQwen38CausalConvDecodeOp {
    conv_dim: usize,
}

#[derive(Debug, Clone, Copy)]
struct CudaQwen38SiluMulDecodeOp;

#[derive(Debug, Clone, Copy)]
struct CudaQwen38L2NormDecodeOp {
    rows: usize,
    hidden_dim: usize,
    eps: f32,
}

#[derive(Debug, Clone, Copy)]
struct CudaQwen38GatedRmsNormDecodeOp {
    rows: usize,
    hidden_dim: usize,
    eps: f32,
}

impl CustomOp2 for CudaQwen38SiluMulDecodeOp {
    fn name(&self) -> &'static str {
        "qwen38-silu-mul-decode"
    }

    fn cpu_fwd(
        &self,
        _gate: &CpuStorage,
        _gate_layout: &Layout,
        _up: &CpuStorage,
        _up_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("Qwen3.8 CUDA SiLU-mul decode has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        gate: &candle_core::CudaStorage,
        gate_layout: &Layout,
        up: &candle_core::CudaStorage,
        up_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        epilogues::silu(gate, gate_layout, up, up_layout)
    }
}

impl CustomOp1 for CudaQwen38L2NormDecodeOp {
    fn name(&self) -> &'static str {
        "qwen38-l2-norm-decode"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("Qwen3.8 CUDA L2 norm decode has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        input: &candle_core::CudaStorage,
        input_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        epilogues::l2(input, input_layout, self.rows, self.hidden_dim, self.eps)
    }
}

impl CustomOp3 for CudaQwen38GatedRmsNormDecodeOp {
    fn name(&self) -> &'static str {
        "qwen38-gated-rms-norm-decode"
    }

    fn cpu_fwd(
        &self,
        _hidden: &CpuStorage,
        _hidden_layout: &Layout,
        _gate: &CpuStorage,
        _gate_layout: &Layout,
        _weight: &CpuStorage,
        _weight_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("Qwen3.8 CUDA gated RMSNorm decode has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        hidden: &candle_core::CudaStorage,
        hidden_layout: &Layout,
        gate: &candle_core::CudaStorage,
        gate_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        epilogues::rms(
            hidden,
            hidden_layout,
            gate,
            gate_layout,
            weight,
            weight_layout,
            self.rows,
            self.hidden_dim,
            self.eps,
        )
    }
}

impl CustomOp3 for CudaQwen38CausalConvDecodeOp {
    fn name(&self) -> &'static str {
        "qwen38-causal-conv-decode"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _weight: &CpuStorage,
        _weight_layout: &Layout,
        _history: &CpuStorage,
        _history_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("Qwen3.8 CUDA decode convolution has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        input: &candle_core::CudaStorage,
        input_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
        history: &candle_core::CudaStorage,
        history_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{
            CudaSlice, CudaView, LaunchConfig, PushKernelArg,
        };
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        fn contiguous<'a, T>(
            slice: &'a CudaSlice<T>,
            layout: &Layout,
            name: &str,
        ) -> candle_core::Result<CudaView<'a, T>> {
            let Some((start, end)) = layout.contiguous_offsets() else {
                candle_core::bail!("{name} must be contiguous")
            };
            Ok(slice.slice(start..end))
        }

        let (CudaStorageSlice::F32(weight_slice), CudaStorageSlice::F32(history_slice)) =
            (&weight.slice, &history.slice)
        else {
            candle_core::bail!("Qwen3.8 decode convolution weight and history must be F32")
        };
        let weight_slice = contiguous(weight_slice, weight_layout, "weight")?;
        let history_slice = contiguous(history_slice, history_layout, "history")?;
        let total_elements = self.conv_dim.checked_mul(4).ok_or_else(|| {
            candle_core::Error::Msg("Qwen3.8 CUDA decode convolution overflow".to_string())
        })?;
        if total_elements > i32::MAX as usize {
            candle_core::bail!("Qwen3.8 CUDA decode convolution tensor is too large")
        }
        let device = input.device();
        // SAFETY: the custom kernel writes every element before the storage is observed.
        let output = unsafe { device.alloc::<f32>(total_elements)? };
        let config = LaunchConfig::for_num_elems(total_elements as u32);
        macro_rules! launch {
            ($slice:expr, $name:literal) => {{
                let input_slice = contiguous($slice, input_layout, "input")?;
                let function = device.get_or_load_custom_func(
                    $name,
                    "izwi_qwen38_causal_conv_decode",
                    cuda_ptx::QWEN38,
                )?;
                let mut builder = function.builder();
                builder.arg(&input_slice);
                builder.arg(&weight_slice);
                builder.arg(&history_slice);
                builder.arg(&output);
                candle_core::builder_arg!(builder, self.conv_dim as i32);
                // SAFETY: argument types and element bounds match the CUDA kernel signature.
                unsafe { builder.launch(config) }.w()?;
            }};
        }
        match &input.slice {
            CudaStorageSlice::F32(slice) => launch!(slice, "qwen38_causal_conv_decode_f32"),
            CudaStorageSlice::BF16(slice) => launch!(slice, "qwen38_causal_conv_decode_bf16"),
            CudaStorageSlice::F16(slice) => launch!(slice, "qwen38_causal_conv_decode_f16"),
            _ => candle_core::bail!("Qwen3.8 decode convolution input must be F32, BF16 or F16"),
        }

        Ok((
            candle_core::CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            Shape::from_dims(&[total_elements]),
        ))
    }
}

impl CustomOp3 for CudaCausalConvSequenceOp {
    fn name(&self) -> &'static str {
        "qwen35-causal-conv-sequence"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _weight: &CpuStorage,
        _weight_layout: &Layout,
        _history: &CpuStorage,
        _history_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("Qwen3.5 CUDA causal convolution has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        input: &candle_core::CudaStorage,
        input_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
        history: &candle_core::CudaStorage,
        history_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        fn contiguous_slice<'a>(
            storage: &'a CudaStorageSlice,
            layout: &Layout,
            name: &str,
        ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>>
        {
            let CudaStorageSlice::F32(slice) = storage else {
                candle_core::bail!("{name} must use F32 storage")
            };
            let Some((start, end)) = layout.contiguous_offsets() else {
                candle_core::bail!("{name} must be contiguous")
            };
            Ok(slice.slice(start..end))
        }

        let input_slice = contiguous_slice(&input.slice, input_layout, "input")?;
        let weight_slice = contiguous_slice(&weight.slice, weight_layout, "weight")?;
        let history_slice = contiguous_slice(&history.slice, history_layout, "history")?;
        let output_elements = self.sequence.checked_mul(self.conv_dim).ok_or_else(|| {
            candle_core::Error::Msg("Qwen3.5 CUDA convolution output overflow".to_string())
        })?;
        let state_elements = (self.kernel_size - 1)
            .checked_mul(self.conv_dim)
            .ok_or_else(|| {
                candle_core::Error::Msg("Qwen3.5 CUDA convolution state overflow".to_string())
            })?;
        let total_elements = output_elements.checked_add(state_elements).ok_or_else(|| {
            candle_core::Error::Msg("Qwen3.5 CUDA convolution allocation overflow".to_string())
        })?;
        if total_elements > i32::MAX as usize {
            candle_core::bail!("Qwen3.5 CUDA convolution tensor is too large")
        }
        let device = input.device();
        // SAFETY: the custom kernel writes every element before the storage is observed.
        let output = unsafe { device.alloc::<f32>(total_elements)? };
        let function = device.get_or_load_custom_func(
            "qwen35_causal_conv_sequence_f32",
            "izwi_qwen35_causal_conv_sequence",
            cuda_ptx::QWEN35,
        )?;
        let config = LaunchConfig::for_num_elems(total_elements as u32);
        let mut builder = function.builder();
        builder.arg(&input_slice);
        builder.arg(&weight_slice);
        builder.arg(&history_slice);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            self.conv_dim as i32,
            self.sequence as i32,
            self.kernel_size as i32,
            output_elements as i32,
            total_elements as i32
        );
        // SAFETY: argument types and element bounds match the CUDA kernel signature.
        unsafe { builder.launch(config) }.w()?;

        Ok((
            candle_core::CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            Shape::from_dims(&[total_elements]),
        ))
    }
}

struct CudaGatedDeltaSequenceOp {
    batch: usize,
    sequence: usize,
    heads: usize,
    key_dim: usize,
    value_dim: usize,
    /// The chunked kernels (batch 1) rather than the sequential one.
    chunked: bool,
}

struct CudaQwen38DeltaNetDecodeOp {
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
}

impl CustomOp3 for CudaQwen38DeltaNetDecodeOp {
    fn name(&self) -> &'static str {
        "qwen38-deltanet-decode"
    }

    fn cpu_fwd(
        &self,
        _mixed_qkv: &CpuStorage,
        _mixed_qkv_layout: &Layout,
        _gates: &CpuStorage,
        _gates_layout: &Layout,
        _state: &CpuStorage,
        _state_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("Qwen3.8 CUDA DeltaNet decode has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        mixed_qkv: &candle_core::CudaStorage,
        mixed_qkv_layout: &Layout,
        gates: &candle_core::CudaStorage,
        gates_layout: &Layout,
        state: &candle_core::CudaStorage,
        state_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        fn contiguous_slice<'a>(
            storage: &'a CudaStorageSlice,
            layout: &Layout,
            name: &str,
        ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>>
        {
            let CudaStorageSlice::F32(slice) = storage else {
                candle_core::bail!("{name} must use F32 storage")
            };
            let Some((start, end)) = layout.contiguous_offsets() else {
                candle_core::bail!("{name} must be contiguous")
            };
            Ok(slice.slice(start..end))
        }

        let mixed_qkv_slice = contiguous_slice(&mixed_qkv.slice, mixed_qkv_layout, "mixed_qkv")?;
        let gates_slice = contiguous_slice(&gates.slice, gates_layout, "gates")?;
        let state_slice = contiguous_slice(&state.slice, state_layout, "initial_state")?;
        let device = mixed_qkv.device();
        let output_elements = self.value_heads * self.value_dim;
        let state_elements = self.value_heads * self.key_dim * self.value_dim;
        // SAFETY: every output and next-state element is written by the kernel.
        let output = unsafe { device.alloc::<f32>(output_elements + state_elements)? };
        let function = device.get_or_load_custom_func(
            "qwen38_deltanet_decode_f32",
            "izwi_qwen38_deltanet_decode",
            cuda_ptx::QWEN38,
        )?;
        let block_size = self.value_dim.next_power_of_two().clamp(32, 256) as u32;
        let config = LaunchConfig {
            grid_dim: (self.value_heads as u32, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = function.builder();
        builder.arg(&mixed_qkv_slice);
        builder.arg(&gates_slice);
        builder.arg(&state_slice);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            self.key_heads as i32,
            self.value_heads as i32,
            self.key_dim as i32,
            self.value_dim as i32
        );
        // SAFETY: argument types and launch dimensions match the CUDA symbol.
        unsafe { builder.launch(config) }.w()?;

        Ok((
            candle_core::CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            Shape::from_dims(&[output_elements + state_elements]),
        ))
    }
}

impl CudaGatedDeltaSequenceOp {
    /// The chunked pair: per-chunk gamma, A and P for every chunk at once,
    /// then the in-order scan over chunks (see `qwen35.cu`).
    #[cfg(feature = "cuda")]
    fn launch_chunked(
        &self,
        device: &candle_core::CudaDevice,
        qkv: &candle_core::cuda_backend::cudarc::driver::CudaView<'_, f32>,
        gates: &candle_core::cuda_backend::cudarc::driver::CudaView<'_, f32>,
        state: &candle_core::cuda_backend::cudarc::driver::CudaView<'_, f32>,
        output: &candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    ) -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        const CHUNK: usize = 64;
        const COLUMNS: usize = 16;
        if self.batch != 1 || !chunked_deltanet_supported(self.key_dim, self.value_dim) {
            candle_core::bail!("the chunked DeltaNet kernels take batch 1 and a supported geometry")
        }
        let chunks = self.sequence.div_ceil(CHUNK);
        let chunk_heads = chunks * self.heads;
        // SAFETY: the prepare kernel writes every element of all three
        // buffers before the scan kernel reads them.
        let gamma = unsafe { device.alloc::<f32>(chunk_heads * CHUNK)? };
        let a = unsafe { device.alloc::<f32>(chunk_heads * CHUNK * CHUNK)? };
        let p = unsafe { device.alloc::<f32>(chunk_heads * CHUNK * CHUNK)? };
        let (sequence, heads, key_dim, value_dim) = (
            self.sequence as i32,
            self.heads as i32,
            self.key_dim as i32,
            self.value_dim as i32,
        );

        let prepare = device.get_or_load_custom_func(
            "qwen35_gated_delta_chunk_prepare_f32",
            "izwi_qwen35_gated_delta_sequence",
            cuda_ptx::QWEN35,
        )?;
        let mut builder = prepare.builder();
        builder.arg(qkv);
        builder.arg(gates);
        builder.arg(&gamma);
        builder.arg(&a);
        builder.arg(&p);
        candle_core::builder_arg!(builder, sequence, heads, key_dim, value_dim);
        let config = LaunchConfig {
            grid_dim: (chunks as u32, self.heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and launch dimensions match the kernel.
        unsafe { builder.launch(config) }.w()?;

        let scan = device.get_or_load_custom_func(
            "qwen35_gated_delta_chunk_scan_f32",
            "izwi_qwen35_gated_delta_sequence",
            cuda_ptx::QWEN35,
        )?;
        let mut builder = scan.builder();
        builder.arg(qkv);
        builder.arg(gates);
        builder.arg(state);
        builder.arg(&gamma);
        builder.arg(&a);
        builder.arg(&p);
        builder.arg(output);
        candle_core::builder_arg!(builder, sequence, heads, key_dim, value_dim);
        let config = LaunchConfig {
            grid_dim: (self.heads as u32, (self.value_dim / COLUMNS) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument types and launch dimensions match the kernel; the
        // scan is queued after the prepare kernel on the same stream.
        unsafe { builder.launch(config) }.w()?;
        Ok(())
    }
}

impl CustomOp3 for CudaGatedDeltaSequenceOp {
    fn name(&self) -> &'static str {
        "qwen35-gated-delta-sequence"
    }

    fn cpu_fwd(
        &self,
        _qkv: &CpuStorage,
        _qkv_layout: &Layout,
        _gates: &CpuStorage,
        _gates_layout: &Layout,
        _state: &CpuStorage,
        _state_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("Qwen3.5 CUDA recurrence has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        qkv: &candle_core::CudaStorage,
        qkv_layout: &Layout,
        gates: &candle_core::CudaStorage,
        gates_layout: &Layout,
        state: &candle_core::CudaStorage,
        state_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        fn contiguous_slice<'a>(
            storage: &'a CudaStorageSlice,
            layout: &Layout,
            name: &str,
        ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>>
        {
            let CudaStorageSlice::F32(slice) = storage else {
                candle_core::bail!("{name} must use F32 storage")
            };
            let Some((start, end)) = layout.contiguous_offsets() else {
                candle_core::bail!("{name} must be contiguous")
            };
            Ok(slice.slice(start..end))
        }

        let qkv_slice = contiguous_slice(&qkv.slice, qkv_layout, "qkv")?;
        let gates_slice = contiguous_slice(&gates.slice, gates_layout, "gates")?;
        let state_slice = contiguous_slice(&state.slice, state_layout, "initial_state")?;
        let device = qkv.device();
        let output_elements = self.batch * self.sequence * self.heads * self.value_dim;
        let state_elements = self.batch * self.heads * self.key_dim * self.value_dim;
        // SAFETY: the custom kernel writes every element before the storage is observed.
        let output = unsafe { device.alloc::<f32>(output_elements + state_elements)? };
        if self.chunked {
            self.launch_chunked(device, &qkv_slice, &gates_slice, &state_slice, &output)?;
            return Ok((
                candle_core::CudaStorage {
                    slice: CudaStorageSlice::F32(output),
                    device: device.clone(),
                },
                Shape::from_dims(&[output_elements + state_elements]),
            ));
        }
        let function = device.get_or_load_custom_func(
            "qwen35_gated_delta_sequence_f32",
            "izwi_qwen35_gated_delta_sequence",
            cuda_ptx::QWEN35,
        )?;
        let block_size = self.value_dim.next_power_of_two().clamp(32, 256) as u32;
        let config = LaunchConfig {
            grid_dim: ((self.batch * self.heads) as u32, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = function.builder();
        builder.arg(&qkv_slice);
        builder.arg(&gates_slice);
        builder.arg(&state_slice);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            self.batch as i32,
            self.sequence as i32,
            self.heads as i32,
            self.key_dim as i32,
            self.value_dim as i32
        );
        // SAFETY: argument types and launch dimensions match the CUDA kernel signature.
        unsafe { builder.launch(config) }.w()?;

        Ok((
            candle_core::CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            Shape::from_dims(&[output_elements + state_elements]),
        ))
    }
}

struct CudaPagedDecodeOp {
    metadata: Tensor,
    batch: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    capacity_pages: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
    strategy: CudaPagedDecodeStrategy,
    partition_tokens: usize,
}

struct CudaPagedPrefillOp {
    metadata: Tensor,
    sequences: usize,
    total_queries: usize,
    query_heads: usize,
    kv_heads: usize,
    page_tokens: usize,
    max_blocks: usize,
    key_dim: usize,
    value_dim: usize,
    capacity_pages: usize,
    window_tokens: usize,
    softmax_scale: f32,
    softcap: Option<f32>,
}

struct CudaPhysicalRingShortConvOp {
    batch: usize,
    hidden: usize,
    steps: usize,
    capacity: usize,
    expected_cursor: u64,
    valid_length: u64,
}

impl CustomOp3 for CudaPhysicalRingShortConvOp {
    fn name(&self) -> &'static str {
        "physical-ring-shortconv"
    }

    fn cpu_fwd(
        &self,
        _ring: &CpuStorage,
        _ring_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _weight: &CpuStorage,
        _weight_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("physical CUDA ring ShortConv has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        ring: &candle_core::CudaStorage,
        ring_layout: &Layout,
        input: &candle_core::CudaStorage,
        input_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        fn contiguous_f32<'a>(
            storage: &'a CudaStorageSlice,
            layout: &Layout,
            name: &str,
        ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>>
        {
            let CudaStorageSlice::F32(slice) = storage else {
                candle_core::bail!("{name} must use F32 storage")
            };
            let Some((start, end)) = layout.contiguous_offsets() else {
                candle_core::bail!("{name} must be contiguous")
            };
            Ok(slice.slice(start..end))
        }

        let device = ring.device();
        let ring = contiguous_f32(&ring.slice, ring_layout, "physical ShortConv ring")?;
        let input = contiguous_f32(&input.slice, input_layout, "physical ShortConv input")?;
        let weight = contiguous_f32(&weight.slice, weight_layout, "physical ShortConv weight")?;
        let output_elements = self
            .batch
            .checked_mul(self.hidden)
            .and_then(|value| value.checked_mul(self.steps))
            .ok_or_else(|| {
                candle_core::Error::Msg("physical CUDA ShortConv output overflow".to_string())
            })?;
        let output_elements_i32 = i32::try_from(output_elements).map_err(|_| {
            candle_core::Error::Msg("physical CUDA ShortConv output is too large".to_string())
        })?;
        // SAFETY: the custom kernel writes every output element before the
        // returned storage is observed.
        let output = unsafe { device.alloc::<f32>(output_elements)? };
        let function = device.get_or_load_custom_func(
            "physical_ring_shortconv_f32",
            "izwi_physical_state",
            cuda_ptx::PHYSICAL_STATE,
        )?;
        let config = LaunchConfig::for_num_elems(output_elements as u32);
        let mut builder = function.builder();
        builder.arg(&ring);
        builder.arg(&input);
        builder.arg(&weight);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            self.batch as i32,
            self.hidden as i32,
            self.steps as i32,
            self.capacity as i32,
            self.expected_cursor,
            self.valid_length,
            output_elements_i32
        );
        // SAFETY: argument types and element bounds match the CUDA kernel
        // signature and the validated physical-ring geometry.
        unsafe { builder.launch(config) }.w()?;
        Ok((
            candle_core::CudaStorage {
                slice: CudaStorageSlice::F32(output),
                device: device.clone(),
            },
            Shape::from_dims(&[self.batch, self.hidden, self.steps]),
        ))
    }
}

impl CustomOp3 for CudaPagedPrefillOp {
    fn name(&self) -> &'static str {
        "physical-paged-prefill"
    }

    fn cpu_fwd(
        &self,
        _queries: &CpuStorage,
        _queries_layout: &Layout,
        _keys: &CpuStorage,
        _keys_layout: &Layout,
        _values: &CpuStorage,
        _values_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("physical CUDA paged prefill has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        queries: &candle_core::CudaStorage,
        queries_layout: &Layout,
        keys: &candle_core::CudaStorage,
        keys_layout: &Layout,
        values: &candle_core::CudaStorage,
        values_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        let device = queries.device();
        let (metadata_storage, metadata_layout) = self.metadata.storage_and_layout();
        let candle_core::Storage::Cuda(metadata_storage) = &*metadata_storage else {
            candle_core::bail!("CUDA paged prefill metadata storage is not CUDA")
        };
        let CudaStorageSlice::U32(metadata_slice) = &metadata_storage.slice else {
            candle_core::bail!("CUDA paged prefill metadata storage is not U32")
        };
        let Some((metadata_start, metadata_end)) = metadata_layout.contiguous_offsets() else {
            candle_core::bail!("CUDA paged prefill metadata must be contiguous")
        };
        let metadata = metadata_slice.slice(metadata_start..metadata_end);
        let output_elements = self
            .total_queries
            .checked_mul(self.query_heads)
            .and_then(|value| value.checked_mul(self.value_dim))
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA paged prefill output overflow".to_string())
            })?;
        let blocks = self
            .total_queries
            .checked_mul(self.query_heads)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA paged prefill grid overflow".to_string())
            })?;
        let config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
        };

        macro_rules! launch {
            ($query_variant:ident, $kv_variant:ident, $ty:ty, $function_name:literal) => {{
                let CudaStorageSlice::$query_variant(query_slice) = &queries.slice else {
                    candle_core::bail!("CUDA paged prefill query storage dtype mismatch")
                };
                let CudaStorageSlice::$kv_variant(key_slice) = &keys.slice else {
                    candle_core::bail!("CUDA paged prefill key storage dtype mismatch")
                };
                let CudaStorageSlice::$kv_variant(value_slice) = &values.slice else {
                    candle_core::bail!("CUDA paged prefill value storage dtype mismatch")
                };
                let Some((query_start, query_end)) = queries_layout.contiguous_offsets() else {
                    candle_core::bail!("CUDA paged prefill queries must be contiguous")
                };
                let Some((key_start, key_end)) = keys_layout.contiguous_offsets() else {
                    candle_core::bail!("CUDA paged prefill keys must be contiguous")
                };
                let Some((value_start, value_end)) = values_layout.contiguous_offsets() else {
                    candle_core::bail!("CUDA paged prefill values must be contiguous")
                };
                let query_view = query_slice.slice(query_start..query_end);
                let key_view = key_slice.slice(key_start..key_end);
                let value_view = value_slice.slice(value_start..value_end);
                // SAFETY: the kernel initializes every output element for the
                // validated compact metadata and tensor geometry.
                let output = unsafe { device.alloc::<$ty>(output_elements)? };
                let function = device.get_or_load_custom_func(
                    $function_name,
                    "izwi_physical_state",
                    cuda_ptx::PHYSICAL_STATE,
                )?;
                let mut builder = function.builder();
                builder.arg(&query_view);
                builder.arg(&key_view);
                builder.arg(&value_view);
                builder.arg(&metadata);
                builder.arg(&output);
                candle_core::builder_arg!(
                    builder,
                    self.sequences as i32,
                    self.total_queries as i32,
                    self.query_heads as i32,
                    self.kv_heads as i32,
                    self.page_tokens as i32,
                    self.max_blocks as i32,
                    self.key_dim as i32,
                    self.value_dim as i32,
                    self.capacity_pages as i32,
                    self.window_tokens as i32,
                    self.softmax_scale,
                    self.softcap.unwrap_or(0.0)
                );
                // SAFETY: arguments and launch dimensions match the validated
                // native paged-prefill kernel ABI.
                unsafe { builder.launch(config) }.w()?;
                candle_core::CudaStorage {
                    slice: CudaStorageSlice::$query_variant(output),
                    device: device.clone(),
                }
            }};
        }

        let output = match (&queries.slice, &keys.slice, &values.slice) {
            (CudaStorageSlice::F32(_), CudaStorageSlice::F32(_), CudaStorageSlice::F32(_)) => {
                launch!(F32, F32, f32, "physical_paged_prefill_f32")
            }
            (CudaStorageSlice::F16(_), CudaStorageSlice::F16(_), CudaStorageSlice::F16(_)) => {
                launch!(F16, F16, half::f16, "physical_paged_prefill_f16")
            }
            (CudaStorageSlice::BF16(_), CudaStorageSlice::BF16(_), CudaStorageSlice::BF16(_)) => {
                launch!(BF16, BF16, half::bf16, "physical_paged_prefill_bf16")
            }
            (
                CudaStorageSlice::F16(_),
                CudaStorageSlice::F8E4M3(_),
                CudaStorageSlice::F8E4M3(_),
            ) => launch!(F16, F8E4M3, half::f16, "physical_paged_prefill_f16_fp8"),
            (
                CudaStorageSlice::BF16(_),
                CudaStorageSlice::F8E4M3(_),
                CudaStorageSlice::F8E4M3(_),
            ) => launch!(BF16, F8E4M3, half::bf16, "physical_paged_prefill_bf16_fp8"),
            _ => candle_core::bail!("CUDA paged prefill requires F32/F16/BF16 storage"),
        };
        Ok((
            output,
            Shape::from_dims(&[self.total_queries, self.query_heads, self.value_dim]),
        ))
    }
}

impl CustomOp3 for CudaPagedDecodeOp {
    fn name(&self) -> &'static str {
        "physical-paged-decode"
    }

    fn cpu_fwd(
        &self,
        _queries: &CpuStorage,
        _queries_layout: &Layout,
        _keys: &CpuStorage,
        _keys_layout: &Layout,
        _values: &CpuStorage,
        _values_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("physical CUDA paged decode has no CPU implementation")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        queries: &candle_core::CudaStorage,
        queries_layout: &Layout,
        keys: &candle_core::CudaStorage,
        keys_layout: &Layout,
        values: &candle_core::CudaStorage,
        values_layout: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

        let device = queries.device();
        let (metadata_storage, metadata_layout) = self.metadata.storage_and_layout();
        let candle_core::Storage::Cuda(metadata_storage) = &*metadata_storage else {
            candle_core::bail!("CUDA paged decode metadata storage is not CUDA")
        };
        let CudaStorageSlice::U32(metadata_slice) = &metadata_storage.slice else {
            candle_core::bail!("CUDA paged decode metadata storage is not U32")
        };
        let Some((metadata_start, metadata_end)) = metadata_layout.contiguous_offsets() else {
            candle_core::bail!("CUDA paged decode metadata must be contiguous")
        };
        let metadata = metadata_slice.slice(metadata_start..metadata_end);
        let output_elements = self
            .batch
            .checked_mul(self.query_heads)
            .and_then(|value| value.checked_mul(self.value_dim))
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA paged decode output overflow".to_string())
            })?;
        if output_elements > i32::MAX as usize {
            candle_core::bail!("CUDA paged decode output is too large")
        }
        let blocks = self
            .batch
            .checked_mul(self.query_heads)
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA paged decode grid overflow".to_string())
            })?;
        let one_pass_config = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
        };

        macro_rules! launch {
            ($query_variant:ident, $kv_variant:ident, $ty:ty, $function_name:literal, $partition_name:literal, $reduce_name:literal) => {{
                let CudaStorageSlice::$query_variant(query_slice) = &queries.slice else {
                    candle_core::bail!("CUDA paged decode query storage dtype mismatch")
                };
                let CudaStorageSlice::$kv_variant(key_slice) = &keys.slice else {
                    candle_core::bail!("CUDA paged decode key storage dtype mismatch")
                };
                let CudaStorageSlice::$kv_variant(value_slice) = &values.slice else {
                    candle_core::bail!("CUDA paged decode value storage dtype mismatch")
                };
                let Some((query_start, query_end)) = queries_layout.contiguous_offsets() else {
                    candle_core::bail!("CUDA paged decode queries must be contiguous")
                };
                let Some((key_start, key_end)) = keys_layout.contiguous_offsets() else {
                    candle_core::bail!("CUDA paged decode keys must be contiguous")
                };
                let Some((value_start, value_end)) = values_layout.contiguous_offsets() else {
                    candle_core::bail!("CUDA paged decode values must be contiguous")
                };
                let query_view = query_slice.slice(query_start..query_end);
                let key_view = key_slice.slice(key_start..key_end);
                let value_view = value_slice.slice(value_start..value_end);
                // SAFETY: the custom kernel writes every output element before
                // the returned storage is observed.
                let output = unsafe { device.alloc::<$ty>(output_elements)? };
                match self.strategy {
                    CudaPagedDecodeStrategy::OnePass => {
                        let function = device.get_or_load_custom_func(
                            $function_name,
                            "izwi_physical_state",
                            cuda_ptx::PHYSICAL_STATE,
                        )?;
                        let mut builder = function.builder();
                        builder.arg(&query_view);
                        builder.arg(&key_view);
                        builder.arg(&value_view);
                        builder.arg(&metadata);
                        builder.arg(&output);
                        candle_core::builder_arg!(
                            builder,
                            self.batch as i32,
                            self.query_heads as i32,
                            self.kv_heads as i32,
                            self.page_tokens as i32,
                            self.max_blocks as i32,
                            self.key_dim as i32,
                            self.value_dim as i32,
                            self.capacity_pages as i32,
                            self.softmax_scale,
                            self.softcap.unwrap_or(0.0)
                        );
                        // SAFETY: argument types, tensor bounds, and launch
                        // dimensions match the selected one-pass kernel.
                        unsafe { builder.launch(one_pass_config) }.w()?;
                    }
                    CudaPagedDecodeStrategy::Partitioned { partitions } => {
                        let partial_stride = self.value_dim.checked_add(2).ok_or_else(|| {
                            candle_core::Error::Msg(
                                "CUDA paged decode partial stride overflow".to_string(),
                            )
                        })?;
                        let partial_elements = (blocks as usize)
                            .checked_mul(partitions)
                            .and_then(|value| value.checked_mul(partial_stride))
                            .ok_or_else(|| {
                                candle_core::Error::Msg(
                                    "CUDA paged decode partial workspace overflow".to_string(),
                                )
                            })?;
                        // SAFETY: the partition kernel initializes every
                        // workspace element consumed by the reduction kernel.
                        let partials = unsafe { device.alloc::<f32>(partial_elements)? };
                        let partition_function = device.get_or_load_custom_func(
                            $partition_name,
                            "izwi_physical_state",
                            cuda_ptx::PHYSICAL_STATE,
                        )?;
                        let partition_config = LaunchConfig {
                            grid_dim: (blocks, partitions as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 256 * std::mem::size_of::<f32>() as u32,
                        };
                        let mut builder = partition_function.builder();
                        builder.arg(&query_view);
                        builder.arg(&key_view);
                        builder.arg(&value_view);
                        builder.arg(&metadata);
                        builder.arg(&partials);
                        candle_core::builder_arg!(
                            builder,
                            self.batch as i32,
                            self.query_heads as i32,
                            self.kv_heads as i32,
                            self.page_tokens as i32,
                            self.max_blocks as i32,
                            self.key_dim as i32,
                            self.value_dim as i32,
                            self.capacity_pages as i32,
                            self.partition_tokens as i32,
                            partitions as i32,
                            self.softmax_scale,
                            self.softcap.unwrap_or(0.0)
                        );
                        // SAFETY: the validated metadata and geometry bound
                        // every input and workspace access.
                        unsafe { builder.launch(partition_config) }.w()?;

                        let reduce_function = device.get_or_load_custom_func(
                            $reduce_name,
                            "izwi_physical_state",
                            cuda_ptx::PHYSICAL_STATE,
                        )?;
                        let mut builder = reduce_function.builder();
                        builder.arg(&partials);
                        builder.arg(&output);
                        candle_core::builder_arg!(
                            builder,
                            blocks as i32,
                            self.value_dim as i32,
                            partitions as i32
                        );
                        // SAFETY: the first launch initializes the complete
                        // partial workspace on the same ordered CUDA stream.
                        unsafe { builder.launch(one_pass_config) }.w()?;
                    }
                }
                candle_core::CudaStorage {
                    slice: CudaStorageSlice::$query_variant(output),
                    device: device.clone(),
                }
            }};
        }

        let output = match (&queries.slice, &keys.slice, &values.slice) {
            (CudaStorageSlice::F32(_), CudaStorageSlice::F32(_), CudaStorageSlice::F32(_)) => {
                launch!(
                    F32,
                    F32,
                    f32,
                    "physical_paged_decode_f32",
                    "physical_paged_decode_partition_f32",
                    "physical_paged_decode_reduce_f32"
                )
            }
            (CudaStorageSlice::F16(_), CudaStorageSlice::F16(_), CudaStorageSlice::F16(_)) => {
                launch!(
                    F16,
                    F16,
                    half::f16,
                    "physical_paged_decode_f16",
                    "physical_paged_decode_partition_f16",
                    "physical_paged_decode_reduce_f16"
                )
            }
            (CudaStorageSlice::BF16(_), CudaStorageSlice::BF16(_), CudaStorageSlice::BF16(_)) => {
                launch!(
                    BF16,
                    BF16,
                    half::bf16,
                    "physical_paged_decode_bf16",
                    "physical_paged_decode_partition_bf16",
                    "physical_paged_decode_reduce_bf16"
                )
            }
            (
                CudaStorageSlice::F16(_),
                CudaStorageSlice::F8E4M3(_),
                CudaStorageSlice::F8E4M3(_),
            ) => {
                launch!(
                    F16,
                    F8E4M3,
                    half::f16,
                    "physical_paged_decode_f16_fp8",
                    "physical_paged_decode_partition_f16_fp8",
                    "physical_paged_decode_reduce_f16"
                )
            }
            (
                CudaStorageSlice::BF16(_),
                CudaStorageSlice::F8E4M3(_),
                CudaStorageSlice::F8E4M3(_),
            ) => {
                launch!(
                    BF16,
                    F8E4M3,
                    half::bf16,
                    "physical_paged_decode_bf16_fp8",
                    "physical_paged_decode_partition_bf16_fp8",
                    "physical_paged_decode_reduce_bf16"
                )
            }
            _ => candle_core::bail!("CUDA paged decode requires F32/F16/BF16 storage"),
        };
        Ok((
            output,
            Shape::from_dims(&[self.batch, self.query_heads, self.value_dim]),
        ))
    }
}

/// Launch the fused LFM2 ShortConv decode step (`lfm_shortconv_step.rs`):
/// a `[capacity + 1, hidden]` F32 output holding the next ring and `y`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_lfm_shortconv_gated_ring_step(
    projected: &candle_core::CudaStorage,
    projected_layout: &Layout,
    ring: &candle_core::CudaStorage,
    ring_layout: &Layout,
    weight: &candle_core::CudaStorage,
    weight_layout: &Layout,
    hidden: usize,
    capacity: usize,
    cursor: u64,
    valid: u64,
) -> candle_core::Result<candle_core::CudaStorage> {
    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};

    fn contiguous_f32<'a>(
        storage: &'a CudaStorageSlice,
        layout: &Layout,
        name: &str,
    ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
        let CudaStorageSlice::F32(slice) = storage else {
            candle_core::bail!("{name} must use F32 storage")
        };
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("{name} must be contiguous")
        };
        Ok(slice.slice(start..end))
    }

    let device = projected.device();
    let projected = contiguous_f32(&projected.slice, projected_layout, "ShortConv projection")?;
    let ring = contiguous_f32(&ring.slice, ring_layout, "ShortConv ring")?;
    let weight = contiguous_f32(&weight.slice, weight_layout, "ShortConv weight")?;
    let elements = (capacity + 1)
        .checked_mul(hidden)
        .ok_or_else(|| candle_core::Error::Msg("ShortConv step output overflow".to_string()))?;
    // SAFETY: the kernel writes every output element (each of `hidden`
    // threads writes its column of all `capacity + 1` rows).
    let output = unsafe { device.alloc::<f32>(elements)? };
    let function = device.get_or_load_custom_func(
        "lfm_shortconv_gated_ring_step_f32",
        "izwi_physical_state",
        cuda_ptx::PHYSICAL_STATE,
    )?;
    let config = LaunchConfig::for_num_elems(hidden as u32);
    let mut builder = function.builder();
    builder.arg(&projected);
    builder.arg(&ring);
    builder.arg(&weight);
    builder.arg(&output);
    candle_core::builder_arg!(builder, hidden as i32, capacity as i32, cursor, valid);
    // SAFETY: argument types and bounds match the kernel signature and the
    // geometry validated by the caller.
    unsafe { builder.launch(config) }.w()?;
    Ok(candle_core::CudaStorage {
        slice: CudaStorageSlice::F32(output),
        device: device.clone(),
    })
}

/// Launch the fused LFM2 ShortConv decode step for `rows` rows at once
/// (`lfm_shortconv_step.rs`): `projected` is `[rows, 3 * hidden]` F32, and
/// `table` holds four entries per row (ring, next-ring buffer, cursor,
/// valid). Returns `y` `[rows, hidden]` F32.
#[cfg(feature = "cuda")]
pub(crate) fn launch_lfm_shortconv_gated_ring_step_rows(
    projected: &candle_core::Tensor,
    weight: &candle_core::Tensor,
    table: u64,
    rows: usize,
    hidden: usize,
    capacity: usize,
) -> candle_core::Result<candle_core::Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::WrapErr;
    use candle_core::Storage;

    if projected.dtype() != DType::F32
        || weight.dtype() != DType::F32
        || projected.elem_count() != rows * 3 * hidden
        || weight.elem_count() != hidden * capacity
    {
        candle_core::bail!("batched ShortConv step geometry mismatch")
    }
    let device = projected.device().as_cuda_device()?.clone();
    let projected = projected.contiguous()?;
    let weight = weight.contiguous()?;
    let (projected_storage, projected_layout) = projected.storage_and_layout();
    let (weight_storage, weight_layout) = weight.storage_and_layout();
    fn view<'a>(
        storage: &'a Storage,
        layout: &Layout,
    ) -> candle_core::Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, f32>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("batched ShortConv inputs must be CUDA tensors")
        };
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("batched ShortConv inputs must be contiguous")
        };
        Ok(cuda.as_cuda_slice::<f32>()?.slice(start..end))
    }
    let projected_view = view(&projected_storage, projected_layout)?;
    let weight_view = view(&weight_storage, weight_layout)?;
    // SAFETY: every row's `hidden` threads write its whole output row.
    let y = unsafe { device.alloc::<f32>(rows * hidden)? };
    let function = device.get_or_load_custom_func(
        "lfm_shortconv_gated_ring_step_rows_f32",
        "izwi_physical_state",
        cuda_ptx::PHYSICAL_STATE,
    )?;
    let config = LaunchConfig {
        grid_dim: ((hidden as u32).div_ceil(256), rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = function.builder();
    builder.arg(&projected_view);
    candle_core::builder_arg!(builder, table);
    builder.arg(&weight_view);
    builder.arg(&y);
    candle_core::builder_arg!(builder, hidden as i32, capacity as i32);
    // SAFETY: argument types match the kernel signature; every row's table
    // entries were checked against `hidden` and `capacity` by the caller.
    unsafe { builder.launch(config) }.w()?;
    Ok(candle_core::Tensor::from_storage(
        Storage::Cuda(candle_core::CudaStorage::wrap_cuda_slice(y, device)),
        (rows, hidden),
        candle_core::op::BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "cuda")]
mod cuda_ptx {
    include!(concat!(env!("OUT_DIR"), "/qwen35_ptx.rs"));
}

/// The PTX of `kernels/cuda/mamba2.cu` (`kernels::mamba2`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_mamba2() -> &'static str {
    cuda_ptx::MAMBA2
}

/// The PTX of `kernels/cuda/moe_gelu.cu` (`kernels::moe_gelu`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_moe_gelu() -> &'static str {
    cuda_ptx::MOE_GELU
}

/// The PTX of `kernels/cuda/moe_packed.cu` (`kernels::moe_packed`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_moe_packed() -> &'static str {
    cuda_ptx::MOE_PACKED
}

/// The PTX of `kernels/cuda/inkling2_rows.cu` (`kernels::inkling2_rows`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_inkling2_rows() -> &'static str {
    cuda_ptx::INKLING2_ROWS
}

/// The PTX of `kernels/cuda/paged_bias_sink.cu` (`kernels::paged_bias_sink`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_paged_bias_sink() -> &'static str {
    cuda_ptx::PAGED_BIAS_SINK
}

/// The PTX of `kernels/cuda/moe_relu2.cu` (`kernels::moe_relu2`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_moe_relu2() -> &'static str {
    cuda_ptx::MOE_RELU2
}

/// The PTX of `kernels/cuda/residual_norm.cu` (`kernels::residual_norm`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_residual_norm() -> &'static str {
    cuda_ptx::RESIDUAL_NORM
}

/// The PTX of `kernels/cuda/qk_norm_rope.cu` (`kernels::qk_norm_rope`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_qk_norm_rope() -> &'static str {
    cuda_ptx::QK_NORM_ROPE
}

/// The PTX of `kernels/cuda/greedy.cu` (`kernels::greedy`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_greedy() -> &'static str {
    cuda_ptx::GREEDY
}

/// The PTX of `kernels/cuda/race_sampler.cu` (`kernels::race_sampler`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_race_sampler() -> &'static str {
    cuda_ptx::RACE_SAMPLER
}

/// The PTX of `kernels/cuda/depth_ops.cu` (`kernels::depth_ops`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_depth_ops() -> &'static str {
    cuda_ptx::DEPTH_OPS
}

/// The PTX of `kernels/cuda/snake.cu` (`kernels::snake`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_snake() -> &'static str {
    cuda_ptx::SNAKE
}

/// The PTX of `kernels/cuda/gelu_gate.cu` (`kernels::gelu_gate`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_gelu_gate() -> &'static str {
    cuda_ptx::GELU_GATE
}

/// The PTX of `kernels/cuda/swiglu.cu` (`kernels::swiglu`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_swiglu() -> &'static str {
    cuda_ptx::SWIGLU
}

/// The PTX of `kernels/cuda/adain1d.cu` (`kernels::adain1d`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_adain1d() -> &'static str {
    cuda_ptx::ADAIN1D
}

/// The PTX of `kernels/cuda/depthwise_conv.cu` (`kernels::depthwise_conv`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_depthwise_conv() -> &'static str {
    cuda_ptx::DEPTHWISE_CONV
}

/// The PTX of `kernels/cuda/penalized_topk.cu` (`kernels::penalized_topk`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_penalized_topk() -> &'static str {
    cuda_ptx::PENALIZED_TOPK
}

/// The PTX of `kernels/cuda/counter_noise.cu` (`kernels::counter_noise`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_counter_noise() -> &'static str {
    cuda_ptx::COUNTER_NOISE
}

/// The PTX of `kernels/cuda/relpos_attention.cu` (`kernels::relpos_attention`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_relpos_attention() -> &'static str {
    cuda_ptx::RELPOS_ATTENTION
}

/// The PTX of `kernels/cuda/transducer_greedy.cu` (`kernels::transducer_greedy`).
#[cfg(feature = "cuda")]
pub(crate) fn cuda_ptx_transducer_greedy() -> &'static str {
    cuda_ptx::TRANSDUCER_GREEDY
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_deltanet_geometry_covers_the_trunk_heads_and_rejects_the_rest() {
        assert!(chunked_deltanet_supported(128, 128));
        assert!(chunked_deltanet_supported(64, 16));
        assert!(chunked_deltanet_supported(256, 32));
        for (key_dim, value_dim) in [(0, 128), (96 + 1, 128), (288, 128), (128, 8), (128, 0)] {
            assert!(
                !chunked_deltanet_supported(key_dim, value_dim),
                "{key_dim}x{value_dim}"
            );
        }
    }

    #[test]
    fn cuda_kernel_status_is_explicit() {
        let status = status();
        assert_eq!(status.compiled, cfg!(feature = "cuda"));
        assert_eq!(status.available, cfg!(feature = "cuda"));
        assert!(!status.reason.trim().is_empty());
    }

    #[test]
    fn cuda_candle_dispatch_rejects_cpu_tensors() {
        let device = candle_core::Device::Cpu;
        let lhs = Tensor::zeros((1, 2), DType::F32, &device).expect("lhs");
        let rhs = Tensor::zeros((1, 2), DType::F32, &device).expect("rhs");

        assert!(try_fused_silu_mul(&lhs, &rhs).is_none());
        assert!(try_fused_l2_norm(&lhs, 1e-6).is_none());
        assert!(
            try_qwen38_silu_mul_decode(&lhs.unsqueeze(1).unwrap(), &rhs.unsqueeze(1).unwrap())
                .is_none()
        );
        assert!(try_qwen38_l2_norm_decode(&lhs.unsqueeze(1).unwrap(), 1e-6).is_none());
        assert!(
            try_qwen38_gated_rms_norm_decode(&lhs, &rhs, &rhs.squeeze(0).unwrap(), 1e-6).is_none()
        );

        let conv_input = Tensor::zeros((1, 1, 8), DType::F32, &device).unwrap();
        let conv_weight = Tensor::zeros((8, 4), DType::F32, &device).unwrap();
        let conv_history = Tensor::zeros((8, 3), DType::F32, &device).unwrap();
        assert!(try_qwen38_causal_conv_decode(&conv_input, &conv_weight, &conv_history).is_none());

        let mixed_qkv = Tensor::zeros((1, 1, 12), DType::F32, &device).unwrap();
        let gates = Tensor::zeros((1, 2), DType::F32, &device).unwrap();
        let recurrent_state = Tensor::zeros((1, 2, 2, 2), DType::F32, &device).unwrap();
        assert!(try_qwen38_deltanet_decode(
            &mixed_qkv,
            &gates,
            &gates,
            &recurrent_state,
            1,
            2,
            2,
            2,
        )
        .is_none());

        let queries = Tensor::zeros((1, 1, 2), DType::F32, &device).unwrap();
        let keys = Tensor::zeros((1, 16, 1, 2), DType::F32, &device).unwrap();
        let values = Tensor::zeros((1, 16, 1, 2), DType::F32, &device).unwrap();
        let metadata = Tensor::from_vec(vec![0_u32, 1, 1, 0, 0], 5, &device).unwrap();
        assert!(paged_prefill_attention(
            &queries, &keys, &values, &metadata, 1, 1, 1, 1, 16, 1, 2, 2, 1.0, None, None,
        )
        .is_err());
        assert!(try_fused_rms_norm(&lhs, &rhs, 1e-6).is_none());
        assert!(try_fused_gated_rms_norm(&lhs, &rhs, &rhs, 1e-6).is_none());
    }

    #[test]
    fn qwen38_cuda_source_uses_independent_decode_symbol() {
        let source = include_str!("cuda/qwen38.cu");
        assert!(source.contains("qwen38_causal_conv_decode_f32"));
        // 16-bit projection rows enter the conv without an F32 cast.
        assert!(source.contains("qwen38_causal_conv_decode_bf16"));
        assert!(source.contains("qwen38_causal_conv_decode_f16"));
        assert!(source.contains("float(input[channel]) * weight[weight_base + 3]"));
        assert!(source.contains("qwen38_deltanet_decode_f32"));
        assert!(source.contains("qwen38_silu_mul_decode_f32"));
        assert!(source.contains("qwen38_l2_norm_decode_f32"));
        assert!(source.contains("qwen38_gated_rms_norm_decode_f32"));
        assert!(source.contains("const int key_head = value_head / repeats"));
        assert!(source.contains("next_state[state_idx] = updated"));
        assert!(source.contains("initial_state[state_idx]"));
        assert!(!source.contains("qwen35"));
    }

    fn qwen38_silu_mul_oracle(gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter()
            .zip(up)
            .map(|(&gate, &up)| gate / (1.0 + (-gate).exp()) * up)
            .collect()
    }

    fn qwen38_l2_norm_oracle(input: &[f32], eps: f32) -> Vec<f32> {
        let inverse = 1.0 / (input.iter().map(|value| value * value).sum::<f32>() + eps).sqrt();
        input.iter().map(|value| value * inverse).collect()
    }

    fn qwen38_gated_rms_norm_oracle(
        hidden: &[f32],
        gate: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let mean_square =
            hidden.iter().map(|value| value * value).sum::<f32>() / hidden.len() as f32;
        let inverse_rms = 1.0 / (mean_square + eps).sqrt();
        hidden
            .iter()
            .zip(gate)
            .zip(weight)
            .map(|((&hidden, &gate), &weight)| {
                hidden * inverse_rms * weight * gate / (1.0 + (-gate).exp())
            })
            .collect()
    }

    #[test]
    fn qwen38_decode_epilogue_oracles_match_portable_candle_math() {
        let device = candle_core::Device::Cpu;
        let hidden_values = vec![3.0f32, 4.0, -2.0, 1.0];
        let gate_values = vec![-1.0f32, 0.0, 1.0, 2.0];
        let up_values = vec![0.5f32, -2.0, 3.0, 0.25];
        let weight_values = vec![1.0f32, 0.75, -0.5, 2.0];
        let hidden = Tensor::from_vec(hidden_values.clone(), (1, 4), &device).unwrap();
        let gate = Tensor::from_vec(gate_values.clone(), (1, 4), &device).unwrap();
        let up = Tensor::from_vec(up_values.clone(), (1, 4), &device).unwrap();
        let weight = Tensor::from_vec(weight_values.clone(), 4, &device).unwrap();
        let eps = 1e-6f64;

        let candle_silu_mul = candle_nn::ops::silu(&gate)
            .unwrap()
            .broadcast_mul(&up)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let candle_l2 = hidden
            .broadcast_div(
                &(hidden.sqr().unwrap().sum_keepdim(D::Minus1).unwrap() + eps)
                    .unwrap()
                    .sqrt()
                    .unwrap(),
            )
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let candle_gated = candle_nn::ops::rms_norm(&hidden, &weight, eps as f32)
            .unwrap()
            .broadcast_mul(&candle_nn::ops::silu(&gate).unwrap())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for (actual, expected) in candle_silu_mul
            .iter()
            .zip(qwen38_silu_mul_oracle(&gate_values, &up_values))
        {
            assert!((actual - expected).abs() <= 1e-6);
        }
        for (actual, expected) in candle_l2
            .iter()
            .zip(qwen38_l2_norm_oracle(&hidden_values, eps as f32))
        {
            assert!((actual - expected).abs() <= 1e-6);
        }
        for (actual, expected) in candle_gated.iter().zip(qwen38_gated_rms_norm_oracle(
            &hidden_values,
            &gate_values,
            &weight_values,
            eps as f32,
        )) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }

    fn deltanet_step_reference(
        query: &[f32],
        key: &[f32],
        value: &[f32],
        g: f32,
        beta: f32,
        state: &[f32],
        value_dim: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let key_dim = query.len();
        let query_norm = (query.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let key_norm = (key.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let query_scale = 1.0 / (key_dim as f32).sqrt();
        let decay = g.exp();
        let mut output = vec![0.0; value_dim];
        let mut next = vec![0.0; state.len()];
        for value_idx in 0..value_dim {
            let recalled = (0..key_dim)
                .map(|key_idx| {
                    key[key_idx] / key_norm * decay * state[key_idx * value_dim + value_idx]
                })
                .sum::<f32>();
            let delta = (value[value_idx] - recalled) * beta;
            for key_idx in 0..key_dim {
                let state_idx = key_idx * value_dim + value_idx;
                next[state_idx] = decay * state[state_idx] + key[key_idx] / key_norm * delta;
                output[value_idx] += query[key_idx] / query_norm * query_scale * next[state_idx];
            }
        }
        (output, next)
    }

    #[test]
    fn qwen38_deltanet_native_head_mapping_matches_expanded_oracle() {
        let key_heads = 2;
        let value_heads = 4;
        let key_dim = 3;
        let value_dim = 2;
        let queries = [1.0f32, -2.0, 0.5, -0.25, 1.5, 2.0];
        let keys = [0.5f32, 1.0, -1.0, 2.0, -0.5, 0.25];
        let values = [1.0f32, -1.0, 0.25, 2.0, -0.5, 0.75, 3.0, -2.0];
        let gates = [-0.1f32, -0.2, -0.3, -0.4];
        let betas = [0.2f32, 0.4, 0.6, 0.8];
        let initial = (0..value_heads * key_dim * value_dim)
            .map(|index| index as f32 * 0.025 - 0.2)
            .collect::<Vec<_>>();

        let repeats = value_heads / key_heads;
        let mut native_outputs = Vec::new();
        let mut native_state = Vec::new();
        for value_head in 0..value_heads {
            let key_head = value_head / repeats;
            let q = &queries[key_head * key_dim..(key_head + 1) * key_dim];
            let k = &keys[key_head * key_dim..(key_head + 1) * key_dim];
            let v = &values[value_head * value_dim..(value_head + 1) * value_dim];
            let state =
                &initial[value_head * key_dim * value_dim..(value_head + 1) * key_dim * value_dim];
            let (output, next) = deltanet_step_reference(
                q,
                k,
                v,
                gates[value_head],
                betas[value_head],
                state,
                value_dim,
            );
            native_outputs.extend(output);
            native_state.extend(next);
        }

        let expanded_queries = (0..value_heads)
            .flat_map(|head| {
                let source = head / repeats;
                queries[source * key_dim..(source + 1) * key_dim]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        let expanded_keys = (0..value_heads)
            .flat_map(|head| {
                let source = head / repeats;
                keys[source * key_dim..(source + 1) * key_dim]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        let mut expanded_outputs = Vec::new();
        let mut expanded_state = Vec::new();
        for head in 0..value_heads {
            let (output, next) = deltanet_step_reference(
                &expanded_queries[head * key_dim..(head + 1) * key_dim],
                &expanded_keys[head * key_dim..(head + 1) * key_dim],
                &values[head * value_dim..(head + 1) * value_dim],
                gates[head],
                betas[head],
                &initial[head * key_dim * value_dim..(head + 1) * key_dim * value_dim],
                value_dim,
            );
            expanded_outputs.extend(output);
            expanded_state.extend(next);
        }

        assert_eq!(native_outputs, expanded_outputs);
        assert_eq!(native_state, expanded_state);
        assert_eq!(
            initial[0], -0.2,
            "the oracle must treat initial state as read-only"
        );
    }

    #[test]
    fn candle_cuda_fallback_primitives_match_cpu_references() {
        let device = candle_core::Device::Cpu;

        let q = Tensor::from_vec(vec![3.0f32, 4.0], (1, 1, 1, 2), &device).unwrap();
        let k = Tensor::from_vec(vec![0.0f32, 5.0], (1, 1, 1, 2), &device).unwrap();
        let weights = Tensor::ones(4, DType::F32, &device).unwrap();
        let (q_norm, k_norm) = candle_qk_rms_norm(&q, &k, &weights, 0.0).unwrap();
        let root_two = 2.0f32.sqrt();
        let q_actual = q_norm.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let k_actual = k_norm.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (actual, expected) in q_actual
            .iter()
            .zip([3.0 * root_two / 5.0, 4.0 * root_two / 5.0])
        {
            assert!((actual - expected).abs() <= 1e-6);
        }
        for (actual, expected) in k_actual.iter().zip([0.0, root_two]) {
            assert!((actual - expected).abs() <= 1e-6);
        }

        let rope_input =
            Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &device).unwrap();
        let cos_sin = Tensor::from_vec(vec![0.0f32, 0.0, 1.0, 1.0], (1, 4), &device).unwrap();
        let (q_rope, k_rope) = candle_rope_pair_bshd(&rope_input, &rope_input, &cos_sin).unwrap();
        let expected_rope = vec![-3.0f32, -4.0, 1.0, 2.0];
        assert_eq!(
            q_rope.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            expected_rope
        );
        assert_eq!(
            k_rope.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            expected_rope
        );

        let bx = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], (1, 1, 3), &device).unwrap();
        let conv = Tensor::from_vec(vec![1.0f32, 10.0, 100.0], (1, 3), &device).unwrap();
        let sequence = candle_lfm_shortconv_sequence3(&bx, &conv).unwrap();
        assert_eq!(
            sequence.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![100.0, 210.0, 321.0]
        );
        let cache = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], (1, 1, 3), &device).unwrap();
        let next = Tensor::from_vec(vec![4.0f32], (1, 1, 1), &device).unwrap();
        let decode = candle_lfm_shortconv_decode3(&cache, &next, &conv).unwrap();
        assert_eq!(
            decode.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![432.0]
        );
    }

    #[test]
    fn cuda_paged_decode_metadata_validation_rejects_unsafe_tables() {
        // Layout: contexts, first-page offsets, then two padded table rows.
        let valid = vec![5, 3, 1, 0, 0, 1, 2, u32::MAX];
        validate_cuda_paged_decode_metadata(&valid, 2, 4, 2, 3).unwrap();

        let mut zero_context = valid.clone();
        zero_context[0] = 0;
        assert!(validate_cuda_paged_decode_metadata(&zero_context, 2, 4, 2, 3).is_err());

        let mut invalid_offset = valid.clone();
        invalid_offset[2] = 4;
        assert!(validate_cuda_paged_decode_metadata(&invalid_offset, 2, 4, 2, 3).is_err());

        let wrapping_context = vec![u32::MAX, 1, 0];
        assert!(
            validate_cuda_paged_decode_metadata(&wrapping_context, 1, usize::MAX, 1, 1,).is_err()
        );

        let mut incomplete_table = valid.clone();
        incomplete_table[0] = 8;
        assert!(validate_cuda_paged_decode_metadata(&incomplete_table, 2, 4, 2, 3).is_err());

        let mut out_of_bounds_page = valid.clone();
        out_of_bounds_page[5] = 3;
        assert!(validate_cuda_paged_decode_metadata(&out_of_bounds_page, 2, 4, 2, 3).is_err());

        assert!(validate_cuda_paged_decode_metadata(&valid[..7], 2, 4, 2, 3).is_err());
        assert!(validate_cuda_paged_decode_metadata(&[], usize::MAX, 1, usize::MAX, 1).is_err());
    }

    #[test]
    fn cuda_paged_decode_routes_only_long_contexts_to_partitions() {
        let tuned = Some((
            CUDA_PAGED_DECODE_SPLIT_THRESHOLD_TOKENS,
            CUDA_PAGED_DECODE_PARTITION_TOKENS,
        ));
        assert_eq!(
            cuda_paged_decode_strategy(16_384, 1, 1, 1, None).unwrap(),
            CudaPagedDecodeStrategy::OnePass,
            "an unobserved GPU must retain eager decode"
        );
        assert_eq!(
            cuda_paged_decode_strategy(CUDA_PAGED_DECODE_SPLIT_THRESHOLD_TOKENS, 1, 1, 1, tuned,)
                .unwrap(),
            CudaPagedDecodeStrategy::OnePass
        );
        assert_eq!(
            cuda_paged_decode_strategy(
                CUDA_PAGED_DECODE_SPLIT_THRESHOLD_TOKENS + 1,
                1,
                1,
                1,
                tuned,
            )
            .unwrap(),
            CudaPagedDecodeStrategy::Partitioned { partitions: 3 }
        );
        assert_eq!(
            cuda_paged_decode_strategy(CUDA_PAGED_DECODE_PARTITION_TOKENS * 9, 1, 1, 1, tuned,)
                .unwrap(),
            CudaPagedDecodeStrategy::Partitioned { partitions: 9 }
        );
        assert!(cuda_paged_decode_strategy(
            CUDA_PAGED_DECODE_PARTITION_TOKENS * CUDA_PAGED_DECODE_MAX_PARTITIONS + 1,
            1,
            1,
            1,
            tuned,
        )
        .is_err());
        assert_eq!(
            cuda_paged_decode_strategy(
                CUDA_PAGED_DECODE_SPLIT_THRESHOLD_TOKENS + 1,
                512,
                512,
                512,
                tuned,
            )
            .unwrap(),
            CudaPagedDecodeStrategy::OnePass,
            "an oversized split workspace must retain the bounded one-pass path"
        );
    }

    #[test]
    fn cuda_paged_decode_geometry_supports_certified_page_sizes_and_offsets() {
        for page_tokens in [16, 32, 64] {
            assert!(cuda_paged_decode_page_tokens_supported(page_tokens));
            let context_len = page_tokens * 2;
            let first_page_offset = page_tokens - 1;
            let metadata = vec![context_len as u32, first_page_offset as u32, 0, 1, 2];
            validate_cuda_paged_decode_metadata(&metadata, 1, page_tokens, 3, 3).unwrap();
        }
        for page_tokens in [0, 1, 8, 128] {
            assert!(!cuda_paged_decode_page_tokens_supported(page_tokens));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires NVIDIA hardware; run explicitly under compute-sanitizer racecheck"]
    fn cuda_native_paged_attention_scratch_reuse_matches_candle() -> candle_core::Result<()> {
        // Do not silently pass when the required hardware is missing. Multiple
        // token/partition iterations exercise shared scratch reuse in all four
        // native kernels; racecheck supplies the synchronization evidence.
        let device = candle_core::Device::new_cuda(0)?;
        let cpu = candle_core::Device::Cpu;
        let (context, steps, heads, dim, pages) = (65, 4, 2, 64, 5);
        let data = |count: usize, period: usize| {
            (0..count)
                .map(|index| ((index % period) as f32 - (period / 2) as f32) / 31.0)
                .collect::<Vec<_>>()
        };
        let queries = Tensor::from_vec(data(steps * heads * dim, 53), (steps, heads, dim), &cpu)?;
        let keys = Tensor::from_vec(data(pages * 16 * dim, 59), (pages * 16, dim), &cpu)?;
        let values = Tensor::from_vec(data(pages * 16 * dim, 61), (pages * 16, dim), &cpu)?;
        let scale = 1.0 / (dim as f32).sqrt();
        let mut reference = Vec::new();
        for row in 0..steps {
            let visible = context - steps + row + 1;
            let key = keys.narrow(0, 0, visible)?.t()?.contiguous()?;
            let value = values.narrow(0, 0, visible)?.contiguous()?;
            for head in 0..heads {
                let query = queries
                    .narrow(0, row, 1)?
                    .narrow(1, head, 1)?
                    .reshape((1, dim))?;
                let scores = (query.matmul(&key)? * scale as f64)?;
                let output = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&value)?;
                reference.extend(output.flatten_all()?.to_vec1::<f32>()?);
            }
        }
        let queries = queries.to_device(&device)?;
        let keys = keys.reshape((pages, 16, 1, dim))?.to_device(&device)?;
        let values = values.reshape((pages, 16, 1, dim))?.to_device(&device)?;
        let prefill_metadata = Tensor::from_vec(vec![0_u32, 4, 65, 0, 0, 1, 2, 3, 4], 9, &device)?;
        let decode_metadata = Tensor::from_vec(vec![65_u32, 0, 0, 1, 2, 3, 4], 7, &device)?;
        let decode_query = queries.narrow(0, steps - 1, 1)?.contiguous()?;
        let check = |output: Tensor, expected: &[f32]| -> candle_core::Result<()> {
            let actual = output.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(actual.len(), expected.len());
            for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                assert!(actual.is_finite(), "nonfinite attention output at {index}");
                assert!(
                    (actual - expected).abs() <= 2e-4,
                    "attention mismatch at {index}: {actual} != {expected}"
                );
            }
            Ok(())
        };
        assert!(matches!(
            cuda_paged_decode_strategy(context, 1, heads, dim, Some((1, 16)))?,
            CudaPagedDecodeStrategy::Partitioned { partitions: 5 }
        ));
        for _ in 0..8 {
            check(
                paged_prefill_attention(
                    &queries,
                    &keys,
                    &values,
                    &prefill_metadata,
                    1,
                    steps,
                    heads,
                    1,
                    16,
                    pages,
                    dim,
                    dim,
                    scale,
                    None,
                    None,
                )?,
                &reference,
            )?;
            for tuning in [None, Some((1, 16))] {
                check(
                    paged_decode_attention(
                        &decode_query,
                        &keys,
                        &values,
                        &decode_metadata,
                        1,
                        heads,
                        1,
                        16,
                        pages,
                        dim,
                        dim,
                        scale,
                        None,
                        context,
                        tuning,
                    )?,
                    &reference[(steps - 1) * heads * dim..],
                )?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_paged_decode_softcap_matches_reference_for_supported_dtypes() {
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let cpu = candle_core::Device::Cpu;
        let query_data = vec![2.0f32, -1.0];
        let mut key_data = vec![0.0f32; 16 * 2];
        key_data[..4].copy_from_slice(&[4.0, 0.0, 0.0, 2.0]);
        let mut value_data = vec![0.0f32; 16 * 2];
        value_data[..4].copy_from_slice(&[1.0, 3.0, 5.0, -2.0]);
        let metadata = vec![2, 0, 0];
        let softcap = 0.5f32;
        let raw_scores = [8.0f32, -2.0];
        let scores = raw_scores.map(|score| softcap * (score / softcap).tanh());
        let max_score = scores[0].max(scores[1]);
        let weights = scores.map(|score| (score - max_score).exp());
        let denominator = weights[0] + weights[1];
        let expected = [
            (weights[0] * 1.0 + weights[1] * 5.0) / denominator,
            (weights[0] * 3.0 + weights[1] * -2.0) / denominator,
        ];

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let device_metadata =
                Tensor::from_vec(metadata.clone(), metadata.len(), &device).unwrap();
            let queries = Tensor::from_vec(query_data.clone(), (1, 1, 2), &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let keys = Tensor::from_vec(key_data.clone(), (1, 16, 1, 2), &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let values = Tensor::from_vec(value_data.clone(), (1, 16, 1, 2), &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let actual = paged_decode_attention(
                &queries,
                &keys,
                &values,
                &device_metadata,
                1,
                1,
                1,
                16,
                1,
                2,
                2,
                1.0,
                Some(softcap),
                2,
                Some((
                    CUDA_PAGED_DECODE_SPLIT_THRESHOLD_TOKENS,
                    CUDA_PAGED_DECODE_PARTITION_TOKENS,
                )),
            )
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(&cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
            let tolerance = if dtype == DType::F32 { 1e-5 } else { 5e-3 };
            for (index, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "{dtype:?} softcap mismatch at {index}: {actual} != {expected}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_lfm_shortconv_consumes_wrapped_physical_ring() {
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let ring = Tensor::from_vec(
            vec![
                12.0f32, 22.0, // physical slot 0 = absolute step 3
                10.0, 20.0, // physical slot 1 = absolute step 1
                11.0, 21.0, // physical slot 2 = absolute step 2
            ],
            (3, 1, 2),
            &device,
        )
        .unwrap();
        let input = Tensor::from_vec(vec![13.0f32, 14.0, 23.0, 24.0], (1, 2, 2), &device).unwrap();
        let weight =
            Tensor::from_vec(vec![1.0f32, 10.0, 100.0, -1.0, 0.5, 2.0], (2, 3), &device).unwrap();
        let output = try_lfm_shortconv_ring_sequence(&ring, &input, &weight, 4, 3)
            .expect("physical ShortConv ring kernel should run on CUDA")
            .to_device(&candle_core::Device::Cpu)
            .unwrap();
        let actual = output.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let expected = [
            11.0 + 12.0 * 10.0 + 13.0 * 100.0,
            12.0 + 13.0 * 10.0 + 14.0 * 100.0,
            -21.0 + 22.0 * 0.5 + 23.0 * 2.0,
            -22.0 + 23.0 * 0.5 + 24.0 * 2.0,
        ];
        for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "physical ShortConv mismatch at {index}: {actual} != {expected}"
            );
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn cuda_test_device() -> Option<candle_core::Device> {
    let profile = crate::backends::DeviceSelector::detect_for_preference(
        crate::backends::BackendPreference::Cuda,
    )
    .expect("CUDA test backend detection");
    if crate::env::flag_or("IZWI_REQUIRE_CUDA_TEST_DEVICE", false) {
        assert!(
            profile.device.is_cuda(),
            "hardware CI required a usable CUDA device"
        );
    }
    profile.device.is_cuda().then_some(profile.device)
}

#[cfg(all(test, feature = "cuda"))]
mod qwen38_dtype_device_tests {
    use super::*;

    /// The table-addressed conv runs the direct kernel's body: the same
    /// output, and the same next history written where table entry 3 points,
    /// for every input dtype at the 27B width. The history it reads (entry
    /// 0) is untouched, and so is the rest of the table's target buffer.
    #[test]
    fn cuda_qwen38_table_conv_decode_matches_the_direct_kernel() {
        let Some(device) = cuda_test_device() else {
            return;
        };
        let conv_dim = 10_240;
        let values = |n: usize, seed: f32| {
            (0..n)
                .map(|i| ((i as f32 + seed) * 0.754_877_7).sin() * 1.5)
                .collect::<Vec<f32>>()
        };
        let host = |t: &Tensor| -> Vec<f32> {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let weight = Tensor::from_vec(values(conv_dim * 4, 1.0), (conv_dim, 4), &device).unwrap();
        let history = Tensor::from_vec(values(conv_dim * 3, 2.0), (conv_dim, 3), &device).unwrap();
        let history_before = host(&history);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let input = Tensor::from_vec(values(conv_dim, 3.0), (1, 1, conv_dim), &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let (direct, direct_next) =
                try_qwen38_causal_conv_decode(&input, &weight, &history).expect("direct kernel");
            // The next history lands in the middle of a larger buffer.
            let target = Tensor::full(7f32, 3 * conv_dim + 64, &device).unwrap();
            let next = target.narrow(0, 32, 3 * conv_dim).unwrap();
            let mut table =
                segment_graph::DeviceTable::new(&device, 2 * gdn::TABLE_ENTRIES).unwrap();
            let entries = [
                gdn::f32_address(&history).unwrap(),
                0,
                0,
                gdn::f32_address(&next).unwrap(),
                0,
                0,
            ];
            table.write(gdn::TABLE_ENTRIES, &entries).unwrap();
            let output = qwen38_causal_conv_decode_table(
                &input,
                &weight,
                gdn::StateTable {
                    address: table.address(),
                    slot: gdn::TABLE_ENTRIES,
                },
            )
            .unwrap();
            assert_eq!(output.dims(), [conv_dim]);
            assert_eq!(host(&output), host(&direct), "{dtype:?} output");
            assert_eq!(host(&next), host(&direct_next), "{dtype:?} next history");
            let target = host(&target);
            assert!(target[..32]
                .iter()
                .chain(&target[32 + 3 * conv_dim..])
                .all(|v| *v == 7.0));
            assert_eq!(
                host(&history),
                history_before,
                "{dtype:?} read-only history"
            );
        }
        // The contract refuses a wrong weight shape before any launch.
        let input = Tensor::zeros((1, 1, conv_dim), DType::BF16, &device).unwrap();
        assert!(qwen38_causal_conv_decode_table(
            &input,
            &weight.narrow(0, 0, 8).unwrap(),
            gdn::StateTable {
                address: 0,
                slot: 0
            },
        )
        .is_err());
    }

    #[test]
    fn cuda_qwen38_f16_bf16_epilogues_execute_for_verification_rows() {
        let Some(device) = cuda_test_device() else {
            return;
        };
        for dtype in [DType::F16, DType::BF16] {
            let gate = Tensor::from_vec(
                (0..4 * 257)
                    .map(|i| (i % 19) as f32 * 0.25 - 2.)
                    .collect::<Vec<_>>(),
                (1, 4, 257),
                &candle_core::Device::Cpu,
            )
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
            let up = Tensor::ones((1, 4, 257), dtype, &candle_core::Device::Cpu).unwrap();
            let expected = candle_nn::ops::silu(&gate.to_dtype(DType::F32).unwrap()).unwrap();
            let g = gate.to_device(&device).unwrap();
            let u = up.to_device(&device).unwrap();
            let actual =
                try_qwen38_silu_mul_decode(&g, &u).expect("required CUDA epilogue unsupported");
            assert_eq!(actual.dtype(), dtype);
            for (a, e) in actual
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .zip(expected.flatten_all().unwrap().to_vec1::<f32>().unwrap())
            {
                assert!((a - e).abs() < 0.02);
            }
            let normalized =
                try_qwen38_l2_norm_decode(&g, 1e-6).expect("required low dtype L2 unsupported");
            assert_eq!(normalized.dtype(), dtype);
            let hidden = g.reshape((4, 257)).unwrap();
            let weight = Tensor::ones(257, dtype, &device).unwrap();
            let rms = try_qwen38_gated_rms_norm_decode(&hidden, &hidden, &weight, 1e-6)
                .expect("required low dtype gated RMS unsupported");
            assert_eq!(rms.dtype(), dtype);
            assert!(normalized
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite()));
            assert!(rms
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite()));
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod qwen35_tiled_recurrence_device_tests {
    use super::*;

    fn pseudo_random(seed: u64) -> f32 {
        // Deterministic LCG in [-1, 1).
        let state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 33) as i64 & 0xfffff) as f32 / 0xfffff as f32) * 2.0 - 1.0
    }

    /// Gated delta rule over a sequence, mirroring the qwen35 production
    /// data flow: queries/keys arrive l2-normalized (eps 1e-6, applied by the
    /// trunk before dispatch), decay gates arrive raw, and the query is
    /// scaled by 1/sqrt(key_dim) at output. Decay is applied before the
    /// recall, and the output reads the UPDATED state — the FLA convention.
    fn delta_rule_sequence_reference(
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        gates: &[f32],
        betas: &[f32],
        initial: &[f32],
        seq: usize,
        heads: usize,
        key_dim: usize,
        value_dim: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut state = initial.to_vec();
        let mut outputs = vec![0f32; seq * heads * value_dim];
        let query_scale = 1.0 / (key_dim as f32).sqrt();
        for token in 0..seq {
            for head in 0..heads {
                let token_head = token * heads + head;
                let decay = gates[token_head].exp();
                let beta = betas[token_head];
                let q_base = token_head * key_dim;
                let k_base = token_head * key_dim;
                let v_base = token_head * value_dim;
                let s_base = head * key_dim * value_dim;
                for value_idx in 0..value_dim {
                    let mut recalled = 0f32;
                    for key_idx in 0..key_dim {
                        recalled += keys[k_base + key_idx]
                            * (decay * state[s_base + key_idx * value_dim + value_idx]);
                    }
                    let delta = (values[v_base + value_idx] - recalled) * beta;
                    for key_idx in 0..key_dim {
                        let state_idx = s_base + key_idx * value_dim + value_idx;
                        let next = decay * state[state_idx] + keys[k_base + key_idx] * delta;
                        state[state_idx] = next;
                        outputs[token_head * value_dim + value_idx] +=
                            queries[q_base + key_idx] * query_scale * next;
                    }
                }
            }
        }
        (outputs, state)
    }

    /// The qwen35 prefill tiled DeltaNet recurrence is the one qwen35-specific
    /// fused kernel with zero prior hardware coverage: qwen38's production CUDA
    /// path uses its own kernels, and every qwen35 test runs the portable
    /// fallback on CPU fixtures. This pins the kernel against an independent
    /// delta-rule reference at the REAL qwen36moe geometry (32 heads,
    /// 128x128, multi-tile sequence), through both the single-call and the
    /// chunked tiling paths (see
    /// tasks/qwen36moe-native-cuda-gibberish-research-2026-10-07.md).
    #[test]
    fn tiled_recurrence_sequence_matches_delta_rule_reference_at_trunk_geometry() {
        let Some(device) = cuda_test_device() else {
            return;
        };
        const HEADS: usize = 32;
        const KEY_DIM: usize = 128;
        const VALUE_DIM: usize = 128;
        const SEQ: usize = 96;

        let mut queries = vec![0f32; SEQ * HEADS * KEY_DIM];
        let mut keys = vec![0f32; SEQ * HEADS * KEY_DIM];
        for token in 0..SEQ {
            for head in 0..HEADS {
                let base = (token * HEADS + head) * KEY_DIM;
                let (mut q_norm, mut k_norm) = (0f32, 0f32);
                for key_idx in 0..KEY_DIM {
                    let q = pseudo_random((base + key_idx) as u64);
                    let k = pseudo_random(((base + key_idx) as u64).wrapping_add(0x9E37));
                    queries[base + key_idx] = q;
                    keys[base + key_idx] = k;
                    q_norm += q * q;
                    k_norm += k * k;
                }
                q_norm = (q_norm + 1e-6).sqrt();
                k_norm = (k_norm + 1e-6).sqrt();
                for key_idx in 0..KEY_DIM {
                    queries[base + key_idx] /= q_norm;
                    keys[base + key_idx] /= k_norm;
                }
            }
        }
        let values: Vec<f32> = (0..SEQ * HEADS * VALUE_DIM)
            .map(|i| pseudo_random(i as u64) * 0.5)
            .collect();
        // Production gate ranges: decay g <= 0 (softplus times a <= 0) and
        // beta = sigmoid in (0, 1).
        let gates: Vec<f32> = (0..SEQ * HEADS)
            .map(|i| -pseudo_random((i as u64).wrapping_add(0xBEEF)).abs() - 0.01)
            .collect();
        let betas: Vec<f32> = (0..SEQ * HEADS)
            .map(|i| 0.5 + pseudo_random((i as u64).wrapping_add(0xCAFE)) * 0.45)
            .collect();
        let initial: Vec<f32> = (0..HEADS * KEY_DIM * VALUE_DIM)
            .map(|i| pseudo_random((i as u64).wrapping_add(0xF00D)) * 0.1)
            .collect();

        let (expected_outputs, expected_state) = delta_rule_sequence_reference(
            &queries, &keys, &values, &gates, &betas, &initial, SEQ, HEADS, KEY_DIM, VALUE_DIM,
        );

        let queries = Tensor::from_vec(queries, (1, SEQ, HEADS, KEY_DIM), &device).unwrap();
        let keys = Tensor::from_vec(keys, (1, SEQ, HEADS, KEY_DIM), &device).unwrap();
        let values = Tensor::from_vec(values, (1, SEQ, HEADS, VALUE_DIM), &device).unwrap();
        let gates = Tensor::from_vec(gates, (1, SEQ, HEADS), &device).unwrap();
        let betas = Tensor::from_vec(betas, (1, SEQ, HEADS), &device).unwrap();
        let initial = Tensor::from_vec(initial, (1, HEADS, KEY_DIM, VALUE_DIM), &device).unwrap();
        let initial_before = initial.to_dtype(DType::F32).unwrap().flatten_all().unwrap();

        // Tile sizes, then 0 for the chunked kernels (two chunks at SEQ = 96,
        // the second partial).
        for tile_size in [SEQ, 17, 0] {
            let (output, next_state) = if tile_size == 0 {
                try_chunked_deltanet_recurrence(&queries, &keys, &values, &gates, &betas, &initial)
                    .expect("chunked recurrence must engage on CUDA")
            } else {
                try_tiled_deltanet_recurrence(
                    &queries, &keys, &values, &gates, &betas, &initial, tile_size,
                )
                .unwrap_or_else(|| {
                    panic!("tiled recurrence must engage on CUDA (tile {tile_size})")
                })
            };
            assert_eq!(output.dims(), [1, SEQ, HEADS, VALUE_DIM]);
            assert_eq!(next_state.dims(), [1, HEADS, KEY_DIM, VALUE_DIM]);
            let actual_output = output
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let actual_state = next_state
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (index, (a, e)) in actual_output
                .iter()
                .zip(expected_outputs.iter())
                .enumerate()
            {
                assert!(
                    (a - e).abs() <= 1e-2 + e.abs() * 1e-3,
                    "tile {tile_size} output[{index}]: {a} != {e}"
                );
            }
            for (index, (a, e)) in actual_state.iter().zip(expected_state.iter()).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-2 + e.abs() * 1e-3,
                    "tile {tile_size} state[{index}]: {a} != {e}"
                );
            }
        }
        let initial_after = initial.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        assert_eq!(
            initial_before.to_vec1::<f32>().unwrap(),
            initial_after.to_vec1::<f32>().unwrap(),
            "the recurrence must treat the initial state as read-only"
        );
    }
}
