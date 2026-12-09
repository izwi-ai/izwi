//! Fused Gated DeltaNet single-token decode for Qwen3.6 linear-attention
//! layers.
//!
//! Two launches replace the per-layer Candle chain of about 49 ops:
//!
//! - [`conv_decode`]: the causal-conv step over the 3-slot history plus SiLU.
//!   It also returns the F32 copy of the input that becomes the ring's next
//!   slot.
//! - [`recurrent_decode`]: one block per value head. It runs the
//!   `softplus(alpha + dt_bias) * a` decay, `sigmoid(beta)`, q/k L2 norms, the
//!   delta-rule state update (state held in registers) and the gated RMSNorm,
//!   writing the out-projection input directly.
//!
//! Key heads are mapped by index (grouped: `v / repeats`, tiled:
//! `v % key_heads`), so no expanded q/k tensors are made. The previous state is
//! read-only and the next state is a fresh allocation, keeping state
//! publication transactional (snapshots may share the previous tensor).
//!
//! The CPU implementations are the portable reference for tests and the
//! load-time self-check.
use candle_core::{DType, Device, Result, Tensor};

/// Head width (key and value) the decode kernel is written for.
pub const HEAD_DIM: usize = 128;
/// Causal-conv taps the decode kernel is written for (3 history slots).
pub const CONV_TAPS: usize = 4;

/// Layout of one linear-attention layer's heads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnDecodeSpec {
    pub key_heads: usize,
    pub value_heads: usize,
    /// HF safetensors order (`value head v` reads key head `v / repeats`);
    /// false is llama.cpp's tiled order (`v % key_heads`).
    pub grouped: bool,
    pub norm_eps: f32,
}

impl GdnDecodeSpec {
    fn validate(&self) -> Result<()> {
        if self.key_heads == 0
            || self.value_heads == 0
            || !self.value_heads.is_multiple_of(self.key_heads)
        {
            candle_core::bail!("invalid DeltaNet head layout {self:?}")
        }
        Ok(())
    }

    pub fn conv_dim(&self) -> usize {
        (2 * self.key_heads + self.value_heads) * HEAD_DIM
    }

    fn key_head(&self, value_head: usize) -> usize {
        if self.grouped {
            value_head / (self.value_heads / self.key_heads)
        } else {
            value_head % self.key_heads
        }
    }
}

/// Whether the fused decode can serve this device and layer geometry. CUDA
/// needs SM80+; the CPU reference runs anywhere.
pub fn supported(device: &Device, head_k_dim: usize, head_v_dim: usize, conv_taps: usize) -> bool {
    if head_k_dim != HEAD_DIM || head_v_dim != HEAD_DIM || conv_taps != CONV_TAPS {
        return false;
    }
    match device {
        Device::Cpu => true,
        Device::Cuda(_) => super::fp8::device_is_sm80_or_newer(device),
        Device::Metal(_) => cfg!(feature = "metal"),
    }
}

/// Causal-conv decode step. `x` holds `conv_dim` activations (any shape),
/// `weight` is `[conv_dim, 4]` F32, and `history` is the three F32 slots oldest
/// first. Returns `(silu(conv) [conv_dim] F32, next history [3, conv_dim] F32)`,
/// the next history being `[history[1], history[2], float(x)]`, so the ring
/// advances in the same launch.
pub fn conv_decode(x: &Tensor, weight: &Tensor, history: [&Tensor; 3]) -> Result<(Tensor, Tensor)> {
    let conv_dim = x.elem_count();
    if weight.dims() != [conv_dim, CONV_TAPS]
        || weight.dtype() != DType::F32
        || history
            .iter()
            .any(|slot| slot.elem_count() != conv_dim || slot.dtype() != DType::F32)
        || !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        candle_core::bail!(
            "invalid DeltaNet conv decode contract: x {:?} {:?}, weight {:?}",
            x.dims(),
            x.dtype(),
            weight.dims()
        )
    }
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() {
        return cuda_impl::conv(x, weight, history, conv_dim);
    }
    #[cfg(feature = "metal")]
    if x.device().is_metal() {
        return crate::kernels::metal_qwen36moe::gdn_conv(x, weight, history, conv_dim);
    }
    if !x.device().is_cpu() {
        candle_core::bail!("fused DeltaNet conv decode has no implementation for this device")
    }
    let xs = host(x)?;
    let w = host(weight)?;
    let h = [host(history[0])?, host(history[1])?, host(history[2])?];
    let out = (0..conv_dim)
        .map(|c| {
            let wc = &w[c * CONV_TAPS..][..CONV_TAPS];
            let v = xs[c] * wc[3] + h[0][c] * wc[0] + h[1][c] * wc[1] + h[2][c] * wc[2];
            v / (1.0 + (-v).exp())
        })
        .collect::<Vec<_>>();
    let next = [h[1].as_slice(), h[2].as_slice(), xs.as_slice()].concat();
    Ok((
        Tensor::from_vec(out, conv_dim, x.device())?,
        Tensor::from_vec(next, (3, conv_dim), x.device())?,
    ))
}

/// Recurrent decode step for one token.
///
/// - `conv`: `[conv_dim]` F32 from [`conv_decode`].
/// - `z`: `value_heads * 128` gate activations.
/// - `beta_raw`, `alpha`: `value_heads` pre-activation projections, in `z`'s
///   dtype.
/// - `dt_bias`, `a`: `value_heads` F32, with `a = -exp(A_log)`.
/// - `norm_weight`: `[128]` F32.
/// - `state`: `[1, value_heads, 128, 128]` F32.
///
/// Returns `(y [value_heads * 128] in z's dtype, next state [1, Hv, 128, 128] F32)`.
#[allow(clippy::too_many_arguments)]
pub fn recurrent_decode(
    conv: &Tensor,
    z: &Tensor,
    beta_raw: &Tensor,
    alpha: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm_weight: &Tensor,
    state: &Tensor,
    spec: &GdnDecodeSpec,
) -> Result<(Tensor, Tensor)> {
    recurrent_contract(
        conv,
        z,
        beta_raw,
        alpha,
        dt_bias,
        a,
        norm_weight,
        state,
        spec,
    )?;
    let (hv, d) = (spec.value_heads, HEAD_DIM);
    let dtype = z.dtype();
    #[cfg(feature = "cuda")]
    if conv.device().is_cuda() {
        return cuda_impl::recurrent(
            conv,
            z,
            beta_raw,
            alpha,
            dt_bias,
            a,
            norm_weight,
            state,
            spec,
        );
    }
    #[cfg(feature = "metal")]
    if conv.device().is_metal() {
        return crate::kernels::metal_qwen36moe::gdn_decode(
            conv,
            z,
            beta_raw,
            alpha,
            dt_bias,
            a,
            norm_weight,
            state,
            spec,
        );
    }
    if !conv.device().is_cpu() {
        candle_core::bail!("fused DeltaNet decode has no implementation for this device")
    }
    let (y, next) = recurrent_reference(
        &host(conv)?,
        &host(z)?,
        &host(beta_raw)?,
        &host(alpha)?,
        &host(dt_bias)?,
        &host(a)?,
        &host(norm_weight)?,
        &host(state)?,
        spec,
    );
    Ok((
        Tensor::from_vec(y, hv * d, conv.device())?.to_dtype(dtype)?,
        Tensor::from_vec(next, (1, hv, d, d), conv.device())?,
    ))
}

/// The contract of one token's [`recurrent_decode`] inputs.
#[allow(clippy::too_many_arguments)]
fn recurrent_contract(
    conv: &Tensor,
    z: &Tensor,
    beta_raw: &Tensor,
    alpha: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm_weight: &Tensor,
    state: &Tensor,
    spec: &GdnDecodeSpec,
) -> Result<()> {
    spec.validate()?;
    let (hv, d) = (spec.value_heads, HEAD_DIM);
    let dtype = z.dtype();
    if conv.elem_count() != spec.conv_dim()
        || conv.dtype() != DType::F32
        || z.elem_count() != hv * d
        || beta_raw.elem_count() != hv
        || alpha.elem_count() != hv
        || beta_raw.dtype() != dtype
        || alpha.dtype() != dtype
        || !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || dt_bias.elem_count() != hv
        || a.elem_count() != hv
        || dt_bias.dtype() != DType::F32
        || a.dtype() != DType::F32
        || norm_weight.dims() != [d]
        || norm_weight.dtype() != DType::F32
        || state.elem_count() != hv * d * d
        || state.dtype() != DType::F32
    {
        candle_core::bail!("invalid DeltaNet recurrent decode contract for {spec:?}")
    }
    Ok(())
}

/// Whether [`conv_span`] and [`recurrent_span`] run on `device`'s kernels:
/// Metal (CUDA prefills long spans with the chunked kernels instead). The
/// CPU references run anywhere.
pub fn span_supported(device: &Device) -> bool {
    matches!(device, Device::Metal(_)) && cfg!(feature = "metal")
}

/// [`conv_decode`] over a span: `x` `[tokens, conv_dim]`, history the three
/// slots before the span (oldest first). Returns `(silu(conv) [tokens,
/// conv_dim] F32, next history [3, conv_dim] F32)`. Each token's arithmetic
/// is [`conv_decode`]'s, so the span equals the token loop bit for bit.
pub fn conv_span(x: &Tensor, weight: &Tensor, history: [&Tensor; 3]) -> Result<(Tensor, Tensor)> {
    let (tokens, conv_dim) = x.dims2()?;
    if tokens == 0
        || weight.dims() != [conv_dim, CONV_TAPS]
        || weight.dtype() != DType::F32
        || history
            .iter()
            .any(|slot| slot.elem_count() != conv_dim || slot.dtype() != DType::F32)
        || !matches!(x.dtype(), DType::F32 | DType::F16)
    {
        candle_core::bail!(
            "invalid DeltaNet conv span contract: x {:?} {:?}, weight {:?}",
            x.dims(),
            x.dtype(),
            weight.dims()
        )
    }
    #[cfg(feature = "metal")]
    if x.device().is_metal() {
        return crate::kernels::metal_qwen36moe::gdn_conv_span(
            x, weight, history, conv_dim, tokens,
        );
    }
    if !x.device().is_cpu() {
        candle_core::bail!("DeltaNet conv span has no implementation for this device")
    }
    let mut slots = [history[0].clone(), history[1].clone(), history[2].clone()];
    let mut outputs = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let (out, next) = conv_decode(&x.get(t)?, weight, [&slots[0], &slots[1], &slots[2]])?;
        slots = [next.get(0)?, next.get(1)?, next.get(2)?];
        outputs.push(out);
    }
    Ok((Tensor::stack(&outputs, 0)?, Tensor::stack(&slots, 0)?))
}

/// [`recurrent_decode`] over a span: `conv` `[tokens, conv_dim]` from
/// [`conv_span`], `z` `[tokens, value_heads * 128]`, `beta_raw` and `alpha`
/// `[tokens, value_heads]` in `z`'s dtype; the other inputs as
/// [`recurrent_decode`]'s. Returns `(y [tokens, value_heads * 128] in z's
/// dtype, next state [1, Hv, 128, 128] F32)`. The kernel holds each head's
/// state in registers from token to token and does each token's arithmetic
/// exactly as [`recurrent_decode`], so the span equals the token loop bit
/// for bit.
#[allow(clippy::too_many_arguments)]
pub fn recurrent_span(
    conv: &Tensor,
    z: &Tensor,
    beta_raw: &Tensor,
    alpha: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm_weight: &Tensor,
    state: &Tensor,
    spec: &GdnDecodeSpec,
) -> Result<(Tensor, Tensor)> {
    spec.validate()?;
    let (hv, d) = (spec.value_heads, HEAD_DIM);
    let (tokens, conv_dim) = conv.dims2()?;
    if tokens == 0
        || conv_dim != spec.conv_dim()
        || z.dims() != [tokens, hv * d]
        || beta_raw.dims() != [tokens, hv]
        || alpha.dims() != [tokens, hv]
    {
        candle_core::bail!("invalid DeltaNet recurrent span contract for {spec:?}")
    }
    #[cfg(feature = "metal")]
    if conv.device().is_metal() {
        // The per-token contract checks dtypes and the other shapes.
        recurrent_contract(
            &conv.get(0)?,
            &z.get(0)?,
            &beta_raw.get(0)?,
            &alpha.get(0)?,
            dt_bias,
            a,
            norm_weight,
            state,
            spec,
        )?;
        return crate::kernels::metal_qwen36moe::gdn_decode_span(
            conv,
            z,
            beta_raw,
            alpha,
            dt_bias,
            a,
            norm_weight,
            state,
            spec,
            tokens,
        );
    }
    if !conv.device().is_cpu() {
        candle_core::bail!("DeltaNet recurrent span has no implementation for this device")
    }
    let mut state = state.clone();
    let mut outputs = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let (y, next) = recurrent_decode(
            &conv.get(t)?,
            &z.get(t)?,
            &beta_raw.get(t)?,
            &alpha.get(t)?,
            dt_bias,
            a,
            norm_weight,
            &state,
            spec,
        )?;
        state = next;
        outputs.push(y);
    }
    Ok((Tensor::stack(&outputs, 0)?, state))
}

/// Where a CUDA-graph decode step finds one layer's state: `table[slot..slot +
/// TABLE_ENTRIES]` in a device table of addresses that the host refreshes
/// before each replay. A captured graph bakes kernel arguments, but each step
/// reads the previous state and writes fresh state tensors at new addresses.
/// Entries, in order: conv history slots h0, h1, h2 (oldest first), the next
/// conv history `[3, conv_dim]`, the recurrent state in, the recurrent state
/// out. All F32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateTable {
    pub address: u64,
    pub slot: usize,
}

/// Table entries per DeltaNet layer (see [`StateTable`]).
pub const TABLE_ENTRIES: usize = 6;

/// [`conv_decode`] with the history in and out taken from `table`; returns
/// the conv output. CUDA only.
#[cfg(feature = "cuda")]
pub fn conv_decode_table(x: &Tensor, weight: &Tensor, table: StateTable) -> Result<Tensor> {
    let conv_dim = x.elem_count();
    if weight.dims() != [conv_dim, CONV_TAPS]
        || weight.dtype() != DType::F32
        || !matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        || !x.device().is_cuda()
    {
        candle_core::bail!(
            "invalid table DeltaNet conv contract: x {:?} {:?} on {:?}, weight {:?}",
            x.dims(),
            x.dtype(),
            x.device().location(),
            weight.dims()
        )
    }
    cuda_impl::conv_table(x, weight, table, conv_dim)
}

/// [`recurrent_decode`] with the state in and out taken from `table`; returns
/// `y`. CUDA only.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn recurrent_decode_table(
    conv: &Tensor,
    z: &Tensor,
    beta_raw: &Tensor,
    alpha: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm_weight: &Tensor,
    table: StateTable,
    spec: &GdnDecodeSpec,
) -> Result<Tensor> {
    spec.validate()?;
    let (hv, d) = (spec.value_heads, HEAD_DIM);
    let dtype = z.dtype();
    if conv.elem_count() != spec.conv_dim()
        || conv.dtype() != DType::F32
        || z.elem_count() != hv * d
        || beta_raw.elem_count() != hv
        || alpha.elem_count() != hv
        || beta_raw.dtype() != dtype
        || alpha.dtype() != dtype
        || !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || dt_bias.elem_count() != hv
        || a.elem_count() != hv
        || dt_bias.dtype() != DType::F32
        || a.dtype() != DType::F32
        || norm_weight.dims() != [d]
        || norm_weight.dtype() != DType::F32
        || !conv.device().is_cuda()
    {
        candle_core::bail!("invalid table DeltaNet recurrent decode contract for {spec:?}")
    }
    cuda_impl::recurrent_table(
        conv,
        z,
        beta_raw,
        alpha,
        dt_bias,
        a,
        norm_weight,
        table,
        spec,
    )
}

/// One row's [`TABLE_ENTRIES`] for [`decode_rows`]: its conv history slots
/// (oldest first), the buffer for its next history `[3, conv_dim]`, its
/// recurrent state in and the buffer for its state out (`[Hv, 128, 128]`).
/// The kernels read and write through these raw addresses, so every buffer's
/// dtype, layout and size is checked here. CUDA only.
#[cfg(feature = "cuda")]
pub fn row_entries(
    history: [&Tensor; 3],
    history_out: &Tensor,
    state: &Tensor,
    state_out: &Tensor,
    spec: &GdnDecodeSpec,
) -> Result<[u64; TABLE_ENTRIES]> {
    spec.validate()?;
    let conv_dim = spec.conv_dim();
    let state_len = spec.value_heads * HEAD_DIM * HEAD_DIM;
    if history.iter().any(|slot| slot.elem_count() != conv_dim)
        || history_out.elem_count() != 3 * conv_dim
        || state.elem_count() != state_len
        || state_out.elem_count() != state_len
    {
        candle_core::bail!("invalid batched DeltaNet row buffers for {spec:?}")
    }
    Ok([
        f32_address(history[0])?,
        f32_address(history[1])?,
        f32_address(history[2])?,
        f32_address(history_out)?,
        f32_address(state)?,
        f32_address(state_out)?,
    ])
}

/// One DeltaNet layer's decode for `rows` rows in two launches instead of two
/// per row: the conv step, then the recurrence and gated norm, each over a
/// (tiles or value heads, rows) grid. Row r takes row r of `x`
/// (`[rows, conv_dim]`), `z` (`[rows, Hv*128]`) and `beta_raw` / `alpha`
/// (`[rows, Hv]`), and its state addresses from
/// `table[r * TABLE_ENTRIES..]` (see [`row_entries`]); returns
/// `y` `[rows, Hv*128]`. Each row's arithmetic is [`conv_decode`] then
/// [`recurrent_decode`]'s. CUDA only.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn decode_rows(
    x: &Tensor,
    weight: &Tensor,
    z: &Tensor,
    beta_raw: &Tensor,
    alpha: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm_weight: &Tensor,
    table: &super::segment_graph::DeviceTable,
    rows: usize,
    spec: &GdnDecodeSpec,
) -> Result<Tensor> {
    decode_rows_in(
        x,
        weight,
        z,
        beta_raw,
        alpha,
        dt_bias,
        a,
        norm_weight,
        RowsTable::of(table, 0),
        rows,
        spec,
    )
}

/// A [`decode_rows_in`] table by address: one layer's rows start at entry
/// `first_entry` of a device table of `entries` entries at `address`, so one
/// table can address every layer of a step (a captured graph's, say).
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowsTable {
    pub address: u64,
    pub entries: usize,
    pub first_entry: usize,
}

#[cfg(feature = "cuda")]
impl RowsTable {
    pub fn of(table: &super::segment_graph::DeviceTable, first_entry: usize) -> Self {
        Self {
            address: table.address(),
            entries: table.entries(),
            first_entry,
        }
    }
}

/// [`decode_rows`] with the rows' entries from `table.first_entry` on.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn decode_rows_in(
    x: &Tensor,
    weight: &Tensor,
    z: &Tensor,
    beta_raw: &Tensor,
    alpha: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm_weight: &Tensor,
    table: RowsTable,
    rows: usize,
    spec: &GdnDecodeSpec,
) -> Result<Tensor> {
    spec.validate()?;
    let (hv, d) = (spec.value_heads, HEAD_DIM);
    let conv_dim = spec.conv_dim();
    let dtype = z.dtype();
    if rows == 0
        || table.address == 0
        || table
            .first_entry
            .checked_add(rows * TABLE_ENTRIES)
            .is_none_or(|end| end > table.entries)
        || x.elem_count() != rows * conv_dim
        || weight.dims() != [conv_dim, CONV_TAPS]
        || weight.dtype() != DType::F32
        || x.dtype() != dtype
        || z.elem_count() != rows * hv * d
        || beta_raw.elem_count() != rows * hv
        || alpha.elem_count() != rows * hv
        || beta_raw.dtype() != dtype
        || alpha.dtype() != dtype
        || !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || dt_bias.elem_count() != hv
        || a.elem_count() != hv
        || dt_bias.dtype() != DType::F32
        || a.dtype() != DType::F32
        || norm_weight.dims() != [d]
        || norm_weight.dtype() != DType::F32
        || !x.device().is_cuda()
    {
        candle_core::bail!("invalid batched DeltaNet decode contract for {rows} rows of {spec:?}")
    }
    cuda_impl::decode_rows(
        x,
        weight,
        z,
        beta_raw,
        alpha,
        dt_bias,
        a,
        norm_weight,
        table.address + (table.first_entry * std::mem::size_of::<u64>()) as u64,
        rows,
        spec,
    )
}

/// The recurrence and gated norm half of [`decode_rows_in`] for `rows` rows
/// whose conv step already ran: `conv` is `[rows, conv_dim]` F32 (the
/// activated conv outputs), and each row's recurrent state in and out comes
/// from entries 4 and 5 of its table entries. For a family whose conv
/// history layout differs from [`conv_decode`]'s (Qwen3.8's channel-major
/// `[C, 3]`), which runs its own conv over the same table. CUDA only.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn recurrent_decode_rows_in(
    conv: &Tensor,
    z: &Tensor,
    beta_raw: &Tensor,
    alpha: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    norm_weight: &Tensor,
    table: RowsTable,
    rows: usize,
    spec: &GdnDecodeSpec,
) -> Result<Tensor> {
    spec.validate()?;
    let (hv, d) = (spec.value_heads, HEAD_DIM);
    let dtype = z.dtype();
    if rows == 0
        || table.address == 0
        || table
            .first_entry
            .checked_add(rows * TABLE_ENTRIES)
            .is_none_or(|end| end > table.entries)
        || conv.elem_count() != rows * spec.conv_dim()
        || conv.dtype() != DType::F32
        || z.elem_count() != rows * hv * d
        || beta_raw.elem_count() != rows * hv
        || alpha.elem_count() != rows * hv
        || beta_raw.dtype() != dtype
        || alpha.dtype() != dtype
        || !matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
        || dt_bias.elem_count() != hv
        || a.elem_count() != hv
        || dt_bias.dtype() != DType::F32
        || a.dtype() != DType::F32
        || norm_weight.dims() != [d]
        || norm_weight.dtype() != DType::F32
        || !conv.device().is_cuda()
    {
        candle_core::bail!(
            "invalid batched DeltaNet recurrence contract for {rows} rows of {spec:?}"
        )
    }
    cuda_impl::recurrent_rows(
        conv,
        z,
        beta_raw,
        alpha,
        dt_bias,
        a,
        norm_weight,
        table.address + (table.first_entry * std::mem::size_of::<u64>()) as u64,
        rows,
        spec,
    )
}

/// `len` F32 values on `device`, uninitialised on CUDA (zeros elsewhere): a
/// state buffer the row kernels write in full before anything reads it.
pub fn uninit_f32(len: usize, device: &Device) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(cuda) = device {
        use candle_core::backend::BackendDevice;
        // SAFETY: the caller hands the buffer to a kernel that writes every
        // element before it is read or published.
        let storage = unsafe { cuda.alloc_uninit(&candle_core::Shape::from(len), DType::F32)? };
        return Ok(Tensor::from_storage(
            candle_core::Storage::Cuda(storage),
            len,
            candle_core::op::BackpropOp::none(),
            false,
        ));
    }
    Tensor::zeros(len, DType::F32, device)
}

/// Device address of a contiguous F32 CUDA tensor's first element, for a
/// [`StateTable`].
#[cfg(feature = "cuda")]
pub fn f32_address(tensor: &Tensor) -> Result<u64> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    let (storage, layout) = tensor.storage_and_layout();
    let candle_core::Storage::Cuda(cuda) = &*storage else {
        candle_core::bail!("DeltaNet state table entries must be CUDA tensors")
    };
    if tensor.dtype() != DType::F32 || !layout.is_contiguous() {
        candle_core::bail!("DeltaNet state table entries must be contiguous F32")
    }
    let stream = tensor.device().as_cuda_device()?.cuda_stream();
    let (base, _guard) = cuda.as_cuda_slice::<f32>()?.device_ptr(&stream);
    Ok(base + (layout.start_offset() * std::mem::size_of::<f32>()) as u64)
}

fn host(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

#[allow(clippy::too_many_arguments)]
fn recurrent_reference(
    conv: &[f32],
    z: &[f32],
    beta_raw: &[f32],
    alpha: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    norm_weight: &[f32],
    state: &[f32],
    spec: &GdnDecodeSpec,
) -> (Vec<f32>, Vec<f32>) {
    let d = HEAD_DIM;
    let key_width = spec.key_heads * d;
    let mut y = vec![0f32; spec.value_heads * d];
    let mut next = vec![0f32; state.len()];
    for h in 0..spec.value_heads {
        let kh = spec.key_head(h);
        let q = &conv[kh * d..][..d];
        let k = &conv[key_width + kh * d..][..d];
        let v = &conv[2 * key_width + h * d..][..d];
        let qsum: f32 = q.iter().map(|x| x * x).sum();
        let ksum: f32 = k.iter().map(|x| x * x).sum();
        let qscale = 1.0 / ((qsum + 1e-6).sqrt() * (d as f32).sqrt());
        let knorm = 1.0 / (ksum + 1e-6).sqrt();
        let gate_in = alpha[h] + dt_bias[h];
        let softplus = gate_in.max(0.0) + (-gate_in.abs()).exp().ln_1p();
        let decay = (softplus * a[h]).exp();
        let beta = 1.0 / (1.0 + (-beta_raw[h]).exp());
        let s_in = &state[h * d * d..][..d * d];
        let s_out = &mut next[h * d * d..][..d * d];
        let mut o = vec![0f32; d];
        for col in 0..d {
            let recalled: f32 = (0..d)
                .map(|row| k[row] * knorm * (s_in[row * d + col] * decay))
                .sum();
            let delta = (v[col] - recalled) * beta;
            for row in 0..d {
                let updated = (k[row] * knorm).mul_add(delta, s_in[row * d + col] * decay);
                s_out[row * d + col] = updated;
                o[col] += q[row] * qscale * updated;
            }
        }
        let mean_sq = o.iter().map(|x| x * x).sum::<f32>() / d as f32;
        let inv = 1.0 / (mean_sq + spec.norm_eps).sqrt();
        for col in 0..d {
            let zz = z[h * d + col];
            let gate = zz / (1.0 + (-zz).exp());
            y[h * d + col] = o[col] * inv * norm_weight[col] * gate;
        }
    }
    (y, next)
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::{GdnDecodeSpec, HEAD_DIM};
    use candle_core::cuda_backend::cudarc::driver::{
        CudaSlice, CudaView, LaunchConfig, PushKernelArg,
    };
    use candle_core::cuda_backend::{CudaDType, CudaDevice, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{CudaStorage, DType, Result, Shape, Storage, Tensor};

    const MODULE: &str = "izwi_qwen36moe";

    fn view<'a, T: CudaDType>(storage: &'a Storage, tensor: &Tensor) -> Result<CudaView<'a, T>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("fused DeltaNet inputs must be CUDA tensors")
        };
        let Some((start, end)) = tensor.layout().contiguous_offsets() else {
            candle_core::bail!("fused DeltaNet inputs must be contiguous")
        };
        Ok(cuda.as_cuda_slice::<T>()?.slice(start..end))
    }

    fn wrap<T: CudaDType>(slice: CudaSlice<T>, device: &CudaDevice, shape: Shape) -> Tensor {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, device.clone())),
            shape,
            BackpropOp::none(),
            false,
        )
    }

    pub(super) fn conv(
        x: &Tensor,
        weight: &Tensor,
        history: [&Tensor; 3],
        conv_dim: usize,
    ) -> Result<(Tensor, Tensor)> {
        let device = x.device().as_cuda_device()?;
        let x = x.contiguous()?;
        let weight = weight.contiguous()?;
        let h = [
            history[0].contiguous()?,
            history[1].contiguous()?,
            history[2].contiguous()?,
        ];
        let (x_storage, _) = x.storage_and_layout();
        let (w_storage, _) = weight.storage_and_layout();
        let (h0_storage, _) = h[0].storage_and_layout();
        let (h1_storage, _) = h[1].storage_and_layout();
        let (h2_storage, _) = h[2].storage_and_layout();
        let w = view::<f32>(&w_storage, &weight)?;
        let h0 = view::<f32>(&h0_storage, &h[0])?;
        let h1 = view::<f32>(&h1_storage, &h[1])?;
        let h2 = view::<f32>(&h2_storage, &h[2])?;
        // SAFETY: one thread writes each channel of both outputs.
        let out = unsafe { device.alloc::<f32>(conv_dim)? };
        let next = unsafe { device.alloc::<f32>(3 * conv_dim)? };
        let config = LaunchConfig {
            grid_dim: ((conv_dim as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! launch {
            ($ty:ty, $name:literal) => {{
                let xv = view::<$ty>(&x_storage, &x)?;
                let function = device.get_or_load_custom_func(
                    $name,
                    MODULE,
                    super::super::cuda_ptx::QWEN36MOE,
                )?;
                let mut builder = function.builder();
                builder.arg(&xv);
                builder.arg(&w);
                builder.arg(&h0);
                builder.arg(&h1);
                builder.arg(&h2);
                builder.arg(&out);
                builder.arg(&next);
                candle_core::builder_arg!(builder, conv_dim as i32);
                // SAFETY: argument order and types match the kernel signature.
                unsafe { builder.launch(config) }.w()?;
            }};
        }
        match x.dtype() {
            DType::BF16 => launch!(half::bf16, "qwen36moe_gdn_conv_bf16"),
            DType::F16 => launch!(half::f16, "qwen36moe_gdn_conv_f16"),
            DType::F32 => launch!(f32, "qwen36moe_gdn_conv_f32"),
            other => candle_core::bail!("fused DeltaNet conv does not support {other:?}"),
        }
        Ok((
            wrap(out, device, Shape::from(conv_dim)),
            wrap(next, device, Shape::from((3, conv_dim))),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn recurrent(
        conv: &Tensor,
        z: &Tensor,
        beta_raw: &Tensor,
        alpha: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
        norm_weight: &Tensor,
        state: &Tensor,
        spec: &GdnDecodeSpec,
    ) -> Result<(Tensor, Tensor)> {
        let device = conv.device().as_cuda_device()?;
        let (hv, d) = (spec.value_heads, HEAD_DIM);
        let tensors =
            [conv, z, beta_raw, alpha, dt_bias, a, norm_weight, state].map(|t| t.contiguous());
        let [conv, z, beta_raw, alpha, dt_bias, a, norm_weight, state] = tensors;
        let (conv, z, beta_raw, alpha) = (conv?, z?, beta_raw?, alpha?);
        let (dt_bias, a, norm_weight, state) = (dt_bias?, a?, norm_weight?, state?);
        let (conv_s, _) = conv.storage_and_layout();
        let (z_s, _) = z.storage_and_layout();
        let (b_s, _) = beta_raw.storage_and_layout();
        let (al_s, _) = alpha.storage_and_layout();
        let (dt_s, _) = dt_bias.storage_and_layout();
        let (a_s, _) = a.storage_and_layout();
        let (n_s, _) = norm_weight.storage_and_layout();
        let (st_s, _) = state.storage_and_layout();
        let conv_v = view::<f32>(&conv_s, &conv)?;
        let dt_v = view::<f32>(&dt_s, &dt_bias)?;
        let a_v = view::<f32>(&a_s, &a)?;
        let n_v = view::<f32>(&n_s, &norm_weight)?;
        let st_v = view::<f32>(&st_s, &state)?;
        // SAFETY: every state element and every output channel is written.
        let next = unsafe { device.alloc::<f32>(hv * d * d)? };
        let config = LaunchConfig {
            grid_dim: (hv as u32, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! launch {
            ($ty:ty, $name:literal) => {{
                let zv = view::<$ty>(&z_s, &z)?;
                let bv = view::<$ty>(&b_s, &beta_raw)?;
                let alv = view::<$ty>(&al_s, &alpha)?;
                // SAFETY: the kernel writes every output channel.
                let y = unsafe { device.alloc::<$ty>(hv * d)? };
                let function = device.get_or_load_custom_func(
                    $name,
                    MODULE,
                    super::super::cuda_ptx::QWEN36MOE,
                )?;
                let mut builder = function.builder();
                builder.arg(&conv_v);
                builder.arg(&zv);
                builder.arg(&bv);
                builder.arg(&alv);
                builder.arg(&dt_v);
                builder.arg(&a_v);
                builder.arg(&n_v);
                builder.arg(&st_v);
                builder.arg(&next);
                builder.arg(&y);
                candle_core::builder_arg!(
                    builder,
                    spec.key_heads as i32,
                    spec.value_heads as i32,
                    i32::from(spec.grouped),
                    spec.norm_eps
                );
                // SAFETY: validated layout; argument order matches the kernel.
                unsafe { builder.launch(config) }.w()?;
                wrap(y, device, Shape::from(hv * d))
            }};
        }
        let y = match z.dtype() {
            DType::BF16 => launch!(half::bf16, "qwen36moe_gdn_decode_bf16"),
            DType::F16 => launch!(half::f16, "qwen36moe_gdn_decode_f16"),
            DType::F32 => launch!(f32, "qwen36moe_gdn_decode_f32"),
            other => candle_core::bail!("fused DeltaNet decode does not support {other:?}"),
        };
        Ok((y, wrap(next, device, Shape::from((1, hv, d, d)))))
    }

    pub(super) fn conv_table(
        x: &Tensor,
        weight: &Tensor,
        table: super::StateTable,
        conv_dim: usize,
    ) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let x = x.contiguous()?;
        let weight = weight.contiguous()?;
        let (x_storage, _) = x.storage_and_layout();
        let (w_storage, _) = weight.storage_and_layout();
        let w = view::<f32>(&w_storage, &weight)?;
        // SAFETY: one thread writes each output channel.
        let out = unsafe { device.alloc::<f32>(conv_dim)? };
        let config = LaunchConfig {
            grid_dim: ((conv_dim as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! launch {
            ($ty:ty, $name:literal) => {{
                let xv = view::<$ty>(&x_storage, &x)?;
                let function = device.get_or_load_custom_func(
                    $name,
                    MODULE,
                    super::super::cuda_ptx::QWEN36MOE,
                )?;
                let mut builder = function.builder();
                builder.arg(&xv);
                builder.arg(&w);
                candle_core::builder_arg!(builder, table.address, table.slot as i32);
                builder.arg(&out);
                candle_core::builder_arg!(builder, conv_dim as i32);
                // SAFETY: argument order and types match the kernel; the table
                // entries are valid F32 buffers of the documented sizes.
                unsafe { builder.launch(config) }.w()?;
            }};
        }
        match x.dtype() {
            DType::BF16 => launch!(half::bf16, "qwen36moe_gdn_conv_table_bf16"),
            DType::F16 => launch!(half::f16, "qwen36moe_gdn_conv_table_f16"),
            DType::F32 => launch!(f32, "qwen36moe_gdn_conv_table_f32"),
            other => candle_core::bail!("fused DeltaNet conv does not support {other:?}"),
        }
        Ok(wrap(out, device, Shape::from(conv_dim)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn recurrent_table(
        conv: &Tensor,
        z: &Tensor,
        beta_raw: &Tensor,
        alpha: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
        norm_weight: &Tensor,
        table: super::StateTable,
        spec: &GdnDecodeSpec,
    ) -> Result<Tensor> {
        let device = conv.device().as_cuda_device()?;
        let (hv, d) = (spec.value_heads, HEAD_DIM);
        let tensors = [conv, z, beta_raw, alpha, dt_bias, a, norm_weight].map(|t| t.contiguous());
        let [conv, z, beta_raw, alpha, dt_bias, a, norm_weight] = tensors;
        let (conv, z, beta_raw, alpha) = (conv?, z?, beta_raw?, alpha?);
        let (dt_bias, a, norm_weight) = (dt_bias?, a?, norm_weight?);
        let (conv_s, _) = conv.storage_and_layout();
        let (z_s, _) = z.storage_and_layout();
        let (b_s, _) = beta_raw.storage_and_layout();
        let (al_s, _) = alpha.storage_and_layout();
        let (dt_s, _) = dt_bias.storage_and_layout();
        let (a_s, _) = a.storage_and_layout();
        let (n_s, _) = norm_weight.storage_and_layout();
        let conv_v = view::<f32>(&conv_s, &conv)?;
        let dt_v = view::<f32>(&dt_s, &dt_bias)?;
        let a_v = view::<f32>(&a_s, &a)?;
        let n_v = view::<f32>(&n_s, &norm_weight)?;
        let config = LaunchConfig {
            grid_dim: (hv as u32, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! launch {
            ($ty:ty, $name:literal) => {{
                let zv = view::<$ty>(&z_s, &z)?;
                let bv = view::<$ty>(&b_s, &beta_raw)?;
                let alv = view::<$ty>(&al_s, &alpha)?;
                // SAFETY: the kernel writes every output channel.
                let y = unsafe { device.alloc::<$ty>(hv * d)? };
                let function = device.get_or_load_custom_func(
                    $name,
                    MODULE,
                    super::super::cuda_ptx::QWEN36MOE,
                )?;
                let mut builder = function.builder();
                builder.arg(&conv_v);
                builder.arg(&zv);
                builder.arg(&bv);
                builder.arg(&alv);
                builder.arg(&dt_v);
                builder.arg(&a_v);
                builder.arg(&n_v);
                candle_core::builder_arg!(builder, table.address, table.slot as i32);
                builder.arg(&y);
                candle_core::builder_arg!(
                    builder,
                    spec.key_heads as i32,
                    spec.value_heads as i32,
                    i32::from(spec.grouped),
                    spec.norm_eps
                );
                // SAFETY: argument order and types match the kernel; the table
                // entries are valid F32 buffers of the documented sizes.
                unsafe { builder.launch(config) }.w()?;
                wrap(y, device, Shape::from(hv * d))
            }};
        }
        Ok(match z.dtype() {
            DType::BF16 => launch!(half::bf16, "qwen36moe_gdn_decode_table_bf16"),
            DType::F16 => launch!(half::f16, "qwen36moe_gdn_decode_table_f16"),
            DType::F32 => launch!(f32, "qwen36moe_gdn_decode_table_f32"),
            other => candle_core::bail!("fused DeltaNet decode does not support {other:?}"),
        })
    }

    /// The decode half of [`decode_rows`]: the multi-row recurrence over an
    /// already computed `[rows, conv_dim]` F32 conv buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn recurrent_rows(
        conv: &Tensor,
        z: &Tensor,
        beta_raw: &Tensor,
        alpha: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
        norm_weight: &Tensor,
        table: u64,
        rows: usize,
        spec: &GdnDecodeSpec,
    ) -> Result<Tensor> {
        let device = z.device().as_cuda_device()?;
        let (hv, d) = (spec.value_heads, HEAD_DIM);
        let conv_dim = spec.conv_dim();
        let tensors = [conv, z, beta_raw, alpha, dt_bias, a, norm_weight].map(|t| t.contiguous());
        let [conv, z, beta_raw, alpha, dt_bias, a, norm_weight] = tensors;
        let (conv, z, beta_raw, alpha) = (conv?, z?, beta_raw?, alpha?);
        let (dt_bias, a, norm_weight) = (dt_bias?, a?, norm_weight?);
        let (c_s, _) = conv.storage_and_layout();
        let (z_s, _) = z.storage_and_layout();
        let (b_s, _) = beta_raw.storage_and_layout();
        let (al_s, _) = alpha.storage_and_layout();
        let (dt_s, _) = dt_bias.storage_and_layout();
        let (a_s, _) = a.storage_and_layout();
        let (n_s, _) = norm_weight.storage_and_layout();
        let conv_v = view::<f32>(&c_s, &conv)?;
        let dt_v = view::<f32>(&dt_s, &dt_bias)?;
        let a_v = view::<f32>(&a_s, &a)?;
        let n_v = view::<f32>(&n_s, &norm_weight)?;
        let decode_config = LaunchConfig {
            grid_dim: (hv as u32, rows as u32, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! launch {
            ($ty:ty, $decode:literal) => {{
                let zv = view::<$ty>(&z_s, &z)?;
                let bv = view::<$ty>(&b_s, &beta_raw)?;
                let alv = view::<$ty>(&al_s, &alpha)?;
                // SAFETY: the decode kernel writes every output channel.
                let y = unsafe { device.alloc::<$ty>(rows * hv * d)? };
                let function = device.get_or_load_custom_func(
                    $decode,
                    MODULE,
                    super::super::cuda_ptx::QWEN36MOE,
                )?;
                let mut builder = function.builder();
                builder.arg(&conv_v);
                candle_core::builder_arg!(builder, conv_dim as i64);
                builder.arg(&zv);
                candle_core::builder_arg!(builder, (hv * d) as i64);
                builder.arg(&bv);
                candle_core::builder_arg!(builder, hv as i64);
                builder.arg(&alv);
                candle_core::builder_arg!(builder, hv as i64);
                builder.arg(&dt_v);
                builder.arg(&a_v);
                builder.arg(&n_v);
                candle_core::builder_arg!(builder, table, 0i32);
                builder.arg(&y);
                candle_core::builder_arg!(
                    builder,
                    spec.key_heads as i32,
                    spec.value_heads as i32,
                    i32::from(spec.grouped),
                    spec.norm_eps
                );
                // SAFETY: argument order and types match the kernel; every
                // row's table entries address valid F32 state buffers.
                unsafe { builder.launch(decode_config) }.w()?;
                wrap(y, device, Shape::from((rows, hv * d)))
            }};
        }
        Ok(match z.dtype() {
            DType::BF16 => launch!(half::bf16, "qwen36moe_gdn_decode_rows_bf16"),
            DType::F16 => launch!(half::f16, "qwen36moe_gdn_decode_rows_f16"),
            DType::F32 => launch!(f32, "qwen36moe_gdn_decode_rows_f32"),
            other => candle_core::bail!("batched DeltaNet decode does not support {other:?}"),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_rows(
        x: &Tensor,
        weight: &Tensor,
        z: &Tensor,
        beta_raw: &Tensor,
        alpha: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
        norm_weight: &Tensor,
        table: u64,
        rows: usize,
        spec: &GdnDecodeSpec,
    ) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let (hv, d) = (spec.value_heads, HEAD_DIM);
        let conv_dim = spec.conv_dim();
        let tensors =
            [x, weight, z, beta_raw, alpha, dt_bias, a, norm_weight].map(|t| t.contiguous());
        let [x, weight, z, beta_raw, alpha, dt_bias, a, norm_weight] = tensors;
        let (x, weight, z, beta_raw, alpha) = (x?, weight?, z?, beta_raw?, alpha?);
        let (dt_bias, a, norm_weight) = (dt_bias?, a?, norm_weight?);
        let (x_s, _) = x.storage_and_layout();
        let (w_s, _) = weight.storage_and_layout();
        let (z_s, _) = z.storage_and_layout();
        let (b_s, _) = beta_raw.storage_and_layout();
        let (al_s, _) = alpha.storage_and_layout();
        let (dt_s, _) = dt_bias.storage_and_layout();
        let (a_s, _) = a.storage_and_layout();
        let (n_s, _) = norm_weight.storage_and_layout();
        let w = view::<f32>(&w_s, &weight)?;
        let dt_v = view::<f32>(&dt_s, &dt_bias)?;
        let a_v = view::<f32>(&a_s, &a)?;
        let n_v = view::<f32>(&n_s, &norm_weight)?;
        // SAFETY: the conv kernel writes every channel of every row.
        let conv = unsafe { device.alloc::<f32>(rows * conv_dim)? };
        let conv_config = LaunchConfig {
            grid_dim: ((conv_dim as u32).div_ceil(256), rows as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let decode_config = LaunchConfig {
            grid_dim: (hv as u32, rows as u32, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! launch {
            ($ty:ty, $conv:literal, $decode:literal) => {{
                let xv = view::<$ty>(&x_s, &x)?;
                let zv = view::<$ty>(&z_s, &z)?;
                let bv = view::<$ty>(&b_s, &beta_raw)?;
                let alv = view::<$ty>(&al_s, &alpha)?;
                let function = device.get_or_load_custom_func(
                    $conv,
                    MODULE,
                    super::super::cuda_ptx::QWEN36MOE,
                )?;
                let mut builder = function.builder();
                builder.arg(&xv);
                candle_core::builder_arg!(builder, conv_dim as i64);
                builder.arg(&w);
                candle_core::builder_arg!(builder, table, 0i32);
                builder.arg(&conv);
                candle_core::builder_arg!(builder, conv_dim as i32);
                // SAFETY: argument order and types match the kernel; every
                // row's table entries were checked by `row_entries`.
                unsafe { builder.launch(conv_config) }.w()?;
                // SAFETY: the decode kernel writes every output channel.
                let y = unsafe { device.alloc::<$ty>(rows * hv * d)? };
                let function = device.get_or_load_custom_func(
                    $decode,
                    MODULE,
                    super::super::cuda_ptx::QWEN36MOE,
                )?;
                let mut builder = function.builder();
                builder.arg(&conv);
                candle_core::builder_arg!(builder, conv_dim as i64);
                builder.arg(&zv);
                candle_core::builder_arg!(builder, (hv * d) as i64);
                builder.arg(&bv);
                candle_core::builder_arg!(builder, hv as i64);
                builder.arg(&alv);
                candle_core::builder_arg!(builder, hv as i64);
                builder.arg(&dt_v);
                builder.arg(&a_v);
                builder.arg(&n_v);
                candle_core::builder_arg!(builder, table, 0i32);
                builder.arg(&y);
                candle_core::builder_arg!(
                    builder,
                    spec.key_heads as i32,
                    spec.value_heads as i32,
                    i32::from(spec.grouped),
                    spec.norm_eps
                );
                // SAFETY: as above.
                unsafe { builder.launch(decode_config) }.w()?;
                wrap(y, device, Shape::from((rows, hv * d)))
            }};
        }
        Ok(match z.dtype() {
            DType::BF16 => launch!(
                half::bf16,
                "qwen36moe_gdn_conv_rows_bf16",
                "qwen36moe_gdn_decode_rows_bf16"
            ),
            DType::F16 => launch!(
                half::f16,
                "qwen36moe_gdn_conv_rows_f16",
                "qwen36moe_gdn_decode_rows_f16"
            ),
            DType::F32 => launch!(
                f32,
                "qwen36moe_gdn_conv_rows_f32",
                "qwen36moe_gdn_decode_rows_f32"
            ),
            other => candle_core::bail!("batched DeltaNet decode does not support {other:?}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: f32, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.754_877_7).sin() * scale)
            .collect()
    }

    fn tensor(v: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }

    #[test]
    fn conv_decode_matches_the_tap_formula_and_returns_the_next_history() {
        let conv_dim = 5;
        let x = tensor(vec![0.5, -1.0, 2.0, 0.0, 1.5], &[1, 1, conv_dim]);
        let w = tensor(values(conv_dim * 4, 1.0, 0.5), &[conv_dim, 4]);
        let h: Vec<Tensor> = (0..3)
            .map(|i| tensor(values(conv_dim, 10.0 * i as f32, 1.0), &[conv_dim, 1]))
            .collect();
        let (out, next) = conv_decode(&x, &w, [&h[0], &h[1], &h[2]]).unwrap();
        let (xs, ws) = (host(&x).unwrap(), host(&w).unwrap());
        let hs: Vec<Vec<f32>> = h.iter().map(|t| host(t).unwrap()).collect();
        for (c, got) in out.to_vec1::<f32>().unwrap().iter().enumerate() {
            let v = xs[c] * ws[c * 4 + 3]
                + hs[0][c] * ws[c * 4]
                + hs[1][c] * ws[c * 4 + 1]
                + hs[2][c] * ws[c * 4 + 2];
            assert!((got - v / (1.0 + (-v).exp())).abs() < 1e-6);
        }
        // The ring advances: [h1, h2, x], oldest first.
        assert_eq!(next.dims(), [3, conv_dim]);
        assert_eq!(
            next.to_vec2::<f32>().unwrap(),
            vec![hs[1].clone(), hs[2].clone(), xs.clone()]
        );
    }

    #[test]
    fn recurrent_decode_head_mapping_follows_the_declared_order() {
        // With two key heads and four value heads, grouped and tiled orders
        // pair different key heads with value heads 1 and 2.
        let spec = GdnDecodeSpec {
            key_heads: 2,
            value_heads: 4,
            grouped: true,
            norm_eps: 1e-6,
        };
        assert_eq!(
            (0..4).map(|v| spec.key_head(v)).collect::<Vec<_>>(),
            [0, 0, 1, 1]
        );
        let tiled = GdnDecodeSpec {
            grouped: false,
            ..spec
        };
        assert_eq!(
            (0..4).map(|v| tiled.key_head(v)).collect::<Vec<_>>(),
            [0, 1, 0, 1]
        );
        let d = HEAD_DIM;
        let conv = tensor(values(spec.conv_dim(), 3.0, 1.0), &[spec.conv_dim()]);
        let z = tensor(values(4 * d, 5.0, 1.0), &[4 * d]);
        let small = |seed| tensor(values(4, seed, 1.0), &[4]);
        let a = tensor(vec![-0.5, -1.0, -0.25, -2.0], &[4]);
        let state = tensor(values(4 * d * d, 7.0, 0.2), &[1, 4, d, d]);
        let norm = tensor(vec![1.0; d], &[d]);
        let run = |spec: &GdnDecodeSpec| {
            recurrent_decode(
                &conv,
                &z,
                &small(1.0),
                &small(2.0),
                &small(4.0),
                &a,
                &norm,
                &state,
                spec,
            )
            .unwrap()
            .0
            .to_vec1::<f32>()
            .unwrap()
        };
        let (grouped_y, tiled_y) = (run(&spec), run(&tiled));
        assert_eq!(
            grouped_y[..d],
            tiled_y[..d],
            "value head 0 reads key head 0 in both orders"
        );
        assert_ne!(
            grouped_y[d..2 * d],
            tiled_y[d..2 * d],
            "value head 1 must differ"
        );
        assert!(recurrent_decode(
            &conv,
            &z,
            &small(1.0),
            &small(2.0),
            &small(4.0),
            &a,
            &norm,
            &state,
            &GdnDecodeSpec {
                key_heads: 3,
                ..spec
            }
        )
        .is_err());
    }

    /// The table-addressed kernels (CUDA graph replay) read and write the same
    /// state as the direct kernels, bit for bit, through a real device table
    /// at a non-zero slot.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_table_kernels_match_the_direct_kernels() {
        use crate::kernels::cuda::segment_graph::DeviceTable;
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let d = HEAD_DIM;
        let spec = GdnDecodeSpec {
            key_heads: 16,
            value_heads: 32,
            grouped: true,
            norm_eps: 1e-6,
        };
        let conv_dim = spec.conv_dim();
        let g = |t: Tensor| t.to_device(&device).unwrap();
        let x = g(tensor(values(conv_dim, 1.0, 2.0), &[1, 1, conv_dim])
            .to_dtype(DType::BF16)
            .unwrap());
        let w = g(tensor(values(conv_dim * 4, 2.0, 0.5), &[conv_dim, 4]));
        let h: Vec<Tensor> = (0..3)
            .map(|i| {
                g(tensor(
                    values(conv_dim, 9.0 + i as f32, 1.0),
                    &[conv_dim, 1],
                ))
            })
            .collect();
        let bf16 = |n: usize, seed: f32, scale: f32| {
            g(tensor(values(n, seed, scale), &[n])
                .to_dtype(DType::BF16)
                .unwrap())
        };
        let (z, beta, alpha) = (
            bf16(32 * d, 5.0, 2.0),
            bf16(32, 6.0, 2.0),
            bf16(32, 7.0, 3.0),
        );
        let dt = g(tensor(values(32, 8.0, 1.0), &[32]));
        let a = g(tensor(
            values(32, 9.0, 1.0).iter().map(|v| -v.exp()).collect(),
            &[32],
        ));
        let norm = g(tensor(
            values(d, 10.0, 0.2).iter().map(|v| 1.0 + v).collect(),
            &[d],
        ));
        let state = g(tensor(values(32 * d * d, 11.0, 0.3), &[1, 32, d, d]));

        let (conv, history) = conv_decode(&x, &w, [&h[0], &h[1], &h[2]]).unwrap();
        let (y, next) =
            recurrent_decode(&conv, &z, &beta, &alpha, &dt, &a, &norm, &state, &spec).unwrap();

        let history_out = Tensor::zeros((3, conv_dim), DType::F32, &device).unwrap();
        let state_out = Tensor::zeros((1, 32, d, d), DType::F32, &device).unwrap();
        let mut table = DeviceTable::new(&device, 2 * TABLE_ENTRIES).unwrap();
        let entries = [&h[0], &h[1], &h[2], &history_out, &state, &state_out]
            .map(|t| f32_address(t).unwrap());
        table.write(TABLE_ENTRIES, &entries).unwrap();
        let slot = StateTable {
            address: table.address(),
            slot: TABLE_ENTRIES,
        };
        let conv_t = conv_decode_table(&x, &w, slot).unwrap();
        let y_t = recurrent_decode_table(&conv_t, &z, &beta, &alpha, &dt, &a, &norm, slot, &spec)
            .unwrap();
        let host = |t: &Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        assert_eq!(host(&conv_t), host(&conv));
        assert_eq!(host(&history_out), host(&history));
        assert_eq!(host(&y_t), host(&y));
        assert_eq!(host(&state_out), host(&next));
    }

    /// The multi-row kernels give every row exactly the single-row kernels'
    /// bits, in both head orders and input dtypes, with two rows reading one
    /// input state (a fork) and every row writing fresh buffers.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_row_kernels_match_the_single_row_kernels() {
        use crate::kernels::cuda::segment_graph::DeviceTable;
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let d = HEAD_DIM;
        let rows = 3;
        let host = |t: &Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        for (grouped, dtype) in [(false, DType::F32), (true, DType::BF16)] {
            let spec = GdnDecodeSpec {
                key_heads: 2,
                value_heads: 4,
                grouped,
                norm_eps: 1e-6,
            };
            let (hv, conv_dim) = (spec.value_heads, spec.conv_dim());
            let g = |t: Tensor| t.to_device(&device).unwrap();
            let typed = |n: usize, seed: f32, scale: f32, shape: &[usize]| {
                g(tensor(values(n, seed, scale), shape)
                    .to_dtype(dtype)
                    .unwrap())
            };
            let x = typed(rows * conv_dim, 1.0, 2.0, &[rows, conv_dim]);
            let z = typed(rows * hv * d, 5.0, 2.0, &[rows, hv * d]);
            let beta = typed(rows * hv, 6.0, 2.0, &[rows, hv]);
            let alpha = typed(rows * hv, 7.0, 3.0, &[rows, hv]);
            let w = g(tensor(values(conv_dim * 4, 2.0, 0.5), &[conv_dim, 4]));
            let dt = g(tensor(values(hv, 8.0, 1.0), &[hv]));
            let a = g(tensor(
                values(hv, 9.0, 1.0).iter().map(|v| -v.exp()).collect(),
                &[hv],
            ));
            let norm = g(tensor(
                values(d, 10.0, 0.2).iter().map(|v| 1.0 + v).collect(),
                &[d],
            ));
            let history: Vec<[Tensor; 3]> = (0..rows)
                .map(|row| {
                    [0, 1, 2].map(|i| {
                        g(tensor(
                            values(conv_dim, 20.0 + (row * 3 + i) as f32, 1.0),
                            &[conv_dim, 1],
                        ))
                    })
                })
                .collect();
            let shared = g(tensor(values(hv * d * d, 11.0, 0.3), &[1, hv, d, d]));
            let own = g(tensor(values(hv * d * d, 12.0, 0.3), &[1, hv, d, d]));
            let states = [&shared, &own, &shared];

            let history_out: Vec<Tensor> = (0..rows)
                .map(|_| Tensor::zeros((3, conv_dim), DType::F32, &device).unwrap())
                .collect();
            let state_out: Vec<Tensor> = (0..rows)
                .map(|_| Tensor::zeros((1, hv, d, d), DType::F32, &device).unwrap())
                .collect();
            let mut entries = Vec::new();
            for row in 0..rows {
                let h = &history[row];
                entries.extend(
                    row_entries(
                        [&h[0], &h[1], &h[2]],
                        &history_out[row],
                        states[row],
                        &state_out[row],
                        &spec,
                    )
                    .unwrap(),
                );
            }
            let mut table = DeviceTable::new(&device, entries.len()).unwrap();
            table.write(0, &entries).unwrap();
            let y = decode_rows(
                &x, &w, &z, &beta, &alpha, &dt, &a, &norm, &table, rows, &spec,
            )
            .unwrap();
            assert_eq!(y.dims(), [rows, hv * d]);

            for row in 0..rows {
                let h = &history[row];
                let (conv, next_history) =
                    conv_decode(&x.get(row).unwrap(), &w, [&h[0], &h[1], &h[2]]).unwrap();
                let (y_row, next) = recurrent_decode(
                    &conv,
                    &z.get(row).unwrap(),
                    &beta.get(row).unwrap(),
                    &alpha.get(row).unwrap(),
                    &dt,
                    &a,
                    &norm,
                    states[row],
                    &spec,
                )
                .unwrap();
                assert_eq!(host(&y.get(row).unwrap()), host(&y_row), "y row {row}");
                assert_eq!(
                    host(&history_out[row]),
                    host(&next_history),
                    "history row {row}"
                );
                assert_eq!(host(&state_out[row]), host(&next), "state row {row}");
            }
            // The forked input state is read-only.
            assert_eq!(
                host(&shared),
                host(&g(tensor(values(hv * d * d, 11.0, 0.3), &[1, hv, d, d])))
            );
        }
    }

    /// The span kernels against the token-by-token kernels on Metal: the
    /// same bits for outputs, the ring and the state, in both head orders and
    /// both input dtypes.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_spans_equal_the_token_loop_bit_for_bit() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "metal_spans_equal_the_token_loop_bit_for_bit",
        ) else {
            return;
        };
        assert!(span_supported(&device));
        let d = HEAD_DIM;
        let tokens = 37;
        for (grouped, act) in [(true, DType::F16), (false, DType::F32), (true, DType::F32)] {
            let spec = GdnDecodeSpec {
                key_heads: 2,
                value_heads: 4,
                grouped,
                norm_eps: 1e-6,
            };
            let (hv, conv_dim) = (spec.value_heads, spec.conv_dim());
            let on = |v: Vec<f32>, shape: &[usize]| Tensor::from_vec(v, shape, &device).unwrap();
            let x = on(values(tokens * conv_dim, 1.0, 2.0), &[tokens, conv_dim])
                .to_dtype(act)
                .unwrap();
            let w = on(values(conv_dim * 4, 2.0, 0.5), &[conv_dim, 4]);
            let h: Vec<Tensor> = (0..3)
                .map(|i| on(values(conv_dim, 9.0 + i as f32, 1.0), &[conv_dim]))
                .collect();
            let z = on(values(tokens * hv * d, 5.0, 2.0), &[tokens, hv * d]);
            let beta = on(values(tokens * hv, 6.0, 2.0), &[tokens, hv]);
            let alpha = on(values(tokens * hv, 7.0, 3.0), &[tokens, hv]);
            let dt = on(values(hv, 8.0, 1.0), &[hv]);
            let a = on(
                values(hv, 9.0, 1.0).iter().map(|v| -v.exp()).collect(),
                &[hv],
            );
            let norm = on(values(d, 10.0, 0.2).iter().map(|v| 1.0 + v).collect(), &[d]);
            let state = on(values(hv * d * d, 11.0, 0.3), &[1, hv, d, d]);
            let bits = |t: &Tensor| {
                host(t)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            let (conv, ring) = conv_span(&x, &w, [&h[0], &h[1], &h[2]]).unwrap();
            let (y, next) =
                recurrent_span(&conv, &z, &beta, &alpha, &dt, &a, &norm, &state, &spec).unwrap();
            let mut slots = [h[0].clone(), h[1].clone(), h[2].clone()];
            let mut s = state.clone();
            let (mut convs, mut ys) = (Vec::new(), Vec::new());
            for t in 0..tokens {
                let (c, r) =
                    conv_decode(&x.get(t).unwrap(), &w, [&slots[0], &slots[1], &slots[2]]).unwrap();
                let (yt, st) = recurrent_decode(
                    &c,
                    &z.get(t).unwrap(),
                    &beta.get(t).unwrap(),
                    &alpha.get(t).unwrap(),
                    &dt,
                    &a,
                    &norm,
                    &s,
                    &spec,
                )
                .unwrap();
                slots = [r.get(0).unwrap(), r.get(1).unwrap(), r.get(2).unwrap()];
                s = st;
                convs.push(c);
                ys.push(yt);
            }
            let label = format!("grouped={grouped} {act:?}");
            assert_eq!(
                bits(&conv),
                bits(&Tensor::stack(&convs, 0).unwrap()),
                "conv {label}"
            );
            assert_eq!(
                bits(&ring),
                bits(&Tensor::stack(&slots, 0).unwrap()),
                "ring {label}"
            );
            assert_eq!(bits(&y), bits(&Tensor::stack(&ys, 0).unwrap()), "y {label}");
            assert_eq!(bits(&next), bits(&s), "state {label}");
            // The CPU references agree with each other the same way.
            let cpu = |t: &Tensor| t.to_device(&Device::Cpu).unwrap();
            let (cconv, cring) =
                conv_span(&cpu(&x), &cpu(&w), [&cpu(&h[0]), &cpu(&h[1]), &cpu(&h[2])]).unwrap();
            assert_eq!(cconv.dims(), [tokens, conv_dim]);
            assert_eq!(cring.dims(), [3, conv_dim]);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gdn_decode_matches_cpu_reference_at_trunk_geometry() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        let d = HEAD_DIM;
        for grouped in [true, false] {
            let spec = GdnDecodeSpec {
                key_heads: 16,
                value_heads: 32,
                grouped,
                norm_eps: 1e-6,
            };
            let conv_dim = spec.conv_dim();
            let x = tensor(values(conv_dim, 1.0, 2.0), &[1, 1, conv_dim])
                .to_dtype(DType::BF16)
                .unwrap();
            let w = tensor(values(conv_dim * 4, 2.0, 0.5), &[conv_dim, 4]);
            let h: Vec<Tensor> = (0..3)
                .map(|i| tensor(values(conv_dim, 9.0 + i as f32, 1.0), &[conv_dim, 1]))
                .collect();
            let z = tensor(values(32 * d, 5.0, 2.0), &[32 * d])
                .to_dtype(DType::BF16)
                .unwrap();
            let beta = tensor(values(32, 6.0, 2.0), &[32])
                .to_dtype(DType::BF16)
                .unwrap();
            let alpha = tensor(values(32, 7.0, 3.0), &[32])
                .to_dtype(DType::BF16)
                .unwrap();
            let dt = tensor(values(32, 8.0, 1.0), &[32]);
            let a = tensor(
                values(32, 9.0, 1.0).iter().map(|v| -v.exp()).collect(),
                &[32],
            );
            let norm = tensor(values(d, 10.0, 0.2).iter().map(|v| 1.0 + v).collect(), &[d]);
            let state = tensor(values(32 * d * d, 11.0, 0.3), &[1, 32, d, d]);
            let cpu = {
                let (conv, cur) = conv_decode(&x, &w, [&h[0], &h[1], &h[2]]).unwrap();
                let (y, next) =
                    recurrent_decode(&conv, &z, &beta, &alpha, &dt, &a, &norm, &state, &spec)
                        .unwrap();
                (
                    host(&conv).unwrap(),
                    host(&cur).unwrap(),
                    host(&y).unwrap(),
                    host(&next).unwrap(),
                )
            };
            let g = |t: &Tensor| t.to_device(&device).unwrap();
            let gpu = {
                let (conv, cur) =
                    conv_decode(&g(&x), &g(&w), [&g(&h[0]), &g(&h[1]), &g(&h[2])]).unwrap();
                let (y, next) = recurrent_decode(
                    &conv,
                    &g(&z),
                    &g(&beta),
                    &g(&alpha),
                    &g(&dt),
                    &g(&a),
                    &g(&norm),
                    &g(&state),
                    &spec,
                )
                .unwrap();
                (
                    host(&conv).unwrap(),
                    host(&cur).unwrap(),
                    host(&y).unwrap(),
                    host(&next).unwrap(),
                )
            };
            let close = |a: &[f32], b: &[f32], tol: f32, label: &str| {
                let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert!(
                        (x - y).abs() <= tol * scale,
                        "{label} grouped={grouped} index {i}: {x} vs {y}"
                    );
                }
            };
            close(&gpu.0, &cpu.0, 1e-5, "conv");
            assert_eq!(gpu.1, cpu.1, "next history must be the exact F32 slots");
            close(&gpu.2, &cpu.2, 1e-2, "y");
            close(&gpu.3, &cpu.3, 1e-5, "state");
        }
    }
}
