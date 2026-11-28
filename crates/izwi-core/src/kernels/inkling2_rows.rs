//! Inkling 2's trunk row operations, one CUDA launch each where the composed
//! candle form takes several (`cuda/inkling2_rows.cu`): RMS norms, L2 clips,
//! the static and dynamic short convolutions, the depth-residual read, the
//! loop's message gates and the relative-bias profiles.
//!
//! Each function returns `Ok(None)` off CUDA (or for an operand layout it
//! does not take), and the caller then runs the composed form, which stays
//! the reference: the CUDA tests check every kernel against it. F32 only.
//! A row's arithmetic does not depend on the other rows of the call.

use candle_core::{DType, Result, Tensor};

/// Most states a depth-residual read takes.
pub const MAX_STATES: usize = 16;
/// Most query rows a depth-residual read takes.
pub const MAX_QUERIES: usize = 4;
/// Most message-gate ranks (it must also divide 256).
pub const MAX_RANK: usize = 64;

/// A tensor as rows of its last dimension: `(rows, width, row stride in
/// elements)`, when the last dimension is contiguous and the leading ones
/// fold into one stride.
fn rows_of(tensor: &Tensor) -> Option<(usize, usize, usize)> {
    let dims = tensor.dims();
    let strides = tensor.stride();
    let rank = dims.len();
    let width = *dims.last()?;
    if rank == 0 || width == 0 || strides[rank - 1] != 1 {
        return None;
    }
    if rank == 1 {
        return Some((1, width, width));
    }
    let row_stride = strides[rank - 2];
    for axis in 0..rank.saturating_sub(2) {
        if strides[axis] != strides[axis + 1] * dims[axis + 1] {
            return None;
        }
    }
    let rows = dims[..rank - 1].iter().product();
    Some((rows, width, row_stride))
}

fn on_cuda(tensors: &[&Tensor]) -> bool {
    tensors
        .iter()
        .all(|tensor| tensor.device().is_cuda() && tensor.dtype() == DType::F32)
}

/// `x / sqrt(mean(x^2) + eps)` over the last dimension, times `weight`
/// when given. Same shape as `x`, contiguous.
pub fn rms_rows(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Option<Tensor>> {
    let Some((rows, width, stride)) = rows_of(x) else {
        return Ok(None);
    };
    if !on_cuda(&[x]) || weight.is_some_and(|w| !on_cuda(&[w]) || w.elem_count() != width) {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let weight = weight.map(Tensor::contiguous).transpose()?;
        let out = cuda_impl::rms_rows(x, rows, width, stride, weight.as_ref(), eps as f32)?;
        Ok(Some(out.reshape(x.dims())?))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (rows, stride, eps);
        Ok(None)
    }
}

/// The L2 clip of each of `groups` vectors of `width` in every row of `x`
/// (`[rows, groups * width]`, rows may be strided): `y = x * pre` (pre
/// `[groups, width]`), scaled down to norm `threshold` when longer, times
/// `post[row]` (post `[rows]`). Returns `[rows, groups, width]`, or
/// `[groups, rows, width]` with `groups_major`.
#[allow(clippy::too_many_arguments)]
pub fn l2_clip_rows(
    x: &Tensor,
    groups: usize,
    width: usize,
    pre: Option<&Tensor>,
    post: Option<&Tensor>,
    threshold: f64,
    groups_major: bool,
) -> Result<Option<Tensor>> {
    let Some((rows, row_width, stride)) = rows_of(x) else {
        return Ok(None);
    };
    if row_width != groups * width
        || width > 256
        || !on_cuda(&[x])
        || pre.is_some_and(|p| !on_cuda(&[p]) || p.elem_count() != groups * width)
        || post.is_some_and(|p| !on_cuda(&[p]) || p.elem_count() != rows)
    {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let pre = pre.map(Tensor::contiguous).transpose()?;
        let post = post.map(Tensor::contiguous).transpose()?;
        let out = cuda_impl::l2_clip_rows(
            x,
            stride,
            pre.as_ref(),
            post.as_ref(),
            rows,
            groups,
            width,
            threshold as f32,
            groups_major,
        )?;
        Ok(Some(if groups_major {
            out.reshape((groups, rows, width))?
        } else {
            out.reshape((rows, groups, width))?
        }))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (rows, stride, threshold, groups_major);
        Ok(None)
    }
}

/// The convolution's sequences: `(seqs, len)` for `x` `[seqs * len,
/// channels]` and `history` `[kernel - 1, channels]` (one span, `seqs` 1)
/// or `[seqs, kernel - 1, channels]` (one token of each of `seqs` rows).
fn conv_sequences(x: &Tensor, history: &Tensor, kernel: usize) -> Option<(usize, usize)> {
    let (tokens, channels) = x.dims2().ok()?;
    match history.dims() {
        [held, width] if *held == kernel - 1 && *width == channels => Some((1, tokens)),
        [rows, held, width] if *rows == tokens && *held == kernel - 1 && *width == channels => {
            Some((tokens, 1))
        }
        _ => None,
    }
}

/// The static short convolution: `(x[t] + sum_tap ext[t + tap] *
/// taps[tap]) * norm` with `ext = [history, x]`. Returns the output and
/// `ext` (`[kernel - 1 + seq, channels]` for a span, `[rows, kernel,
/// channels]` for rows).
pub fn short_conv(
    x: &Tensor,
    history: &Tensor,
    taps: &Tensor,
    norm: f64,
) -> Result<Option<(Tensor, Tensor)>> {
    let Ok((kernel, channels)) = taps.dims2() else {
        return Ok(None);
    };
    let Some((seqs, len)) = conv_sequences(x, history, kernel) else {
        return Ok(None);
    };
    if kernel < 2 || channels != x.dim(1)? || !on_cuda(&[x, history, taps]) {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let (x, history, taps) = (x.contiguous()?, history.contiguous()?, taps.contiguous()?);
        let (out, ext) = cuda_impl::conv(
            &x,
            &history,
            &taps,
            None,
            seqs,
            len,
            channels,
            kernel,
            norm as f32,
        )?;
        Ok(Some((
            out,
            conv_ext_shape(ext, history.rank(), seqs, kernel, len, channels)?,
        )))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (seqs, len, norm);
        Ok(None)
    }
}

/// The dynamic short convolution of a full-attention key or value: taps
/// `dynamic[t, head, lag] + taps[lag]` (`dynamic` `[tokens, heads *
/// kernel]`, rows may be strided), `ext[t + kernel - 1 - lag]` the input
/// `lag` steps back.
pub fn dynamic_conv(
    x: &Tensor,
    history: &Tensor,
    taps: &Tensor,
    dynamic: &Tensor,
    heads: usize,
    norm: f64,
) -> Result<Option<(Tensor, Tensor)>> {
    let Ok((kernel, channels)) = taps.dims2() else {
        return Ok(None);
    };
    let Some((seqs, len)) = conv_sequences(x, history, kernel) else {
        return Ok(None);
    };
    let Some((dynamic_rows, dynamic_width, dynamic_stride)) = rows_of(dynamic) else {
        return Ok(None);
    };
    if kernel < 2
        || heads == 0
        || !channels.is_multiple_of(heads)
        || dynamic_rows != seqs * len
        || dynamic_width != heads * kernel
        || !on_cuda(&[x, history, taps, dynamic])
    {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let (x, history, taps) = (x.contiguous()?, history.contiguous()?, taps.contiguous()?);
        let (out, ext) = cuda_impl::conv(
            &x,
            &history,
            &taps,
            Some((dynamic, dynamic_stride, channels / heads)),
            seqs,
            len,
            channels,
            kernel,
            norm as f32,
        )?;
        Ok(Some((
            out,
            conv_ext_shape(ext, history.rank(), seqs, kernel, len, channels)?,
        )))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (seqs, len, dynamic_stride, norm);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
fn conv_ext_shape(
    ext: Tensor,
    history_rank: usize,
    seqs: usize,
    kernel: usize,
    len: usize,
    channels: usize,
) -> Result<Tensor> {
    if history_rank == 3 {
        ext.reshape((seqs, kernel - 1 + len, channels))
    } else {
        ext.reshape((kernel - 1 + len, channels))
    }
}

/// The depth-residual read of every row: `states` (each `[rows, hidden]`,
/// rows may be strided; the partial state last) RMS-normalised with `eps`,
/// scored against `queries` (`[n, hidden]`) times `scale`, softmax over the
/// states, and the weighted sum of the normalised states. `[rows, n,
/// hidden]`.
pub fn depth_read(
    queries: &Tensor,
    states: &[&Tensor],
    eps: f64,
    scale: f64,
) -> Result<Option<Tensor>> {
    let Ok((n_queries, hidden)) = queries.dims2() else {
        return Ok(None);
    };
    if states.is_empty() || states.len() > MAX_STATES || !(1..=MAX_QUERIES).contains(&n_queries) {
        return Ok(None);
    }
    let mut layout = Vec::with_capacity(states.len());
    for state in states {
        match rows_of(state) {
            Some((rows, width, stride)) if width == hidden => layout.push((rows, stride)),
            _ => return Ok(None),
        }
    }
    let rows = layout[0].0;
    if layout.iter().any(|(r, _)| *r != rows) || !on_cuda(&[queries]) || !on_cuda(states) {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let queries = queries.contiguous()?;
        let out = cuda_impl::depth_read(
            &queries,
            states,
            &layout,
            rows,
            n_queries,
            hidden,
            eps as f32,
            scale as f32,
        )?;
        Ok(Some(out.reshape((rows, n_queries, hidden))?))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (eps, scale);
        Ok(None)
    }
}

/// A loop message gate of every row: `g = [norm(hidden), norm(message)]
/// down` (`down` `[2 * width, rank]`), `(hidden - tanh(g forget) * hidden)
/// + tanh(g gain) * message` (`forget`, `gain` `[rank, width]`).
pub fn message_gate(
    hidden: &Tensor,
    message: &Tensor,
    down: &Tensor,
    forget: &Tensor,
    gain: &Tensor,
    eps: f64,
) -> Result<Option<Tensor>> {
    let (Some((rows, width, hidden_stride)), Some((message_rows, message_width, message_stride))) =
        (rows_of(hidden), rows_of(message))
    else {
        return Ok(None);
    };
    let Ok((down_in, rank)) = down.dims2() else {
        return Ok(None);
    };
    if message_rows != rows
        || message_width != width
        || down_in != 2 * width
        || rank == 0
        || rank > MAX_RANK
        || !256usize.is_multiple_of(rank)
        || forget.dims() != [rank, width]
        || gain.dims() != [rank, width]
        || !on_cuda(&[hidden, message, down, forget, gain])
    {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let (down, forget, gain) = (down.contiguous()?, forget.contiguous()?, gain.contiguous()?);
        let out = cuda_impl::message_gate(
            hidden,
            hidden_stride,
            message,
            message_stride,
            &down,
            &forget,
            &gain,
            rows,
            width,
            rank,
            eps as f32,
        )?;
        Ok(Some(out.reshape((rows, width))?))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (hidden_stride, message_stride, eps);
        Ok(None)
    }
}

/// Relative-bias profiles: per row and head, `y = x[row, head] * scale[head]`
/// (`d_rel` values; `x` `[rows, heads * d_rel]`, rows may be strided),
/// clipped to norm `threshold`, times `post[row]` when given, then `y bank`
/// (`bank` `[d_rel, extent]`). `[heads, rows, extent]`.
pub fn rel_profiles(
    x: &Tensor,
    heads: usize,
    scale: &Tensor,
    post: Option<&Tensor>,
    bank: &Tensor,
    threshold: f64,
) -> Result<Option<Tensor>> {
    let Some((rows, width, stride)) = rows_of(x) else {
        return Ok(None);
    };
    let Ok((d_rel, extent)) = bank.dims2() else {
        return Ok(None);
    };
    if heads == 0
        || width != heads * d_rel
        || d_rel > 32
        || scale.elem_count() != width
        || post.is_some_and(|p| !on_cuda(&[p]) || p.elem_count() != rows)
        || !on_cuda(&[x, scale, bank])
    {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        let (scale, bank) = (scale.contiguous()?, bank.contiguous()?);
        let post = post.map(Tensor::contiguous).transpose()?;
        let out = cuda_impl::rel_profiles(
            x,
            stride,
            &scale,
            post.as_ref(),
            &bank,
            rows,
            heads,
            d_rel,
            extent,
            threshold as f32,
        )?;
        Ok(Some(out.reshape((heads, rows, extent))?))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (stride, extent, threshold);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use candle_core::cuda_backend::cudarc::driver::{
        CudaSlice, CudaView, DevicePtr, LaunchConfig, PushKernelArg,
    };
    use candle_core::cuda_backend::{CudaDevice, CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{Result, Shape, Storage, Tensor};

    const MODULE: &str = "izwi_inkling2_rows";
    const THREADS: u32 = 256;
    /// Slices of a message gate's joined input (`IR_GATE_SLICES`).
    const GATE_SLICES: usize = 32;
    /// Threads of a message gate's output block (64 channels).
    const GATE_THREADS: u32 = 64;
    /// Threads of a depth-residual read's block.
    const DEPTH_THREADS: u32 = 1024;

    /// The elements of `tensor` from its first through `extent` of them.
    fn view<'a>(storage: &'a Storage, tensor: &Tensor, extent: usize) -> Result<CudaView<'a, f32>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("Inkling 2 row kernels take CUDA tensors")
        };
        let start = tensor.layout().start_offset();
        Ok(cuda.as_cuda_slice::<f32>()?.slice(start..start + extent))
    }

    /// The elements a row view spans: `rows` rows `stride` apart of `width`.
    fn extent(rows: usize, width: usize, stride: usize) -> usize {
        if rows == 0 {
            0
        } else {
            (rows - 1) * stride + width
        }
    }

    fn wrap(slice: CudaSlice<f32>, device: &CudaDevice, len: usize) -> Tensor {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, device.clone())),
            Shape::from(len),
            BackpropOp::none(),
            false,
        )
    }

    fn int(value: usize, name: &str) -> Result<i32> {
        i32::try_from(value).map_err(|_| {
            candle_core::Error::Msg(format!("Inkling 2 row kernels: {name} {value} exceeds i32"))
        })
    }

    fn grid(value: usize, name: &str) -> Result<u32> {
        u32::try_from(value).map_err(|_| {
            candle_core::Error::Msg(format!(
                "Inkling 2 row kernels: grid {name} {value} exceeds u32"
            ))
        })
    }

    fn config(x: u32, y: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (x, y, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// A null device pointer for an absent optional operand.
    const NULL: u64 = 0;

    fn pointer(view: &CudaView<'_, f32>, device: &CudaDevice) -> u64 {
        let stream = device.cuda_stream();
        let (ptr, _sync) = view.device_ptr(&stream);
        ptr
    }

    pub(super) fn rms_rows(
        x: &Tensor,
        rows: usize,
        width: usize,
        stride: usize,
        weight: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let (xs, _) = x.storage_and_layout();
        let xv = view(&xs, x, extent(rows, width, stride))?;
        let ws = weight.map(|w| w.storage_and_layout().0);
        let wv = match (&ws, weight) {
            (Some(storage), Some(w)) => Some(view(storage, w, width)?),
            _ => None,
        };
        // SAFETY: the kernel writes every element of every row.
        let out = unsafe { device.alloc::<f32>(rows * width)? };
        let function = device.get_or_load_custom_func(
            "ink_rms_rows",
            MODULE,
            super::super::cuda::cuda_ptx_inkling2_rows(),
        )?;
        let weight_ptr = wv.as_ref().map_or(NULL, |v| pointer(v, device));
        let mut builder = function.builder();
        builder.arg(&xv);
        candle_core::builder_arg!(builder, int(stride, "stride")?, weight_ptr);
        builder.arg(&out);
        candle_core::builder_arg!(builder, int(width, "width")?, eps);
        // SAFETY: argument order matches `ink_rms_rows`.
        unsafe { builder.launch(config(grid(rows, "rows")?, 1)) }.w()?;
        Ok(wrap(out, device, rows * width))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn l2_clip_rows(
        x: &Tensor,
        stride: usize,
        pre: Option<&Tensor>,
        post: Option<&Tensor>,
        rows: usize,
        groups: usize,
        width: usize,
        threshold: f32,
        groups_major: bool,
    ) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let (xs, _) = x.storage_and_layout();
        let xv = view(&xs, x, extent(rows, groups * width, stride))?;
        let pre_storage = pre.map(|t| t.storage_and_layout().0);
        let post_storage = post.map(|t| t.storage_and_layout().0);
        let pre_view = match (&pre_storage, pre) {
            (Some(s), Some(t)) => Some(view(s, t, groups * width)?),
            _ => None,
        };
        let post_view = match (&post_storage, post) {
            (Some(s), Some(t)) => Some(view(s, t, rows)?),
            _ => None,
        };
        let vectors = rows * groups;
        // SAFETY: the kernel writes every vector.
        let out = unsafe { device.alloc::<f32>(vectors * width)? };
        let function = device.get_or_load_custom_func(
            "ink_l2_clip_rows",
            MODULE,
            super::super::cuda::cuda_ptx_inkling2_rows(),
        )?;
        let pre_ptr = pre_view.as_ref().map_or(NULL, |v| pointer(v, device));
        let post_ptr = post_view.as_ref().map_or(NULL, |v| pointer(v, device));
        let mut builder = function.builder();
        builder.arg(&xv);
        candle_core::builder_arg!(builder, int(stride, "stride")?, pre_ptr, post_ptr);
        builder.arg(&out);
        candle_core::builder_arg!(
            builder,
            int(rows, "rows")?,
            int(groups, "groups")?,
            int(width, "width")?,
            threshold,
            i32::from(groups_major)
        );
        let warps = (THREADS / 32) as usize;
        // SAFETY: argument order matches `ink_l2_clip_rows`.
        unsafe { builder.launch(config(grid(vectors.div_ceil(warps), "vectors")?, 1)) }.w()?;
        Ok(wrap(out, device, vectors * width))
    }

    /// The static (`dynamic` None) or dynamic convolution: `(out, ext)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv(
        x: &Tensor,
        history: &Tensor,
        taps: &Tensor,
        dynamic: Option<(&Tensor, usize, usize)>,
        seqs: usize,
        len: usize,
        channels: usize,
        kernel: usize,
        norm: f32,
    ) -> Result<(Tensor, Tensor)> {
        let device = x.device().as_cuda_device()?;
        let tokens = seqs * len;
        let span = kernel - 1 + len;
        let (xs, _) = x.storage_and_layout();
        let (hs, _) = history.storage_and_layout();
        let (ts, _) = taps.storage_and_layout();
        let xv = view(&xs, x, tokens * channels)?;
        let hv = view(&hs, history, seqs * (kernel - 1) * channels)?;
        let tv = view(&ts, taps, kernel * channels)?;
        // SAFETY: the kernel writes every output and every extended input.
        let out = unsafe { device.alloc::<f32>(tokens * channels)? };
        let ext = unsafe { device.alloc::<f32>(seqs * span * channels)? };
        let ptx = super::super::cuda::cuda_ptx_inkling2_rows();
        let launch = config(
            grid(seqs * span, "convolution rows")?,
            grid(channels.div_ceil(THREADS as usize), "channels")?,
        );
        let (seqs_i, len_i, channels_i, kernel_i) = (
            int(seqs, "sequences")?,
            int(len, "length")?,
            int(channels, "channels")?,
            int(kernel, "kernel")?,
        );
        match dynamic {
            None => {
                let function = device.get_or_load_custom_func("ink_short_conv", MODULE, ptx)?;
                let mut builder = function.builder();
                builder.arg(&xv);
                builder.arg(&hv);
                builder.arg(&tv);
                builder.arg(&out);
                builder.arg(&ext);
                candle_core::builder_arg!(builder, seqs_i, len_i, channels_i, kernel_i, norm);
                // SAFETY: argument order matches `ink_short_conv`.
                unsafe { builder.launch(launch) }.w()?;
            }
            Some((dynamic, stride, head_dim)) => {
                let (ds, _) = dynamic.storage_and_layout();
                let dv = view(&ds, dynamic, extent(tokens, dynamic.dim(1)?, stride))?;
                let function = device.get_or_load_custom_func("ink_dynamic_conv", MODULE, ptx)?;
                let mut builder = function.builder();
                builder.arg(&xv);
                builder.arg(&hv);
                builder.arg(&tv);
                builder.arg(&dv);
                candle_core::builder_arg!(builder, int(stride, "dynamic stride")?);
                builder.arg(&out);
                builder.arg(&ext);
                candle_core::builder_arg!(
                    builder,
                    seqs_i,
                    len_i,
                    channels_i,
                    kernel_i,
                    int(head_dim, "head width")?,
                    norm
                );
                // SAFETY: argument order matches `ink_dynamic_conv`.
                unsafe { builder.launch(launch) }.w()?;
            }
        }
        Ok((
            wrap(out, device, tokens * channels).reshape((tokens, channels))?,
            wrap(ext, device, seqs * span * channels),
        ))
    }

    /// The kernel's `IrStates`: 16 row pointers, then 16 row strides.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct States {
        rows: [u64; super::MAX_STATES],
        strides: [i32; super::MAX_STATES],
    }

    // SAFETY: `States` is plain data with the C layout of `IrStates`.
    unsafe impl candle_core::cuda_backend::cudarc::driver::DeviceRepr for States {}

    #[allow(clippy::too_many_arguments)]
    pub(super) fn depth_read(
        queries: &Tensor,
        states: &[&Tensor],
        layout: &[(usize, usize)],
        rows: usize,
        n_queries: usize,
        hidden: usize,
        eps: f32,
        scale: f32,
    ) -> Result<Tensor> {
        let device = queries.device().as_cuda_device()?;
        let storages = states
            .iter()
            .map(|state| state.storage_and_layout().0)
            .collect::<Vec<_>>();
        let mut views = Vec::with_capacity(states.len());
        for ((storage, state), (rows, stride)) in storages.iter().zip(states).zip(layout) {
            views.push(view(storage, state, extent(*rows, hidden, *stride))?);
        }
        let mut table = States {
            rows: [0; super::MAX_STATES],
            strides: [0; super::MAX_STATES],
        };
        for (slot, (state_view, (_, stride))) in views.iter().zip(layout).enumerate() {
            table.rows[slot] = pointer(state_view, device);
            table.strides[slot] = int(*stride, "state stride")?;
        }
        let (qs, _) = queries.storage_and_layout();
        let qv = view(&qs, queries, n_queries * hidden)?;
        // SAFETY: the kernel writes every (row, query, channel).
        let out = unsafe { device.alloc::<f32>(rows * n_queries * hidden)? };
        let function = device.get_or_load_custom_func(
            "ink_depth_read",
            MODULE,
            super::super::cuda::cuda_ptx_inkling2_rows(),
        )?;
        let mut builder = function.builder();
        builder.arg(&table);
        candle_core::builder_arg!(builder, int(states.len(), "states")?);
        builder.arg(&qv);
        candle_core::builder_arg!(builder, int(n_queries, "queries")?);
        builder.arg(&out);
        candle_core::builder_arg!(builder, int(hidden, "hidden")?, eps, scale);
        let launch = LaunchConfig {
            grid_dim: (grid(rows, "rows")?, 1, 1),
            block_dim: (DEPTH_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order matches `ink_depth_read`; the states'
        // storage guards outlive the launch.
        unsafe { builder.launch(launch) }.w()?;
        drop(views);
        Ok(wrap(out, device, rows * n_queries * hidden))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn message_gate(
        hidden: &Tensor,
        hidden_stride: usize,
        message: &Tensor,
        message_stride: usize,
        down: &Tensor,
        forget: &Tensor,
        gain: &Tensor,
        rows: usize,
        width: usize,
        rank: usize,
        eps: f32,
    ) -> Result<Tensor> {
        let device = hidden.device().as_cuda_device()?;
        let (hs, _) = hidden.storage_and_layout();
        let (ms, _) = message.storage_and_layout();
        let (ds, _) = down.storage_and_layout();
        let (fs, _) = forget.storage_and_layout();
        let (gs, _) = gain.storage_and_layout();
        let hv = view(&hs, hidden, extent(rows, width, hidden_stride))?;
        let mv = view(&ms, message, extent(rows, width, message_stride))?;
        let dv = view(&ds, down, 2 * width * rank)?;
        let fv = view(&fs, forget, rank * width)?;
        let gv = view(&gs, gain, rank * width)?;
        // SAFETY: the first kernel writes every row's partials of every
        // slice, the second every element of every row.
        let partials = unsafe { device.alloc::<f32>(rows * GATE_SLICES * rank)? };
        let out = unsafe { device.alloc::<f32>(rows * width)? };
        let ptx = super::super::cuda::cuda_ptx_inkling2_rows();
        let (stride_h, stride_m) = (
            int(hidden_stride, "hidden stride")?,
            int(message_stride, "message stride")?,
        );
        let (width_i, rank_i) = (int(width, "width")?, int(rank, "rank")?);
        let low = device.get_or_load_custom_func("ink_message_gate_low", MODULE, ptx)?;
        let mut builder = low.builder();
        builder.arg(&hv);
        candle_core::builder_arg!(builder, stride_h);
        builder.arg(&mv);
        candle_core::builder_arg!(builder, stride_m);
        builder.arg(&dv);
        builder.arg(&partials);
        candle_core::builder_arg!(builder, width_i, rank_i, eps);
        // SAFETY: argument order matches `ink_message_gate_low`.
        unsafe { builder.launch(config(grid(rows, "rows")?, GATE_SLICES as u32)) }.w()?;
        drop(builder);
        let gate = device.get_or_load_custom_func("ink_message_gate_out", MODULE, ptx)?;
        let mut builder = gate.builder();
        builder.arg(&hv);
        candle_core::builder_arg!(builder, stride_h);
        builder.arg(&mv);
        candle_core::builder_arg!(builder, stride_m);
        builder.arg(&fv);
        builder.arg(&gv);
        builder.arg(&partials);
        builder.arg(&out);
        candle_core::builder_arg!(builder, width_i, rank_i);
        let launch = LaunchConfig {
            grid_dim: (
                grid(rows, "rows")?,
                grid(width.div_ceil(GATE_THREADS as usize), "channels")?,
                1,
            ),
            block_dim: (GATE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: argument order matches `ink_message_gate_out`; it reads the
        // partials the launch before it wrote on the same stream.
        unsafe { builder.launch(launch) }.w()?;
        Ok(wrap(out, device, rows * width))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rel_profiles(
        x: &Tensor,
        stride: usize,
        scale: &Tensor,
        post: Option<&Tensor>,
        bank: &Tensor,
        rows: usize,
        heads: usize,
        d_rel: usize,
        extent_len: usize,
        threshold: f32,
    ) -> Result<Tensor> {
        let device = x.device().as_cuda_device()?;
        let (xs, _) = x.storage_and_layout();
        let (ss, _) = scale.storage_and_layout();
        let (bs, _) = bank.storage_and_layout();
        let xv = view(&xs, x, extent(rows, heads * d_rel, stride))?;
        let sv = view(&ss, scale, heads * d_rel)?;
        let bv = view(&bs, bank, d_rel * extent_len)?;
        let post_storage = post.map(|t| t.storage_and_layout().0);
        let post_view = match (&post_storage, post) {
            (Some(s), Some(t)) => Some(view(s, t, rows)?),
            _ => None,
        };
        // SAFETY: the kernel writes every (head, row, offset).
        let out = unsafe { device.alloc::<f32>(heads * rows * extent_len)? };
        let function = device.get_or_load_custom_func(
            "ink_rel_profiles",
            MODULE,
            super::super::cuda::cuda_ptx_inkling2_rows(),
        )?;
        let post_ptr = post_view.as_ref().map_or(NULL, |v| pointer(v, device));
        let mut builder = function.builder();
        builder.arg(&xv);
        candle_core::builder_arg!(builder, int(stride, "stride")?);
        builder.arg(&sv);
        candle_core::builder_arg!(builder, post_ptr);
        builder.arg(&bv);
        builder.arg(&out);
        candle_core::builder_arg!(
            builder,
            int(rows, "rows")?,
            int(heads, "heads")?,
            int(d_rel, "relative width")?,
            int(extent_len, "extent")?,
            threshold
        );
        // SAFETY: argument order matches `ink_rel_profiles`.
        unsafe { builder.launch(config(grid(rows * heads, "rows")?, 1)) }.w()?;
        Ok(wrap(out, device, heads * rows * extent_len))
    }
}

/// On a CUDA device: every kernel against the composed candle form, which
/// the trunk runs elsewhere.
#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;
    use candle_core::{Device, D};

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn tensor(shape: &[usize], seed: u32, device: &Device) -> Tensor {
        let len = shape.iter().product();
        Tensor::from_vec(noise(len, seed), shape, device).unwrap()
    }

    fn assert_close(got: &Tensor, want: &Tensor, what: &str) {
        assert_eq!(got.dims(), want.dims(), "{what}: shape");
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (g, w)| m.max((g - w).abs()));
        assert!(
            worst <= 2e-5 * scale,
            "{what}: error {worst} at scale {scale}"
        );
    }

    fn unweighted(x: &Tensor, eps: f64) -> Tensor {
        let scale = (x.sqr().unwrap().mean_keepdim(D::Minus1).unwrap() + eps)
            .unwrap()
            .sqrt()
            .unwrap()
            .recip()
            .unwrap();
        x.broadcast_mul(&scale).unwrap()
    }

    fn clip(x: &Tensor, threshold: f64) -> Tensor {
        let norm = x
            .sqr()
            .unwrap()
            .sum_keepdim(D::Minus1)
            .unwrap()
            .sqrt()
            .unwrap();
        let factor = ((norm + 1e-6).unwrap().recip().unwrap() * threshold)
            .unwrap()
            .minimum(1.0f32)
            .unwrap();
        x.broadcast_mul(&factor).unwrap()
    }

    fn device() -> Option<Device> {
        crate::kernels::cuda::cuda_test_device()
    }

    #[test]
    fn cuda_rms_rows_match_the_composed_norm() {
        let Some(device) = device() else { return };
        let x = tensor(&[5, 2304], 1, &device);
        let weight = tensor(&[2304], 2, &device);
        let got = rms_rows(&x, None, 1e-6).unwrap().unwrap();
        assert_close(&got, &unweighted(&x, 1e-6), "unweighted");
        let got = rms_rows(&x, Some(&weight), 1e-6).unwrap().unwrap();
        let want = unweighted(&x, 1e-6).broadcast_mul(&weight).unwrap();
        assert_close(&got, &want, "weighted");
        // Strided rows, and a row's bits alone.
        let wide = tensor(&[5, 3, 2304], 3, &device);
        let rows = wide.narrow(1, 1, 1).unwrap().squeeze(1).unwrap();
        let got = rms_rows(&rows, None, 1e-6).unwrap().unwrap();
        assert_close(
            &got,
            &unweighted(&rows.contiguous().unwrap(), 1e-6),
            "strided",
        );
        let alone = rms_rows(&rows.narrow(0, 2, 1).unwrap(), None, 1e-6)
            .unwrap()
            .unwrap();
        let bits = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(bits(&alone), bits(&got.narrow(0, 2, 1).unwrap()));
    }

    #[test]
    fn cuda_l2_clips_match_the_composed_clip() {
        let Some(device) = device() else { return };
        let (seq, heads, width) = (3usize, 24usize, 128usize);
        let x = (tensor(&[seq, heads * width], 4, &device) * 3.0).unwrap();
        let pre = tensor(&[heads, width], 5, &device);
        let post = tensor(&[seq, 1, 1], 6, &device);
        let got = l2_clip_rows(&x, heads, width, Some(&pre), Some(&post), 2.5, true)
            .unwrap()
            .unwrap();
        let want = clip(
            &x.reshape((seq, heads, width))
                .unwrap()
                .broadcast_mul(&pre)
                .unwrap(),
            2.5,
        )
        .broadcast_mul(&post)
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .contiguous()
        .unwrap();
        assert_close(&got, &want, "query clip");
        let keys = (tensor(&[seq, 8, width], 7, &device) * 0.01).unwrap();
        let got = l2_clip_rows(&keys, 1, width, None, None, 2.5, false)
            .unwrap()
            .unwrap()
            .reshape((seq, 8, width))
            .unwrap();
        assert_close(&got, &clip(&keys, 2.5), "short vectors left alone");
    }

    fn composed_conv(x: &Tensor, history: &Tensor, taps: &Tensor) -> (Tensor, Tensor) {
        let kernel = taps.dim(0).unwrap();
        let rows = history.rank() == 3;
        let ext = if rows {
            Tensor::cat(&[history, &x.unsqueeze(1).unwrap()], 1).unwrap()
        } else {
            Tensor::cat(&[history, x], 0).unwrap()
        };
        let seq = x.dim(0).unwrap();
        let mut out = x.clone();
        for tap in 0..kernel {
            let at = if rows {
                ext.narrow(1, tap, 1).unwrap().squeeze(1).unwrap()
            } else {
                ext.narrow(0, tap, seq).unwrap()
            };
            out = (out + at.broadcast_mul(&taps.narrow(0, tap, 1).unwrap()).unwrap()).unwrap();
        }
        ((out * ((kernel + 1) as f64).powf(-0.5)).unwrap(), ext)
    }

    #[test]
    fn cuda_short_convolutions_match_the_composed_convolution() {
        let Some(device) = device() else { return };
        let taps = tensor(&[4, 2304], 8, &device);
        for (x, history) in [
            (
                tensor(&[6, 2304], 9, &device),
                tensor(&[3, 2304], 10, &device),
            ),
            (
                tensor(&[5, 2304], 11, &device),
                tensor(&[5, 3, 2304], 12, &device),
            ),
        ] {
            let (out, ext) = short_conv(&x, &history, &taps, 0.2f64.sqrt())
                .unwrap()
                .unwrap();
            let (want_out, want_ext) = composed_conv(&x, &history, &taps);
            assert_close(&out, &want_out, "conv output");
            assert_close(&ext, &want_ext, "conv extended input");
        }
    }

    #[test]
    fn cuda_dynamic_convolutions_match_the_composed_convolution() {
        let Some(device) = device() else { return };
        let (heads, kernel, channels, seq) = (8usize, 4usize, 1024usize, 5usize);
        let head_dim = channels / heads;
        let taps = tensor(&[kernel, channels], 13, &device);
        let x = tensor(&[seq, channels], 14, &device);
        let history = tensor(&[kernel - 1, channels], 15, &device);
        let dynamic = tensor(&[seq, heads * kernel], 16, &device);
        let norm = ((2 * kernel + 1) as f64).powf(-0.5);
        let (out, _) = dynamic_conv(&x, &history, &taps, &dynamic, heads, norm)
            .unwrap()
            .unwrap();
        let ext = Tensor::cat(&[&history, &x], 0).unwrap();
        let per = dynamic.reshape((seq, heads, kernel)).unwrap();
        let mut want = x.clone();
        for lag in 0..kernel {
            let weights = per
                .narrow(2, lag, 1)
                .unwrap()
                .broadcast_as((seq, heads, head_dim))
                .unwrap()
                .reshape((seq, channels))
                .unwrap()
                .broadcast_add(&taps.narrow(0, lag, 1).unwrap())
                .unwrap();
            let at = ext.narrow(0, kernel - 1 - lag, seq).unwrap();
            want = (want + (at * weights).unwrap()).unwrap();
        }
        assert_close(&out, &(want * norm).unwrap(), "dynamic conv");
    }

    #[test]
    fn cuda_depth_reads_match_the_composed_read() {
        let Some(device) = device() else { return };
        let (rows, hidden) = (3usize, 2304usize);
        let states = (0..4)
            .map(|seed| tensor(&[rows, hidden], 20 + seed, &device))
            .collect::<Vec<_>>();
        let queries = tensor(&[3, hidden], 30, &device);
        let refs = states.iter().collect::<Vec<_>>();
        let scale = (hidden as f64).powf(-0.5);
        let got = depth_read(&queries, &refs, 1e-6, scale).unwrap().unwrap();
        let stacked = unweighted(&Tensor::stack(&states, 1).unwrap(), 1e-6);
        let scores = (stacked.broadcast_matmul(&queries.t().unwrap()).unwrap() * scale).unwrap();
        let weights = candle_nn::ops::softmax(&scores, 1).unwrap();
        let want = weights.transpose(1, 2).unwrap().matmul(&stacked).unwrap();
        assert_close(&got, &want, "depth read");
    }

    #[test]
    fn cuda_message_gates_match_the_composed_gate() {
        let Some(device) = device() else { return };
        let (rows, width, rank) = (2usize, 2304usize, 64usize);
        let hidden = tensor(&[rows, width], 40, &device);
        let messages = tensor(&[rows, 4, width], 41, &device);
        let message = messages.narrow(1, 2, 1).unwrap().squeeze(1).unwrap();
        let down = (tensor(&[2 * width, rank], 42, &device) * 0.05).unwrap();
        let forget = (tensor(&[rank, width], 43, &device) * 0.2).unwrap();
        let gain = (tensor(&[rank, width], 44, &device) * 0.2).unwrap();
        let got = message_gate(&hidden, &message, &down, &forget, &gain, 1e-6)
            .unwrap()
            .unwrap();
        let joined = Tensor::cat(
            &[
                unweighted(&hidden, 1e-6),
                unweighted(&message.contiguous().unwrap(), 1e-6),
            ],
            D::Minus1,
        )
        .unwrap();
        let low = joined.matmul(&down).unwrap();
        let f = low.matmul(&forget).unwrap().tanh().unwrap();
        let g = low.matmul(&gain).unwrap().tanh().unwrap();
        let want = ((&hidden - (f * &hidden).unwrap()).unwrap()
            + (g * message.contiguous().unwrap()).unwrap())
        .unwrap();
        assert_close(&got, &want, "message gate");
    }

    #[test]
    fn cuda_relative_profiles_match_the_composed_profiles() {
        let Some(device) = device() else { return };
        let (seq, heads, d_rel, extent) = (3usize, 24usize, 16usize, 1024usize);
        let x = (tensor(&[seq, heads * d_rel], 50, &device) * 2.0).unwrap();
        let scale = tensor(&[heads, d_rel], 51, &device);
        let post = tensor(&[seq, 1, 1], 52, &device);
        let bank = tensor(&[d_rel, extent], 53, &device);
        let got = rel_profiles(&x, heads, &scale, Some(&post), &bank, 1.5)
            .unwrap()
            .unwrap();
        let relative = clip(
            &x.reshape((seq, heads, d_rel))
                .unwrap()
                .broadcast_mul(&scale)
                .unwrap(),
            1.5,
        )
        .broadcast_mul(&post)
        .unwrap();
        let want = relative
            .broadcast_matmul(&bank)
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .contiguous()
            .unwrap();
        assert_close(&got, &want, "relative profiles");
    }
}
