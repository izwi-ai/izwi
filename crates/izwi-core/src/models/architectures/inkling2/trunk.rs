//! The text trunk, composed from plain tensor operations on F32 activations.
//! The large projection weights are held in the backend's projection dtype
//! (`precision`: F32 on the CPU, F16 on Metal, BF16 on CUDA when asked for);
//! everything else is F32.
//!
//! This is the reference path: it follows transformers'
//! `Inkling2LoopTextModel` operation by operation, keeps its own per-sequence
//! state, and is what every faster path is checked against. It is also the
//! fallback when a fused path is switched off or fails its self-check.
//!
//! One token passes through [`Inkling2Config::applications`] layer
//! applications. What makes the model unusual, in the order the code meets
//! it:
//!
//! * **Depth residual.** There is no plain residual stream. Layers are
//!   grouped in blocks; the input of every attention and every MLP is an
//!   attention over the block inputs so far plus the current partial state
//!   (all RMS-normalised), with a learned query. This is per position and
//!   needs no state across tokens.
//! * **Loop.** Layers `loop_start..loop_end` run `loop_passes` times with the
//!   same weights. Passes after the first restart from the state before the
//!   loop and receive "messages" from the previous pass: a query-based read
//!   of that pass's block states, mixed in through low-rank tanh gates.
//!   Every pass has its own attention and convolution state.
//! * **Attention.** No rotary embedding. Position enters as an additive bias
//!   that each query computes from its own hidden state and a trained bank
//!   of bias-versus-distance profiles. Each query also has a sink logit that
//!   only absorbs probability. Queries and keys are L2-clipped, values are
//!   RMS-normalised without gain, and the output is gated by a sigmoid of
//!   the layer input.
//! * **Short convolutions.** Keys, values, the attention output and the MLP
//!   output each pass a causal depthwise convolution over the last few
//!   tokens. On full-attention layers the key and value taps are static
//!   weights plus per-token weights projected from the input.

use candle_core::{DType, Device, Tensor, D};
use candle_nn::ops::{sigmoid, softmax};

use super::checkpoint::{layer_prefix, ExpertProjection, Inkling2Checkpoint, TEXT_PREFIX};
use super::config::{
    Inkling2Application, Inkling2Config, Inkling2Heads, Inkling2LayerKind,
    CONV_STATES_PER_APPLICATION,
};
use super::experts::Inkling2Moe;
use super::precision::{self, Projection};
use crate::error::{Error, Result};
use crate::kernels::cuda::stretch_graphs::{StepRun, StretchGraphs};
use crate::kernels::inkling2_rows;

/// Epsilon of the gain-free RMS norms that take none from the config (the
/// depth-residual and message reads).
const DEPTH_NORM_EPS: f64 = 1e-6;
const L2_CLIP_EPS: f32 = 1e-6;

/// Turns the CUDA row kernels off: `off`; on when unset.
pub const FUSED_ROWS_ENV: &str = "IZWI_INKLING2_FUSED_ROWS";

/// Whether the trunk's row operations (norms, clips, short convolutions,
/// depth-residual reads, message gates, relative-bias profiles) take the
/// CUDA row kernels (`kernels::inkling2_rows`), one launch each, where they
/// serve the operands. The composed form runs elsewhere and is the kernels'
/// reference.
pub fn fused_rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !crate::env::value(FUSED_ROWS_ENV)
            .map(|value| value.trim().to_ascii_lowercase())
            .is_some_and(|value| matches!(value.as_str(), "off" | "0" | "false"))
    })
}

/// Scores a composed attention call holds at once (`heads x queries x
/// keys`, F32): a long prefill span runs its queries in chunks of this
/// many scores, about 128 MB, so a 16k-token context does not need several
/// gigabytes of scores, indices and masks per layer application.
const COMPOSED_SCORE_ELEMENTS: usize = 1 << 25;

#[cfg(test)]
thread_local! {
    static SCORE_BUDGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// [`COMPOSED_SCORE_ELEMENTS`], or a test's own budget.
fn composed_score_elements() -> usize {
    #[cfg(test)]
    if let Some(budget) = SCORE_BUDGET.with(std::cell::Cell::get) {
        return budget;
    }
    COMPOSED_SCORE_ELEMENTS
}

/// Runs `f` with composed attention holding `budget` scores at once on this
/// thread.
#[cfg(test)]
pub(crate) fn with_composed_score_budget<T>(budget: usize, f: impl FnOnce() -> T) -> T {
    SCORE_BUDGET.with(|cell| cell.set(Some(budget)));
    let out = f();
    SCORE_BUDGET.with(|cell| cell.set(None));
    out
}

/// Most rows a message gate takes through its row kernel. Each row reads
/// the gate's whole down projection, so a prefill span runs the composed
/// matrix products instead.
const FUSED_GATE_ROWS: usize = 16;

/// A pure stage: through the step's graphs when it has them, else as is.
fn stage(
    run: &mut Option<StepRun<'_>>,
    index: usize,
    inputs: &[Tensor],
    body: &dyn Fn(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Tensor>> {
    match run {
        Some(run) => run.run(index, inputs, body),
        None => body(inputs),
    }
}

fn trunk_error(message: impl std::fmt::Display) -> Error {
    Error::InferenceError(format!("Inkling 2 trunk: {message}"))
}

/// `x * rsqrt(mean(x^2) + eps)` over the last dimension.
fn unweighted_rms_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    if fused_rows_on() {
        if let Some(out) = inkling2_rows::rms_rows(x, None, eps)? {
            return Ok(out);
        }
    }
    let scale = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&scale)?)
}

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if fused_rows_on() {
        if let Some(out) = inkling2_rows::rms_rows(x, Some(weight), eps)? {
            return Ok(out);
        }
    }
    Ok(unweighted_rms_norm(x, eps)?.broadcast_mul(weight)?)
}

/// Scales each vector (last dimension) down to `threshold` when its L2 norm
/// is larger.
fn l2_clip(x: &Tensor, threshold: f64) -> Result<Tensor> {
    if fused_rows_on() {
        let width = x.dim(D::Minus1)?;
        if let Some(out) = inkling2_rows::l2_clip_rows(x, 1, width, None, None, threshold, false)? {
            return Ok(out.reshape(x.dims())?);
        }
    }
    let norm = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    let factor = ((norm + L2_CLIP_EPS as f64)?.recip()? * threshold)?.minimum(1.0f32)?;
    Ok(x.broadcast_mul(&factor)?)
}

/// A learned-query read over a stack of states (the reference's
/// `BlockAttentionResidual` and `MessageAttentionResidual`).
///
/// `queries` is `[n, hidden]`; `states` and `partial` are `[seq, hidden]`.
/// Returns `[seq, n, hidden]`. Keys and values are the RMS-normalised states.
fn depth_read(queries: &Tensor, states: &[Tensor], partial: &Tensor) -> Result<Tensor> {
    let hidden = partial.dim(D::Minus1)?;
    if fused_rows_on() {
        let all = states.iter().chain([partial]).collect::<Vec<_>>();
        if let Some(out) =
            inkling2_rows::depth_read(queries, &all, DEPTH_NORM_EPS, (hidden as f64).powf(-0.5))?
        {
            return Ok(out);
        }
    }
    let mut stacked = states.to_vec();
    stacked.push(partial.clone());
    let stacked = unweighted_rms_norm(&Tensor::stack(&stacked, 1)?, DEPTH_NORM_EPS)?;
    // [seq, states, n]
    let scores = (stacked.broadcast_matmul(&queries.t()?)? * (hidden as f64).powf(-0.5))?;
    let weights = softmax(&scores, 1)?;
    Ok(weights.transpose(1, 2)?.matmul(&stacked)?)
}

/// Depthwise causal convolution taps, `[kernel, channels]`: row `j`
/// multiplies the token `kernel - 1 - j` steps back.
#[derive(Debug, Clone)]
struct ConvTaps {
    taps: Tensor,
    kernel: usize,
}

impl ConvTaps {
    /// From the stored conv1d weight `[channels, 1, kernel]`.
    fn load(checkpoint: &Inkling2Checkpoint, name: &str, device: &Device) -> Result<Self> {
        let shape = checkpoint.shape(name)?.to_vec();
        let (channels, kernel) = (shape[0], shape[2]);
        let stored = checkpoint.host_f32(name)?;
        let mut taps = vec![0.0f32; kernel * channels];
        for channel in 0..channels {
            for tap in 0..kernel {
                taps[tap * channels + channel] = stored[channel * kernel + tap];
            }
        }
        Ok(Self {
            taps: Tensor::from_vec(taps, (kernel, channels), device)?,
            kernel,
        })
    }
}

/// A convolution's input with its history before it, along time.
///
/// For a span of one sequence `x` is `[seq, channels]` and the history
/// `[kernel - 1, channels]`; for one token of each of several sequences
/// (rows) `x` is `[rows, channels]` and the histories are stacked,
/// `[rows, kernel - 1, channels]`. A row then is a span of one token, with
/// the same arithmetic.
struct Extended {
    tensor: Tensor,
    rows: bool,
    seq: usize,
}

impl Extended {
    /// `[history, x]`.
    fn new(history: &Tensor, x: &Tensor) -> Result<Self> {
        if history.rank() == 3 {
            return Ok(Self {
                tensor: Tensor::cat(&[history, &x.unsqueeze(1)?], 1)?,
                rows: true,
                seq: x.dim(0)?,
            });
        }
        Ok(Self {
            tensor: Tensor::cat(&[history, x], 0)?,
            rows: false,
            seq: x.dim(0)?,
        })
    }

    /// The inputs `start` steps into the extended time axis, one per output
    /// (`[seq or rows, channels]`).
    fn at(&self, start: usize) -> Result<Tensor> {
        Ok(if self.rows {
            self.tensor.narrow(1, start, 1)?.squeeze(1)?
        } else {
            self.tensor.narrow(0, start, self.seq)?
        })
    }
}

/// The history a convolution holds after the first `consumed` tokens of a
/// pass whose extended input (`[history, x]`, see [`Extended`]) is
/// `extended`: the last `kernel - 1` inputs before that point. A batch of
/// rows consumes one token per row.
fn history_after(extended: &Tensor, consumed: usize, kernel: usize) -> Result<Tensor> {
    let held = kernel - 1;
    Ok(if extended.rank() == 3 {
        extended.narrow(1, consumed, held)?.copy()?
    } else {
        extended.narrow(0, consumed, held)?.copy()?
    })
}

/// The reference's `ShortConvolution`: `(conv(x) + x) / sqrt(kernel + 1)`.
/// Returns the output and the extended input (`[history, x]`), from which
/// [`history_after`] gives the history at any point of the pass.
fn short_conv(x: &Tensor, conv: &ConvTaps, history: &Tensor) -> Result<(Tensor, Tensor)> {
    let norm = ((conv.kernel + 1) as f64).powf(-0.5);
    if fused_rows_on() {
        if let Some(done) = inkling2_rows::short_conv(x, history, &conv.taps, norm)? {
            return Ok(done);
        }
    }
    let extended = Extended::new(history, x)?;
    let mut out = x.clone();
    for tap in 0..conv.kernel {
        out = (out
            + extended
                .at(tap)?
                .broadcast_mul(&conv.taps.narrow(0, tap, 1)?)?)?;
    }
    Ok(((out * norm)?, extended.tensor))
}

/// Key or value convolution of a full-attention layer: static taps plus
/// per-token taps projected from the layer input, shared inside each head.
#[derive(Debug, Clone)]
struct DynamicConv {
    /// `[kernel, channels]`, row = backward distance.
    static_taps: Tensor,
    /// Hidden to `heads * kernel`.
    projection: Projection,
    kernel: usize,
    heads: usize,
}

impl DynamicConv {
    fn load(
        checkpoint: &Inkling2Checkpoint,
        prefix: &str,
        heads: usize,
        device: &Device,
        projection_dtype: DType,
    ) -> Result<Self> {
        let static_taps = checkpoint.tensor(&format!("{prefix}.static_w"), device, DType::F32)?;
        let kernel = static_taps.dim(0)?;
        Ok(Self {
            static_taps,
            projection: Projection::load(
                checkpoint,
                &format!("{prefix}.weight_proj"),
                device,
                projection_dtype,
            )?,
            kernel,
            heads,
        })
    }

    /// `(sum_lag x[t - lag] * w[t, lag] + x) / sqrt(2 * kernel + 1)`, and
    /// the history the next span starts from.
    fn forward(&self, x: &Tensor, input: &Tensor, history: &Tensor) -> Result<(Tensor, Tensor)> {
        let (seq, channels) = x.dims2()?;
        let head_dim = channels / self.heads;
        let norm = ((2 * self.kernel + 1) as f64).powf(-0.5);
        let dynamic = self.projection.forward(input)?;
        if fused_rows_on() {
            if let Some(done) = inkling2_rows::dynamic_conv(
                x,
                history,
                &self.static_taps,
                &dynamic,
                self.heads,
                norm,
            )? {
                return Ok(done);
            }
        }
        let extended = Extended::new(history, x)?;
        let dynamic = dynamic.reshape((seq, self.heads, self.kernel))?;
        let mut out = x.clone();
        for lag in 0..self.kernel {
            let per_head = dynamic
                .narrow(2, lag, 1)?
                .broadcast_as((seq, self.heads, head_dim))?
                .reshape((seq, channels))?;
            let weights = per_head.broadcast_add(&self.static_taps.narrow(0, lag, 1)?)?;
            out = (out + (extended.at(self.kernel - 1 - lag)? * weights)?)?;
        }
        Ok(((out * norm)?, extended.tensor))
    }
}

#[derive(Debug, Clone)]
enum KvConv {
    Static {
        key: ConvTaps,
        value: ConvTaps,
    },
    Dynamic {
        key: DynamicConv,
        value: DynamicConv,
    },
}

#[derive(Debug, Clone)]
enum InputNorm {
    /// Sliding layers: one gain for query, key and value inputs.
    Shared(Tensor),
    /// Full layers: one gain each.
    Split {
        query: Tensor,
        key: Tensor,
        value: Tensor,
    },
}

/// One of the four low-rank gates that mix a loop message into a layer
/// input: `(1 - tanh(F g)) * hidden + tanh(G g) * message`, with
/// `g = D [norm(hidden), norm(message)]`.
#[derive(Debug, Clone)]
struct MessageGate {
    down: Tensor,
    forget: Tensor,
    gain: Tensor,
}

impl MessageGate {
    fn load(checkpoint: &Inkling2Checkpoint, prefix: &str, device: &Device) -> Result<Self> {
        let load = |name: &str| -> Result<Tensor> {
            Ok(checkpoint
                .tensor(&format!("{prefix}.{name}"), device, DType::F32)?
                .t()?
                .contiguous()?)
        };
        Ok(Self {
            down: load("down_weight")?,
            forget: load("forget_weight")?,
            gain: load("gain_weight")?,
        })
    }

    fn forward(&self, hidden: &Tensor, message: &Tensor, eps: f64) -> Result<Tensor> {
        if fused_rows_on() && hidden.dim(0)? <= FUSED_GATE_ROWS {
            if let Some(out) = inkling2_rows::message_gate(
                hidden,
                message,
                &self.down,
                &self.forget,
                &self.gain,
                eps,
            )? {
                return Ok(out);
            }
        }
        let joined = Tensor::cat(
            &[
                unweighted_rms_norm(hidden, eps)?,
                unweighted_rms_norm(message, eps)?,
            ],
            D::Minus1,
        )?;
        let low = joined.matmul(&self.down)?;
        let forget = low.matmul(&self.forget)?.tanh()?;
        let gain = low.matmul(&self.gain)?.tanh()?;
        Ok(((hidden - (forget * hidden)?)? + (gain * message)?)?)
    }
}

/// Message gates of a loop layer, in message order.
#[derive(Debug, Clone)]
struct Controllers {
    query: MessageGate,
    key: MessageGate,
    value: MessageGate,
    mlp: MessageGate,
}

#[derive(Debug, Clone)]
struct Layer {
    kind: Inkling2LayerKind,
    heads: Inkling2Heads,
    boundary: bool,
    /// Depth-residual queries of the attention input (`None` on layer 0):
    /// one row, or query/key/value rows on full layers.
    attention_query: Option<Tensor>,
    mlp_query: Tensor,
    input_norm: InputNorm,
    query_proj: Projection,
    key_proj: Projection,
    value_proj: Projection,
    output_proj: Projection,
    output_gate: Projection,
    rel_proj: Projection,
    sink_proj: Projection,
    query_scale: Tensor,
    rel_scale: Tensor,
    /// `[d_rel, rel_extent]`.
    rel_bank: Tensor,
    kv_conv: KvConv,
    attention_conv: ConvTaps,
    mlp_conv: ConvTaps,
    mlp_norm: Tensor,
    moe: Inkling2Moe,
    controllers: Option<Controllers>,
}

/// The four convolution histories of one layer application: the last
/// `kernel - 1` inputs of the key, value, attention-output and MLP-output
/// convolutions, `[kernel - 1, channels]` each, oldest first.
#[derive(Debug, Clone)]
pub struct Inkling2ConvHistory {
    pub key: Tensor,
    pub value: Tensor,
    pub attention: Tensor,
    pub mlp: Tensor,
}

impl Inkling2ConvHistory {
    pub fn tensors(&self) -> [&Tensor; CONV_STATES_PER_APPLICATION] {
        [&self.key, &self.value, &self.attention, &self.mlp]
    }

    pub fn from_tensors(tensors: [Tensor; CONV_STATES_PER_APPLICATION]) -> Self {
        let [key, value, attention, mlp] = tensors;
        Self {
            key,
            value,
            attention,
            mlp,
        }
    }
}

/// Convolution state of a sequence: one history set per layer application.
#[derive(Debug, Clone)]
pub struct Inkling2ConvState {
    pub histories: Vec<Inkling2ConvHistory>,
}

/// Where a sequence's keys and values live. The trunk appends a span's keys
/// and values and gets back the context its queries attend over.
pub trait Inkling2Context {
    /// Appends `keys` and `values` (`[seq, kv_heads, head_dim]`, F32) of
    /// layer application `application` at positions `first..first + seq`
    /// and returns `(keys, values, oldest)`: the context in F32, oldest
    /// first, ending with the span, and the position of its first row. With
    /// a `window`, the context holds at least the `window` keys the span's
    /// first query sees.
    fn append(
        &mut self,
        application: usize,
        keys: &Tensor,
        values: &Tensor,
        window: Option<usize>,
        first: usize,
    ) -> Result<(Tensor, Tensor, usize)>;

    /// Appends as [`Self::append`] does and attends in the same call, when
    /// the context has a fused attention for it: `queries`
    /// (`[heads, seq, head_dim]`), `profiles` (`[heads, seq, extent]`, the
    /// position bias by backward distance, zero beyond the extent) and
    /// `sinks` (`[heads, seq, 1]`) are F32; the result is the attention
    /// output `[seq, heads, head_dim]`. `None` leaves the keys and values
    /// unwritten for the caller to append and attend itself.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &mut self,
        _application: usize,
        _keys: &Tensor,
        _values: &Tensor,
        _queries: &Tensor,
        _profiles: &Tensor,
        _sinks: &Tensor,
        _scale: f32,
        _window: Option<usize>,
        _first: usize,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }
}

/// Where the rows of a batched decode step keep their keys and values: one
/// token of each of several sequences, in one arena.
pub trait Inkling2RowsContext {
    /// Writes row `r`'s key and value (`[rows, kv_heads, head_dim]`, F32) of
    /// layer application `application` at its sequence's next position and
    /// attends each row over its own sequence: `queries`
    /// (`[heads, rows, head_dim]`), `profiles` (`[heads, rows, extent]`) and
    /// `sinks` (`[heads, rows, 1]`) as [`Inkling2Context::attend`] takes
    /// them. Returns `[rows, heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn attend_rows(
        &mut self,
        application: usize,
        keys: &Tensor,
        values: &Tensor,
        queries: &Tensor,
        profiles: &Tensor,
        sinks: &Tensor,
        scale: f32,
        window: Option<usize>,
    ) -> Result<Tensor>;
}

/// How a pass reaches its keys and values: a span of one sequence, or one
/// token of each of several sequences.
enum Attention<'a> {
    Span {
        first: usize,
        context: &'a mut dyn Inkling2Context,
    },
    Rows {
        positions: &'a [usize],
        /// The rows' log scale (`[rows, 1, 1]`) when the caller has it on
        /// the device already (a graphed step); else made from `positions`.
        log_scale: Option<&'a Tensor>,
        context: &'a mut dyn Inkling2RowsContext,
    },
}

impl Attention<'_> {
    /// The positions of the pass's rows.
    fn positions(&self, seq: usize) -> Vec<usize> {
        match self {
            Self::Span { first, .. } => (*first..*first + seq).collect(),
            Self::Rows { positions, .. } => positions.to_vec(),
        }
    }

    /// The rows' log scale when given as a tensor.
    fn given_log_scale(&self) -> Option<Tensor> {
        match self {
            Self::Rows {
                log_scale: Some(log_scale),
                ..
            } => Some((*log_scale).clone()),
            _ => None,
        }
    }
}

/// Keys and values held as plain tensors (the reference state).
#[derive(Debug, Clone)]
pub struct Inkling2DenseContext {
    /// Per application: `[keys, kv_heads, head_dim]` keys and values.
    held: Vec<Option<(Tensor, Tensor)>>,
}

impl Inkling2DenseContext {
    /// An empty context for a model of `applications` layer applications.
    pub fn new(applications: usize) -> Self {
        Self {
            held: vec![None; applications],
        }
    }
}

impl Inkling2Context for Inkling2DenseContext {
    fn append(
        &mut self,
        application: usize,
        keys: &Tensor,
        values: &Tensor,
        window: Option<usize>,
        first: usize,
    ) -> Result<(Tensor, Tensor, usize)> {
        let seq = keys.dim(0)?;
        let slot = self
            .held
            .get_mut(application)
            .ok_or_else(|| trunk_error("the state belongs to another model"))?;
        let (mut keys, mut values) = match slot.as_ref() {
            Some((held_keys, held_values)) => (
                Tensor::cat(&[held_keys, keys], 0)?,
                Tensor::cat(&[held_values, values], 0)?,
            ),
            None => (keys.clone(), values.clone()),
        };
        // Drop what no later query can see: the span's first query sees
        // `window` keys, itself included.
        let held = keys.dim(0)?;
        if let Some(window) = window {
            let needed = (window + seq - 1).min(held);
            if needed < held {
                keys = keys.narrow(0, held - needed, needed)?;
                values = values.narrow(0, held - needed, needed)?;
            }
        }
        let oldest = first + seq - keys.dim(0)?;
        *slot = Some((keys.clone(), values.clone()));
        Ok((keys, values, oldest))
    }
}

/// Everything a sequence carries from one token to the next, held by the
/// trunk itself.
#[derive(Debug, Clone)]
pub struct Inkling2SequenceState {
    position: usize,
    conv: Inkling2ConvState,
    context: Inkling2DenseContext,
}

impl Inkling2SequenceState {
    /// Tokens the sequence has consumed.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Keys held by each layer application.
    pub fn held_keys(&self) -> Vec<usize> {
        self.context
            .held
            .iter()
            .map(|held| held.as_ref().map_or(0, |(keys, _)| keys.dims()[0]))
            .collect()
    }
}

/// What a pass records beside its output, when asked.
#[derive(Debug, Default)]
pub struct Inkling2PassRecord {
    /// Layer applications whose input to record, in order; the number of
    /// applications stands for the final-norm output. Empty records nothing.
    pub tap_ids: Vec<usize>,
    /// Whether to keep every convolution's extended input, so that
    /// [`Self::conv_after`] can give the state after part of the pass.
    pub keep_conv_inputs: bool,
    /// `[seq or rows, tap_ids.len(), hidden]`, filled by the pass.
    pub taps: Option<Tensor>,
    conv_inputs: Vec<[Tensor; CONV_STATES_PER_APPLICATION]>,
}

impl Inkling2PassRecord {
    pub fn with_taps(tap_ids: Vec<usize>) -> Self {
        Self {
            tap_ids,
            ..Self::default()
        }
    }

    /// The convolution state after the first `consumed` tokens of the
    /// recorded span (`1..=seq`): what the state would be had the span
    /// stopped there.
    pub fn conv_after(&self, consumed: usize, kernel: usize) -> Result<Inkling2ConvState> {
        if self.conv_inputs.is_empty() {
            return Err(trunk_error("the pass kept no convolution inputs"));
        }
        Ok(Inkling2ConvState {
            histories: self
                .conv_inputs
                .iter()
                .map(|inputs| {
                    let [key, value, attention, mlp] = inputs
                        .each_ref()
                        .map(|input| history_after(input, consumed, kernel));
                    Ok(Inkling2ConvHistory {
                        key: key?,
                        value: value?,
                        attention: attention?,
                        mlp: mlp?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        })
    }
}

/// Activations recorded for parity tests.
#[derive(Debug, Default)]
pub struct Inkling2Trace {
    pub entries: Vec<(String, Tensor)>,
}

#[derive(Debug, Clone)]
pub struct Inkling2Trunk {
    config: Inkling2Config,
    applications: Vec<Inkling2Application>,
    device: Device,
    /// The dtype the projection weights were loaded in.
    projection_dtype: DType,
    /// `[vocab, hidden]`, in the projection dtype.
    embedding: Tensor,
    embedding_norm: Tensor,
    final_norm: Tensor,
    /// Hidden to `unpadded_vocab`.
    unembedding: Projection,
    output_query: Tensor,
    /// Per loop layer, `[4, hidden]`: query, key, value, mlp.
    message_queries: Vec<Tensor>,
    layers: Vec<Layer>,
}

impl Inkling2Trunk {
    /// Loads the trunk on `device`, its projection weights in the dtype the
    /// device's backend holds them in ([`precision::projection_dtype`]).
    pub fn load(
        checkpoint: &Inkling2Checkpoint,
        config: &Inkling2Config,
        device: &Device,
    ) -> Result<Self> {
        let dtype = precision::projection_dtype(precision::backend_of(device));
        Self::load_with_dtype(checkpoint, config, device, dtype)
    }

    /// [`Self::load`] with the projection weights in `projection_dtype`.
    pub(crate) fn load_with_dtype(
        checkpoint: &Inkling2Checkpoint,
        config: &Inkling2Config,
        device: &Device,
        projection_dtype: DType,
    ) -> Result<Self> {
        let dense = |name: &str| checkpoint.tensor(name, device, DType::F32);
        let projection = |name: &str| Projection::load(checkpoint, name, device, projection_dtype);
        let t = TEXT_PREFIX;
        let h = config.hidden;

        // Two stored tensors of `[2 * loop_layers, hidden]`: (query, mlp)
        // and (key, value) of each loop layer. Messages are used in the
        // order query, key, value, mlp.
        let loop_layers = config.loop_layers();
        let queries =
            dense(&format!("{t}.middle_cycle_cross_pass_queries"))?.reshape((loop_layers, 2, h))?;
        let kv_queries = dense(&format!("{t}.middle_cycle_cross_pass_kv_queries"))?.reshape((
            loop_layers,
            2,
            h,
        ))?;
        let message_queries = (0..loop_layers)
            .map(|index| -> Result<Tensor> {
                let pair = queries.narrow(0, index, 1)?.squeeze(0)?;
                let kv = kv_queries.narrow(0, index, 1)?.squeeze(0)?;
                Ok(Tensor::cat(
                    &[pair.narrow(0, 0, 1)?, kv, pair.narrow(0, 1, 1)?],
                    0,
                )?)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut layers = Vec::with_capacity(config.layers);
        for layer in 0..config.layers {
            let l = layer_prefix(layer);
            let heads = config.heads(layer);
            let kind = config.layer_kinds[layer];
            // `attn_queries.{i}` is the attention-input query of layer `i + 1`.
            let attention_query = if layer == 0 {
                None
            } else {
                let query = dense(&format!("{t}.attn_res.attn_queries.{}", layer - 1))?;
                let rows = query.elem_count() / h;
                Some(query.reshape((rows, h))?)
            };
            let (input_norm, kv_conv) = match kind {
                Inkling2LayerKind::Sliding => (
                    InputNorm::Shared(dense(&format!("{l}.attn_norm.weight"))?),
                    KvConv::Static {
                        key: ConvTaps::load(
                            checkpoint,
                            &format!("{l}.attn.k_sconv.weight"),
                            device,
                        )?,
                        value: ConvTaps::load(
                            checkpoint,
                            &format!("{l}.attn.v_sconv.weight"),
                            device,
                        )?,
                    },
                ),
                Inkling2LayerKind::Full => (
                    InputNorm::Split {
                        query: dense(&format!("{l}.q_input_norm.weight"))?,
                        key: dense(&format!("{l}.k_input_norm.weight"))?,
                        value: dense(&format!("{l}.v_input_norm.weight"))?,
                    },
                    KvConv::Dynamic {
                        key: DynamicConv::load(
                            checkpoint,
                            &format!("{l}.attn.k_sconv"),
                            heads.kv_heads,
                            device,
                            projection_dtype,
                        )?,
                        value: DynamicConv::load(
                            checkpoint,
                            &format!("{l}.attn.v_sconv"),
                            heads.kv_heads,
                            device,
                            projection_dtype,
                        )?,
                    },
                ),
            };
            let controllers = if config.is_loop_layer(layer) {
                let gate = |which: &str| {
                    MessageGate::load(checkpoint, &format!("{l}.controllers.{which}"), device)
                };
                Some(Controllers {
                    query: gate("attn")?,
                    key: gate("k")?,
                    value: gate("v")?,
                    mlp: gate("mlp")?,
                })
            } else {
                None
            };
            layers.push(Layer {
                kind,
                heads,
                boundary: config.is_block_boundary(layer),
                attention_query,
                mlp_query: dense(&format!("{t}.attn_res.mlp_queries.{layer}"))?.reshape((1, h))?,
                input_norm,
                query_proj: projection(&format!("{l}.attn.wq_du.weight"))?,
                key_proj: projection(&format!("{l}.attn.wk_dv.weight"))?,
                value_proj: projection(&format!("{l}.attn.wv_dv.weight"))?,
                output_proj: projection(&format!("{l}.attn.wo_ud.weight"))?,
                output_gate: projection(&format!("{l}.attn.gate_attn.weight"))?,
                rel_proj: projection(&format!("{l}.attn.wr_du.weight"))?,
                sink_proj: projection(&format!("{l}.attn.attn_sink_proj.weight"))?,
                query_scale: dense(&format!("{l}.attn.q_l2_clip.scale"))?,
                rel_scale: dense(&format!("{l}.attn.rel_l2_clip.scale"))?,
                rel_bank: dense(&format!("{l}.attn.rel_logits_proj.proj"))?,
                kv_conv,
                attention_conv: ConvTaps::load(
                    checkpoint,
                    &format!("{l}.attn_sconv.weight"),
                    device,
                )?,
                mlp_conv: ConvTaps::load(checkpoint, &format!("{l}.mlp_sconv.weight"), device)?,
                mlp_norm: dense(&format!("{l}.mlp_norm.weight"))?,
                moe: Inkling2Moe::new(
                    config,
                    checkpoint.host_f32(&format!("{l}.mlp.gate.weight"))?,
                    checkpoint.host_f32(&format!("{l}.mlp.gate.bias"))?,
                    checkpoint.experts(layer, ExpertProjection::GateUp)?,
                    checkpoint.experts(layer, ExpertProjection::Down)?,
                )?,
                controllers,
            });
        }

        Ok(Self {
            applications: config.applications(),
            device: device.clone(),
            projection_dtype,
            embedding: precision::table(
                checkpoint,
                &format!("{t}.embed.weight"),
                device,
                projection_dtype,
            )?,
            embedding_norm: dense(&format!("{t}.embed_norm.weight"))?,
            final_norm: dense(&format!("{t}.norm.weight"))?,
            // Stored padded to the embedding's row count; only the first
            // `unpadded_vocab` rows are the model's.
            unembedding: Projection::load_rows(
                checkpoint,
                &format!("{t}.unembed.weight"),
                config.unpadded_vocab,
                device,
                projection_dtype,
            )?,
            output_query: dense(&format!("{t}.attn_res.output_query"))?.reshape((1, h))?,
            message_queries,
            layers,
            config: config.clone(),
        })
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The dtype the projection weights were asked to load in.
    pub fn projection_dtype(&self) -> DType {
        self.projection_dtype
    }

    /// Projection weights held in F32 although a 16-bit dtype was asked
    /// for: tensors F16 could not hold. Zero on a healthy load.
    pub fn widened_projections(&self) -> usize {
        if self.projection_dtype == DType::F32 {
            return 0;
        }
        let mut held = vec![&self.unembedding];
        for layer in &self.layers {
            held.extend([
                &layer.query_proj,
                &layer.key_proj,
                &layer.value_proj,
                &layer.output_proj,
                &layer.output_gate,
                &layer.rel_proj,
                &layer.sink_proj,
            ]);
            if let KvConv::Dynamic { key, value } = &layer.kv_conv {
                held.extend([&key.projection, &value.projection]);
            }
        }
        held.iter()
            .filter(|projection| projection.dtype() == DType::F32)
            .count()
            + usize::from(self.embedding.dtype() == DType::F32)
    }

    /// Runs every layer's experts on the trunk's device
    /// ([`Inkling2Moe::upload`]). On an error some layers may already be
    /// uploaded; [`Self::experts_to_host`] undoes that.
    pub fn experts_to_device(&mut self) -> Result<()> {
        let device = self.device.clone();
        for layer in &mut self.layers {
            layer.moe.upload(&device)?;
        }
        Ok(())
    }

    /// Runs every layer's experts on the host again.
    pub fn experts_to_host(&mut self) {
        for layer in &mut self.layers {
            layer.moe.drop_device();
        }
    }

    pub fn experts_on_device(&self) -> bool {
        self.layers.iter().all(|layer| layer.moe.on_device())
    }

    /// Bytes of the experts' device copies.
    pub fn expert_device_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| layer.moe.device_resident_bytes())
            .sum()
    }

    /// Compares the device experts with the host path on unstructured
    /// input, one layer of each stored format, and returns the worst error
    /// relative to the largest output. The host path reads the checkpoint's
    /// own bytes, so an upload that changed them shows here.
    pub fn check_device_experts(&self) -> Result<f32> {
        let mut seen = Vec::new();
        let mut worst = 0f32;
        for layer in &self.layers {
            let format = layer.moe.gate_up().format();
            if seen.contains(&format) {
                continue;
            }
            seen.push(format);
            let rows = 3usize;
            let mut state = 0x9E37_79B9u32;
            let values = (0..rows * self.config.hidden)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state as f32 / u32::MAX as f32) * 2.0 - 1.0
                })
                .collect::<Vec<_>>();
            let want = layer.moe.forward(&values);
            let input = Tensor::from_vec(values, (rows, self.config.hidden), &self.device)?;
            let got = layer
                .moe
                .forward_tensor(&input)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let scale = want.iter().fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
            for (got, want) in got.iter().zip(&want) {
                let error = (got - want).abs() / scale;
                worst = if error.is_finite() {
                    worst.max(error)
                } else {
                    f32::INFINITY
                };
            }
        }
        Ok(worst)
    }

    /// Bytes the packed experts keep resident.
    pub fn expert_resident_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| layer.moe.resident_bytes())
            .sum()
    }

    /// Zeroed convolution histories (the state before the first token).
    pub fn new_conv_state(&self) -> Result<Inkling2ConvState> {
        let history = self.config.conv_kernel - 1;
        let zeros = |channels: usize| Tensor::zeros((history, channels), DType::F32, &self.device);
        let histories = self
            .applications
            .iter()
            .map(|application| -> Result<Inkling2ConvHistory> {
                let kv = self.config.heads(application.layer).kv_width();
                Ok(Inkling2ConvHistory {
                    key: zeros(kv)?,
                    value: zeros(kv)?,
                    attention: zeros(self.config.hidden)?,
                    mlp: zeros(self.config.hidden)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Inkling2ConvState { histories })
    }

    pub fn new_state(&self) -> Result<Inkling2SequenceState> {
        Ok(Inkling2SequenceState {
            position: 0,
            conv: self.new_conv_state()?,
            context: Inkling2DenseContext {
                held: vec![None; self.applications.len()],
            },
        })
    }

    /// `1 + alpha * ln(max((position + 1) / n_floor, 1))` per position, on
    /// the host in F64 (device `ln` is not exact on every backend).
    fn log_scale(&self, positions: &[usize]) -> Result<Tensor> {
        let seq = positions.len();
        let values = positions
            .iter()
            .map(|&position| {
                let ratio = ((position + 1) as f64 / self.config.log_scaling_n_floor).max(1.0);
                (1.0 + self.config.log_scaling_alpha * ratio.ln()) as f32
            })
            .collect::<Vec<_>>();
        Ok(Tensor::from_vec(values, (seq, 1, 1), &self.device)?)
    }

    /// The log scale of a step's rows at `positions`, `[rows, 1, 1]`, for a
    /// graphed step to take as an input.
    pub fn log_scale_of(&self, positions: &[usize]) -> Result<Tensor> {
        self.log_scale(positions)
    }

    /// [`Self::embed`] of token ids already on the device (`[rows]` U32),
    /// without reading them back: the caller checks they are in the
    /// vocabulary.
    pub fn embed_ids(&self, ids: &Tensor) -> Result<Tensor> {
        rms_norm(
            &self.embedding.index_select(ids, 0)?.to_dtype(DType::F32)?,
            &self.embedding_norm,
            self.config.rms_norm_eps,
        )
    }

    /// The body of a graphed decode step: one token per row through the
    /// trunk with every per-step value already on the device. `stacked`
    /// holds each application's histories stacked over the rows (`[rows,
    /// kernel - 1, channels]`) and is advanced in place; `log_scale` is
    /// [`Self::log_scale_of`] the rows' positions. Nothing is read back.
    pub fn forward_rows_on_device(
        &self,
        embeddings: &Tensor,
        log_scale: &Tensor,
        stacked: &mut Inkling2ConvState,
        context: &mut dyn Inkling2RowsContext,
    ) -> Result<Tensor> {
        self.forward_pass(
            embeddings,
            Attention::Rows {
                positions: &[],
                log_scale: Some(log_scale),
                context,
            },
            stacked,
            None,
            None,
            None,
        )
    }

    /// Embeddings of `tokens`, `[seq, hidden]`.
    pub fn embed(&self, tokens: &[u32]) -> Result<Tensor> {
        if let Some(token) = tokens
            .iter()
            .find(|token| **token as usize >= self.config.vocab)
        {
            return Err(trunk_error(format!(
                "token {token} is outside the vocabulary"
            )));
        }
        let ids = Tensor::from_vec(tokens.to_vec(), tokens.len(), &self.device)?;
        // The rows widen exactly; the norm runs in F32.
        rms_norm(
            &self.embedding.index_select(&ids, 0)?.to_dtype(DType::F32)?,
            &self.embedding_norm,
            self.config.rms_norm_eps,
        )
    }

    /// [`Self::embed`] with the embeddings of the `image_token` positions
    /// replaced by image features, as the reference does: the features go in
    /// after the embedding norm, unnormalised. `features` is `[slots,
    /// hidden]` for every image token of the whole prompt in order, and
    /// `used` of them belong to tokens before this span.
    pub fn embed_with_images(
        &self,
        tokens: &[u32],
        image_token: u32,
        features: &Tensor,
        used: usize,
    ) -> Result<Tensor> {
        let embedded = self.embed(tokens)?;
        let slots = tokens.iter().filter(|token| **token == image_token).count();
        if slots == 0 {
            return Ok(embedded);
        }
        let (available, width) = features.dims2()?;
        if width != self.config.hidden || used + slots > available {
            return Err(trunk_error(format!(
                "image tokens {used}..{} need features of width {}, got {available} of width {width}",
                used + slots,
                self.config.hidden
            )));
        }
        let features = features
            .to_device(&self.device)?
            .to_dtype(embedded.dtype())?;
        let mut parts = Vec::new();
        let (mut at, mut next) = (0, used);
        while at < tokens.len() {
            let image = tokens[at] == image_token;
            let run = tokens[at..]
                .iter()
                .take_while(|token| (**token == image_token) == image)
                .count();
            if image {
                parts.push(features.narrow(0, next, run)?);
                next += run;
            } else {
                parts.push(embedded.narrow(0, at, run)?);
            }
            at += run;
        }
        Ok(Tensor::cat(&parts, 0)?)
    }

    /// The pure stage before a layer application's attention core: the
    /// depth-residual read, the message gates, the input norms, the query,
    /// key and value projections with their convolutions and norms, the
    /// position-bias profiles, the sink logits and the output gate.
    ///
    /// Inputs: hidden, key history, value history, log scale (`[seq, 1, 1]`,
    /// read by full layers), then the messages (`[seq, 4, hidden]`) on loop
    /// passes after the first, then the block states.
    ///
    /// Outputs: queries `[heads, seq, head_dim]`, bias profiles
    /// `[heads, seq, rel_extent]`, sinks `[heads, seq, 1]`, keys and values
    /// `[seq, kv_heads, head_dim]`, the output gate `[seq, query_width]`,
    /// then the next key and value histories.
    fn pre_attention(&self, index: usize, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let application = self.applications[index];
        let layer = &self.layers[application.layer];
        let c = &self.config;
        let eps = c.rms_norm_eps;
        let g = layer.heads;
        let [hidden, key_history, value_history, log_scale, rest @ ..] = inputs else {
            return Err(trunk_error("a layer stage is missing inputs"));
        };
        let (messages, block_states) = match application.pass {
            0 => (None, rest),
            _ => match rest.split_first() {
                Some((messages, states)) => (Some(messages), states),
                None => return Err(trunk_error("a loop pass is missing its messages")),
            },
        };
        let seq = hidden.dim(0)?;
        let message = |slot: usize| -> Result<Option<Tensor>> {
            messages
                .map(|messages| Ok(messages.narrow(1, slot, 1)?.squeeze(1)?))
                .transpose()
        };

        // Inputs of the query, key and value projections.
        let read = match &layer.attention_query {
            None => vec![hidden.clone()],
            Some(query) => {
                let read = depth_read(query, block_states, hidden)?;
                (0..query.dim(0)?)
                    .map(|row| Ok(read.narrow(1, row, 1)?.squeeze(1)?))
                    .collect::<Result<Vec<_>>>()?
            }
        };
        let pick = |slot: usize| read[slot.min(read.len() - 1)].clone();
        let (mut query_input, mut key_input, mut value_input) = (pick(0), pick(1), pick(2));
        if let (Some(q), Some(k), Some(v)) = (message(0)?, message(1)?, message(2)?) {
            let gates = layer
                .controllers
                .as_ref()
                .ok_or_else(|| trunk_error("a message reached a layer outside the loop"))?;
            query_input = gates.query.forward(&query_input, &q, eps)?;
            key_input = gates.key.forward(&key_input, &k, eps)?;
            value_input = gates.value.forward(&value_input, &v, eps)?;
        }
        let (query_input, key_input, value_input) = match &layer.input_norm {
            InputNorm::Shared(weight) => (
                rms_norm(&query_input, weight, eps)?,
                rms_norm(&key_input, weight, eps)?,
                rms_norm(&value_input, weight, eps)?,
            ),
            InputNorm::Split { query, key, value } => (
                rms_norm(&query_input, query, eps)?,
                rms_norm(&key_input, key, eps)?,
                rms_norm(&value_input, value, eps)?,
            ),
        };
        let full = layer.kind == Inkling2LayerKind::Full;

        let projected = layer.query_proj.forward(&query_input)?;
        // `[heads, seq, head_dim]`.
        let fused_queries = if fused_rows_on() {
            inkling2_rows::l2_clip_rows(
                &projected,
                g.heads,
                g.head_dim,
                Some(&layer.query_scale),
                full.then_some(log_scale),
                c.qk_l2_clip_threshold,
                true,
            )?
        } else {
            None
        };
        let queries = match fused_queries {
            Some(queries) => queries,
            None => {
                let mut queries = projected
                    .reshape((seq, g.heads, g.head_dim))?
                    .broadcast_mul(&layer.query_scale)?;
                queries = l2_clip(&queries, c.qk_l2_clip_threshold)?;
                if full {
                    queries = queries.broadcast_mul(log_scale)?;
                }
                queries.transpose(0, 1)?.contiguous()?
            }
        };

        let keys = layer.key_proj.forward(&key_input)?;
        let values = layer.value_proj.forward(&value_input)?;
        let ((keys, key_next), (values, value_next)) = match &layer.kv_conv {
            KvConv::Static { key, value } => (
                short_conv(&keys, key, key_history)?,
                short_conv(&values, value, value_history)?,
            ),
            KvConv::Dynamic { key, value } => (
                key.forward(&keys, &key_input, key_history)?,
                value.forward(&values, &value_input, value_history)?,
            ),
        };
        let keys = l2_clip(
            &keys.reshape((seq, g.kv_heads, g.head_dim))?,
            c.qk_l2_clip_threshold,
        )?;
        let values = unweighted_rms_norm(
            &values.reshape((seq, g.kv_heads, g.head_dim))?,
            c.rms_norm_eps,
        )?;

        let relative = layer.rel_proj.forward(&query_input)?;
        let fused_profiles = if fused_rows_on() {
            inkling2_rows::rel_profiles(
                &relative,
                g.heads,
                &layer.rel_scale,
                full.then_some(log_scale),
                &layer.rel_bank,
                c.rel_l2_clip_threshold,
            )?
        } else {
            None
        };
        let profiles = match fused_profiles {
            Some(profiles) => profiles,
            None => {
                let mut relative = relative
                    .reshape((seq, g.heads, c.d_rel))?
                    .broadcast_mul(&layer.rel_scale)?;
                relative = l2_clip(&relative, c.rel_l2_clip_threshold)?;
                if full {
                    relative = relative.broadcast_mul(log_scale)?;
                }
                relative
                    .broadcast_matmul(&layer.rel_bank)?
                    .transpose(0, 1)?
                    .contiguous()?
            }
        };
        // One extra logit per query whose value is zero.
        let sinks = layer
            .sink_proj
            .forward(&query_input)?
            .t()?
            .unsqueeze(2)?
            .contiguous()?;
        let gate = sigmoid(&layer.output_gate.forward(&query_input)?)?;
        Ok(vec![
            queries,
            profiles,
            sinks,
            keys.contiguous()?,
            values.contiguous()?,
            gate,
            key_next,
            value_next,
        ])
    }

    /// The attention core: appends the span's keys and values to `context`
    /// and attends over them. A context with a fused attention does both in
    /// one call. Otherwise the context returns the keys and values and the
    /// attention is composed here, with per-step index and mask tensors
    /// built on the host; that is the reference form.
    fn attend(
        &self,
        index: usize,
        staged: &[Tensor],
        attention: &mut Attention<'_>,
    ) -> Result<Tensor> {
        let g = self.layers[self.applications[index].layer].heads;
        let [queries, profiles, sinks, keys, values, ..] = staged else {
            return Err(trunk_error("the attention core is missing inputs"));
        };
        let seq = queries.dim(1)?;
        let scale = (g.head_dim as f64).powf(-0.5);
        let (first, context) = match attention {
            Attention::Span { first, context } => (*first, &mut **context),
            Attention::Rows { context, .. } => {
                let attended = context.attend_rows(
                    index,
                    keys,
                    values,
                    queries,
                    profiles,
                    sinks,
                    scale as f32,
                    g.window,
                )?;
                return Ok(attended.reshape((seq, g.query_width()))?);
            }
        };
        if let Some(attended) = context.attend(
            index,
            keys,
            values,
            queries,
            profiles,
            sinks,
            scale as f32,
            g.window,
            first,
        )? {
            return Ok(attended.reshape((seq, g.query_width()))?);
        }
        let (keys, values, oldest) = context.append(index, keys, values, g.window, first)?;
        let held_now = keys.dim(0)?;
        if values.dim(0)? != held_now || oldest + held_now != first + seq {
            return Err(trunk_error(
                "the attention context does not end at the span",
            ));
        }

        // Each KV head's query heads in one product against its keys and
        // values, which are not copied per query head: `[kv_heads, groups *
        // rows, dim]` (head `h` reads KV head `h / groups`).
        let groups = g.heads / g.kv_heads;
        let key_heads = keys.transpose(0, 1)?.transpose(1, 2)?.contiguous()?;
        let value_heads = values.transpose(0, 1)?.contiguous()?;
        // The span's queries in chunks whose scores stay near
        // `COMPOSED_SCORE_ELEMENTS`; a query's arithmetic does not depend on
        // the chunk.
        let chunk_rows = (composed_score_elements() / (g.heads * held_now).max(1)).clamp(1, seq);
        let mut outputs = Vec::with_capacity(seq.div_ceil(chunk_rows));
        for start in (0..seq).step_by(chunk_rows) {
            let rows = chunk_rows.min(seq - start);
            // Per (query, key): the bank column to read, whether the bias
            // applies, and whether the key is visible.
            let mut columns = Vec::with_capacity(rows * held_now);
            let mut inside = Vec::with_capacity(rows * held_now);
            let mut hidden_mask = Vec::with_capacity(rows * held_now);
            for query in start..start + rows {
                let query_position = (first + query) as i64;
                for key in 0..held_now {
                    let distance = query_position - (oldest + key) as i64;
                    let visible =
                        distance >= 0 && g.window.is_none_or(|window| distance < window as i64);
                    let biased = distance >= 0 && distance < g.rel_extent as i64;
                    columns.push(distance.clamp(0, g.rel_extent as i64 - 1) as u32);
                    inside.push(if biased { 1.0f32 } else { 0.0 });
                    hidden_mask.push(if visible { 0.0f32 } else { f32::NEG_INFINITY });
                }
            }
            let shape = (1, rows, held_now);
            let columns = Tensor::from_vec(columns, shape, &self.device)?
                .broadcast_as((g.heads, rows, held_now))?
                .contiguous()?;
            let inside = Tensor::from_vec(inside, shape, &self.device)?;
            let hidden_mask = Tensor::from_vec(hidden_mask, shape, &self.device)?;
            let bias = profiles
                .narrow(1, start, rows)?
                .contiguous()?
                .gather(&columns, 2)?
                .broadcast_mul(&inside)?;
            let grouped = queries.narrow(1, start, rows)?.contiguous()?.reshape((
                g.kv_heads,
                groups * rows,
                g.head_dim,
            ))?;
            let scores = (grouped
                .matmul(&key_heads)?
                .reshape((g.heads, rows, held_now))?
                * scale)?;
            let scores = (scores + bias)?.broadcast_add(&hidden_mask)?;
            let probabilities = softmax(
                &Tensor::cat(&[&scores, &sinks.narrow(1, start, rows)?], 2)?,
                2,
            )?
            .narrow(2, 0, held_now)?
            .contiguous()?
            .reshape((g.kv_heads, groups * rows, held_now))?;
            outputs.push(
                probabilities
                    .matmul(&value_heads)?
                    .reshape((g.heads, rows, g.head_dim))?
                    .transpose(0, 1)?
                    .reshape((rows, g.query_width()))?,
            );
        }
        Ok(Tensor::cat(&outputs, 0)?)
    }

    /// The pure stage after the attention core: the gated output projection
    /// and its convolution, the residual, the depth-residual read for the
    /// MLP, the experts and their convolution.
    ///
    /// Inputs: attended, output gate, hidden, attention history, MLP history,
    /// then the messages on loop passes after the first, then the block
    /// states. Outputs: the layer output, the next attention and MLP
    /// histories, and the attention output after its convolution.
    ///
    /// Pure only when the experts run on the device: the host expert path
    /// reads activations back.
    fn post_attention(&self, index: usize, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let application = self.applications[index];
        let layer = &self.layers[application.layer];
        let eps = self.config.rms_norm_eps;
        let [attended, gate, hidden, attention_history, mlp_history, rest @ ..] = inputs else {
            return Err(trunk_error("a layer stage is missing inputs"));
        };
        let (messages, block_states) = match application.pass {
            0 => (None, rest),
            _ => match rest.split_first() {
                Some((messages, states)) => (Some(messages), states),
                None => return Err(trunk_error("a loop pass is missing its messages")),
            },
        };
        let projected = layer.output_proj.forward(&(attended * gate)?)?;
        let (attended, attention_next) =
            short_conv(&projected, &layer.attention_conv, attention_history)?;

        // A block's first layer starts a fresh residual and adds its own
        // input to the states the MLP read sees.
        let mut states = block_states.to_vec();
        let residual = if layer.boundary {
            states.push(hidden.clone());
            attended.clone()
        } else {
            (hidden + &attended)?
        };
        let mut mlp_input = depth_read(&layer.mlp_query, &states, &residual)?.squeeze(1)?;
        if let Some(messages) = messages {
            let gates = layer
                .controllers
                .as_ref()
                .ok_or_else(|| trunk_error("a message reached a layer outside the loop"))?;
            let mlp_message = messages.narrow(1, 3, 1)?.squeeze(1)?;
            mlp_input = gates.mlp.forward(&mlp_input, &mlp_message, eps)?;
        }
        let mlp = layer
            .moe
            .forward_tensor(&rms_norm(&mlp_input, &layer.mlp_norm, eps)?)?;
        let (mlp, mlp_next) = short_conv(&mlp, &layer.mlp_conv, mlp_history)?;
        Ok(vec![(residual + mlp)?, attention_next, mlp_next, attended])
    }

    /// One layer application over a span. `messages` is `[seq, 4, hidden]`
    /// (query, key, value, mlp) on loop passes after the first. With `run`,
    /// the two pure stages go through its graphs (stretches `2 * index` and
    /// `2 * index + 1`).
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        index: usize,
        hidden: &Tensor,
        block_states: &[Tensor],
        messages: Option<&Tensor>,
        log_scale: &Tensor,
        history: &mut Inkling2ConvHistory,
        attention: &mut Attention<'_>,
        run: &mut Option<StepRun<'_>>,
        trace: &mut Option<&mut Inkling2Trace>,
        record: &mut Option<&mut Inkling2PassRecord>,
    ) -> Result<Tensor> {
        let shared = messages.into_iter().chain(block_states).cloned();
        let mut inputs = vec![
            hidden.clone(),
            history.key.clone(),
            history.value.clone(),
            log_scale.clone(),
        ];
        inputs.extend(shared.clone());
        let staged = stage(run, 2 * index, &inputs, &|inputs| {
            self.pre_attention(index, inputs)
        })?;
        let [.., gate, key_next, value_next] = staged.as_slice() else {
            return Err(trunk_error("a layer stage returned too little"));
        };
        let attended = self.attend(index, &staged, attention)?;

        let mut inputs = vec![
            attended,
            gate.clone(),
            hidden.clone(),
            history.attention.clone(),
            history.mlp.clone(),
        ];
        inputs.extend(shared);
        let outputs = stage(run, 2 * index + 1, &inputs, &|inputs| {
            self.post_attention(index, inputs)
        })?;
        let [out, attention_next, mlp_next, attended] = outputs.as_slice() else {
            return Err(trunk_error("a layer stage returned too little"));
        };
        // The stages return each convolution's extended input; the next
        // history is its tail (one token per row in a batch of rows).
        let consumed = if history.key.rank() == 3 {
            1
        } else {
            hidden.dim(0)?
        };
        let kernel = self.config.conv_kernel;
        let next = |extended: &Tensor| history_after(extended, consumed, kernel);
        *history = Inkling2ConvHistory {
            key: next(key_next)?,
            value: next(value_next)?,
            attention: next(attention_next)?,
            mlp: next(mlp_next)?,
        };
        if let Some(record) = record.as_deref_mut() {
            if record.keep_conv_inputs {
                record.conv_inputs.push([
                    key_next.clone(),
                    value_next.clone(),
                    attention_next.clone(),
                    mlp_next.clone(),
                ]);
            }
        }
        if let Some(trace) = trace.as_deref_mut() {
            trace
                .entries
                .push((format!("app.{index}.attn"), attended.clone()));
            trace
                .entries
                .push((format!("app.{index}.out"), out.clone()));
        }
        Ok(out.clone())
    }

    /// Stretches of a decode step's graphs: two per layer application and
    /// the final read.
    pub fn decode_stretches(&self) -> usize {
        2 * self.applications.len() + 1
    }

    /// Runs `embeddings` (`[seq, hidden]`, the next `seq` tokens of the
    /// sequence) through the trunk and returns the final hidden states.
    pub fn forward_embeddings(
        &self,
        embeddings: &Tensor,
        state: &mut Inkling2SequenceState,
        trace: Option<&mut Inkling2Trace>,
    ) -> Result<Tensor> {
        let seq = embeddings.dim(0)?;
        let out = self.forward_span(
            embeddings,
            state.position,
            &mut state.conv,
            &mut state.context,
            None,
            trace,
        )?;
        state.position += seq;
        Ok(out)
    }

    /// [`Self::forward_embeddings`] over state the caller owns: `conv` is
    /// advanced in place and the span's keys and values go to `context`.
    /// `first` is the sequence position of the span's first token. On an
    /// error `conv` may be part-way through the span; callers that need to
    /// retry run on a clone.
    ///
    /// With `graphs`, a one-token span whose experts run on the device
    /// replays its pure stages as CUDA graphs; the attention core of every
    /// layer application stays eager.
    pub fn forward_span(
        &self,
        embeddings: &Tensor,
        first: usize,
        conv: &mut Inkling2ConvState,
        context: &mut dyn Inkling2Context,
        graphs: Option<&StretchGraphs>,
        trace: Option<&mut Inkling2Trace>,
    ) -> Result<Tensor> {
        self.forward_pass(
            embeddings,
            Attention::Span { first, context },
            conv,
            graphs,
            trace,
            None,
        )
    }

    /// [`Self::forward_span`] that also fills `record`: the taps it asks
    /// for and, if asked, the convolution inputs.
    pub fn forward_span_recorded(
        &self,
        embeddings: &Tensor,
        first: usize,
        conv: &mut Inkling2ConvState,
        context: &mut dyn Inkling2Context,
        graphs: Option<&StretchGraphs>,
        record: &mut Inkling2PassRecord,
    ) -> Result<Tensor> {
        self.forward_pass(
            embeddings,
            Attention::Span { first, context },
            conv,
            graphs,
            None,
            Some(record),
        )
    }

    /// One token of each of several sequences in one pass: `embeddings` is
    /// `[rows, hidden]`, row `r` at position `positions[r]` of its sequence
    /// with convolution state `convs[r]` (advanced in place) and its keys and
    /// values reached through `context`. Returns `[rows, hidden]`. A row's
    /// result is its single-row result up to the summation order of the
    /// batched products.
    pub fn forward_rows(
        &self,
        embeddings: &Tensor,
        positions: &[usize],
        convs: &mut [&mut Inkling2ConvState],
        context: &mut dyn Inkling2RowsContext,
        record: Option<&mut Inkling2PassRecord>,
    ) -> Result<Tensor> {
        let rows = embeddings.dim(0)?;
        if rows == 0 || positions.len() != rows || convs.len() != rows {
            return Err(trunk_error(
                "a batch of rows needs one position and one state per row",
            ));
        }
        // Each application's histories, stacked over the rows.
        let mut stacked = Inkling2ConvState {
            histories: (0..self.applications.len())
                .map(|index| {
                    let stack = |pick: fn(&Inkling2ConvHistory) -> &Tensor| -> Result<Tensor> {
                        let parts = convs
                            .iter()
                            .map(|conv| {
                                conv.histories.get(index).map(pick).ok_or_else(|| {
                                    trunk_error("the state belongs to another model")
                                })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Ok(Tensor::stack(&parts, 0)?)
                    };
                    Ok(Inkling2ConvHistory {
                        key: stack(|h| &h.key)?,
                        value: stack(|h| &h.value)?,
                        attention: stack(|h| &h.attention)?,
                        mlp: stack(|h| &h.mlp)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let out = self.forward_pass(
            embeddings,
            Attention::Rows {
                positions,
                log_scale: None,
                context,
            },
            &mut stacked,
            None,
            None,
            record,
        )?;
        for (row, conv) in convs.iter_mut().enumerate() {
            for (history, next) in conv.histories.iter_mut().zip(&stacked.histories) {
                let take = |tensor: &Tensor| -> Result<Tensor> { Ok(tensor.get(row)?.copy()?) };
                *history = Inkling2ConvHistory {
                    key: take(&next.key)?,
                    value: take(&next.value)?,
                    attention: take(&next.attention)?,
                    mlp: take(&next.mlp)?,
                };
            }
        }
        Ok(out)
    }

    fn forward_pass(
        &self,
        embeddings: &Tensor,
        mut attention: Attention<'_>,
        conv: &mut Inkling2ConvState,
        graphs: Option<&StretchGraphs>,
        mut trace: Option<&mut Inkling2Trace>,
        mut record: Option<&mut Inkling2PassRecord>,
    ) -> Result<Tensor> {
        let c = &self.config;
        let (seq, hidden_size) = embeddings.dims2()?;
        if seq == 0 || hidden_size != c.hidden {
            return Err(trunk_error("empty span or wrong embedding width"));
        }
        if conv.histories.len() != self.applications.len() {
            return Err(trunk_error("the state belongs to another model"));
        }
        if let Some(trace) = trace.as_deref_mut() {
            trace
                .entries
                .push(("embed".to_string(), embeddings.clone()));
        }
        let mut hidden = embeddings.clone();
        let mut block_states: Vec<Tensor> = Vec::new();
        let mut index = 0usize;
        let log_scale = match attention.given_log_scale() {
            Some(log_scale) => log_scale,
            None => self.log_scale(&attention.positions(seq))?,
        };
        let tap_ids = record
            .as_deref()
            .map(|record| record.tap_ids.clone())
            .unwrap_or_default();
        if tap_ids.iter().any(|id| *id > self.applications.len()) {
            return Err(trunk_error("a tap names no layer application"));
        }
        let mut taps: Vec<Option<Tensor>> = vec![None; tap_ids.len()];
        // The host expert path reads activations back, which a graph cannot.
        let mut run = match graphs {
            Some(graphs) if seq == 1 && self.experts_on_device() => graphs.begin(1),
            _ => None,
        };

        macro_rules! run {
            ($layer:expr, $messages:expr) => {{
                for (slot, id) in tap_ids.iter().enumerate() {
                    if *id == index {
                        taps[slot] = Some(hidden.clone());
                    }
                }
                let out = self.apply(
                    index,
                    &hidden,
                    &block_states,
                    $messages,
                    &log_scale,
                    &mut conv.histories[index],
                    &mut attention,
                    &mut run,
                    &mut trace,
                    &mut record,
                )?;
                if self.layers[$layer].boundary {
                    block_states.push(hidden.clone());
                }
                hidden = out;
                index += 1;
            }};
        }

        for layer in 0..c.loop_start {
            run!(layer, None);
        }
        let before_loop = (hidden.clone(), block_states.clone());
        for layer in c.loop_start..c.loop_end {
            run!(layer, None);
        }
        for _ in 1..c.loop_passes {
            // The states the previous pass added, without its first (the
            // state the loop started from), plus that pass's output.
            let previous_states = block_states[before_loop.1.len() + 1..].to_vec();
            let previous_hidden = hidden.clone();
            hidden = before_loop.0.clone();
            block_states = before_loop.1.clone();
            for layer in c.loop_start..c.loop_end {
                let messages = depth_read(
                    &self.message_queries[layer - c.loop_start],
                    &previous_states,
                    &previous_hidden,
                )?;
                run!(layer, Some(&messages));
            }
        }
        for layer in c.loop_end..c.layers {
            run!(layer, None);
        }
        debug_assert_eq!(index, self.applications.len());

        let mut inputs = vec![hidden];
        inputs.extend(block_states);
        let outputs = stage(&mut run, 2 * index, &inputs, &|inputs| {
            let [hidden, block_states @ ..] = inputs else {
                return Err(trunk_error("the final read is missing inputs"));
            };
            let read = depth_read(&self.output_query, block_states, hidden)?.squeeze(1)?;
            Ok(vec![rms_norm(&read, &self.final_norm, c.rms_norm_eps)?])
        })?;
        let out = outputs
            .into_iter()
            .next()
            .ok_or_else(|| trunk_error("the final read returned nothing"))?;
        if let Some(trace) = trace {
            trace
                .entries
                .push(("final_hidden".to_string(), out.clone()));
        }
        if let Some(record) = record {
            if !tap_ids.is_empty() {
                let taps = tap_ids
                    .iter()
                    .zip(taps)
                    .map(|(id, tap)| match tap {
                        Some(tap) => Ok(tap),
                        None if *id == index => Ok(out.clone()),
                        None => Err(trunk_error("a tap was not reached")),
                    })
                    .collect::<Result<Vec<_>>>()?;
                record.taps = Some(Tensor::stack(&taps, 1)?);
            }
        }
        Ok(out)
    }

    /// [`Self::forward_embeddings`] over token ids.
    pub fn forward(
        &self,
        tokens: &[u32],
        state: &mut Inkling2SequenceState,
        trace: Option<&mut Inkling2Trace>,
    ) -> Result<Tensor> {
        self.forward_embeddings(&self.embed(tokens)?, state, trace)
    }

    /// Soft-capped logits of final hidden states, `[seq, unpadded_vocab]`.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let cap = self.config.final_logit_softcap;
        let logits = self.unembedding.forward(hidden)?;
        Ok(((logits / cap)?.tanh()? * cap)?)
    }

    /// Logits of hidden states before the soft cap, `[seq,
    /// unpadded_vocab]`: the unembedding alone, which the drafter's head
    /// projects its corrected states through.
    pub fn unembed(&self, hidden: &Tensor) -> Result<Tensor> {
        self.unembedding.forward(hidden)
    }
}
