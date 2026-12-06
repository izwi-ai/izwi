//! The text model on the host: embeddings, 40 layers on the gated residual,
//! the final mixer and the LM head (F32 activations).
//!
//! ```text
//! x = repeat(embed(token), streams)                      # [streams * hidden]
//! per layer:  [x += ple(x)]                              # the PLE layer only
//!             x_s += inject_s * mixer(mix(x))            # DeltaNet or QSA
//!             x_s += inject_s * moe(mix(x))
//! hidden = final_mix(x);  logits = lm_head(hidden)       # no final norm
//! ```
//!
//! One forward runs any number of **segments**, each a run of tokens of one
//! sequence: a prefill span is one segment of many tokens, a decode step is
//! one segment per sequence with one token each. Row-local work (gated
//! residuals, MoE, LM head) runs over all rows at once with row-wise kernels
//! in a step; sequence work (DeltaNet, PLE, attention) runs per segment.
//! Every segment's KV append is prepared up front and committed only when
//! the whole forward succeeds; its state is advanced on a copy and swapped in
//! at the same moment, so a failed forward changes nothing.

use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::Device;
use serde_json::json;

use super::checkpoint::{layer_prefix, MappedRows, Qwen4Checkpoint, LM_HEAD, TEXT_PREFIX};
use super::config::{Qwen4Config, Qwen4LayerKind};
use super::deltanet::DeltaNet;
use super::linear::{KernelPhase, Qwen4Linear, WeightForm};
use super::moe::Moe;
use super::ple::Ple;
use super::precision::{decide_cpu_forms, PrecisionReport, ProjectionClass, Q8_0_TOLERANCE};
use super::qsa::{QsaLayer, QsaSlots};
use super::residual::GatedResidual;
use super::rope::Qwen4Rope;
use super::state::{Qwen4SequenceState, StateBuffer};
use crate::error::{Error, Result};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

/// How a CPU load stores the large projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4CpuPrecision {
    /// Q8_0 experts, dense projections and LM head (the served default).
    #[default]
    Q8_0,
    /// Exact F32 everywhere (parity tests, small models).
    F32,
}

impl Qwen4CpuPrecision {
    fn form(self) -> WeightForm {
        match self {
            Self::Q8_0 => WeightForm::Q8_0,
            Self::F32 => WeightForm::F32,
        }
    }
}

/// The physical cache layers, in physical order:
/// `(model_layer, kv_heads, key_dim, value_dim)`. QSA slot `i` of `q` owns
/// physical layer `i` (its keys and values, model layer = its decoder layer)
/// and `q + i` (its index-key lane, model layer = `layers + i`), so model
/// layers increase with the physical ordinal as the arena requires. A load
/// that serves the MTP head appends its two layers
/// ([`super::mtp::mtp_kv_layers`]).
pub fn kv_layers(config: &Qwen4Config) -> Vec<(u32, usize, usize, usize)> {
    let q = &config.qsa;
    let half = q.index_head_dim / 2;
    let main = config
        .qsa_layers()
        .map(|layer| (layer as u32, q.kv_heads, q.head_dim, q.head_dim));
    let lanes = (0..config.qsa_layer_count())
        .map(|slot| ((config.layer_count() + slot) as u32, 1, half, half));
    let mtp = if config.serves_mtp {
        super::mtp::mtp_kv_layers(config)
    } else {
        Vec::new()
    };
    main.chain(lanes).chain(mtp).collect()
}

/// Whether physical layer `physical` of [`kv_layers`] is an index-key lane.
pub fn is_lane(config: &Qwen4Config, physical: usize) -> bool {
    let q = config.qsa_layer_count();
    (q..2 * q).contains(&physical) || (config.serves_mtp && physical == 2 * q + 1)
}

/// Where QSA slot `slot`'s two paged layers sit (see [`kv_layers`]).
pub fn qsa_slots(config: &Qwen4Config, slot: usize) -> QsaSlots {
    QsaSlots {
        kv: slot,
        lane: config.qsa_layer_count() + slot,
    }
}

/// The cache must bind exactly the family's paged layers.
pub fn validate_cache(config: &Qwen4Config, cache: &PhysicalPagedKvCache) -> Result<()> {
    cache.validate_sparse_model_layers(&kv_layers(config))
}

/// Checks every segment of a forward and prepares its KV append.
pub(crate) fn prepare_segments(
    config: &Qwen4Config,
    segments: &mut [Segment<'_>],
) -> Result<Vec<PreparedPhysicalPagedStep>> {
    let c = config;
    for segment in segments.iter() {
        let n = segment.tokens.len();
        let start = segment.state.position;
        if !segment.state.is_resident() {
            return Err(Error::InferenceError(
                "a Qwen4 sequence runs only after its tensor state is restored".into(),
            ));
        }
        validate_cache(c, segment.cache)?;
        if n == 0 || segment.cache.context_len() != start {
            return Err(Error::InferenceError(format!(
                "Qwen4 segment of {n} tokens at {start}; the KV holds {}",
                segment.cache.context_len()
            )));
        }
        if segment.embeds.is_some_and(|e| e.len() != n * c.hidden) {
            return Err(Error::InvalidInput(
                "Qwen4 input embeddings do not match the tokens".into(),
            ));
        }
        if start + n > c.max_position_embeddings || start + n > segment.cache.capacity_tokens() {
            return Err(Error::InvalidInput(format!(
                "Qwen4 tokens {start}..{} exceed the context of {} or the KV's {}",
                start + n,
                c.max_position_embeddings,
                segment.cache.capacity_tokens()
            )));
        }
    }
    let mut prepared = Vec::with_capacity(segments.len());
    for index in 0..segments.len() {
        let segment = &segments[index];
        match segment
            .cache
            .prepare_append(segment.state.position, segment.tokens.len())
        {
            Ok(step) => prepared.push(step),
            Err(err) => {
                for (segment, step) in segments.iter_mut().zip(prepared) {
                    let _ = segment.cache.abort_prepared(step);
                }
                return Err(err);
            }
        }
    }
    Ok(prepared)
}

/// What a forward computed before its appends are committed: the hidden
/// rows and the streams before the final mixer (`H` is host values or a
/// device tensor), each segment's advanced state, and with rows recorded
/// the one segment's state after each of its rows but the last.
pub(crate) struct Forwarded<H> {
    pub hidden: H,
    pub streams: H,
    pub next: Vec<Qwen4SequenceState>,
    pub rows: Vec<Qwen4SequenceState>,
}

/// A forward whose KV appends are written but not committed and whose
/// states advanced on copies. The MTP head writes its rows into the same
/// appends ([`OpenPass::prepared_mut`]) before [`close`] commits them, or
/// [`abort`] drops them; nothing reaches a segment until then.
pub struct OpenPass<H> {
    /// The final hidden rows, `[rows, hidden]`, in segment order.
    pub hidden: H,
    /// The residual streams before the final mixer, `[rows, streams * hidden]`.
    pub streams: H,
    prepared: Vec<PreparedPhysicalPagedStep>,
    next: Vec<Qwen4SequenceState>,
    rows: Vec<Qwen4SequenceState>,
}

impl<H> OpenPass<H> {
    /// Each segment's open append.
    pub(crate) fn prepared_mut(&mut self) -> &mut [PreparedPhysicalPagedStep] {
        &mut self.prepared
    }
}

/// Prepares every segment's append and runs `forward` over them; a failed
/// forward aborts every append. `record` asks for the per-row states of a
/// forward of one segment.
pub(crate) fn open_pass<H>(
    config: &Qwen4Config,
    segments: &mut [Segment<'_>],
    record: bool,
    forward: impl FnOnce(&[Segment<'_>], &mut [PreparedPhysicalPagedStep]) -> Result<Forwarded<H>>,
) -> Result<OpenPass<H>> {
    if record && segments.len() != 1 {
        return Err(Error::InvalidInput(
            "a Qwen4 forward records the rows of one segment".into(),
        ));
    }
    let mut prepared = prepare_segments(config, segments)?;
    match forward(segments, &mut prepared) {
        Ok(out) => Ok(OpenPass {
            hidden: out.hidden,
            streams: out.streams,
            prepared,
            next: out.next,
            rows: out.rows,
        }),
        Err(err) => {
            for (segment, step) in segments.iter_mut().zip(prepared) {
                let _ = segment.cache.abort_prepared(step);
            }
            Err(err)
        }
    }
}

/// Commits a pass: every segment whole, or with `kept` the first `kept`
/// rows of its one segment (its state after them installed; the pass must
/// have recorded its rows).
pub(crate) fn close<H>(
    segments: &mut [Segment<'_>],
    pass: OpenPass<H>,
    kept: Option<usize>,
) -> Result<()> {
    let OpenPass {
        prepared,
        mut next,
        mut rows,
        ..
    } = pass;
    let Some(kept) = kept else {
        for ((segment, prepared), next) in segments.iter_mut().zip(prepared).zip(next) {
            segment.cache.commit_prepared(prepared)?;
            *segment.state = next;
        }
        return Ok(());
    };
    let n = segments.first().map_or(0, |s| s.tokens.len());
    let fits = segments.len() == 1 && kept >= 1 && kept <= n && (kept == n || rows.len() + 1 == n);
    if !fits {
        for (segment, step) in segments.iter_mut().zip(prepared) {
            let _ = segment.cache.abort_prepared(step);
        }
        return Err(Error::InvalidInput(format!(
            "a Qwen4 forward of {n} rows cannot keep {kept}"
        )));
    }
    let state = if kept == n {
        next.remove(0)
    } else {
        rows.swap_remove(kept - 1)
    };
    let segment = &mut segments[0];
    let prepared = prepared
        .into_iter()
        .next()
        .ok_or_else(|| Error::InferenceError("a Qwen4 pass lost its append".into()))?;
    segment.cache.commit_prepared_prefix(prepared, kept)?;
    *segment.state = state;
    Ok(())
}

/// Drops a pass: every append aborted, every state untouched.
pub(crate) fn abort<H>(segments: &mut [Segment<'_>], pass: OpenPass<H>) {
    for (segment, step) in segments.iter_mut().zip(pass.prepared) {
        let _ = segment.cache.abort_prepared(step);
    }
}

/// Every segment's n-gram context and position after its tokens, and the
/// recorded rows' after theirs.
pub(crate) fn advance(
    segments: &[Segment<'_>],
    next: &mut [Qwen4SequenceState],
    rows: &mut [Qwen4SequenceState],
) {
    for (segment, state) in segments.iter().zip(next.iter_mut()) {
        for &token in segment.tokens {
            state.ngram.push(token);
        }
        state.position += segment.tokens.len();
    }
    if let Some(segment) = segments.first() {
        for (t, row) in rows.iter_mut().enumerate() {
            for &token in &segment.tokens[..=t] {
                row.ngram.push(token);
            }
            row.position += t + 1;
        }
    }
}

/// The states a recorded forward of `segment` fills in, one per row but
/// the last: the segment's state without its tensors (each layer pushes its
/// snapshot in slot order).
pub(crate) fn recorded_rows(segment: &Segment<'_>) -> Vec<Qwen4SequenceState> {
    vec![segment.state.clone_without_tensors(); segment.tokens.len().saturating_sub(1)]
}

enum Mixer {
    DeltaNet { slot: usize, net: DeltaNet },
    Qsa(QsaLayer),
}

struct Layer {
    attn_residual: GatedResidual,
    mlp_residual: GatedResidual,
    mixer: Mixer,
    moe: Moe,
    /// `(ple slot, layer)`.
    ple: Option<(usize, Ple)>,
}

/// One sequence's run of tokens in a forward.
pub struct Segment<'a> {
    pub tokens: &'a [u32],
    /// Input embeddings `[tokens, hidden]` replacing the token embeddings
    /// (image features spliced in by the caller); `None` reads the table.
    pub embeds: Option<&'a [f32]>,
    pub state: &'a mut Qwen4SequenceState,
    pub cache: &'a mut PhysicalPagedKvCache,
}

/// What one forward's layers read and advance.
struct LayerPass<'p, 's> {
    /// The residual `[rows, streams * hidden]`.
    x: &'p mut Vec<f32>,
    rows: usize,
    /// Each segment's rows.
    spans: &'p [std::ops::Range<usize>],
    segments: &'p [Segment<'s>],
    /// Each segment's state, advancing.
    next: &'p mut [Qwen4SequenceState],
    /// A recorded forward's per-row states (empty otherwise).
    rows_states: &'p mut [Qwen4SequenceState],
    prepared: &'p mut [PreparedPhysicalPagedStep],
    phase: KernelPhase,
}

#[derive(Debug, Default)]
struct Counters {
    forwards: AtomicU64,
    rows: AtomicU64,
}

pub struct Qwen4Trunk {
    config: Qwen4Config,
    embed: MappedRows,
    layers: Vec<Layer>,
    final_mixer: GatedResidual,
    lm_head: Qwen4Linear,
    rope: Qwen4Rope,
    precision: Qwen4CpuPrecision,
    report: PrecisionReport,
    device: Device,
    counters: Counters,
}

impl std::fmt::Debug for Qwen4Trunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Trunk")
            .field("layers", &self.layers.len())
            .field("precision", &self.precision)
            .finish()
    }
}

impl Qwen4Trunk {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        precision: Qwen4CpuPrecision,
    ) -> Result<Self> {
        let report = decide_cpu_forms(checkpoint, config, precision.form(), Q8_0_TOLERANCE)?;
        let form = |class| report.forms.form(class);
        let h = config.hidden;
        let mut deltanet_slots = 0;
        let mut qsa_count = 0;
        let mut ple_slots = 0;
        let layers = config
            .layers
            .iter()
            .enumerate()
            .map(|(layer, kind)| {
                let l = layer_prefix(layer);
                let mixer = match kind {
                    Qwen4LayerKind::DeltaNet => {
                        deltanet_slots += 1;
                        Mixer::DeltaNet {
                            slot: deltanet_slots - 1,
                            net: DeltaNet::load(
                                checkpoint,
                                config,
                                layer,
                                form(ProjectionClass::DeltaNet),
                                form(ProjectionClass::DeltaNet),
                            )?,
                        }
                    }
                    Qwen4LayerKind::Qsa => {
                        qsa_count += 1;
                        let slot = qsa_count - 1;
                        Mixer::Qsa(QsaLayer::load(
                            checkpoint,
                            config,
                            &l,
                            qsa_slots(config, slot),
                            form(ProjectionClass::Attention),
                            form(ProjectionClass::Attention),
                        )?)
                    }
                };
                let ple = match config.ple_index(layer) {
                    Some(_) => {
                        ple_slots += 1;
                        Some((
                            ple_slots - 1,
                            Ple::load(checkpoint, config, layer, WeightForm::F32)?,
                        ))
                    }
                    None => None,
                };
                Ok(Layer {
                    attn_residual: GatedResidual::load(
                        checkpoint,
                        config,
                        &format!("{l}.attn_hyper_connection"),
                        true,
                    )?,
                    mlp_residual: GatedResidual::load(
                        checkpoint,
                        config,
                        &format!("{l}.mlp_hyper_connection"),
                        true,
                    )?,
                    mixer,
                    moe: Moe::load(
                        checkpoint,
                        config,
                        &l,
                        form(ProjectionClass::RoutedExperts),
                        form(ProjectionClass::SharedExperts),
                    )?,
                    ple,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let lm_head = Qwen4Linear::from_values(
            checkpoint.host_f32(LM_HEAD, &[config.vocab, h])?,
            config.vocab,
            h,
            form(ProjectionClass::LmHead),
        )?;
        let trunk = Self {
            config: config.clone(),
            embed: checkpoint.mapped_rows(
                &format!("{TEXT_PREFIX}.embed_tokens.weight"),
                config.vocab,
                h,
            )?,
            layers,
            final_mixer: GatedResidual::load(
                checkpoint,
                config,
                &format!("{TEXT_PREFIX}.hyper_connection_mixer"),
                false,
            )?,
            lm_head,
            rope: Qwen4Rope::new(config),
            precision,
            report,
            device: Device::Cpu,
            counters: Counters::default(),
        };
        tracing::info!(
            "Loaded the Qwen4 trunk on the CPU: {:.2} GiB resident ({:?})",
            trunk.resident_bytes() as f64 / (1u64 << 30) as f64,
            precision
        );
        Ok(trunk)
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn rope(&self) -> &Qwen4Rope {
        &self.rope
    }

    pub fn precision(&self) -> Qwen4CpuPrecision {
        self.precision
    }

    /// What the Q8_0 self-check decided at load.
    pub fn precision_report(&self) -> &PrecisionReport {
        &self.report
    }

    pub fn resident_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                layer.attn_residual.resident_bytes()
                    + layer.mlp_residual.resident_bytes()
                    + layer.moe.resident_bytes()
                    + layer
                        .ple
                        .as_ref()
                        .map_or(0, |(_, ple)| ple.resident_bytes())
                    + match &layer.mixer {
                        Mixer::DeltaNet { net, .. } => net.resident_bytes(),
                        Mixer::Qsa(qsa) => qsa.resident_bytes(),
                    }
            })
            .sum::<usize>()
            + self.final_mixer.resident_bytes()
            + self.lm_head.resident_bytes()
    }

    pub fn diagnostics(&self) -> serde_json::Value {
        json!({
            "resident_bytes": self.resident_bytes(),
            "precision": format!("{:?}", self.precision),
            "precision_check": self.report.diagnostics(),
            "forwards": self.counters.forwards.load(Ordering::Relaxed),
            "rows": self.counters.rows.load(Ordering::Relaxed),
        })
    }

    /// The cache must bind exactly the family's paged layers.
    pub fn validate_cache(&self, cache: &PhysicalPagedKvCache) -> Result<()> {
        validate_cache(&self.config, cache)
    }

    /// The token embeddings of `tokens`, `[n, hidden]` F32.
    pub fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let h = self.config.hidden;
        let mut out = vec![0f32; tokens.len() * h];
        for (token, row) in tokens.iter().zip(out.chunks_exact_mut(h)) {
            self.embed.row(*token as usize, row)?;
        }
        Ok(out)
    }

    /// The embedding of `token`, repeated over the streams, appended to `out`.
    fn embed_into(&self, token: u32, out: &mut Vec<f32>) -> Result<()> {
        let h = self.config.hidden;
        let at = out.len();
        out.resize(at + h, 0.0);
        self.embed.row(token as usize, &mut out[at..])?;
        for _ in 1..self.config.residual.streams {
            out.extend_from_within(at..at + h);
        }
        Ok(())
    }

    /// The streams of input `embeds` (`[n, hidden]`), appended to `out`.
    fn streams_into(&self, embeds: &[f32], out: &mut Vec<f32>) {
        for row in embeds.chunks_exact(self.config.hidden) {
            for _ in 0..self.config.residual.streams {
                out.extend_from_slice(row);
            }
        }
    }

    /// Runs `segments` and returns the final hidden rows `[total_rows, hidden]`
    /// in segment order. `trace` collects the residual after each layer
    /// (`[total_rows, streams * hidden]` each) for parity tests.
    pub fn forward(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        Ok(self.forward_streams(segments, phase, trace)?.0)
    }

    /// [`Self::forward`], also returning the residual streams before the
    /// final mixer (`[total_rows, streams * hidden]`), which the MTP head
    /// drafts from.
    pub fn forward_streams(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut pass = self.open_traced(segments, phase, false, trace)?;
        let hidden = std::mem::take(&mut pass.hidden);
        let streams = std::mem::take(&mut pass.streams);
        close(segments, pass, None)?;
        Ok((hidden, streams))
    }

    /// Runs `segments` without committing them (see [`OpenPass`]); `record`
    /// keeps the state after each row of a one-segment forward, which runs
    /// its recurrences token by token as single steps do.
    pub fn open(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        record: bool,
    ) -> Result<OpenPass<Vec<f32>>> {
        self.open_traced(segments, phase, record, None)
    }

    fn open_traced(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        record: bool,
        trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<OpenPass<Vec<f32>>> {
        let pass = open_pass(&self.config, segments, record, |segments, prepared| {
            self.forward_prepared(segments, prepared, phase, record, trace)
        })?;
        let rows = segments.iter().map(|s| s.tokens.len()).sum::<usize>();
        self.counters.forwards.fetch_add(1, Ordering::Relaxed);
        self.counters.rows.fetch_add(rows as u64, Ordering::Relaxed);
        debug_assert_eq!(pass.hidden.len(), rows * self.config.hidden);
        Ok(pass)
    }

    fn forward_prepared(
        &self,
        segments: &[Segment<'_>],
        prepared: &mut [PreparedPhysicalPagedStep],
        phase: KernelPhase,
        record: bool,
        mut trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Forwarded<Vec<f32>>> {
        let c = &self.config;
        let width = c.stream_width();
        let mut next = segments.iter().map(|s| s.state.clone()).collect::<Vec<_>>();
        let mut recorded = match (record, segments.first()) {
            (true, Some(segment)) => recorded_rows(segment),
            _ => Vec::new(),
        };
        let spans = segments
            .iter()
            .scan(0usize, |at, s| {
                let span = *at..*at + s.tokens.len();
                *at += s.tokens.len();
                Some(span)
            })
            .collect::<Vec<_>>();
        let rows = spans.last().map_or(0, |s| s.end);
        let mut x = Vec::with_capacity(rows * width);
        for segment in segments {
            match segment.embeds {
                Some(embeds) => self.streams_into(embeds, &mut x),
                None => {
                    for &token in segment.tokens {
                        self.embed_into(token, &mut x)?;
                    }
                }
            }
        }
        // The n-gram rows of every PLE layer are gathered (from the mapped
        // table, faulting pages in on first touch) while the layers before
        // the first PLE layer run.
        let first_ple = self
            .layers
            .iter()
            .position(|layer| layer.ple.is_some())
            .unwrap_or(self.layers.len());
        let mut pass = LayerPass {
            x: &mut x,
            rows,
            spans: &spans,
            segments,
            next: &mut next,
            rows_states: &mut recorded,
            prepared,
            phase,
        };
        let (ple_embeddings, early) = rayon::join(
            || self.ple_embeddings(segments),
            || -> Result<()> {
                for layer in &self.layers[..first_ple] {
                    self.run_layer(layer, &mut pass, &[])?;
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.push(pass.x.clone());
                    }
                }
                Ok(())
            },
        );
        early?;
        let ple_embeddings = ple_embeddings?;
        for layer in &self.layers[first_ple..] {
            self.run_layer(layer, &mut pass, &ple_embeddings)?;
            if let Some(trace) = trace.as_deref_mut() {
                trace.push(pass.x.clone());
            }
        }
        let hidden = self.final_mixer.mix(&x, rows, phase)?.input;
        advance(segments, &mut next, &mut recorded);
        Ok(Forwarded {
            hidden,
            streams: x,
            next,
            rows: recorded,
        })
    }

    /// The n-gram embeddings of every PLE layer (by PLE slot), per segment.
    /// A forward reads each segment's n-gram context before it advances.
    fn ple_embeddings(&self, segments: &[Segment<'_>]) -> Result<Vec<Vec<Vec<f32>>>> {
        self.layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .map(|(_, ple)| {
                segments
                    .iter()
                    .map(|segment| ple.embeddings(&ple.rows(&segment.state.ngram, segment.tokens)))
                    .collect::<Result<Vec<_>>>()
            })
            .collect()
    }

    /// One decoder layer over every row of the pass.
    fn run_layer(
        &self,
        layer: &Layer,
        pass: &mut LayerPass<'_, '_>,
        ple_embeddings: &[Vec<Vec<f32>>],
    ) -> Result<()> {
        let h = self.config.hidden;
        let width = self.config.stream_width();
        let (rows, phase) = (pass.rows, pass.phase);
        if let Some((slot, ple)) = &layer.ple {
            for (index, span) in pass.spans.iter().enumerate() {
                let n = span.len();
                let x = &mut pass.x[span.start * width..span.end * width];
                let history = pass.next[index].ple[*slot].host_mut()?;
                let e = &ple_embeddings[*slot][index];
                let out = if pass.rows_states.is_empty() {
                    ple.forward(x, e, n, history, phase)?
                } else {
                    let (out, snapshots) = ple.forward_recording(x, e, n, history, phase)?;
                    for (row, snapshot) in pass.rows_states.iter_mut().zip(snapshots) {
                        debug_assert_eq!(row.ple.len(), *slot);
                        row.ple.push(StateBuffer::Host(snapshot));
                    }
                    out
                };
                x.iter_mut().zip(&out).for_each(|(v, o)| *v += o);
            }
        }
        let mixed = layer.attn_residual.mix(pass.x, rows, phase)?;
        let mut out = vec![0f32; rows * h];
        for (index, span) in pass.spans.iter().enumerate() {
            let n = span.len();
            let input = &mixed.input[span.start * h..span.end * h];
            let state = &mut pass.next[index];
            let y = match &layer.mixer {
                Mixer::DeltaNet { slot, net } if !pass.rows_states.is_empty() => {
                    let (y, snapshots) =
                        net.forward_recording(input, n, &mut state.deltanet[*slot], phase)?;
                    for (row, snapshot) in pass.rows_states.iter_mut().zip(snapshots) {
                        debug_assert_eq!(row.deltanet.len(), *slot);
                        row.deltanet.push(snapshot);
                    }
                    y
                }
                Mixer::DeltaNet { slot, net } => {
                    net.forward(input, n, &mut state.deltanet[*slot], phase)?
                }
                Mixer::Qsa(qsa) => qsa.forward(
                    input,
                    n,
                    state.position,
                    &state.positions,
                    &self.rope,
                    pass.segments[index].cache,
                    &mut pass.prepared[index],
                    &self.device,
                    phase,
                )?,
            };
            out[span.start * h..span.end * h].copy_from_slice(&y);
        }
        layer
            .attn_residual
            .combine(pass.x, &out, &mixed.inject, rows);
        let mixed = layer.mlp_residual.mix(pass.x, rows, phase)?;
        let out = layer.moe.forward(&mixed.input, rows, phase)?;
        layer
            .mlp_residual
            .combine(pass.x, &out, &mixed.inject, rows);
        Ok(())
    }

    /// Logits `[m, vocab]` of `m` hidden rows.
    pub fn logits(&self, hidden: &[f32], m: usize, phase: KernelPhase) -> Result<Vec<f32>> {
        self.lm_head.forward(hidden, m, phase)
    }

    pub fn vocab(&self) -> usize {
        self.config.vocab
    }
}
