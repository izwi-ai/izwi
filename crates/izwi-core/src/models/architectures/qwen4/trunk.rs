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
use super::state::Qwen4SequenceState;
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
/// layers increase with the physical ordinal as the arena requires.
pub fn kv_layers(config: &Qwen4Config) -> Vec<(u32, usize, usize, usize)> {
    let q = &config.qsa;
    let half = q.index_head_dim / 2;
    let main = config
        .qsa_layers()
        .map(|layer| (layer as u32, q.kv_heads, q.head_dim, q.head_dim));
    let lanes = (0..config.qsa_layer_count())
        .map(|slot| ((config.layer_count() + slot) as u32, 1, half, half));
    main.chain(lanes).collect()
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

/// Commits each segment's KV append and swaps in its advanced state when
/// `result` holds them; aborts every append otherwise.
pub(crate) fn settle<T>(
    segments: &mut [Segment<'_>],
    prepared: Vec<PreparedPhysicalPagedStep>,
    result: Result<(T, Vec<Qwen4SequenceState>)>,
) -> Result<T> {
    match result {
        Ok((out, next)) => {
            for ((segment, prepared), next) in segments.iter_mut().zip(prepared).zip(next) {
                segment.cache.commit_prepared(prepared)?;
                *segment.state = next;
            }
            Ok(out)
        }
        Err(err) => {
            for (segment, prepared) in segments.iter_mut().zip(prepared) {
                let _ = segment.cache.abort_prepared(prepared);
            }
            Err(err)
        }
    }
}

/// Every segment's n-gram context and position after its tokens.
pub(crate) fn advance(segments: &[Segment<'_>], next: &mut [Qwen4SequenceState]) {
    for (segment, state) in segments.iter().zip(next.iter_mut()) {
        for &token in segment.tokens {
            state.ngram.push(token);
        }
        state.position += segment.tokens.len();
    }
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
        let mut prepared = prepare_segments(&self.config, segments)?;
        let result = self.forward_prepared(segments, &mut prepared, phase, trace);
        let (hidden, streams) = settle(segments, prepared, result)?;
        let rows = segments.iter().map(|s| s.tokens.len()).sum::<usize>();
        self.counters.forwards.fetch_add(1, Ordering::Relaxed);
        self.counters.rows.fetch_add(rows as u64, Ordering::Relaxed);
        debug_assert_eq!(hidden.len(), rows * self.config.hidden);
        Ok((hidden, streams))
    }

    #[allow(clippy::type_complexity)]
    fn forward_prepared(
        &self,
        segments: &[Segment<'_>],
        prepared: &mut [PreparedPhysicalPagedStep],
        phase: KernelPhase,
        mut trace: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<((Vec<f32>, Vec<f32>), Vec<Qwen4SequenceState>)> {
        let c = &self.config;
        let width = c.stream_width();
        let mut next = segments.iter().map(|s| s.state.clone()).collect::<Vec<_>>();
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
        advance(segments, &mut next);
        Ok(((hidden, x), next))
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
                let out = ple.forward(
                    x,
                    &ple_embeddings[*slot][index],
                    n,
                    pass.next[index].ple[*slot].host_mut()?,
                    phase,
                )?;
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
