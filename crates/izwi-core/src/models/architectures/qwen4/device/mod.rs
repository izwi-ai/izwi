//! The text trunk on a GPU: the host trunk's maths (`trunk.rs`) with the
//! activations, weights and sequence state on the device.
//!
//! Metal runs F16 activations and dense weights, CUDA (SM80+) BF16; the
//! gated residual streams stay F32 everywhere. Routed experts stay FP8 and
//! run through the shared device-routed kernels, DeltaNet through the shared
//! fused conv and recurrent kernels, attention through the paged kernels
//! (sparse past the dense context, see `qsa`). Embedding rows and the PLE
//! n-gram rows are gathered from their mapped tables on the host; the
//! n-gram gather runs while the device works through the layers before the
//! first PLE layer.
//!
//! Like the host trunk, a forward runs segments (one sequence's run of
//! tokens each): row-local work over every row at once, sequence work per
//! segment. A decode step's row-local kernels are row-invariant (see
//! `linear`), so a row does not depend on its batch.

mod checks;
mod deltanet;
mod forms;
mod linear;
mod moe;
mod mtp;
mod qsa;
mod residual;

use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor};
use serde_json::json;

pub use checks::KernelChecks;
pub use forms::{DeviceForms, DEVICE_TRUNK_ENV};
pub use mtp::{DeviceMtpHead, DeviceMtpRows, DeviceMtpSegment};

use self::deltanet::DeviceDeltaNet;
use self::linear::DeviceLinear;
use self::moe::DeviceMoe;
use self::qsa::{DeviceQsa, QsaSegment, RopeRows};
use self::residual::{DevicePle, DeviceResidual};
use super::checkpoint::{
    layer_prefix, MappedRows, NgramTable, Qwen4Checkpoint, LM_HEAD, TEXT_PREFIX,
};
use super::config::{Qwen4Config, Qwen4LayerKind};
use super::linear::KernelPhase;
use super::ngram::NgramHasher;
use super::rope::Qwen4Rope;
use super::state::Qwen4SequenceState;
use super::trunk::{
    advance, close, open_pass, qsa_slots, recorded_rows, validate_cache, Forwarded, OpenPass,
    Segment,
};
use crate::error::{Error, Result};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

enum DeviceMixer {
    DeltaNet { slot: usize, net: DeviceDeltaNet },
    Qsa(DeviceQsa),
}

/// A PLE layer's n-gram rows, read on the host.
struct NgramSource {
    hasher: NgramHasher,
    table: NgramTable,
}

struct DeviceLayer {
    attn_residual: DeviceResidual,
    mlp_residual: DeviceResidual,
    mixer: DeviceMixer,
    moe: DeviceMoe,
    /// `(ple slot, layer, n-gram rows)`.
    ple: Option<(usize, DevicePle, NgramSource)>,
}

/// What one forward's layers read and advance.
struct LayerPass<'p, 's> {
    spans: &'p [std::ops::Range<usize>],
    segments: &'p [Segment<'s>],
    next: &'p mut [Qwen4SequenceState],
    /// A recorded forward's per-row states (empty otherwise).
    rows_states: &'p mut [Qwen4SequenceState],
    prepared: &'p mut [PreparedPhysicalPagedStep],
    rope_rows: &'p RopeRows,
    phase: KernelPhase,
}

#[derive(Debug, Default)]
struct Counters {
    forwards: AtomicU64,
    rows: AtomicU64,
    /// Host time inside the passes (queueing device work, not waiting on it).
    forward_micros: AtomicU64,
}

pub struct DeviceTrunk {
    config: Qwen4Config,
    forms: DeviceForms,
    device: Device,
    embed: MappedRows,
    layers: Vec<DeviceLayer>,
    final_mixer: DeviceResidual,
    lm_head: DeviceLinear,
    rope: Qwen4Rope,
    counters: Counters,
    /// A CUDA load's kernel checks (empty elsewhere).
    checks: KernelChecks,
}

impl std::fmt::Debug for DeviceTrunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceTrunk")
            .field("layers", &self.layers.len())
            .field("forms", &self.forms)
            .finish()
    }
}

impl DeviceTrunk {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        device: &Device,
        forms: DeviceForms,
    ) -> Result<Self> {
        let dtype = forms.dtype;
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
                        DeviceMixer::DeltaNet {
                            slot: deltanet_slots - 1,
                            net: DeviceDeltaNet::load(checkpoint, config, layer, device, dtype)?,
                        }
                    }
                    Qwen4LayerKind::Qsa => {
                        qsa_count += 1;
                        DeviceMixer::Qsa(DeviceQsa::load(
                            checkpoint,
                            config,
                            &l,
                            qsa_slots(config, qsa_count - 1),
                            device,
                            dtype,
                        )?)
                    }
                };
                let ple = match config.ple_index(layer) {
                    Some(ple_index) => {
                        ple_slots += 1;
                        Some((
                            ple_slots - 1,
                            DevicePle::load(checkpoint, config, layer, device, dtype)?,
                            NgramSource {
                                hasher: NgramHasher::new(&config.ple, config.vocab, ple_index),
                                table: checkpoint.ngram_table(config, layer)?,
                            },
                        ))
                    }
                    None => None,
                };
                let residual = |name: &str| {
                    DeviceResidual::load(checkpoint, config, &format!("{l}.{name}"), true, device)
                };
                Ok(DeviceLayer {
                    attn_residual: residual("attn_hyper_connection")?,
                    mlp_residual: residual("mlp_hyper_connection")?,
                    mixer,
                    moe: DeviceMoe::load(checkpoint, config, &l, device, dtype)?,
                    ple,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let h = config.hidden;
        let mut trunk = Self {
            config: config.clone(),
            forms,
            device: device.clone(),
            embed: checkpoint.mapped_rows(
                &format!("{TEXT_PREFIX}.embed_tokens.weight"),
                config.vocab,
                h,
            )?,
            layers,
            final_mixer: DeviceResidual::load(
                checkpoint,
                config,
                &format!("{TEXT_PREFIX}.hyper_connection_mixer"),
                false,
                device,
            )?,
            lm_head: DeviceLinear::stacked(
                checkpoint,
                &[(LM_HEAD, config.vocab)],
                h,
                device,
                dtype,
            )?,
            rope: Qwen4Rope::new(config),
            counters: Counters::default(),
            checks: KernelChecks::default(),
        };
        if device.is_cuda() {
            let mut checks = KernelChecks::run(device, config);
            checks.run_on(&trunk);
            checks.apply(&mut trunk);
            trunk.checks = checks;
        }
        tracing::info!(
            "Loaded the Qwen4 trunk on {:?} in {:?}: {:.2} GiB of weights ({} of {} DeltaNet and {} of {} MoE layers on fused kernels)",
            device,
            dtype,
            trunk.bytes() as f64 / (1u64 << 30) as f64,
            trunk.fused_deltanet_layers(),
            config.deltanet_layer_count(),
            trunk.fused_moe_layers(),
            config.layer_count(),
        );
        Ok(trunk)
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn forms(&self) -> DeviceForms {
        self.forms
    }

    pub fn vocab(&self) -> usize {
        self.config.vocab
    }

    pub fn rope(&self) -> &Qwen4Rope {
        &self.rope
    }

    /// The token rows of `hidden` (`[rows, hidden]`) at `rows`.
    pub(crate) fn pick_rows(hidden: &Tensor, rows: &[usize]) -> Result<Tensor> {
        let picks = rows.iter().map(|&row| row as u32).collect::<Vec<_>>();
        let picks = Tensor::from_vec(picks, rows.len(), hidden.device())?;
        Ok(hidden.index_select(&picks, 0)?)
    }

    fn fused_deltanet_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(
                |layer| matches!(&layer.mixer, DeviceMixer::DeltaNet { net, .. } if net.is_fused()),
            )
            .count()
    }

    /// Spans the chunked DeltaNet kernels have run, over every layer.
    pub fn chunked_deltanet_spans(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| match &layer.mixer {
                DeviceMixer::DeltaNet { net, .. } => net.chunked_spans(),
                DeviceMixer::Qsa(_) => 0,
            })
            .sum()
    }

    /// Sublayer residuals (and the final mixer) on the fused kernels.
    fn fused_residuals(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|layer| [&layer.attn_residual, &layer.mlp_residual])
            .chain([&self.final_mixer])
            .filter(|residual| residual.is_fused())
            .count()
    }

    /// Decode steps the multi-row DeltaNet kernels have run, over every layer.
    pub fn batched_deltanet_steps(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| match &layer.mixer {
                DeviceMixer::DeltaNet { net, .. } => net.batched_steps(),
                DeviceMixer::Qsa(_) => 0,
            })
            .sum()
    }

    /// Decode steps whose QSA rows attended in one launch, over every layer.
    pub fn batched_qsa_steps(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| match &layer.mixer {
                DeviceMixer::Qsa(qsa) => qsa.batched_steps(),
                DeviceMixer::DeltaNet { .. } => 0,
            })
            .sum()
    }

    fn fused_moe_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.moe.is_fused())
            .count()
    }

    /// Device bytes of the weights.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                layer.attn_residual.bytes()
                    + layer.mlp_residual.bytes()
                    + layer.moe.bytes()
                    + layer.ple.as_ref().map_or(0, |(_, ple, _)| ple.bytes())
                    + match &layer.mixer {
                        DeviceMixer::DeltaNet { net, .. } => net.bytes(),
                        DeviceMixer::Qsa(qsa) => qsa.bytes(),
                    }
            })
            .sum::<usize>()
            + self.final_mixer.bytes()
            + self.lm_head.bytes()
    }

    pub fn diagnostics(&self) -> serde_json::Value {
        json!({
            "device": format!("{:?}", self.device).to_ascii_lowercase(),
            "dtype": format!("{:?}", self.forms.dtype).to_ascii_lowercase(),
            "weight_bytes": self.bytes(),
            "fused_deltanet_layers": self.fused_deltanet_layers(),
            "fused_moe_layers": self.fused_moe_layers(),
            "fused_residuals": self.fused_residuals(),
            "chunked_deltanet_spans": self.chunked_deltanet_spans(),
            "batched_deltanet_steps": self.batched_deltanet_steps(),
            "batched_qsa_steps": self.batched_qsa_steps(),
            "kernel_checks": self.checks,
            "forwards": self.counters.forwards.load(Ordering::Relaxed),
            "rows": self.counters.rows.load(Ordering::Relaxed),
            "forward_micros": self.counters.forward_micros.load(Ordering::Relaxed),
        })
    }

    /// The cache must bind exactly the family's paged layers.
    pub fn validate_cache(&self, cache: &PhysicalPagedKvCache) -> Result<()> {
        validate_cache(&self.config, cache)
    }

    /// Runs `segments` and returns the final hidden rows `[total_rows,
    /// hidden]` F32 on the device, in segment order.
    pub fn forward(&self, segments: &mut [Segment<'_>], phase: KernelPhase) -> Result<Tensor> {
        Ok(self.forward_streams(segments, phase)?.0)
    }

    /// [`Self::forward`], also returning the residual streams before the
    /// final mixer (`[total_rows, streams * hidden]` F32 on the device),
    /// which the MTP head drafts from.
    pub fn forward_streams(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
    ) -> Result<(Tensor, Tensor)> {
        let pass = self.open(segments, phase, false)?;
        let out = (pass.hidden.clone(), pass.streams.clone());
        close(segments, pass, None)?;
        Ok(out)
    }

    /// Runs `segments` without committing them (see [`OpenPass`]); `record`
    /// keeps the state after each row of a one-segment forward, which runs
    /// its recurrences token by token as single steps do.
    pub fn open(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        record: bool,
    ) -> Result<OpenPass<Tensor>> {
        let started = std::time::Instant::now();
        let pass = open_pass(&self.config, segments, record, |segments, prepared| {
            self.forward_prepared(segments, prepared, phase, record)
        })?;
        self.counters
            .forward_micros
            .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        let rows = segments.iter().map(|s| s.tokens.len()).sum::<usize>();
        self.counters.forwards.fetch_add(1, Ordering::Relaxed);
        self.counters.rows.fetch_add(rows as u64, Ordering::Relaxed);
        Ok(pass)
    }

    /// The grouped expert kernels the load's checks chose (the warp kernels
    /// when no layer is fused).
    fn grouped_kernel(&self) -> crate::kernels::cuda::moe::GroupedKernel {
        if self.checks.grouped_moe == "verified" {
            crate::kernels::cuda::moe::GroupedKernel::TensorCore
        } else {
            crate::kernels::cuda::moe::GroupedKernel::Warp
        }
    }

    /// Logits `[m, vocab]` F32 on the device of `m` hidden rows.
    pub fn logits(&self, hidden: &Tensor, phase: KernelPhase) -> Result<Tensor> {
        self.lm_head
            .forward(&hidden.to_dtype(self.forms.dtype)?, phase, DType::F32)
    }

    /// The token embeddings of `tokens`, `[n, hidden]` F32 on the host.
    pub fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let h = self.config.hidden;
        let mut out = vec![0f32; tokens.len() * h];
        for (token, row) in tokens.iter().zip(out.chunks_exact_mut(h)) {
            self.embed.row(*token as usize, row)?;
        }
        Ok(out)
    }

    /// The residual rows of the segments' inputs, `[rows, streams * hidden]` F32.
    fn embeddings(&self, segments: &[Segment<'_>], rows: usize) -> Result<Tensor> {
        let (h, s) = (self.config.hidden, self.config.residual.streams);
        let mut values = vec![0f32; rows * h];
        let mut at = 0;
        for segment in segments {
            let n = segment.tokens.len();
            let out = &mut values[at * h..(at + n) * h];
            match segment.embeds {
                Some(embeds) => out.copy_from_slice(embeds),
                None => {
                    for (token, row) in segment.tokens.iter().zip(out.chunks_exact_mut(h)) {
                        self.embed.row(*token as usize, row)?;
                    }
                }
            }
            at += n;
        }
        let embeds = Tensor::from_vec(values, (rows, 1, h), &self.device)?;
        Ok(embeds
            .broadcast_as((rows, s, h))?
            .contiguous()?
            .reshape((rows, s * h))?)
    }

    /// Each PLE layer's n-gram embeddings (by PLE slot), one `[n, embed]`
    /// tensor per segment, read before the forward advances the contexts.
    fn ple_embeddings(&self, segments: &[Segment<'_>]) -> Result<Vec<Vec<Tensor>>> {
        self.layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .map(|(_, _, source)| {
                segments
                    .iter()
                    .map(|segment| {
                        let rows = source.hasher.rows(&segment.state.ngram, segment.tokens);
                        // One table row per (token, n-gram head).
                        let mut values = vec![0f32; rows.len() * source.table.dim()];
                        source.table.gather(&rows, &mut values)?;
                        let n = segment.tokens.len();
                        let dim = values.len() / n.max(1);
                        Ok(Tensor::from_vec(values, (n, dim), &self.device)?
                            .to_dtype(self.forms.dtype)?)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect()
    }

    fn forward_prepared(
        &self,
        segments: &[Segment<'_>],
        prepared: &mut [PreparedPhysicalPagedStep],
        phase: KernelPhase,
        record: bool,
    ) -> Result<Forwarded<Tensor>> {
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
        let mut x = self.embeddings(segments, rows)?;
        let rope_rows = RopeRows::new(
            &self.rope,
            segments.iter().flat_map(|s| {
                (0..s.tokens.len()).map(move |t| s.state.positions.at(s.state.position + t))
            }),
            &self.device,
        )?;
        let mut pass = LayerPass {
            spans: &spans,
            segments,
            next: &mut next,
            rows_states: &mut recorded,
            prepared,
            rope_rows: &rope_rows,
            phase,
        };
        // The device runs the layers before the first PLE layer while the
        // host gathers the n-gram rows (device work is asynchronous; nothing
        // in those layers reads back).
        let first_ple = self
            .layers
            .iter()
            .position(|layer| layer.ple.is_some())
            .unwrap_or(self.layers.len());
        for layer in &self.layers[..first_ple] {
            x = self.run_layer(layer, x, &mut pass, &[])?;
        }
        let ple_embeddings = self.ple_embeddings(segments)?;
        for layer in &self.layers[first_ple..] {
            x = self.run_layer(layer, x, &mut pass, &ple_embeddings)?;
        }
        let hidden = self.final_mixer.mix(&x, phase, DType::F32)?.input;
        advance(segments, &mut next, &mut recorded);
        Ok(Forwarded {
            hidden,
            streams: x,
            next,
            rows: recorded,
        })
    }

    /// One decoder layer over every row of the pass.
    fn run_layer(
        &self,
        layer: &DeviceLayer,
        mut x: Tensor,
        pass: &mut LayerPass<'_, '_>,
        ple_embeddings: &[Vec<Tensor>],
    ) -> Result<Tensor> {
        let dtype = self.forms.dtype;
        let phase = pass.phase;
        if let Some((slot, ple, _)) = &layer.ple {
            let mut outputs = Vec::with_capacity(pass.spans.len());
            for (index, span) in pass.spans.iter().enumerate() {
                let rows = x.narrow(0, span.start, span.len())?;
                let e = &ple_embeddings[*slot][index];
                let history = &mut pass.next[index].ple[*slot];
                outputs.push(if pass.rows_states.is_empty() {
                    ple.forward(&rows, e, history, phase)?
                } else {
                    let (out, snapshots) = ple.forward_recording(&rows, e, history, phase)?;
                    for (row, snapshot) in pass.rows_states.iter_mut().zip(snapshots) {
                        debug_assert_eq!(row.ple.len(), *slot);
                        row.ple.push(snapshot);
                    }
                    out
                });
            }
            x = (x + cat_rows(outputs)?)?;
        }
        let mixed = layer.attn_residual.mix(&x, phase, dtype)?;
        let input = mixed.input;
        let out = match &layer.mixer {
            DeviceMixer::DeltaNet { slot, net } if !pass.rows_states.is_empty() => {
                let (out, snapshots) =
                    net.forward_recording(&input, &mut pass.next[0].deltanet[*slot], phase)?;
                for (row, snapshot) in pass.rows_states.iter_mut().zip(snapshots) {
                    debug_assert_eq!(row.deltanet.len(), *slot);
                    row.deltanet.push(snapshot);
                }
                out
            }
            DeviceMixer::DeltaNet { slot, net } => {
                let mut states = pass
                    .next
                    .iter_mut()
                    .map(|state| &mut state.deltanet[*slot])
                    .collect::<Vec<_>>();
                net.forward(&input, pass.spans, &mut states, phase)?
            }
            DeviceMixer::Qsa(qsa) => {
                let mut segments = pass
                    .segments
                    .iter()
                    .zip(pass.prepared.iter_mut())
                    .zip(pass.spans)
                    .zip(pass.next.iter())
                    .map(|(((segment, prepared), span), state)| QsaSegment {
                        rows: span.clone(),
                        start: state.position,
                        plan: &state.positions,
                        cache: &*segment.cache,
                        prepared,
                    })
                    .collect::<Vec<_>>();
                qsa.forward(&input, &mut segments, pass.rope_rows, &self.rope, phase)?
            }
        };
        let inject = mixed
            .inject
            .ok_or_else(|| Error::InferenceError("a Qwen4 layer mixer has no inject".into()))?;
        x = layer.attn_residual.combine(&x, &out, &inject)?;
        let mixed = layer.mlp_residual.mix(&x, phase, dtype)?;
        let out = layer.moe.forward(&mixed.input, phase)?;
        let inject = mixed
            .inject
            .ok_or_else(|| Error::InferenceError("a Qwen4 layer mixer has no inject".into()))?;
        layer.mlp_residual.combine(&x, &out, &inject)
    }
}

fn cat_rows(mut parts: Vec<Tensor>) -> Result<Tensor> {
    Ok(if parts.len() == 1 {
        parts.remove(0)
    } else {
        Tensor::cat(&parts, 0)?
    })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
