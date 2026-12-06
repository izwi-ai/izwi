//! The MTP (multi-token prediction) head on the host: one extra decoder
//! layer that drafts the token after next from the trunk's residual streams.
//!
//! ```text
//! h = the trunk's streams at token i, before the final mixer   # [streams * hidden]
//! e = embed(token i + 1)
//! r_s = fc_embedding(enorm(e)) + fc_hidden(hnorm(h)_s)          # per stream s
//! x = r;  x_s += inject_s * qsa(mix(x));  x_s += inject_s * moe(mix(x))
//! draft logits = lm_head(mtp_mix(x))                             # shared head
//! ```
//!
//! `hnorm` is one zero-centred RMSNorm over all `streams * hidden` values,
//! `enorm` one over the embedding; the layer has no n-gram memory and its
//! mixer injects nothing. The head's own `x` (before its mixer) is the `h`
//! of the next draft when drafts chain.
//!
//! Row `i` sits at position `i` in two paged layers of the sequence's own
//! cache ([`mtp_kv_layers`], after the trunk's), written in the same append
//! as the trunk's row `i`: the trunk's forward stays open
//! (`trunk::OpenPass`) until the token after it is known, the head writes
//! its rows into the open append, and both commit together. A chained
//! draft's row is written past the cache's end and dropped ([`Qwen4MtpHead::draft_step`]).

use candle_core::Device;

use super::checkpoint::{mtp_layer_prefix, Qwen4Checkpoint, MTP_PREFIX};
use super::config::Qwen4Config;
use super::linear::{KernelPhase, Qwen4Linear};
use super::math::{rms_norm_groups, zero_centred};
use super::moe::Moe;
use super::precision::{ClassForms, ProjectionClass};
use super::qsa::{QsaLayer, QsaSlots};
use super::residual::GatedResidual;
use super::rope::{PositionPlan, Qwen4Rope};
use crate::error::{Error, Result};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

/// The head's two paged layers: its keys and values, then its index-key
/// lane, as `(model_layer, kv_heads, key_dim, value_dim)`. Their model
/// layers follow every layer of the trunk's.
pub fn mtp_kv_layers(config: &Qwen4Config) -> Vec<(u32, usize, usize, usize)> {
    let q = &config.qsa;
    let first = (config.layer_count() + config.qsa_layer_count()) as u32;
    let half = q.index_head_dim / 2;
    vec![
        (first, q.kv_heads, q.head_dim, q.head_dim),
        (first + 1, 1, half, half),
    ]
}

/// Where the head's attention reads and writes: the last two physical
/// layers of a cache that serves it.
pub fn mtp_slots(config: &Qwen4Config) -> QsaSlots {
    let q = config.qsa_layer_count();
    QsaSlots {
        kv: 2 * q,
        lane: 2 * q + 1,
    }
}

/// Refuses a geometry that does not serve the head.
pub(crate) fn check_serving(config: &Qwen4Config) -> Result<()> {
    if !config.serves_mtp || config.mtp_layers != 1 {
        return Err(Error::InvalidInput(
            "the Qwen4 MTP head runs only on a load that serves it".into(),
        ));
    }
    Ok(())
}

/// One sequence's rows through the head.
pub struct MtpSegment<'a> {
    /// The streams each row drafts from, `[n, streams * hidden]`.
    pub streams: &'a [f32],
    /// The embedding rows of the token after each row's, `[n, hidden]`.
    pub embeds: &'a [f32],
    /// The sequence's positions (the trunk's plan: row `i` is at `at(i)`).
    pub positions: &'a PositionPlan,
    /// The sequence's cache; the rows go at its end, into its open append.
    pub cache: &'a PhysicalPagedKvCache,
}

/// What the head returns for every row of a forward, in segment order.
#[derive(Debug, Clone)]
pub struct MtpRows {
    /// The head's streams before its mixer, `[rows, streams * hidden]`:
    /// the `h` of a chained draft.
    pub streams: Vec<f32>,
    /// The hidden rows the shared LM head reads, `[rows, hidden]`.
    pub hidden: Vec<f32>,
}

pub struct Qwen4MtpHead {
    fc_embedding: Qwen4Linear,
    fc_hidden: Qwen4Linear,
    /// Zero-centred gains: `[hidden]` and `[streams * hidden]`.
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    attn_residual: GatedResidual,
    mlp_residual: GatedResidual,
    attention: QsaLayer,
    moe: Moe,
    mixer: GatedResidual,
    config: Qwen4Config,
    device: Device,
}

impl std::fmt::Debug for Qwen4MtpHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4MtpHead")
            .field("resident_bytes", &self.resident_bytes())
            .finish()
    }
}

impl Qwen4MtpHead {
    /// Loads `mtp.*` with the trunk's per-class weight forms for a geometry
    /// that serves the head.
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        forms: &ClassForms,
    ) -> Result<Self> {
        check_serving(config)?;
        let h = config.hidden;
        let l = mtp_layer_prefix(0);
        let dense = forms.form(ProjectionClass::Attention);
        let fc = |name: &str| -> Result<Qwen4Linear> {
            Qwen4Linear::from_values(
                checkpoint.host_f32(&format!("{MTP_PREFIX}.{name}.weight"), &[h, h])?,
                h,
                h,
                dense,
            )
        };
        let gain = |name: &str, width: usize| -> Result<Vec<f32>> {
            Ok(zero_centred(checkpoint.host_f32(
                &format!("{MTP_PREFIX}.{name}.weight"),
                &[width],
            )?))
        };
        Ok(Self {
            fc_embedding: fc("fc_embedding")?,
            fc_hidden: fc("fc_hidden")?,
            enorm: gain("pre_fc_norm_embedding", h)?,
            hnorm: gain("pre_fc_norm_hidden", config.stream_width())?,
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
            attention: QsaLayer::load(
                checkpoint,
                config,
                &l,
                mtp_slots(config),
                forms.form(ProjectionClass::Attention),
                forms.form(ProjectionClass::Attention),
            )?,
            moe: Moe::load(
                checkpoint,
                config,
                &l,
                forms.form(ProjectionClass::RoutedExperts),
                forms.form(ProjectionClass::SharedExperts),
            )?,
            mixer: GatedResidual::load(
                checkpoint,
                config,
                &format!("{MTP_PREFIX}.hyper_connection_mixer"),
                false,
            )?,
            config: config.clone(),
            device: Device::Cpu,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.fc_embedding.resident_bytes()
            + self.fc_hidden.resident_bytes()
            + (self.enorm.len() + self.hnorm.len()) * 4
            + self.attn_residual.resident_bytes()
            + self.mlp_residual.resident_bytes()
            + self.attention.resident_bytes()
            + self.moe.resident_bytes()
            + self.mixer.resident_bytes()
    }

    /// The head's input streams `r` of `n` rows.
    fn fuse(
        &self,
        streams: &[f32],
        embeds: &[f32],
        n: usize,
        phase: KernelPhase,
    ) -> Result<Vec<f32>> {
        let (h, s) = (self.config.hidden, self.config.residual.streams);
        let eps = self.config.rms_eps as f32;
        let e =
            self.fc_embedding
                .forward(&rms_norm_groups(embeds, &self.enorm, h, eps), n, phase)?;
        let width = s * h;
        let normed = rms_norm_groups(streams, &self.hnorm, width, eps);
        // `[n, streams, hidden]` is `[n * streams, hidden]` rows to the projection.
        let mut r = self.fc_hidden.forward(&normed, n * s, phase)?;
        for (row, values) in r.chunks_exact_mut(width).enumerate() {
            let e = &e[row * h..(row + 1) * h];
            for stream in values.chunks_exact_mut(h) {
                stream.iter_mut().zip(e).for_each(|(v, e)| *v += e);
            }
        }
        Ok(r)
    }

    /// Runs `segments` through the head, writing each segment's rows into
    /// its open append `prepared` (one per segment, as many rows as the
    /// append). The caller commits or aborts the appends.
    pub(crate) fn forward(
        &self,
        segments: &[MtpSegment<'_>],
        prepared: &mut [PreparedPhysicalPagedStep],
        rope: &Qwen4Rope,
        phase: KernelPhase,
    ) -> Result<MtpRows> {
        check_serving(&self.config)?;
        let (h, width) = (self.config.hidden, self.config.stream_width());
        if segments.len() != prepared.len() {
            return Err(Error::InvalidInput(
                "a Qwen4 MTP forward needs one open append per segment".into(),
            ));
        }
        let mut x = Vec::new();
        let mut spans = Vec::with_capacity(segments.len());
        for segment in segments {
            let n = segment.embeds.len() / h;
            if n == 0 || segment.embeds.len() != n * h || segment.streams.len() != n * width {
                return Err(Error::InvalidInput(format!(
                    "a Qwen4 MTP segment of {} streams and {} embedding values",
                    segment.streams.len(),
                    segment.embeds.len()
                )));
            }
            let start = x.len() / width;
            x.extend(self.fuse(segment.streams, segment.embeds, n, phase)?);
            spans.push(start..start + n);
        }
        let rows = spans.last().map_or(0, |s| s.end);
        let mixed = self.attn_residual.mix(&x, rows, phase)?;
        let mut out = vec![0f32; rows * h];
        for ((segment, span), prepared) in segments.iter().zip(&spans).zip(prepared.iter_mut()) {
            let y = self.attention.forward(
                &mixed.input[span.start * h..span.end * h],
                span.len(),
                segment.cache.context_len(),
                segment.positions,
                rope,
                segment.cache,
                prepared,
                &self.device,
                phase,
            )?;
            out[span.start * h..span.end * h].copy_from_slice(&y);
        }
        self.attn_residual
            .combine(&mut x, &out, &mixed.inject, rows);
        let mixed = self.mlp_residual.mix(&x, rows, phase)?;
        let out = self.moe.forward(&mixed.input, rows, phase)?;
        self.mlp_residual.combine(&mut x, &out, &mixed.inject, rows);
        let hidden = self.mixer.mix(&x, rows, phase)?.input;
        Ok(MtpRows { streams: x, hidden })
    }

    /// One chained draft row of a sequence at its cache's end: `streams`
    /// (`[1, streams * hidden]`, the head's own) and the embedding of the
    /// draft it follows. The row is attended and dropped; the cache is
    /// unchanged.
    pub fn draft_step(
        &self,
        streams: &[f32],
        embeds: &[f32],
        positions: &PositionPlan,
        cache: &mut PhysicalPagedKvCache,
        rope: &Qwen4Rope,
    ) -> Result<MtpRows> {
        let mut prepared = [cache.prepare_append(cache.context_len(), 1)?];
        let rows = self.forward(
            &[MtpSegment {
                streams,
                embeds,
                positions,
                cache,
            }],
            &mut prepared,
            rope,
            KernelPhase::Step,
        );
        let [prepared] = prepared;
        cache.abort_partial(prepared)?;
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::architectures::qwen4::rope::PositionPlan;
    use crate::models::architectures::qwen4::state::Qwen4SequenceState;
    use crate::models::architectures::qwen4::tests::{
        golden_dir, relative_max, test_caches, tiny_serving_mtp, Golden,
    };
    use crate::models::architectures::qwen4::trunk::{close, Segment};

    fn argmax(row: &[f32]) -> u32 {
        row.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                if v > best.1 {
                    (i, v)
                } else {
                    best
                }
            })
            .0 as u32
    }

    /// The trunk over the golden prompt with the head's rows in the same
    /// append, then one chained draft from the head's streams, against the
    /// reference (`--mtp` golden).
    #[test]
    fn the_head_drafts_as_the_reference_and_chains() {
        let golden = Golden::load();
        let mtp_golden = Golden::load_file("golden_mtp.safetensors");
        let (config, trunk) = tiny_serving_mtp();
        let checkpoint = Qwen4Checkpoint::open(&golden_dir(), &config).unwrap();
        let head =
            Qwen4MtpHead::load(&checkpoint, &config, &trunk.precision_report().forms).unwrap();
        let tokens = golden.tokens("text.input_ids");
        let (n, h, vocab) = (tokens.len(), config.hidden, config.vocab);
        let mut caches = test_caches(&config, 64, 1);
        let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
        let positions = PositionPlan::text();
        let mut segments = [Segment {
            tokens: &tokens,
            embeds: None,
            state: &mut state,
            cache: &mut caches[0],
        }];
        let mut pass = trunk.open(&mut segments, KernelPhase::Span, false).unwrap();
        let logits = trunk
            .logits(&pass.hidden[(n - 1) * h..], 1, KernelPhase::Step)
            .unwrap();
        let next = argmax(&logits);
        assert_eq!(next, mtp_golden.tokens("mtp.next_token")[0]);
        let mut following = tokens[1..].to_vec();
        following.push(next);
        let embeds = trunk.embed_rows(&following).unwrap();
        let streams = std::mem::take(&mut pass.streams);
        let rows = head
            .forward(
                &[MtpSegment {
                    streams: &streams,
                    embeds: &embeds,
                    positions: &positions,
                    cache: segments[0].cache,
                }],
                pass.prepared_mut(),
                trunk.rope(),
                KernelPhase::Span,
            )
            .unwrap();
        close(&mut segments, pass, None).unwrap();
        assert_eq!(caches[0].context_len(), n);
        let drafted = trunk.logits(&rows.hidden, n, KernelPhase::Span).unwrap();
        let error = relative_max(&drafted, &mtp_golden.f32("mtp.logits"));
        assert!(error < 1e-4, "MTP logits {error}");

        let chain = argmax(&drafted[(n - 1) * vocab..]);
        assert_eq!(chain, mtp_golden.tokens("mtp.chain_token")[0]);
        let width = config.stream_width();
        let chained = head
            .draft_step(
                &rows.streams[(n - 1) * width..],
                &trunk.embed_rows(&[chain]).unwrap(),
                &positions,
                &mut caches[0],
                trunk.rope(),
            )
            .unwrap();
        assert_eq!(caches[0].context_len(), n);
        let chained = trunk.logits(&chained.hidden, 1, KernelPhase::Step).unwrap();
        let error = relative_max(&chained, &mtp_golden.f32("mtp.chain_logits"));
        assert!(error < 1e-4, "chained MTP logits {error}");
    }

    /// A pass the head did not write cannot commit on a cache that serves
    /// it, and a head refuses a geometry that does not serve it.
    #[test]
    fn the_head_and_the_trunk_commit_together() {
        let (config, trunk) = tiny_serving_mtp();
        let mut caches = test_caches(&config, 16, 1);
        let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
        let mut segments = [Segment {
            tokens: &[3, 4],
            embeds: None,
            state: &mut state,
            cache: &mut caches[0],
        }];
        let pass = trunk.open(&mut segments, KernelPhase::Span, false).unwrap();
        assert!(close(&mut segments, pass, None).is_err());
        assert_eq!(caches[0].context_len(), 0);
        assert_eq!(state.position, 0);

        let plain = Qwen4Config::load(&golden_dir()).unwrap();
        let checkpoint = Qwen4Checkpoint::open(&golden_dir(), &plain).unwrap();
        assert!(Qwen4MtpHead::load(&checkpoint, &plain, &trunk.precision_report().forms).is_err());
    }
}
