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
//! of the next draft when drafts chain. Row `i` sits at position `i` in the
//! head's own paged cache: one QSA layer's keys and values and its index-key
//! lane ([`mtp_kv_layers`]), which trails the trunk's cache by one token
//! because row `i` needs token `i + 1`.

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

/// The head's paged layers, in physical order: its keys and values, then
/// its index-key lane, as `(model_layer, kv_heads, key_dim, value_dim)`.
/// Their model layers follow every layer of the trunk's cache
/// ([`super::trunk::kv_layers`]), so the two never share a number.
pub fn mtp_kv_layers(config: &Qwen4Config) -> Vec<(u32, usize, usize, usize)> {
    let q = &config.qsa;
    let first = (config.layer_count() + config.qsa_layer_count()) as u32;
    let half = q.index_head_dim / 2;
    vec![
        (first, q.kv_heads, q.head_dim, q.head_dim),
        (first + 1, 1, half, half),
    ]
}

/// Where the head's attention reads and writes in its cache.
pub const MTP_SLOTS: QsaSlots = QsaSlots { kv: 0, lane: 1 };

/// The head's cache must bind exactly [`mtp_kv_layers`].
pub fn validate_mtp_cache(config: &Qwen4Config, cache: &PhysicalPagedKvCache) -> Result<()> {
    cache.validate_sparse_model_layers(&mtp_kv_layers(config))
}

/// One sequence's rows through the head.
pub struct MtpSegment<'a> {
    /// The streams each row drafts from, `[n, streams * hidden]`.
    pub streams: &'a [f32],
    /// The embedding rows of the token after each row's, `[n, hidden]`.
    pub embeds: &'a [f32],
    /// The sequence's positions (the trunk's plan: row `i` is at `at(i)`).
    pub positions: &'a PositionPlan,
    /// The head's cache; the rows go at its end.
    pub cache: &'a mut PhysicalPagedKvCache,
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
    /// Loads `mtp.*` with the trunk's per-class weight forms.
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        forms: &ClassForms,
    ) -> Result<Self> {
        if config.mtp_layers != 1 {
            return Err(Error::InvalidInput(format!(
                "Qwen4 MTP drafting needs one MTP layer; the checkpoint has {}",
                config.mtp_layers
            )));
        }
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
                MTP_SLOTS,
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

    /// Runs `segments` through the head and appends their rows to each
    /// segment's cache; a failed forward appends nothing.
    pub fn forward(
        &self,
        segments: &mut [MtpSegment<'_>],
        rope: &Qwen4Rope,
        phase: KernelPhase,
    ) -> Result<MtpRows> {
        let (h, width) = (self.config.hidden, self.config.stream_width());
        for segment in segments.iter() {
            validate_mtp_cache(&self.config, segment.cache)?;
            let n = segment.embeds.len() / h;
            if n == 0 || segment.embeds.len() != n * h || segment.streams.len() != n * width {
                return Err(Error::InvalidInput(format!(
                    "a Qwen4 MTP segment of {} streams and {} embedding values",
                    segment.streams.len(),
                    segment.embeds.len()
                )));
            }
            let end = segment.cache.context_len() + n;
            if end > segment.cache.capacity_tokens() || end > self.config.max_position_embeddings {
                return Err(Error::InvalidInput(format!(
                    "Qwen4 MTP rows up to {end} exceed the head's cache of {}",
                    segment.cache.capacity_tokens()
                )));
            }
        }
        let mut prepared = Vec::with_capacity(segments.len());
        for segment in segments.iter() {
            let n = segment.embeds.len() / h;
            match segment.cache.prepare_append(segment.cache.context_len(), n) {
                Ok(step) => prepared.push(step),
                Err(err) => {
                    for (segment, step) in segments.iter_mut().zip(prepared) {
                        let _ = segment.cache.abort_prepared(step);
                    }
                    return Err(err);
                }
            }
        }
        let result = self.forward_prepared(segments, &mut prepared, rope, phase);
        match result {
            Ok(rows) => {
                for (segment, step) in segments.iter_mut().zip(prepared) {
                    segment.cache.commit_prepared(step)?;
                }
                Ok(rows)
            }
            Err(err) => {
                for (segment, step) in segments.iter_mut().zip(prepared) {
                    let _ = segment.cache.abort_prepared(step);
                }
                Err(err)
            }
        }
    }

    fn forward_prepared(
        &self,
        segments: &[MtpSegment<'_>],
        prepared: &mut [PreparedPhysicalPagedStep],
        rope: &Qwen4Rope,
        phase: KernelPhase,
    ) -> Result<MtpRows> {
        let h = self.config.hidden;
        let mut x = Vec::new();
        let mut spans = Vec::with_capacity(segments.len());
        for segment in segments {
            let n = segment.embeds.len() / h;
            let start = x.len() / self.config.stream_width();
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::architectures::qwen4::rope::PositionPlan;
    use crate::models::architectures::qwen4::state::Qwen4SequenceState;
    use crate::models::architectures::qwen4::tests::{
        golden_dir, relative_max, test_caches, test_caches_with, tiny, Golden,
    };
    use crate::models::architectures::qwen4::trunk::Segment;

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

    /// The head over the golden prompt's streams, then one chained draft
    /// from its own streams, against the reference (`--mtp` golden).
    #[test]
    fn the_head_drafts_as_the_reference_and_chains() {
        let golden = Golden::load();
        let mtp_golden = Golden::load_file("golden_mtp.safetensors");
        let (config, trunk) = tiny();
        let checkpoint = Qwen4Checkpoint::open(&golden_dir(), &config).unwrap();
        let head =
            Qwen4MtpHead::load(&checkpoint, &config, &trunk.precision_report().forms).unwrap();
        let tokens = golden.tokens("text.input_ids");
        let n = tokens.len();
        let mut caches = test_caches(&config, 64, 1);
        let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
        let (hidden, streams) = trunk
            .forward_streams(
                &mut [Segment {
                    tokens: &tokens,
                    embeds: None,
                    state: &mut state,
                    cache: &mut caches[0],
                }],
                KernelPhase::Span,
                None,
            )
            .unwrap();
        let h = config.hidden;
        let logits = trunk
            .logits(&hidden[(n - 1) * h..], 1, KernelPhase::Step)
            .unwrap();
        let next = argmax(&logits);
        assert_eq!(next, mtp_golden.tokens("mtp.next_token")[0]);

        let positions = PositionPlan::text();
        let mut heads = test_caches_with(
            &mtp_kv_layers(&config),
            64,
            1,
            &Device::Cpu,
            candle_core::DType::F32,
        );
        let mut following = tokens[1..].to_vec();
        following.push(next);
        let embeds = trunk.embed_rows(&following).unwrap();
        let rows = head
            .forward(
                &mut [MtpSegment {
                    streams: &streams,
                    embeds: &embeds,
                    positions: &positions,
                    cache: &mut heads[0],
                }],
                trunk.rope(),
                KernelPhase::Span,
            )
            .unwrap();
        assert_eq!(heads[0].context_len(), n);
        let drafted = trunk.logits(&rows.hidden, n, KernelPhase::Span).unwrap();
        let error = relative_max(&drafted, &mtp_golden.f32("mtp.logits"));
        assert!(error < 1e-4, "MTP logits {error}");

        let chain = argmax(&drafted[(n - 1) * config.vocab..]);
        assert_eq!(chain, mtp_golden.tokens("mtp.chain_token")[0]);
        let width = config.stream_width();
        let rows = head
            .forward(
                &mut [MtpSegment {
                    streams: &rows.streams[(n - 1) * width..],
                    embeds: &trunk.embed_rows(&[chain]).unwrap(),
                    positions: &positions,
                    cache: &mut heads[0],
                }],
                trunk.rope(),
                KernelPhase::Step,
            )
            .unwrap();
        let chained = trunk.logits(&rows.hidden, 1, KernelPhase::Step).unwrap();
        let error = relative_max(&chained, &mtp_golden.f32("mtp.chain_logits"));
        assert!(error < 1e-4, "chained MTP logits {error}");
    }

    #[test]
    fn a_head_refuses_a_trunk_cache_and_leaves_its_own_untouched_on_error() {
        let (config, trunk) = tiny();
        let checkpoint = Qwen4Checkpoint::open(&golden_dir(), &config).unwrap();
        let head =
            Qwen4MtpHead::load(&checkpoint, &config, &trunk.precision_report().forms).unwrap();
        let positions = PositionPlan::text();
        let streams = vec![0.5f32; config.stream_width()];
        let embeds = trunk.embed_rows(&[3]).unwrap();
        let mut wrong = test_caches(&config, 16, 1);
        assert!(head
            .forward(
                &mut [MtpSegment {
                    streams: &streams,
                    embeds: &embeds,
                    positions: &positions,
                    cache: &mut wrong[0],
                }],
                trunk.rope(),
                KernelPhase::Step,
            )
            .is_err());
        let mut own = test_caches_with(
            &mtp_kv_layers(&config),
            16,
            1,
            &Device::Cpu,
            candle_core::DType::F32,
        );
        assert!(head
            .forward(
                &mut [MtpSegment {
                    streams: &streams[..config.hidden],
                    embeds: &embeds,
                    positions: &positions,
                    cache: &mut own[0],
                }],
                trunk.rope(),
                KernelPhase::Step,
            )
            .is_err());
        assert_eq!(own[0].context_len(), 0);
    }
}
