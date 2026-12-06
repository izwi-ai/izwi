//! Speculative decoding with the MTP head (opt-in: [`MTP_ENV`]).
//!
//! A load that serves the head writes its row for every token the trunk
//! runs, in the trunk's own append, once the token after it is known: the
//! next prompt token, the token sampled from the row's logits, or the next
//! journal token on a replay. Each write leaves the head's greedy proposal
//! for the token after the pending one ([`Draft`]).
//!
//! A sequence decoding alone then runs a round: the pending token and up to
//! two drafts (the second chained from the head's own streams, its row
//! attended past the cache's end and dropped) go through the trunk as one
//! recorded step; the sampler picks from each row's logits in turn, exactly
//! as single steps would, and the round keeps rows while its pick matches
//! the next draft. The trunk keeps the accepted rows and the state after
//! them; the head writes its rows for them in the same append, which gives
//! the next round's first draft.

use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor};
use serde_json::json;

use super::checkpoint::Qwen4Checkpoint;
use super::config::Qwen4Config;
use super::device::{DeviceMtpHead, DeviceMtpSegment, DeviceTrunk};
use super::linear::KernelPhase;
use super::mtp::{MtpSegment, Qwen4MtpHead};
use super::rope::PositionPlan;
use super::text::{Qwen4Text, TextPass};
use super::trunk::Segment;
use crate::error::{Error, Result};
use crate::models::shared::attention::physical::PhysicalPagedKvCache;

/// Drafted tokens per round: `off` (the default), `1` (or `on`) or `2`.
pub const MTP_ENV: &str = "IZWI_QWEN4_MTP";

/// The most tokens a round drafts: a chained draft's row is dropped after
/// it is read, so only one chained row can be attended.
pub const MAX_DRAFTS: usize = 2;

/// Drafted tokens per round [`MTP_ENV`] asks for (0 when off).
pub fn drafts_asked() -> usize {
    parse_drafts(crate::env::value(MTP_ENV).as_deref())
}

fn parse_drafts(value: Option<&str>) -> usize {
    let value = value.map(|v| v.trim().to_ascii_lowercase());
    match value.as_deref() {
        None | Some("" | "off" | "0" | "false" | "no") => 0,
        Some("on" | "1" | "true" | "yes") => 1,
        Some("2") => 2,
        Some(other) => {
            tracing::warn!("{MTP_ENV}={other} is not off, on, 1 or 2; MTP drafting stays off");
            0
        }
    }
}

/// The geometry a load of `model_dir` serves: the checkpoint's, serving the
/// MTP head when [`MTP_ENV`] asks for it and the checkpoint has one.
pub fn served_config(model_dir: &std::path::Path) -> Result<Qwen4Config> {
    config_drafting(model_dir, drafts_asked())
}

/// [`served_config`] for a load drafting `drafts` tokens a round (0 serves
/// without the head).
pub fn config_drafting(model_dir: &std::path::Path, drafts: usize) -> Result<Qwen4Config> {
    let config = Qwen4Config::load(model_dir)?;
    if drafts == 0 {
        return Ok(config);
    }
    if config.mtp_layers != 1 {
        tracing::warn!(
            "{MTP_ENV} asks for MTP drafting but the checkpoint has {} MTP layers; serving without it",
            config.mtp_layers
        );
        return Ok(config);
    }
    config.serving_mtp()
}

enum Head {
    Host(Qwen4MtpHead),
    Device(DeviceMtpHead),
}

/// The head's streams at one row: the `h` of a chained draft.
#[derive(Debug, Clone)]
enum HeadStreams {
    Host(Vec<f32>),
    Device(Tensor),
}

/// The head's greedy proposal for the token after a sequence's pending one.
#[derive(Debug, Clone)]
pub struct Draft {
    pub token: u32,
    streams: HeadStreams,
}

#[derive(Debug, Default)]
struct Counters {
    rounds: AtomicU64,
    drafted: AtomicU64,
    kept: AtomicU64,
    head_rows: AtomicU64,
}

pub struct Qwen4Drafter {
    head: Head,
    drafts: usize,
    counters: Counters,
}

impl std::fmt::Debug for Qwen4Drafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Drafter")
            .field("drafts", &self.drafts)
            .finish()
    }
}

/// `drafts` (one per picked segment, in order) at their segments' places.
fn placed(picks: &[Option<usize>], drafts: &mut impl Iterator<Item = Draft>) -> Vec<Option<Draft>> {
    picks
        .iter()
        .map(|pick| pick.and_then(|_| drafts.next()))
        .collect()
}

/// The best of the first `vocab` values of `row`, ties to the lower id.
fn greedy(row: &[f32], vocab: usize) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (id, &value) in row.iter().take(vocab).enumerate() {
        if value > best.1 {
            best = (id, value);
        }
    }
    best.0 as u32
}

impl Qwen4Drafter {
    /// Loads the head beside `text` (whose geometry serves it), drafting
    /// `drafts` tokens a round.
    pub fn load(checkpoint: &Qwen4Checkpoint, text: &Qwen4Text, drafts: usize) -> Result<Self> {
        if !(1..=MAX_DRAFTS).contains(&drafts) {
            return Err(Error::InvalidInput(format!(
                "Qwen4 MTP drafts 1 or {MAX_DRAFTS} tokens a round, not {drafts}"
            )));
        }
        let head = match text {
            Qwen4Text::Host(trunk) => Head::Host(Qwen4MtpHead::load(
                checkpoint,
                trunk.config(),
                &trunk.precision_report().forms,
            )?),
            Qwen4Text::Device(trunk) => Head::Device(DeviceMtpHead::load(checkpoint, trunk)?),
        };
        Ok(Self {
            head,
            drafts,
            counters: Counters::default(),
        })
    }

    /// Tokens a round drafts.
    pub fn drafts(&self) -> usize {
        self.drafts
    }

    /// `(host, device)` bytes of the head's weights.
    pub fn weight_bytes(&self) -> (usize, usize) {
        match &self.head {
            Head::Host(head) => (head.resident_bytes(), 0),
            Head::Device(head) => (0, head.bytes()),
        }
    }

    pub fn diagnostics(&self) -> serde_json::Value {
        let load = |c: &AtomicU64| c.load(Ordering::Relaxed);
        let (rounds, drafted, kept) = (
            load(&self.counters.rounds),
            load(&self.counters.drafted),
            load(&self.counters.kept),
        );
        json!({
            "drafts_per_round": self.drafts,
            "weight_bytes": self.weight_bytes().0 + self.weight_bytes().1,
            "rounds": rounds,
            "drafted": drafted,
            "kept": kept,
            "kept_per_round": if rounds == 0 { 0.0 } else { kept as f64 / rounds as f64 },
            "head_rows": load(&self.counters.head_rows),
        })
    }

    /// Counts a round that verified `drafted` drafts and kept `kept`.
    pub fn record_round(&self, drafted: usize, kept: usize) {
        self.counters.rounds.fetch_add(1, Ordering::Relaxed);
        self.counters
            .drafted
            .fetch_add(drafted as u64, Ordering::Relaxed);
        self.counters.kept.fetch_add(kept as u64, Ordering::Relaxed);
    }

    /// Writes the head's rows for every segment of `pass` into its open
    /// appends. `embeds[i]` holds the input embedding of the token after
    /// each of segment `i`'s rows (`[rows, hidden]`); returns each
    /// segment's draft from its row `picks[i]` (none where it is `None`),
    /// greedy over the first `vocab` ids.
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &self,
        text: &Qwen4Text,
        segments: &[Segment<'_>],
        pass: &mut TextPass,
        embeds: &[Vec<f32>],
        picks: &[Option<usize>],
        vocab: usize,
        phase: KernelPhase,
    ) -> Result<Vec<Option<Draft>>> {
        if embeds.len() != segments.len() || picks.len() != segments.len() {
            return Err(Error::InvalidInput(
                "a Qwen4 MTP write needs one embedding block and one pick per segment".into(),
            ));
        }
        let starts = segments
            .iter()
            .scan(0usize, |at, s| {
                let start = *at;
                *at += s.tokens.len();
                Some(start)
            })
            .collect::<Vec<_>>();
        let rows = starts
            .iter()
            .zip(picks)
            .filter_map(|(start, pick)| pick.map(|pick| start + pick))
            .collect::<Vec<_>>();
        let total = segments.iter().map(|s| s.tokens.len()).sum::<usize>();
        self.counters
            .head_rows
            .fetch_add(total as u64, Ordering::Relaxed);
        match (&self.head, text, pass) {
            (Head::Host(head), Qwen4Text::Host(trunk), TextPass::Host(open)) => {
                let width = trunk.config().stream_width();
                let h = trunk.config().hidden;
                let streams = std::mem::take(&mut open.streams);
                let parts = segments
                    .iter()
                    .zip(&starts)
                    .zip(embeds)
                    .map(|((segment, start), embeds)| MtpSegment {
                        streams: &streams[start * width..(start + segment.tokens.len()) * width],
                        embeds,
                        positions: &segment.state.positions,
                        cache: &*segment.cache,
                    })
                    .collect::<Vec<_>>();
                let out = head.forward(&parts, open.prepared_mut(), trunk.rope(), phase)?;
                if rows.is_empty() {
                    return Ok(vec![None; picks.len()]);
                }
                let picked = rows
                    .iter()
                    .flat_map(|row| out.hidden[row * h..(row + 1) * h].iter().copied())
                    .collect::<Vec<_>>();
                let logits = trunk.logits(&picked, rows.len(), KernelPhase::Step)?;
                let width_v = logits.len() / rows.len();
                let mut drafts = rows.iter().enumerate().map(|(i, row)| Draft {
                    token: greedy(&logits[i * width_v..(i + 1) * width_v], vocab),
                    streams: HeadStreams::Host(
                        out.streams[row * width..(row + 1) * width].to_vec(),
                    ),
                });
                Ok(placed(picks, &mut drafts))
            }
            (Head::Device(head), Qwen4Text::Device(trunk), TextPass::Device(open)) => {
                let streams = open.streams.clone();
                let flat = embeds.concat();
                let parts = segments
                    .iter()
                    .map(|segment| DeviceMtpSegment {
                        rows: segment.tokens.len(),
                        positions: &segment.state.positions,
                        cache: &*segment.cache,
                    })
                    .collect::<Vec<_>>();
                let out = head.forward(
                    &streams,
                    &flat,
                    &parts,
                    open.prepared_mut(),
                    trunk.rope(),
                    phase,
                )?;
                if rows.is_empty() {
                    return Ok(vec![None; picks.len()]);
                }
                let hidden = DeviceTrunk::pick_rows(&out.hidden, &rows)?;
                let logits = trunk
                    .logits(&hidden, KernelPhase::Step)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .to_vec2::<f32>()?;
                let drafts = rows
                    .iter()
                    .zip(logits)
                    .map(|(row, logits)| {
                        Ok(Draft {
                            token: greedy(&logits, vocab),
                            streams: HeadStreams::Device(out.streams.narrow(0, *row, 1)?),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(placed(picks, &mut drafts.into_iter()))
            }
            _ => Err(Error::InferenceError(
                "the Qwen4 MTP head and the pass belong to different trunks".into(),
            )),
        }
    }

    /// The `count` tokens a round verifies after a sequence's pending one:
    /// `first`'s token, then (for two) the draft chained from its streams,
    /// whose row is attended past `cache`'s end and dropped.
    pub fn chain(
        &self,
        text: &Qwen4Text,
        first: &Draft,
        count: usize,
        positions: &PositionPlan,
        cache: &mut PhysicalPagedKvCache,
        vocab: usize,
    ) -> Result<Vec<u32>> {
        if count == 0 || count > MAX_DRAFTS {
            return Err(Error::InvalidInput(format!(
                "a Qwen4 MTP round drafts 1 to {MAX_DRAFTS} tokens, not {count}"
            )));
        }
        let mut tokens = vec![first.token];
        if count == 1 {
            return Ok(tokens);
        }
        let embeds = text.embed_rows(&[first.token])?;
        let next = match (&self.head, text, &first.streams) {
            (Head::Host(head), Qwen4Text::Host(trunk), HeadStreams::Host(streams)) => {
                let rows = head.draft_step(streams, &embeds, positions, cache, trunk.rope())?;
                greedy(&trunk.logits(&rows.hidden, 1, KernelPhase::Step)?, vocab)
            }
            (Head::Device(head), Qwen4Text::Device(trunk), HeadStreams::Device(streams)) => {
                let rows = head.draft_step(streams, &embeds, positions, cache, trunk.rope())?;
                let logits = trunk
                    .logits(&rows.hidden, KernelPhase::Step)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_device(&Device::Cpu)?
                    .to_vec1::<f32>()?;
                greedy(&logits, vocab)
            }
            _ => {
                return Err(Error::InferenceError(
                    "a Qwen4 draft belongs to the other trunk".into(),
                ))
            }
        };
        tokens.push(next);
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_off_on_and_depths() {
        assert_eq!(parse_drafts(None), 0);
        assert_eq!(parse_drafts(Some("off")), 0);
        assert_eq!(parse_drafts(Some(" ON ")), 1);
        assert_eq!(parse_drafts(Some("1")), 1);
        assert_eq!(parse_drafts(Some("2")), 2);
        assert_eq!(parse_drafts(Some("3")), 0);
        assert_eq!(greedy(&[0.5, 2.0, 2.0, 9.0], 3), 1);
    }
}
