//! QSA: gated softmax attention over the tokens a learned indexer selects.
//!
//! ```text
//! [q_h | gate_h] = q_proj(x) per head;  q, k = (1 + w)-RMSNorm per head; RoPE
//! iq   = (1 + w)-RMSNorm(index_q(x)) per index head; RoPE          # 4 heads x 128
//! bk_b = RoPE_{pos(4b)}((1 + w)-RMSNorm(mean(index_k(x_4b..x_4b+3))))  # one key per complete block
//! s_b  = sum_h relu(iq_h . bk_b) / sqrt(128)       for blocks b < (i + 1) / 4
//! attend(i) = tokens of the top-512 blocks  ++  tokens 4 * ((i + 1) / 4) ..= i
//! out  = o_proj(softmax(q kᵀ / sqrt(head_dim)) v * sigmoid(gate))
//! ```
//!
//! While a query has at most 512 complete blocks behind it (2,051 tokens),
//! every causal token is selected and the layer is dense causal attention;
//! the paged kernels run it. Past that, the scores pick the blocks (ties to
//! the lower block) and attention runs over the gathered context.
//!
//! **Index-key lane.** Each QSA layer owns a second paged layer, one 128-value
//! row per token stored as 64 key + 64 value lanes: the raw index key of
//! tokens inside a block, and at a block's last token the finished block key
//! (that token's raw key is consumed computing it). The lane is written in
//! the same prepared append as the KV, so commit, rollback, truncation and
//! prefix sharing keep KV and index keys in step with nothing else to track.

use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;

use super::checkpoint::Qwen4Checkpoint;
use super::config::{QsaGeometry, Qwen4Config};
use super::linear::{KernelPhase, Qwen4Linear, WeightForm};
use super::math::{rms_norm_heads, sigmoid, zero_centred};
use super::rope::{PositionPlan, Qwen4Rope};
use crate::error::{Error, Result};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

/// Where a QSA layer's two paged layers sit in the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaSlots {
    pub kv: usize,
    pub lane: usize,
}

/// Blocks a query at token `i` may select: the complete blocks behind it.
pub fn candidate_blocks(i: usize, block: usize) -> usize {
    (i + 1) / block
}

/// The tokens query `i` attends, ascending: the top `selected` blocks by
/// `scores` (`scores[b]` for every candidate block, ties to the lower block)
/// expanded to their tokens, then its unfinished block up to itself.
pub fn select_tokens(i: usize, block: usize, selected: usize, scores: &[f32]) -> Vec<usize> {
    let candidates = candidate_blocks(i, block);
    debug_assert!(scores.len() >= candidates);
    let mut blocks = (0..candidates).collect::<Vec<_>>();
    if candidates > selected {
        // A total order (score descending, then block ascending), so the
        // partial selection picks the same blocks as a stable sort would.
        let order = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
        blocks.select_nth_unstable_by(selected - 1, order);
        blocks.truncate(selected);
        blocks.sort_unstable();
    }
    let mut tokens = Vec::with_capacity(blocks.len() * block + block);
    for b in blocks {
        tokens.extend(b * block..(b + 1) * block);
    }
    tokens.extend(candidates * block..=i);
    tokens
}

pub struct QsaLayer {
    q_proj: Qwen4Linear,
    k_proj: Qwen4Linear,
    v_proj: Qwen4Linear,
    o_proj: Qwen4Linear,
    index_qk: Qwen4Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index_q_norm: Vec<f32>,
    index_k_norm: Vec<f32>,
    geo: QsaGeometry,
    slots: QsaSlots,
    eps: f32,
}

impl QsaLayer {
    /// Loads the attention under `prefix` (`...layers.{l}` or an MTP layer).
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        prefix: &str,
        slots: QsaSlots,
        input: WeightForm,
        output: WeightForm,
    ) -> Result<Self> {
        let q = config.qsa;
        let h = config.hidden;
        let a = format!("{prefix}.self_attn");
        let linear =
            |name: &str, rows: usize, cols: usize, form: WeightForm| -> Result<Qwen4Linear> {
                Qwen4Linear::from_values(
                    checkpoint.host_f32(&format!("{a}.{name}.weight"), &[rows, cols])?,
                    rows,
                    cols,
                    form,
                )
            };
        let gain = |name: &str, width: usize| -> Result<Vec<f32>> {
            Ok(zero_centred(
                checkpoint.host_f32(&format!("{a}.{name}.weight"), &[width])?,
            ))
        };
        Ok(Self {
            q_proj: linear("q_proj", config.q_proj_rows(), h, input)?,
            k_proj: linear("k_proj", q.kv_heads * q.head_dim, h, input)?,
            v_proj: linear("v_proj", q.kv_heads * q.head_dim, h, input)?,
            o_proj: linear("o_proj", h, q.heads * q.head_dim, output)?,
            index_qk: linear(
                "indexer.index_qk_proj",
                (q.index_heads + 1) * q.index_head_dim,
                h,
                input,
            )?,
            q_norm: gain("q_norm", q.head_dim)?,
            k_norm: gain("k_norm", q.head_dim)?,
            index_q_norm: gain("indexer.q_layernorm", q.index_head_dim)?,
            index_k_norm: gain("indexer.k_layernorm", q.index_head_dim)?,
            geo: q,
            slots,
            eps: config.rms_eps as f32,
        })
    }

    pub fn slots(&self) -> QsaSlots {
        self.slots
    }

    pub fn resident_bytes(&self) -> usize {
        [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.index_qk,
        ]
        .iter()
        .map(|l| l.resident_bytes())
        .sum::<usize>()
            + (self.q_norm.len()
                + self.k_norm.len()
                + self.index_q_norm.len()
                + self.index_k_norm.len())
                * 4
    }

    /// The finished key of the block whose raw index keys are `raw`
    /// (`block` rows of `index_head_dim`), its first token at `first`.
    fn block_key(&self, raw: &[f32], first: super::rope::Position3, rope: &Qwen4Rope) -> Vec<f32> {
        let d = self.geo.index_head_dim;
        let mut mean = vec![0f32; d];
        for row in raw.chunks_exact(d) {
            for (m, v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        let inverse = 1.0 / self.geo.block as f32;
        mean.iter_mut().for_each(|v| *v *= inverse);
        let mut key = rms_norm_heads(&mean, &self.index_k_norm, self.eps);
        let (cos, sin) = rope.cos_sin(first);
        rope.apply(&mut key, d, &cos, &sin);
        key
    }

    /// The mixer output `[n, hidden]` of one sequence's rows `h`, tokens
    /// `start..start + n`; their keys, values and lane rows go through `prepared`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        h: &[f32],
        n: usize,
        start: usize,
        positions: &PositionPlan,
        rope: &Qwen4Rope,
        cache: &PhysicalPagedKvCache,
        prepared: &mut PreparedPhysicalPagedStep,
        device: &Device,
        phase: KernelPhase,
    ) -> Result<Vec<f32>> {
        let g = &self.geo;
        let (heads, kv_heads, hd) = (g.heads, g.kv_heads, g.head_dim);
        let (ih, d) = (g.index_heads, g.index_head_dim);
        let packed = self.q_proj.forward(h, n, phase)?;
        let mut queries = Vec::with_capacity(n * heads * hd);
        let mut gate = Vec::with_capacity(n * heads * hd);
        for head in packed.chunks_exact(2 * hd) {
            queries.extend_from_slice(&head[..hd]);
            gate.extend_from_slice(&head[hd..]);
        }
        let mut queries = rms_norm_heads(&queries, &self.q_norm, self.eps);
        let mut keys = rms_norm_heads(&self.k_proj.forward(h, n, phase)?, &self.k_norm, self.eps);
        let values = self.v_proj.forward(h, n, phase)?;
        let index = self.index_qk.forward(h, n, phase)?;
        let mut index_q = Vec::with_capacity(n * ih * d);
        let mut raw_keys = Vec::with_capacity(n * d);
        for row in index.chunks_exact((ih + 1) * d) {
            index_q.extend_from_slice(&row[..ih * d]);
            raw_keys.extend_from_slice(&row[ih * d..]);
        }
        let mut index_q = rms_norm_heads(&index_q, &self.index_q_norm, self.eps);
        for t in 0..n {
            let (cos, sin) = rope.cos_sin(positions.at(start + t));
            rope.apply(
                &mut queries[t * heads * hd..(t + 1) * heads * hd],
                hd,
                &cos,
                &sin,
            );
            rope.apply(
                &mut keys[t * kv_heads * hd..(t + 1) * kv_heads * hd],
                hd,
                &cos,
                &sin,
            );
            rope.apply(&mut index_q[t * ih * d..(t + 1) * ih * d], d, &cos, &sin);
        }

        // Lane rows: raw keys, and finished block keys at block ends.
        let block = g.block;
        let first_block_token = start / block * block;
        let mut raw_history = if first_block_token < start {
            let (k, v) = cache.gather_committed(self.slots.lane, first_block_token)?;
            lane_rows(&k, &v)?
        } else {
            Vec::new()
        };
        let mut lane = Vec::with_capacity(n * d);
        for t in 0..n {
            let token = start + t;
            let raw = &raw_keys[t * d..(t + 1) * d];
            raw_history.extend_from_slice(raw);
            if (token + 1).is_multiple_of(block) {
                debug_assert_eq!(raw_history.len(), block * d);
                lane.extend(self.block_key(&raw_history, positions.at(token + 1 - block), rope));
                raw_history.clear();
            } else {
                lane.extend_from_slice(raw);
            }
        }
        let dtype = cache.arena().config().dtype;
        let half = d / 2;
        let (lane_k, lane_v) = split_lane(&lane, n, half, dtype, device)?;
        let end = start + n;
        let dense = end <= g.dense_context();
        let block_keys = if dense {
            cache.write_span(self.slots.lane, prepared, &lane_k, &lane_v)?;
            Vec::new()
        } else {
            let (k, v, oldest) =
                cache.write_and_gather(self.slots.lane, prepared, &lane_k, &lane_v, None)?;
            if oldest != 0 {
                return Err(Error::InferenceError(
                    "a QSA lane gather must start at token 0".into(),
                ));
            }
            let rows = lane_rows(&k, &v)?;
            (0..end / block)
                .flat_map(|b| rows[((b + 1) * block - 1) * d..(b + 1) * block * d].to_vec())
                .collect::<Vec<_>>()
        };

        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        let tensor = |values: Vec<f32>, heads: usize| -> Result<Tensor> {
            Ok(Tensor::from_vec(values, (n, heads, hd), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(device)?)
        };
        let mut attended = if dense {
            cache
                .write_and_attend(
                    self.slots.kv,
                    prepared,
                    &tensor(queries, heads)?,
                    &tensor(keys, kv_heads)?,
                    &tensor(values, kv_heads)?,
                    scale,
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?
        } else {
            let (k, v, oldest) = cache.write_and_gather(
                self.slots.kv,
                prepared,
                &tensor(keys, kv_heads)?,
                &tensor(values, kv_heads)?,
                None,
            )?;
            if oldest != 0 {
                return Err(Error::InferenceError(
                    "a QSA gather must start at token 0".into(),
                ));
            }
            let k = host(&k)?;
            let v = host(&v)?;
            let selected = g.selected_blocks();
            let index_scale = 1.0 / (d as f32).sqrt();
            let mut out = vec![0f32; n * heads * hd];
            out.par_chunks_mut(heads * hd)
                .enumerate()
                .for_each(|(t, out)| {
                    let i = start + t;
                    let candidates = candidate_blocks(i, block);
                    let tokens = if candidates <= selected {
                        (0..=i).collect::<Vec<_>>()
                    } else {
                        let q = &index_q[t * ih * d..(t + 1) * ih * d];
                        let scores = (0..candidates)
                            .map(|b| {
                                let key = &block_keys[b * d..(b + 1) * d];
                                q.chunks_exact(d)
                                    .map(|qh| {
                                        qh.iter().zip(key).map(|(a, b)| a * b).sum::<f32>().max(0.0)
                                    })
                                    .sum::<f32>()
                                    * index_scale
                            })
                            .collect::<Vec<_>>();
                        select_tokens(i, block, selected, &scores)
                    };
                    attend_rows(
                        &queries[t * heads * hd..(t + 1) * heads * hd],
                        &k,
                        &v,
                        &tokens,
                        heads,
                        kv_heads,
                        hd,
                        scale,
                        out,
                    );
                });
            out
        };
        if attended.len() != gate.len() {
            return Err(Error::InferenceError(format!(
                "attention returned {} values for {} gates",
                attended.len(),
                gate.len()
            )));
        }
        for (o, g) in attended.iter_mut().zip(&gate) {
            *o *= sigmoid(*g);
        }
        self.o_proj.forward(&attended, n, phase)
    }
}

/// Softmax attention of one query row (`[heads, hd]`) over `tokens` of the
/// gathered `k`, `v` (`[ctx, kv_heads, hd]` F32).
#[allow(clippy::too_many_arguments)]
fn attend_rows(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: &[usize],
    heads: usize,
    kv_heads: usize,
    hd: usize,
    scale: f32,
    out: &mut [f32],
) {
    let group = heads / kv_heads;
    let mut logits = vec![0f32; tokens.len()];
    for head in 0..heads {
        let kvh = head / group;
        let qh = &q[head * hd..(head + 1) * hd];
        for (logit, &token) in logits.iter_mut().zip(tokens) {
            let key = &k[(token * kv_heads + kvh) * hd..][..hd];
            *logit = qh.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0f32;
        for logit in logits.iter_mut() {
            *logit = (*logit - max).exp();
            total += *logit;
        }
        let o = &mut out[head * hd..(head + 1) * hd];
        o.fill(0.0);
        for (p, &token) in logits.iter().zip(tokens) {
            let value = &v[(token * kv_heads + kvh) * hd..][..hd];
            let weight = p / total;
            for (o, v) in o.iter_mut().zip(value) {
                *o += weight * v;
            }
        }
    }
}

fn host(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?
        .flatten_all()?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?)
}

/// Lane rows `[tokens, 2 * half]` from the gathered key and value lanes.
fn lane_rows(k: &Tensor, v: &Tensor) -> Result<Vec<f32>> {
    let (tokens, _, half) = k.dims3()?;
    let (k, v) = (host(k)?, host(v)?);
    let mut rows = Vec::with_capacity(tokens * 2 * half);
    for t in 0..tokens {
        rows.extend_from_slice(&k[t * half..(t + 1) * half]);
        rows.extend_from_slice(&v[t * half..(t + 1) * half]);
    }
    Ok(rows)
}

/// The lane rows `[n, 2 * half]` as `[n, 1, half]` key and value tensors.
fn split_lane(
    lane: &[f32],
    n: usize,
    half: usize,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let mut k = Vec::with_capacity(n * half);
    let mut v = Vec::with_capacity(n * half);
    for row in lane.chunks_exact(2 * half) {
        k.extend_from_slice(&row[..half]);
        v.extend_from_slice(&row[half..]);
    }
    let tensor = |values: Vec<f32>| -> Result<Tensor> {
        Ok(Tensor::from_vec(values, (n, 1, half), &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(device)?)
    };
    Ok((tensor(k)?, tensor(v)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_takes_every_causal_token_up_to_the_budget() {
        // Block 4, two blocks selected: dense through token 10 (11 tokens).
        for i in 0..11 {
            assert_eq!(
                select_tokens(i, 4, 2, &[0.0; 3]),
                (0..=i).collect::<Vec<_>>(),
                "{i}"
            );
        }
        // Token 11 has three complete blocks behind it (0..12 includes itself).
        let tokens = select_tokens(11, 4, 2, &[0.5, 0.1, 0.9]);
        assert_eq!(tokens, vec![0, 1, 2, 3, 8, 9, 10, 11]);
        // Token 13: blocks 0..3 complete, tail 12, 13.
        let tokens = select_tokens(13, 4, 2, &[0.2, 0.7, 0.7]);
        assert_eq!(tokens, vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
        // Ties go to the lower block.
        let tokens = select_tokens(15, 4, 2, &[0.3, 0.3, 0.3, 0.3]);
        assert_eq!(tokens, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
