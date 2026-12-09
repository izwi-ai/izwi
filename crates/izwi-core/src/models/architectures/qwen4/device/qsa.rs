//! QSA attention on the device (the host layer's maths: `qsa.rs`).
//!
//! The q (with its gate), k, v and indexer projections run as one stacked
//! projection over every row of the forward, and two launches of the shared
//! q/k norm + RoPE kernel read the attention heads and the index heads out
//! of it. The index-key lane rows are built on the device: raw keys, and at
//! a block's last token the block key (the normed, rotated mean of its four
//! raw keys, the earlier ones read back from the lane).
//!
//! Up to the dense context the paged kernels attend every causal token.
//! Past it, the block scores are computed on the device and read back, the
//! host picks each query's blocks exactly as the host layer does (top 512,
//! ties to the lower block), and attention runs on the device over the
//! gathered rows of those tokens.

use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor, D};

use super::super::checkpoint::Qwen4Checkpoint;
use super::super::config::{QsaGeometry, Qwen4Config};
use super::super::linear::KernelPhase;
use super::super::qsa::{candidate_blocks, select_tokens, QsaSlots};
use super::super::rope::{PositionPlan, Qwen4Rope};
use super::linear::DeviceLinear;
use crate::error::{Error, Result};
use crate::kernels::qk_norm_rope::{qk_norm_rope, QkNormRopeSpec, RopeLayout};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

/// Query rows of one sparse attention launch.
const SPARSE_ROWS: usize = 16;

/// The rotation of every row of a forward: `cos`, `sin` `[rows, rotary / 2]`
/// F32 and each row's index into them (`[rows]` U32).
pub struct RopeRows {
    pub cos: Tensor,
    pub sin: Tensor,
    pub positions: Tensor,
}

impl RopeRows {
    /// The tables of `positions` (one per row, in row order).
    pub fn new(
        rope: &Qwen4Rope,
        positions: impl Iterator<Item = super::super::rope::Position3>,
        device: &Device,
    ) -> Result<Self> {
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        let mut rows = 0u32;
        for position in positions {
            let (c, s) = rope.cos_sin(position);
            cos.extend(c);
            sin.extend(s);
            rows += 1;
        }
        let half = rope.rotary_dim() / 2;
        let n = rows as usize;
        Ok(Self {
            cos: Tensor::from_vec(cos, (n, half), device)?,
            sin: Tensor::from_vec(sin, (n, half), device)?,
            positions: Tensor::arange(0u32, rows, device)?,
        })
    }
}

/// One sequence's part of a QSA forward.
pub struct QsaSegment<'a> {
    pub rows: std::ops::Range<usize>,
    /// The first token's position in the sequence.
    pub start: usize,
    pub plan: &'a PositionPlan,
    pub cache: &'a PhysicalPagedKvCache,
    pub prepared: &'a mut PreparedPhysicalPagedStep,
}

pub struct DeviceQsa {
    /// `[heads * 2 * head_dim + 2 * kv_heads * head_dim + (index_heads + 1) * index_dim, hidden]`.
    proj: DeviceLinear,
    o_proj: DeviceLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    index_q_norm: Tensor,
    index_k_norm: Tensor,
    geo: QsaGeometry,
    slots: QsaSlots,
    rotary: usize,
    eps: f32,
    dtype: DType,
    /// Whether a decode step's rows attend in one launch a layer.
    batched: bool,
    batched_steps: AtomicU64,
}

/// Any false value keeps a CUDA decode step's dense QSA attention on one
/// launch a sequence.
pub const BATCHED_QSA_ENV: &str = "IZWI_QWEN4_BATCHED_QSA";

impl DeviceQsa {
    /// Decode steps whose rows attended in one launch.
    pub fn batched_steps(&self) -> u64 {
        self.batched_steps.load(Ordering::Relaxed)
    }

    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        prefix: &str,
        slots: QsaSlots,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let g = config.qsa;
        let h = config.hidden;
        let a = format!("{prefix}.self_attn");
        let name = |n: &str| format!("{a}.{n}.weight");
        let gain = |n: &str, width: usize| -> Result<Tensor> {
            let values = checkpoint
                .host_f32(&name(n), &[width])?
                .into_iter()
                .map(|w| 1.0 + w)
                .collect::<Vec<_>>();
            Ok(Tensor::from_vec(values, width, device)?)
        };
        Ok(Self {
            proj: DeviceLinear::stacked(
                checkpoint,
                &[
                    (&name("q_proj"), config.q_proj_rows()),
                    (&name("k_proj"), g.kv_heads * g.head_dim),
                    (&name("v_proj"), g.kv_heads * g.head_dim),
                    (
                        &name("indexer.index_qk_proj"),
                        (g.index_heads + 1) * g.index_head_dim,
                    ),
                ],
                h,
                device,
                dtype,
            )?,
            o_proj: DeviceLinear::stacked(
                checkpoint,
                &[(&name("o_proj"), h)],
                g.heads * g.head_dim,
                device,
                dtype,
            )?,
            q_norm: gain("q_norm", g.head_dim)?,
            k_norm: gain("k_norm", g.head_dim)?,
            index_q_norm: gain("indexer.q_layernorm", g.index_head_dim)?,
            index_k_norm: gain("indexer.k_layernorm", g.index_head_dim)?,
            geo: g,
            slots,
            rotary: config.rotary_dim,
            eps: config.rms_eps as f32,
            dtype,
            batched: crate::env::flag_or(BATCHED_QSA_ENV, device.is_cuda()),
            batched_steps: AtomicU64::new(0),
        })
    }

    pub fn bytes(&self) -> usize {
        let norms = [
            &self.q_norm,
            &self.k_norm,
            &self.index_q_norm,
            &self.index_k_norm,
        ];
        self.proj.bytes()
            + self.o_proj.bytes()
            + norms.iter().map(|t| t.elem_count() * 4).sum::<usize>()
    }

    /// The norm + RoPE launch over `heads` query heads at `offsets` (query
    /// head 0, the query stride, key head 0, value head 0).
    fn spec(
        &self,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        offsets: [usize; 4],
    ) -> QkNormRopeSpec {
        QkNormRopeSpec {
            heads,
            kv_heads,
            head_dim,
            rotary_dims: self.rotary,
            layout: RopeLayout::HalfSplit,
            q_offset: offsets[0],
            q_stride: offsets[1],
            k_offset: offsets[2],
            v_offset: offsets[3],
            eps: self.eps,
        }
    }

    /// The mixer output `[rows, hidden]` of `input` `[rows, hidden]`.
    pub fn forward(
        &self,
        input: &Tensor,
        segments: &mut [QsaSegment<'_>],
        rope_rows: &RopeRows,
        rope: &Qwen4Rope,
        phase: KernelPhase,
    ) -> Result<Tensor> {
        let g = &self.geo;
        let (heads, kvh, hd) = (g.heads, g.kv_heads, g.head_dim);
        let (ih, d) = (g.index_heads, g.index_head_dim);
        let rows = input.dim(0)?;
        let packed = self.proj.forward(input, phase, self.dtype)?;
        let (qw, kvw) = (heads * 2 * hd, kvh * hd);
        let index_at = qw + 2 * kvw;
        let (q, k, v) = qk_norm_rope(
            &packed,
            &self.q_norm,
            &self.k_norm,
            &rope_rows.cos,
            &rope_rows.sin,
            &rope_rows.positions,
            self.spec(heads, kvh, hd, [0, 2 * hd, qw, qw + kvw]),
        )?;
        // The index queries; the raw keys pass through as the "values".
        let raw_at = index_at + ih * d;
        let (index_q, _, raw) = qk_norm_rope(
            &packed,
            &self.index_q_norm,
            &self.index_k_norm,
            &rope_rows.cos,
            &rope_rows.sin,
            &rope_rows.positions,
            self.spec(ih, 1, d, [index_at, d, raw_at, raw_at]),
        )?;
        let gate = packed
            .narrow(1, 0, qw)?
            .reshape((rows, heads, 2 * hd))?
            .narrow(2, hd, hd)?;
        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        // Everything row-wise runs once over the pass's rows; a sequence
        // then takes its rows as views, so a decode step of many sequences
        // launches per sequence only its cache writes and its attention.
        // The output gate, applied to all the pass's rows at once.
        let gate = gate.contiguous()?;
        let gated = |attended: &Tensor| -> Result<Tensor> {
            Ok(
                crate::kernels::cuda::sigmoid_gate::gate(attended, &gate, self.dtype)?
                    .reshape((rows, heads * hd))?,
            )
        };
        let raw = raw.reshape((rows, d))?;
        let half = d / 2;
        let halves = |lane: &Tensor, dtype: DType| -> Result<(Tensor, Tensor)> {
            let n = lane.dim(0)?;
            let half_of = |from: usize| -> Result<Tensor> {
                Ok(lane
                    .narrow(1, from, half)?
                    .reshape((n, 1, half))?
                    .to_dtype(dtype)?
                    .contiguous()?)
            };
            Ok((half_of(0)?, half_of(half)?))
        };
        // The caches of one pass share an arena; one that stores another
        // dtype converts its own rows.
        let shared = segments
            .first()
            .map_or(self.dtype, |segment| segment.cache.arena().config().dtype);
        let stored = |t: &Tensor| -> Result<Tensor> { Ok(t.to_dtype(shared)?.contiguous()?) };
        let (q_all, k_all, v_all) = (stored(&q)?, stored(&k)?, stored(&v)?);
        let (lane_k_all, lane_v_all) = halves(&raw, shared)?;
        // A decode step of dense rows: each sequence writes its lane row,
        // then every row attends over its own pages in one batch-invariant
        // launch (the kernel a row alone goes through as well).
        let step_rows = self.batched
            && phase == KernelPhase::Step
            && segments.iter().enumerate().all(|(row, segment)| {
                segment.rows == (row..row + 1)
                    && segment.start < g.dense_context()
                    && segment.cache.arena().config().dtype == shared
            });
        if step_rows {
            for (row, segment) in segments.iter_mut().enumerate() {
                let crosses = (segment.start + 1).is_multiple_of(g.block);
                let (lane_k, lane_v) = if crosses {
                    let lane = self.lane_rows(&raw.narrow(0, row, 1)?, segment, rope)?;
                    halves(&lane, shared)?
                } else {
                    (lane_k_all.narrow(0, row, 1)?, lane_v_all.narrow(0, row, 1)?)
                };
                segment
                    .cache
                    .write_span(self.slots.lane, segment.prepared, &lane_k, &lane_v)?;
            }
            let mut step = segments
                .iter_mut()
                .map(|segment| (segment.cache, &mut *segment.prepared))
                .collect::<Vec<_>>();
            let attended = PhysicalPagedKvCache::write_and_attend_rows(
                &mut step,
                self.slots.kv,
                &q_all,
                &k_all,
                &v_all,
                scale,
            )?;
            self.batched_steps.fetch_add(1, Ordering::Relaxed);
            return self.o_proj.forward(&gated(&attended)?, phase, self.dtype);
        }
        let mut outputs = Vec::with_capacity(segments.len());
        for segment in segments.iter_mut() {
            let n = segment.rows.len();
            let at = segment.rows.start;
            let dtype = segment.cache.arena().config().dtype;
            // A block's last token stores the block key in place of its raw
            // key: only then are the sequence's lane rows built apart.
            let crosses = (segment.start + n) / g.block > segment.start / g.block;
            let (lane_k, lane_v) = if crosses || dtype != shared {
                let lane = self.lane_rows(&raw.narrow(0, at, n)?, segment, rope)?;
                halves(&lane, dtype)?
            } else {
                (lane_k_all.narrow(0, at, n)?, lane_v_all.narrow(0, at, n)?)
            };
            let rows_of = |t: &Tensor| -> Result<Tensor> {
                Ok(t.narrow(0, at, n)?.to_dtype(dtype)?.contiguous()?)
            };
            let (qs, ks, vs) = (rows_of(&q_all)?, rows_of(&k_all)?, rows_of(&v_all)?);
            let end = segment.start + n;
            let attended = if end <= g.dense_context() {
                segment
                    .cache
                    .write_span(self.slots.lane, segment.prepared, &lane_k, &lane_v)?;
                segment.cache.write_and_attend(
                    self.slots.kv,
                    segment.prepared,
                    &qs,
                    &ks,
                    &vs,
                    scale,
                )?
            } else {
                let iq = index_q.narrow(0, at, n)?;
                self.sparse(segment, &qs, &ks, &vs, &iq, &lane_k, &lane_v, scale)?
            };
            outputs.push(attended.to_dtype(DType::F32)?);
        }
        let attended = if outputs.len() == 1 {
            outputs.remove(0)
        } else {
            Tensor::cat(&outputs, 0)?
        };
        let attended = gated(&attended)?;
        self.o_proj.forward(&attended, phase, self.dtype)
    }

    /// The lane rows `[n, index_dim]` of one sequence's raw keys `raw`: the
    /// raw key, or at a block's last token the block key.
    fn lane_rows(
        &self,
        raw: &Tensor,
        segment: &QsaSegment<'_>,
        rope: &Qwen4Rope,
    ) -> Result<Tensor> {
        let (block, d) = (self.geo.block, self.geo.index_head_dim);
        let (n, start) = (raw.dim(0)?, segment.start);
        let (first_block, end_block) = (start / block, (start + n) / block);
        let blocks = end_block - first_block;
        if blocks == 0 {
            return Ok(raw.clone());
        }
        let first = first_block * block;
        let all = if first < start {
            let (k, v) = segment.cache.gather_committed(self.slots.lane, first)?;
            let history = Tensor::cat(&[&k, &v], D::Minus1)?
                .reshape((start - first, d))?
                .to_dtype(raw.dtype())?;
            Tensor::cat(&[&history, raw], 0)?
        } else {
            raw.clone()
        };
        let means = all
            .narrow(0, 0, blocks * block)?
            .to_dtype(DType::F32)?
            .reshape((blocks, block, d))?
            .mean(1)?;
        let tables = RopeRows::new(
            rope,
            (first_block..end_block).map(|b| segment.plan.at(b * block)),
            raw.device(),
        )?;
        let (keys, _, _) = qk_norm_rope(
            &means,
            &self.index_k_norm,
            &self.index_k_norm,
            &tables.cos,
            &tables.sin,
            &tables.positions,
            self.spec(1, 1, d, [0, d, 0, 0]),
        )?;
        let keys = keys.reshape((blocks, d))?.to_dtype(raw.dtype())?;
        let picks = (0..n)
            .map(|t| {
                let token = start + t;
                if (token + 1).is_multiple_of(block) {
                    (n + token / block - first_block) as u32
                } else {
                    t as u32
                }
            })
            .collect::<Vec<_>>();
        let picks = Tensor::from_vec(picks, n, raw.device())?;
        Ok(Tensor::cat(&[raw, &keys], 0)?.index_select(&picks, 0)?)
    }

    /// Sparse attention of one sequence's queries past the dense context:
    /// `[n, heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn sparse(
        &self,
        segment: &mut QsaSegment<'_>,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        index_q: &Tensor,
        lane_k: &Tensor,
        lane_v: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        let g = &self.geo;
        let (ih, d, block) = (g.index_heads, g.index_head_dim, g.block);
        let n = q.dim(0)?;
        let (start, end) = (segment.start, segment.start + n);
        let device = q.device().clone();
        let (lk, lv, oldest) = segment.cache.write_and_gather(
            self.slots.lane,
            segment.prepared,
            lane_k,
            lane_v,
            None,
        )?;
        let (keys, values, kv_oldest) =
            segment
                .cache
                .write_and_gather(self.slots.kv, segment.prepared, k, v, None)?;
        if oldest != 0 || kv_oldest != 0 {
            return Err(Error::InferenceError(
                "a QSA gather must start at token 0".into(),
            ));
        }
        let blocks = end / block;
        let ends = (0..blocks)
            .map(|b| ((b + 1) * block - 1) as u32)
            .collect::<Vec<_>>();
        let block_keys = Tensor::cat(&[&lk, &lv], D::Minus1)?
            .reshape((end, d))?
            .index_select(&Tensor::from_vec(ends, blocks, &device)?, 0)?
            .to_dtype(DType::F32)?;
        let scores = index_q
            .to_dtype(DType::F32)?
            .reshape((n * ih, d))?
            .matmul(&block_keys.t()?)?
            .relu()?
            .reshape((n, ih, blocks))?
            .sum(1)?
            .affine(1.0 / (d as f64).sqrt(), 0.0)?
            .to_device(&Device::Cpu)?
            .to_vec2::<f32>()?;
        let selected = g.selected_blocks();
        let tokens = (0..n)
            .map(|t| {
                let i = start + t;
                if candidate_blocks(i, block) <= selected {
                    (0..=i).collect::<Vec<_>>()
                } else {
                    select_tokens(i, block, selected, &scores[t])
                }
            })
            .collect::<Vec<_>>();
        attend_selected(q, &keys, &values, &tokens, scale)
    }
}

/// Softmax attention of each query row `q` `[n, heads, head_dim]` over its
/// `tokens` of `keys` and `values` (`[context, kv_heads, head_dim]`), in
/// F32, [`SPARSE_ROWS`] queries per launch: `[n, heads, head_dim]` F32.
pub fn attend_selected(
    q: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    tokens: &[Vec<usize>],
    scale: f32,
) -> Result<Tensor> {
    let (n, heads, hd) = q.dims3()?;
    let kvh = keys.dim(1)?;
    let group = heads / kvh;
    let device = q.device();
    let keys = keys.to_dtype(DType::F32)?;
    let values = values.to_dtype(DType::F32)?;
    let mut outputs = Vec::with_capacity(n.div_ceil(SPARSE_ROWS));
    for first in (0..n).step_by(SPARSE_ROWS) {
        let r = SPARSE_ROWS.min(n - first);
        let width = tokens[first..first + r]
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(1);
        let mut picks = Vec::with_capacity(r * width);
        let mut mask = Vec::with_capacity(r * width);
        for row in &tokens[first..first + r] {
            for slot in 0..width {
                match row.get(slot) {
                    Some(&token) => {
                        picks.push(token as u32);
                        mask.push(0f32);
                    }
                    None => {
                        picks.push(0);
                        mask.push(f32::NEG_INFINITY);
                    }
                }
            }
        }
        let picks = Tensor::from_vec(picks, r * width, device)?;
        // 3-D batches (row x kv head): a transposed size-1 kv-head dim keeps
        // a stride that Metal's batched matmul misreads, and the reshape
        // gives every dim its canonical stride.
        let gather = |t: &Tensor| -> Result<Tensor> {
            Ok(t.index_select(&picks, 0)?
                .reshape((r, width, kvh, hd))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((r * kvh, width, hd))?)
        };
        let (kc, vc) = (gather(&keys)?, gather(&values)?);
        let qc = q
            .narrow(0, first, r)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .reshape((r * kvh, group, hd))?;
        let logits = (qc.matmul(&kc.transpose(1, 2)?.contiguous()?)? * scale as f64)?
            .reshape((r, kvh, group, width))?
            .broadcast_add(&Tensor::from_vec(mask, (r, 1, 1, width), device)?)?;
        let probabilities =
            candle_nn::ops::softmax_last_dim(&logits)?.reshape((r * kvh, group, width))?;
        outputs.push(probabilities.matmul(&vc)?.reshape((r, heads, hd))?);
    }
    Ok(if outputs.len() == 1 {
        outputs.remove(0)
    } else {
        Tensor::cat(&outputs, 0)?
    })
}
