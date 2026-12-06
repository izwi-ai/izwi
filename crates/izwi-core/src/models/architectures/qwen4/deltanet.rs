//! Gated DeltaNet (30 of the 40 layers), the F32 host reference.
//!
//! ```text
//! qkv   = silu(causal depthwise conv_k4(history ++ in_proj_qkv(x)))   # 3-row history
//! q, k  = l2norm(q), l2norm(k) per key head (eps 1e-6); q *= key_dim^-1/2
//! beta  = sigmoid(in_proj_b(x));  g = -exp(A_log) * softplus(in_proj_a(x) + dt_bias)
//! S_v  *= exp(g);  delta = (v - Sᵀk) * beta;  S += k ⊗ delta;  o = Sᵀq   # per value head
//! out   = out_proj(w * rmsnorm(o) * gate(z))                           # plain w; gate sigmoid here
//! ```
//!
//! Value head `j` reads key head `j / (value_heads / key_heads)` (grouped,
//! the reference's `repeat_interleave`). The state is F32
//! `[value_heads, key_dim, value_dim]`. A step runs the recurrence; a span
//! runs the chunked form (chunk 64), the same maths regrouped.

use rayon::prelude::*;

use super::checkpoint::{layer_prefix, Qwen4Checkpoint};
use super::config::{DeltaNetGeometry, OutputGate, Qwen4Config};
use super::linear::{KernelPhase, Qwen4Linear, WeightForm};
use super::math::{dot, l2_normalize, rms_norm_heads, sigmoid, silu, softplus};
use super::state::StateBuffer;
use crate::error::{Error, Result};

/// The chunk of the chunked prefill form.
pub const GDN_CHUNK: usize = 64;
/// The q/k L2 norm's epsilon (the reference's `l2norm` default).
pub const L2_NORM_EPS: f32 = 1e-6;

/// One value head's inputs over `n` rows.
struct HeadInputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn head_inputs(
    geo: &DeltaNetGeometry,
    head: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    n: usize,
) -> HeadInputs {
    let (dk, dv) = (geo.key_dim, geo.value_dim);
    let kh = head / geo.value_heads_per_key_head();
    let rows = |x: &[f32], heads: usize, h: usize, d: usize| {
        (0..n)
            .flat_map(|t| {
                x[(t * heads + h) * d..(t * heads + h + 1) * d]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>()
    };
    HeadInputs {
        q: rows(q, geo.key_heads, kh, dk),
        k: rows(k, geo.key_heads, kh, dk),
        v: rows(v, geo.value_heads, head, dv),
        g: (0..n).map(|t| g[t * geo.value_heads + head]).collect(),
        beta: (0..n).map(|t| beta[t * geo.value_heads + head]).collect(),
    }
}

/// One value head, token by token; `s` is its `[key_dim, value_dim]` state.
fn head_recurrent(x: &HeadInputs, n: usize, dk: usize, dv: usize, s: &mut [f32]) -> Vec<f32> {
    let mut out = vec![0f32; n * dv];
    let mut mem = vec![0f32; dv];
    for t in 0..n {
        let (q, k, v) = (
            &x.q[t * dk..(t + 1) * dk],
            &x.k[t * dk..(t + 1) * dk],
            &x.v[t * dv..(t + 1) * dv],
        );
        let decay = x.g[t].exp();
        s.iter_mut().for_each(|value| *value *= decay);
        mem.fill(0.0);
        for (ki, row) in k.iter().zip(s.chunks_exact(dv)) {
            for (m, value) in mem.iter_mut().zip(row) {
                *m += value * ki;
            }
        }
        for (m, value) in mem.iter_mut().zip(v) {
            *m = (value - *m) * x.beta[t];
        }
        for (ki, row) in k.iter().zip(s.chunks_exact_mut(dv)) {
            for (value, delta) in row.iter_mut().zip(&mem) {
                *value += ki * delta;
            }
        }
        let o = &mut out[t * dv..(t + 1) * dv];
        for (qi, row) in q.iter().zip(s.chunks_exact(dv)) {
            for (value, state) in o.iter_mut().zip(row) {
                *value += state * qi;
            }
        }
    }
    out
}

/// One value head in chunks of `chunk` rows: within a chunk the delta rule is
/// a unit lower-triangular system `(I + A) U = beta v`, solved by forward
/// substitution, and the state crosses chunk boundaries once.
fn head_chunked(
    x: &HeadInputs,
    n: usize,
    dk: usize,
    dv: usize,
    chunk: usize,
    s: &mut [f32],
) -> Vec<f32> {
    let mut out = vec![0f32; n * dv];
    for start in (0..n).step_by(chunk) {
        let len = chunk.min(n - start);
        let rows = start..start + len;
        let q = &x.q[rows.start * dk..rows.end * dk];
        let k = &x.k[rows.start * dk..rows.end * dk];
        let v = &x.v[rows.start * dv..rows.end * dv];
        let beta = &x.beta[rows.clone()];
        let mut c = Vec::with_capacity(len);
        let mut acc = 0f32;
        for g in &x.g[rows] {
            acc += g;
            c.push(acc);
        }
        let kb = k
            .chunks_exact(dk)
            .zip(beta)
            .flat_map(|(k, b)| k.iter().map(move |v| v * b))
            .collect::<Vec<_>>();
        let mut a = vec![0f32; len * len];
        for i in 0..len {
            for j in 0..i {
                a[i * len + j] =
                    dot(&kb[i * dk..(i + 1) * dk], &k[j * dk..(j + 1) * dk]) * (c[i] - c[j]).exp();
            }
        }
        let mut u = vec![0f32; len * dv];
        let mut w = vec![0f32; len * dk];
        for i in 0..len {
            let decay = c[i].exp();
            for d in 0..dv {
                u[i * dv + d] = v[i * dv + d] * beta[i];
            }
            for d in 0..dk {
                w[i * dk + d] = kb[i * dk + d] * decay;
            }
            for j in 0..i {
                let aij = a[i * len + j];
                for d in 0..dv {
                    u[i * dv + d] -= aij * u[j * dv + d];
                }
                for d in 0..dk {
                    w[i * dk + d] -= aij * w[j * dk + d];
                }
            }
        }
        let mut corrected = u;
        for i in 0..len {
            for (d, wi) in w[i * dk..(i + 1) * dk].iter().enumerate() {
                for (value, state) in corrected[i * dv..(i + 1) * dv]
                    .iter_mut()
                    .zip(&s[d * dv..(d + 1) * dv])
                {
                    *value -= wi * state;
                }
            }
        }
        for i in 0..len {
            let o = &mut out[(start + i) * dv..(start + i + 1) * dv];
            let decay = c[i].exp();
            for (d, qi) in q[i * dk..(i + 1) * dk].iter().enumerate() {
                let scaled = qi * decay;
                for (value, state) in o.iter_mut().zip(&s[d * dv..(d + 1) * dv]) {
                    *value += scaled * state;
                }
            }
            for j in 0..=i {
                let intra =
                    dot(&q[i * dk..(i + 1) * dk], &k[j * dk..(j + 1) * dk]) * (c[i] - c[j]).exp();
                for (value, corr) in o.iter_mut().zip(&corrected[j * dv..(j + 1) * dv]) {
                    *value += intra * corr;
                }
            }
        }
        let last = c[len - 1];
        let chunk_decay = last.exp();
        s.iter_mut().for_each(|value| *value *= chunk_decay);
        for j in 0..len {
            let decay = (last - c[j]).exp();
            for (d, kj) in k[j * dk..(j + 1) * dk].iter().enumerate() {
                let scaled = kj * decay;
                for (state, corr) in s[d * dv..(d + 1) * dv]
                    .iter_mut()
                    .zip(&corrected[j * dv..(j + 1) * dv])
                {
                    *state += scaled * corr;
                }
            }
        }
    }
    out
}

/// The delta rule over `n` rows: `q`, `k` `[n, key_heads, key_dim]` (L2
/// normed, q scaled), `v` `[n, value_heads, value_dim]`, `g` and `beta`
/// `[n, value_heads]`. Updates `state` and returns `[n, value_heads, value_dim]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_rule(
    geo: &DeltaNetGeometry,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    n: usize,
    state: &mut [f32],
    chunk: Option<usize>,
) -> Vec<f32> {
    let (dk, dv, hv) = (geo.key_dim, geo.value_dim, geo.value_heads);
    let heads = state
        .par_chunks_mut(dk * dv)
        .enumerate()
        .map(|(head, s)| {
            let inputs = head_inputs(geo, head, q, k, v, g, beta, n);
            match chunk {
                Some(chunk) => head_chunked(&inputs, n, dk, dv, chunk.max(1), s),
                None => head_recurrent(&inputs, n, dk, dv, s),
            }
        })
        .collect::<Vec<_>>();
    let mut out = vec![0f32; n * hv * dv];
    for (head, values) in heads.iter().enumerate() {
        for t in 0..n {
            out[(t * hv + head) * dv..(t * hv + head + 1) * dv]
                .copy_from_slice(&values[t * dv..(t + 1) * dv]);
        }
    }
    out
}

/// A DeltaNet layer's per-sequence state.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetState {
    /// `[value_heads, key_dim, value_dim]` F32.
    pub recurrent: StateBuffer,
    /// `[kernel - 1, channels]` pre-conv rows, oldest first.
    pub conv: StateBuffer,
}

impl DeltaNetState {
    pub fn zeros(geo: &DeltaNetGeometry) -> Self {
        Self {
            recurrent: StateBuffer::zeros(geo.state_values()),
            conv: StateBuffer::zeros((geo.conv_kernel - 1) * geo.conv_channels()),
        }
    }
}

/// The layer's maths between its projections: the causal conv, the q/k
/// norms, the delta rule, the gated RMSNorm.
pub(crate) struct DeltaNetCore {
    /// `[channels, kernel]`.
    conv: Vec<f32>,
    neg_a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    geo: DeltaNetGeometry,
    eps: f32,
}

impl DeltaNetCore {
    pub(crate) fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        layer: usize,
    ) -> Result<Self> {
        let geo = config.deltanet;
        let x = format!("{}.linear_attn", layer_prefix(layer));
        let vector = |name: &str| checkpoint.host_f32(&format!("{x}.{name}"), &[geo.value_heads]);
        Ok(Self {
            conv: checkpoint.host_f32(
                &format!("{x}.conv1d.weight"),
                &[geo.conv_channels(), 1, geo.conv_kernel],
            )?,
            neg_a: vector("A_log")?.into_iter().map(|v| -v.exp()).collect(),
            dt_bias: vector("dt_bias")?,
            norm: checkpoint.host_f32(&format!("{x}.norm.weight"), &[geo.value_dim])?,
            geo,
            eps: config.rms_eps as f32,
        })
    }

    pub(crate) fn conv_weight(&self) -> &[f32] {
        &self.conv
    }

    pub(crate) fn neg_a(&self) -> &[f32] {
        &self.neg_a
    }

    pub(crate) fn dt_bias(&self) -> &[f32] {
        &self.dt_bias
    }

    pub(crate) fn norm(&self) -> &[f32] {
        &self.norm
    }

    fn resident_bytes(&self) -> usize {
        (self.conv.len() + self.neg_a.len() + self.dt_bias.len() + self.norm.len()) * 4
    }

    /// The out-projection input `[n, value_width]` of one sequence's `n`
    /// rows of projections: `mixed` `[n, channels]`, `z` `[n, value_width]`,
    /// `b` and `a` `[n, value_heads]`; `state` is read and advanced.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        mixed: &[f32],
        z: &[f32],
        b: &[f32],
        a: &[f32],
        n: usize,
        state: &mut DeltaNetState,
        phase: KernelPhase,
    ) -> Result<Vec<f32>> {
        let geo = &self.geo;
        let channels = geo.conv_channels();
        let taps = geo.conv_kernel;
        let history = taps - 1;
        if state.conv.len() != history * channels || state.recurrent.len() != geo.state_values() {
            return Err(Error::InferenceError(
                "the DeltaNet state does not match the layer".into(),
            ));
        }
        let conv_state = state.conv.host_mut()?;
        let mut padded = std::mem::take(conv_state);
        padded.extend_from_slice(mixed);
        let mut conv = vec![0f32; n * channels];
        for t in 0..n {
            let out = &mut conv[t * channels..(t + 1) * channels];
            for (c, value) in out.iter_mut().enumerate() {
                let w = &self.conv[c * taps..(c + 1) * taps];
                let mut sum = 0f32;
                for (j, wj) in w.iter().enumerate() {
                    sum += wj * padded[(t + j) * channels + c];
                }
                *value = silu(sum);
            }
        }
        *conv_state = padded[n * channels..].to_vec();

        let (kw, vw) = (geo.key_width(), geo.value_width());
        let mut q = Vec::with_capacity(n * kw);
        let mut k = Vec::with_capacity(n * kw);
        let mut v = Vec::with_capacity(n * vw);
        for row in conv.chunks_exact(channels) {
            q.extend_from_slice(&row[..kw]);
            k.extend_from_slice(&row[kw..2 * kw]);
            v.extend_from_slice(&row[2 * kw..]);
        }
        l2_normalize(&mut q, geo.key_dim, L2_NORM_EPS);
        l2_normalize(&mut k, geo.key_dim, L2_NORM_EPS);
        let scale = (1.0 / (geo.key_dim as f64).sqrt()) as f32;
        q.iter_mut().for_each(|value| *value *= scale);
        let beta = b.iter().map(|v| sigmoid(*v)).collect::<Vec<_>>();
        let g = a
            .chunks_exact(geo.value_heads)
            .flat_map(|row| {
                row.iter()
                    .zip(&self.neg_a)
                    .zip(&self.dt_bias)
                    .map(|((a, neg_a), bias)| neg_a * softplus(a + bias))
            })
            .collect::<Vec<_>>();
        let chunk = (phase == KernelPhase::Span).then_some(GDN_CHUNK);
        let recurrent = state.recurrent.host_mut()?;
        let core = delta_rule(geo, &q, &k, &v, &g, &beta, n, recurrent, chunk);
        let mut gated = rms_norm_heads(&core, &self.norm, self.eps);
        let gate = match geo.output_gate {
            OutputGate::Sigmoid => sigmoid,
            OutputGate::Silu => silu,
        };
        for (value, z) in gated.iter_mut().zip(z) {
            *value *= gate(*z);
        }
        Ok(gated)
    }
}

pub struct DeltaNet {
    in_proj_qkv: Qwen4Linear,
    in_proj_z: Qwen4Linear,
    in_proj_a: Qwen4Linear,
    in_proj_b: Qwen4Linear,
    core: DeltaNetCore,
    out_proj: Qwen4Linear,
}

impl DeltaNet {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        layer: usize,
        input: WeightForm,
        output: WeightForm,
    ) -> Result<Self> {
        let geo = config.deltanet;
        let h = config.hidden;
        let x = format!("{}.linear_attn", layer_prefix(layer));
        let linear =
            |name: &str, rows: usize, cols: usize, form: WeightForm| -> Result<Qwen4Linear> {
                Qwen4Linear::from_values(
                    checkpoint.host_f32(&format!("{x}.{name}.weight"), &[rows, cols])?,
                    rows,
                    cols,
                    form,
                )
            };
        Ok(Self {
            in_proj_qkv: linear("in_proj_qkv", geo.conv_channels(), h, input)?,
            in_proj_z: linear("in_proj_z", geo.value_width(), h, input)?,
            in_proj_a: linear("in_proj_a", geo.value_heads, h, WeightForm::F32)?,
            in_proj_b: linear("in_proj_b", geo.value_heads, h, WeightForm::F32)?,
            core: DeltaNetCore::load(checkpoint, config, layer)?,
            out_proj: linear("out_proj", h, geo.value_width(), output)?,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        [
            &self.in_proj_qkv,
            &self.in_proj_z,
            &self.in_proj_a,
            &self.in_proj_b,
            &self.out_proj,
        ]
        .iter()
        .map(|l| l.resident_bytes())
        .sum::<usize>()
            + self.core.resident_bytes()
    }

    pub fn forward(
        &self,
        h: &[f32],
        n: usize,
        state: &mut DeltaNetState,
        phase: KernelPhase,
    ) -> Result<Vec<f32>> {
        let mixed = self.in_proj_qkv.forward(h, n, phase)?;
        let z = self.in_proj_z.forward(h, n, phase)?;
        let b = self.in_proj_b.forward(h, n, phase)?;
        let a = self.in_proj_a.forward(h, n, phase)?;
        let gated = self.core.forward(&mixed, &z, &b, &a, n, state, phase)?;
        self.out_proj.forward(&gated, n, phase)
    }

    /// [`Self::forward`] with the recurrence run one token at a time (as
    /// single steps run it), also returning the state after each row but
    /// the last (a speculative span's rollback points).
    pub fn forward_recording(
        &self,
        h: &[f32],
        n: usize,
        state: &mut DeltaNetState,
        phase: KernelPhase,
    ) -> Result<(Vec<f32>, Vec<DeltaNetState>)> {
        let geo = &self.core.geo;
        let (c, vw, hv) = (geo.conv_channels(), geo.value_width(), geo.value_heads);
        let mixed = self.in_proj_qkv.forward(h, n, phase)?;
        let z = self.in_proj_z.forward(h, n, phase)?;
        let b = self.in_proj_b.forward(h, n, phase)?;
        let a = self.in_proj_a.forward(h, n, phase)?;
        let mut gated = Vec::with_capacity(n * vw);
        let mut snapshots = Vec::with_capacity(n.saturating_sub(1));
        for t in 0..n {
            gated.extend(self.core.forward(
                &mixed[t * c..(t + 1) * c],
                &z[t * vw..(t + 1) * vw],
                &b[t * hv..(t + 1) * hv],
                &a[t * hv..(t + 1) * hv],
                1,
                state,
                KernelPhase::Step,
            )?);
            if t + 1 < n {
                snapshots.push(state.clone());
            }
        }
        Ok((self.out_proj.forward(&gated, n, phase)?, snapshots))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// The recurrence and the chunked form agree across chunk edges.
    #[test]
    fn the_recurrence_and_the_chunked_form_agree() {
        let geo = DeltaNetGeometry {
            key_heads: 2,
            value_heads: 4,
            key_dim: 16,
            value_dim: 16,
            conv_kernel: 4,
            output_gate: OutputGate::Sigmoid,
        };
        for n in [1usize, 63, 64, 65, 130] {
            let mut q = values(n * 32, 1 + n as u64, 1.0);
            let mut k = values(n * 32, 2 + n as u64, 1.0);
            l2_normalize(&mut q, 16, L2_NORM_EPS);
            l2_normalize(&mut k, 16, L2_NORM_EPS);
            let v = values(n * 64, 3, 1.0);
            let g = values(n * 4, 4, 0.3)
                .into_iter()
                .map(|x| x - 0.3)
                .collect::<Vec<_>>();
            let beta = values(n * 4, 5, 3.0)
                .into_iter()
                .map(sigmoid)
                .collect::<Vec<_>>();
            let initial = values(geo.state_values(), 6, 0.5);
            let (mut a, mut b) = (initial.clone(), initial);
            let rec = delta_rule(&geo, &q, &k, &v, &g, &beta, n, &mut a, None);
            let chunked = delta_rule(&geo, &q, &k, &v, &g, &beta, n, &mut b, Some(GDN_CHUNK));
            let worst = rec
                .iter()
                .zip(&chunked)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            let state = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-4 && state < 1e-4, "n={n}: {worst} {state}");
        }
    }
}
