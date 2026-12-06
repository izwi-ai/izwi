//! The sparse MoE block every layer runs, the host reference.
//!
//! ```text
//! p      = softmax(router(x))                         # F32
//! ids, w = top_k(p); w /= sum(w)                      # renormalised (norm_topk_prob)
//! routed = sum_k w_k * down_k(silu(gate_k(x)) * up_k(x))
//! out    = routed + sigmoid(shared_gate . x) * shared(x)
//! ```
//!
//! Routed experts are FP8 E4M3 with F32 block scales (`code * scale`); a
//! load dequantizes each one exactly and stores it in the CPU form (Q8_0).
//! Experts run per expert over the rows routed to them and the routed sum
//! adds in expert order, so a row's output does not depend on its batch.
//! Ties in the top-k go to the lower expert.

use rayon::prelude::*;

use super::checkpoint::{expert_module, Qwen4Checkpoint};
use super::config::Qwen4Config;
use super::linear::{KernelPhase, Qwen4Linear, WeightForm};
use super::math::{sigmoid, silu};
use crate::error::{Error, Result};

/// One row's routing decision.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    /// Expert ids, highest probability first.
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
}

/// Softmax over every expert in F32, the top `top_k`, renormalised when `normalise`.
pub fn route(logits: &[f32], top_k: usize, normalise: bool) -> Route {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps = logits.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
    let total = exps.iter().sum::<f32>();
    let probabilities = exps.iter().map(|v| v / total).collect::<Vec<_>>();
    let mut order = (0..logits.len()).collect::<Vec<_>>();
    order.sort_by(|a, b| {
        probabilities[*b]
            .total_cmp(&probabilities[*a])
            .then(a.cmp(b))
    });
    order.truncate(top_k);
    let kept = order.iter().map(|e| probabilities[*e]).collect::<Vec<_>>();
    let sum = if normalise {
        kept.iter().sum::<f32>()
    } else {
        1.0
    };
    Route {
        experts: order,
        weights: kept.iter().map(|w| w / sum).collect(),
    }
}

/// A SwiGLU expert: `down(silu(gate(x)) * up(x))`.
pub struct Expert {
    gate: Qwen4Linear,
    up: Qwen4Linear,
    down: Qwen4Linear,
}

impl Expert {
    pub fn forward(&self, x: &[f32], m: usize, phase: KernelPhase) -> Result<Vec<f32>> {
        let gate = self.gate.forward(x, m, phase)?;
        let up = self.up.forward(x, m, phase)?;
        let act = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| silu(*g) * u)
            .collect::<Vec<_>>();
        self.down.forward(&act, m, phase)
    }

    fn resident_bytes(&self) -> usize {
        self.gate.resident_bytes() + self.up.resident_bytes() + self.down.resident_bytes()
    }
}

pub struct Moe {
    /// `[experts, hidden]` F32.
    router: Vec<f32>,
    experts: Vec<Expert>,
    shared: Expert,
    /// `[hidden]` F32.
    shared_gate: Vec<f32>,
    top_k: usize,
    normalise: bool,
    hidden: usize,
}

impl Moe {
    /// Loads `{prefix}.mlp.*` (a decoder or MTP layer).
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        prefix: &str,
        routed: WeightForm,
        shared_form: WeightForm,
    ) -> Result<Self> {
        let (h, i, si) = (config.hidden, config.expert_width, config.shared_width);
        let experts = (0..config.experts)
            .into_par_iter()
            .map(|e| {
                let projection = |proj: &str, rows: usize, cols: usize| -> Result<Qwen4Linear> {
                    let block =
                        checkpoint.fp8_block(&expert_module(prefix, e, proj), rows, cols)?;
                    Qwen4Linear::from_rows(rows, cols, routed, |row, out| block.row(row, out))
                };
                Ok(Expert {
                    gate: projection("gate_proj", i, h)?,
                    up: projection("up_proj", i, h)?,
                    down: projection("down_proj", h, i)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let m = format!("{prefix}.mlp");
        let dense = |name: &str, rows: usize, cols: usize| -> Result<Qwen4Linear> {
            Qwen4Linear::from_values(
                checkpoint.host_f32(&format!("{m}.{name}.weight"), &[rows, cols])?,
                rows,
                cols,
                shared_form,
            )
        };
        Ok(Self {
            router: checkpoint.host_f32(&format!("{m}.gate.weight"), &[config.experts, h])?,
            experts,
            shared: Expert {
                gate: dense("shared_expert.gate_proj", si, h)?,
                up: dense("shared_expert.up_proj", si, h)?,
                down: dense("shared_expert.down_proj", h, si)?,
            },
            shared_gate: checkpoint.host_f32(&format!("{m}.shared_expert_gate.weight"), &[1, h])?,
            top_k: config.experts_per_token,
            normalise: config.norm_topk_prob,
            hidden: h,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.experts
            .iter()
            .map(Expert::resident_bytes)
            .sum::<usize>()
            + self.shared.resident_bytes()
            + (self.router.len() + self.shared_gate.len()) * 4
    }

    /// The routing of each of the `n` rows of `h`.
    pub fn routes(&self, h: &[f32], n: usize) -> Vec<Route> {
        h.chunks_exact(self.hidden)
            .take(n)
            .map(|x| {
                let logits = self
                    .router
                    .chunks_exact(self.hidden)
                    .map(|w| w.iter().zip(x).map(|(a, b)| a * b).sum())
                    .collect::<Vec<f32>>();
                route(&logits, self.top_k, self.normalise)
            })
            .collect()
    }

    /// The block's output `[n, hidden]` for the rows `h`.
    pub fn forward(&self, h: &[f32], n: usize, phase: KernelPhase) -> Result<Vec<f32>> {
        let hidden = self.hidden;
        if h.len() != n * hidden {
            return Err(Error::InferenceError(format!(
                "the MoE block got {} values for {n} rows of {hidden}",
                h.len()
            )));
        }
        let routes = self.routes(h, n);
        let mut pairs = vec![Vec::new(); self.experts.len()];
        for (row, route) in routes.iter().enumerate() {
            for (rank, &e) in route.experts.iter().enumerate() {
                pairs[e].push((row, route.weights[rank]));
            }
        }
        let outputs = pairs
            .par_iter()
            .enumerate()
            .filter(|(_, rows)| !rows.is_empty())
            .map(|(e, rows)| {
                let x = rows
                    .iter()
                    .flat_map(|(row, _)| h[row * hidden..(row + 1) * hidden].iter().copied())
                    .collect::<Vec<_>>();
                Ok((e, self.experts[e].forward(&x, rows.len(), phase)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut out = vec![0f32; n * hidden];
        // Expert order: the sum's rounding does not depend on the batch.
        for (e, y) in outputs {
            for ((row, weight), values) in pairs[e].iter().zip(y.chunks_exact(hidden)) {
                for (o, v) in out[row * hidden..(row + 1) * hidden].iter_mut().zip(values) {
                    *o += weight * v;
                }
            }
        }
        let shared = self.shared.forward(h, n, phase)?;
        for row in 0..n {
            let x = &h[row * hidden..(row + 1) * hidden];
            let gate = sigmoid(x.iter().zip(&self.shared_gate).map(|(a, b)| a * b).sum());
            for (o, s) in out[row * hidden..(row + 1) * hidden]
                .iter_mut()
                .zip(&shared[row * hidden..(row + 1) * hidden])
            {
                *o += gate * s;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_route_to_the_lower_expert_and_weights_renormalise() {
        let r = route(&[0.0, 1.0, 1.0, 0.5], 2, true);
        assert_eq!(r.experts, vec![1, 2]);
        assert_eq!(r.weights, vec![0.5, 0.5]);
        let r = route(&[2.0, 0.0, 1.0], 1, true);
        assert_eq!(
            (r.experts.as_slice(), r.weights.as_slice()),
            (&[0][..], &[1.0][..])
        );
        let r = route(&[0.0, 0.0], 1, false);
        assert_eq!(r.weights, vec![0.5]);
    }
}
