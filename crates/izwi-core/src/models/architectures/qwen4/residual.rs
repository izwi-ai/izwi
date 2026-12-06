//! The gated residual: four residual streams, a learned mix in, a weighted
//! write back.
//!
//! ```text
//! xn     = (1 + w)-RMSNorm(x) per stream of `hidden`        # x is [streams * hidden]
//! mix    = sigmoid(up(silu(down(xn) / streams)))            # [streams * hidden]
//! input  = mean_s(mix_s * xn_s)                             # what the sublayer reads
//! inject = 2 * sigmoid(inject_proj(xn) / streams)           # [streams]
//! x_s   += inject_s * sublayer(input)                       # back into every stream
//! ```
//!
//! The final mixer has no inject projection: its `input` is the hidden state
//! the LM head reads.

use super::checkpoint::Qwen4Checkpoint;
use super::config::Qwen4Config;
use super::linear::{KernelPhase, Qwen4Linear, WeightForm};
use super::math::{for_each_row, rms_norm_groups, sigmoid, silu, zero_centred};
use crate::error::Result;

pub struct GatedResidual {
    /// `1 + w`, `[streams * hidden]`.
    norm: Vec<f32>,
    /// `[rank, streams * hidden]`.
    down: Qwen4Linear,
    /// `[streams * hidden, rank]`.
    up: Qwen4Linear,
    /// `[streams, streams * hidden]`; `None` for the final mixer.
    inject: Option<Qwen4Linear>,
    streams: usize,
    hidden: usize,
    eps: f32,
}

/// What a sublayer reads and how its output goes back.
pub struct Mixed {
    /// `[n, hidden]`.
    pub input: Vec<f32>,
    /// `[n, streams]`; empty for the final mixer.
    pub inject: Vec<f32>,
}

impl GatedResidual {
    /// Loads `{prefix}.*`; `inject` reads `block_inject_weight` too.
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        prefix: &str,
        inject: bool,
    ) -> Result<Self> {
        let width = config.stream_width();
        let rank = config.residual.rank;
        let streams = config.residual.streams;
        // The low-rank projections stay F32: they are small and their sigmoid
        // outputs scale every stream.
        let linear = |name: &str, rows: usize, cols: usize| -> Result<Qwen4Linear> {
            Qwen4Linear::from_values(
                checkpoint.host_f32(&format!("{prefix}.{name}.weight"), &[rows, cols])?,
                rows,
                cols,
                WeightForm::F32,
            )
        };
        Ok(Self {
            norm: zero_centred(checkpoint.host_f32(&format!("{prefix}.hc_norm.weight"), &[width])?),
            down: linear("input_mix_weight_down", rank, width)?,
            up: linear("input_mix_weight_up", width, rank)?,
            inject: if inject {
                Some(linear("block_inject_weight", streams, width)?)
            } else {
                None
            },
            streams,
            hidden: config.hidden,
            eps: config.rms_eps as f32,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.norm.len() * 4
            + self.down.resident_bytes()
            + self.up.resident_bytes()
            + self.inject.as_ref().map_or(0, Qwen4Linear::resident_bytes)
    }

    /// The sublayer input and inject weights of the `n` residual rows `x`.
    pub fn mix(&self, x: &[f32], n: usize, phase: KernelPhase) -> Result<Mixed> {
        let (s, h) = (self.streams, self.hidden);
        let normed = rms_norm_groups(x, &self.norm, h, self.eps);
        let mut low = self.down.forward(&normed, n, phase)?;
        let inv_streams = 1.0 / s as f32;
        low.iter_mut().for_each(|v| *v = silu(*v * inv_streams));
        let mix = self.up.forward(&low, n, phase)?;
        let mut input = vec![0f32; n * h];
        for_each_row(&mut input, h, |row, out| {
            for stream in 0..s {
                let at = row * s * h + stream * h;
                for ((o, m), xn) in out
                    .iter_mut()
                    .zip(&mix[at..at + h])
                    .zip(&normed[at..at + h])
                {
                    *o += sigmoid(*m) * xn;
                }
            }
            out.iter_mut().for_each(|v| *v *= inv_streams);
        });
        let inject = match &self.inject {
            Some(proj) => {
                let mut weights = proj.forward(&normed, n, phase)?;
                weights
                    .iter_mut()
                    .for_each(|v| *v = 2.0 * sigmoid(*v * inv_streams));
                weights
            }
            None => Vec::new(),
        };
        Ok(Mixed { input, inject })
    }

    /// `x_s += inject_s * out` for the `n` rows.
    pub fn combine(&self, x: &mut [f32], out: &[f32], inject: &[f32], n: usize) {
        let (s, h) = (self.streams, self.hidden);
        for_each_row(&mut x[..n * s * h], s * h, |row, streams| {
            let o = &out[row * h..(row + 1) * h];
            for (stream, values) in streams.chunks_exact_mut(h).enumerate() {
                let weight = inject[row * s + stream];
                for (value, v) in values.iter_mut().zip(o) {
                    *value += weight * v;
                }
            }
        });
    }
}
