//! The hashed n-gram memory ("PLE") added to the residual before a layer.
//!
//! ```text
//! e      = table rows of the token's n-grams (16 heads x 128, FP8 x scale)  # [embed]
//! key_s  = (1 + w)-RMSNorm(key_proj(e)) per stream                          # [streams, hidden]
//! value  = value_proj(e)                                                    # [hidden]
//! q_s    = (1 + w)-RMSNorm(x) per stream                                    # x: the residual
//! g_s    = key_s . q_s / sqrt(hidden);  g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
//! v_s    = sigmoid(g_s) * value
//! out    = v + silu(dilated_conv(RMSNorm(v)))                               # k 4, dilation 3
//! x     += out
//! ```
//!
//! The convolution is causal over the normed `v` of the previous
//! `(k - 1) * dilation` tokens (9 published), which a sequence keeps as its
//! PLE history; tap `j` reads the token `(k - 1 - j) * dilation` back.

use super::checkpoint::{layer_prefix, NgramTable, Qwen4Checkpoint};
use super::config::Qwen4Config;
use super::linear::{KernelPhase, Qwen4Linear, WeightForm};
use super::math::{for_each_row, rms_norm_groups, sigmoid, sign, silu, zero_centred};
use super::ngram::{NgramContext, NgramHasher};
use crate::error::{Error, Result};

pub struct Ple {
    hasher: NgramHasher,
    table: NgramTable,
    key_proj: Qwen4Linear,
    value_proj: Qwen4Linear,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[streams * hidden, kernel]`: tap 0 reads the oldest input.
    conv: Vec<f32>,
    kernel: usize,
    dilation: usize,
    streams: usize,
    hidden: usize,
    embed: usize,
    eps: f32,
}

impl Ple {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        layer: usize,
        form: WeightForm,
    ) -> Result<Self> {
        let p = &config.ple;
        let ple_index = config
            .ple_index(layer)
            .ok_or_else(|| Error::ModelLoadError(format!("Qwen4: layer {layer} has no PLE")))?;
        let l = format!("{}.ple", layer_prefix(layer));
        let width = config.stream_width();
        let linear = |name: &str, rows: usize, cols: usize| -> Result<Qwen4Linear> {
            Qwen4Linear::from_values(
                checkpoint.host_f32(&format!("{l}.{name}.weight"), &[rows, cols])?,
                rows,
                cols,
                form,
            )
        };
        let gain = |name: &str| -> Result<Vec<f32>> {
            Ok(zero_centred(
                checkpoint.host_f32(&format!("{l}.{name}.weight"), &[width])?,
            ))
        };
        Ok(Self {
            hasher: NgramHasher::new(p, config.vocab, ple_index),
            table: checkpoint.ngram_table(config, layer)?,
            key_proj: linear("key_proj", width, p.embed_dim)?,
            value_proj: linear("value_proj", config.hidden, p.embed_dim)?,
            norm_key: gain("norm_key")?,
            norm_query: gain("norm_query")?,
            norm_conv: gain("norm_conv")?,
            conv: checkpoint.host_f32(&format!("{l}.conv1d.weight"), &[width, 1, p.conv_kernel])?,
            kernel: p.conv_kernel,
            dilation: p.conv_dilation,
            streams: config.residual.streams,
            hidden: config.hidden,
            embed: p.embed_dim,
            eps: config.rms_eps as f32,
        })
    }

    pub fn hasher(&self) -> &NgramHasher {
        &self.hasher
    }

    pub fn table(&self) -> &NgramTable {
        &self.table
    }

    /// Previous normed values the convolution reads.
    pub fn history_len(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    pub fn resident_bytes(&self) -> usize {
        self.key_proj.resident_bytes()
            + self.value_proj.resident_bytes()
            + (self.norm_key.len() + self.norm_query.len() + self.norm_conv.len() + self.conv.len())
                * 4
    }

    /// The table rows of `tokens` after `context`: `[n, heads]`.
    pub fn rows(&self, context: &NgramContext, tokens: &[u32]) -> Vec<u64> {
        self.hasher.rows(context, tokens)
    }

    /// The n-gram embeddings `[n, embed]` of `rows` (`[n, heads]`).
    pub fn embeddings(&self, rows: &[u64]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; rows.len() * self.table.dim()];
        self.table.gather(rows, &mut out)?;
        debug_assert_eq!(out.len(), rows.len() / self.hasher.heads() * self.embed);
        Ok(out)
    }

    /// The PLE output `[n, streams * hidden]` for the residual rows `x` of
    /// one sequence given their embeddings `e` `[n, embed]`; `history`
    /// (`history_len()` rows of `[streams * hidden]`, oldest first) is read
    /// and advanced.
    pub fn forward(
        &self,
        x: &[f32],
        e: &[f32],
        n: usize,
        history: &mut Vec<f32>,
        phase: KernelPhase,
    ) -> Result<Vec<f32>> {
        self.run(x, e, n, history, phase, None)
    }

    /// [`Self::forward`], also returning the history after each row but the
    /// last (a speculative span's rollback points).
    pub fn forward_recording(
        &self,
        x: &[f32],
        e: &[f32],
        n: usize,
        history: &mut Vec<f32>,
        phase: KernelPhase,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let mut snapshots = Vec::with_capacity(n.saturating_sub(1));
        let out = self.run(x, e, n, history, phase, Some(&mut snapshots))?;
        Ok((out, snapshots))
    }

    fn run(
        &self,
        x: &[f32],
        e: &[f32],
        n: usize,
        history: &mut Vec<f32>,
        phase: KernelPhase,
        snapshots: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        let (s, h) = (self.streams, self.hidden);
        let width = s * h;
        if x.len() != n * width
            || e.len() != n * self.embed
            || history.len() != self.history_len() * width
        {
            return Err(Error::InferenceError(
                "the PLE inputs do not match the layer".into(),
            ));
        }
        let key = rms_norm_groups(
            &self.key_proj.forward(e, n, phase)?,
            &self.norm_key,
            h,
            self.eps,
        );
        let value = self.value_proj.forward(e, n, phase)?;
        let query = rms_norm_groups(x, &self.norm_query, h, self.eps);
        let scale = 1.0 / (h as f32).sqrt();
        let mut gated = vec![0f32; n * width];
        for_each_row(&mut gated, width, |row, streams| {
            let v = &value[row * h..(row + 1) * h];
            for (stream, out) in streams.chunks_exact_mut(h).enumerate() {
                let at = row * width + stream * h;
                let g = key[at..at + h]
                    .iter()
                    .zip(&query[at..at + h])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale;
                let g = sign(g) * g.abs().max(1e-6).sqrt();
                let gate = sigmoid(g);
                for (out, value) in out.iter_mut().zip(v) {
                    *out = gate * value;
                }
            }
        });
        let normed = rms_norm_groups(&gated, &self.norm_conv, h, self.eps);
        // Causal dilated depthwise conv over [history ++ normed].
        let past = self.history_len();
        let mut padded = Vec::with_capacity((past + n) * width);
        padded.extend_from_slice(history);
        padded.extend_from_slice(&normed);
        let k = self.kernel;
        let mut out = gated;
        for_each_row(&mut out, width, |t, row| {
            for (c, value) in row.iter_mut().enumerate() {
                let w = &self.conv[c * k..(c + 1) * k];
                let mut sum = 0f32;
                for (j, wj) in w.iter().enumerate() {
                    // Tap j reads (k - 1 - j) * dilation back from t.
                    let source = past + t - (k - 1 - j) * self.dilation;
                    sum += wj * padded[source * width + c];
                }
                *value += silu(sum);
            }
        });
        if let Some(snapshots) = snapshots {
            // The history after row t is the `past` rows that end with it.
            for t in 0..n.saturating_sub(1) {
                snapshots.push(padded[(t + 1) * width..(t + 1 + past) * width].to_vec());
            }
        }
        history.clear();
        history.extend_from_slice(&padded[n * width..]);
        Ok(out)
    }
}
