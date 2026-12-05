//! What one sequence keeps between forwards, besides its paged KV.
//!
//! * per DeltaNet layer: the F32 recurrent state and the conv history;
//! * per PLE layer: the normed values of the last `(k - 1) * dilation` tokens
//!   its dilated convolution reads;
//! * the n-gram context (the last `ngram_size - 1` token ids);
//! * the position plan and the number of tokens consumed.
//!
//! The QSA layers keep nothing here: their keys, values and index keys live
//! in the sequence's paged cache (`qsa`). A clone is a snapshot. Between
//! serving quanta the tensor state lives in the engine's arena (`cache`).

use super::config::Qwen4Config;
use super::deltanet::DeltaNetState;
use super::ngram::NgramContext;
use super::rope::PositionPlan;

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4SequenceState {
    /// Tokens consumed so far (the KV length).
    pub position: usize,
    /// One per DeltaNet layer, in layer order.
    pub deltanet: Vec<DeltaNetState>,
    /// One per PLE layer: `[history, streams * hidden]`, oldest first.
    pub ple: Vec<Vec<f32>>,
    pub ngram: NgramContext,
    pub positions: PositionPlan,
    /// The tensor state was staged into the engine's arena and is not here
    /// (`cache::Qwen4SequenceState::restore_tensor_domains` brings it back).
    pub(crate) drained: bool,
}

impl Qwen4SequenceState {
    /// The state of a new sequence.
    pub fn new(config: &Qwen4Config, positions: PositionPlan) -> Self {
        let p = &config.ple;
        Self {
            position: 0,
            deltanet: (0..config.deltanet_layer_count())
                .map(|_| DeltaNetState::zeros(&config.deltanet))
                .collect(),
            ple: p
                .layers
                .iter()
                .map(|_| vec![0f32; p.conv_history() * config.stream_width()])
                .collect(),
            ngram: NgramContext::start(p.context(), p.segment_token),
            positions,
            drained: false,
        }
    }

    /// Zero recurrent, convolution and PLE state (a sequence with no history).
    pub fn reset_tensor_state(&mut self, config: &Qwen4Config) {
        let fresh = Self::new(config, PositionPlan::text());
        self.deltanet = fresh.deltanet;
        self.ple = fresh.ple;
        self.drained = false;
    }

    /// The state of a sequence whose first `history.len()` tokens are already
    /// in its KV and tensor state (restored separately): the n-gram context
    /// and the position.
    pub fn continuing(config: &Qwen4Config, history: &[u32], positions: PositionPlan) -> Self {
        let p = &config.ple;
        let mut state = Self::new(config, positions);
        state.ngram = NgramContext::after(history, p.context(), p.segment_token);
        state.position = history.len();
        state
    }

    /// F32 values the state holds (for admission and diagnostics).
    pub fn values(&self) -> usize {
        self.deltanet
            .iter()
            .map(|d| d.recurrent.len() + d.conv.len())
            .sum::<usize>()
            + self.ple.iter().map(Vec::len).sum::<usize>()
    }
}

/// F32 values of one sequence's state for `config`, before it exists.
pub fn state_values(config: &Qwen4Config) -> usize {
    let d = &config.deltanet;
    config.deltanet_layer_count() * (d.state_values() + (d.conv_kernel - 1) * d.conv_channels())
        + config.ple.layers.len() * config.ple.conv_history() * config.stream_width()
}
