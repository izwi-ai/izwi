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
//!
//! Each state tensor is a [`StateBuffer`]: host values for the host trunk,
//! a device tensor for the device trunk. A trunk converts a buffer the other
//! side produced on first use, so either runs on any state.

use candle_core::{DType, Device, Tensor};

use super::config::Qwen4Config;
use super::deltanet::DeltaNetState;
use super::ngram::NgramContext;
use super::rope::PositionPlan;
use crate::error::{Error, Result};

/// Where a trunk keeps its sequences' tensor state between forwards.
#[derive(Debug, Clone)]
pub enum StateHome {
    Host,
    Device(Device),
}

/// One state tensor's F32 values.
#[derive(Debug, Clone)]
pub enum StateBuffer {
    Host(Vec<f32>),
    /// Flat F32 on the device. Never written in place: a forward replaces
    /// it, so a clone stays a snapshot.
    Device(Tensor),
}

fn host_values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?)
}

impl StateBuffer {
    pub fn zeros(len: usize) -> Self {
        Self::Host(vec![0.0; len])
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Device(tensor) => tensor.elem_count(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values on the host, downloaded once if they are on a device.
    pub fn host_mut(&mut self) -> Result<&mut Vec<f32>> {
        if let Self::Device(tensor) = self {
            let values = host_values(tensor)?;
            *self = Self::Host(values);
        }
        match self {
            Self::Host(values) => Ok(values),
            Self::Device(_) => Err(Error::InferenceError(
                "a Qwen4 state buffer stayed on the device".into(),
            )),
        }
    }

    /// A copy of the values on the host.
    pub fn to_host(&self) -> Result<Vec<f32>> {
        match self {
            Self::Host(values) => Ok(values.clone()),
            Self::Device(tensor) => host_values(tensor),
        }
    }

    /// The values as a flat F32 tensor on `device` (host values uploaded).
    pub fn tensor(&self, device: &Device) -> Result<Tensor> {
        Ok(match self {
            Self::Host(values) => Tensor::from_slice(values, values.len(), device)?,
            Self::Device(tensor) if tensor.device().same_device(device) => tensor.clone(),
            Self::Device(tensor) => tensor.to_device(device)?,
        })
    }

    /// Moves the values out, leaving an empty host buffer.
    pub fn take(&mut self) -> Self {
        std::mem::replace(self, Self::Host(Vec::new()))
    }
}

impl PartialEq for StateBuffer {
    fn eq(&self, other: &Self) -> bool {
        match (self.to_host(), other.to_host()) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4SequenceState {
    /// Tokens consumed so far (the KV length).
    pub position: usize,
    /// One per DeltaNet layer, in layer order.
    pub deltanet: Vec<DeltaNetState>,
    /// One per PLE layer: `[history, streams * hidden]`, oldest first.
    pub ple: Vec<StateBuffer>,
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
                .map(|_| StateBuffer::zeros(p.conv_history() * config.stream_width()))
                .collect(),
            ngram: NgramContext::start(p.context(), p.segment_token),
            positions,
            drained: false,
        }
    }

    /// A copy of everything but the tensor state, which is left empty.
    pub(crate) fn clone_without_tensors(&self) -> Self {
        Self {
            position: self.position,
            deltanet: Vec::new(),
            ple: Vec::new(),
            ngram: self.ngram.clone(),
            positions: self.positions.clone(),
            drained: self.drained,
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
            + self.ple.iter().map(StateBuffer::len).sum::<usize>()
    }
}

/// F32 values of one sequence's state for `config`, before it exists.
pub fn state_values(config: &Qwen4Config) -> usize {
    let d = &config.deltanet;
    config.deltanet_layer_count() * (d.state_values() + (d.conv_kernel - 1) * d.conv_channels())
        + config.ple.layers.len() * config.ple.conv_history() * config.stream_width()
}
