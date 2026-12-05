//! The text trunk a load serves from: the device trunk on Metal and on CUDA
//! SM80+ ([`DeviceForms::for_device`]), the host trunk everywhere else or
//! when the device trunk is turned off.

use candle_core::{DType, Device, Tensor};

use super::checkpoint::Qwen4Checkpoint;
use super::config::Qwen4Config;
use super::device::{DeviceForms, DeviceTrunk};
use super::linear::KernelPhase;
use super::state::StateHome;
use super::trunk::{Qwen4CpuPrecision, Qwen4Trunk, Segment};
use crate::error::Result;
use crate::models::shared::attention::physical::PhysicalPagedKvCache;

/// Which logits a forward returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    None,
    /// Each segment's last row.
    Last,
}

pub enum Qwen4Text {
    Host(Qwen4Trunk),
    Device(DeviceTrunk),
}

impl Qwen4Text {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        device: &Device,
        precision: Qwen4CpuPrecision,
    ) -> Result<Self> {
        Ok(match DeviceForms::for_device(device) {
            Some(forms) => Self::Device(DeviceTrunk::load(checkpoint, config, device, forms)?),
            None => Self::Host(Qwen4Trunk::load(checkpoint, config, precision)?),
        })
    }

    /// Where the trunk keeps a sequence's tensor state between quanta.
    pub fn state_home(&self) -> StateHome {
        match self {
            Self::Host(_) => StateHome::Host,
            Self::Device(trunk) => StateHome::Device(trunk.device().clone()),
        }
    }

    pub fn vocab(&self) -> usize {
        match self {
            Self::Host(trunk) => trunk.vocab(),
            Self::Device(trunk) => trunk.vocab(),
        }
    }

    /// The token embeddings of `tokens`, `[n, hidden]` F32 on the host.
    pub fn embed_rows(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self {
            Self::Host(trunk) => trunk.embed_rows(tokens),
            Self::Device(trunk) => trunk.embed_rows(tokens),
        }
    }

    /// Where a vision tower beside this trunk runs and its dtype: on the
    /// device trunk's GPU in its 16-bit dtype, on the host in F32.
    pub fn vision_placement(&self) -> (Device, DType) {
        match self {
            Self::Host(_) => (Device::Cpu, DType::F32),
            Self::Device(trunk) => (trunk.device().clone(), trunk.forms().dtype),
        }
    }

    pub fn validate_cache(&self, cache: &PhysicalPagedKvCache) -> Result<()> {
        match self {
            Self::Host(trunk) => trunk.validate_cache(cache),
            Self::Device(trunk) => trunk.validate_cache(cache),
        }
    }

    /// The weights' storage: the CPU precision, or the device dtype.
    pub fn compute_dtype(&self) -> String {
        match self {
            Self::Host(trunk) => format!("{:?}", trunk.precision()),
            Self::Device(trunk) => format!("{:?}", trunk.forms().dtype),
        }
        .to_ascii_lowercase()
    }

    /// `(host, device)` bytes of the weights (the mapped tables aside).
    pub fn weight_bytes(&self) -> (usize, usize) {
        match self {
            Self::Host(trunk) => (trunk.resident_bytes(), 0),
            Self::Device(trunk) => (0, trunk.bytes()),
        }
    }

    pub fn diagnostics(&self) -> serde_json::Value {
        let (kind, mut value) = match self {
            Self::Host(trunk) => ("host", trunk.diagnostics()),
            Self::Device(trunk) => ("device", trunk.diagnostics()),
        };
        value["kind"] = kind.into();
        value
    }

    /// Runs `segments` and returns the logits `logits` asks for, `[m,
    /// vocab]` F32 on the CPU.
    pub fn forward(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        logits: Logits,
    ) -> Result<Option<Tensor>> {
        let lasts = segments
            .iter()
            .scan(0usize, |end, s| {
                *end += s.tokens.len();
                Some(*end - 1)
            })
            .collect::<Vec<_>>();
        match self {
            Self::Host(trunk) => {
                let hidden = trunk.forward(segments, phase, None)?;
                if logits == Logits::None {
                    return Ok(None);
                }
                let h = trunk.config().hidden;
                let rows = lasts
                    .iter()
                    .flat_map(|row| hidden[row * h..(row + 1) * h].iter().copied())
                    .collect::<Vec<_>>();
                let values = trunk.logits(&rows, lasts.len(), phase)?;
                let width = values.len() / lasts.len();
                Ok(Some(Tensor::from_vec(
                    values,
                    (lasts.len(), width),
                    &Device::Cpu,
                )?))
            }
            Self::Device(trunk) => {
                let hidden = trunk.forward(segments, phase)?;
                if logits == Logits::None {
                    return Ok(None);
                }
                let rows = if lasts.len() == hidden.dim(0)? {
                    hidden
                } else {
                    let picks = lasts.iter().map(|&row| row as u32).collect::<Vec<_>>();
                    let picks = Tensor::from_vec(picks, lasts.len(), hidden.device())?;
                    hidden.index_select(&picks, 0)?
                };
                Ok(Some(trunk.logits(&rows, phase)?.to_device(&Device::Cpu)?))
            }
        }
    }
}
