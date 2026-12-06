//! The text trunk a load serves from: the device trunk on Metal and on CUDA
//! SM80+ ([`DeviceForms::for_device`]), the host trunk everywhere else or
//! when the device trunk is turned off.

use candle_core::{DType, Device, Tensor};

use super::checkpoint::Qwen4Checkpoint;
use super::config::Qwen4Config;
use super::device::{DeviceForms, DeviceTrunk};
use super::linear::KernelPhase;
use super::rope::Qwen4Rope;
use super::state::StateHome;
use super::trunk::{self, OpenPass, Qwen4CpuPrecision, Qwen4Trunk, Segment};
use crate::error::Result;
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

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

/// A forward of either trunk left open: its appends written, nothing
/// committed (see [`trunk::OpenPass`]).
pub enum TextPass {
    Host(OpenPass<Vec<f32>>),
    Device(OpenPass<Tensor>),
}

impl TextPass {
    pub(crate) fn prepared_mut(&mut self) -> &mut [PreparedPhysicalPagedStep] {
        match self {
            Self::Host(pass) => pass.prepared_mut(),
            Self::Device(pass) => pass.prepared_mut(),
        }
    }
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

    pub fn rope(&self) -> &Qwen4Rope {
        match self {
            Self::Host(trunk) => trunk.rope(),
            Self::Device(trunk) => trunk.rope(),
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
        self.run_open(segments, phase, false, |_, pass| {
            let out = match logits {
                Logits::None => None,
                Logits::Last => Some(self.pass_logits(pass, &lasts, phase)?),
            };
            Ok((out, None))
        })
    }

    /// Runs `segments` without committing them (see [`trunk::OpenPass`]).
    pub fn open(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        record: bool,
    ) -> Result<TextPass> {
        Ok(match self {
            Self::Host(trunk) => TextPass::Host(trunk.open(segments, phase, record)?),
            Self::Device(trunk) => TextPass::Device(trunk.open(segments, phase, record)?),
        })
    }

    /// Opens a pass, gives it to `body`, then commits what `body` keeps
    /// (every segment whole, or a prefix of its one recorded segment's
    /// rows); a failed body drops the pass.
    pub fn run_open<T>(
        &self,
        segments: &mut [Segment<'_>],
        phase: KernelPhase,
        record: bool,
        body: impl FnOnce(&[Segment<'_>], &mut TextPass) -> Result<(T, Option<usize>)>,
    ) -> Result<T> {
        let mut pass = self.open(segments, phase, record)?;
        match body(segments, &mut pass) {
            Ok((out, kept)) => {
                match pass {
                    TextPass::Host(pass) => trunk::close(segments, pass, kept)?,
                    TextPass::Device(pass) => trunk::close(segments, pass, kept)?,
                }
                Ok(out)
            }
            Err(err) => {
                match pass {
                    TextPass::Host(pass) => trunk::abort(segments, pass),
                    TextPass::Device(pass) => trunk::abort(segments, pass),
                }
                Err(err)
            }
        }
    }

    /// Logits `[rows.len(), vocab]` F32 on the CPU of a pass's hidden rows
    /// `rows`.
    pub fn pass_logits(
        &self,
        pass: &TextPass,
        rows: &[usize],
        phase: KernelPhase,
    ) -> Result<Tensor> {
        match (self, pass) {
            (Self::Host(trunk), TextPass::Host(pass)) => {
                let h = trunk.config().hidden;
                let picked = rows
                    .iter()
                    .flat_map(|row| pass.hidden[row * h..(row + 1) * h].iter().copied())
                    .collect::<Vec<_>>();
                let values = trunk.logits(&picked, rows.len(), phase)?;
                let width = values.len() / rows.len().max(1);
                Ok(Tensor::from_vec(values, (rows.len(), width), &Device::Cpu)?)
            }
            (Self::Device(trunk), TextPass::Device(pass)) => {
                let hidden = &pass.hidden;
                let picked = if rows.len() == hidden.dim(0)?
                    && rows.iter().enumerate().all(|(i, row)| i == *row)
                {
                    hidden.clone()
                } else {
                    DeviceTrunk::pick_rows(hidden, rows)?
                };
                Ok(trunk.logits(&picked, phase)?.to_device(&Device::Cpu)?)
            }
            _ => Err(crate::error::Error::InferenceError(
                "a Qwen4 pass belongs to the other trunk".into(),
            )),
        }
    }
}
