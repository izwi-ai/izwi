//! The dense feed-forward block: `down(gelu_tanh(gate(x)) * up(x))`, no
//! biases, 21,504 wide over a 5,376-wide residual.
//!
//! The gate and up weights are one matrix (`[gate; up]` rows), so a step
//! runs one product for both. Where the fused kernel is on (CUDA, after its
//! load-time check) the activation and the product of the halves are one
//! launch over the packed result (`kernels::gelu_gate`); elsewhere they are
//! composed.

use candle_core::{DType, Device, Tensor};

use super::super::checkpoint::{OmniCheckpoint, DECODER_PREFIX};
use super::super::config::SovOmniConfig;
use super::super::encoder::linear;
use crate::error::Result;
use crate::kernels::gelu_gate;

pub struct OmniMlp {
    width: usize,
    /// `[2 * width, hidden]`: the gate rows, then the up rows.
    gate_up: Tensor,
    /// `[hidden, width]`.
    down: Tensor,
    resident_bytes: usize,
}

impl OmniMlp {
    pub fn load(
        checkpoint: &OmniCheckpoint,
        config: &SovOmniConfig,
        layer: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let m = format!("{DECODER_PREFIX}.layers.{layer}.mlp");
        let weight = |name: &str| checkpoint.tensor(&format!("{m}.{name}.weight"), device, dtype);
        let parts = [weight("gate_proj")?, weight("up_proj")?];
        let gate_up = Tensor::cat(&parts, 0)?;
        drop(parts);
        let down = weight("down_proj")?;
        let resident_bytes = (gate_up.elem_count() + down.elem_count()) * dtype.size_in_bytes();
        Ok(Self {
            width: config.decoder.mlp_width,
            gate_up,
            down,
            resident_bytes,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// `x [n, hidden]` (already normalized) to `[n, hidden]`. With `fused`,
    /// the activation and the gate product run as one launch.
    pub fn forward(&self, x: &Tensor, fused: bool) -> Result<Tensor> {
        let packed = linear(x, &self.gate_up, None)?;
        let gated = if fused {
            gelu_gate::gelu_gate(&packed, packed.dtype())?
        } else {
            self.gate_eager(&packed)?
        };
        linear(&gated, &self.down, None)
    }

    /// The composed activation: `gelu_tanh(gate) * up` in the compute dtype.
    fn gate_eager(&self, packed: &Tensor) -> Result<Tensor> {
        let gate = packed.narrow(1, 0, self.width)?.gelu()?;
        let up = packed.narrow(1, self.width, self.width)?;
        Ok((gate * up)?)
    }

    /// The relative difference between the fused and the composed
    /// activation over `rows` probe rows (the load-time check).
    pub fn check_fused(&self, rows: usize) -> Result<f64> {
        let device = self.gate_up.device();
        let packed = crate::kernels::numeric_check::xorshift_tensor(
            &[rows, 2 * self.width],
            23,
            4.0,
            device,
        )?
        .to_dtype(self.gate_up.dtype())?;
        let host = |t: &Tensor| -> Result<Vec<f32>> {
            Ok(t.to_dtype(DType::F32)?
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?)
        };
        let fused = host(&gelu_gate::gelu_gate(&packed, packed.dtype())?)?;
        let eager = host(&self.gate_eager(&packed)?)?;
        Ok(crate::kernels::numeric_check::relative_l2(&fused, &eager))
    }
}
