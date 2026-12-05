//! The projector: encoder frames to decoder embeddings.
//!
//! ```text
//! pad the window's 1,500 frames with zeros to 1,504 (a whole number of stacks)
//! stack 8 frames            [188, 10240]
//! ln_pre   (RMSNorm, gain)
//! linear_1                  [188, 4096]
//! SwiGLU: silu(second half) * first half   [188, 2048]
//! ln_mid   (RMSNorm, gain)
//! linear_2                  [188, 5376]
//! ```
//!
//! No biases. The reference gates on the **second** half of `linear_1`'s
//! output; `kernels::swiglu` gates on the first, so `linear_1`'s row halves
//! are swapped once at load and the kernel is used as it is. The result
//! enters the decoder unscaled (text embeddings are scaled by
//! `sqrt(hidden)`; audio embeddings are not).

use candle_core::{DType, Device, Tensor};

use super::checkpoint::{OmniCheckpoint, PROJECTOR_PREFIX};
use super::config::{OmniProjectorConfig, SovOmniConfig, PROJECTOR_NORM_EPS};
use super::encoder::linear;
use crate::error::{Error, Result};
use crate::kernels::{residual_norm, swiglu};

pub struct OmniProjector {
    config: OmniProjectorConfig,
    /// F32 gains.
    ln_pre: Tensor,
    ln_mid: Tensor,
    /// `[hidden, stacked]` with the gate rows first.
    linear_1: Tensor,
    linear_2: Tensor,
    resident_bytes: usize,
}

impl OmniProjector {
    pub fn load(
        checkpoint: &OmniCheckpoint,
        config: &SovOmniConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let p = PROJECTOR_PREFIX;
        let projector = config.projector;
        let mid = projector.mid();
        let stored = checkpoint.tensor(&format!("{p}.linear_1.weight"), device, dtype)?;
        // Stored rows are `[values; gates]`; the kernel wants the gates first.
        let linear_1 = Tensor::cat(
            &[&stored.narrow(0, mid, mid)?, &stored.narrow(0, 0, mid)?],
            0,
        )?
        .contiguous()?;
        drop(stored);
        let linear_2 = checkpoint.tensor(&format!("{p}.linear_2.weight"), device, dtype)?;
        let ln_pre = checkpoint.tensor(&format!("{p}.ln_pre.weight"), device, DType::F32)?;
        let ln_mid = checkpoint.tensor(&format!("{p}.ln_mid.weight"), device, DType::F32)?;
        let resident_bytes = (linear_1.elem_count() + linear_2.elem_count())
            * dtype.size_in_bytes()
            + (ln_pre.elem_count() + ln_mid.elem_count()) * 4;
        Ok(Self {
            config: projector,
            ln_pre,
            ln_mid,
            linear_1,
            linear_2,
            resident_bytes,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// `[windows, positions, width]` to audio embeddings
    /// `[windows, ceil(positions / stack), hidden]` in the input's dtype.
    pub fn forward(&self, encoded: &Tensor) -> Result<Tensor> {
        let (windows, frames, width) = encoded.dims3()?;
        if windows == 0 || frames == 0 {
            return Err(Error::InferenceError(
                "the projector was given no encoder frames".into(),
            ));
        }
        let stack = self.config.stack_factor;
        let padded = frames.div_ceil(stack) * stack;
        let encoded = if padded > frames {
            encoded.pad_with_zeros(1, 0, padded - frames)?
        } else {
            encoded.clone()
        };
        let tokens = padded / stack;
        let dtype = encoded.dtype();
        let eps = PROJECTOR_NORM_EPS as f32;
        let stacked = encoded
            .contiguous()?
            .reshape((windows * tokens, width * stack))?;
        let normed = residual_norm::rms_norm(&stacked, &self.ln_pre, eps, dtype)?;
        let packed = linear(&normed, &self.linear_1, None)?;
        let gated = swiglu::swiglu(&packed, dtype)?;
        let normed = residual_norm::rms_norm(&gated, &self.ln_mid, eps, dtype)?;
        let out = linear(&normed, &self.linear_2, None)?;
        let hidden = out.dim(1)?;
        Ok(out.reshape((windows, tokens, hidden))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gate_is_the_stored_second_half() {
        // stack 2 over width 1: two frames make one row of two values.
        let device = Device::Cpu;
        let config = OmniProjectorConfig {
            stack_factor: 2,
            hidden: 2,
        };
        // Stored linear_1: row 0 (values) reads frame 0, row 1 (gates) frame 1.
        let stored = Tensor::new(&[[1f32, 0.0], [0.0, 1.0]], &device).unwrap();
        let projector = OmniProjector {
            config,
            ln_pre: Tensor::ones(2, DType::F32, &device).unwrap(),
            ln_mid: Tensor::ones(1, DType::F32, &device).unwrap(),
            linear_1: Tensor::cat(
                &[
                    &stored.narrow(0, 1, 1).unwrap(),
                    &stored.narrow(0, 0, 1).unwrap(),
                ],
                0,
            )
            .unwrap(),
            linear_2: Tensor::new(&[[1f32]], &device).unwrap(),
            resident_bytes: 0,
        };
        // Three frames pad to four: two embeddings, the second from (c, 0).
        let frames = Tensor::new(&[[[3f32], [4.0], [2.0]]], &device).unwrap();
        let out = projector.forward(&frames).unwrap();
        assert_eq!(out.dims(), &[1, 2, 1]);
        let out = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // ln_pre of (3, 4): rms = sqrt(12.5). values = 3/rms, gates = 4/rms.
        let rms = (12.5f32 + 1e-6).sqrt();
        let (value, gate) = (3.0 / rms, 4.0 / rms);
        let gated = gate / (1.0 + (-gate).exp()) * value;
        // ln_mid over one value is its sign (times 1 / sqrt(1 + eps / x^2)).
        let expected = gated / (gated * gated + 1e-6).sqrt();
        assert!((out[0] - expected).abs() < 1e-5, "{} {expected}", out[0]);
        // (2, 0): gate 0 gives silu(0) * value = 0, and the norm of 0 is 0.
        assert_eq!(out[1], 0.0);
    }
}
