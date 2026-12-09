//! The sparse MoE block on the device.
//!
//! Routed experts stay FP8 with their F32 128x128 block scales, stacked per
//! layer (`w13` `[experts, 2 * width, hidden]` gate rows then up rows, `w2`
//! `[experts, hidden, width]`), and run through the shared device-routed
//! kernels (`kernels::cuda::moe`, CUDA and Metal): softmax routing with the
//! top-k renormalised and ties to the lower expert, the gate+up GEMVs with
//! the SwiGLU epilogue, and the down GEMVs with the weighted combine in F32.
//! A step runs one GEMV per (row, slot), so a row does not depend on its
//! batch, or on CUDA, once a load's check has passed them on the trunk's own
//! weights, the expert-major decode kernels, which read each routed expert
//! once for all its rows and keep every row's bits whatever its batch; a
//! long span runs the expert-major grouped kernels.
//!
//! A geometry the kernels do not take (widths that are not multiples of the
//! 128 block, the test fixtures) runs the dequantized experts row by row,
//! adding them in expert order as the host does.

use candle_core::{DType, Device, Tensor};

use super::super::checkpoint::{expert_module, Qwen4Checkpoint};
use super::super::config::Qwen4Config;
use super::super::linear::KernelPhase;
use super::linear::DeviceLinear;
use crate::error::{Error, Result};
use crate::kernels::cuda::moe::{self as fused, GroupedKernel, RouteSpec, SharedSlot};
use crate::kernels::swiglu::swiglu;

enum Experts {
    Fp8 {
        w13: Tensor,
        s13: Tensor,
        w2: Tensor,
        s2: Tensor,
    },
    /// `(gate+up [2 * width, hidden], down [hidden, width])` per expert.
    Dense(Vec<(DeviceLinear, DeviceLinear)>),
}

pub struct DeviceMoe {
    /// `[experts, hidden]` F32.
    router: DeviceLinear,
    experts: Experts,
    /// `[2 * shared_width, hidden]`: gate rows, then up rows.
    shared_gate_up: DeviceLinear,
    shared_down: DeviceLinear,
    /// `[1, hidden]` F32.
    shared_gate: DeviceLinear,
    spec: RouteSpec,
    /// Which CUDA kernels a grouped span runs: the load's verdict.
    grouped: GroupedKernel,
    /// Whether a decode step runs the expert-major decode kernels: the
    /// load's verdict.
    decode: bool,
    hidden: usize,
    width: usize,
    dtype: DType,
}

/// Whether the fused kernels take this layer on `device` in `dtype`.
pub fn fused_supported(config: &Qwen4Config, device: &Device, dtype: DType) -> bool {
    config.fp8_block == (128, 128)
        && fused::supported(
            device,
            dtype,
            config.hidden,
            config.expert_width,
            config.experts_per_token,
        )
}

/// Whether the shared router kernel takes `dtype` activations on `device`
/// (16-bit on the GPUs; anything on the CPU reference).
fn fused_router(device: &Device, dtype: DType) -> bool {
    match device {
        Device::Cpu => true,
        Device::Metal(_) => dtype == DType::F16,
        Device::Cuda(_) => matches!(dtype, DType::F16 | DType::BF16),
    }
}

impl DeviceMoe {
    pub fn load(
        checkpoint: &Qwen4Checkpoint,
        config: &Qwen4Config,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let (h, i, si, e) = (
            config.hidden,
            config.expert_width,
            config.shared_width,
            config.experts,
        );
        let experts = if fused_supported(config, device, dtype) {
            let mut w13 = Vec::with_capacity(e * 2 * i * h);
            let mut s13 = Vec::new();
            let mut w2 = Vec::with_capacity(e * h * i);
            let mut s2 = Vec::new();
            for expert in 0..e {
                let block = |proj: &str, rows: usize, cols: usize| {
                    checkpoint.fp8_block(&expert_module(prefix, expert, proj), rows, cols)
                };
                for proj in ["gate_proj", "up_proj"] {
                    let b = block(proj, i, h)?;
                    w13.extend_from_slice(b.codes);
                    s13.extend_from_slice(&b.scales);
                }
                let b = block("down_proj", h, i)?;
                w2.extend_from_slice(b.codes);
                s2.extend_from_slice(&b.scales);
            }
            Experts::Fp8 {
                w13: Tensor::from_vec(w13, (e, 2 * i, h), device)?,
                s13: Tensor::from_vec(s13, (e, 2 * i / 128, h / 128), device)?,
                w2: Tensor::from_vec(w2, (e, h, i), device)?,
                s2: Tensor::from_vec(s2, (e, h / 128, i / 128), device)?,
            }
        } else {
            Experts::Dense(
                (0..e)
                    .map(|expert| {
                        let block = |proj: &str, rows: usize, cols: usize| {
                            checkpoint
                                .fp8_block(&expert_module(prefix, expert, proj), rows, cols)
                                .map(|b| b.dequantized())
                        };
                        let mut gate_up = block("gate_proj", i, h)?;
                        gate_up.extend(block("up_proj", i, h)?);
                        Ok((
                            DeviceLinear::from_host(gate_up, 2 * i, h, device, dtype)?,
                            DeviceLinear::from_host(
                                block("down_proj", h, i)?,
                                h,
                                i,
                                device,
                                dtype,
                            )?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        };
        let m = format!("{prefix}.mlp");
        Ok(Self {
            router: DeviceLinear::from_host(
                checkpoint.host_f32(&format!("{m}.gate.weight"), &[e, h])?,
                e,
                h,
                device,
                DType::F32,
            )?,
            experts,
            shared_gate_up: DeviceLinear::stacked(
                checkpoint,
                &[
                    (&format!("{m}.shared_expert.gate_proj.weight"), si),
                    (&format!("{m}.shared_expert.up_proj.weight"), si),
                ],
                h,
                device,
                dtype,
            )?,
            shared_down: DeviceLinear::stacked(
                checkpoint,
                &[(&format!("{m}.shared_expert.down_proj.weight"), h)],
                si,
                device,
                dtype,
            )?,
            shared_gate: DeviceLinear::from_host(
                checkpoint.host_f32(&format!("{m}.shared_expert_gate.weight"), &[1, h])?,
                1,
                h,
                device,
                DType::F32,
            )?,
            spec: RouteSpec {
                num_experts: e,
                top_k: config.experts_per_token,
                shared: SharedSlot::None,
                shared_slot_id: 0,
                norm_topk: config.norm_topk_prob,
            },
            grouped: GroupedKernel::Warp,
            decode: false,
            hidden: h,
            width: i,
            dtype,
        })
    }

    pub fn is_fused(&self) -> bool {
        matches!(self.experts, Experts::Fp8 { .. })
    }

    /// Whether a long span runs the grouped expert kernels.
    pub fn groups_spans(&self) -> bool {
        self.is_fused() && fused::grouped_supported(self.hidden, self.width, self.spec.num_experts)
    }

    /// The CUDA kernels grouped spans run (the warp kernels until a load's
    /// check has passed the tensor-core tiles at this layer's widths).
    pub fn set_grouped_kernel(&mut self, kernel: GroupedKernel) {
        self.grouped = kernel;
    }

    /// Whether the expert-major decode kernels take this layer.
    pub fn decode_supported(&self) -> bool {
        self.is_fused() && fused::decode_supported(self.hidden, self.width, self.spec.num_experts)
    }

    /// Lets decode steps run the expert-major decode kernels (a load's check
    /// has passed them on this trunk's weights).
    pub fn set_decode(&mut self, on: bool) {
        self.decode = on && self.decode_supported();
    }

    pub fn decodes_expert_major(&self) -> bool {
        self.decode
    }

    /// The expert-major decode kernels on this layer's weights: 32 xorshift
    /// rows routed by the layer's own router, held to the per-(row, slot)
    /// GEMVs within BF16 rounding, and every row's bits the same alone, in
    /// a few rows and among all 32, so a row does not depend on its batch.
    pub fn verify_decode(&self) -> Result<()> {
        use crate::kernels::numeric_check::xorshift_values;
        let Experts::Fp8 { w13, s13, w2, s2 } = &self.experts else {
            return Err(Error::InferenceError("the layer has no FP8 experts".into()));
        };
        let rows = fused::DECODE_MAX_TOKENS;
        let device = w13.device();
        let x = Tensor::from_vec(
            xorshift_values(rows * self.hidden, 0x4D0E, 1.0),
            (rows, self.hidden),
            device,
        )?
        .to_dtype(self.dtype)?;
        let logits = fused::router_logits(&x, self.router.weight())?;
        let routing = fused::route(&logits, &self.spec)?;
        let slots = self.spec.slots();
        let host = |t: &Tensor| -> Result<Vec<f32>> {
            Ok(t.to_dtype(DType::F32)?
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?)
        };
        let all = host(&fused::fp8_moe_decode(
            &x, &routing, slots, w13, s13, w2, s2,
        )?)?;
        let act = fused::fp8_gate_up(&x, &routing, slots, w13, s13)?;
        let pairs = host(&fused::fp8_down(&act, &routing, slots, w2, s2)?)?;
        let peak = pairs.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        for (i, (a, e)) in all.iter().zip(&pairs).enumerate() {
            if !a.is_finite() || (a - e).abs() > 3e-2 * peak {
                return Err(Error::InferenceError(format!(
                    "expert-major decode at {i}: {a} vs the per-pair kernels' {e}"
                )));
            }
        }
        for (first, count) in [(0usize, 1usize), (0, 5), (7, 13), (rows - 1, 1)] {
            let part = host(&fused::fp8_moe_decode(
                &x.narrow(0, first, count)?.contiguous()?,
                &routing.narrow(0, first, count)?.contiguous()?,
                slots,
                w13,
                s13,
                w2,
                s2,
            )?)?;
            let want = &all[first * self.hidden..(first + count) * self.hidden];
            if part.len() != want.len()
                || part
                    .iter()
                    .zip(want)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(Error::InferenceError(format!(
                    "expert-major decode: rows {first}..{} change bits with their batch",
                    first + count
                )));
            }
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        let tensor = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        let experts = match &self.experts {
            Experts::Fp8 { w13, s13, w2, s2 } => {
                tensor(w13) + tensor(s13) + tensor(w2) + tensor(s2)
            }
            Experts::Dense(experts) => experts.iter().map(|(a, b)| a.bytes() + b.bytes()).sum(),
        };
        experts
            + self.router.bytes()
            + self.shared_gate_up.bytes()
            + self.shared_down.bytes()
            + self.shared_gate.bytes()
    }

    /// The block's output `[n, hidden]` F32 for the rows `x` (`[n, hidden]`
    /// in the trunk's dtype).
    pub fn forward(&self, x: &Tensor, phase: KernelPhase) -> Result<Tensor> {
        let (n, hidden) = x.dims2()?;
        if hidden != self.hidden {
            return Err(Error::InferenceError(format!(
                "the Qwen4 MoE block got rows of {hidden}, expected {}",
                self.hidden
            )));
        }
        let x = x.to_dtype(self.dtype)?.contiguous()?;
        let logits = if !fused_router(x.device(), self.dtype) {
            self.router.forward(&x, phase, DType::F32)?
        } else if phase == KernelPhase::Step && x.device().is_cpu() && n > 1 {
            // The router's CPU reference is one matmul over the rows; a CPU
            // step routes each row alone so it stays row-invariant (the
            // device kernels are per row).
            let rows = (0..n)
                .map(|row| fused::router_logits(&x.narrow(0, row, 1)?, self.router.weight()))
                .collect::<candle_core::Result<Vec<_>>>()?;
            Tensor::cat(&rows, 0)?
        } else {
            fused::router_logits(&x, self.router.weight())?
        };
        let routing = fused::route(&logits, &self.spec)?;
        let slots = self.spec.slots();
        let routed = match &self.experts {
            Experts::Fp8 { w13, s13, w2, s2 } => {
                let grouped = phase == KernelPhase::Span
                    && n >= fused::GROUPED_MIN_TOKENS
                    && self.groups_spans();
                if grouped {
                    fused::fp8_moe_grouped_with(
                        &x,
                        &routing,
                        slots,
                        w13,
                        s13,
                        w2,
                        s2,
                        self.grouped,
                    )?
                } else if phase == KernelPhase::Step && self.decode && n <= fused::DECODE_MAX_TOKENS
                {
                    fused::fp8_moe_decode(&x, &routing, slots, w13, s13, w2, s2)?
                } else {
                    let act = fused::fp8_gate_up(&x, &routing, slots, w13, s13)?;
                    fused::fp8_down(&act, &routing, slots, w2, s2)?
                }
            }
            Experts::Dense(experts) => self.dense_routed(experts, &x, &routing)?,
        };
        let shared = self.shared_down.forward(
            &swiglu(
                &self.shared_gate_up.forward(&x, phase, self.dtype)?,
                self.dtype,
            )?,
            phase,
            DType::F32,
        )?;
        let gate = self.shared_gate.forward(&x, phase, DType::F32)?;
        // routed + shared * sigmoid(gate), in F32.
        Ok(crate::kernels::cuda::sigmoid_gate::gated_add(
            &routed, &shared, &gate,
        )?)
    }

    /// The routed sum of each row through the dequantized experts, in expert
    /// order.
    fn dense_routed(
        &self,
        experts: &[(DeviceLinear, DeviceLinear)],
        x: &Tensor,
        routing: &Tensor,
    ) -> Result<Tensor> {
        let slots = self.spec.slots();
        let table = routing.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
        let rows = table
            .iter()
            .enumerate()
            .map(|(row, route)| {
                let mut picks = (0..slots)
                    .map(|slot| (route[slot] as usize, route[slots + slot]))
                    .collect::<Vec<_>>();
                picks.sort_by_key(|(expert, _)| *expert);
                let input = x.narrow(0, row, 1)?;
                let mut sum = Tensor::zeros((1, self.hidden), DType::F32, x.device())?;
                for (expert, weight) in picks {
                    let (gate_up, down) = experts.get(expert).ok_or_else(|| {
                        Error::InferenceError(format!("the router picked expert {expert}"))
                    })?;
                    let act = swiglu(
                        &gate_up.forward(&input, KernelPhase::Step, self.dtype)?,
                        self.dtype,
                    )?;
                    let y = down.forward(&act, KernelPhase::Step, DType::F32)?;
                    sum = (sum + (y * weight as f64)?)?;
                }
                Ok(sum)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&rows, 0)?)
    }
}
