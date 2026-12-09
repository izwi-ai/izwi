//! A CUDA load's kernel checks. Each compares a fast kernel with its
//! reference on the device, at the trunk's geometry, before any request
//! uses it; a kernel that fails (or does not take the geometry) stays off and
//! the slower path it replaces serves, so a failed check costs speed, never
//! correctness.
//!
//! * **Row-invariant multi-row GEMV** (`kernels::cuda::row_gemv`): off, decode
//!   steps project one row at a time.
//! * **Fused gated residual** (`kernels::cuda::gated_residual`): off, each
//!   sublayer's stream mix and write-back run as tensor operators.
//! * **Fused sigmoid gates** (`kernels::cuda::sigmoid_gate`) against the
//!   tensor operators, bit for bit: off, the DeltaNet and QSA output gates
//!   and the MoE block's shared-expert sum run as four or five operators.
//! * **Chunked DeltaNet prefill** (`kernels::cuda::verify_chunked_deltanet`)
//!   against the sequential kernel: off, long spans run the per-token kernels.
//! * **Multi-row DeltaNet decode** (`kernels::cuda::gdn::decode_rows`) against
//!   the per-row launches on the first DeltaNet layer's weights, bit for bit:
//!   off, a decode step launches each sequence's row on its own.
//! * **Expert-major MoE decode** (`kernels::cuda::moe::fp8_moe_decode`) on the
//!   first layer's weights against the per-(row, slot) GEMVs, and every row's
//!   bits the same whatever its batch: off, a decode step runs the GEMVs.
//! * **Tensor-core grouped experts** (`kernels::cuda::moe::verify_grouped_mma`)
//!   against the warp kernels at the trunk's widths, kept by this load (the
//!   process-wide switch other families read is left alone): off, grouped
//!   spans run the warp kernels.

use candle_core::Device;
use serde::Serialize;

use super::super::config::Qwen4Config;
use super::deltanet::SequenceKernels;
use super::{DeviceMixer, DeviceTrunk};
use crate::kernels::cuda::moe::{self, GroupedKernel};

/// What each check found: `verified`, or why the kernel is off.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct KernelChecks {
    pub row_gemv: String,
    pub gated_residual: String,
    pub sigmoid_gates: String,
    pub chunked_deltanet: String,
    pub batched_deltanet: String,
    pub grouped_moe: String,
    pub moe_decode: String,
}

/// Any false value keeps the trunk's sigmoid gates on tensor operators.
pub const FUSED_GATES_ENV: &str = "IZWI_QWEN4_FUSED_GATES";

/// Any false value keeps a CUDA decode step's routed experts on one GEMV a
/// (row, slot).
pub const MOE_DECODE_ENV: &str = "IZWI_QWEN4_MOE_DECODE";

impl KernelChecks {
    /// Runs every check on `device` (CUDA) for `config`'s geometry.
    pub fn run(device: &Device, config: &Qwen4Config) -> Self {
        let off = |what: &str, err: String| {
            tracing::warn!("Qwen4 on CUDA: {what} failed its device check ({err}); it stays off");
            format!("off: {err}")
        };
        let row_gemv = match crate::kernels::cuda::row_gemv::verify_and_enable(device) {
            Ok(()) => "verified".to_string(),
            Err(err) => off("the row-invariant GEMV", err.to_string()),
        };
        let gated_residual = if !super::residual::fused_residual_requested() {
            format!("off: {} is off", super::residual::FUSED_RESIDUAL_ENV)
        } else {
            match crate::kernels::cuda::gated_residual::verify_and_enable(device) {
                Ok(()) => "verified".to_string(),
                Err(err) => off("the fused gated residual", err.to_string()),
            }
        };
        let sigmoid_gates = if !crate::env::flag_or(FUSED_GATES_ENV, true) {
            format!("off: {FUSED_GATES_ENV} is off")
        } else {
            match crate::kernels::cuda::sigmoid_gate::verify_and_enable(device) {
                Ok(()) => "verified".to_string(),
                Err(err) => off("the fused sigmoid gates", err.to_string()),
            }
        };
        let geo = config.deltanet;
        let chunked_deltanet =
            if !crate::kernels::cuda::chunked_deltanet_supported(geo.key_dim, geo.value_dim) {
                format!(
                    "off: heads of {} / {} are outside the chunked kernels",
                    geo.key_dim, geo.value_dim
                )
            } else {
                match crate::kernels::cuda::verify_chunked_deltanet(
                    device,
                    geo.value_heads,
                    geo.key_dim,
                    geo.value_dim,
                ) {
                    Ok(()) => "verified".to_string(),
                    Err(err) => off("the chunked DeltaNet prefill", err),
                }
            };
        let (hidden, width) = (config.hidden, config.expert_width);
        let grouped_moe = if !moe::grouped_supported(hidden, width, config.experts) {
            format!("off: widths {hidden} / {width} are outside the grouped kernels")
        } else {
            match moe::verify_grouped_mma(device, hidden, width) {
                Ok(()) => "verified".to_string(),
                Err(err) => off("the tensor-core grouped experts", err.to_string()),
            }
        };
        Self {
            row_gemv,
            gated_residual,
            sigmoid_gates,
            chunked_deltanet,
            batched_deltanet: String::new(),
            grouped_moe,
            moe_decode: String::new(),
        }
    }

    /// The checks that run on the loaded trunk's own layers.
    pub(super) fn run_on(&mut self, trunk: &DeviceTrunk) {
        self.batched_deltanet = batched_deltanet(trunk);
        self.moe_decode = moe_decode(trunk);
    }

    /// Switches the verified kernels on in `trunk`.
    pub(super) fn apply(&self, trunk: &mut DeviceTrunk) {
        let chunked = (self.chunked_deltanet == "verified").then_some(SequenceKernels::CUDA);
        let grouped = if self.grouped_moe == "verified" {
            GroupedKernel::TensorCore
        } else {
            GroupedKernel::Warp
        };
        for layer in &mut trunk.layers {
            layer.moe.set_grouped_kernel(grouped);
            layer.moe.set_decode(self.moe_decode == "verified");
            if let DeviceMixer::DeltaNet { net, .. } = &mut layer.mixer {
                net.set_chunked(chunked);
                net.set_batched(self.batched_deltanet == "verified");
            }
        }
    }
}

fn moe_decode(trunk: &DeviceTrunk) -> String {
    if !crate::env::flag_or(MOE_DECODE_ENV, true) {
        return format!("off: {MOE_DECODE_ENV} is off");
    }
    let Some(moe) = trunk
        .layers
        .iter()
        .map(|layer| &layer.moe)
        .find(|moe| moe.decode_supported())
    else {
        return "off: no layer's experts are within the decode kernels".to_string();
    };
    match moe.verify_decode() {
        Ok(()) => "verified".to_string(),
        Err(err) => {
            tracing::warn!(
                "Qwen4 on CUDA: the expert-major MoE decode failed its device check ({err}); it stays off"
            );
            format!("off: {err}")
        }
    }
}

fn batched_deltanet(trunk: &DeviceTrunk) -> String {
    if !super::deltanet::batched_requested() {
        return format!("off: {} is off", super::deltanet::BATCHED_DELTANET_ENV);
    }
    let Some(net) = trunk.layers.iter().find_map(|layer| match &layer.mixer {
        DeviceMixer::DeltaNet { net, .. } if net.is_fused() => Some(net),
        _ => None,
    }) else {
        return "off: no DeltaNet layer runs the fused kernels".to_string();
    };
    #[cfg(feature = "cuda")]
    {
        match net.verify_batched(trunk.config.hidden) {
            Ok(()) => "verified".to_string(),
            Err(err) => {
                tracing::warn!(
                    "Qwen4 on CUDA: the multi-row DeltaNet decode failed its device check ({err}); it stays off"
                );
                format!("off: {err}")
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = net;
        "off: built without CUDA".to_string()
    }
}
