//! Load admission for Qwen4, priced from the tensor census before a weight
//! is read (`qwen4::memory::Qwen4Footprint`).
//!
//! The trunk runs on the host on every backend: its weights are host
//! memory (unified memory on Metal), the token embeddings and n-gram tables
//! are read from the mapped files, and the engine's state (paged keys,
//! values and index keys; recurrent and convolution tensors) lives on the
//! backend's device, priced by the engine per token and per sequence.

use std::path::Path;

use super::{model_resource_plan, ModelMemoryEstimate, ModelResourcePlan};
use crate::backends::BackendKind;
use crate::engine::{ResourceAmount, ResourceVector};
use crate::error::Result;
use crate::models::architectures::qwen4::cache::state_bytes_per_sequence;
use crate::models::architectures::qwen4::config::Qwen4Config;
use crate::models::architectures::qwen4::memory::Qwen4Footprint;

pub(super) fn resource_plan(model_path: &Path, backend: BackendKind) -> Result<ModelResourcePlan> {
    plan_for(Qwen4Footprint::load(model_path)?, backend)
}

/// The recurrent and convolution state one sequence holds.
pub(super) fn per_sequence_state_bytes(model_path: &Path) -> Result<u64> {
    Ok(state_bytes_per_sequence(&Qwen4Config::load(model_path)?))
}

fn plan_for(footprint: Qwen4Footprint, backend: BackendKind) -> Result<ModelResourcePlan> {
    tracing::info!(
        backend = ?backend,
        resident_bytes = footprint.resident_bytes,
        mapped_bytes = footprint.mapped_bytes,
        load_peak_bytes = footprint.load_peak_bytes(),
        "Priced Qwen4 from its tensor census"
    );
    let mut plan = model_resource_plan(
        backend,
        ModelMemoryEstimate {
            load_peak_bytes: footprint.load_peak_bytes(),
            resident_bytes: footprint.resident_bytes,
        },
    );
    if backend == BackendKind::Cuda {
        // The weights stay on the host; the device holds only the engine's
        // state, which the engine prices itself.
        plan.load_authorization = ResourceVector {
            host_bytes: ResourceAmount::Known(footprint.load_peak_bytes()),
            ..ResourceVector::zero()
        };
        plan.resident_authorization = ResourceVector {
            host_bytes: ResourceAmount::Known(footprint.resident_bytes),
            ..ResourceVector::zero()
        };
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(amount: ResourceAmount) -> u64 {
        match amount {
            ResourceAmount::Known(bytes) => bytes,
            other => panic!("unpriced amount {other:?}"),
        }
    }

    #[test]
    fn the_weights_are_charged_to_host_memory_on_every_backend() {
        let footprint = Qwen4Footprint {
            resident_bytes: 1_000,
            mapped_bytes: 500,
            transient_bytes: 100,
        };
        let cpu = plan_for(footprint, BackendKind::Cpu).unwrap();
        assert_eq!(known(cpu.resident_authorization.host_bytes), 1_000);
        assert_eq!(known(cpu.load_authorization.host_bytes), 1_100);
        let metal = plan_for(footprint, BackendKind::Metal).unwrap();
        assert_eq!(known(metal.resident_authorization.unified_bytes), 1_000);
        assert_eq!(known(metal.load_authorization.unified_bytes), 1_100);
        let cuda = plan_for(footprint, BackendKind::Cuda).unwrap();
        assert_eq!(known(cuda.resident_authorization.host_bytes), 1_000);
        assert_eq!(known(cuda.load_authorization.host_bytes), 1_100);
        assert_eq!(known(cuda.resident_authorization.device_bytes), 0);
    }

    #[test]
    fn the_synthetic_checkpoint_prices_its_own_geometry() {
        let dir = crate::models::architectures::qwen4::synthetic::checkpoint_dir();
        let plan = resource_plan(&dir.0, BackendKind::Cpu).unwrap();
        assert!(known(plan.resident_authorization.host_bytes) > 0);
        assert!(per_sequence_state_bytes(&dir.0).unwrap() > 0);
    }
}
