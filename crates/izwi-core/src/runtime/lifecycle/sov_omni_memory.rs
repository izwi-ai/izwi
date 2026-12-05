//! Load admission for SOV-Omni-1-Mini, priced from its config's census
//! before a weight is read (`sov_omni::residency`): 58.5 GiB of BF16 on
//! CUDA, the only backend it loads on. A load uploads one tensor at a time
//! from the mapped shards, so its transient is the largest tensor on the
//! host and again on the device. The CPU figure prices the F32 test
//! reference; nothing serves from it.

use std::path::Path;

use super::{model_resource_plan, ModelMemoryEstimate, ModelResourcePlan};
use crate::backends::BackendKind;
use crate::engine::{ResourceAmount, ResourceVector};
use crate::error::Result;
use crate::models::architectures::sov_omni::config::SovOmniConfig;
use crate::models::architectures::sov_omni::graphs::encoder_graph_device_bytes;
use crate::models::architectures::sov_omni::residency::{residency, OmniResidency};

pub(super) fn resource_plan(model_path: &Path, backend: BackendKind) -> Result<ModelResourcePlan> {
    let config = SovOmniConfig::load(model_path)?;
    let compute_bytes = match backend {
        BackendKind::Cuda => 2,
        BackendKind::Cpu | BackendKind::Metal => 4,
    };
    let priced = residency(&config, compute_bytes);
    tracing::info!(
        backend = ?backend,
        resident_bytes = priced.device_bytes,
        largest_tensor_bytes = priced.largest_tensor_bytes,
        "Priced SOV-Omni-1-Mini from its config"
    );
    plan_for(priced, backend, encoder_graph_device_bytes(backend))
}

fn plan_for(
    priced: OmniResidency,
    backend: BackendKind,
    graph_bytes: u64,
) -> Result<ModelResourcePlan> {
    let mut plan = model_resource_plan(
        backend,
        ModelMemoryEstimate {
            load_peak_bytes: priced
                .device_bytes
                .saturating_add(priced.largest_tensor_bytes),
            resident_bytes: priced.device_bytes,
        },
    );
    // The encoder's graphs allocate on their first batches: charged from
    // the load, pending until then, so state fitting cannot take the room
    // first.
    let graphs = ResourceVector {
        device_bytes: ResourceAmount::Known(graph_bytes),
        ..ResourceVector::zero()
    };
    plan.load_authorization = plan.load_authorization.checked_add(graphs)?;
    plan.resident_authorization = plan.resident_authorization.checked_add(graphs)?;
    plan.deferred_resident_authorization = graphs;
    if backend == BackendKind::Cuda {
        // The weights are read from the mapped shards a tensor at a time;
        // the host stages only the one in flight.
        plan.load_authorization.host_bytes = ResourceAmount::Known(priced.largest_tensor_bytes);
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
    fn cuda_holds_the_weights_on_the_device_and_stages_one_tensor() {
        let priced = OmniResidency {
            device_bytes: 1_000,
            largest_tensor_bytes: 100,
        };
        let cuda = plan_for(priced, BackendKind::Cuda, 64).unwrap();
        assert_eq!(known(cuda.resident_authorization.device_bytes), 1_064);
        assert_eq!(known(cuda.load_authorization.device_bytes), 1_164);
        assert_eq!(known(cuda.load_authorization.host_bytes), 100);
        assert_eq!(known(cuda.deferred_resident_authorization.device_bytes), 64);
        let cpu = plan_for(priced, BackendKind::Cpu, 0).unwrap();
        assert_eq!(known(cpu.resident_authorization.host_bytes), 1_000);
        assert_eq!(known(cpu.load_authorization.host_bytes), 1_100);
    }
}
