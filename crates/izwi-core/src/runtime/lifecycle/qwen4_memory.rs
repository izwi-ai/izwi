//! Load admission for Qwen4, priced from the tensor census before a weight
//! is read (`qwen4::memory::Qwen4Footprint`).
//!
//! The plan follows the trunk the load picks (`DeviceForms::for_device`).
//! On the CPU, CUDA before SM80, or with the device trunk turned off, the
//! trunk runs on the host: its weights are host memory (unified memory on
//! Metal). On Metal and CUDA SM80+ the device trunk holds them on the device
//! (unified memory on Metal), staging each tensor through host memory while
//! it loads. The vision tower sits with the trunk's weights and is charged
//! with them from the start, though it loads on the first image. The token
//! embeddings and n-gram tables are read from the mapped files: every token
//! reads rows scattered over the whole table, so serving needs the tables in
//! the page cache. On the CPU and Metal, where the weights share that memory,
//! the plan charges the tables whole, and a machine that cannot hold both is
//! refused at load instead of paging on every token; a CUDA load keeps its
//! host charge as it was. The engine's state (paged keys, values and index keys; recurrent and
//! convolution tensors) lives on the backend's device, priced by the engine
//! per token and per sequence.

use std::path::Path;

use super::{model_resource_plan, ModelMemoryEstimate, ModelResourcePlan};
use crate::backends::{BackendKind, DeviceProfile};
use crate::engine::{ResourceAmount, ResourceVector};
use crate::error::Result;
use crate::models::architectures::qwen4::cache::state_bytes_per_sequence;
use crate::models::architectures::qwen4::device::DeviceForms;
use crate::models::architectures::qwen4::draft::served_config;
use crate::models::architectures::qwen4::memory::Qwen4Footprint;

/// The plan of a load on `device`, for the trunk the load picks there.
pub(super) fn resource_plan(
    model_path: &Path,
    device: &DeviceProfile,
) -> Result<ModelResourcePlan> {
    let backend = BackendKind::from(device.kind);
    if DeviceForms::for_device(&device.device).is_some() {
        let config = served_config(model_path)?;
        return device_plan_for(Qwen4Footprint::on_device(&config)?, backend);
    }
    plan_for(Qwen4Footprint::load(model_path)?, backend)
}

/// The mapped tables' charge on `backend`: whole on the CPU and Metal, whose
/// page cache competes with the weights; none on CUDA.
fn mapped_charge(footprint: &Qwen4Footprint, backend: BackendKind) -> u64 {
    match backend {
        BackendKind::Cpu | BackendKind::Metal => footprint.mapped_bytes,
        BackendKind::Cuda => 0,
    }
}

/// The device trunk's plan: the weights on the device, one layer staged on
/// the host while loading.
fn device_plan_for(footprint: Qwen4Footprint, backend: BackendKind) -> Result<ModelResourcePlan> {
    let mapped = mapped_charge(&footprint, backend);
    tracing::info!(
        backend = ?backend,
        device_bytes = footprint.served_bytes(),
        mapped_bytes = footprint.mapped_bytes,
        staging_bytes = footprint.transient_bytes,
        "Priced the Qwen4 device trunk from its tensor census"
    );
    let mut plan = model_resource_plan(
        backend,
        ModelMemoryEstimate {
            load_peak_bytes: footprint.load_peak_bytes() + mapped,
            resident_bytes: footprint.served_bytes() + mapped,
        },
    );
    if backend == BackendKind::Cuda {
        plan.load_authorization = ResourceVector {
            device_bytes: ResourceAmount::Known(footprint.served_bytes()),
            host_bytes: ResourceAmount::Known(footprint.transient_bytes),
            ..ResourceVector::zero()
        };
        plan.resident_authorization = ResourceVector {
            device_bytes: ResourceAmount::Known(footprint.served_bytes()),
            ..ResourceVector::zero()
        };
    }
    Ok(plan)
}

/// The recurrent and convolution state one sequence holds.
pub(super) fn per_sequence_state_bytes(model_path: &Path) -> Result<u64> {
    Ok(state_bytes_per_sequence(&served_config(model_path)?))
}

fn plan_for(footprint: Qwen4Footprint, backend: BackendKind) -> Result<ModelResourcePlan> {
    let mapped = mapped_charge(&footprint, backend);
    tracing::info!(
        backend = ?backend,
        resident_bytes = footprint.served_bytes(),
        mapped_bytes = footprint.mapped_bytes,
        load_peak_bytes = footprint.load_peak_bytes(),
        "Priced Qwen4 from its tensor census"
    );
    let mut plan = model_resource_plan(
        backend,
        ModelMemoryEstimate {
            load_peak_bytes: footprint.load_peak_bytes() + mapped,
            resident_bytes: footprint.served_bytes() + mapped,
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
            host_bytes: ResourceAmount::Known(footprint.served_bytes()),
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
    fn the_weights_the_tower_and_the_mapped_tables_are_charged_where_they_live() {
        let footprint = Qwen4Footprint {
            resident_bytes: 1_000,
            mapped_bytes: 500,
            transient_bytes: 100,
            vision_bytes: 200,
        };
        let cpu = plan_for(footprint, BackendKind::Cpu).unwrap();
        // The CPU and Metal hold the mapped tables in the weights' memory.
        assert_eq!(known(cpu.resident_authorization.host_bytes), 1_700);
        assert_eq!(known(cpu.load_authorization.host_bytes), 1_800);
        let metal = plan_for(footprint, BackendKind::Metal).unwrap();
        assert_eq!(known(metal.resident_authorization.unified_bytes), 1_700);
        assert_eq!(known(metal.load_authorization.unified_bytes), 1_800);
        let cuda = plan_for(footprint, BackendKind::Cuda).unwrap();
        assert_eq!(known(cuda.resident_authorization.host_bytes), 1_200);
        assert_eq!(known(cuda.load_authorization.host_bytes), 1_300);
        assert_eq!(known(cuda.resident_authorization.device_bytes), 0);
    }

    #[test]
    fn the_device_trunk_and_the_tower_are_charged_to_the_device() {
        let footprint = Qwen4Footprint {
            resident_bytes: 1_000,
            mapped_bytes: 500,
            transient_bytes: 100,
            vision_bytes: 200,
        };
        let cuda = device_plan_for(footprint, BackendKind::Cuda).unwrap();
        assert_eq!(known(cuda.resident_authorization.device_bytes), 1_200);
        assert_eq!(known(cuda.resident_authorization.host_bytes), 0);
        assert_eq!(known(cuda.load_authorization.device_bytes), 1_200);
        assert_eq!(known(cuda.load_authorization.host_bytes), 100);
        let metal = device_plan_for(footprint, BackendKind::Metal).unwrap();
        assert_eq!(known(metal.resident_authorization.unified_bytes), 1_700);
        assert_eq!(known(metal.load_authorization.unified_bytes), 1_800);
    }

    #[test]
    fn the_synthetic_checkpoint_prices_its_own_geometry() {
        let dir = crate::models::architectures::qwen4::synthetic::checkpoint_dir();
        let plan = resource_plan(&dir.0, &DeviceProfile::cpu()).unwrap();
        assert!(known(plan.resident_authorization.host_bytes) > 0);
        assert!(per_sequence_state_bytes(&dir.0).unwrap() > 0);
    }
}
