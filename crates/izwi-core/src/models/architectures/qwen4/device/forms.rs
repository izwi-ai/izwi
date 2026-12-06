//! What the device trunk computes in, and whether it serves at all.

use candle_core::{DType, Device};

/// `auto` (the default) serves Metal and CUDA (SM80+) loads from the device
/// trunk; `off` keeps every load on the host trunk.
pub const DEVICE_TRUNK_ENV: &str = "IZWI_QWEN4_DEVICE_TRUNK";

/// The dtypes of a device trunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceForms {
    /// Activations, dense weights and the paged KV.
    pub dtype: DType,
}

impl DeviceForms {
    /// The forms the device trunk serves `device` in: F16 on Metal (the
    /// fused FP8 expert and DeltaNet kernels take F16 there), BF16 on CUDA
    /// SM80+. `None` on the CPU, older GPUs, or when [`DEVICE_TRUNK_ENV`]
    /// says `off`.
    pub fn for_device(device: &Device) -> Option<Self> {
        if !Self::enabled() {
            return None;
        }
        match device {
            Device::Metal(_) => Some(Self { dtype: DType::F16 }),
            Device::Cuda(_) if crate::kernels::cuda::fp8::device_is_sm80_or_newer(device) => {
                Some(Self { dtype: DType::BF16 })
            }
            _ => None,
        }
    }

    /// Whether [`DEVICE_TRUNK_ENV`] lets the device trunk serve.
    pub fn enabled() -> bool {
        enabled(crate::env::value(DEVICE_TRUNK_ENV).as_deref())
    }

    /// F32 throughout, on any device: the device trunk's code path checked
    /// against the host trunk on the CPU.
    pub fn exact() -> Self {
        Self { dtype: DType::F32 }
    }
}

fn enabled(setting: Option<&str>) -> bool {
    !matches!(
        setting
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("off" | "0" | "false" | "host")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cpu_stays_on_the_host_trunk_and_off_turns_the_device_trunk_off() {
        assert_eq!(DeviceForms::for_device(&Device::Cpu), None);
        assert!(enabled(None));
        assert!(enabled(Some("auto")));
        assert!(!enabled(Some(" OFF ")));
        assert!(!enabled(Some("host")));
    }
}
