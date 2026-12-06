//! The managed state contract of a Qwen4 sequence, and how its host state
//! moves through the engine's tensor-state arena.
//!
//! One consistency group of three domains, advanced and committed together:
//!
//! | Domain | Holds |
//! |---|---|
//! | 1 paged attention | per QSA layer its keys and values, then per QSA layer its index-key lane (model layers `layers..layers + qsa`, one 64 + 64 lane row per token) |
//! | 2 recurrent hidden | per DeltaNet layer its F32 recurrent state |
//! | 3 convolution state | per DeltaNet layer its conv history, then per PLE layer its normed-value history |
//!
//! The lanes ride in the attention domain's pages, so every page operation
//! (commit, rollback, prefix sharing, truncation) keeps index keys and KV in
//! step. With prefix sharing the paged domain publishes committed pages and
//! the tensor domains publish snapshots every preferred page. The n-gram
//! context and the position plan are derived from the token history and the
//! prompt, so nothing else is stored.

use candle_core::{DType, Device, Tensor};

use super::config::Qwen4Config;
use super::state::{Qwen4SequenceState, StateBuffer, StateHome};
use super::trunk::{is_lane, kv_layers};
use crate::backends::state::{
    PhysicalStateSequenceId, PhysicalStateTransactionId, StateComponentValue, TensorStateArena,
};
use crate::error::{Error, Result};
use crate::kv::v2::{
    AttentionMask, AttentionPattern, BoundedShape, CheckpointPolicy, InferenceStateContract,
    KeyEncoding, PageSizeConstraint, PagedAttentionDomainSpec, PagedAttentionLayerSpec,
    PlacementPolicy, PositionSemantics, PrefixPolicy, ShapeAxis, ShapeDimension, ShapeExtent,
    StateClock, StateComponentId, StateDType, StateDomainHeader, StateDomainId, StateDomainSpec,
    StateGroupId, StateGroupSpec, StateScope, TensorComponentSpec, TensorRole,
    TensorStateDomainSpec, CURRENT_INFERENCE_STATE_ABI,
};

pub(crate) const ATTENTION_DOMAIN: StateDomainId = StateDomainId::new(1);
pub(crate) const RECURRENT_STATE_DOMAIN: StateDomainId = StateDomainId::new(2);
pub(crate) const CONVOLUTION_STATE_DOMAIN: StateDomainId = StateDomainId::new(3);

fn state_error(message: impl Into<String>) -> Error {
    Error::InferenceError(format!("Qwen4 state: {}", message.into()))
}

fn as_u32(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::InvalidInput(format!("Qwen4 {label} exceeds u32")))
}

fn storage_dtype(dtype: DType) -> Result<StateDType> {
    match dtype {
        DType::F32 => Ok(StateDType::F32),
        DType::F16 => Ok(StateDType::F16),
        DType::BF16 => Ok(StateDType::Bf16),
        other => Err(Error::InvalidInput(format!(
            "Qwen4 attention cannot be stored as {other:?}"
        ))),
    }
}

/// F32 values of each recurrent component (one per DeltaNet layer).
pub fn recurrent_components(config: &Qwen4Config) -> Vec<usize> {
    vec![config.deltanet.state_values(); config.deltanet_layer_count()]
}

/// F32 values of each convolution component: per DeltaNet layer its conv
/// history, then per PLE layer its history.
pub fn convolution_components(config: &Qwen4Config) -> Vec<usize> {
    let d = &config.deltanet;
    let deltanet = (d.conv_kernel - 1) * d.conv_channels();
    let ple = config.ple.conv_history() * config.stream_width();
    std::iter::repeat_n(deltanet, config.deltanet_layer_count())
        .chain(std::iter::repeat_n(ple, config.ple.layers.len()))
        .collect()
}

fn header(id: StateDomainId, prefix: PrefixPolicy) -> StateDomainHeader {
    StateDomainHeader {
        id,
        scope: StateScope::Retained,
        clock: StateClock::DecoderTokens,
        placement: PlacementPolicy::BackendLocalWithHostOffload,
        prefix,
        checkpoint: CheckpointPolicy::Transactional,
    }
}

fn tensor_domain(
    id: StateDomainId,
    role: TensorRole,
    components: &[usize],
    prefix: PrefixPolicy,
) -> Result<StateDomainSpec> {
    Ok(StateDomainSpec::Tensor(TensorStateDomainSpec {
        header: header(id, prefix),
        components: components
            .iter()
            .enumerate()
            .map(|(index, values)| {
                Ok(TensorComponentSpec {
                    id: StateComponentId::new(as_u32(index + 1, "state component")?),
                    role: role.clone(),
                    shape: BoundedShape {
                        dimensions: vec![ShapeDimension {
                            axis: ShapeAxis::Hidden,
                            extent: ShapeExtent::Fixed {
                                value: *values as u64,
                            },
                        }],
                    },
                    accepted_dtypes: vec![StateDType::F32],
                })
            })
            .collect::<Result<Vec<_>>>()?,
    }))
}

/// The recurrent and convolution domains.
pub(crate) fn tensor_state_domains(
    config: &Qwen4Config,
    prefix: PrefixPolicy,
) -> Result<[StateDomainSpec; 2]> {
    Ok([
        tensor_domain(
            RECURRENT_STATE_DOMAIN,
            TensorRole::RecurrentHidden,
            &recurrent_components(config),
            prefix.clone(),
        )?,
        tensor_domain(
            CONVOLUTION_STATE_DOMAIN,
            TensorRole::ConvolutionState,
            &convolution_components(config),
            prefix,
        )?,
    ])
}

/// The paged layers in [`kv_layers`] order: the QSA layers' K/V (rotary
/// keys), then their index-key lanes (raw rows, never attended by the paged
/// kernels).
pub(crate) fn paged_layers(config: &Qwen4Config) -> Result<Vec<PagedAttentionLayerSpec>> {
    let rotary_dim = as_u32(config.rotary_dim, "rotary dimension")?;
    kv_layers(config)
        .into_iter()
        .enumerate()
        .map(|(physical, (model_layer, kv_heads, key, value))| {
            let lane = is_lane(config, physical);
            Ok(PagedAttentionLayerSpec {
                model_layer,
                query_heads: if lane {
                    as_u32(kv_heads, "lane heads")?
                } else {
                    as_u32(config.qsa.heads, "query heads")?
                },
                kv_heads: as_u32(kv_heads, "KV heads")?,
                key_head_dim: as_u32(key, "key head dimension")?,
                value_head_dim: as_u32(value, "value head dimension")?,
                pattern: AttentionPattern::Full,
                mask: AttentionMask::Causal,
                key_encoding: if lane {
                    KeyEncoding::Raw
                } else {
                    KeyEncoding::Rotary { rotary_dim }
                },
                attention_logit_softcap: None,
            })
        })
        .collect()
}

/// The sequence contract: paged attention with lanes, recurrent and
/// convolution state, one consistency group.
pub(crate) fn state_contract(
    config: &Qwen4Config,
    attention_dtype: DType,
    preferred_page_tokens: usize,
    prefix_caching: bool,
) -> Result<InferenceStateContract> {
    let preferred = as_u32(preferred_page_tokens.max(1), "page size")?;
    // A served MTP head's row at a position reads the next token, so its
    // pages are not a function of the prefix alone: nothing is shared.
    let (paged_prefix, tensor_prefix) = if prefix_caching && !config.serves_mtp {
        (
            PrefixPolicy::CommittedPages {
                positions: PositionSemantics::Absolute,
            },
            PrefixPolicy::CommittedSnapshots {
                interval_steps: u64::from(preferred),
            },
        )
    } else {
        (PrefixPolicy::Disabled, PrefixPolicy::Disabled)
    };
    let [recurrent, convolution] = tensor_state_domains(config, tensor_prefix)?;
    let contract = InferenceStateContract {
        abi: CURRENT_INFERENCE_STATE_ABI,
        domains: vec![
            StateDomainSpec::PagedAttention(PagedAttentionDomainSpec {
                header: header(ATTENTION_DOMAIN, paged_prefix),
                layers: paged_layers(config)?,
                page_size: PageSizeConstraint {
                    min_tokens: 1,
                    preferred_tokens: preferred,
                    max_tokens: preferred.max(256),
                    multiple_of: 1,
                },
                accepted_dtypes: vec![storage_dtype(attention_dtype)?],
            }),
            recurrent,
            convolution,
        ],
        groups: vec![StateGroupSpec {
            id: StateGroupId::new(1),
            domains: vec![
                ATTENTION_DOMAIN,
                RECURRENT_STATE_DOMAIN,
                CONVOLUTION_STATE_DOMAIN,
            ],
            prefix_shareable: false,
        }],
    };
    contract.validate()?;
    Ok(contract)
}

/// Fixed state bytes of one sequence (the tensor domains, F32).
pub fn state_bytes_per_sequence(config: &Qwen4Config) -> u64 {
    let values = recurrent_components(config).iter().sum::<usize>()
        + convolution_components(config).iter().sum::<usize>();
    values as u64 * 4
}

/// Paged bytes of one token in `dtype` (K/V and lanes of every QSA layer).
pub fn paged_bytes_per_token(config: &Qwen4Config, dtype: DType) -> u64 {
    kv_layers(config)
        .iter()
        .map(|(_, heads, key, value)| heads * (key + value))
        .sum::<usize>() as u64
        * dtype.size_in_bytes() as u64
}

fn component(index: usize, buffer: StateBuffer, device: &Device) -> Result<StateComponentValue> {
    let tensor = match buffer {
        StateBuffer::Host(values) => {
            let len = values.len();
            Tensor::from_vec(values, len, device)?
        }
        StateBuffer::Device(tensor) => tensor.flatten_all()?.to_device(device)?,
    };
    Ok(StateComponentValue {
        component: StateComponentId::new(as_u32(index + 1, "state component")?),
        tensor: Some(tensor),
    })
}

/// A component's values where `home` keeps them: copied to the host, or the
/// arena's tensor itself on the device (arena tensors are never written in
/// place).
fn component_buffer(
    value: &StateComponentValue,
    expected: usize,
    what: &str,
    home: &StateHome,
) -> Result<StateBuffer> {
    let tensor = value
        .tensor
        .as_ref()
        .ok_or_else(|| state_error(format!("a {what} component is absent")))?;
    if tensor.elem_count() != expected {
        return Err(state_error(format!(
            "a {what} component holds {} values, expected {expected}",
            tensor.elem_count()
        )));
    }
    let flat = tensor.to_dtype(DType::F32)?.flatten_all()?;
    Ok(match home {
        StateHome::Host => StateBuffer::Host(flat.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        StateHome::Device(device) => StateBuffer::Device(flat.to_device(device)?),
    })
}

impl Qwen4SequenceState {
    /// Whether the tensor state is held here (not staged into an arena).
    pub fn is_resident(&self) -> bool {
        !self.drained
    }

    /// Moves the tensor state into `transaction` at `target_cursor` (the
    /// committed KV length after the quantum), leaving this state drained:
    /// it runs again only after [`Self::restore_tensor_domains`].
    pub(crate) fn stage_tensor_domains(
        &mut self,
        arena: &TensorStateArena,
        transaction: PhysicalStateTransactionId,
        target_cursor: u64,
        device: &Device,
    ) -> Result<()> {
        if self.drained {
            return Err(state_error("the state was staged twice"));
        }
        let base = |domain| -> Result<u64> {
            Ok(arena
                .read_transaction_base(transaction, domain)?
                .map(|snapshot| snapshot.cursor)
                .unwrap_or(0))
        };
        let (recurrent_cursor, convolution_cursor) = (
            base(RECURRENT_STATE_DOMAIN)?,
            base(CONVOLUTION_STATE_DOMAIN)?,
        );
        let mut recurrent = Vec::with_capacity(self.deltanet.len());
        let mut convolution = Vec::with_capacity(self.deltanet.len() + self.ple.len());
        for (index, layer) in self.deltanet.iter_mut().enumerate() {
            recurrent.push(component(index, layer.recurrent.take(), device)?);
            convolution.push(component(index, layer.conv.take(), device)?);
        }
        let deltanet = self.deltanet.len();
        for (index, history) in self.ple.iter_mut().enumerate() {
            convolution.push(component(deltanet + index, history.take(), device)?);
        }
        self.drained = true;
        arena.stage_replace(
            transaction,
            RECURRENT_STATE_DOMAIN,
            recurrent_cursor,
            target_cursor,
            recurrent,
        )?;
        arena.stage_replace(
            transaction,
            CONVOLUTION_STATE_DOMAIN,
            convolution_cursor,
            target_cursor,
            convolution,
        )
    }

    /// Reads the sequence's committed tensor state from `arena` into `home`.
    /// A sequence the arena holds nothing for starts from zero state.
    /// Returns the committed cursor (0 for a new sequence).
    pub(crate) fn restore_tensor_domains(
        &mut self,
        config: &Qwen4Config,
        arena: &TensorStateArena,
        sequence: PhysicalStateSequenceId,
        home: &StateHome,
    ) -> Result<u64> {
        let recurrent = arena.read(sequence, RECURRENT_STATE_DOMAIN)?;
        let convolution = arena.read(sequence, CONVOLUTION_STATE_DOMAIN)?;
        let (recurrent, convolution) = match (recurrent, convolution) {
            (None, None) => {
                self.reset_tensor_state(config);
                return Ok(0);
            }
            (Some(recurrent), Some(convolution)) => (recurrent, convolution),
            _ => {
                return Err(state_error(
                    "the recurrent and convolution domains are not both present",
                ))
            }
        };
        if recurrent.cursor != convolution.cursor {
            return Err(state_error(format!(
                "the recurrent state is at {} and the convolution state at {}",
                recurrent.cursor, convolution.cursor
            )));
        }
        let recurrent_sizes = recurrent_components(config);
        let convolution_sizes = convolution_components(config);
        if recurrent.components.len() != recurrent_sizes.len()
            || convolution.components.len() != convolution_sizes.len()
        {
            return Err(state_error(
                "the arena's components do not cover the layers",
            ));
        }
        let deltanet = config.deltanet_layer_count();
        let mut layers = Vec::with_capacity(deltanet);
        for index in 0..deltanet {
            layers.push(super::deltanet::DeltaNetState {
                recurrent: component_buffer(
                    &recurrent.components[index],
                    recurrent_sizes[index],
                    "recurrent",
                    home,
                )?,
                conv: component_buffer(
                    &convolution.components[index],
                    convolution_sizes[index],
                    "convolution",
                    home,
                )?,
            });
        }
        let ple = (deltanet..convolution_sizes.len())
            .map(|index| {
                component_buffer(
                    &convolution.components[index],
                    convolution_sizes[index],
                    "PLE history",
                    home,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        self.deltanet = layers;
        self.ple = ple;
        self.drained = false;
        Ok(recurrent.cursor)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backends::state::{
        negotiate_state_plan, StateBackendPlanRequest, TensorStateCapacity,
    };
    use crate::backends::BackendKind;
    use crate::models::architectures::qwen4::rope::PositionPlan;

    fn published() -> Qwen4Config {
        Qwen4Config::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4"),
        )
        .unwrap()
    }

    #[test]
    fn the_published_contract_prices_kv_lanes_and_state() {
        let config = published();
        let contract = state_contract(&config, DType::BF16, 16, true).unwrap();
        let StateDomainSpec::PagedAttention(paged) = &contract.domains[0] else {
            panic!("the first domain is the paged attention");
        };
        // 10 QSA layers, then their 10 lanes at model layers 40..50.
        assert_eq!(paged.layers.len(), 20);
        assert_eq!(paged.layers[0].model_layer, 3);
        assert_eq!(paged.layers[9].model_layer, 39);
        assert_eq!(
            (10..20)
                .map(|i| paged.layers[i].model_layer)
                .collect::<Vec<_>>(),
            (40..50).collect::<Vec<_>>()
        );
        assert_eq!(
            (paged.layers[0].kv_heads, paged.layers[0].key_head_dim),
            (2, 256)
        );
        assert_eq!(
            (
                paged.layers[10].kv_heads,
                paged.layers[10].key_head_dim,
                paged.layers[10].value_head_dim
            ),
            (1, 64, 64)
        );
        // 2 x 256 x 2 (K, V) per layer and a 128-value lane row, BF16.
        assert_eq!(
            paged_bytes_per_token(&config, DType::BF16),
            10 * (1024 + 128) * 2
        );
        // 30 recurrent states [32, 128, 128] F32, 30 conv rings [3, 8192],
        // one PLE history [9, 4 x 2048].
        let expected = 30 * 32 * 128 * 128 * 4 + 30 * 3 * 8192 * 4 + 9 * 8192 * 4;
        assert_eq!(state_bytes_per_sequence(&config), expected as u64);
        let off = state_contract(&config, DType::BF16, 16, false).unwrap();
        assert!(off
            .domains
            .iter()
            .all(|domain| matches!(domain.header().prefix, PrefixPolicy::Disabled)));
        assert_ne!(contract.fingerprint().unwrap(), off.fingerprint().unwrap());
    }

    /// A load that serves the MTP head adds its QSA layer and lane after
    /// the trunk's (model layers 50 and 51) and shares no prefix.
    #[test]
    fn the_served_head_adds_its_layers_and_shares_nothing() {
        let config = published().serving_mtp().unwrap();
        let contract = state_contract(&config, DType::BF16, 16, true).unwrap();
        let StateDomainSpec::PagedAttention(paged) = &contract.domains[0] else {
            panic!("the first domain is the paged attention");
        };
        assert_eq!(paged.layers.len(), 22);
        assert_eq!(
            (paged.layers[20].model_layer, paged.layers[21].model_layer),
            (50, 51)
        );
        assert_eq!(
            (paged.layers[20].kv_heads, paged.layers[21].key_head_dim),
            (2, 64)
        );
        assert_eq!(
            paged_bytes_per_token(&config, DType::BF16),
            11 * (1024 + 128) * 2
        );
        assert!(contract
            .domains
            .iter()
            .all(|domain| matches!(domain.header().prefix, PrefixPolicy::Disabled)));
        negotiate_state_plan(
            &state_contract(&config, DType::F32, 16, true).unwrap(),
            &StateBackendPlanRequest {
                backend: BackendKind::Cpu,
                device_ordinal: None,
                page_tokens_hint: Some(16),
                storage_dtype_hint: Some(StateDType::F32),
            },
        )
        .unwrap();
    }

    #[test]
    fn the_whole_contract_negotiates_on_the_cpu() {
        for config in [
            published(),
            Qwen4Config::load(&super::super::tests::golden_dir()).unwrap(),
        ] {
            let contract = state_contract(&config, DType::F32, 16, true).unwrap();
            let plan = negotiate_state_plan(
                &contract,
                &StateBackendPlanRequest {
                    backend: BackendKind::Cpu,
                    device_ordinal: None,
                    page_tokens_hint: Some(16),
                    storage_dtype_hint: Some(StateDType::F32),
                },
            )
            .unwrap();
            assert_eq!(plan.non_paged.len(), 2);
        }
    }

    #[test]
    fn tensor_state_round_trips_through_the_arena() {
        let config = Qwen4Config::load(&super::super::tests::golden_dir()).unwrap();
        let [recurrent, convolution] =
            tensor_state_domains(&config, PrefixPolicy::Disabled).unwrap();
        let contract = InferenceStateContract {
            abi: CURRENT_INFERENCE_STATE_ABI,
            domains: vec![recurrent, convolution],
            groups: vec![StateGroupSpec {
                id: StateGroupId::new(1),
                domains: vec![RECURRENT_STATE_DOMAIN, CONVOLUTION_STATE_DOMAIN],
                prefix_shareable: false,
            }],
        };
        let plan = negotiate_state_plan(
            &contract,
            &StateBackendPlanRequest {
                backend: BackendKind::Cpu,
                device_ordinal: None,
                page_tokens_hint: None,
                storage_dtype_hint: None,
            },
        )
        .unwrap();
        let capacity = TensorStateCapacity::for_plan(&plan, 2, 2).unwrap();
        assert_eq!(
            capacity.per_sequence_bytes(),
            state_bytes_per_sequence(&config)
        );
        let arena =
            TensorStateArena::new_with_contract(Arc::new(plan), &contract, capacity, Device::Cpu)
                .unwrap();
        let sequence = PhysicalStateSequenceId::new(3).unwrap();
        arena.register(sequence).unwrap();

        let mut state = Qwen4SequenceState::new(&config, PositionPlan::text());
        // A new sequence restores to zero state.
        assert_eq!(
            state
                .restore_tensor_domains(&config, &arena, sequence, &StateHome::Host)
                .unwrap(),
            0
        );
        let mut value = 0.0f32;
        for layer in &mut state.deltanet {
            let conv = layer.conv.host_mut().unwrap();
            for v in conv.iter_mut() {
                value += 0.25;
                *v = value;
            }
            // A device-resident buffer stages as it is.
            let recurrent = (0..layer.recurrent.len())
                .map(|i| value + i as f32)
                .collect::<Vec<_>>();
            let len = recurrent.len();
            layer.recurrent =
                StateBuffer::Device(Tensor::from_vec(recurrent, len, &Device::Cpu).unwrap());
        }
        for history in &mut state.ple {
            history
                .host_mut()
                .unwrap()
                .iter_mut()
                .for_each(|v| *v = -1.5);
        }
        let saved = state.clone();
        let transaction = PhysicalStateTransactionId::new(1).unwrap();
        arena.begin(transaction, sequence).unwrap();
        state
            .stage_tensor_domains(&arena, transaction, 7, &Device::Cpu)
            .unwrap();
        assert!(!state.is_resident());
        assert!(state
            .stage_tensor_domains(&arena, transaction, 7, &Device::Cpu)
            .is_err());
        arena.commit(transaction, 7).unwrap();
        let mut fresh = Qwen4SequenceState::new(&config, PositionPlan::text());
        assert_eq!(
            fresh
                .restore_tensor_domains(&config, &arena, sequence, &StateHome::Host)
                .unwrap(),
            7
        );
        assert_eq!(fresh.deltanet, saved.deltanet);
        assert_eq!(fresh.ple, saved.ple);
        assert!(fresh.is_resident());
        assert!(matches!(fresh.deltanet[0].recurrent, StateBuffer::Host(_)));
        // A device home keeps the arena's tensors.
        let mut on_device = Qwen4SequenceState::new(&config, PositionPlan::text());
        on_device
            .restore_tensor_domains(&config, &arena, sequence, &StateHome::Device(Device::Cpu))
            .unwrap();
        assert!(matches!(on_device.ple[0], StateBuffer::Device(_)));
        assert_eq!(on_device.deltanet, saved.deltanet);
        // An aborted transaction leaves the committed state.
        let transaction = PhysicalStateTransactionId::new(2).unwrap();
        arena.begin(transaction, sequence).unwrap();
        fresh.deltanet[0].recurrent.host_mut().unwrap()[0] = 99.0;
        fresh
            .stage_tensor_domains(&arena, transaction, 8, &Device::Cpu)
            .unwrap();
        arena.abort(transaction).unwrap();
        assert_eq!(
            fresh
                .restore_tensor_domains(&config, &arena, sequence, &StateHome::Host)
                .unwrap(),
            7
        );
        assert_eq!(fresh.deltanet, saved.deltanet);
    }
}
