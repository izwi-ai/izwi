//! The engine state Cohere Transcribe 2 asks a load to publish.
//!
//! One invocation holds one paged domain: the decoder's self-attention keys
//! and values, [`CohereTranscribe2AsrModel::sequence_tokens`] positions of
//! them. The cross-attention keys and values are computed from the encoder
//! output inside the call and are priced as stage workspace, not as a
//! state domain.

use candle_core::DType;

use crate::engine::{NativeBatchMode, StageDescriptor, StageWorkSelector};
use crate::error::{Error, Result};
use crate::kv::v2::{
    stage_graph_fingerprint, AttentionMask, AttentionPattern, CapabilityStateDescriptorV2,
    CheckpointPolicy, InferenceStateContract, InvocationLeaseScope, InvocationStageWorkspace,
    InvocationStateCapacity, InvocationWorkspaceDomain, InvocationWorkspaceProfile,
    InvocationWorkspaceSet, KeyEncoding, PageSizeConstraint, PagedAttentionDomainSpec,
    PagedAttentionLayerSpec, PlacementPolicy, PrefixPolicy, RetainedStateCapability, StateClock,
    StateDType, StateDomainHeader, StateDomainId, StateDomainSpec, StateGroupId, StateGroupSpec,
    StateScope, WorkspaceFormula, CURRENT_INFERENCE_STATE_ABI,
};

use super::config::CohereTranscribe2DecoderConfig;

/// The invocation state a load publishes for its atomic ASR graphs.
#[derive(Debug, Clone)]
pub(crate) struct CohereTranscribe2PhysicalStateSpec {
    pub(crate) descriptor: CapabilityStateDescriptorV2,
    pub(crate) invocation: InferenceStateContract,
}

fn narrow(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::ModelLoadError(format!("Cohere Transcribe 2 {what} exceeds u32")))
}

/// The decoder's self-attention KV as one invocation-scoped paged domain.
pub(crate) fn cohere_transcribe2_invocation_contract(
    decoder: &CohereTranscribe2DecoderConfig,
    dtype: DType,
    preferred_page_tokens: usize,
) -> Result<InferenceStateContract> {
    let storage = match dtype {
        DType::F32 => StateDType::F32,
        DType::F16 => StateDType::F16,
        DType::BF16 => StateDType::Bf16,
        other => {
            return Err(Error::ModelLoadError(format!(
                "Cohere Transcribe 2 decoder KV does not support {other:?}"
            )))
        }
    };
    let head_dim = narrow(decoder.head_dim, "head dimension")?;
    let query_heads = narrow(decoder.num_attention_heads, "query head count")?;
    let kv_heads = narrow(decoder.num_key_value_heads, "KV head count")?;
    let preferred = narrow(preferred_page_tokens.max(1), "page size")?;
    let domain = StateDomainId::new(1);
    let layers = (0..decoder.num_hidden_layers)
        .map(|index| {
            Ok(PagedAttentionLayerSpec {
                model_layer: narrow(index, "layer index")?,
                query_heads,
                kv_heads,
                key_head_dim: head_dim,
                value_head_dim: head_dim,
                pattern: AttentionPattern::Full,
                mask: AttentionMask::Causal,
                key_encoding: KeyEncoding::Rotary {
                    rotary_dim: head_dim,
                },
                attention_logit_softcap: None,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let contract = InferenceStateContract {
        abi: CURRENT_INFERENCE_STATE_ABI,
        domains: vec![StateDomainSpec::PagedAttention(PagedAttentionDomainSpec {
            header: StateDomainHeader {
                id: domain,
                scope: StateScope::Invocation,
                clock: StateClock::DecoderTokens,
                placement: PlacementPolicy::BackendLocalWithHostOffload,
                // A prompt follows audio no other request shares.
                prefix: PrefixPolicy::Disabled,
                checkpoint: CheckpointPolicy::None,
            },
            layers,
            page_size: PageSizeConstraint {
                min_tokens: 1,
                preferred_tokens: preferred,
                max_tokens: preferred.max(256),
                multiple_of: 1,
            },
            accepted_dtypes: vec![storage],
        })],
        groups: vec![StateGroupSpec {
            id: StateGroupId::new(domain.get()),
            domains: vec![domain],
            prefix_shareable: false,
        }],
    };
    contract.validate()?;
    Ok(contract)
}

/// The state descriptor for `stage_graphs`, each of which must be the one
/// unbatched scalar ASR stage: a paged cache of `max_tokens` positions per
/// row, and the stage's workspace as scratch.
pub(crate) fn cohere_transcribe2_physical_state_spec(
    stage_graphs: &[&[StageDescriptor]],
    invocation: InferenceStateContract,
    max_tokens: usize,
) -> Result<CohereTranscribe2PhysicalStateSpec> {
    if stage_graphs.is_empty() || max_tokens == 0 {
        return Err(Error::ModelLoadError(
            "Cohere Transcribe 2 invocation state requires stages and a non-zero decoder context"
                .into(),
        ));
    }
    // Sequence stages would need retained decoder state, which this family
    // does not author yet.
    let invocation_only = |stages: &[StageDescriptor]| {
        stages.len() == 1
            && stages[0].batch_mode == NativeBatchMode::None
            && !matches!(
                stages[0].selector,
                StageWorkSelector::SequencePrefill
                    | StageWorkSelector::SequenceDecode
                    | StageWorkSelector::PreSequencePreparation
            )
    };
    if !stage_graphs.iter().all(|stages| invocation_only(stages)) {
        return Err(Error::ModelLoadError(
            "Cohere Transcribe 2 ASR runs one unbatched invocation stage per graph".into(),
        ));
    }
    let max_tokens = u64::try_from(max_tokens)
        .map_err(|_| Error::ModelLoadError("Cohere Transcribe 2 context exceeds u64".into()))?;
    let max_domain_id = invocation
        .domains
        .iter()
        .map(|domain| domain.id().get())
        .max()
        .ok_or_else(|| {
            Error::ModelLoadError("Cohere Transcribe 2 invocation contract is empty".into())
        })?;
    let mut profiles = Vec::with_capacity(stage_graphs.len());
    for stages in stage_graphs {
        let stage = &stages[0];
        let mut domains = invocation
            .domains
            .iter()
            .cloned()
            .map(|state| {
                Ok(InvocationWorkspaceDomain::State {
                    placement: state.header().placement,
                    formula: WorkspaceFormula {
                        fixed_bytes: paged_invocation_bytes(&state, max_tokens)?,
                        dimensions: vec![],
                        terms: vec![],
                    },
                    state,
                    capacity: InvocationStateCapacity::decoder_context(max_tokens)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if stage.max_workspace_bytes > 0 {
            domains.push(InvocationWorkspaceDomain::Scratch {
                id: StateDomainId::new(max_domain_id.checked_add(1).ok_or_else(|| {
                    Error::ModelLoadError("Cohere Transcribe 2 scratch domain id overflow".into())
                })?),
                placement: PlacementPolicy::BackendLocal,
                alignment_bytes: 64,
                zero_on_release: false,
                formula: WorkspaceFormula {
                    fixed_bytes: stage.max_workspace_bytes,
                    dimensions: vec![],
                    terms: vec![],
                },
            });
        }
        profiles.push(InvocationWorkspaceProfile {
            stage_graph_fingerprint: stage_graph_fingerprint(stages)?,
            stages: vec![InvocationStageWorkspace {
                stage: stage.id,
                lease_scope: InvocationLeaseScope::PerRow,
                groups: invocation.groups.clone(),
                domains,
            }],
        });
    }
    profiles.sort_unstable_by_key(|profile| profile.stage_graph_fingerprint);
    profiles.dedup();
    let descriptor = CapabilityStateDescriptorV2 {
        abi: CURRENT_INFERENCE_STATE_ABI,
        retained: RetainedStateCapability::Stateless,
        invocation: InvocationWorkspaceSet::Bounded { profiles },
    };
    for stages in stage_graphs {
        descriptor.validate_against_stages(stages)?;
    }
    Ok(CohereTranscribe2PhysicalStateSpec {
        descriptor,
        invocation,
    })
}

/// Bytes of `max_tokens` positions of a paged domain, rounded up to whole
/// pages.
fn paged_invocation_bytes(state: &StateDomainSpec, max_tokens: u64) -> Result<u64> {
    let StateDomainSpec::PagedAttention(spec) = state else {
        return Err(Error::ModelLoadError(
            "Cohere Transcribe 2 invocation workspace is not paged attention".into(),
        ));
    };
    let overflow = || Error::ModelLoadError("Cohere Transcribe 2 invocation bytes overflow".into());
    let page_tokens = u64::from(spec.page_size.preferred_tokens).max(1);
    let rounded_tokens = max_tokens
        .div_ceil(page_tokens)
        .checked_mul(page_tokens)
        .ok_or_else(overflow)?;
    let elements_per_token = spec.layers.iter().try_fold(0_u64, |total, layer| {
        u64::from(layer.kv_heads)
            .checked_mul(u64::from(layer.key_head_dim) + u64::from(layer.value_head_dim))
            .and_then(|layer| total.checked_add(layer))
            .ok_or_else(overflow)
    })?;
    let element_bytes = spec
        .accepted_dtypes
        .iter()
        .map(|dtype| match dtype {
            StateDType::F32 => Ok(4_u64),
            StateDType::F16 | StateDType::Bf16 => Ok(2_u64),
            StateDType::I64 | StateDType::I8 | StateDType::Q4 => Err(Error::ModelLoadError(
                "Cohere Transcribe 2 invocation paging requires a dense KV dtype".into(),
            )),
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .min()
        .ok_or_else(|| Error::ModelLoadError("Cohere Transcribe 2 KV dtype set is empty".into()))?;
    elements_per_token
        .checked_mul(rounded_tokens)
        .and_then(|elements| elements.checked_mul(element_bytes))
        .ok_or_else(overflow)
}
