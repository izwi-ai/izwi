//! The engine state Cohere Transcribe 2 asks a load to publish.
//!
//! A retained row holds two domains: the decoder's self-attention keys and
//! values, paged, [`CohereTranscribe2AsrModel::sequence_tokens`] positions
//! of them; and its cross-attention keys and values, a static-attention
//! slot installed once from the encoder output. They are separate groups:
//! the pages advance a token a step, the slot never changes.
//!
//! An atomic invocation (a piece of a long file) leases the paged domain
//! alone; its cross-attention memory is computed inside the call and is
//! priced as stage workspace.

use candle_core::DType;

use crate::backends::BackendKind;
use crate::engine::{ConcurrencyClass, NativeBatchMode, StageDescriptor, StageWorkSelector};
use crate::error::{Error, Result};
use crate::kv::v2::{
    stage_graph_fingerprint, AttentionMask, AttentionPattern, CapabilityStateDescriptorV2,
    CheckpointPolicy, InferenceStateContract, InvocationLeaseScope, InvocationStageWorkspace,
    InvocationStateCapacity, InvocationWorkspaceDomain, InvocationWorkspaceProfile,
    InvocationWorkspaceSet, KeyEncoding, PageSizeConstraint, PagedAttentionDomainSpec,
    PagedAttentionLayerSpec, PlacementPolicy, PrefixPolicy, RetainedStateCapability, StateClock,
    StateDType, StateDomainHeader, StateDomainId, StateDomainSpec, StateGroupId, StateGroupSpec,
    StateScope, StaticAttentionDomainSpec, StaticAttentionLayerSpec, WorkspaceFormula,
    CURRENT_INFERENCE_STATE_ABI,
};

use super::config::CohereTranscribe2DecoderConfig;

pub(crate) const COHERE_TRANSCRIBE2_SELF_STATE_DOMAIN: StateDomainId = StateDomainId::new(1);
pub(crate) const COHERE_TRANSCRIBE2_CROSS_STATE_DOMAIN: StateDomainId = StateDomainId::new(2);
const SELF_STATE_GROUP: StateGroupId = StateGroupId::new(1);
const CROSS_STATE_GROUP: StateGroupId = StateGroupId::new(2);

/// CUDA's static-attention slots hold a multiple of this many tokens.
const CUDA_STATIC_ATTENTION_TOKEN_ALIGNMENT: u64 = 32;

/// The state a load publishes: the retained contract of its rows and the
/// invocation contract of its atomic graphs.
#[derive(Debug, Clone)]
pub(crate) struct CohereTranscribe2PhysicalStateSpec {
    pub(crate) retained: InferenceStateContract,
    /// Decoder positions one retained row may hold.
    pub(crate) retained_max_tokens: usize,
    pub(crate) retained_static_domain: StateDomainId,
    pub(crate) descriptor: CapabilityStateDescriptorV2,
    pub(crate) invocation: InferenceStateContract,
}

fn narrow(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value)
        .map_err(|_| Error::ModelLoadError(format!("Cohere Transcribe 2 {what} exceeds u32")))
}

fn state_dtype(dtype: DType) -> Result<StateDType> {
    match dtype {
        DType::F32 => Ok(StateDType::F32),
        DType::F16 => Ok(StateDType::F16),
        DType::BF16 => Ok(StateDType::Bf16),
        other => Err(Error::ModelLoadError(format!(
            "Cohere Transcribe 2 decoder state does not support {other:?}"
        ))),
    }
}

/// A retained row's state: its paged self-attention KV and its static
/// cross-attention memory of at most `max_memory_tokens` encoder frames,
/// kept in `cross_dtype`.
pub(crate) fn cohere_transcribe2_retained_contract(
    decoder: &CohereTranscribe2DecoderConfig,
    cross_dtype: DType,
    backend: BackendKind,
    max_memory_tokens: usize,
    preferred_page_tokens: usize,
) -> Result<InferenceStateContract> {
    let invocation =
        cohere_transcribe2_invocation_contract(decoder, DType::F32, preferred_page_tokens)?;
    let Some(StateDomainSpec::PagedAttention(mut pages)) = invocation.domains.into_iter().next()
    else {
        return Err(Error::ModelLoadError(
            "Cohere Transcribe 2 invocation contract has no paged domain".into(),
        ));
    };
    let header = |id, clock| StateDomainHeader {
        id,
        scope: StateScope::Retained,
        clock,
        placement: PlacementPolicy::BackendLocal,
        prefix: PrefixPolicy::Disabled,
        checkpoint: CheckpointPolicy::Transactional,
    };
    pages.header = header(
        COHERE_TRANSCRIBE2_SELF_STATE_DOMAIN,
        StateClock::DecoderTokens,
    );
    let heads = narrow(decoder.num_attention_heads, "query head count")?;
    let head_dim = narrow(decoder.head_dim, "head dimension")?;
    let cross_layers = (0..decoder.num_hidden_layers)
        .map(|index| {
            Ok(StaticAttentionLayerSpec {
                model_layer: narrow(index, "layer index")?,
                query_heads: heads,
                kv_heads: heads,
                key_head_dim: head_dim,
                value_head_dim: head_dim,
                key_encoding: KeyEncoding::Raw,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut capacity = u64::try_from(max_memory_tokens).map_err(|_| {
        Error::ModelLoadError("Cohere Transcribe 2 encoder context exceeds u64".into())
    })?;
    if backend == BackendKind::Cuda {
        capacity = capacity.div_ceil(CUDA_STATIC_ATTENTION_TOKEN_ALIGNMENT)
            * CUDA_STATIC_ATTENTION_TOKEN_ALIGNMENT;
    }
    if capacity == 0 {
        return Err(Error::ModelLoadError(
            "Cohere Transcribe 2 retained state needs a non-zero encoder context".into(),
        ));
    }
    let contract = InferenceStateContract {
        abi: CURRENT_INFERENCE_STATE_ABI,
        domains: vec![
            StateDomainSpec::PagedAttention(pages),
            StateDomainSpec::StaticAttention(StaticAttentionDomainSpec {
                header: header(
                    COHERE_TRANSCRIBE2_CROSS_STATE_DOMAIN,
                    StateClock::EncoderTokens,
                ),
                layers: cross_layers,
                max_memory_tokens: capacity,
                accepted_dtypes: vec![state_dtype(cross_dtype)?],
            }),
        ],
        groups: vec![
            StateGroupSpec {
                id: SELF_STATE_GROUP,
                domains: vec![COHERE_TRANSCRIBE2_SELF_STATE_DOMAIN],
                prefix_shareable: false,
            },
            StateGroupSpec {
                id: CROSS_STATE_GROUP,
                domains: vec![COHERE_TRANSCRIBE2_CROSS_STATE_DOMAIN],
                prefix_shareable: false,
            },
        ],
    };
    contract.validate()?;
    Ok(contract)
}

/// The decoder's self-attention KV as one invocation-scoped paged domain.
pub(crate) fn cohere_transcribe2_invocation_contract(
    decoder: &CohereTranscribe2DecoderConfig,
    dtype: DType,
    preferred_page_tokens: usize,
) -> Result<InferenceStateContract> {
    let storage = state_dtype(dtype)?;
    let head_dim = narrow(decoder.head_dim, "head dimension")?;
    let query_heads = narrow(decoder.num_attention_heads, "query head count")?;
    let kv_heads = narrow(decoder.num_key_value_heads, "KV head count")?;
    let preferred = narrow(preferred_page_tokens.max(1), "page size")?;
    let domain = COHERE_TRANSCRIBE2_SELF_STATE_DOMAIN;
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

/// The state descriptor for `stage_graphs`. A graph is either the one
/// unbatched atomic stage (a piece of a long file), which leases a paged
/// cache of `max_tokens` positions and its workspace as scratch, or the
/// retained row's three stages (batched encoder preparation, prompt prefill
/// (scalar, or batched where the engine serves several rows) and continuous
/// decode), which lease scratch only.
pub(crate) fn cohere_transcribe2_physical_state_spec(
    stage_graphs: &[&[StageDescriptor]],
    retained: InferenceStateContract,
    invocation: InferenceStateContract,
    max_tokens: usize,
) -> Result<CohereTranscribe2PhysicalStateSpec> {
    let fail = |message: &str| Error::ModelLoadError(format!("Cohere Transcribe 2 {message}"));
    if stage_graphs.is_empty() || max_tokens == 0 {
        return Err(fail("state requires stages and a non-zero decoder context"));
    }
    let context = u64::try_from(max_tokens).map_err(|_| fail("context exceeds u64"))?;
    let max_domain_id = retained
        .domains
        .iter()
        .chain(&invocation.domains)
        .map(|domain| domain.id().get())
        .max()
        .ok_or_else(|| fail("state contract is empty"))?;
    let mut profiles = Vec::with_capacity(stage_graphs.len());
    for stages in stage_graphs {
        if stages.is_empty() {
            return Err(fail("execution graph has no stages"));
        }
        for stage in *stages {
            stage.validate()?;
            let valid = match stage.selector {
                StageWorkSelector::Atomic => {
                    stage.runs_independent_invocations()
                        && stage.batch_mode == NativeBatchMode::None
                }
                StageWorkSelector::PreSequencePreparation => {
                    stage.batch_mode == NativeBatchMode::Static
                }
                StageWorkSelector::SequencePrefill => match stage.batch_mode {
                    NativeBatchMode::None => true,
                    // Rows prefill in one dispatch, each on its own state.
                    NativeBatchMode::Static => {
                        stage.name == super::retained::COHERE_TRANSCRIBE2_STATIC_PREFILL_STAGE
                            && stage.concurrency == ConcurrencyClass::Batchable
                            && stage.max_batch_size > 1
                    }
                    _ => false,
                },
                StageWorkSelector::SequenceDecode => match stage.batch_mode {
                    NativeBatchMode::None => true,
                    // Rows decode together, each leasing its own workspace.
                    NativeBatchMode::Continuous => {
                        let batch_workspace = u64::try_from(stage.max_batch_size)
                            .ok()
                            .and_then(|rows| stage.workspace_per_row_bytes.checked_mul(rows));
                        stage.concurrency == ConcurrencyClass::Batchable
                            && stage.workspace_base_bytes == 0
                            && stage.workspace_per_work_unit_bytes == 0
                            && batch_workspace
                                .is_some_and(|bytes| stage.max_workspace_bytes >= bytes)
                    }
                    _ => false,
                },
                _ => false,
            };
            if !valid {
                return Err(fail(&format!(
                    "stage {:?} does not fit the family's atomic or retained-row graph",
                    stage.selector
                )));
            }
        }
        let mut ordered = stages.iter().collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|stage| stage.id);
        let mut invocation_stages = Vec::with_capacity(ordered.len());
        for (index, stage) in ordered.into_iter().enumerate() {
            let atomic = stage.selector == StageWorkSelector::Atomic;
            let mut domains = Vec::new();
            let mut groups = Vec::new();
            if atomic {
                groups = invocation.groups.clone();
                for state in &invocation.domains {
                    domains.push(InvocationWorkspaceDomain::State {
                        placement: state.header().placement,
                        formula: WorkspaceFormula {
                            fixed_bytes: paged_invocation_bytes(state, context)?,
                            dimensions: vec![],
                            terms: vec![],
                        },
                        state: state.clone(),
                        capacity: InvocationStateCapacity::decoder_context(context)?,
                    });
                }
            }
            if stage.max_workspace_bytes > 0 {
                // A per-row lease holds one row's workspace.
                let scratch_bytes = if stage.workspace_per_row_bytes > 0 {
                    stage.workspace_per_row_bytes
                } else {
                    stage.max_workspace_bytes
                };
                let scratch_id = u32::try_from(index + 1)
                    .ok()
                    .and_then(|ordinal| max_domain_id.checked_add(ordinal))
                    .ok_or_else(|| fail("scratch domain id overflow"))?;
                domains.push(InvocationWorkspaceDomain::Scratch {
                    id: StateDomainId::new(scratch_id),
                    placement: PlacementPolicy::BackendLocal,
                    alignment_bytes: 64,
                    zero_on_release: false,
                    formula: WorkspaceFormula {
                        fixed_bytes: scratch_bytes,
                        dimensions: vec![],
                        terms: vec![],
                    },
                });
            }
            invocation_stages.push(InvocationStageWorkspace {
                stage: stage.id,
                lease_scope: if stage.selector == StageWorkSelector::PreSequencePreparation {
                    InvocationLeaseScope::PerStageBatch
                } else {
                    InvocationLeaseScope::PerRow
                },
                groups,
                domains,
            });
        }
        profiles.push(InvocationWorkspaceProfile {
            stage_graph_fingerprint: stage_graph_fingerprint(stages)?,
            stages: invocation_stages,
        });
    }
    profiles.sort_unstable_by_key(|profile| profile.stage_graph_fingerprint);
    profiles.dedup();
    let descriptor = CapabilityStateDescriptorV2 {
        abi: CURRENT_INFERENCE_STATE_ABI,
        retained: RetainedStateCapability::Managed {
            contract: retained.clone(),
        },
        invocation: InvocationWorkspaceSet::Bounded { profiles },
    };
    for stages in stage_graphs {
        descriptor.validate_against_stages(stages)?;
    }
    Ok(CohereTranscribe2PhysicalStateSpec {
        retained,
        retained_max_tokens: max_tokens,
        retained_static_domain: COHERE_TRANSCRIBE2_CROSS_STATE_DOMAIN,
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
