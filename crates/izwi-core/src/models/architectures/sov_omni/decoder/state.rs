//! A sequence's decoder state: two paged attention domains.
//!
//! * **full** (domain 1): the 10 full-attention layers, 4 KV heads of 512
//!   dims each. Every token's keys and values stay for the life of the
//!   sequence: 80 KiB a token in BF16.
//! * **windowed** (domain 2): the 50 sliding-window layers, 16 KV heads of
//!   256 dims, each query seeing the last 1,024 tokens. 800 KiB a token in
//!   BF16. Every layer of the domain looks back the same distance, so the
//!   engine releases its pages once no query can reach them: a sequence
//!   holds one window of these (0.78 GiB) however long it grows.
//!
//! The split is the model's memory plan, not an optimisation: the weights
//! leave about 21 GiB on an 80 GB card, and a 32k-token sequence that kept
//! every sliding page would need 27.5 GiB by itself.
//!
//! Both domains store rotated keys, and both hold the same positions; one
//! consistency group commits or rolls back a quantum's pages in both
//! together with the row's host decode loop.

use std::sync::Arc;

use candle_core::DType;

use super::super::config::{OmniDecoderConfig, OmniLayerKind};
use crate::backends::kv::KvWriteBatchCompletion;
use crate::backends::BackendKind;
use crate::error::{Error, Result};
use crate::kv::v2::{
    AttentionMask, AttentionPattern, CheckpointPolicy, InferenceStateContract, KeyEncoding,
    PageSizeConstraint, PagedAttentionDomainSpec, PagedAttentionLayerSpec, PlacementPolicy,
    PositionSemantics, PrefixPolicy, StateClock, StateDType, StateDomainHeader, StateDomainId,
    StateDomainSpec, StateGroupId, StateGroupSpec, StateScope, CURRENT_INFERENCE_STATE_ABI,
};
use crate::models::shared::attention::physical::{PhysicalPagedKvCache, PreparedPhysicalPagedStep};

/// Keys and values of the full-attention layers.
pub const FULL_ATTENTION_DOMAIN: StateDomainId = StateDomainId::new(1);
/// Keys and values of the sliding-window layers.
pub const WINDOWED_ATTENTION_DOMAIN: StateDomainId = StateDomainId::new(2);
pub const STATE_GROUP: StateGroupId = StateGroupId::new(1);

fn state_error(message: impl std::fmt::Display) -> Error {
    Error::InferenceError(format!("SOV-Omni state: {message}"))
}

fn as_u32(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::InvalidInput(format!("SOV-Omni {what} exceeds u32")))
}

/// The paged KV dtype per backend: the compute dtype (BF16 on CUDA, F32 on
/// the CPU test reference). Metal never loads the model; F16 is what its
/// arena would take.
pub fn kv_state_dtype(backend: BackendKind) -> StateDType {
    match backend {
        BackendKind::Cpu => StateDType::F32,
        BackendKind::Metal => StateDType::F16,
        BackendKind::Cuda => StateDType::Bf16,
    }
}

/// Where a model layer's keys and values live: which cache, and which of
/// that cache's layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRoute {
    pub windowed: bool,
    pub ordinal: usize,
}

/// Every model layer's route, in layer order.
pub fn layer_routes(config: &OmniDecoderConfig) -> Vec<LayerRoute> {
    let (mut full, mut sliding) = (0, 0);
    config
        .layer_kinds
        .iter()
        .map(|kind| {
            let windowed = *kind == OmniLayerKind::Sliding;
            let counter = if windowed { &mut sliding } else { &mut full };
            let ordinal = *counter;
            *counter += 1;
            LayerRoute { windowed, ordinal }
        })
        .collect()
}

/// `(model layer, KV heads, key dim, value dim)` of the layers of one
/// domain, in physical order.
pub fn domain_layers(
    config: &OmniDecoderConfig,
    windowed: bool,
) -> Vec<(u32, usize, usize, usize)> {
    (0..config.layers())
        .filter(|layer| config.is_sliding(*layer) == windowed)
        .map(|layer| {
            let g = config.geometry(layer);
            (layer as u32, g.kv_heads, g.head_dim, g.head_dim)
        })
        .collect()
}

/// The decoder's retained-state contract with KV stored as `kv_dtype`.
///
/// With `share_prefixes` both domains publish their committed pages so a
/// prompt that begins as an earlier one did can attach that work. The full
/// domain attaches every page up to the shared cursor; the windowed domain
/// attaches the pages of the one window that ends there (its table releases
/// the pages before a window as it moves, so a sequence never holds more).
pub(crate) fn decoder_state_contract(
    config: &OmniDecoderConfig,
    kv_dtype: StateDType,
    preferred_page_tokens: usize,
    share_prefixes: bool,
) -> Result<InferenceStateContract> {
    if config.count(OmniLayerKind::Sliding) == 0 || config.count(OmniLayerKind::Full) == 0 {
        return Err(Error::ModelLoadError(
            "SOV-Omni state: the decoder needs sliding and full attention layers".into(),
        ));
    }
    let preferred = as_u32(preferred_page_tokens.max(1), "page size")?;
    let layers = |windowed: bool| -> Result<Vec<PagedAttentionLayerSpec>> {
        (0..config.layers())
            .filter(|layer| config.is_sliding(*layer) == windowed)
            .map(|layer| {
                let g = config.geometry(layer);
                Ok(PagedAttentionLayerSpec {
                    model_layer: as_u32(layer, "model layer")?,
                    query_heads: as_u32(g.heads, "query heads")?,
                    kv_heads: as_u32(g.kv_heads, "KV heads")?,
                    key_head_dim: as_u32(g.head_dim, "head dim")?,
                    value_head_dim: as_u32(g.head_dim, "head dim")?,
                    pattern: match g.window {
                        Some(window) => AttentionPattern::SlidingWindow {
                            window_tokens: as_u32(window, "window")?,
                        },
                        None => AttentionPattern::Full,
                    },
                    mask: AttentionMask::Causal,
                    key_encoding: KeyEncoding::Rotary {
                        rotary_dim: as_u32(2 * g.rotary_pairs, "rotary dim")?,
                    },
                    attention_logit_softcap: None,
                })
            })
            .collect()
    };
    let domain = |id: StateDomainId, windowed: bool| -> Result<StateDomainSpec> {
        Ok(StateDomainSpec::PagedAttention(PagedAttentionDomainSpec {
            header: StateDomainHeader {
                id,
                scope: StateScope::Retained,
                clock: StateClock::DecoderTokens,
                placement: PlacementPolicy::BackendLocalWithHostOffload,
                prefix: if share_prefixes {
                    PrefixPolicy::CommittedPages {
                        positions: PositionSemantics::Absolute,
                    }
                } else {
                    PrefixPolicy::Disabled
                },
                checkpoint: CheckpointPolicy::Transactional,
            },
            layers: layers(windowed)?,
            page_size: PageSizeConstraint {
                min_tokens: 1,
                preferred_tokens: preferred,
                max_tokens: preferred.max(256),
                multiple_of: 1,
            },
            accepted_dtypes: vec![kv_dtype],
        }))
    };
    let contract = InferenceStateContract {
        abi: CURRENT_INFERENCE_STATE_ABI,
        domains: vec![
            domain(FULL_ATTENTION_DOMAIN, false)?,
            domain(WINDOWED_ATTENTION_DOMAIN, true)?,
        ],
        groups: vec![StateGroupSpec {
            id: STATE_GROUP,
            domains: vec![FULL_ATTENTION_DOMAIN, WINDOWED_ATTENTION_DOMAIN],
            prefix_shareable: false,
        }],
    };
    contract.validate()?;
    Ok(contract)
}

/// KV bytes per token of one domain's layers in `kv_dtype`.
pub fn kv_bytes_per_token(config: &OmniDecoderConfig, windowed: bool, kv_dtype: DType) -> u64 {
    (0..config.layers())
        .filter(|layer| config.is_sliding(*layer) == windowed)
        .map(|layer| {
            let g = config.geometry(layer);
            (2 * g.kv_heads * g.head_dim * kv_dtype.size_in_bytes()) as u64
        })
        .sum()
}

/// A sequence's keys and values: the full-attention layers in `full`, the
/// sliding-window layers in `windowed`. Both always hold the same number of
/// positions; the windowed one may have let old pages go.
pub struct OmniCaches {
    full: PhysicalPagedKvCache,
    windowed: PhysicalPagedKvCache,
}

/// One prepared append over [`OmniCaches`].
pub struct OmniPrepared {
    pub(crate) full: PreparedPhysicalPagedStep,
    pub(crate) windowed: PreparedPhysicalPagedStep,
}

impl OmniCaches {
    pub fn new(full: PhysicalPagedKvCache, windowed: PhysicalPagedKvCache) -> Result<Self> {
        if windowed.context_len() != full.context_len() {
            return Err(state_error(format!(
                "the windowed cache holds {} tokens, the full one {}",
                windowed.context_len(),
                full.context_len()
            )));
        }
        Ok(Self { full, windowed })
    }

    pub fn full(&self) -> &PhysicalPagedKvCache {
        &self.full
    }

    pub fn windowed(&self) -> &PhysicalPagedKvCache {
        &self.windowed
    }

    pub fn of(&self, windowed: bool) -> &PhysicalPagedKvCache {
        if windowed {
            &self.windowed
        } else {
            &self.full
        }
    }

    pub fn context_len(&self) -> usize {
        self.full.context_len()
    }

    /// Whether `next` is the same sequence's reservation for its next
    /// quantum: the same arenas and length.
    pub fn continued_by(&self, next: &Self) -> bool {
        let same = |a: &PhysicalPagedKvCache, b: &PhysicalPagedKvCache| {
            a.arena().id() == b.arena().id() && a.context_len() == b.context_len()
        };
        same(&self.full, &next.full) && same(&self.windowed, &next.windowed)
    }

    /// Checks that the caches cover exactly the model's layers in this
    /// layout.
    pub fn validate(&self, config: &OmniDecoderConfig) -> Result<()> {
        self.full
            .validate_sparse_model_layers(&domain_layers(config, false))?;
        self.windowed
            .validate_sparse_model_layers(&domain_layers(config, true))
    }

    pub fn prepare_append(&self, start: usize, tokens: usize) -> Result<OmniPrepared> {
        Ok(OmniPrepared {
            full: self.full.prepare_append(start, tokens)?,
            windowed: self.windowed.prepare_append(start, tokens)?,
        })
    }

    pub fn commit(&mut self, prepared: OmniPrepared) -> Result<()> {
        self.full.commit_prepared(prepared.full)?;
        self.windowed.commit_prepared(prepared.windowed)
    }

    /// Aborts both appends; the first failure is returned.
    pub fn abort(&mut self, prepared: OmniPrepared) -> Result<()> {
        let full = self.full.abort_prepared(prepared.full);
        let windowed = self.windowed.abort_prepared(prepared.windowed);
        full.and(windowed)
    }

    /// Commits one token at `position` whose writes a batched step made and
    /// the sealed completions vouch for.
    pub(crate) fn commit_shared(
        &mut self,
        position: usize,
        full: Arc<KvWriteBatchCompletion>,
        windowed: Arc<KvWriteBatchCompletion>,
    ) -> Result<()> {
        self.full.commit_shared_completion(position, 1, full)?;
        self.windowed
            .commit_shared_completion(position, 1, windowed)
    }

    pub(crate) fn take_completed_writes(&mut self) -> Vec<Arc<KvWriteBatchCompletion>> {
        let mut writes = self.full.take_completed_writes();
        writes.extend(self.windowed.take_completed_writes());
        writes
    }

    pub(crate) fn split_mut(&mut self) -> (&mut PhysicalPagedKvCache, &mut PhysicalPagedKvCache) {
        (&mut self.full, &mut self.windowed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_published_contract_splits_sliding_and_full_layers() {
        let config = super::super::super::config::tests::published();
        let contract =
            decoder_state_contract(&config.decoder, StateDType::Bf16, 16, false).unwrap();
        let layers = |index: usize| match &contract.domains[index] {
            StateDomainSpec::PagedAttention(attention) => attention.layers.clone(),
            _ => panic!("paged domains only"),
        };
        let (full, windowed) = (layers(0), layers(1));
        assert_eq!((full.len(), windowed.len()), (10, 50));
        assert_eq!(
            full.iter().map(|l| l.model_layer).collect::<Vec<_>>(),
            vec![5, 11, 17, 23, 29, 35, 41, 47, 53, 59]
        );
        for spec in &full {
            assert_eq!((spec.query_heads, spec.kv_heads), (32, 4));
            assert_eq!((spec.key_head_dim, spec.value_head_dim), (512, 512));
            assert_eq!(spec.pattern, AttentionPattern::Full);
            assert_eq!(spec.key_encoding, KeyEncoding::Rotary { rotary_dim: 128 });
        }
        for spec in &windowed {
            assert_eq!((spec.query_heads, spec.kv_heads), (32, 16));
            assert_eq!(spec.key_head_dim, 256);
            assert_eq!(
                spec.pattern,
                AttentionPattern::SlidingWindow {
                    window_tokens: 1024
                }
            );
            assert_eq!(spec.key_encoding, KeyEncoding::Rotary { rotary_dim: 256 });
            assert!(spec.attention_logit_softcap.is_none());
        }
        // 80 KiB and 800 KiB of BF16 KV per token.
        assert_eq!(
            kv_bytes_per_token(&config.decoder, false, DType::BF16),
            80 * 1024
        );
        assert_eq!(
            kv_bytes_per_token(&config.decoder, true, DType::BF16),
            800 * 1024
        );
        assert!(contract
            .domains
            .iter()
            .all(|d| d.header().prefix == PrefixPolicy::Disabled));
        // Shared prefixes publish the full domain's pages only.
        let shared = decoder_state_contract(&config.decoder, StateDType::Bf16, 16, true).unwrap();
        assert!(matches!(
            shared.domains[0].header().prefix,
            PrefixPolicy::CommittedPages { .. }
        ));
        assert_eq!(shared.domains[1].header().prefix, PrefixPolicy::Disabled);
    }

    #[test]
    fn layers_route_to_their_domain_in_order() {
        let config = super::super::super::config::tests::published();
        let routes = layer_routes(&config.decoder);
        assert_eq!(
            routes[0],
            LayerRoute {
                windowed: true,
                ordinal: 0
            }
        );
        assert_eq!(
            routes[5],
            LayerRoute {
                windowed: false,
                ordinal: 0
            }
        );
        assert_eq!(
            routes[6],
            LayerRoute {
                windowed: true,
                ordinal: 5
            }
        );
        assert_eq!(
            routes[59],
            LayerRoute {
                windowed: false,
                ordinal: 9
            }
        );
        assert_eq!(domain_layers(&config.decoder, false).len(), 10);
        assert_eq!(domain_layers(&config.decoder, true)[5].0, 6);
    }
}
