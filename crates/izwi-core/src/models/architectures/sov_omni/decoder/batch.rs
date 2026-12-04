//! One decode step's paged attention for every row at once: each layer writes
//! every row's key and value through one slot map and attends every row in
//! one row-invariant decode call, where attending row by row would be 60
//! layers times the rows of eager calls a step. The two domains are two
//! arenas, so a step holds one [`DomainDecodeBatch`] per domain
//! ([`OmniDecodeBatch`]): the sliding layers attend each row's window view in
//! the windowed cache, the full layers its whole context in the full cache.
//! A step's writes in both commit together.

use std::sync::Arc;

use candle_core::Tensor;

use super::state::OmniCaches;
use crate::backends::kv::{
    submit_ordered_after_write, KvSlotMap, KvWriteArgs, KvWriteCompletionCollector,
    PagedKvDecodeArgs,
};
use crate::error::{Error, Result};
use crate::kv::KvDecodeBatchMetadata;
use crate::models::shared::attention::physical::PhysicalPagedKvCache;

/// One domain's side of a decode step.
pub(super) struct DomainDecodeBatch {
    starts: Vec<usize>,
    slots: Arc<dyn KvSlotMap>,
    /// What each row's query sees: its whole context, or its window.
    view: KvDecodeBatchMetadata,
    completions: KvWriteCompletionCollector,
}

impl DomainDecodeBatch {
    /// One token for each cache at its cursor. The caches share one arena
    /// and layer bindings (rows of one model). With `window`, each row's
    /// query sees its last `window` tokens (its own included).
    pub(super) fn new(caches: &[&PhysicalPagedKvCache], window: Option<usize>) -> Result<Self> {
        let Some(first) = caches.first() else {
            return Err(Error::InvalidInput("a decode batch needs a row".into()));
        };
        let layers = first.layer_count();
        for cache in caches {
            if !Arc::ptr_eq(first.arena(), cache.arena()) || cache.layer_count() != layers {
                return Err(Error::InvalidInput(
                    "SOV-Omni decode rows must share one physical arena".into(),
                ));
            }
            for layer in 0..layers {
                if cache.layer_binding(layer)? != first.layer_binding(layer)? {
                    return Err(Error::InvalidInput(
                        "SOV-Omni decode rows bind different layers".into(),
                    ));
                }
            }
        }
        let mut starts = Vec::with_capacity(caches.len());
        let mut logical_slots = Vec::with_capacity(caches.len());
        let mut view = Vec::with_capacity(caches.len());
        for cache in caches {
            let start = cache.context_len();
            starts.push(start);
            logical_slots.extend(cache.slots_for_append(start, 1)?);
            let end = start
                .checked_add(1)
                .ok_or_else(|| Error::InvalidInput("SOV-Omni context overflow".into()))?;
            match window {
                Some(window) => {
                    let (windowed, _) = cache.window_attention_views(start, 1, window)?;
                    view.extend(windowed.sequences);
                }
                None => view.push(cache.sequence_table(end)?),
            }
        }
        let slots = first.arena().lower_slots(&logical_slots)?;
        let completions =
            KvWriteCompletionCollector::new(first.arena().config(), slots.logical_slots())?;
        Ok(Self {
            starts,
            slots,
            view: KvDecodeBatchMetadata { sequences: view },
            completions,
        })
    }

    /// Writes every row's `k` and `v` (`[rows, kv_heads, d]`) at `layer` and
    /// attends every row's `q` over its view. Returns `[rows, heads, d]` in
    /// the KV dtype.
    pub(super) fn attend(
        &mut self,
        cache: &PhysicalPagedKvCache,
        layer: usize,
        [q, k, v]: [&Tensor; 3],
    ) -> Result<Tensor> {
        let batch = &self.view;
        let binding = cache.layer_binding(layer)?;
        let completion = cache.arena().write_slots(
            binding,
            KvWriteArgs {
                keys: k,
                values: v,
                slots: self.slots.as_ref(),
            },
        )?;
        let (output, completion) = submit_ordered_after_write(completion, || {
            cache.arena().paged_decode_row_invariant(
                binding,
                PagedKvDecodeArgs {
                    queries: q,
                    batch,
                    softmax_scale: 1.0,
                    softcap: None,
                },
            )
        })?;
        self.completions.collect(completion)?;
        Ok(output)
    }

    /// The sealed completion of a successful step's writes, and each row's
    /// start.
    fn seal(self) -> Result<(Vec<usize>, Arc<crate::backends::kv::KvWriteBatchCompletion>)> {
        Ok((self.starts, Arc::new(self.completions.seal()?)))
    }

    fn drain(self) -> Result<()> {
        self.completions.drain()
    }
}

/// Both domains' sides of one decode step.
pub(super) struct OmniDecodeBatch {
    pub(super) full: DomainDecodeBatch,
    pub(super) windowed: DomainDecodeBatch,
}

impl OmniDecodeBatch {
    pub(super) fn new(caches: &[&OmniCaches], window: usize) -> Result<Self> {
        let full = caches.iter().map(|c| c.full()).collect::<Vec<_>>();
        let windowed = caches.iter().map(|c| c.windowed()).collect::<Vec<_>>();
        Ok(Self {
            full: DomainDecodeBatch::new(&full, None)?,
            windowed: DomainDecodeBatch::new(&windowed, Some(window))?,
        })
    }

    pub(super) fn of(&mut self, windowed: bool) -> &mut DomainDecodeBatch {
        if windowed {
            &mut self.windowed
        } else {
            &mut self.full
        }
    }

    /// Commits every row's token in both caches after a successful step;
    /// after a failure only drains the submitted writes.
    pub(super) fn finish<T>(self, caches: &mut [&mut OmniCaches], result: Result<T>) -> Result<T> {
        let output = match result {
            Ok(output) => output,
            Err(error) => {
                let drained = self.full.drain().and(self.windowed.drain());
                return match drained {
                    Ok(()) => Err(error),
                    Err(drain) => Err(Error::InferenceError(format!(
                        "SOV-Omni decode failed: {error}; write-fence drain failed: {drain}"
                    ))),
                };
            }
        };
        // Seal both before committing either, so a failed seal commits
        // nothing.
        let sealed_windowed = self.windowed.seal();
        let (starts, full) = self.full.seal()?;
        let (_, windowed) = sealed_windowed?;
        for (cache, start) in caches.iter_mut().zip(starts) {
            cache.commit_shared(start, full.clone(), windowed.clone())?;
        }
        Ok(output)
    }
}
