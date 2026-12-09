//! Model-neutral session view over scheduler-owned paged-attention storage.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use candle_core::Tensor;

use crate::backends::kv::{
    submit_ordered_after_write, KvArena, KvSlotMap, KvWriteArgs, KvWriteBatchCompletion,
    KvWriteCompletionCollector, PagedKvBiasedDecodeArgs, PagedKvDecodeArgs, PagedKvPrefillArgs,
    PagedKvPrefillRow,
};
use crate::error::{Error, Result};
use crate::kv::{
    CacheBlockRef, KvArenaId, KvDecodeBatchMetadata, KvLayerBinding, KvSequenceBlockTable,
    KvSlotRef,
};

/// One immutable append/decode view lowered once and reused by every model
/// layer in an execution quantum.
pub(crate) struct PreparedPhysicalPagedStep {
    arena: KvArenaId,
    logical_generation: u32,
    start_pos: usize,
    token_count: usize,
    slots: Arc<dyn KvSlotMap>,
    decode: KvDecodeBatchMetadata,
    prefill: Vec<PagedKvPrefillRow>,
    completions: KvWriteCompletionCollector,
}

/// A generation-pinned logical block table over one physical paged-attention
/// arena. Models retain only this view; K/V tensors remain backend-owned.
pub struct PhysicalPagedKvCache {
    view_id: u64,
    pub(crate) arena: Arc<dyn KvArena>,
    layer_bindings: Vec<KvLayerBinding>,
    pub(crate) blocks: Vec<CacheBlockRef>,
    window_start: usize,
    context_len: usize,
    logical_generation: u32,
    completed_writes: Vec<Arc<KvWriteBatchCompletion>>,
}

/// Stable authority shared by successive cache views of one managed sequence.
/// The first physical page is reserved exclusively to that sequence for its
/// lifetime; later growth may append pages but cannot change this identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PhysicalPagedKvSequenceAuthority {
    arena: KvArenaId,
    group: crate::kv::KvGroupId,
    first_block: CacheBlockRef,
}

static NEXT_PHYSICAL_PAGED_KV_VIEW_ID: AtomicU64 = AtomicU64::new(1);

/// Logical rollback point for a cache whose submitted writes are already
/// backend-fenced. The physical pages remain owned by the cache; restoring a
/// checkpoint only rewinds its block-table view and completion receipts.
#[derive(Debug, Clone)]
pub(crate) struct PhysicalPagedKvCheckpoint {
    arena: KvArenaId,
    blocks: Vec<CacheBlockRef>,
    window_start: usize,
    context_len: usize,
    completed_write_count: usize,
}

impl PhysicalPagedKvCache {
    /// A private cache on `device` for a load-time numeric probe: `layers`
    /// layers of `kv_heads` x `head_dim` K/V in `dtype`, room for `tokens`
    /// tokens in whole pages of the engine's default size, so the probe runs
    /// the paged kernels the model will (CUDA's paged decode takes only 16-,
    /// 32- and 64-token pages). It lives only for the probe, outside any
    /// lifecycle-owned arena; a few hundred KB at probe sizes.
    pub(crate) fn scratch_for_probe(
        device: &candle_core::Device,
        dtype: candle_core::DType,
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        tokens: usize,
    ) -> Result<Self> {
        use crate::backends::kv::{KvArenaConfig, KvLayerConfig};
        use crate::backends::{backend_kind_for_device, BackendKind};

        let u32_of = |value: usize, what: &str| {
            u32::try_from(value)
                .map_err(|_| Error::InvalidInput(format!("probe cache {what} exceeds u32")))
        };
        let backend = backend_kind_for_device(device);
        let page_tokens = crate::engine::DEFAULT_KV_PAGE_TOKENS;
        let pages = u32_of(tokens.max(1).div_ceil(page_tokens), "page count")?;
        let bindings = (0..layers)
            .map(|layer| {
                let layer = u32_of(layer, "layer")?;
                Ok(KvLayerBinding {
                    model_layer: layer,
                    physical_layer: layer,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let config = KvArenaConfig {
            id: KvArenaId {
                // Never registered with the engine: a fixed identity that no
                // loaded model instance takes.
                model_instance: crate::engine::ModelInstanceId::new(u64::MAX),
                backend,
                // Metal's location is a registry id, which the arena does
                // not compare; it only requires an explicit ordinal.
                device_ordinal: match device.location() {
                    candle_core::DeviceLocation::Cpu => None,
                    candle_core::DeviceLocation::Cuda { gpu_id } => {
                        Some(u32_of(gpu_id, "CUDA device ordinal")?)
                    }
                    candle_core::DeviceLocation::Metal { .. } => Some(0),
                },
                generation: 1,
            },
            group: crate::kv::KvGroupId::new(0),
            page_tokens: u32_of(page_tokens, "page size")?,
            capacity_pages: pages,
            growth: None,
            dtype,
            layers: bindings
                .iter()
                .map(|binding| {
                    Ok(KvLayerConfig {
                        binding: *binding,
                        num_kv_heads: u32_of(kv_heads, "KV head count")?,
                        key_head_dim: u32_of(head_dim, "head dimension")?,
                        value_head_dim: u32_of(head_dim, "head dimension")?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let arena: Arc<dyn KvArena> = match backend {
            BackendKind::Cpu => Arc::new(crate::backends::kv::CpuKvArena::new(config)?),
            #[cfg(any(feature = "cuda", feature = "metal"))]
            BackendKind::Metal | BackendKind::Cuda => Arc::new(
                crate::backends::kv::CandleAcceleratorKvArena::new_mutation_only(
                    config,
                    device.clone(),
                )?,
            ),
            #[cfg(not(any(feature = "cuda", feature = "metal")))]
            BackendKind::Metal | BackendKind::Cuda => {
                return Err(Error::InvalidInput(
                    "probe cache on an accelerator needs the cuda or metal feature".into(),
                ));
            }
        };
        let blocks = (0..pages)
            .map(|index| CacheBlockRef {
                arena: arena.id(),
                group: arena.config().group,
                index,
                slot_generation: 1,
            })
            .collect();
        Self::new(arena, bindings, blocks, 0)
    }

    pub fn new(
        arena: Arc<dyn KvArena>,
        layer_bindings: Vec<KvLayerBinding>,
        blocks: Vec<CacheBlockRef>,
        context_len: usize,
    ) -> Result<Self> {
        Self::new_windowed(arena, layer_bindings, blocks, 0, context_len)
    }

    pub fn new_windowed(
        arena: Arc<dyn KvArena>,
        layer_bindings: Vec<KvLayerBinding>,
        blocks: Vec<CacheBlockRef>,
        window_start: usize,
        context_len: usize,
    ) -> Result<Self> {
        if layer_bindings.is_empty() {
            return Err(Error::InvalidInput(
                "physical paged cache has no layer bindings".to_string(),
            ));
        }
        if blocks.is_empty() {
            return Err(Error::InvalidInput(
                "physical paged cache has no physical blocks".to_string(),
            ));
        }
        let arena_id = arena.id();
        let group = arena.config().group;
        let mut unique_blocks = HashSet::with_capacity(blocks.len());
        for block in &blocks {
            if block.arena != arena_id || block.group != group {
                return Err(Error::InvalidInput(
                    "physical paged cache block belongs to another arena or group".to_string(),
                ));
            }
            if block.index >= arena.config().capacity_pages {
                return Err(Error::InvalidInput(format!(
                    "physical paged cache block {} exceeds arena capacity {}",
                    block.index,
                    arena.config().capacity_pages
                )));
            }
            if !unique_blocks.insert(*block) {
                return Err(Error::InvalidInput(
                    "physical paged cache block table contains a duplicate block".to_string(),
                ));
            }
        }
        if window_start > context_len {
            return Err(Error::InvalidInput(
                "physical paged cache window starts after its context".to_string(),
            ));
        }
        let page_tokens = arena.config().page_tokens as usize;
        let first_page_start = (window_start / page_tokens)
            .checked_mul(page_tokens)
            .ok_or_else(|| Error::InvalidInput("physical page start overflow".into()))?;
        let capacity_end = blocks
            .len()
            .checked_mul(page_tokens)
            .and_then(|capacity| first_page_start.checked_add(capacity))
            .ok_or_else(|| Error::InvalidInput("physical paged cache capacity overflow".into()))?;
        if context_len > capacity_end {
            return Err(Error::InvalidInput(format!(
                "physical paged cache context {context_len} exceeds capacity end {capacity_end}"
            )));
        }
        let mut previous_model_layer = None;
        for (expected_physical, binding) in layer_bindings.iter().enumerate() {
            if previous_model_layer.is_some_and(|previous| binding.model_layer <= previous)
                || binding.physical_layer as usize != expected_physical
            {
                return Err(Error::InvalidInput(format!(
                    "physical layer bindings must have increasing model layers and dense physical ordinals; got {}:{} at ordinal {}",
                    binding.model_layer, binding.physical_layer, expected_physical
                )));
            }
            previous_model_layer = Some(binding.model_layer);
        }
        Ok(Self {
            view_id: NEXT_PHYSICAL_PAGED_KV_VIEW_ID.fetch_add(1, Ordering::Relaxed),
            arena,
            layer_bindings,
            blocks,
            window_start,
            context_len,
            logical_generation: 1,
            completed_writes: Vec::new(),
        })
    }

    /// Process-local authority for this concrete logical cache view.
    ///
    /// Multiple sequences normally share an arena, so the arena identifier is
    /// insufficient for authenticating a transactional checkpoint. The view
    /// identifier remains stable while this cache is moved and is never copied
    /// into another independently constructed cache.
    pub(crate) fn view_id(&self) -> u64 {
        self.view_id
    }

    /// Changes whenever a logical rollback or page rotation invalidates a
    /// previously prepared/verified view, including a same-length rewrite.
    pub(crate) fn logical_generation(&self) -> u64 {
        u64::from(self.logical_generation)
    }

    pub(crate) fn sequence_authority(&self) -> PhysicalPagedKvSequenceAuthority {
        PhysicalPagedKvSequenceAuthority {
            arena: self.arena.id(),
            group: self.arena.config().group,
            first_block: self.blocks[0],
        }
    }

    pub fn context_len(&self) -> usize {
        self.context_len
    }

    pub fn capacity_tokens(&self) -> usize {
        let page_tokens = self.arena.config().page_tokens as usize;
        (self.window_start / page_tokens) * page_tokens + self.blocks.len() * page_tokens
    }

    pub fn window_start(&self) -> usize {
        self.window_start
    }

    pub(crate) fn logical_checkpoint(&self) -> PhysicalPagedKvCheckpoint {
        PhysicalPagedKvCheckpoint {
            arena: self.arena.id(),
            blocks: self.blocks.clone(),
            window_start: self.window_start,
            context_len: self.context_len,
            completed_write_count: self.completed_writes.len(),
        }
    }

    /// Restore one earlier logical view after all writes since that checkpoint
    /// have been sealed. Discarded suffix pages may be overwritten by the next
    /// append; incrementing the generation invalidates any older preparation.
    pub(crate) fn restore_logical_checkpoint(
        &mut self,
        checkpoint: PhysicalPagedKvCheckpoint,
    ) -> Result<()> {
        if checkpoint.arena != self.arena.id()
            || checkpoint.completed_write_count > self.completed_writes.len()
            || checkpoint.context_len > self.context_len
        {
            return Err(Error::InvalidInput(
                "physical paged rollback checkpoint is stale or foreign".into(),
            ));
        }
        self.logical_generation = self
            .logical_generation
            .checked_add(1)
            .ok_or_else(|| Error::InvalidInput("physical rollback generation overflow".into()))?;
        self.blocks = checkpoint.blocks;
        self.window_start = checkpoint.window_start;
        self.context_len = checkpoint.context_len;
        self.completed_writes
            .truncate(checkpoint.completed_write_count);
        Ok(())
    }

    /// Retain an accepted prefix of an already verified append. Every receipt
    /// was sealed (and its backend work waited) before entering this cache.
    /// Project those proofs onto the retained rows so the executor can validate
    /// exact slot coverage without acknowledging discarded or rewritten rows.
    pub(crate) fn truncate_verified_prefix(&mut self, context_len: usize) -> Result<()> {
        if context_len < self.window_start || context_len > self.context_len {
            return Err(Error::InvalidInput(
                "verified prefix falls outside the physical cache context".into(),
            ));
        }
        let generation = self
            .logical_generation
            .checked_add(1)
            .ok_or_else(|| Error::InvalidInput("physical prefix generation overflow".into()))?;
        let page_tokens = self.arena.config().page_tokens as usize;
        let first_page_start = (self.window_start / page_tokens) * page_tokens;
        let visible = |slot: &KvSlotRef| {
            self.blocks
                .iter()
                .position(|block| *block == slot.block)
                .is_some_and(|page| {
                    let position = first_page_start + page * page_tokens + slot.offset as usize;
                    position >= self.window_start && position < context_len
                })
        };
        let mut retained = Vec::with_capacity(self.completed_writes.len());
        for completion in &self.completed_writes {
            let slots = completion.slots();
            let mut index = 0;
            while index < slots.len() {
                if !visible(&slots[index]) {
                    index += 1;
                    continue;
                }
                let start = index;
                while index < slots.len() && visible(&slots[index]) {
                    index += 1;
                }
                retained.push(Arc::new(
                    completion.project_slot_range(start, index - start)?,
                ));
            }
        }
        self.context_len = context_len;
        self.logical_generation = generation;
        self.completed_writes = retained;
        Ok(())
    }

    /// Recycle fully invisible leading pages before a sliding-window append.
    /// The arena keeps one spare page beyond the logical attention window so
    /// the partially visible leading and newly written trailing pages can
    /// coexist. Page identities rotate; absolute positions and context length
    /// remain monotonic.
    pub(crate) fn advance_sliding_window_for_append(
        &mut self,
        start_pos: usize,
        token_count: usize,
        window_tokens: usize,
    ) -> Result<()> {
        if start_pos != self.context_len || token_count == 0 || window_tokens == 0 {
            return Err(Error::InvalidInput(
                "physical sliding-window rotation received an invalid append".into(),
            ));
        }
        let end_pos = start_pos
            .checked_add(token_count)
            .ok_or_else(|| Error::InvalidInput("physical paged context overflow".into()))?;
        let page_tokens = self.arena.config().page_tokens as usize;
        let first_query_end = start_pos
            .checked_add(1)
            .ok_or_else(|| Error::InvalidInput("physical paged context overflow".into()))?;
        let visible_start = first_query_end.saturating_sub(window_tokens);

        while end_pos > self.capacity_tokens() {
            let next_window_start = self
                .window_start
                .checked_add(page_tokens)
                .ok_or_else(|| Error::InvalidInput("physical window overflow".into()))?;
            if next_window_start > visible_start {
                return Err(Error::InvalidInput(
                    "physical sliding-window cache needs one spare page beyond the visible window"
                        .into(),
                ));
            }
            self.blocks.rotate_left(1);
            self.window_start = next_window_start;
            self.logical_generation = self
                .logical_generation
                .checked_add(1)
                .ok_or_else(|| Error::InvalidInput("physical window generation overflow".into()))?;
        }
        Ok(())
    }

    pub fn arena(&self) -> &Arc<dyn KvArena> {
        &self.arena
    }

    pub(crate) fn validate_model(
        &self,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if self.layer_bindings.len() != num_layers || self.arena.config().layers.len() != num_layers
        {
            return Err(Error::InvalidInput(format!(
                "physical paged cache has {} layers for a {num_layers}-layer model",
                self.layer_bindings.len()
            )));
        }
        for (binding, layer) in self
            .layer_bindings
            .iter()
            .zip(self.arena.config().layers.iter())
        {
            if layer.binding != *binding
                || layer.num_kv_heads as usize != num_kv_heads
                || layer.key_head_dim as usize != head_dim
                || layer.value_head_dim as usize != head_dim
            {
                return Err(Error::InvalidInput(
                    "physical paged cache geometry does not match the loaded model".to_string(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_sparse_model(
        &self,
        model_layers: &[u32],
        num_kv_heads: usize,
        key_head_dim: usize,
        value_head_dim: usize,
    ) -> Result<()> {
        let layers = model_layers
            .iter()
            .map(|model_layer| (*model_layer, num_kv_heads, key_head_dim, value_head_dim))
            .collect::<Vec<_>>();
        self.validate_sparse_model_layers(&layers)
    }

    pub(crate) fn validate_sparse_model_layers(
        &self,
        model_layers: &[(u32, usize, usize, usize)],
    ) -> Result<()> {
        if self.layer_bindings.len() != model_layers.len()
            || self.arena.config().layers.len() != model_layers.len()
        {
            return Err(Error::InvalidInput(
                "physical paged cache does not cover every sparse attention layer".into(),
            ));
        }
        for ((binding, layer), (model_layer, num_kv_heads, key_head_dim, value_head_dim)) in self
            .layer_bindings
            .iter()
            .zip(self.arena.config().layers.iter())
            .zip(model_layers)
        {
            if layer.binding != *binding
                || binding.model_layer != *model_layer
                || layer.num_kv_heads as usize != *num_kv_heads
                || layer.key_head_dim as usize != *key_head_dim
                || layer.value_head_dim as usize != *value_head_dim
            {
                return Err(Error::InvalidInput(
                    "physical paged cache geometry does not match the sparse attention model"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn slots_for_append(
        &self,
        start_pos: usize,
        token_count: usize,
    ) -> Result<Vec<KvSlotRef>> {
        if start_pos != self.context_len {
            return Err(Error::InvalidInput(format!(
                "physical paged append starts at {start_pos}, expected {}",
                self.context_len
            )));
        }
        self.slots_from(start_pos, token_count)
    }

    /// Slots for an append at `start_pos`, which may lie past appends written
    /// but not yet committed: pipelined decode queues step k+1 before it
    /// commits step k. Commits stay in order (see
    /// [`Self::commit_shared_completion`]).
    pub(crate) fn slots_for_queued_append(
        &self,
        start_pos: usize,
        token_count: usize,
    ) -> Result<Vec<KvSlotRef>> {
        if start_pos < self.context_len {
            return Err(Error::InvalidInput(format!(
                "physical paged append at {start_pos} precedes the committed context {}",
                self.context_len
            )));
        }
        self.slots_from(start_pos, token_count)
    }

    fn slots_from(&self, start_pos: usize, token_count: usize) -> Result<Vec<KvSlotRef>> {
        let end = start_pos
            .checked_add(token_count)
            .ok_or_else(|| Error::InvalidInput("physical paged context overflow".into()))?;
        if end > self.capacity_tokens() {
            // The sequence outgrew the state its load fitted: a capacity
            // refusal (503), not a malformed request.
            return Err(Error::Overloaded(format!(
                "physical paged append ends at {end}, beyond capacity {}",
                self.capacity_tokens()
            )));
        }
        let page_tokens = self.arena.config().page_tokens as usize;
        let first_logical_page = self.window_start / page_tokens;
        (start_pos..end)
            .map(|position| {
                let logical_page = position / page_tokens;
                let table_index =
                    logical_page
                        .checked_sub(first_logical_page)
                        .ok_or_else(|| {
                            Error::InvalidInput(
                                "physical paged append precedes its cache window".into(),
                            )
                        })?;
                Ok(KvSlotRef {
                    block: *self.blocks.get(table_index).ok_or_else(|| {
                        Error::InvalidInput("physical paged append exceeds its block table".into())
                    })?,
                    offset: u32::try_from(position % page_tokens).map_err(|_| {
                        Error::InvalidInput("physical page offset exceeds u32".into())
                    })?,
                })
            })
            .collect()
    }

    pub(crate) fn sequence_table(&self, context_len: usize) -> Result<KvSequenceBlockTable> {
        self.sequence_table_from(self.window_start, context_len)
    }

    pub(crate) fn sequence_table_with_window(
        &self,
        context_len: usize,
        window_tokens: usize,
    ) -> Result<KvSequenceBlockTable> {
        if window_tokens == 0 {
            return Err(Error::InvalidInput(
                "physical paged sliding window cannot be zero".into(),
            ));
        }
        self.sequence_table_from(
            context_len
                .saturating_sub(window_tokens)
                .max(self.window_start),
            context_len,
        )
    }

    fn sequence_table_from(
        &self,
        visible_start: usize,
        context_len: usize,
    ) -> Result<KvSequenceBlockTable> {
        if visible_start < self.window_start
            || context_len <= visible_start
            || context_len > self.capacity_tokens()
        {
            return Err(Error::InvalidInput(format!(
                "physical paged decode context {context_len} is outside cache capacity"
            )));
        }
        let page_tokens = self.arena.config().page_tokens as usize;
        let allocated_first_page = self.window_start / page_tokens;
        let visible_first_page = visible_start / page_tokens;
        let first_block = visible_first_page
            .checked_sub(allocated_first_page)
            .ok_or_else(|| {
                Error::InvalidInput("physical visible window precedes its allocation".into())
            })?;
        let first_page_offset = visible_start % page_tokens;
        let visible_tokens = context_len - visible_start;
        let required_pages = (first_page_offset + visible_tokens).div_ceil(page_tokens);
        let end_block = first_block
            .checked_add(required_pages)
            .ok_or_else(|| Error::InvalidInput("physical visible page range overflow".into()))?;
        Ok(KvSequenceBlockTable {
            blocks: self
                .blocks
                .get(first_block..end_block)
                .ok_or_else(|| {
                    Error::InvalidInput("physical visible window exceeds its block table".into())
                })?
                .to_vec(),
            first_page_offset: u32::try_from(first_page_offset).map_err(|_| {
                Error::InvalidInput("physical first-page offset exceeds u32".into())
            })?,
            context_len: u32::try_from(visible_tokens)
                .map_err(|_| Error::InvalidInput("physical context length exceeds u32".into()))?,
        })
    }

    /// Layers this cache binds.
    pub(crate) fn layer_count(&self) -> usize {
        self.layer_bindings.len()
    }

    pub(crate) fn layer_binding(&self, layer_idx: usize) -> Result<KvLayerBinding> {
        self.layer_bindings.get(layer_idx).copied().ok_or_else(|| {
            Error::InvalidInput(format!(
                "physical paged cache has no binding for layer {layer_idx}"
            ))
        })
    }

    pub(crate) fn prepare_append(
        &self,
        start_pos: usize,
        token_count: usize,
    ) -> Result<PreparedPhysicalPagedStep> {
        self.prepare_append_visible(start_pos, token_count, self.window_start)
    }

    /// Prepare a sliding-window append without changing cache allocation or
    /// write coordinates. Multi-token appends carry one canonical prefill row;
    /// backend lowering advances its left edge independently for each query.
    pub(crate) fn prepare_append_with_window(
        &self,
        start_pos: usize,
        token_count: usize,
        window_tokens: usize,
    ) -> Result<PreparedPhysicalPagedStep> {
        if window_tokens == 0 {
            return Err(Error::InvalidInput(
                "physical paged sliding window cannot be zero".into(),
            ));
        }
        let mut prepared = self.prepare_append(start_pos, token_count)?;
        let (decode, prefill) =
            self.window_attention_views(start_pos, token_count, window_tokens)?;
        prepared.decode = decode;
        prepared.prefill = prefill;
        Ok(prepared)
    }

    fn prepare_append_visible(
        &self,
        start_pos: usize,
        token_count: usize,
        visible_start: usize,
    ) -> Result<PreparedPhysicalPagedStep> {
        if token_count == 0 {
            return Err(Error::InvalidInput(
                "physical paged append cannot prepare zero tokens".into(),
            ));
        }
        let end_pos = start_pos
            .checked_add(token_count)
            .ok_or_else(|| Error::InvalidInput("physical paged context overflow".into()))?;
        let slots = self
            .arena
            .lower_slots(&self.slots_for_append(start_pos, token_count)?)?;
        let table = self.sequence_table_from(visible_start, end_pos)?;
        let query_len = u32::try_from(token_count)
            .map_err(|_| Error::InvalidInput("physical paged query length exceeds u32".into()))?;
        let completions =
            KvWriteCompletionCollector::new(self.arena.config(), slots.logical_slots())?;
        Ok(PreparedPhysicalPagedStep {
            arena: self.arena.id(),
            logical_generation: self.logical_generation,
            start_pos,
            token_count,
            slots,
            decode: KvDecodeBatchMetadata {
                sequences: vec![table.clone()],
            },
            prefill: vec![PagedKvPrefillRow {
                blocks: table.blocks,
                first_page_offset: table.first_page_offset,
                query_start: 0,
                query_len,
                context_len: table.context_len,
            }],
            completions,
        })
    }

    pub(crate) fn window_attention_views(
        &self,
        start_pos: usize,
        token_count: usize,
        window_tokens: usize,
    ) -> Result<(KvDecodeBatchMetadata, Vec<PagedKvPrefillRow>)> {
        if token_count == 0 || window_tokens == 0 {
            return Err(Error::InvalidInput(
                "physical paged window requires non-zero tokens and window size".into(),
            ));
        }
        let end_pos = start_pos
            .checked_add(token_count)
            .ok_or_else(|| Error::InvalidInput("physical paged context overflow".into()))?;
        let first_query_end = start_pos
            .checked_add(1)
            .ok_or_else(|| Error::InvalidInput("physical paged context overflow".into()))?;
        let visible_start = first_query_end
            .saturating_sub(window_tokens)
            .max(self.window_start);
        let table = self.sequence_table_from(visible_start, end_pos)?;
        let query_len = u32::try_from(token_count)
            .map_err(|_| Error::InvalidInput("physical paged query length exceeds u32".into()))?;
        // A prefill is told the window and clips every query to its own, so
        // on CUDA its view begins at the start of the page that holds the
        // first visible key: the keys before it in that page are outside
        // every query's window. A view that begins inside a page cannot take
        // the FlashAttention path, and the kernel it fell to ran a 512-token
        // span of SOV-Omni's fifty windowed layers in 1.3 s against 10 ms
        // (H100). A decode row is not told the window and keeps the exact
        // view.
        let page_tokens = self.arena.config().page_tokens as usize;
        let leading = visible_start % page_tokens;
        let prefill = if token_count > 1
            && leading != 0
            && self.arena.backend_kind() == crate::backends::BackendKind::Cuda
        {
            PagedKvPrefillRow {
                blocks: table.blocks.clone(),
                first_page_offset: 0,
                query_start: 0,
                query_len,
                context_len: table.context_len
                    + u32::try_from(leading).map_err(|_| {
                        Error::InvalidInput("physical first-page offset exceeds u32".into())
                    })?,
            }
        } else {
            PagedKvPrefillRow {
                blocks: table.blocks.clone(),
                first_page_offset: table.first_page_offset,
                query_start: 0,
                query_len,
                context_len: table.context_len,
            }
        };
        Ok((
            KvDecodeBatchMetadata {
                sequences: vec![table],
            },
            vec![prefill],
        ))
    }

    /// Write one layer's projected K/V directly into its prepared physical
    /// slots and execute causal attention against the same authoritative pages.
    ///
    /// The tensors are token-major: queries are `[tokens, query_heads, dim]`
    /// and keys/values are `[tokens, kv_heads, dim]`. Multi-token calls use the
    /// page-native ragged prefill/extend operation, including non-zero-prefix
    /// continuation; one-token calls use the batched decode operation.
    pub(crate) fn write_and_attend(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        softmax_scale: f32,
    ) -> Result<Tensor> {
        self.write_and_attend_with_semantics(
            layer_idx,
            prepared,
            queries,
            keys,
            values,
            softmax_scale,
            None,
            None,
        )
    }

    /// [`Self::write_and_attend`] whose one-token decode is batch-invariant
    /// (`KvArena::paged_decode_row_invariant`): the row's output depends on
    /// its own context only, never on how the backend would split a batch
    /// (CUDA's split decode partitions it from its own length). Multi-token
    /// calls are the same page-native prefill.
    pub(crate) fn write_and_attend_row_invariant(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        softmax_scale: f32,
    ) -> Result<Tensor> {
        self.write_and_attend_inner(
            layer_idx,
            prepared,
            [queries, keys, values],
            softmax_scale,
            None,
            None,
            true,
        )
    }

    /// Write and attend with model-specific attention semantics while keeping
    /// physical slot coordinates and completion authentication unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_and_attend_with_semantics(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        softmax_scale: f32,
        softcap: Option<f32>,
        window_tokens: Option<usize>,
    ) -> Result<Tensor> {
        self.write_and_attend_inner(
            layer_idx,
            prepared,
            [queries, keys, values],
            softmax_scale,
            softcap,
            window_tokens,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_and_attend_inner(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        [queries, keys, values]: [&Tensor; 3],
        softmax_scale: f32,
        softcap: Option<f32>,
        window_tokens: Option<usize>,
        row_invariant: bool,
    ) -> Result<Tensor> {
        let token_count = queries.dim(0)?;
        if token_count == 0 || keys.dim(0)? != token_count || values.dim(0)? != token_count {
            return Err(Error::InvalidInput(
                "physical paged attention requires matching non-empty token dimensions".into(),
            ));
        }
        if prepared.arena != self.arena.id()
            || prepared.logical_generation != self.logical_generation
            || prepared.start_pos != self.context_len
            || prepared.token_count != token_count
            || prepared.slots.len() != token_count
        {
            return Err(Error::InvalidInput(
                "physical paged attention received a stale or incompatible prepared step".into(),
            ));
        }
        if window_tokens == Some(0) {
            return Err(Error::InvalidInput(
                "physical paged sliding window cannot be zero".into(),
            ));
        }
        let window_tokens_u32 = window_tokens
            .map(|window| {
                u32::try_from(window)
                    .map_err(|_| Error::InvalidInput("physical paged window exceeds u32".into()))
            })
            .transpose()?;
        let window_views = window_tokens
            .map(|window| self.window_attention_views(prepared.start_pos, token_count, window))
            .transpose()?;
        let binding = self.layer_binding(layer_idx)?;
        let completion = self.arena.write_slots(
            binding,
            KvWriteArgs {
                keys,
                values,
                slots: prepared.slots.as_ref(),
            },
        )?;
        if completion.arena() != self.arena.id()
            || completion.layer() != binding
            || completion.slots() != token_count
        {
            return Err(Error::InferenceError(
                "physical paged write returned a mismatched backend completion".into(),
            ));
        }
        let (output, completion) = submit_ordered_after_write(completion, || {
            if token_count == 1 {
                let decode = window_views
                    .as_ref()
                    .map(|(decode, _)| decode)
                    .unwrap_or(&prepared.decode);
                let args = PagedKvDecodeArgs {
                    queries,
                    batch: decode,
                    softmax_scale,
                    softcap,
                };
                return if row_invariant {
                    self.arena.paged_decode_row_invariant(binding, args)
                } else {
                    self.arena.paged_decode(binding, args)
                };
            }

            let prefill = window_views
                .as_ref()
                .map(|(_, prefill)| prefill.as_slice())
                .unwrap_or(&prepared.prefill);
            self.arena.paged_prefill(
                binding,
                PagedKvPrefillArgs {
                    queries,
                    rows: prefill,
                    softmax_scale,
                    softcap,
                    window_tokens: window_tokens_u32,
                },
            )
        })?;
        prepared.completions.collect(completion)?;
        Ok(output)
    }

    /// Write one layer's projected K/V into its prepared slots and return the
    /// layer's context as dense tensors, for a model that composes its own
    /// attention ([`KvArena::gather_context`]).
    ///
    /// Returns `(keys, values, oldest)`: `[context, kv_heads, head_dim]` each,
    /// in the arena's storage dtype, ending with the tokens just written;
    /// `oldest` is the sequence position of the first row. With
    /// `window_tokens`, the context starts where the first written token's
    /// window does, so later tokens of a multi-token write see extra rows the
    /// caller must mask.
    pub(crate) fn write_and_gather(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        keys: &Tensor,
        values: &Tensor,
        window_tokens: Option<usize>,
    ) -> Result<(Tensor, Tensor, usize)> {
        let token_count = keys.dim(0)?;
        if token_count == 0 || values.dim(0)? != token_count {
            return Err(Error::InvalidInput(
                "physical paged gather requires matching non-empty token dimensions".into(),
            ));
        }
        if prepared.arena != self.arena.id()
            || prepared.logical_generation != self.logical_generation
            || prepared.start_pos != self.context_len
            || prepared.token_count != token_count
            || prepared.slots.len() != token_count
        {
            return Err(Error::InvalidInput(
                "physical paged gather received a stale or incompatible prepared step".into(),
            ));
        }
        let end_pos = prepared.start_pos + token_count;
        let table = match window_tokens {
            Some(0) => {
                return Err(Error::InvalidInput(
                    "physical paged sliding window cannot be zero".into(),
                ))
            }
            Some(window) => self.sequence_table_from(
                (prepared.start_pos + 1)
                    .saturating_sub(window)
                    .max(self.window_start),
                end_pos,
            )?,
            None => self.sequence_table_from(self.window_start, end_pos)?,
        };
        let oldest = end_pos - table.context_len as usize;
        let binding = self.layer_binding(layer_idx)?;
        let completion = self.arena.write_slots(
            binding,
            KvWriteArgs {
                keys,
                values,
                slots: prepared.slots.as_ref(),
            },
        )?;
        if completion.arena() != self.arena.id()
            || completion.layer() != binding
            || completion.slots() != token_count
        {
            return Err(Error::InferenceError(
                "physical paged write returned a mismatched backend completion".into(),
            ));
        }
        let ((keys, values), completion) =
            submit_ordered_after_write(completion, || self.arena.gather_context(binding, &table))?;
        prepared.completions.collect(completion)?;
        Ok((keys, values, oldest))
    }

    /// Write one layer's projected K/V into its prepared slots and attend
    /// over the same pages with an additive position bias and a sink logit
    /// ([`KvArena::paged_decode_biased`]): the fused form of
    /// [`Self::write_and_gather`] followed by the model's own softmax.
    ///
    /// `keys` and `values` are `[tokens, kv_heads, head_dim]` in the arena's
    /// storage dtype, exactly as `write_and_gather` takes them. `queries`
    /// `[tokens, heads, head_dim]`, `profiles` `[tokens, heads, extent]`
    /// (indexed by backward distance, zero past `extent`) and `sinks`
    /// `[tokens, heads]` are F32, one row per written token in order. Returns
    /// F32 `[tokens, heads, value_head_dim]`: token `i` sits at position
    /// `start + i` and sees the keys up to its own, back to `window_tokens`
    /// when there is a window.
    ///
    /// The block table is the one `write_and_gather` reads: it starts where
    /// the first written token's window does (or at the cache's window start)
    /// and never names a page the cache released.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_and_attend_biased(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        keys: &Tensor,
        values: &Tensor,
        queries: &Tensor,
        profiles: &Tensor,
        sinks: &Tensor,
        softmax_scale: f32,
        window_tokens: Option<usize>,
    ) -> Result<Tensor> {
        let token_count = keys.dim(0)?;
        if token_count == 0
            || values.dim(0)? != token_count
            || queries.dim(0)? != token_count
            || profiles.dim(0)? != token_count
            || sinks.dim(0)? != token_count
        {
            return Err(Error::InvalidInput(
                "physical paged biased attention requires matching non-empty token dimensions"
                    .into(),
            ));
        }
        if prepared.arena != self.arena.id()
            || prepared.logical_generation != self.logical_generation
            || prepared.start_pos != self.context_len
            || prepared.token_count != token_count
            || prepared.slots.len() != token_count
        {
            return Err(Error::InvalidInput(
                "physical paged biased attention received a stale or incompatible prepared step"
                    .into(),
            ));
        }
        let end_pos = prepared.start_pos + token_count;
        let (table, window) = match window_tokens {
            Some(0) => {
                return Err(Error::InvalidInput(
                    "physical paged sliding window cannot be zero".into(),
                ))
            }
            Some(window) => (
                self.sequence_table_from(
                    (prepared.start_pos + 1)
                        .saturating_sub(window)
                        .max(self.window_start),
                    end_pos,
                )?,
                Some(u32::try_from(window).map_err(|_| {
                    Error::InvalidInput("physical paged window exceeds u32".into())
                })?),
            ),
            None => (self.sequence_table_from(self.window_start, end_pos)?, None),
        };
        let queries_per_sequence = u32::try_from(token_count)
            .map_err(|_| Error::InvalidInput("physical paged query length exceeds u32".into()))?;
        let batch = KvDecodeBatchMetadata {
            sequences: vec![table],
        };
        let binding = self.layer_binding(layer_idx)?;
        let completion = self.arena.write_slots(
            binding,
            KvWriteArgs {
                keys,
                values,
                slots: prepared.slots.as_ref(),
            },
        )?;
        if completion.arena() != self.arena.id()
            || completion.layer() != binding
            || completion.slots() != token_count
        {
            return Err(Error::InferenceError(
                "physical paged write returned a mismatched backend completion".into(),
            ));
        }
        let (output, completion) = submit_ordered_after_write(completion, || {
            self.arena.paged_decode_biased(
                binding,
                PagedKvBiasedDecodeArgs {
                    queries,
                    profiles,
                    sinks,
                    batch: &batch,
                    queries_per_sequence,
                    softmax_scale,
                    window_tokens: window,
                },
            )
        })?;
        prepared.completions.collect(completion)?;
        Ok(output)
    }

    /// Writes a span's keys and values (`[tokens, kv_heads, head_dim]` in
    /// the arena's storage dtype) for one layer into the prepared slots,
    /// without attending: for a layer the model reads only through
    /// [`Self::gather_committed`].
    pub(crate) fn write_span(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        keys: &Tensor,
        values: &Tensor,
    ) -> Result<()> {
        let token_count = keys.dim(0)?;
        if values.dim(0)? != token_count
            || prepared.arena != self.arena.id()
            || prepared.logical_generation != self.logical_generation
            || prepared.start_pos != self.context_len
            || prepared.token_count != token_count
            || prepared.slots.len() != token_count
        {
            return Err(Error::InvalidInput(
                "physical paged span write received a stale or incompatible prepared step".into(),
            ));
        }
        let binding = self.layer_binding(layer_idx)?;
        let completion = self.arena.write_slots(
            binding,
            KvWriteArgs {
                keys,
                values,
                slots: prepared.slots.as_ref(),
            },
        )?;
        if completion.arena() != self.arena.id()
            || completion.layer() != binding
            || completion.slots() != token_count
        {
            return Err(Error::InferenceError(
                "physical paged write returned a mismatched backend completion".into(),
            ));
        }
        prepared.completions.collect(completion)
    }

    /// The stored keys and values of committed positions
    /// `first..context_len()` for one layer, `[tokens, kv_heads, head_dim]`
    /// each in the arena's storage dtype, oldest first. `first` must not
    /// precede the pages the cache still holds.
    pub(crate) fn gather_committed(
        &self,
        layer_idx: usize,
        first: usize,
    ) -> Result<(Tensor, Tensor)> {
        if first < self.window_start || first >= self.context_len {
            return Err(Error::InvalidInput(format!(
                "physical paged cache holds positions {}..{}, not from {first}",
                self.window_start, self.context_len
            )));
        }
        let binding = self.layer_binding(layer_idx)?;
        let table = self.sequence_table_from(first, self.context_len)?;
        self.arena.gather_context(binding, &table)
    }

    /// [`Self::write_and_attend_row_invariant`] for one token of each of
    /// several sequences whose caches share one arena: row `r` of the inputs
    /// is written to `rows[r]`'s prepared slot, then one batch-invariant
    /// decode attends every row over its own pages. Each prepared step must
    /// hold exactly one token. Returns `[rows, query_heads, value_dim]`; a
    /// row's output is what it gets alone.
    pub(crate) fn write_and_attend_rows(
        rows: &mut [(&PhysicalPagedKvCache, &mut PreparedPhysicalPagedStep)],
        layer_idx: usize,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        softmax_scale: f32,
    ) -> Result<Tensor> {
        let count = rows.len();
        let Some((first_cache, _)) = rows.first() else {
            return Err(Error::InvalidInput(
                "physical paged rows attention needs at least one row".into(),
            ));
        };
        if keys.dim(0)? != count || values.dim(0)? != count || queries.dim(0)? != count {
            return Err(Error::InvalidInput(
                "physical paged rows attention needs one input row per sequence".into(),
            ));
        }
        let arena = first_cache.arena.clone();
        let binding = first_cache.layer_binding(layer_idx)?;
        let mut sequences = Vec::with_capacity(count);
        for (cache, prepared) in rows.iter() {
            if cache.arena.id() != arena.id()
                || cache.layer_binding(layer_idx)? != binding
                || prepared.arena != cache.arena.id()
                || prepared.logical_generation != cache.logical_generation
                || prepared.start_pos != cache.context_len
                || prepared.token_count != 1
                || prepared.slots.len() != 1
                || prepared.decode.sequences.len() != 1
            {
                return Err(Error::InvalidInput(
                    "physical paged rows need one fresh one-token step per cache in one arena"
                        .into(),
                ));
            }
            sequences.push(prepared.decode.sequences[0].clone());
        }
        let mut completions = Vec::with_capacity(count);
        for (row, (_, prepared)) in rows.iter().enumerate() {
            let written = arena.write_slots(
                binding,
                KvWriteArgs {
                    keys: &keys.narrow(0, row, 1)?,
                    values: &values.narrow(0, row, 1)?,
                    slots: prepared.slots.as_ref(),
                },
            );
            match written {
                Ok(completion)
                    if completion.arena() == arena.id()
                        && completion.layer() == binding
                        && completion.slots() == 1 =>
                {
                    completions.push(completion)
                }
                outcome => {
                    for completion in completions {
                        let _ = completion.wait();
                    }
                    return Err(match outcome {
                        Err(error) => error,
                        Ok(_) => Error::InferenceError(
                            "physical paged write returned a mismatched backend completion".into(),
                        ),
                    });
                }
            }
        }
        let batch = KvDecodeBatchMetadata { sequences };
        let output = arena.paged_decode_row_invariant(
            binding,
            PagedKvDecodeArgs {
                queries,
                batch: &batch,
                softmax_scale,
                softcap: None,
            },
        );
        let output = match output {
            Ok(output) => output,
            Err(error) => {
                for completion in completions {
                    let _ = completion.wait();
                }
                return Err(error);
            }
        };
        for ((_, prepared), completion) in rows.iter_mut().zip(completions) {
            prepared.completions.collect(completion)?;
        }
        Ok(output)
    }

    /// [`Self::write_and_attend_biased`] for one token of each of several
    /// sequences whose caches share one arena: row `r` of the inputs is
    /// written to `rows[r]`'s prepared slot, then one kernel call attends
    /// every row over its own pages. Each prepared step must hold exactly
    /// one token. Returns F32 `[rows, heads, value_head_dim]`; a row's output
    /// does not depend on the other rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_and_attend_biased_rows(
        rows: &mut [(&PhysicalPagedKvCache, &mut PreparedPhysicalPagedStep)],
        layer_idx: usize,
        keys: &Tensor,
        values: &Tensor,
        queries: &Tensor,
        profiles: &Tensor,
        sinks: &Tensor,
        softmax_scale: f32,
        window_tokens: Option<usize>,
    ) -> Result<Tensor> {
        let count = rows.len();
        let Some((first_cache, _)) = rows.first() else {
            return Err(Error::InvalidInput(
                "physical paged biased attention needs at least one row".into(),
            ));
        };
        if keys.dim(0)? != count
            || values.dim(0)? != count
            || queries.dim(0)? != count
            || profiles.dim(0)? != count
            || sinks.dim(0)? != count
        {
            return Err(Error::InvalidInput(
                "physical paged biased attention needs one input row per sequence".into(),
            ));
        }
        let arena = first_cache.arena.clone();
        let binding = first_cache.layer_binding(layer_idx)?;
        let window = match window_tokens {
            Some(0) => {
                return Err(Error::InvalidInput(
                    "physical paged sliding window cannot be zero".into(),
                ))
            }
            Some(window) => Some(
                u32::try_from(window)
                    .map_err(|_| Error::InvalidInput("physical paged window exceeds u32".into()))?,
            ),
            None => None,
        };
        let mut sequences = Vec::with_capacity(count);
        for (cache, prepared) in rows.iter() {
            if cache.arena.id() != arena.id()
                || cache.layer_binding(layer_idx)? != binding
                || prepared.arena != cache.arena.id()
                || prepared.logical_generation != cache.logical_generation
                || prepared.start_pos != cache.context_len
                || prepared.token_count != 1
                || prepared.slots.len() != 1
            {
                return Err(Error::InvalidInput(
                    "physical paged biased rows need one fresh one-token step per cache in one arena"
                        .into(),
                ));
            }
            let start = match window_tokens {
                Some(window) => (prepared.start_pos + 1)
                    .saturating_sub(window)
                    .max(cache.window_start),
                None => cache.window_start,
            };
            sequences.push(cache.sequence_table_from(start, prepared.start_pos + 1)?);
        }
        let mut completions = Vec::with_capacity(count);
        for (row, (_, prepared)) in rows.iter().enumerate() {
            let written = arena.write_slots(
                binding,
                KvWriteArgs {
                    keys: &keys.narrow(0, row, 1)?,
                    values: &values.narrow(0, row, 1)?,
                    slots: prepared.slots.as_ref(),
                },
            );
            match written {
                Ok(completion)
                    if completion.arena() == arena.id()
                        && completion.layer() == binding
                        && completion.slots() == 1 =>
                {
                    completions.push(completion)
                }
                outcome => {
                    for completion in completions {
                        let _ = completion.wait();
                    }
                    return Err(match outcome {
                        Err(error) => error,
                        Ok(_) => Error::InferenceError(
                            "physical paged write returned a mismatched backend completion".into(),
                        ),
                    });
                }
            }
        }
        let batch = KvDecodeBatchMetadata { sequences };
        let output = arena.paged_decode_biased(
            binding,
            PagedKvBiasedDecodeArgs {
                queries,
                profiles,
                sinks,
                batch: &batch,
                queries_per_sequence: 1,
                softmax_scale,
                window_tokens: window,
            },
        );
        let output = match output {
            Ok(output) => output,
            Err(error) => {
                for completion in completions {
                    let _ = completion.wait();
                }
                return Err(error);
            }
        };
        for ((_, prepared), completion) in rows.iter_mut().zip(completions) {
            prepared.completions.collect(completion)?;
        }
        Ok(output)
    }

    /// Decode one token whose rotated key and value a fused kernel writes
    /// straight into this layer's paged cache, then attend against the same
    /// pages.
    ///
    /// `write(keys, values)` receives the layer's caches, `[pages,
    /// page_tokens, kv_heads, head_dim]` in the arena's storage, enqueues the
    /// write of the prepared slot, and returns the queries `[1, heads, dim]`.
    /// The arena accounts for that write exactly as for
    /// [`Self::write_and_attend`]: the pages turn dirty, the write is fenced
    /// and ordered before the decode, and its completion joins `prepared`.
    /// Mutations stay serialized while `write` runs, so the caches cannot grow
    /// or be swapped under it.
    ///
    /// Returns `Ok(None)` without running `write` when the arena cannot take
    /// such writes (CPU arenas, or K/V stored in a dtype other than the
    /// activations'); the caller then uses [`Self::write_and_attend`] with the
    /// same `prepared` step, which nothing has touched.
    pub(crate) fn write_fused_and_attend(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        softmax_scale: f32,
        write: &mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Option<Tensor>> {
        if prepared.arena != self.arena.id()
            || prepared.logical_generation != self.logical_generation
            || prepared.start_pos != self.context_len
            || prepared.token_count != 1
            || prepared.slots.len() != 1
        {
            return Err(Error::InvalidInput(
                "physical paged fused write received a stale, incompatible or multi-token prepared step"
                    .into(),
            ));
        }
        let binding = self.layer_binding(layer_idx)?;
        let mut queries = None;
        let mut entered = false;
        let completions = match self.arena.with_graph_writes(
            &[binding],
            prepared.slots.as_ref(),
            0,
            &mut |caches| {
                entered = true;
                let (keys, values) = caches.layers.first().ok_or_else(|| {
                    Error::InferenceError("graph write returned no cache for the layer".into())
                })?;
                queries = Some(write(keys, values)?);
                Ok(())
            },
        ) {
            Ok(completions) => completions,
            // Refused before anything ran: the arena does not take graph writes.
            Err(_) if !entered => return Ok(None),
            Err(error) => return Err(error),
        };
        let [completion]: [_; 1] = completions.try_into().map_err(|_| {
            Error::InferenceError("physical paged fused write returned extra completions".into())
        })?;
        if completion.arena() != self.arena.id()
            || completion.layer() != binding
            || completion.slots() != 1
        {
            return Err(Error::InferenceError(
                "physical paged fused write returned a mismatched backend completion".into(),
            ));
        }
        let queries = queries.ok_or_else(|| {
            Error::InferenceError("physical paged fused write produced no queries".into())
        })?;
        let (output, completion) = submit_ordered_after_write(completion, || {
            self.arena.paged_decode(
                binding,
                PagedKvDecodeArgs {
                    queries: &queries,
                    batch: &prepared.decode,
                    softmax_scale,
                    softcap: None,
                },
            )
        })?;
        prepared.completions.collect(completion)?;
        Ok(Some(output))
    }

    /// Append with a layer-specific visible window. The block table and write
    /// slots remain absolute; only each query's attention view is narrowed.
    pub(crate) fn write_and_attend_with_window(
        &self,
        layer_idx: usize,
        prepared: &mut PreparedPhysicalPagedStep,
        queries: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        softmax_scale: f32,
        window_tokens: usize,
    ) -> Result<Tensor> {
        self.write_and_attend_with_semantics(
            layer_idx,
            prepared,
            queries,
            keys,
            values,
            softmax_scale,
            None,
            Some(window_tokens),
        )
    }

    pub(crate) fn commit_prepared(&mut self, prepared: PreparedPhysicalPagedStep) -> Result<()> {
        let token_count = prepared.token_count;
        self.commit_prepared_prefix(prepared, token_count)
    }

    /// Commit an exact logical prefix of one fully executed physical append.
    ///
    /// Every backend completion for the original append is sealed and fenced
    /// before this method returns, including writes for a rejected suffix. Only
    /// the accepted prefix advances the logical cursor or enters the completion
    /// receipts exposed to the executor. Passing zero therefore aborts the
    /// prepared append without exposing any of its physical writes.
    pub(crate) fn commit_prepared_prefix(
        &mut self,
        prepared: PreparedPhysicalPagedStep,
        accepted_token_count: usize,
    ) -> Result<()> {
        let is_compatible = prepared.arena == self.arena.id()
            && prepared.logical_generation == self.logical_generation
            && prepared.start_pos == self.context_len;
        let accepted_count_is_valid = accepted_token_count <= prepared.token_count;
        let start_pos = prepared.start_pos;
        let completion = prepared.completions.seal();

        // The collector is consumed and every submitted fence is drained above,
        // even when the logical commit request itself is invalid. This prevents
        // a rejected or stale prepared step from orphaning writes before its
        // provisional slots are reused.
        if !is_compatible {
            let message = "physical paged commit received a stale prepared step";
            return match completion {
                Ok(_) => Err(Error::InvalidInput(message.into())),
                Err(drain_error) => Err(Error::InferenceError(format!(
                    "{message}; prepared write drain also failed: {drain_error}"
                ))),
            };
        }
        if !accepted_count_is_valid {
            let message = format!(
                "physical paged accepted prefix {accepted_token_count} exceeds prepared token count {}",
                prepared.token_count
            );
            return match completion {
                Ok(_) => Err(Error::InvalidInput(message)),
                Err(drain_error) => Err(Error::InferenceError(format!(
                    "{message}; prepared write drain also failed: {drain_error}"
                ))),
            };
        }

        let completion = completion?;
        if accepted_token_count == 0 {
            return Ok(());
        }
        let completion = Arc::new(completion.into_slot_prefix(accepted_token_count)?);
        self.commit_shared_completion(start_pos, accepted_token_count, completion)
    }

    /// Fence and discard every write in one prepared append.
    pub(crate) fn abort_prepared(&mut self, prepared: PreparedPhysicalPagedStep) -> Result<()> {
        self.commit_prepared_prefix(prepared, 0)
    }

    /// Fence and discard a prepared append that only some layers wrote (a
    /// speculative draft row of a drafter's own layers, say). The cursor and
    /// the receipts are unchanged; only a failed fence is an error.
    pub(crate) fn abort_partial(&mut self, prepared: PreparedPhysicalPagedStep) -> Result<()> {
        prepared.completions.drain()
    }

    pub(crate) fn commit_shared_completion(
        &mut self,
        start_pos: usize,
        token_count: usize,
        completion: Arc<KvWriteBatchCompletion>,
    ) -> Result<()> {
        let expected = self.slots_for_append(start_pos, token_count)?;
        if completion.arena() != self.arena.id()
            || completion.layers() != self.layer_bindings.as_slice()
            || completion.page_tokens() != self.arena.config().page_tokens
            || expected
                .iter()
                .any(|slot| !completion.slots().contains(slot))
        {
            return Err(Error::InferenceError(
                "physical paged completion does not authenticate this append".into(),
            ));
        }
        self.context_len = self
            .context_len
            .checked_add(token_count)
            .ok_or_else(|| Error::InvalidInput("physical paged context overflow".into()))?;
        self.completed_writes.push(completion);
        Ok(())
    }

    pub(crate) fn take_completed_writes(&mut self) -> Vec<Arc<KvWriteBatchCompletion>> {
        std::mem::take(&mut self.completed_writes)
    }

    /// Reuse one invocation-exclusive page range for a new nested logical
    /// sequence. Every previously committed backend write was already waited
    /// and authenticated before it entered `completed_writes`; dropping those
    /// receipts cannot expose unfinished device work. A monotonically
    /// increasing generation invalidates prepared steps created before reset.
    ///
    /// Physical pages are not materialized or reallocated here. Subsequent
    /// attention can address only the new logical context and overwrites each
    /// visible slot before reading it. The owning invocation pool still zeros
    /// and fences the complete range between independent leases.
    pub(crate) fn reset_invocation(&mut self) -> Result<()> {
        let logical_generation = self.logical_generation.checked_add(1).ok_or_else(|| {
            Error::InvalidInput("physical paged reset generation overflow".into())
        })?;
        self.completed_writes.clear();
        self.window_start = 0;
        self.context_len = 0;
        self.logical_generation = logical_generation;
        Ok(())
    }
}

/// Independent F32 caches of `capacity_tokens` each for `rows` sessions in
/// one arena on `device` (CPU, or a Metal/CUDA accelerator arena), for model
/// tests that decode through the physical path.
#[cfg(test)]
pub(crate) fn test_physical_caches_on(
    device: &candle_core::Device,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    capacity_tokens: usize,
    rows: usize,
) -> Vec<PhysicalPagedKvCache> {
    test_physical_caches_with_dtype_on(
        device,
        candle_core::DType::F32,
        num_layers,
        num_kv_heads,
        head_dim,
        capacity_tokens,
        rows,
    )
}

/// [`test_physical_caches_on`] storing K/V as `dtype`, for models whose
/// activations are not F32.
#[cfg(test)]
pub(crate) fn test_physical_caches_with_dtype_on(
    device: &candle_core::Device,
    dtype: candle_core::DType,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    capacity_tokens: usize,
    rows: usize,
) -> Vec<PhysicalPagedKvCache> {
    let model_layers = (0..num_layers as u32).collect::<Vec<_>>();
    test_physical_caches_for_model_layers_on(
        device,
        dtype,
        &model_layers,
        num_kv_heads,
        head_dim,
        capacity_tokens,
        rows,
    )
}

/// [`test_physical_caches_with_dtype_on`] for a hybrid model whose attention
/// layers sit at `model_layers` (dense physical ordinals in that order).
#[cfg(test)]
pub(crate) fn test_physical_caches_for_model_layers_on(
    device: &candle_core::Device,
    dtype: candle_core::DType,
    model_layers: &[u32],
    num_kv_heads: usize,
    head_dim: usize,
    capacity_tokens: usize,
    rows: usize,
) -> Vec<PhysicalPagedKvCache> {
    use crate::backends::kv::{CpuKvArena, KvArenaConfig, KvLayerConfig};
    use crate::backends::BackendKind;
    use crate::engine::ModelInstanceId;
    use crate::kv::KvGroupId;

    let page_tokens = 16usize;
    let capacity_pages = capacity_tokens.div_ceil(page_tokens);
    let backend = if device.is_metal() {
        BackendKind::Metal
    } else if device.is_cuda() {
        BackendKind::Cuda
    } else {
        BackendKind::Cpu
    };
    let id = KvArenaId {
        model_instance: ModelInstanceId::new(4_242),
        backend,
        device_ordinal: (backend != BackendKind::Cpu).then_some(0),
        generation: 1,
    };
    let group = KvGroupId::new(1);
    let bindings = model_layers
        .iter()
        .enumerate()
        .map(|(physical, &model_layer)| KvLayerBinding {
            model_layer,
            physical_layer: physical as u32,
        })
        .collect::<Vec<_>>();
    let config = KvArenaConfig {
        id,
        group,
        page_tokens: page_tokens as u32,
        capacity_pages: (capacity_pages * rows) as u32,
        growth: None,
        dtype,
        layers: bindings
            .iter()
            .map(|&binding| KvLayerConfig {
                binding,
                num_kv_heads: num_kv_heads as u32,
                key_head_dim: head_dim as u32,
                value_head_dim: head_dim as u32,
            })
            .collect(),
    };
    let arena: Arc<dyn KvArena> = if backend == BackendKind::Cpu {
        Arc::new(CpuKvArena::new(config).expect("test CPU KV arena"))
    } else {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            Arc::new(
                crate::backends::kv::CandleAcceleratorKvArena::new_mutation_only(
                    config,
                    device.clone(),
                )
                .expect("test accelerator KV arena"),
            )
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        unreachable!("an accelerator device without an accelerator feature")
    };
    (0..rows)
        .map(|row| {
            let blocks = (row * capacity_pages..(row + 1) * capacity_pages)
                .map(|index| CacheBlockRef {
                    arena: id,
                    group,
                    index: index as u32,
                    slot_generation: 1,
                })
                .collect();
            PhysicalPagedKvCache::new(arena.clone(), bindings.clone(), blocks, 0)
                .expect("test physical cache")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    use crate::backends::kv::{CpuKvArena, KvArenaConfig, KvLayerConfig};
    use crate::backends::BackendKind;
    use crate::engine::ModelInstanceId;
    use crate::kv::{KvGroupId, KvLayerBinding};

    fn prefix_test_cache(generation: u32) -> PhysicalPagedKvCache {
        let arena_id = KvArenaId {
            model_instance: ModelInstanceId::new(20),
            backend: BackendKind::Cpu,
            device_ordinal: None,
            generation,
        };
        let group = KvGroupId::new(1);
        let bindings = vec![
            KvLayerBinding {
                model_layer: 3,
                physical_layer: 0,
            },
            KvLayerBinding {
                model_layer: 7,
                physical_layer: 1,
            },
        ];
        let arena = Arc::new(
            CpuKvArena::new(KvArenaConfig {
                id: arena_id,
                group,
                page_tokens: 4,
                capacity_pages: 2,
                growth: None,
                dtype: DType::F32,
                layers: bindings
                    .iter()
                    .copied()
                    .map(|binding| KvLayerConfig {
                        binding,
                        num_kv_heads: 1,
                        key_head_dim: 2,
                        value_head_dim: 2,
                    })
                    .collect(),
            })
            .unwrap(),
        );
        let blocks = (0..2)
            .map(|index| CacheBlockRef {
                arena: arena_id,
                group,
                index,
                slot_generation: 1,
            })
            .collect();
        PhysicalPagedKvCache::new(arena, bindings, blocks, 0).unwrap()
    }

    #[test]
    fn independently_constructed_cache_views_have_distinct_authority() {
        let first = prefix_test_cache(1);
        let second = prefix_test_cache(1);

        assert_ne!(first.view_id(), second.view_id());
        assert_eq!(first.arena().id(), second.arena().id());
        assert_eq!(first.sequence_authority(), second.sequence_authority());
    }

    fn submit_prepared_writes(
        cache: &PhysicalPagedKvCache,
        prepared: &mut PreparedPhysicalPagedStep,
        layer_count: usize,
    ) {
        let keys = Tensor::zeros((prepared.token_count, 1, 2), DType::F32, &Device::Cpu).unwrap();
        let values = keys.clone();
        let slots = prepared.slots.clone();
        for binding in cache.layer_bindings.iter().copied().take(layer_count) {
            let completion = cache
                .arena
                .write_slots(
                    binding,
                    KvWriteArgs {
                        keys: &keys,
                        values: &values,
                        slots: slots.as_ref(),
                    },
                )
                .unwrap();
            prepared.completions.collect(completion).unwrap();
        }
    }

    fn fully_written_append(
        cache: &PhysicalPagedKvCache,
        token_count: usize,
    ) -> PreparedPhysicalPagedStep {
        let mut prepared = cache
            .prepare_append(cache.context_len(), token_count)
            .unwrap();
        submit_prepared_writes(cache, &mut prepared, cache.layer_bindings.len());
        prepared
    }

    #[test]
    fn sparse_model_layers_bind_to_dense_physical_ordinals() {
        let arena_id = KvArenaId {
            model_instance: ModelInstanceId::new(9),
            backend: BackendKind::Cpu,
            device_ordinal: None,
            generation: 1,
        };
        let group = KvGroupId::new(1);
        let bindings = vec![
            KvLayerBinding {
                model_layer: 3,
                physical_layer: 0,
            },
            KvLayerBinding {
                model_layer: 7,
                physical_layer: 1,
            },
        ];
        let arena = Arc::new(
            CpuKvArena::new(KvArenaConfig {
                id: arena_id,
                group,
                page_tokens: 4,
                capacity_pages: 1,
                growth: None,
                dtype: DType::F32,
                layers: bindings
                    .iter()
                    .copied()
                    .map(|binding| KvLayerConfig {
                        binding,
                        num_kv_heads: 2,
                        key_head_dim: 4,
                        value_head_dim: 4,
                    })
                    .collect(),
            })
            .unwrap(),
        );
        let mut cache = PhysicalPagedKvCache::new(
            arena,
            bindings,
            vec![CacheBlockRef {
                arena: arena_id,
                group,
                index: 0,
                slot_generation: 1,
            }],
            2,
        )
        .unwrap();

        cache.validate_sparse_model(&[3, 7], 2, 4, 4).unwrap();
        assert!(cache.validate_sparse_model(&[3, 6], 2, 4, 4).is_err());
        let prepared = cache.prepare_append(2, 1).unwrap();
        cache.reset_invocation().unwrap();
        assert_eq!(cache.context_len(), 0);
        assert_eq!(cache.window_start(), 0);
        assert!(cache.commit_prepared(prepared).is_err());
    }

    #[test]
    fn multi_token_sliding_append_uses_one_canonical_prefill_table() {
        let arena_id = KvArenaId {
            model_instance: ModelInstanceId::new(10),
            backend: BackendKind::Cpu,
            device_ordinal: None,
            generation: 1,
        };
        let group = KvGroupId::new(1);
        let binding = KvLayerBinding {
            model_layer: 2,
            physical_layer: 0,
        };
        let arena = Arc::new(
            CpuKvArena::new(KvArenaConfig {
                id: arena_id,
                group,
                page_tokens: 4,
                capacity_pages: 4,
                growth: None,
                dtype: DType::F32,
                layers: vec![KvLayerConfig {
                    binding,
                    num_kv_heads: 2,
                    key_head_dim: 4,
                    value_head_dim: 4,
                }],
            })
            .unwrap(),
        );
        let blocks = (0..4)
            .map(|index| CacheBlockRef {
                arena: arena_id,
                group,
                index,
                slot_generation: 1,
            })
            .collect::<Vec<_>>();
        let cache = PhysicalPagedKvCache::new(arena, vec![binding], blocks.clone(), 9).unwrap();

        let prepared = cache.prepare_append_with_window(9, 3, 4).unwrap();
        let table = &prepared.decode.sequences[0];
        assert_eq!(table.blocks, blocks[1..3]);
        assert_eq!(table.first_page_offset, 2);
        assert_eq!(table.context_len, 6);
        assert_eq!(prepared.prefill.len(), 1);
        assert_eq!(prepared.prefill[0].blocks, blocks[1..3]);
        assert_eq!(prepared.prefill[0].query_len, 3);
        assert_eq!(prepared.prefill[0].context_len, 6);
        assert_eq!(prepared.slots.logical_slots()[0].block, blocks[2]);
        assert_eq!(prepared.slots.logical_slots()[0].offset, 1);
        assert_eq!(prepared.slots.logical_slots()[2].offset, 3);

        assert!(cache.prepare_append_with_window(9, 1, 0).is_err());
    }

    #[test]
    fn sliding_window_rotation_recycles_only_fully_invisible_pages() {
        let arena_id = KvArenaId {
            model_instance: ModelInstanceId::new(11),
            backend: BackendKind::Cpu,
            device_ordinal: None,
            generation: 1,
        };
        let group = KvGroupId::new(1);
        let binding = KvLayerBinding {
            model_layer: 0,
            physical_layer: 0,
        };
        let arena = Arc::new(
            CpuKvArena::new(KvArenaConfig {
                id: arena_id,
                group,
                page_tokens: 4,
                capacity_pages: 3,
                growth: None,
                dtype: DType::F32,
                layers: vec![KvLayerConfig {
                    binding,
                    num_kv_heads: 1,
                    key_head_dim: 2,
                    value_head_dim: 2,
                }],
            })
            .unwrap(),
        );
        let blocks = (0..3)
            .map(|index| CacheBlockRef {
                arena: arena_id,
                group,
                index,
                slot_generation: 1,
            })
            .collect::<Vec<_>>();
        let mut cache =
            PhysicalPagedKvCache::new(arena, vec![binding], blocks.clone(), 12).unwrap();

        cache.advance_sliding_window_for_append(12, 1, 8).unwrap();

        assert_eq!(cache.window_start(), 4);
        assert_eq!(cache.capacity_tokens(), 16);
        assert_eq!(cache.slots_for_append(12, 1).unwrap()[0].block, blocks[0]);
    }

    #[test]
    fn prepared_append_commits_every_exact_prefix_without_exposing_suffix() {
        for accepted in 0..=3 {
            let mut cache = prefix_test_cache(accepted as u32 + 1);
            let prepared = fully_written_append(&cache, 3);
            let prepared_slots = prepared.slots.logical_slots().to_vec();

            cache
                .commit_prepared_prefix(prepared, accepted)
                .expect("accepted prefix commit");

            assert_eq!(cache.context_len(), accepted);
            let writes = cache.take_completed_writes();
            if accepted == 0 {
                assert!(writes.is_empty());
            } else {
                assert_eq!(writes.len(), 1);
                assert_eq!(writes[0].slots_per_layer(), accepted);
                assert_eq!(writes[0].slots(), &prepared_slots[..accepted]);
            }
            if accepted < prepared_slots.len() {
                assert_eq!(
                    cache.slots_for_append(accepted, 1).unwrap()[0],
                    prepared_slots[accepted]
                );
            }
        }
    }

    #[test]
    fn abort_prepared_fences_and_discards_the_complete_append() {
        let mut cache = prefix_test_cache(10);
        let prepared = fully_written_append(&cache, 3);
        let first_slot = prepared.slots.logical_slots()[0];

        cache.abort_prepared(prepared).unwrap();

        assert_eq!(cache.context_len(), 0);
        assert!(cache.take_completed_writes().is_empty());
        assert_eq!(cache.slots_for_append(0, 1).unwrap()[0], first_slot);
    }

    #[test]
    fn partial_commit_receipt_composes_with_rewritten_suffix() {
        let mut cache = prefix_test_cache(11);
        let first = fully_written_append(&cache, 3);
        let original_slots = first.slots.logical_slots().to_vec();
        cache.commit_prepared_prefix(first, 1).unwrap();

        let second = fully_written_append(&cache, 2);
        assert_eq!(second.slots.logical_slots().as_ref(), &original_slots[1..]);
        cache.commit_prepared(second).unwrap();

        assert_eq!(cache.context_len(), 3);
        let writes = cache.take_completed_writes();
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0].slots(), &original_slots[..1]);
        assert_eq!(writes[1].slots(), &original_slots[1..]);
    }

    #[test]
    fn logical_checkpoint_restores_accepted_sequential_writes() {
        let mut cache = prefix_test_cache(21);
        let base = cache.logical_checkpoint();
        let first = fully_written_append(&cache, 1);
        cache.commit_prepared(first).unwrap();
        let accepted = cache.logical_checkpoint();
        let rejected = fully_written_append(&cache, 1);
        let rejected_slot = rejected.slots.logical_slots()[0];
        cache.commit_prepared(rejected).unwrap();

        cache.restore_logical_checkpoint(accepted).unwrap();
        assert_eq!(cache.context_len(), 1);
        assert_eq!(cache.completed_writes.len(), 1);
        assert_eq!(cache.slots_for_append(1, 1).unwrap()[0], rejected_slot);

        cache.restore_logical_checkpoint(base).unwrap();
        assert_eq!(cache.context_len(), 0);
        assert!(cache.completed_writes.is_empty());
    }

    #[test]
    fn logical_restore_invalidates_prepared_suffix_and_foreign_checkpoints() {
        let mut cache = prefix_test_cache(22);
        let base = cache.logical_checkpoint();
        let mut stale = cache.prepare_append(0, 1).unwrap();
        submit_prepared_writes(&cache, &mut stale, cache.layer_bindings.len());
        cache.restore_logical_checkpoint(base).unwrap();
        assert!(cache.commit_prepared(stale).is_err());

        let foreign = prefix_test_cache(23).logical_checkpoint();
        assert!(cache.restore_logical_checkpoint(foreign).is_err());
    }

    #[test]
    fn verified_prefix_retains_write_authority_and_invalidates_preparations() {
        let mut cache = prefix_test_cache(24);
        let verified = fully_written_append(&cache, 3);
        let slots = verified.slots.logical_slots().to_vec();
        cache.commit_prepared(verified).unwrap();
        let stale = fully_written_append(&cache, 1);
        cache.truncate_verified_prefix(1).unwrap();
        assert_eq!(cache.context_len(), 1);
        assert_eq!(cache.completed_writes[0].slots(), &slots[..1]);
        assert_eq!(cache.slots_for_append(1, 1).unwrap()[0], slots[1]);
        assert!(cache.commit_prepared(stale).is_err());
        assert!(cache.truncate_verified_prefix(2).is_err());
        assert_eq!(cache.context_len(), 1);
        assert_eq!(cache.completed_writes.len(), 1);
        let rewritten = fully_written_append(&cache, 1);
        cache.commit_prepared(rewritten).unwrap();
        assert_eq!(cache.context_len(), 2);
        let writes = cache.take_completed_writes();
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0].slots(), &slots[..1]);
        assert_eq!(writes[1].slots(), &slots[1..2]);
    }

    #[test]
    fn verified_prefix_projects_every_acceptance_length_without_suffix_authority() {
        for accepted in 0..=3 {
            let mut cache = prefix_test_cache(30 + accepted as u32);
            let verified = fully_written_append(&cache, 3);
            let slots = verified.slots.logical_slots().to_vec();
            cache.commit_prepared(verified).unwrap();
            let old_generation = cache.logical_generation();
            cache.truncate_verified_prefix(accepted).unwrap();
            assert!(cache.logical_generation() > old_generation);
            assert_eq!(cache.context_len(), accepted);
            let writes = cache.take_completed_writes();
            let observed = writes
                .iter()
                .flat_map(|write| write.slots().iter().copied())
                .collect::<Vec<_>>();
            assert_eq!(observed, slots[..accepted]);
        }
    }

    #[test]
    fn full_prefix_preserves_commit_prepared_behavior() {
        let mut legacy = prefix_test_cache(12);
        let mut prefix = prefix_test_cache(13);
        let legacy_prepared = fully_written_append(&legacy, 3);
        let prefix_prepared = fully_written_append(&prefix, 3);

        legacy.commit_prepared(legacy_prepared).unwrap();
        prefix.commit_prepared_prefix(prefix_prepared, 3).unwrap();

        assert_eq!(legacy.context_len(), 3);
        assert_eq!(prefix.context_len(), 3);
        let legacy_writes = legacy.take_completed_writes();
        let prefix_writes = prefix.take_completed_writes();
        assert_eq!(legacy_writes.len(), 1);
        assert_eq!(prefix_writes.len(), 1);
        assert_eq!(legacy_writes[0].slots_per_layer(), 3);
        assert_eq!(prefix_writes[0].slots_per_layer(), 3);
    }

    #[test]
    fn prefix_commit_rejects_out_of_range_without_mutating_cursor_or_receipts() {
        let mut cache = prefix_test_cache(14);
        let prepared = fully_written_append(&cache, 3);

        let error = cache.commit_prepared_prefix(prepared, 4).unwrap_err();

        assert!(error.to_string().contains("exceeds prepared token count"));
        assert_eq!(cache.context_len(), 0);
        assert!(cache.take_completed_writes().is_empty());
        assert!(cache.prepare_append(0, 3).is_ok());
    }

    #[test]
    fn a_partly_written_append_aborts_without_advancing() {
        let mut cache = prefix_test_cache(40);
        let mut prepared = cache.prepare_append(0, 2).unwrap();
        submit_prepared_writes(&cache, &mut prepared, 1);

        cache.abort_partial(prepared).unwrap();

        assert_eq!(cache.context_len(), 0);
        assert!(cache.take_completed_writes().is_empty());
        assert!(cache.prepare_append(0, 2).is_ok());
    }

    #[test]
    fn every_prefix_requires_a_complete_authenticated_layer_batch() {
        for accepted in 0..=3 {
            let mut cache = prefix_test_cache(20 + accepted as u32);
            let mut prepared = cache.prepare_append(0, 3).unwrap();
            submit_prepared_writes(&cache, &mut prepared, 1);

            let error = cache
                .commit_prepared_prefix(prepared, accepted)
                .unwrap_err();

            assert!(error.to_string().contains("missing layer bindings"));
            assert_eq!(cache.context_len(), 0);
            assert!(cache.take_completed_writes().is_empty());
        }
    }

    #[test]
    fn stale_prefix_commit_drains_but_never_advances_the_reset_cache() {
        let mut cache = prefix_test_cache(30);
        let prepared = fully_written_append(&cache, 3);
        cache.reset_invocation().unwrap();

        let error = cache.commit_prepared_prefix(prepared, 2).unwrap_err();

        assert!(error.to_string().contains("stale prepared step"));
        assert_eq!(cache.context_len(), 0);
        assert!(cache.take_completed_writes().is_empty());
    }

    #[test]
    fn fused_write_declines_on_a_cpu_arena_and_leaves_the_step_usable() {
        let mut cache = prefix_test_cache(1);
        let mut prepared = cache.prepare_append(0, 1).unwrap();
        let mut called = false;
        let declined = cache
            .write_fused_and_attend(0, &mut prepared, 1.0, &mut |_, _| {
                called = true;
                Err(Error::InferenceError(
                    "the CPU arena must not run this".into(),
                ))
            })
            .unwrap();
        assert!(declined.is_none());
        assert!(!called);
        // The untouched step still serves the ordinary path for every layer.
        let token = Tensor::ones((1, 1, 2), DType::F32, &Device::Cpu).unwrap();
        for layer in 0..2 {
            cache
                .write_and_attend(layer, &mut prepared, &token, &token, &token, 1.0)
                .unwrap();
        }
        cache.commit_prepared(prepared).unwrap();
        assert_eq!(cache.context_len(), 1);
        // Multi-token steps are refused outright.
        let mut span = cache.prepare_append(1, 2).unwrap();
        assert!(cache
            .write_fused_and_attend(0, &mut span, 1.0, &mut |_, _| unreachable!())
            .is_err());
    }

    /// On an accelerator arena the fused write runs inside the arena's
    /// graph-write bookkeeping: the output, the pages later tokens attend to,
    /// and the dispatch counts match `write_and_attend`.
    #[cfg(feature = "metal")]
    #[test]
    fn fused_write_matches_write_and_attend_on_a_metal_arena() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "fused_write_matches_write_and_attend_on_a_metal_arena",
        ) else {
            return;
        };
        let (kv_heads, heads, dim, page_tokens) = (2usize, 4usize, 8usize, 4u32);
        let cache = |instance: u64| {
            let arena_id = KvArenaId {
                model_instance: ModelInstanceId::new(instance),
                backend: BackendKind::Metal,
                device_ordinal: Some(0),
                generation: 1,
            };
            let group = KvGroupId::new(1);
            let binding = KvLayerBinding {
                model_layer: 0,
                physical_layer: 0,
            };
            let arena = Arc::new(
                crate::backends::kv::CandleAcceleratorKvArena::new_mutation_only(
                    KvArenaConfig {
                        id: arena_id,
                        group,
                        page_tokens,
                        capacity_pages: 2,
                        growth: None,
                        dtype: DType::F16,
                        layers: vec![KvLayerConfig {
                            binding,
                            num_kv_heads: kv_heads as u32,
                            key_head_dim: dim as u32,
                            value_head_dim: dim as u32,
                        }],
                    },
                    device.clone(),
                )
                .unwrap(),
            );
            let blocks = (0..2)
                .map(|index| CacheBlockRef {
                    arena: arena_id,
                    group,
                    index,
                    slot_generation: 1,
                })
                .collect();
            PhysicalPagedKvCache::new(arena, vec![binding], blocks, 0).unwrap()
        };
        let (mut plain, mut fused) = (cache(41), cache(42));
        let tensor = |rows: usize, seed: f32| {
            Tensor::from_vec(
                (0..rows * dim)
                    .map(|i| ((i as f32 + seed) * 0.754_877_7).sin())
                    .collect::<Vec<_>>(),
                (1, rows, dim),
                &Device::Cpu,
            )
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .to_device(&device)
            .unwrap()
        };
        let host = |t: &Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        for token in 0..6 {
            let seed = 10.0 * token as f32;
            let (q, k, v) = (
                tensor(heads, seed),
                tensor(kv_heads, seed + 1.0),
                tensor(kv_heads, seed + 2.0),
            );
            let mut step = plain.prepare_append(token, 1).unwrap();
            let expected = plain
                .write_and_attend(0, &mut step, &q, &k, &v, 0.35)
                .unwrap();
            plain.commit_prepared(step).unwrap();

            let slot = fused.slots_for_append(token, 1).unwrap()[0];
            let flat = (slot.block.index * page_tokens + slot.offset) as usize;
            let mut step = fused.prepare_append(token, 1).unwrap();
            let actual = fused
                .write_fused_and_attend(0, &mut step, 0.35, &mut |keys, values| {
                    let rows = keys.dim(0)? * keys.dim(1)?;
                    keys.reshape((rows, kv_heads, dim))?.slice_set(
                        &k.reshape((1, kv_heads, dim))?,
                        0,
                        flat,
                    )?;
                    values.reshape((rows, kv_heads, dim))?.slice_set(
                        &v.reshape((1, kv_heads, dim))?,
                        0,
                        flat,
                    )?;
                    Ok(q.clone())
                })
                .unwrap()
                .expect("accelerator arenas take fused writes");
            fused.commit_prepared(step).unwrap();
            assert_eq!(host(&actual), host(&expected), "token {token}");
        }
        let (plain_stats, fused_stats) = (
            plain.arena().operation_stats(),
            fused.arena().operation_stats(),
        );
        assert_eq!(fused_stats.slot_write_dispatches, 6);
        assert_eq!(
            fused_stats.slot_write_dispatches,
            plain_stats.slot_write_dispatches
        );
        assert_eq!(
            fused_stats.paged_decode_dispatches,
            plain_stats.paged_decode_dispatches
        );
    }

    /// A probe cache attends causally like any physical cache: the first
    /// query sees only its own key, so its output is its own value, and a
    /// decode step after the prompt attends over every page. Its pages are
    /// the engine's: a probe was one page of its own length, which CUDA's
    /// paged decode refuses (16-, 32- and 64-token pages only), so every
    /// load-time BF16 check that decodes on a probe failed to run and its
    /// model fell back to F32 (Maya1, Maya 2, Chatterbox T3 on the H100).
    fn probe_cache_attends_causally(device: &candle_core::Device, dtype: candle_core::DType) {
        use crate::engine::DEFAULT_KV_PAGE_TOKENS;
        use crate::kernels::numeric_check::{host_f32, xorshift_tensor};

        let (heads, dim, tokens) = (2, 32, DEFAULT_KV_PAGE_TOKENS + 5);
        let mut cache =
            PhysicalPagedKvCache::scratch_for_probe(device, dtype, 2, heads, dim, tokens + 1)
                .unwrap();
        assert_eq!(
            cache.arena.config().page_tokens as usize,
            DEFAULT_KV_PAGE_TOKENS
        );
        assert_eq!(cache.blocks.len(), 2);
        let tensor = |rows, seed| {
            xorshift_tensor(&[rows, heads, dim], seed, 1.0, device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let (q, k, v) = (tensor(tokens, 1), tensor(tokens, 2), tensor(tokens, 3));
        let mut prepared = cache.prepare_append(0, tokens).unwrap();
        for layer in 0..2 {
            let out = cache
                .write_and_attend(layer, &mut prepared, &q, &k, &v, 0.125)
                .unwrap();
            assert_eq!(out.dims(), &[tokens, heads, dim]);
            let out = host_f32(&out).unwrap();
            assert!(out.iter().all(|value| value.is_finite()));
            let first_value = host_f32(&v.narrow(0, 0, 1).unwrap()).unwrap();
            for (got, want) in out[..heads * dim].iter().zip(&first_value) {
                assert!((got - want).abs() < 1e-2, "{got} vs {want}");
            }
        }
        cache.commit_prepared(prepared).unwrap();
        let (q, k, v) = (tensor(1, 4), tensor(1, 5), tensor(1, 6));
        let mut step = cache.prepare_append(tokens, 1).unwrap();
        for layer in 0..2 {
            let out = cache
                .write_and_attend(layer, &mut step, &q, &k, &v, 0.125)
                .unwrap();
            assert_eq!(out.dims(), &[1, heads, dim]);
            assert!(host_f32(&out)
                .unwrap()
                .iter()
                .all(|value| value.is_finite()));
        }
        cache.commit_prepared(step).unwrap();
        assert_eq!(cache.context_len(), tokens + 1);
        assert!(
            cache
                .prepare_append(tokens + 1, 2 * DEFAULT_KV_PAGE_TOKENS - tokens)
                .is_err(),
            "room for whole pages only"
        );
    }

    /// What a model that composes its own attention reads back equals what
    /// it wrote, across page boundaries and uneven spans, with and without a
    /// window.
    fn gathered_context_is_what_was_written(device: &candle_core::Device) {
        let (kv_heads, dim, capacity) = (2usize, 4usize, 64usize);
        let mut caches = test_physical_caches_on(device, 2, kv_heads, dim, capacity, 1);
        let mut cache = caches.remove(0);
        let page_tokens = cache.arena().config().page_tokens as usize;
        let noise = |tokens: usize, seed: u32| {
            let mut state = seed;
            let values = (0..tokens * kv_heads * dim)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state as f32 / u32::MAX as f32) * 2.0 - 1.0
                })
                .collect::<Vec<_>>();
            (
                Tensor::from_vec(values.clone(), (tokens, kv_heads, dim), device).unwrap(),
                values,
            )
        };
        let host = |tensor: &Tensor| {
            tensor
                .to_dtype(candle_core::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let row = kv_heads * dim;
        let window = 5usize;
        let (mut all_keys, mut all_values) = (Vec::new(), Vec::new());
        let mut position = 0usize;
        // Spans that cross a page boundary mid-span.
        for (index, span) in [3usize, 1, page_tokens + 2, 1, 4, 1]
            .into_iter()
            .enumerate()
        {
            let (keys, key_values) = noise(span, 17 + index as u32);
            let (values, value_values) = noise(span, 91 + index as u32);
            all_keys.extend(key_values);
            all_values.extend(value_values);
            let mut step = cache.prepare_append(position, span).unwrap();
            // Layer 0 reads everything; layer 1 a window.
            let (got_keys, got_values, oldest) = cache
                .write_and_gather(0, &mut step, &keys, &values, None)
                .unwrap();
            assert_eq!(oldest, 0);
            assert_eq!(got_keys.dims(), [position + span, kv_heads, dim]);
            assert_eq!(host(&got_keys), all_keys);
            assert_eq!(host(&got_values), all_values);
            let (got_keys, got_values, oldest) = cache
                .write_and_gather(1, &mut step, &values, &keys, Some(window))
                .unwrap();
            // From the first written token's window to the end of the span.
            assert_eq!(oldest, (position + 1).saturating_sub(window));
            assert_eq!(host(&got_keys), all_values[oldest * row..]);
            assert_eq!(host(&got_values), all_keys[oldest * row..]);
            cache.commit_prepared(step).unwrap();
            position += span;
        }
        // The long span crossed at least one page boundary.
        assert!(position > page_tokens + 4);
    }

    #[test]
    fn cpu_gathered_context_is_what_was_written() {
        gathered_context_is_what_was_written(&candle_core::Device::Cpu);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_gathered_context_is_what_was_written() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "metal_gathered_context_is_what_was_written",
        ) else {
            return;
        };
        gathered_context_is_what_was_written(&device);
    }

    /// The eager attention a model composes over a gathered context: scores
    /// plus a gathered bias plus a visibility mask, one softmax over the
    /// scores and the sink, the weighted values. `queries`, `profiles` and
    /// `sinks` are `[seq, heads, ..]`; `keys` and `values` are
    /// [`PhysicalPagedKvCache::write_and_gather`]'s, whose first row sits at
    /// position `oldest`. Returns `[seq, heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn eager_bias_sink_attention(
        queries: &Tensor,
        profiles: &Tensor,
        sinks: &Tensor,
        keys: &Tensor,
        values: &Tensor,
        oldest: usize,
        first: usize,
        window: Option<usize>,
        kv_heads: usize,
    ) -> Tensor {
        let (seq, heads, head_dim) = queries.dims3().unwrap();
        let extent = profiles.dim(2).unwrap();
        let device = queries.device();
        let keys = keys.to_dtype(DType::F32).unwrap();
        let values = values.to_dtype(DType::F32).unwrap();
        let held_now = keys.dim(0).unwrap();
        assert_eq!(oldest + held_now, first + seq);
        // Head-major, as the model holds them.
        let queries = queries.transpose(0, 1).unwrap().contiguous().unwrap();
        let profiles = profiles.transpose(0, 1).unwrap().contiguous().unwrap();
        let sinks = sinks.transpose(0, 1).unwrap().unsqueeze(2).unwrap();

        let mut columns = Vec::with_capacity(seq * held_now);
        let mut inside = Vec::with_capacity(seq * held_now);
        let mut hidden_mask = Vec::with_capacity(seq * held_now);
        for query in 0..seq {
            let query_position = (first + query) as i64;
            for key in 0..held_now {
                let distance = query_position - (oldest + key) as i64;
                let visible = distance >= 0 && window.is_none_or(|window| distance < window as i64);
                let biased = distance >= 0 && distance < extent as i64;
                columns.push(distance.clamp(0, extent as i64 - 1) as u32);
                inside.push(if biased { 1.0f32 } else { 0.0 });
                hidden_mask.push(if visible { 0.0f32 } else { f32::NEG_INFINITY });
            }
        }
        let shape = (1, seq, held_now);
        let columns = Tensor::from_vec(columns, shape, device)
            .unwrap()
            .broadcast_as((heads, seq, held_now))
            .unwrap()
            .contiguous()
            .unwrap();
        let inside = Tensor::from_vec(inside, shape, device).unwrap();
        let hidden_mask = Tensor::from_vec(hidden_mask, shape, device).unwrap();
        let bias = profiles
            .gather(&columns, 2)
            .unwrap()
            .broadcast_mul(&inside)
            .unwrap();

        let groups = heads / kv_heads;
        let per_head = |kv: &Tensor| {
            kv.transpose(0, 1)
                .unwrap()
                .unsqueeze(1)
                .unwrap()
                .broadcast_as((kv_heads, groups, held_now, head_dim))
                .unwrap()
                .reshape((heads, held_now, head_dim))
                .unwrap()
        };
        let key_heads = per_head(&keys);
        let value_heads = per_head(&values);
        let scores = (queries
            .matmul(&key_heads.transpose(1, 2).unwrap().contiguous().unwrap())
            .unwrap()
            * (head_dim as f64).powf(-0.5))
        .unwrap();
        let scores = (scores + bias)
            .unwrap()
            .broadcast_add(&hidden_mask)
            .unwrap();
        let probabilities =
            candle_nn::ops::softmax(&Tensor::cat(&[&scores, &sinks], 2).unwrap(), 2)
                .unwrap()
                .narrow(2, 0, held_now)
                .unwrap();
        probabilities
            .contiguous()
            .unwrap()
            .matmul(&value_heads)
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .contiguous()
            .unwrap()
    }

    /// `max |fused - eager| / max |eager|`.
    fn bias_sink_ratio(fused: &Tensor, eager: &Tensor) -> f32 {
        use crate::kernels::numeric_check::host_f32;
        let (fused, eager) = (host_f32(fused).unwrap(), host_f32(eager).unwrap());
        assert_eq!(fused.len(), eager.len());
        let peak = eager.iter().fold(1e-6f32, |peak, v| peak.max(v.abs()));
        let worst = crate::kernels::numeric_check::max_abs_diff(&fused, &eager);
        assert!(worst.is_finite());
        worst / peak
    }

    /// One cache composes the attention eagerly over
    /// [`PhysicalPagedKvCache::write_and_gather`]; its twin runs
    /// [`PhysicalPagedKvCache::write_and_attend_biased`] over the same keys
    /// and values. Spans cross pages; layer 0 has no window and a bias
    /// shorter than its context, layer 1 a window. Returns the worst
    /// fused-to-eager difference relative to the eager peak.
    fn paged_bias_sink_versus_eager(device: &candle_core::Device, dtype: DType) -> f32 {
        use crate::kernels::numeric_check::xorshift_tensor;

        let (heads, kv_heads, dim, capacity) = (6usize, 2usize, 32usize, 96usize);
        let (window, extents) = (20usize, [12usize, 20]);
        let mut caches =
            test_physical_caches_with_dtype_on(device, dtype, 2, kv_heads, dim, capacity, 2);
        let mut fused_cache = caches.pop().unwrap();
        let mut eager_cache = caches.pop().unwrap();
        let mut worst = 0f32;
        let mut position = 0usize;
        for (index, span) in [3usize, 1, 18, 1, 4, 1, 25, 1, 7].into_iter().enumerate() {
            let seed = 1_000 * (index as u64 + 1);
            let mut eager_step = eager_cache.prepare_append(position, span).unwrap();
            let mut fused_step = fused_cache.prepare_append(position, span).unwrap();
            for (layer, extent) in extents.into_iter().enumerate() {
                let seed = seed + 100 * layer as u64;
                let stored = |seed| {
                    xorshift_tensor(&[span, kv_heads, dim], seed, 1.0, device)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap()
                };
                let (keys, values) = (stored(seed + 1), stored(seed + 2));
                let queries = xorshift_tensor(&[span, heads, dim], seed + 3, 6.0, device).unwrap();
                let profiles =
                    xorshift_tensor(&[span, heads, extent], seed + 4, 2.0, device).unwrap();
                let sinks = xorshift_tensor(&[span, heads], seed + 5, 3.0, device).unwrap();
                let layer_window = (layer == 1).then_some(window);
                let (context_keys, context_values, oldest) = eager_cache
                    .write_and_gather(layer, &mut eager_step, &keys, &values, layer_window)
                    .unwrap();
                let eager = eager_bias_sink_attention(
                    &queries,
                    &profiles,
                    &sinks,
                    &context_keys,
                    &context_values,
                    oldest,
                    position,
                    layer_window,
                    kv_heads,
                );
                let fused = fused_cache
                    .write_and_attend_biased(
                        layer,
                        &mut fused_step,
                        &keys,
                        &values,
                        &queries,
                        &profiles,
                        &sinks,
                        (dim as f32).powf(-0.5),
                        layer_window,
                    )
                    .unwrap();
                assert_eq!(fused.dims(), [span, heads, dim]);
                assert_eq!(fused.dtype(), DType::F32);
                worst = worst.max(bias_sink_ratio(&fused, &eager));
            }
            eager_cache.commit_prepared(eager_step).unwrap();
            fused_cache.commit_prepared(fused_step).unwrap();
            position += span;
        }
        assert_eq!(fused_cache.context_len(), position);
        worst
    }

    #[test]
    fn paged_bias_sink_matches_eager_on_cpu() {
        let worst = paged_bias_sink_versus_eager(&Device::Cpu, DType::F32);
        eprintln!("paged bias/sink versus eager on the CPU: {worst:e} of the peak");
        assert!(worst <= 1e-5, "{worst:e}");
    }

    #[cfg(feature = "metal")]
    #[test]
    fn paged_bias_sink_matches_eager_on_metal() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("paged_bias_sink_matches_eager_on_metal")
        else {
            return;
        };
        for dtype in [DType::F32, DType::F16] {
            let worst = paged_bias_sink_versus_eager(&device, dtype);
            eprintln!(
                "paged bias/sink versus eager on Metal, {dtype:?} K/V: {worst:e} of the peak"
            );
            assert!(worst <= 1e-5, "{dtype:?}: {worst:e}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn paged_bias_sink_matches_eager_on_cuda() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        for dtype in [DType::F32, DType::BF16] {
            let worst = paged_bias_sink_versus_eager(&device, dtype);
            eprintln!("paged bias/sink versus eager on CUDA, {dtype:?} K/V: {worst:e} of the peak");
            assert!(worst <= 1e-5, "{dtype:?}: {worst:e}");
        }
    }

    /// A windowed cache that rotates its pages: the fused attention follows
    /// the cache's window start as the gather does and never reads a page
    /// the cache gave up.
    #[test]
    fn paged_bias_sink_follows_a_rotating_window() {
        use crate::kernels::numeric_check::xorshift_tensor;

        let device = Device::Cpu;
        let (heads, kv_heads, dim) = (4usize, 2usize, 8usize);
        // Three 16-token pages hold a 20-token window and a spare page.
        let (window, capacity) = (20usize, 48usize);
        let mut caches = test_physical_caches_on(&device, 1, kv_heads, dim, capacity, 2);
        let mut fused_cache = caches.pop().unwrap();
        let mut eager_cache = caches.pop().unwrap();
        let mut position = 0usize;
        let mut step_index = 0u64;
        while position < 130 {
            let span = [1usize, 3, 1, 6, 2][step_index as usize % 5];
            for cache in [&mut eager_cache, &mut fused_cache] {
                cache
                    .advance_sliding_window_for_append(position, span, window)
                    .unwrap();
            }
            let seed = 50 * (step_index + 1);
            let keys = xorshift_tensor(&[span, kv_heads, dim], seed, 1.0, &device).unwrap();
            let values = xorshift_tensor(&[span, kv_heads, dim], seed + 1, 1.0, &device).unwrap();
            let queries = xorshift_tensor(&[span, heads, dim], seed + 2, 4.0, &device).unwrap();
            let profiles = xorshift_tensor(&[span, heads, window], seed + 3, 2.0, &device).unwrap();
            let sinks = xorshift_tensor(&[span, heads], seed + 4, 3.0, &device).unwrap();
            let mut eager_step = eager_cache.prepare_append(position, span).unwrap();
            let mut fused_step = fused_cache.prepare_append(position, span).unwrap();
            let (context_keys, context_values, oldest) = eager_cache
                .write_and_gather(0, &mut eager_step, &keys, &values, Some(window))
                .unwrap();
            let eager = eager_bias_sink_attention(
                &queries,
                &profiles,
                &sinks,
                &context_keys,
                &context_values,
                oldest,
                position,
                Some(window),
                kv_heads,
            );
            let fused = fused_cache
                .write_and_attend_biased(
                    0,
                    &mut fused_step,
                    &keys,
                    &values,
                    &queries,
                    &profiles,
                    &sinks,
                    (dim as f32).powf(-0.5),
                    Some(window),
                )
                .unwrap();
            let ratio = bias_sink_ratio(&fused, &eager);
            assert!(ratio <= 1e-5, "position {position}: {ratio:e}");
            eager_cache.commit_prepared(eager_step).unwrap();
            fused_cache.commit_prepared(fused_step).unwrap();
            position += span;
            step_index += 1;
        }
        assert!(fused_cache.window_start() >= 80, "the cache rotated");
        assert_eq!(fused_cache.window_start(), eager_cache.window_start());
    }

    /// Times one layer application both ways at the published geometry (24
    /// heads over 8 KV heads, 128 dims, a 1,024-entry bias): the span's keys
    /// and values are written, then either the context is gathered and the
    /// attention composed eagerly (as [`eager_bias_sink_attention`] does,
    /// host-built index and mask vectors included) or
    /// [`KvArena::paged_decode_biased`] reads the pages. Each case is
    /// `(context, span, window)`; `calls` layer applications are timed read
    /// back one by one and queued before a single readback.
    fn time_bias_sink_paths(
        device: &candle_core::Device,
        dtype: DType,
        cases: &[(usize, usize, Option<usize>)],
        calls: usize,
    ) {
        use crate::backends::kv::PagedKvBiasedDecodeArgs;
        use crate::kernels::numeric_check::{host_f32, xorshift_tensor};

        let (heads, kv_heads, dim, extent) = (24usize, 8usize, 128usize, 1_024usize);
        for &(context, span, window) in cases {
            let mut cache =
                test_physical_caches_with_dtype_on(device, dtype, 1, kv_heads, dim, context, 1)
                    .remove(0);
            let binding = cache.layer_binding(0).unwrap();
            let stored = |tokens: usize, seed: u64| {
                xorshift_tensor(&[tokens, kv_heads, dim], seed, 1.0, device)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let start = context - span;
            if start > 0 {
                let mut fill = cache.prepare_append(0, start).unwrap();
                let completion = cache
                    .arena
                    .write_slots(
                        binding,
                        KvWriteArgs {
                            keys: &stored(start, 1),
                            values: &stored(start, 2),
                            slots: fill.slots.as_ref(),
                        },
                    )
                    .unwrap();
                fill.completions.collect(completion).unwrap();
                cache.commit_prepared(fill).unwrap();
            }
            let step = cache.prepare_append(start, span).unwrap();
            let table = cache
                .sequence_table_from(
                    window.map_or(0, |window| (start + 1).saturating_sub(window)),
                    context,
                )
                .unwrap();
            let oldest = context - table.context_len as usize;
            let batch = KvDecodeBatchMetadata {
                sequences: vec![table.clone()],
            };
            let (keys, values) = (stored(span, 3), stored(span, 4));
            let queries = xorshift_tensor(&[span, heads, dim], 5, 6.0, device).unwrap();
            let profiles = xorshift_tensor(&[span, heads, extent], 6, 2.0, device).unwrap();
            let sinks = xorshift_tensor(&[span, heads], 7, 3.0, device).unwrap();
            let mut completions = Vec::new();
            let mut write = || {
                completions.push(
                    cache
                        .arena
                        .write_slots(
                            binding,
                            KvWriteArgs {
                                keys: &keys,
                                values: &values,
                                slots: step.slots.as_ref(),
                            },
                        )
                        .unwrap(),
                );
            };
            let mut timings = Vec::new();
            for fused in [false, true] {
                let mut apply = || {
                    write();
                    if fused {
                        cache
                            .arena
                            .paged_decode_biased(
                                binding,
                                PagedKvBiasedDecodeArgs {
                                    queries: &queries,
                                    profiles: &profiles,
                                    sinks: &sinks,
                                    batch: &batch,
                                    queries_per_sequence: span as u32,
                                    softmax_scale: (dim as f32).powf(-0.5),
                                    window_tokens: window.map(|window| window as u32),
                                },
                            )
                            .unwrap()
                    } else {
                        let (context_keys, context_values) =
                            cache.arena.gather_context(binding, &table).unwrap();
                        eager_bias_sink_attention(
                            &queries,
                            &profiles,
                            &sinks,
                            &context_keys,
                            &context_values,
                            oldest,
                            start,
                            window,
                            kv_heads,
                        )
                    }
                };
                host_f32(&apply()).unwrap();
                let started = std::time::Instant::now();
                for _ in 0..calls {
                    host_f32(&apply()).unwrap();
                }
                let synced = started.elapsed().as_secs_f64() * 1e3 / calls as f64;
                let started = std::time::Instant::now();
                let outputs = (0..calls).map(|_| apply()).collect::<Vec<_>>();
                host_f32(outputs.last().unwrap()).unwrap();
                let queued = started.elapsed().as_secs_f64() * 1e3 / calls as f64;
                timings.push((synced, queued));
            }
            for completion in completions {
                completion.wait().unwrap();
            }
            eprintln!(
                "bias/sink timing {:?} {dtype:?} K/V: context {context}, {span} queries, window \
                 {window:?}: eager {:.3} ms read back each call, {:.3} ms with {calls} queued; \
                 fused {:.3} ms and {:.3} ms",
                device.location(),
                timings[0].0,
                timings[0].1,
                timings[1].0,
                timings[1].1,
            );
        }
    }

    /// `(context, span, window)` for one query and for prefill spans, on a
    /// full layer and on a layer with a 1,024-token window.
    fn bias_sink_timing_cases(
        contexts: &[usize],
        spans: &[usize],
    ) -> Vec<(usize, usize, Option<usize>)> {
        let mut cases = Vec::new();
        for &span in spans {
            for &context in contexts {
                for window in [Some(1_024), None] {
                    cases.push((context, span, window));
                }
            }
        }
        cases
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "timing; run with --ignored --nocapture"]
    fn paged_bias_sink_timing_fused_versus_eager_on_metal() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "paged_bias_sink_timing_fused_versus_eager_on_metal",
        ) else {
            return;
        };
        let mut cases = bias_sink_timing_cases(&[1_024, 8_192], &[1, 8, 16, 64, 256]);
        // The longest full-layer span runs on its own, with fewer calls.
        cases.retain(|case| *case != (8_192, 256, None));
        time_bias_sink_paths(&device, DType::F16, &cases, 48);
    }

    /// A 256-query span over an 8,192-token context on a full layer. The
    /// eager composition holds several `[24, 256, 8192]` planes per call, so
    /// 48 queued calls did not finish in ten minutes on a 17 GB-free
    /// machine; four calls do.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "timing; run with --ignored --nocapture"]
    fn paged_bias_sink_timing_longest_span_on_metal() {
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(
            "paged_bias_sink_timing_longest_span_on_metal",
        ) else {
            return;
        };
        time_bias_sink_paths(&device, DType::F16, &[(8_192, 256, None)], 4);
    }

    /// Only meaningful in an optimized build: in a dev build neither Candle
    /// nor the host reference is optimized.
    #[test]
    #[ignore = "timing; run with --ignored --nocapture"]
    fn paged_bias_sink_timing_fused_versus_eager_on_cpu() {
        let mut cases = bias_sink_timing_cases(&[1_024, 8_192], &[1]);
        cases.extend(bias_sink_timing_cases(&[1_024], &[64]));
        time_bias_sink_paths(&Device::Cpu, DType::F32, &cases, 4);
    }

    /// The fused call refuses what `write_and_gather` refuses and leaves the
    /// step usable.
    #[test]
    fn paged_bias_sink_refuses_mismatched_spans() {
        let device = Device::Cpu;
        let mut caches = test_physical_caches_on(&device, 1, 1, 4, 32, 1);
        let cache = caches.remove(0);
        let mut step = cache.prepare_append(0, 2).unwrap();
        let kv = Tensor::zeros((2, 1, 4), DType::F32, &device).unwrap();
        let queries = Tensor::zeros((2, 2, 4), DType::F32, &device).unwrap();
        let profiles = Tensor::zeros((2, 2, 3), DType::F32, &device).unwrap();
        let sinks = Tensor::zeros((2, 2), DType::F32, &device).unwrap();
        let one = Tensor::zeros((1, 2, 4), DType::F32, &device).unwrap();
        assert!(cache
            .write_and_attend_biased(0, &mut step, &kv, &kv, &one, &profiles, &sinks, 0.5, None)
            .is_err());
        assert!(cache
            .write_and_attend_biased(
                0,
                &mut step,
                &kv,
                &kv,
                &queries,
                &profiles,
                &sinks,
                0.5,
                Some(0)
            )
            .is_err());
        let out = cache
            .write_and_attend_biased(
                0, &mut step, &kv, &kv, &queries, &profiles, &sinks, 0.5, None,
            )
            .unwrap();
        assert_eq!(out.dims(), [2, 2, 4]);
    }

    #[test]
    fn cpu_probe_cache_attends_causally() {
        probe_cache_attends_causally(&candle_core::Device::Cpu, candle_core::DType::F32);
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_probe_cache_attends_causally_in_f16() {
        let Some((device, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_probe_cache_attends_causally_in_f16")
        else {
            return;
        };
        probe_cache_attends_causally(&device, candle_core::DType::F16);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_probe_cache_attends_causally_in_bf16() {
        let Some(device) = crate::kernels::cuda::cuda_test_device() else {
            return;
        };
        probe_cache_attends_causally(&device, candle_core::DType::BF16);
    }
}
