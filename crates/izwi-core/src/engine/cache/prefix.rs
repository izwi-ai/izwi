//! Committed full-page prefix index for managed physical KV arenas.
//!
//! The index owns no page storage and performs no refcount mutation. Publishing
//! a page is paired with the coordinator's prefix retain during cache commit;
//! eviction returns the exact block whose prefix retain the caller must release.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use super::telemetry::ManagedKvTelemetry;
use crate::engine::cache::coordinator::{KvCacheCoordinator, KvCoordinatorError};
use crate::engine::ModelInstanceId;
use crate::kv::{CacheBlockRef, KvPlanFingerprint};

#[cfg(test)]
use crate::engine::cache::coordinator::KvSnapshot;
#[cfg(test)]
use crate::engine::PlanId;

const PREFIX_NAMESPACE_DOMAIN: &[u8] = b"izwi.kv.prefix-namespace.v1\0";
const PREFIX_PAGE_DOMAIN: &[u8] = b"izwi.kv.prefix-page.v1\0";

/// Everything that can change the numerical meaning of projected K/V.
///
/// A model reload may share pages only when the loaded adapter explicitly
/// supplies the same compatibility digest. `model_instance` still prevents
/// accidental cross-arena sharing by default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPrefixNamespace {
    pub model_instance: ModelInstanceId,
    pub model_revision: [u8; 32],
    pub adapter_abi: [u8; 32],
    pub tokenizer_or_input_encoding: [u8; 32],
    pub position_semantics: [u8; 32],
    pub plan: KvPlanFingerprint,
    pub multimodal_artifact: Option<[u8; 32]>,
    pub cache_salt: [u8; 32],
}

impl KvPrefixNamespace {
    pub fn fingerprint(&self) -> Result<[u8; 32], KvPrefixIndexError> {
        let encoded = serde_json::to_vec(self).map_err(|error| {
            KvPrefixIndexError::Encoding(format!("failed to encode prefix namespace: {error}"))
        })?;
        let mut hasher = Sha256::new();
        hasher.update(PREFIX_NAMESPACE_DOMAIN);
        hasher.update(encoded);
        Ok(hasher.finalize().into())
    }
}

/// Exact full-page identity. Chaining the previous digest makes a matching
/// token page at a different prefix location a different entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPrefixPageKey {
    pub namespace: [u8; 32],
    pub previous_page: Option<[u8; 32]>,
    pub start_position: u64,
    pub tokens: Vec<u32>,
    digest: [u8; 32],
}

impl KvPrefixPageKey {
    pub fn new(
        namespace: &KvPrefixNamespace,
        previous_page: Option<[u8; 32]>,
        start_position: u64,
        tokens: Vec<u32>,
    ) -> Result<Self, KvPrefixIndexError> {
        if tokens.is_empty() {
            return Err(KvPrefixIndexError::PartialPage);
        }
        let namespace = namespace.fingerprint()?;
        let mut hasher = Sha256::new();
        hasher.update(PREFIX_PAGE_DOMAIN);
        hasher.update(namespace);
        match previous_page {
            Some(previous) => {
                hasher.update([1]);
                hasher.update(previous);
            }
            None => hasher.update([0]),
        }
        hasher.update(start_position.to_le_bytes());
        hasher.update((tokens.len() as u64).to_le_bytes());
        for token in &tokens {
            hasher.update(token.to_le_bytes());
        }
        let digest = hasher.finalize().into();
        Ok(Self {
            namespace,
            previous_page,
            start_position,
            tokens,
            digest,
        })
    }

    pub const fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub fn is_complete_page(&self, page_tokens: u32) -> bool {
        page_tokens != 0 && self.tokens.len() == page_tokens as usize
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPrefixHit {
    pub block: CacheBlockRef,
    pub digest: [u8; 32],
    pub token_count: u32,
}

#[derive(Debug, Clone)]
struct PrefixEntry {
    key: KvPrefixPageKey,
    block: CacheBlockRef,
    last_access: u64,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KvPrefixIndexError {
    #[error("prefix pages must contain one complete non-empty page")]
    PartialPage,
    #[error("prefix digest is already bound to different tokens, position, namespace, or page")]
    DigestConflict,
    #[error("one physical page cannot be published under multiple prefix identities")]
    BlockConflict,
    #[error("prefix index encoding failed: {0}")]
    Encoding(String),
    #[error("prefix index access counter overflow")]
    CounterOverflow,
    #[error(transparent)]
    Coordinator(#[from] KvCoordinatorError),
}

/// Bounded exact-match index. It deliberately starts with a page hash rather
/// than a radix tree; chained lookups recover the longest committed prefix.
#[derive(Debug, Clone)]
pub struct CommittedPrefixIndex {
    capacity_pages: usize,
    clock: u64,
    entries: HashMap<[u8; 32], PrefixEntry>,
    /// Whether a page is only reachable through its ancestors (a chained
    /// lookup from the first page), so removing one removes its
    /// descendants. A sliding-window domain's index is not chained: a
    /// sequence attaches the pages of one window, each looked up on its own
    /// ([`CoordinatedPrefixIndex::lookup_window`]), and the pages before
    /// them are gone by design.
    chained: bool,
}

impl CommittedPrefixIndex {
    pub fn new(capacity_pages: usize) -> Self {
        Self {
            capacity_pages,
            clock: 0,
            entries: HashMap::new(),
            chained: true,
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity_pages(&self) -> usize {
        self.capacity_pages
    }

    /// Insert a page only after its cache transaction has committed and the
    /// coordinator has retained a prefix reference.
    pub fn publish(
        &mut self,
        key: KvPrefixPageKey,
        page_tokens: u32,
        block: CacheBlockRef,
    ) -> Result<Vec<CacheBlockRef>, KvPrefixIndexError> {
        if !key.is_complete_page(page_tokens) {
            return Err(KvPrefixIndexError::PartialPage);
        }
        let digest = key.digest();
        if let Some(existing) = self.entries.get(&digest) {
            if existing.key != key {
                return Err(KvPrefixIndexError::DigestConflict);
            }
            if existing.block == block {
                return Ok(Vec::new());
            }
            // The exact page is already published under this identity from
            // another session's block. The index deliberately keeps one block
            // per digest: the recomputing session's private page is simply
            // not shared, and the original binding stays authoritative.
            return Ok(Vec::new());
        }
        if self.entries.values().any(|entry| entry.block == block) {
            return Err(KvPrefixIndexError::BlockConflict);
        }

        let last_access = self.tick()?;
        self.entries.insert(
            digest,
            PrefixEntry {
                key,
                block,
                last_access,
            },
        );

        let mut evicted = Vec::new();
        while self.entries.len() > self.capacity_pages {
            let removed = self.evict_lru();
            if removed.is_empty() {
                break;
            }
            evicted.extend(removed);
        }
        Ok(evicted)
    }

    /// Exact verification is intentional even though SHA-256 collisions are
    /// impractical: lookup correctness must not depend on digest uniqueness.
    pub fn lookup(
        &mut self,
        key: &KvPrefixPageKey,
    ) -> Result<Option<KvPrefixHit>, KvPrefixIndexError> {
        let digest = key.digest();
        let access = self.tick()?;
        let Some(entry) = self.entries.get_mut(&digest) else {
            return Ok(None);
        };
        if entry.key != *key {
            return Ok(None);
        }
        entry.last_access = access;
        Ok(Some(KvPrefixHit {
            block: entry.block,
            digest,
            token_count: entry.key.tokens.len() as u32,
        }))
    }

    /// Remove the least recently used index entry. The returned physical page
    /// may remain alive through table or execution refs; the coordinator owns
    /// that lifetime decision.
    pub fn evict_lru(&mut self) -> Vec<CacheBlockRef> {
        let Some(digest) = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_access)
            .map(|(digest, _)| *digest)
        else {
            return Vec::new();
        };
        self.remove_chain_from(digest)
    }

    pub fn remove(&mut self, digest: [u8; 32]) -> Option<CacheBlockRef> {
        self.entries.remove(&digest).map(|entry| entry.block)
    }

    fn tick(&mut self) -> Result<u64, KvPrefixIndexError> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or(KvPrefixIndexError::CounterOverflow)?;
        Ok(self.clock)
    }

    fn remove_chain_from(&mut self, root: [u8; 32]) -> Vec<CacheBlockRef> {
        if !self.chained {
            return self.remove(root).into_iter().collect();
        }
        let mut pending = vec![root];
        let mut removed = Vec::new();
        while let Some(digest) = pending.pop() {
            pending.extend(
                self.entries
                    .iter()
                    .filter_map(|(child_digest, entry)| {
                        (entry.key.previous_page == Some(digest)).then_some(*child_digest)
                    })
                    .collect::<Vec<_>>(),
            );
            if let Some(entry) = self.entries.remove(&digest) {
                removed.push(entry.block);
            }
        }
        removed
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPrefixPublication {
    pub key: KvPrefixPageKey,
    pub block: CacheBlockRef,
}

/// DS4: the host-resident continuation of a matched prefix chain. The device
/// index holds the head (`KvPrefixMatch::blocks`); these pages live in the
/// arena's host pool until a preparing transaction restores them into the
/// fresh pages it reserved for the span they cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvHostTailMatch {
    /// Token boundary where the device-resident head ends (page-aligned).
    pub device_end_tokens: u32,
    /// Host page digests in chain order.
    pub digests: Vec<[u8; 32]>,
    /// Host pool slot holding each page's bytes, in chain order.
    pub slots: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KvPrefixMatch {
    pub blocks: Vec<CacheBlockRef>,
    pub page_digests: Vec<[u8; 32]>,
    pub reused_tokens: u32,
    /// Host-resident pages that continue the matched chain beyond `blocks`.
    /// `None` when the match is fully device-resident.
    pub host_tail: Option<KvHostTailMatch>,
}

impl KvPrefixMatch {
    /// Drop the last matched page, wherever it lives. Host-tail pages extend
    /// the chain beyond `blocks`, so they must be popped before any device
    /// block; popping a device block for a host digest would misalign the
    /// table with the reused cursor and attach zeroed pages as history.
    pub(crate) fn pop_last_page(&mut self, page_tokens: u32) {
        if self.page_digests.pop().is_none() {
            return;
        }
        match self.host_tail.as_mut() {
            Some(tail) if !tail.digests.is_empty() => {
                tail.digests.pop();
                tail.slots.pop();
                if tail.digests.is_empty() {
                    self.host_tail = None;
                }
            }
            _ => {
                self.blocks.pop();
            }
        }
        self.reused_tokens = self
            .reused_tokens
            .checked_sub(page_tokens)
            .expect("matched chain holds complete pages");
        debug_assert_eq!(
            self.page_digests.len(),
            self.blocks.len() + self.host_tail.as_ref().map_or(0, |tail| tail.digests.len()),
            "prefix match digests must cover exactly the device and host pages"
        );
    }
}

/// Non-removing view of one LRU subtree, returned by
/// [`CommittedPrefixIndex::lru_subtree`] for the DS4 demotion picker. The
/// keys are cloned so the host chain index can re-register the pages under
/// their exact identity.
#[derive(Debug, Clone)]
pub struct LruSubtreeView {
    pub digests: Vec<[u8; 32]>,
    pub keys: Vec<KvPrefixPageKey>,
    pub blocks: Vec<CacheBlockRef>,
}

/// Couples index visibility to coordinator ownership. Index changes are built
/// on a private clone, the coordinator atomically commits table/ref mutations,
/// and only then is the staged index made visible to admission lookups.
#[derive(Debug, Clone)]
pub struct CoordinatedPrefixIndex {
    index: CommittedPrefixIndex,
    telemetry: Arc<ManagedKvTelemetry>,
}

pub(crate) struct StagedPrefixCommit {
    index: CommittedPrefixIndex,
    retained: Vec<CacheBlockRef>,
    released: Vec<CacheBlockRef>,
}

impl StagedPrefixCommit {
    pub(crate) fn retained(&self) -> &[CacheBlockRef] {
        &self.retained
    }

    pub(crate) fn released(&self) -> &[CacheBlockRef] {
        &self.released
    }
}

impl CoordinatedPrefixIndex {
    #[cfg(test)]
    pub fn new(capacity_pages: usize) -> Self {
        Self::with_telemetry(capacity_pages, Arc::new(ManagedKvTelemetry::default()))
    }

    pub fn with_telemetry(capacity_pages: usize, telemetry: Arc<ManagedKvTelemetry>) -> Self {
        Self {
            index: CommittedPrefixIndex::new(capacity_pages),
            telemetry,
        }
    }

    /// This index for a sliding-window domain: every page stands alone
    /// (see [`CommittedPrefixIndex`]'s `chained`).
    pub fn unchained(mut self) -> Self {
        self.index.chained = false;
        self
    }

    pub fn telemetry(&self) -> &Arc<ManagedKvTelemetry> {
        &self.telemetry
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn capacity_pages(&self) -> usize {
        self.index.capacity_pages()
    }

    /// Commit a written cache transaction and publish complete pages in one
    /// control-plane operation. Any validation or CAS failure leaves the live
    /// prefix index unchanged.
    #[cfg(test)]
    pub fn commit_transaction(
        &mut self,
        coordinator: &mut KvCacheCoordinator,
        txn_id: PlanId,
        page_tokens: u32,
        publications: &[KvPrefixPublication],
    ) -> Result<KvSnapshot, KvPrefixIndexError> {
        let staged = self.stage_transaction(page_tokens, publications)?;
        let snapshot =
            coordinator.commit_with_prefix_updates(txn_id, staged.retained(), staged.released())?;
        self.apply_staged(staged);
        Ok(snapshot)
    }

    /// Build the next index and its coordinator reference delta without
    /// changing live lookup visibility or page ownership.
    pub(crate) fn stage_transaction(
        &self,
        page_tokens: u32,
        publications: &[KvPrefixPublication],
    ) -> Result<StagedPrefixCommit, KvPrefixIndexError> {
        let before = self
            .index
            .entries
            .values()
            .map(|entry| entry.block)
            .collect::<std::collections::HashSet<_>>();
        let mut staged = self.index.clone();
        for publication in publications {
            staged.publish(publication.key.clone(), page_tokens, publication.block)?;
        }
        let after = staged
            .entries
            .values()
            .map(|entry| entry.block)
            .collect::<std::collections::HashSet<_>>();
        let retained = after.difference(&before).copied().collect::<Vec<_>>();
        let released = before.difference(&after).copied().collect::<Vec<_>>();
        Ok(StagedPrefixCommit {
            index: staged,
            retained,
            released,
        })
    }

    pub(crate) fn apply_staged(&mut self, staged: StagedPrefixCommit) {
        self.index = staged.index;
        for _ in &staged.released {
            self.telemetry.record_prefix_eviction();
        }
    }

    /// Return the longest exact chain of committed, complete pages. Partial
    /// prompt tails are deliberately excluded and remain request-private.
    pub fn lookup_longest(
        &mut self,
        namespace: &KvPrefixNamespace,
        tokens: &[u32],
        page_tokens: u32,
    ) -> Result<KvPrefixMatch, KvPrefixIndexError> {
        if page_tokens == 0 {
            return Err(KvPrefixIndexError::PartialPage);
        }
        let page_tokens = page_tokens as usize;
        let mut matched = KvPrefixMatch::default();
        let mut previous = None;
        for (page_index, page) in tokens.chunks_exact(page_tokens).enumerate() {
            let start_position = u64::try_from(page_index)
                .ok()
                .and_then(|page| page.checked_mul(page_tokens as u64))
                .ok_or(KvPrefixIndexError::CounterOverflow)?;
            let key = KvPrefixPageKey::new(namespace, previous, start_position, page.to_vec())?;
            let Some(hit) = self.index.lookup(&key)? else {
                break;
            };
            matched.blocks.push(hit.block);
            matched.page_digests.push(hit.digest);
            matched.reused_tokens = matched
                .reused_tokens
                .checked_add(hit.token_count)
                .ok_or(KvPrefixIndexError::CounterOverflow)?;
            previous = Some(hit.digest);
        }
        Ok(matched)
    }

    /// The committed pages `first_page..` of `tokens` (whole pages), each
    /// looked up on its own: what a sliding-window domain attaches at the
    /// cursor `tokens.len()`. All of them or nothing: a match reuses
    /// `tokens.len()` tokens and lists the blocks and digests of those pages
    /// only; a miss is the empty match.
    pub fn lookup_window(
        &mut self,
        namespace: &KvPrefixNamespace,
        tokens: &[u32],
        page_tokens: u32,
        first_page: usize,
    ) -> Result<KvPrefixMatch, KvPrefixIndexError> {
        if page_tokens == 0 {
            return Err(KvPrefixIndexError::PartialPage);
        }
        let page_len = page_tokens as usize;
        if tokens.is_empty() || !tokens.len().is_multiple_of(page_len) {
            return Ok(KvPrefixMatch::default());
        }
        let mut matched = KvPrefixMatch::default();
        let mut previous = None;
        for (page_index, page) in tokens.chunks_exact(page_len).enumerate() {
            let start_position = u64::try_from(page_index * page_len)
                .map_err(|_| KvPrefixIndexError::CounterOverflow)?;
            let key = KvPrefixPageKey::new(namespace, previous, start_position, page.to_vec())?;
            previous = Some(key.digest());
            if page_index < first_page {
                continue;
            }
            let Some(hit) = self.index.lookup(&key)? else {
                return Ok(KvPrefixMatch::default());
            };
            matched.blocks.push(hit.block);
            matched.page_digests.push(hit.digest);
        }
        matched.reused_tokens =
            u32::try_from(tokens.len()).map_err(|_| KvPrefixIndexError::CounterOverflow)?;
        Ok(matched)
    }

    /// The greatest whole-page cursor of `tokens` at which
    /// [`Self::lookup_window`] finds every page of a `window`: where a
    /// sequence can attach a sliding-window domain. Zero when there is none.
    /// Reads the index only; an admission probe asks before any attach.
    pub fn longest_window_cursor(
        &self,
        namespace: &KvPrefixNamespace,
        tokens: &[u32],
        page_tokens: u32,
        window: u32,
    ) -> Result<u32, KvPrefixIndexError> {
        if page_tokens == 0 {
            return Err(KvPrefixIndexError::PartialPage);
        }
        let page_len = page_tokens as usize;
        let (mut previous, mut run, mut best) = (None, 0usize, 0u32);
        for (page_index, page) in tokens.chunks_exact(page_len).enumerate() {
            let start_position = u64::try_from(page_index * page_len)
                .map_err(|_| KvPrefixIndexError::CounterOverflow)?;
            let key = KvPrefixPageKey::new(namespace, previous, start_position, page.to_vec())?;
            let digest = key.digest();
            previous = Some(digest);
            let committed = self
                .index
                .entries
                .get(&digest)
                .is_some_and(|entry| entry.key == key);
            run = if committed { run + 1 } else { 0 };
            let cursor = u32::try_from((page_index + 1) * page_len)
                .map_err(|_| KvPrefixIndexError::CounterOverflow)?;
            let oldest_key = cursor.saturating_add(1).saturating_sub(window);
            let first_page = (oldest_key / page_tokens) as usize;
            if run >= page_index + 1 - first_page {
                best = cursor;
            }
        }
        Ok(best)
    }

    /// Evict one LRU entry and release exactly its durable prefix reference.
    /// A failure leaves the live index untouched.
    pub fn evict_lru(
        &mut self,
        coordinator: &mut KvCacheCoordinator,
    ) -> Result<Vec<CacheBlockRef>, KvPrefixIndexError> {
        let mut staged = self.index.clone();
        let blocks = staged.evict_lru();
        if blocks.is_empty() {
            return Ok(Vec::new());
        }
        coordinator.release_prefixes(&blocks)?;
        self.index = staged;
        for _ in &blocks {
            self.telemetry.record_prefix_eviction();
        }
        Ok(blocks)
    }

    /// Evict the least-recently-used chain that does not contain any block in
    /// `protected` and that frees at least one page. Admission uses this after
    /// a prefix hit so reclaiming old prefixes cannot invalidate the exact
    /// shared pages it is about to reserve. Chains whose pages are all still
    /// owned by live tables or pins are kept: dropping them would empty the
    /// index without returning a single page, so an empty result means no
    /// eviction can relieve capacity right now.
    pub fn evict_lru_excluding(
        &mut self,
        coordinator: &mut KvCacheCoordinator,
        protected: &std::collections::HashSet<CacheBlockRef>,
    ) -> Result<Vec<CacheBlockRef>, KvPrefixIndexError> {
        let mut candidates = self
            .index
            .entries
            .iter()
            .map(|(digest, entry)| (*digest, entry.last_access))
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(_, last_access)| *last_access);
        for (digest, _) in candidates {
            let mut staged = self.index.clone();
            let blocks = staged.remove_chain_from(digest);
            if blocks.is_empty()
                || blocks.iter().any(|block| protected.contains(block))
                || !blocks
                    .iter()
                    .any(|block| coordinator.is_prefix_only(*block))
            {
                continue;
            }
            coordinator.release_prefixes(&blocks)?;
            self.index = staged;
            for _ in &blocks {
                self.telemetry.record_prefix_eviction();
            }
            return Ok(blocks);
        }
        Ok(Vec::new())
    }

    /// Inspect the least-recently-used subtree without removing it, refreshing
    /// its access ticks. The DS4 demotion picker uses this to select the same
    /// victim an eviction would remove while protecting the selection from a
    /// concurrent eviction pass until the transfer pins land.
    pub fn lru_subtree(&mut self) -> Option<LruSubtreeView> {
        let root = self
            .index
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_access)
            .map(|(digest, _)| *digest)?;
        let access = self.index.tick().ok()?;
        let mut digests = Vec::new();
        let mut keys = Vec::new();
        let mut blocks = Vec::new();
        let mut pending = vec![root];
        while let Some(digest) = pending.pop() {
            let (key, block) = match self.index.entries.get(&digest) {
                Some(entry) => (entry.key.clone(), entry.block),
                None => continue,
            };
            if self.index.chained {
                pending.extend(
                    self.index
                        .entries
                        .iter()
                        .filter_map(|(child_digest, child)| {
                            (child.key.previous_page == Some(digest)).then_some(*child_digest)
                        })
                        .collect::<Vec<_>>(),
                );
            }
            if let Some(entry) = self.index.entries.get_mut(&digest) {
                entry.last_access = access;
            }
            digests.push(digest);
            keys.push(key);
            blocks.push(block);
        }
        Some(LruSubtreeView {
            digests,
            keys,
            blocks,
        })
    }

    /// Remove an exact subtree from the device index and release exactly its
    /// durable prefix references (DS4 demotion completion). The arena pages
    /// recycle once nothing else holds them. A failure leaves the live index
    /// untouched.
    pub fn remove_subtree(
        &mut self,
        coordinator: &mut KvCacheCoordinator,
        digests: &[[u8; 32]],
    ) -> Result<(), KvPrefixIndexError> {
        let mut staged = self.index.clone();
        let mut blocks = Vec::new();
        for digest in digests {
            if let Some(block) = staged.remove(*digest) {
                blocks.push(block);
            }
        }
        if blocks.is_empty() {
            return Ok(());
        }
        coordinator.release_prefixes(&blocks)?;
        self.index = staged;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::backends::BackendKind;
    use crate::engine::cache::coordinator::{
        KvBlockIntent, KvGroupReservation, KvReserveRequest, KvWriteReceipt,
    };
    use crate::engine::{ModelInstanceId, SessionKey};
    use crate::kv::{CacheDomainId, KvArenaId, KvGroupId, KvPlanFingerprint};

    use super::*;

    fn namespace(salt: u8) -> KvPrefixNamespace {
        KvPrefixNamespace {
            model_instance: ModelInstanceId::new(7),
            model_revision: [1; 32],
            adapter_abi: [2; 32],
            tokenizer_or_input_encoding: [3; 32],
            position_semantics: [4; 32],
            plan: KvPlanFingerprint::new([5; 32]),
            multimodal_artifact: None,
            cache_salt: [salt; 32],
        }
    }

    #[test]
    fn popping_a_matched_page_consumes_the_host_tail_before_device_blocks() {
        let digest = |byte: u8| [byte; 32];
        let mut matched = KvPrefixMatch {
            blocks: vec![block(0), block(1), block(2), block(3)],
            page_digests: (0..6).map(digest).collect(),
            reused_tokens: 6 * 4,
            host_tail: Some(KvHostTailMatch {
                device_end_tokens: 4 * 4,
                digests: vec![digest(4), digest(5)],
                slots: vec![7, 8],
            }),
        };

        // Walking back to the snapshot at 4 pages must drop the two host
        // pages and keep every device block that still backs the cursor.
        matched.pop_last_page(4);
        assert_eq!(matched.blocks.len(), 4);
        assert_eq!(matched.host_tail.as_ref().unwrap().slots, vec![7]);
        matched.pop_last_page(4);
        assert_eq!(matched.blocks.len(), 4);
        assert!(matched.host_tail.is_none());
        assert_eq!(matched.reused_tokens, 4 * 4);

        matched.pop_last_page(4);
        assert_eq!(matched.blocks, vec![block(0), block(1), block(2)]);
        assert_eq!(matched.page_digests.len(), 3);
        assert_eq!(matched.reused_tokens, 3 * 4);
    }

    fn block(index: u32) -> CacheBlockRef {
        CacheBlockRef {
            arena: KvArenaId {
                model_instance: ModelInstanceId::new(7),
                backend: BackendKind::Cpu,
                device_ordinal: None,
                generation: 1,
            },
            group: KvGroupId::new(0),
            index,
            slot_generation: 1,
        }
    }

    fn written_fresh_transaction(
        coordinator: &mut KvCacheCoordinator,
        txn_id: PlanId,
        snapshot: KvSnapshot,
        tokens: u32,
    ) -> CacheBlockRef {
        coordinator
            .reserve(KvReserveRequest {
                txn_id,
                expected: snapshot,
                target_committed_tokens: tokens,
                target_window_start: 0,
                groups: vec![KvGroupReservation {
                    group: KvGroupId::new(0),
                    blocks: vec![KvBlockIntent::Fresh],
                }],
            })
            .unwrap();
        let prepared = coordinator.prepare(txn_id).unwrap();
        coordinator
            .complete_write(KvWriteReceipt {
                txn_id,
                committed_tokens: tokens,
                written_blocks: prepared.writable_blocks.clone(),
            })
            .unwrap();
        prepared.writable_blocks[0]
    }

    #[test]
    fn namespace_and_chain_are_part_of_page_identity() {
        let first = KvPrefixPageKey::new(&namespace(9), None, 0, vec![1, 2]).unwrap();
        let chained =
            KvPrefixPageKey::new(&namespace(9), Some(first.digest()), 2, vec![3, 4]).unwrap();
        let unchained = KvPrefixPageKey::new(&namespace(9), None, 2, vec![3, 4]).unwrap();
        let other_namespace = KvPrefixPageKey::new(&namespace(8), None, 0, vec![1, 2]).unwrap();
        assert_ne!(chained.digest(), unchained.digest());
        assert_ne!(first.digest(), other_namespace.digest());
    }

    #[test]
    fn partial_pages_are_never_published() {
        let key = KvPrefixPageKey::new(&namespace(1), None, 0, vec![1]).unwrap();
        let error = CommittedPrefixIndex::new(1)
            .publish(key, 2, block(0))
            .unwrap_err();
        assert_eq!(error, KvPrefixIndexError::PartialPage);
    }

    #[test]
    fn lookup_is_exact_and_lru_eviction_returns_the_retained_block() {
        let mut index = CommittedPrefixIndex::new(2);
        let first = KvPrefixPageKey::new(&namespace(1), None, 0, vec![1, 2]).unwrap();
        let second =
            KvPrefixPageKey::new(&namespace(1), Some(first.digest()), 2, vec![3, 4]).unwrap();
        let third =
            KvPrefixPageKey::new(&namespace(1), Some(second.digest()), 4, vec![5, 6]).unwrap();

        assert!(
            index
                .publish(first.clone(), 2, block(0))
                .unwrap()
                .is_empty()
        );
        assert!(
            index
                .publish(second.clone(), 2, block(1))
                .unwrap()
                .is_empty()
        );
        assert_eq!(index.lookup(&first).unwrap().unwrap().block, block(0));
        assert_eq!(
            index.publish(third, 2, block(2)).unwrap(),
            vec![block(1), block(2)]
        );
        assert!(index.lookup(&second).unwrap().is_none());
        assert_eq!(index.lookup(&first).unwrap().unwrap().token_count, 2);
    }

    #[test]
    fn duplicate_publication_is_idempotent_and_keeps_the_original_binding() {
        let mut index = CommittedPrefixIndex::new(2);
        let key = KvPrefixPageKey::new(&namespace(1), None, 0, vec![1, 2]).unwrap();
        index.publish(key.clone(), 2, block(0)).unwrap();
        // Identical republication from the owning block is a no-op.
        assert!(index.publish(key.clone(), 2, block(0)).unwrap().is_empty());
        // A recomputing session re-publishes the same page identity from its
        // own private block; the index keeps one authoritative binding per
        // digest instead of rejecting the commit.
        assert!(index.publish(key.clone(), 2, block(1)).unwrap().is_empty());
        assert_eq!(index.lookup(&key).unwrap().unwrap().block, block(0));
    }

    #[test]
    fn publication_is_invisible_until_the_written_transaction_commits() {
        let arena = block(0).arena;
        let session = SessionKey::new("prefix-atomic".into(), 1);
        let mut coordinator = KvCacheCoordinator::new(arena, 2);
        let initial = coordinator
            .register_table(session.clone(), CacheDomainId::new(0))
            .unwrap();
        let published = written_fresh_transaction(&mut coordinator, 11, initial, 2);
        let key = KvPrefixPageKey::new(&namespace(1), None, 0, vec![1, 2]).unwrap();
        let mut index = CoordinatedPrefixIndex::new(2);

        assert!(
            index
                .lookup_longest(&namespace(1), &[1, 2], 2)
                .unwrap()
                .blocks
                .is_empty()
        );
        index
            .commit_transaction(
                &mut coordinator,
                11,
                2,
                &[KvPrefixPublication {
                    key,
                    block: published,
                }],
            )
            .unwrap();
        assert_eq!(
            index
                .lookup_longest(&namespace(1), &[1, 2, 9], 2)
                .unwrap()
                .blocks,
            vec![published]
        );
        assert_eq!(coordinator.stats().prefix_refs, 1);

        assert_eq!(index.evict_lru(&mut coordinator).unwrap(), vec![published]);
        assert_eq!(coordinator.stats().prefix_refs, 0);
        assert_eq!(coordinator.stats().table_refs, 1);
        coordinator
            .release_table(&session, CacheDomainId::new(0))
            .unwrap();
        assert_eq!(coordinator.stats().allocated_pages, 0);
        coordinator.check_invariants().unwrap();
    }

    #[test]
    fn failed_or_aborted_work_never_reaches_prefix_lookup() {
        let arena = block(0).arena;
        let session = SessionKey::new("prefix-abort".into(), 1);
        let mut coordinator = KvCacheCoordinator::new(arena, 2);
        let initial = coordinator
            .register_table(session, CacheDomainId::new(0))
            .unwrap();
        let candidate = written_fresh_transaction(&mut coordinator, 12, initial, 1);
        let key = KvPrefixPageKey::new(&namespace(1), None, 0, vec![7]).unwrap();
        let mut index = CoordinatedPrefixIndex::new(2);
        assert_eq!(
            index
                .commit_transaction(
                    &mut coordinator,
                    12,
                    2,
                    &[KvPrefixPublication {
                        key,
                        block: candidate,
                    }],
                )
                .unwrap_err(),
            KvPrefixIndexError::PartialPage
        );
        assert!(index.is_empty());
        assert!(coordinator.abort(12).unwrap());
        assert!(
            index
                .lookup_longest(&namespace(1), &[7, 8], 2)
                .unwrap()
                .blocks
                .is_empty()
        );
        assert_eq!(coordinator.stats().prefix_refs, 0);
        coordinator.check_invariants().unwrap();
    }

    /// Pages of two tokens of `tokens`, each published as committed at the
    /// block of its page number, except the pages in `missing`.
    fn windowed_index(tokens: &[u32], missing: &[usize]) -> CoordinatedPrefixIndex {
        let mut index = CoordinatedPrefixIndex::new(16).unchained();
        let mut previous = None;
        for (page, ids) in tokens.as_chunks::<2>().0.iter().enumerate() {
            let key =
                KvPrefixPageKey::new(&namespace(9), previous, page as u64 * 2, ids.to_vec())
                    .unwrap();
            previous = Some(key.digest());
            if !missing.contains(&page) {
                index.index.publish(key, 2, block(page as u32)).unwrap();
            }
        }
        index
    }

    #[test]
    fn a_window_lookup_takes_the_pages_of_one_window_and_nothing_before_them() {
        let tokens = (0..12).collect::<Vec<u32>>();
        // Pages 0 and 1 are gone, as a window that moved on leaves them.
        let mut index = windowed_index(&tokens, &[0, 1]);
        let matched = index.lookup_window(&namespace(9), &tokens, 2, 4).unwrap();
        assert_eq!(matched.reused_tokens, 12);
        assert_eq!(matched.blocks, vec![block(4), block(5)]);
        // A window that reaches a missing page is no match at all.
        let missed = index.lookup_window(&namespace(9), &tokens, 2, 1).unwrap();
        assert_eq!((missed.reused_tokens, missed.blocks.len()), (0, 0));
        // Another conversation's pages are another chain.
        let mut other = tokens.clone();
        other[0] = 99;
        let foreign = index.lookup_window(&namespace(9), &other, 2, 4).unwrap();
        assert_eq!(foreign.reused_tokens, 0);
        // A partial page is never part of a cursor.
        let partial = index.lookup_window(&namespace(9), &tokens[..11], 2, 4);
        assert_eq!(partial.unwrap().reused_tokens, 0);
    }

    #[test]
    fn the_window_cursor_walks_back_to_where_a_whole_window_is_committed() {
        let tokens = (0..12).collect::<Vec<u32>>();
        // A window of 4 tokens at cursor c attends keys from c - 3: the
        // two pages before the cursor.
        let cursor = |missing: &[usize], upto: usize| {
            windowed_index(&tokens, missing)
                .longest_window_cursor(&namespace(9), &tokens[..upto], 2, 4)
                .unwrap()
        };
        assert_eq!(cursor(&[], 12), 12);
        assert_eq!(cursor(&[], 11), 10, "whole pages only");
        // Pages 0 to 3 released: cursor 12 needs pages 4 and 5.
        assert_eq!(cursor(&[0, 1, 2, 3], 12), 12);
        // Without page 5 the cursor falls to 10 (pages 3 and 4); without
        // page 3 as well, to 6 (pages 1 and 2); then to 2 (page 0); then
        // to nothing a window covers.
        assert_eq!(cursor(&[5], 12), 10);
        assert_eq!(cursor(&[3, 5], 12), 6);
        assert_eq!(cursor(&[1, 3, 5], 12), 2);
        assert_eq!(cursor(&[0, 1, 3, 5], 12), 0);
    }

    #[test]
    fn evicting_a_window_page_leaves_the_pages_after_it() {
        let tokens = (0..8).collect::<Vec<u32>>();
        let mut index = windowed_index(&tokens, &[]);
        // Page 0 is the least recently used; its descendants stay.
        assert_eq!(index.index.evict_lru(), vec![block(0)]);
        assert_eq!(index.len(), 3);
        let matched = index.lookup_window(&namespace(9), &tokens, 2, 2).unwrap();
        assert_eq!(matched.blocks, vec![block(2), block(3)]);
    }

    #[test]
    fn evicting_a_chain_ancestor_cannot_leave_unreachable_descendants() {
        let mut index = CommittedPrefixIndex::new(3);
        let first = KvPrefixPageKey::new(&namespace(1), None, 0, vec![1, 2]).unwrap();
        let second =
            KvPrefixPageKey::new(&namespace(1), Some(first.digest()), 2, vec![3, 4]).unwrap();
        index.publish(first, 2, block(0)).unwrap();
        index.publish(second, 2, block(1)).unwrap();
        assert_eq!(index.evict_lru(), vec![block(0), block(1)]);
        assert!(index.is_empty());
    }
}
