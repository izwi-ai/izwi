//! The hashed n-gram memory's addressing: which table rows a token reads.
//!
//! For each token, the n-grams ending at it (orders 2 to `ngram_size`) are
//! hashed into `heads_per_ngram` heads each: the token ids are multiplied by
//! per-position odd multipliers and XORed (64-bit, the products cannot
//! overflow because every multiplier is below `2^63 / vocab`), then reduced
//! modulo a per-head prime and offset into one shared table. A predecessor
//! at or before the last `segment_token` (`<|endoftext|>`) reads as
//! `segment_token`; the token's own `segment_token` does not cut its n-gram.
//! The start of a sequence reads as `segment_token` too.
//!
//! The multipliers, head sizes and offsets are recomputed here from the
//! config (splitmix64 with the config seed, consecutive primes from the
//! vocabulary base) and must equal the buffers the checkpoint stores.

use super::config::PleGeometry;
use crate::error::{Error, Result};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const LAYER_PRIME: u64 = 10_007;

fn splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// The per-position multipliers of the `ple_index`-th PLE layer.
pub fn layer_multipliers(vocab: usize, ngram_size: usize, ple_index: usize, seed: u64) -> Vec<u64> {
    let max_long = (1u64 << 63) - 1;
    let multiplier_max = max_long / (vocab.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(LAYER_PRIME.wrapping_mul(ple_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The `count`-th prime after `start`.
fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// Table rows of each head of one PLE layer: sizes, offsets and the padded total.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadLayout {
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    pub total: u64,
    pub padded_total: u64,
}

pub fn head_layout(ple: &PleGeometry, ple_index: usize) -> HeadLayout {
    let heads = ple.heads();
    let mut sizes = Vec::with_capacity(heads);
    let mut offsets = Vec::with_capacity(heads);
    let mut total = 0u64;
    let mut prime = ple.vocab_base - 1;
    let first_global = ple_index * heads;
    // The primes of earlier PLE layers come first.
    for _ in 0..first_global {
        prime = nth_prime_after(prime, 1);
    }
    for _ in 0..heads {
        prime = nth_prime_after(prime, 1);
        sizes.push(prime);
        offsets.push(total);
        total += prime;
    }
    let multiple = ple.vocab_multiple.max(1);
    HeadLayout {
        sizes,
        offsets,
        total,
        padded_total: total.div_ceil(multiple) * multiple,
    }
}

/// Hashes token n-grams into table rows for one PLE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHasher {
    multipliers: Vec<u64>,
    layout: HeadLayout,
    heads_per_ngram: usize,
    ngram_size: usize,
    segment_token: u32,
}

impl NgramHasher {
    /// The hasher recomputed from the config.
    pub fn new(ple: &PleGeometry, vocab: usize, ple_index: usize) -> Self {
        Self {
            multipliers: layer_multipliers(vocab, ple.ngram_size, ple_index, ple.seed),
            layout: head_layout(ple, ple_index),
            heads_per_ngram: ple.heads_per_ngram,
            ngram_size: ple.ngram_size,
            segment_token: ple.segment_token,
        }
    }

    /// Fails unless the checkpoint's stored buffers equal the recomputed ones.
    pub fn verify_stored(&self, multipliers: &[i64], sizes: &[i64], offsets: &[i64]) -> Result<()> {
        let check = |name: &str, stored: &[i64], expected: &[u64]| -> Result<()> {
            let same = stored.len() == expected.len()
                && stored
                    .iter()
                    .zip(expected)
                    .all(|(&s, &e)| s >= 0 && s as u64 == e);
            if same {
                Ok(())
            } else {
                Err(Error::ModelLoadError(format!(
                    "Qwen4 checkpoint: stored n-gram {name} {stored:?} differ from the recomputed {expected:?}"
                )))
            }
        };
        check("multipliers", multipliers, &self.multipliers)?;
        check("head sizes", sizes, &self.layout.sizes)?;
        check("head offsets", offsets, &self.layout.offsets)
    }

    pub fn layout(&self) -> &HeadLayout {
        &self.layout
    }

    pub fn multipliers(&self) -> &[u64] {
        &self.multipliers
    }

    pub fn heads(&self) -> usize {
        self.layout.sizes.len()
    }

    pub fn segment_token(&self) -> u32 {
        self.segment_token
    }

    /// The rows of one token given its predecessors as the n-gram reads them
    /// (`context[0]` is the previous token; already resolved for segment ends).
    pub fn rows_into(&self, token: u32, context: &[u32], out: &mut [u64]) {
        debug_assert_eq!(context.len(), self.ngram_size - 1);
        debug_assert_eq!(out.len(), self.heads());
        let mut mixed = (token as u64).wrapping_mul(self.multipliers[0]);
        for order in 2..=self.ngram_size {
            mixed ^= (context[order - 2] as u64).wrapping_mul(self.multipliers[order - 1]);
            for head in 0..self.heads_per_ngram {
                let index = (order - 2) * self.heads_per_ngram + head;
                out[index] = mixed % self.layout.sizes[index] + self.layout.offsets[index];
            }
        }
    }

    /// The rows of every token of `tokens`, continuing `context`.
    pub fn rows(&self, context: &NgramContext, tokens: &[u32]) -> Vec<u64> {
        let heads = self.heads();
        let mut out = vec![0u64; tokens.len() * heads];
        let mut context = context.clone();
        let mut resolved = vec![0u32; self.ngram_size - 1];
        for (index, &token) in tokens.iter().enumerate() {
            context.resolve_into(&mut resolved);
            self.rows_into(
                token,
                &resolved,
                &mut out[index * heads..(index + 1) * heads],
            );
            context.push(token);
        }
        out
    }
}

/// The previous tokens of a sequence as the n-gram memory reads them.
///
/// Holds the last `ngram_size - 1` raw token ids (the start of a sequence is
/// `segment_token`); [`NgramContext::resolve_into`] applies the segment rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramContext {
    /// Newest first.
    recent: Vec<u32>,
    segment_token: u32,
}

impl NgramContext {
    pub fn start(context: usize, segment_token: u32) -> Self {
        Self {
            recent: vec![segment_token; context],
            segment_token,
        }
    }

    /// The context after `history` (the whole token history or its tail).
    pub fn after(history: &[u32], context: usize, segment_token: u32) -> Self {
        let mut state = Self::start(context, segment_token);
        for &token in &history[history.len().saturating_sub(context)..] {
            state.push(token);
        }
        state
    }

    pub fn push(&mut self, token: u32) {
        if self.recent.is_empty() {
            return;
        }
        self.recent.rotate_right(1);
        self.recent[0] = token;
    }

    /// Predecessors as read: once a segment token is met walking back, it and
    /// everything before it read as the segment token.
    pub fn resolve_into(&self, out: &mut [u32]) {
        let mut cut = false;
        for (slot, &token) in out.iter_mut().zip(&self.recent) {
            if cut || token == self.segment_token {
                cut = true;
                *slot = self.segment_token;
            } else {
                *slot = token;
            }
        }
    }

    /// The raw recent tokens, newest first.
    pub fn recent(&self) -> &[u32] {
        &self.recent
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::architectures::qwen4::config::Qwen4Config;
    use std::path::Path;

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    #[test]
    fn published_constants_are_recomputed() {
        let config = Qwen4Config::load(&fixture("qwen4")).unwrap();
        let hasher = NgramHasher::new(&config.ple, config.vocab, 0);
        assert_eq!(
            hasher.multipliers(),
            &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        let layout = hasher.layout();
        assert_eq!(layout.sizes[0], 10_000_019);
        assert_eq!(layout.sizes[15], 10_000_339);
        assert_eq!(layout.offsets[1], 10_000_019);
        assert_eq!(layout.total, 160_003_086);
        assert_eq!(layout.padded_total, 160_003_584);
        assert_eq!(layout.padded_total, 128 * 1_250_028);
        // Every product fits in 63 bits.
        for &m in hasher.multipliers() {
            assert!((config.vocab as u128) * (m as u128) < (1u128 << 63));
        }
    }

    #[test]
    fn segment_token_resets_the_context() {
        let eos = 9;
        let mut context = NgramContext::start(2, eos);
        let mut out = [0u32; 2];
        context.resolve_into(&mut out);
        assert_eq!(out, [eos, eos]);
        context.push(5);
        context.resolve_into(&mut out);
        assert_eq!(out, [5, eos]);
        context.push(6);
        context.resolve_into(&mut out);
        assert_eq!(out, [6, 5]);
        context.push(eos);
        context.resolve_into(&mut out);
        assert_eq!(out, [eos, eos], "the segment token cuts what is before it");
        context.push(7);
        context.resolve_into(&mut out);
        assert_eq!(out, [7, eos]);
        assert_eq!(NgramContext::after(&[1, 2, eos, 7], 2, eos), context);
    }
}
