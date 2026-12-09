//! Cross-request committed prefix-reuse capability per model family and
//! backend (DS1.6).
//!
//! A prefix-reuse flip that passes on one backend lane but not another is
//! enabled only on the lanes with evidence. This table is the record of that
//! evidence: default-on (Auto) serving engages reuse only for `Supported`
//! cells, which normally carry evidence of committed-page parity on the
//! active backend; a cell supported ahead of its evidence says so in its
//! evidence level. An explicit operator enablement bypasses the table — the
//! operator asked for it and owns the risk — while
//! [`PrefixReuseMode::Disabled`] keeps reuse off regardless of evidence.

use serde::{Deserialize, Serialize};

use super::{ModelFamily, ModelVariant};
use crate::BackendKind;

/// How the serving stack decides whether committed prefix reuse engages for
/// a loaded model. The registry default is fail-closed; product surfaces opt
/// into [`PrefixReuseMode::CatalogAuto`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefixReuseMode {
    /// Reuse stays off for every model regardless of evidence.
    #[default]
    Disabled,
    /// The operator explicitly enabled prefix caching; engages for enabled
    /// variants on every backend.
    Explicit,
    /// Engage reuse only where the catalog cell has lane evidence.
    CatalogAuto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixReuseSupportLevel {
    /// Auto mode engages reuse for this family on this backend.
    Supported,
    /// Auto mode keeps reuse off for this cell.
    NotEnabled,
}

impl PrefixReuseSupportLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::NotEnabled => "not_enabled",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixReuseEvidenceLevel {
    /// Committed-prefix attach produced bit-identical outputs across worker
    /// processes on this backend lane (`backend_parity` prefix leg).
    ProcessParity,
    /// The DS1.2 fixture correctness suite (concurrent shared-prefix hits,
    /// counter evidence, eviction, salt isolation) passed on this lane.
    FixtureSuite,
    /// The model contract declares shareable domains, but no lane evidence
    /// exists yet.
    ContractDeclared,
    /// No evidence was collected on this lane.
    NotRun,
    /// The family is excluded by design (hybrid reuse unproven, or the task
    /// gate keeps managed prefix reuse chat-only).
    Excluded,
}

impl PrefixReuseEvidenceLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProcessParity => "process_parity",
            Self::FixtureSuite => "fixture_suite",
            Self::ContractDeclared => "contract_declared",
            Self::NotRun => "not_run",
            Self::Excluded => "excluded",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PrefixReuseSupport {
    pub level: PrefixReuseSupportLevel,
    pub evidence: PrefixReuseEvidenceLevel,
    pub reason: &'static str,
}

impl PrefixReuseSupport {
    pub const fn engages(self) -> bool {
        matches!(self.level, PrefixReuseSupportLevel::Supported)
    }
}

const fn supported(evidence: PrefixReuseEvidenceLevel, reason: &'static str) -> PrefixReuseSupport {
    PrefixReuseSupport {
        level: PrefixReuseSupportLevel::Supported,
        evidence,
        reason,
    }
}

const fn not_enabled(
    evidence: PrefixReuseEvidenceLevel,
    reason: &'static str,
) -> PrefixReuseSupport {
    PrefixReuseSupport {
        level: PrefixReuseSupportLevel::NotEnabled,
        evidence,
        reason,
    }
}

const fn excluded(reason: &'static str) -> PrefixReuseSupport {
    PrefixReuseSupport {
        level: PrefixReuseSupportLevel::NotEnabled,
        evidence: PrefixReuseEvidenceLevel::Excluded,
        reason,
    }
}

impl ModelFamily {
    /// Catalog cell for committed cross-request prefix reuse on `backend`.
    /// One cell per family per backend; never a blanket flip.
    pub fn prefix_reuse_support(self, backend: BackendKind) -> PrefixReuseSupport {
        match self {
            // DS1.5: hybrid qwen3.8 publishes committed pages on attention
            // domains and transactional tensor snapshots on recurrent/conv
            // domains, at each chat turn's declared history boundary. The
            // parity legs ran on the CPU and Metal lanes. CUDA is default-on
            // by operator decision (2026-10-12) before its attach leg has
            // run on a GPU; the GPU pre-flight runs it.
            Self::Qwen38Chat => match backend {
                BackendKind::Cpu => supported(
                    PrefixReuseEvidenceLevel::ProcessParity,
                    "backend_parity qwen38 hybrid prefix leg: bit-identical attached prefill across worker processes",
                ),
                BackendKind::Metal => supported(
                    PrefixReuseEvidenceLevel::ProcessParity,
                    "metal-feature parity leg bit-identical to the CPU lane (DS1.5)",
                ),
                BackendKind::Cuda => supported(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "default-on by operator decision ahead of CUDA evidence: CPU and Metal have process parity, and the GPU pre-flight runs the qwen38 device attach test (cuda_attached_history_matches_the_fresh_run, IZWI_REQUIRE_CUDA_TEST_DEVICE=1); IZWI_QWEN38_PREFIX_REUSE=0 or IZWI_ENABLE_PREFIX_CACHING=0 turns it off",
                ),
            },
            // DS1.2 dense enablement: contracts publish committed pages and
            // the fixture correctness suite (concurrency, counters, eviction,
            // salt isolation) ran on CPU. No dense process-parity leg exists
            // on Metal or CUDA yet.
            Self::Qwen3Chat | Self::Gemma3Chat => match backend {
                BackendKind::Cpu => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "DS1.2 dense fixture correctness suite (shared-prefix hits, eviction, salt isolation)",
                ),
                BackendKind::Metal => not_enabled(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "contract declares committed pages; no Metal lane parity evidence yet",
                ),
                BackendKind::Cuda => not_enabled(
                    PrefixReuseEvidenceLevel::NotRun,
                    "no CUDA lane evidence for dense prefix reuse",
                ),
            },
            // DS10 groundwork: the sparse-MoE family shares the
            // dense qwen3 committed-pages machinery, but per-family evidence
            // is not collected yet — the cell stays fail-closed until the MoE
            // fixture correctness suite runs.
            Self::Qwen3MoeChat => match backend {
                BackendKind::Cpu | BackendKind::Metal => not_enabled(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "contract declares committed pages; MoE fixture correctness suite pending",
                ),
                BackendKind::Cuda => not_enabled(
                    PrefixReuseEvidenceLevel::NotRun,
                    "no CUDA lane evidence for sparse-MoE prefix reuse",
                ),
            },
            Self::Voxtral => not_enabled(
                PrefixReuseEvidenceLevel::ContractDeclared,
                "LM contract declares committed pages; no lane parity evidence yet",
            ),
            // Hybrid Qwen3.5 shares committed pages and DeltaNet/convolution
            // snapshots at the prepared prompt's history boundary, as
            // Qwen3.6-MoE does, so each round of a tool-calling turn and each
            // turn of a conversation attaches at the history before it. A
            // prompt with images shares nothing. No CUDA run yet.
            Self::Qwen35Chat => match backend {
                BackendKind::Cpu | BackendKind::Metal => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "qwen35 fixture attach tests (attached_prefill_matches_the_fresh_run_on_cpu / _on_metal): the attached session starts from the published snapshot bit for bit and generates the fresh run's tokens; the CPU state is bit-identical",
                ),
                BackendKind::Cuda => not_enabled(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "the contract declares committed pages and hybrid snapshots; no CUDA GPU run yet",
                ),
            },
            // Phase 5a: hybrid qwen3.6-MoE shares committed pages and DeltaNet
            // snapshots at the prepared prompt's declared history boundary, so
            // each chat turn attaches at the previous turn's history. The CPU
            // fixture suite is the evidence. CUDA is default-on by operator
            // decision (2026-10-11) before its attach leg has run; the GPU
            // pre-flight runs it. The Metal leg passes but Metal stays opt-in.
            Self::Qwen35MoeChat => match backend {
                BackendKind::Cpu => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "qwen36moe fixture attach test: attached DeltaNet state and tokens bit-identical to a fresh run; managed three-turn chain advances at the declared history boundary",
                ),
                BackendKind::Metal => not_enabled(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "contract declares committed pages and snapshots; no Metal lane parity leg yet",
                ),
                BackendKind::Cuda => supported(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "default-on by operator decision ahead of CUDA evidence; the GPU pre-flight runs the qwen36moe device attach test (cuda_attached_prefill_matches_the_fresh_run); IZWI_ENABLE_PREFIX_CACHING=0 turns it off",
                ),
            },
            // Inkling 2 keeps a ring of convolution inputs beside its keys
            // and values (the loop's messages are per token and need none).
            // Its contract publishes committed pages and a ring snapshot at
            // each page, at the start of the prompt's last message.
            Self::Inkling2Chat => match backend {
                BackendKind::Cpu => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "Inkling 2 attach tests: an attached prefix (shared pages plus the convolution ring's snapshot) prefills and decodes exactly as a fresh run; through the runtime a second turn attaches the first turn's pages and replies as it does without sharing",
                ),
                BackendKind::Metal => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "Inkling 2 attach test on the Metal device with F16 keys and values: an attached prefix prefills and decodes exactly as a fresh run",
                ),
                BackendKind::Cuda => not_enabled(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "the contract declares committed pages and convolution ring snapshots; no CUDA GPU run yet",
                ),
            },
            // Qwen4 keeps QSA keys, values and index keys in one paged
            // domain and DeltaNet, convolution and n-gram rings as tensor
            // state. Its contract publishes committed pages and a state
            // snapshot at each page, at the start of the reply's turn.
            Self::Qwen4Chat => match backend {
                BackendKind::Cpu => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "Qwen4 runtime tests on the synthetic checkpoint: a second turn attaches the first turn's pages and state snapshot and replies exactly as it does without sharing",
                ),
                BackendKind::Metal => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "Qwen4 runtime test on the Metal device trunk with F16 keys and values: a second turn attaches the first turn's pages and device state snapshot and replies exactly as it does without sharing",
                ),
                BackendKind::Cuda => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "Qwen4 runtime test on the CUDA device trunk with BF16 keys and values, run on an H100: a second turn attaches the first turn's pages and device state snapshot and replies exactly as it does without sharing",
                ),
            },
            // Hybrid snapshots: attention publishes committed pages and the
            // ShortConv ring a snapshot at each page, at the conversation's
            // history boundary (before the final `<|im_start|>`).
            Self::Lfm2Chat | Self::Lfm3Chat => match backend {
                BackendKind::Cpu | BackendKind::Metal => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "LFM attach tests: an attached prefix (shared pages plus the forked ShortConv ring) prefills and decodes exactly as a fresh run split at the boundary; the manager publishes ring snapshots on aligned commits and forks them isolated from the publisher",
                ),
                BackendKind::Cuda => not_enabled(
                    PrefixReuseEvidenceLevel::ContractDeclared,
                    "the contract declares committed pages and ShortConv ring snapshots; no CUDA GPU run yet",
                ),
            },
            Self::Lfm25Audio | Self::Lfm3Audio => not_enabled(
                PrefixReuseEvidenceLevel::NotRun,
                "audio-chat reuse evidence not collected",
            ),
            Self::Qwen3Tts
            | Self::KokoroTts
            | Self::VoxtralTts
            | Self::VibeVoiceTts
            | Self::FishS2Tts
            | Self::Audio8Tts
            | Self::ChatterboxTts
            | Self::MingTts
            | Self::Maya1Tts
            | Self::Maya2Tts
            | Self::ParakeetAsr
            | Self::WhisperAsr
            | Self::Qwen3Asr
            | Self::VibeVoiceAsr
            | Self::NemotronAsr
            | Self::GraniteSpeechAsr
            | Self::GraniteSpeech5Asr
            | Self::RumbleAsr
            | Self::CohereTranscribe2Asr
            | Self::SortformerDiarization
            | Self::Qwen3ForcedAligner => excluded(
                "managed prefix reuse is gated to chat task requests",
            ),
            // Two rows rarely share more than the system line before their
            // references, and a shared reference would need its 62.8 MiB
            // DeltaNet snapshot published per prefix: out of v1.
            Self::FishDrama3Tts => excluded(
                "Fish Audio Drama 3's state contract declares every domain's prefix policy Disabled; reference-prefix snapshot reuse is not in v1",
            ),
            // Prompts share about 15 tokens before the audio, and vLLM serves
            // this model without prefix or Mamba caching too.
            Self::NemotronTranscribeAsr => excluded(
                "Nemotron 3.5 Transcribe rows share no useful prefix; its state contract declares every domain private",
            ),
            // SOV-Omni keeps full-attention and sliding-window layers in two
            // paged domains. Its contract publishes both domains' committed
            // pages; a sequence attaches every page of the full domain and,
            // of the sliding one, the window before the shared cursor. A
            // request with audio shares nothing.
            Self::SovOmniChat => match backend {
                BackendKind::Cuda => supported(
                    PrefixReuseEvidenceLevel::FixtureSuite,
                    "both domains publish committed pages; on an H100 a conversation's second turn (up to 23,101 tokens, and spoken turns with their audio) and eight users sharing a system prompt attached and replied exactly as without sharing; through the runtime on the synthetic checkpoint a second turn, a spoken turn and a branching prompt attach likewise",
                ),
                BackendKind::Cpu | BackendKind::Metal => {
                    excluded("SOV-Omni-1-Mini serves on CUDA only")
                }
            },
            // Prompts share about 20 tokens before the audio.
            Self::SovTranscribeAsr => excluded(
                "SOV-Transcribe-1 rows share no useful prefix; its state contract declares its domain private",
            ),
            Self::Tokenizer => excluded("tokenizer artifacts carry no inference state"),
        }
    }
}

impl ModelVariant {
    /// Catalog cell for committed cross-request prefix reuse on `backend`.
    /// Disabled variants fail closed regardless of family evidence.
    pub fn prefix_reuse_support(&self, backend: BackendKind) -> PrefixReuseSupport {
        if !self.is_enabled() {
            return excluded("variant is disabled in the application catalog");
        }
        self.family().prefix_reuse_support(backend)
    }
}

/// Resolve whether committed prefix reuse engages for `variant` on `backend`
/// under `mode`. Explicit operator enablement bypasses the evidence table.
pub fn prefix_reuse_engages(
    variant: ModelVariant,
    backend: BackendKind,
    mode: PrefixReuseMode,
) -> bool {
    match mode {
        PrefixReuseMode::Disabled => false,
        PrefixReuseMode::Explicit => variant.is_enabled(),
        PrefixReuseMode::CatalogAuto => variant.prefix_reuse_support(backend).engages(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_BACKENDS: [BackendKind; 3] =
        [BackendKind::Cpu, BackendKind::Metal, BackendKind::Cuda];

    #[test]
    fn prefix_reuse_inventory_covers_every_variant_and_backend() {
        for variant in ModelVariant::all() {
            for backend in ALL_BACKENDS {
                let cell = variant.prefix_reuse_support(backend);
                assert!(
                    !cell.reason.is_empty(),
                    "{variant:?} x {backend:?} has an empty reason"
                );
                if !variant.is_enabled() {
                    assert_eq!(
                        cell.evidence,
                        PrefixReuseEvidenceLevel::Excluded,
                        "disabled variant {variant:?} must fail closed"
                    );
                    assert!(!cell.engages());
                }
            }
        }
    }

    #[test]
    fn qwen38_hybrid_prefix_reuse_engages_on_every_lane() {
        let variant = ModelVariant::Qwen3827BFp8;
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            let cell = variant.prefix_reuse_support(backend);
            assert!(cell.engages(), "{backend:?}");
            assert_eq!(cell.evidence, PrefixReuseEvidenceLevel::ProcessParity);
        }
        // CUDA is default-on ahead of its evidence, says so, and names the
        // device test and the switches.
        let cuda = variant.prefix_reuse_support(BackendKind::Cuda);
        assert!(cuda.engages());
        assert_eq!(cuda.evidence, PrefixReuseEvidenceLevel::ContractDeclared);
        assert!(cuda
            .reason
            .contains("cuda_attached_history_matches_the_fresh_run"));
        assert!(cuda.reason.contains("IZWI_QWEN38_PREFIX_REUSE=0"));
        assert!(prefix_reuse_engages(
            variant,
            BackendKind::Cuda,
            PrefixReuseMode::CatalogAuto
        ));
        assert!(!prefix_reuse_engages(
            variant,
            BackendKind::Cuda,
            PrefixReuseMode::Disabled
        ));
    }

    // Note: the dense fixture-suite cell (Qwen3Chat | Gemma3Chat) currently has
    // no enabled variant after the dense Qwen3 GGUF and Gemma-3-1b-it removals,
    // so it is inert; the inventory test above covers its fail-closed behavior.

    #[test]
    fn qwen36moe_hybrid_prefix_reuse_engages_on_cpu_and_cuda() {
        let variant = ModelVariant::Qwen36Moe35BA3BFp8;
        assert!(variant.prefix_reuse_support(BackendKind::Cpu).engages());
        assert!(!variant.prefix_reuse_support(BackendKind::Metal).engages());
        // CUDA is default-on ahead of its evidence, and says so.
        let cuda = variant.prefix_reuse_support(BackendKind::Cuda);
        assert!(cuda.engages());
        assert_eq!(cuda.evidence, PrefixReuseEvidenceLevel::ContractDeclared);
        assert!(prefix_reuse_engages(
            variant,
            BackendKind::Cuda,
            PrefixReuseMode::CatalogAuto
        ));
        assert!(!prefix_reuse_engages(
            variant,
            BackendKind::Cuda,
            PrefixReuseMode::Disabled
        ));
    }

    #[test]
    fn hybrid_unproven_families_stay_excluded() {
        for backend in ALL_BACKENDS {
            let cell = ModelVariant::FishAudioDrama3.prefix_reuse_support(backend);
            assert!(!cell.engages(), "Drama 3 must stay off on {backend:?}");
            assert_eq!(cell.evidence, PrefixReuseEvidenceLevel::Excluded);
        }
    }

    #[test]
    fn qwen35_shares_prefixes_where_its_attach_test_ran() {
        let variant = ModelVariant::Qwen354BGguf;
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            let cell = variant.prefix_reuse_support(backend);
            assert!(cell.engages(), "{backend:?}");
            assert_eq!(cell.evidence, PrefixReuseEvidenceLevel::FixtureSuite);
        }
        assert!(!variant.prefix_reuse_support(BackendKind::Cuda).engages());
    }

    #[test]
    fn explicit_mode_bypasses_the_catalog_and_disabled_mode_blocks() {
        // Qwen3.6 on Metal is a not-enabled cell.
        let opt_in = ModelVariant::Qwen36Moe35BA3BFp8;
        assert!(prefix_reuse_engages(
            opt_in,
            BackendKind::Metal,
            PrefixReuseMode::Explicit
        ));
        assert!(!prefix_reuse_engages(
            opt_in,
            BackendKind::Metal,
            PrefixReuseMode::CatalogAuto
        ));
        let variant = ModelVariant::Qwen3827BFp8;
        assert!(prefix_reuse_engages(
            variant,
            BackendKind::Cpu,
            PrefixReuseMode::CatalogAuto
        ));
        assert!(!prefix_reuse_engages(
            variant,
            BackendKind::Cpu,
            PrefixReuseMode::Disabled
        ));
    }

    /// SOV-Omni serves on CUDA only and shares prefixes there, where its
    /// attach ran on an H100.
    #[test]
    fn sov_omni_shares_prefixes_on_cuda() {
        let variant = ModelVariant::SovOmni1Mini;
        assert!(variant.prefix_reuse_support(BackendKind::Cuda).engages());
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            let cell = variant.prefix_reuse_support(backend);
            assert!(!cell.engages(), "{backend:?}");
            assert_eq!(cell.evidence, PrefixReuseEvidenceLevel::Excluded);
        }
    }

    /// Inkling 2 shares prefixes where its attach test ran (CPU, Metal) and
    /// declares the contract on CUDA without engaging it.
    #[test]
    fn inkling2_shares_prefixes_on_cpu_and_metal_only() {
        let variant = ModelVariant::Inkling2Mini;
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            assert!(variant.prefix_reuse_support(backend).engages(), "{backend:?}");
        }
        let cuda = variant.prefix_reuse_support(BackendKind::Cuda);
        assert!(!cuda.engages());
        assert_eq!(cuda.evidence, PrefixReuseEvidenceLevel::ContractDeclared);
    }

    /// Qwen4 shares prefixes on every backend its runtime attach test ran
    /// on: the host trunk on the CPU, the device trunk on Metal and CUDA.
    #[test]
    fn qwen4_shares_prefixes_on_every_lane() {
        let variant = ModelVariant::Qwen4Moe35BA3BFp8;
        for backend in [BackendKind::Cpu, BackendKind::Metal, BackendKind::Cuda] {
            let support = variant.prefix_reuse_support(backend);
            assert!(support.engages(), "{backend:?}");
            assert_eq!(support.evidence, PrefixReuseEvidenceLevel::FixtureSuite);
        }
    }

    /// LFM chat shares prefixes where its attach is proven (CPU, Metal) and
    /// declares the contract on CUDA without engaging it.
    #[test]
    fn lfm_chat_shares_prefixes_on_cpu_and_metal_only() {
        for variant in [
            ModelVariant::Lfm2512BInstructGguf,
            ModelVariant::Lfm2512BThinkingGguf,
            ModelVariant::Lfm317BGguf,
            ModelVariant::Lfm317BQ8Gguf,
        ] {
            for backend in [BackendKind::Cpu, BackendKind::Metal] {
                assert!(variant.prefix_reuse_support(backend).engages(), "{variant:?}");
            }
            let cuda = variant.prefix_reuse_support(BackendKind::Cuda);
            assert!(!cuda.engages(), "{variant:?}");
            assert_eq!(cuda.evidence, PrefixReuseEvidenceLevel::ContractDeclared);
        }
    }
}
