//! Certified tensor batch widths for continuous chat decode, per model family
//! and backend (EXE-F7).
//!
//! A family's batched decode runs every row through one forward, so the
//! width it may be served at is a property of its kernels on each backend. A
//! width is certified on CPU or Metal when (a) greedy decode at that width
//! picks the width-1 tokens, teacher-forced, within the tolerance the changed
//! op shapes allow, and (b) aggregate decode throughput rises with the width
//! in an interleaved in-process A/B. The evidence is in the ignored
//! real-checkpoint tests named in the table and in
//! `docs/dev/PRODUCTION_SERVING_SUPPORT_MATRIX.md` ("Certified decode batch
//! widths"). Families without that evidence, and every capability other than
//! chat, keep the portable width of two they have always been served at,
//! except Fish Audio Drama 3, whose rows start at one on CPU and Metal.
//!
//! On CUDA the engine and every capability but chat and ASR decode run the
//! automatic eight. Chat's automatic width there is the CUDA ceiling,
//! clamped per family: Qwen3.5, Qwen3.6, Qwen3.8, LFM2 and LFM3 batch every
//! row's recurrent and conv state in one launch per layer (one launch per row
//! before), and Qwen3.6 and Qwen3.8 run their block-FP8 projections on
//! tensor-core kernels whose cost barely grows with the rows, so their steps
//! stay cheap past eight rows and they take the ceiling; every other family
//! keeps eight. ASR decode takes the same ceiling for the families whose
//! continuous decode steps every row in one launch per op (Qwen3-ASR and
//! VibeVoice-ASR through the Qwen3 core, Parakeet's TDT and Nemotron ASR's
//! RNNT joints, Whisper's decoder with one cross-attention call per layer,
//! Voxtral's offline rows and Granite Speech 4.1's, Granite Speech 5.0's
//! and Rumble's retained rows);
//! their encoders, preparation and prefill stay at the engine rows, and each
//! load fits the width to its memory. The decode of Rumble, Cohere
//! Transcribe 2 and Whisper goes past that ceiling, to
//! [`CUDA_ASR_MAX_WIDTH`]: their rows are small, their decode graphs are
//! captured up to that width, and their encoders batch on CUDA too.

use super::ModelFamily;
use crate::backends::BackendKind;

/// The width every family has been served at on CPU and Metal.
pub(crate) const PORTABLE_BASELINE_WIDTH: usize = 2;

/// Ming 3.0 TTS's decode width on Metal (see [`tts_decode_width`]).
pub(crate) const MING_TTS_METAL_WIDTH: usize = 8;

/// The CUDA ceiling: a policy constant, not a kernel or metadata limit and
/// not a measured width.
pub(crate) const CUDA_MAX_WIDTH: usize = 32;

/// The ASR decode ceiling on CUDA: the ASR engine width when no width is
/// fixed. Only Rumble, Cohere Transcribe 2 and Whisper are certified past
/// [`CUDA_MAX_WIDTH`]; every other ASR family clamps to its own certified
/// width.
pub(crate) const CUDA_ASR_MAX_WIDTH: usize = 64;

/// The automatic CUDA width of the engine rows, and of chat families not
/// certified for wider CUDA batches.
pub(crate) const CUDA_DEFAULT_WIDTH: usize = 8;

/// The widest decode batch `family` is certified for on `backend`. The
/// engine clamps the automatic and `max_num_seqs` widths to it; an
/// operator's explicit `IZWI_MAX_BATCH_SIZE` may exceed it, with a warning.
///
/// | Family | CPU | Metal | CUDA | Evidence (ignored real-checkpoint tests) |
/// |---|---|---|---|---|
/// | LFM2 / LFM2.5 / LFM3 | 8 | 8 | 32 | `lfm25_decode_matches_across_batch_widths_on_*`, `lfm25_batch_width_scaling_*` |
/// | Qwen3.5 | 2 | 8 | 32 | `qwen35_decode_width_parity_and_throughput_*` |
/// | Qwen3.6, Qwen3.8 | 2 | 2 | 32 | H100 greedy parity and serving matrix (support matrix) |
/// | Inkling 2 | 2 | 2 | 32 | H100 (real weights): rows batch through the whole-step CUDA graphs, each width's first step checked against the standard batched decode; the expert and row kernels sum a row in a fixed order whatever rows share a call. Throughput grew 5.2x from 1 to 8 streams before the width was raised |
/// | Qwen3, Qwen3-MoE, Gemma3 | 2 | 2 | 8 | No checkpoint measured |
/// | Fish Audio Drama 3 (TTS) | 1 | 1 | 8 | Defaults until its row-invariance and throughput evidence |
/// | Qwen3-ASR, VibeVoice-ASR, Parakeet, Nemotron ASR (decode only) | 2 | 2 | 32 | Unmeasured past 8. H100 (`e8f189691`): Qwen3-ASR and VibeVoice-ASR scaled 2.4–2.9x from 1 to 8 streams, then stayed flat at the width (Qwen3-ASR ~82 audio-s/s); each decode step runs all rows per launch |
/// | Whisper (decode only) | 2 | 2 | 64 | L40S (Large v3 Turbo): a 49 minute file at 24, 32 and 48 rows in 4.6, 4.4 and 4.3 s; 3 to 35 s clips 64 at a time 572 audio-s/s at 32 rows and 633 at 64, and level at 32 at a time. Its ~316 MB decoder was launch-bound at one row per step; rows now share each launch, one flash-attention call per layer for cross attention, and a row decodes the same alone as beside others (CPU tiny-model parity test) |
/// | Cohere Transcribe 2 (decode only) | 1 | 2 | 64 | L40S (2.0): a 49 minute file at 24 and 48 rows in 4.8 and 3.9 s; 3 to 35 s clips 64 at a time 688 audio-s/s at 32 rows and 762 at 64, and level at 32 at a time. On the CPU its encoder is nearly all of the arithmetic and already uses every core, so two rows a pass were slower than one after another (M1 Pro, 2.0 Nano: a 624 s file in 55 s at two rows, 44 s at one; 12 clips four at a time in 21.6 s against 17.0 s); on Metal two rows served 56 clips in 25 s against 34 s. Its decoder (8 layers, Nano 4) was launch-bound at one row per step inside one invocation per request; retained rows now step together (one paged append and attention per layer for self attention, one static-attention call per layer over each row's own encoder frames), and on the synthetic checkpoint a row's solo-encoded window decodes the atomic route's tokens and word times alone and beside others (`retained_rows_match_the_atomic_route`) |
/// | Granite Speech 4.1 (decode only) | 2 | 2 | 32 | Unmeasured past one row. Each request held the device for its whole decode; retained rows now step together (one token upload, one RoPE gather, one paged append and attention per layer, one argmax readback for every row), and the real 2B Plus checkpoint emits the atomic route's tokens through spans, scalar steps and a two-row batch on CPU and Metal (`granite_speech_retained_decode_matches_atomic_on_*`) |
/// | Granite Speech 5.0 (decode only) | 2 | 2 | 32 | Unmeasured past one row. Each request held the device for its whole decode on a 16k-token KV lease; retained rows now step together (one token upload, one RoPE gather, one paged append and attention per layer, one argmax readback for every row), a row decodes bit-identically alone and beside others on the CPU, and the real GGUF checkpoint emits the atomic route's tokens through spans, scalar steps and a three-row batch on Metal (`granite_speech5_retained_decode_matches_atomic_on_metal`) |
/// | SOV-Transcribe-1 (CUDA only) | — | — | 32 | Unmeasured. Decode reads about 4.8 GB of dense weights per step plus the routed experts; the fused expert kernels read each used expert once for every row of a step and sum each row in a fixed order, so wider steps share the reads and a row decodes the same alone as beside others (CPU synthetic test, every expert path). A 30 s row holds about 190 MiB of KV, so 32 rows fit in the 32,768-token pool |
/// | Rumble (decode only) | 2 | 2 | 64 | Unmeasured past 32 rows on CUDA (H100 at 32: about 507 audio-s/s on 5-15 s clips, decode 28% of the device time). Retained rows step together through the Qwen3 core's batched decode (the step Qwen3-ASR's rows take), a row decodes the same alone and beside others on the CPU, and the published checkpoint emits the atomic route's tokens through spans, scalar steps and a four-row batch on CPU and Metal (`the_retained_route_matches_the_atomic_route_on_*`) |
/// | Voxtral (offline decode only) | 2 | 2 | 32 | Unmeasured past one row. H100: an offline request held the device for its whole decode (about 6.3 ms a frame), 9.6 audio-s/s flat from 1 to 32 streams; offline rows now step together (one token upload, LM forward and argmax readback for every row), and a row emits the same alone as beside others (CPU tiny-model test) |
///
/// Qwen3.5 on the CPU gained nothing past two rows in a repeated run, so it
/// stays at two. Metal's LFM2 small-batch mat-vec serves 2..=8 rows, which
/// bounds that family at eight. Drama 3 reads about 6 GB of weights per
/// frame and holds ~37 GiB resident, so it serves one row on CPU and Metal;
/// Metal's second row is an opt-in its load takes from
/// `IZWI_FISH_DRAMA3_NATIVE_BATCHING`, and CUDA keeps the automatic eight.
pub(crate) const fn certified_decode_width(family: ModelFamily, backend: BackendKind) -> usize {
    match (backend, family) {
        (
            BackendKind::Cuda,
            ModelFamily::RumbleAsr | ModelFamily::CohereTranscribe2Asr | ModelFamily::WhisperAsr,
        ) => CUDA_ASR_MAX_WIDTH,
        (
            BackendKind::Cuda,
            ModelFamily::Qwen35Chat
            | ModelFamily::Qwen35MoeChat
            | ModelFamily::Qwen38Chat
            | ModelFamily::Lfm2Chat
            | ModelFamily::Lfm3Chat
            | ModelFamily::Inkling2Chat
            | ModelFamily::SovOmniChat
            | ModelFamily::Qwen4Chat
            | ModelFamily::Qwen3Asr
            | ModelFamily::VibeVoiceAsr
            | ModelFamily::ParakeetAsr
            | ModelFamily::NemotronAsr
            | ModelFamily::Voxtral
            | ModelFamily::GraniteSpeechAsr
            | ModelFamily::GraniteSpeech5Asr
            | ModelFamily::SovTranscribeAsr,
        ) => CUDA_MAX_WIDTH,
        (BackendKind::Cuda, _) => CUDA_DEFAULT_WIDTH,
        (
            BackendKind::Cpu | BackendKind::Metal,
            ModelFamily::Lfm2Chat | ModelFamily::Lfm3Chat | ModelFamily::Qwen4Chat,
        )
        | (BackendKind::Metal, ModelFamily::Qwen35Chat) => 8,
        (BackendKind::Cpu | BackendKind::Metal, ModelFamily::FishDrama3Tts) => 1,
        (BackendKind::Cpu, ModelFamily::CohereTranscribe2Asr) => 1,
        _ => PORTABLE_BASELINE_WIDTH,
    }
}

/// The widest certified width of any family on `backend`: the engine-wide
/// tensor width ceiling, and the automatic width on CPU and Metal (each
/// loaded model then clamps to its own family's width). The ASR decode
/// widths past it on CUDA come from the ASR engine width ([`asr_engine_width`]),
/// not the engine rows.
pub(crate) const fn max_certified_decode_width(backend: BackendKind) -> usize {
    match backend {
        BackendKind::Cuda => CUDA_MAX_WIDTH,
        BackendKind::Metal | BackendKind::Cpu => 8,
    }
}

/// The widest tensor batch an operator may ask for explicitly
/// (`IZWI_MAX_BATCH_SIZE`) on any backend. An explicit width above a family's
/// certified width runs uncertified, with a startup warning, instead of being
/// clamped silently.
pub(crate) const EXPLICIT_WIDTH_CEILING: usize = CUDA_MAX_WIDTH;

/// The engine width chat models clamp to their family's certified width:
/// on CUDA with no width fixed (`IZWI_MAX_BATCH_SIZE` or `max_num_seqs`) the
/// CUDA ceiling, otherwise the engine's tensor width.
pub(crate) const fn chat_engine_width(
    backend: BackendKind,
    tensor_width: usize,
    automatic: bool,
) -> usize {
    match backend {
        BackendKind::Cuda if automatic => CUDA_MAX_WIDTH,
        _ => tensor_width,
    }
}

/// The engine width ASR decode clamps to its family's certified width: on
/// CUDA with no width fixed (`IZWI_MAX_BATCH_SIZE` or `max_num_seqs`) the
/// ASR ceiling [`CUDA_ASR_MAX_WIDTH`], otherwise the non-chat rows.
pub(crate) const fn asr_engine_width(
    backend: BackendKind,
    non_chat_width: usize,
    automatic: bool,
) -> usize {
    match backend {
        BackendKind::Cuda if automatic => CUDA_ASR_MAX_WIDTH,
        _ => non_chat_width,
    }
}

/// The engine width TTS decode clamps to its family's certified width
/// ([`tts_decode_width`]): the CUDA ceiling on CUDA with no width fixed and
/// the non-chat rows on the CPU (as ASR's were before Rumble's wider
/// ceiling); on Metal the engine's tensor width, so a family certified past
/// the non-chat rows there (Ming 3.0 TTS) can use it, while every other
/// family clamps back to the non-chat rows.
pub(crate) const fn tts_engine_width(
    backend: BackendKind,
    non_chat_width: usize,
    tensor_width: usize,
    automatic: bool,
) -> usize {
    match backend {
        BackendKind::Metal if tensor_width > non_chat_width => tensor_width,
        BackendKind::Cuda if automatic => CUDA_MAX_WIDTH,
        _ => non_chat_width,
    }
}

/// The continuous decode width an ASR model of `family` loads with before
/// its memory fit: the ASR engine width clamped to the family's certified
/// width, never below the rows its encoder and prefill run at
/// ([`asr_encoder_width`]: the non-chat rows, so an explicit or
/// `max_num_seqs` width applies as it always has).
pub(crate) const fn asr_decode_width(
    family: ModelFamily,
    backend: BackendKind,
    non_chat_width: usize,
    asr_engine_width: usize,
) -> usize {
    let certified = certified_decode_width(family, backend);
    let floor = asr_encoder_width(family, backend, non_chat_width);
    let widened = if asr_engine_width < certified {
        asr_engine_width
    } else {
        certified
    };
    if widened > floor {
        widened
    } else {
        floor
    }
}

/// The width an ASR model of `family` runs its encoder preparation at: the
/// non-chat rows, or the family's certified width where that is below the
/// portable width (Cohere Transcribe 2 on the CPU serves one row).
pub(crate) const fn asr_encoder_width(
    family: ModelFamily,
    backend: BackendKind,
    non_chat_width: usize,
) -> usize {
    let certified = certified_decode_width(family, backend);
    if certified < PORTABLE_BASELINE_WIDTH && certified < non_chat_width {
        certified
    } else {
        non_chat_width
    }
}

/// The most rows one encoder pass of an ASR model of `family` carries, given
/// its encoder width ([`asr_encoder_width`]). A pass is sized by its working
/// memory, which is priced for `encoder_width` rows of the longest window;
/// Cohere Transcribe 2 on CUDA fits more rows of shorter clips into the same
/// memory, up to four times the width and the CUDA ceiling, and its pass's
/// fixed cost (about 20 ms on an L40S, from some 2,000 small launches) is
/// then shared by all of them: a 3 s clip cost 23 ms alone, 4.9 ms in a
/// pass of 8 and 3.3 ms in a pass of 32. Every other family and backend
/// keeps its encoder width.
pub(crate) const fn asr_encoder_pass_rows(
    family: ModelFamily,
    backend: BackendKind,
    encoder_width: usize,
) -> usize {
    match (backend, family) {
        // A load that serves one row keeps its unbatched encoder.
        (BackendKind::Cuda, ModelFamily::CohereTranscribe2Asr) if encoder_width > 1 => {
            let widened = encoder_width.saturating_mul(4);
            let capped = if widened > CUDA_MAX_WIDTH {
                CUDA_MAX_WIDTH
            } else {
                widened
            };
            if capped > encoder_width {
                capped
            } else {
                encoder_width
            }
        }
        _ => encoder_width,
    }
}

/// The continuous decode width a TTS model of `family` loads with: the TTS
/// engine width (the CUDA ceiling when no width is fixed) for the families
/// whose decode steps every row in one launch per op on CUDA, padded to one
/// row-invariant shape so a request sounds the same at any width (Qwen3-TTS's
/// talker and code predictor, Maya1's and Maya 2's backbones and Maya 2's
/// depth groups, Chatterbox's T3, Voxtral TTS's LM feedback and acoustic
/// flow); the non-chat rows for every other family and backend. Never below
/// the non-chat rows.
///
/// H100 (`e8f189691`): every Qwen3-TTS variant stayed at ~5 audio-s/s from 8
/// to 64 streams, the width of eight; Maya 2 at ~5.2 from 16 streams.
///
/// Ming 3.0 TTS takes [`MING_TTS_METAL_WIDTH`] on Metal: its flow head and
/// aggregator run every row of a step in one call, and a request gets the
/// bits it gets alone at every count from two to eight
/// (`requests_together_match_each_alone_on_the_checkpoint`, and byte parity
/// at c2 to c8 through the server). On an M1 Pro the flow head costs 27 ms a
/// latent alone and 12 ms a request at eight. Through the server, two rows
/// stopped at 1.7 audio-s/s from two streams up; eight reach 3.05 at four
/// streams and 3.2 at eight (1.9 at one).
pub(crate) const fn tts_decode_width(
    family: ModelFamily,
    backend: BackendKind,
    non_chat_width: usize,
    tts_engine_width: usize,
) -> usize {
    let certified = match (backend, family) {
        (
            BackendKind::Cuda,
            ModelFamily::Qwen3Tts
            | ModelFamily::MingTts
            | ModelFamily::Maya1Tts
            | ModelFamily::Maya2Tts
            | ModelFamily::ChatterboxTts
            | ModelFamily::VoxtralTts,
        ) => CUDA_MAX_WIDTH,
        (BackendKind::Metal, ModelFamily::MingTts) => MING_TTS_METAL_WIDTH,
        _ => non_chat_width,
    };
    let widened = if tts_engine_width < certified {
        tts_engine_width
    } else {
        certified
    };
    if widened > non_chat_width {
        widened
    } else {
        non_chat_width
    }
}

/// Widths a load fits an ASR decode wider than the engine rows to, widest
/// first.
const ASR_FIT_WIDTHS: [usize; 4] = [CUDA_ASR_MAX_WIDTH, CUDA_MAX_WIDTH, 16, CUDA_DEFAULT_WIDTH];

/// The widest of 64, 32, 16 and 8 rows, at most `ceiling` and above `floor`,
/// whose rows of `per_row_bytes` take at most half of `headroom_bytes` (the
/// planning headroom left after the model's resident weights); `floor`, the
/// rows the model ran at before, when none does. The other half stays free
/// for the encoder, prefill and request workspace and for other models.
pub(crate) fn fit_asr_decode_width(
    ceiling: usize,
    floor: usize,
    per_row_bytes: u64,
    headroom_bytes: u64,
) -> usize {
    let budget = headroom_bytes / 2;
    ASR_FIT_WIDTHS
        .into_iter()
        .filter(|width| *width <= ceiling && *width > floor)
        .find(|width| {
            (*width as u64)
                .checked_mul(per_row_bytes)
                .is_some_and(|bytes| bytes <= budget)
        })
        .unwrap_or(floor)
}

/// The rows every capability but chat runs at: the certified engine rows,
/// or an operator's explicit width as asked.
pub(crate) const fn non_chat_row_width(
    backend: BackendKind,
    tensor_width: usize,
    explicit: bool,
) -> usize {
    if explicit {
        tensor_width
    } else {
        engine_row_width(backend, tensor_width)
    }
}

/// The width a model without its own row fit can run at: every capability
/// but chat sizes its state on the engine-wide rows, so on CPU and Metal
/// those rows stay at the portable width (chat sizes its own from its decode
/// width).
pub(crate) const fn engine_row_width(backend: BackendKind, tensor_width: usize) -> usize {
    match backend {
        BackendKind::Cuda => tensor_width,
        BackendKind::Metal | BackendKind::Cpu => {
            if tensor_width < PORTABLE_BASELINE_WIDTH {
                tensor_width
            } else {
                PORTABLE_BASELINE_WIDTH
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BACKENDS: [BackendKind; 3] = [BackendKind::Cpu, BackendKind::Metal, BackendKind::Cuda];

    /// Only Cohere Transcribe 2 on CUDA widens its encoder pass, and only a
    /// load that batches at all.
    #[test]
    fn only_cohere_transcribe2_on_cuda_widens_its_encoder_pass() {
        let cohere = ModelFamily::CohereTranscribe2Asr;
        assert_eq!(asr_encoder_pass_rows(cohere, BackendKind::Cuda, 8), 32);
        assert_eq!(asr_encoder_pass_rows(cohere, BackendKind::Cuda, 4), 16);
        assert_eq!(asr_encoder_pass_rows(cohere, BackendKind::Cuda, 1), 1);
        assert_eq!(
            asr_encoder_pass_rows(cohere, BackendKind::Cuda, CUDA_MAX_WIDTH * 2),
            CUDA_MAX_WIDTH * 2
        );
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            assert_eq!(asr_encoder_pass_rows(cohere, backend, 8), 8);
        }
        for backend in BACKENDS {
            assert_eq!(
                asr_encoder_pass_rows(ModelFamily::WhisperAsr, backend, 8),
                8
            );
        }
    }

    /// The ASR families whose CUDA decode goes past the engine ceiling.
    const PAST_THE_CEILING: [ModelFamily; 3] = [
        ModelFamily::RumbleAsr,
        ModelFamily::CohereTranscribe2Asr,
        ModelFamily::WhisperAsr,
    ];

    /// The engine ceiling is the widest certified family, but for the ASR
    /// decodes on CUDA that only the ASR engine width reaches.
    #[test]
    fn the_engine_ceiling_is_the_widest_certified_family() {
        for backend in BACKENDS {
            let widest = crate::model::ModelVariant::all()
                .iter()
                .filter(|variant| {
                    backend != BackendKind::Cuda || !PAST_THE_CEILING.contains(&variant.family())
                })
                .map(|variant| certified_decode_width(variant.family(), backend))
                .max()
                .unwrap();
            assert_eq!(max_certified_decode_width(backend), widest, "{backend:?}");
        }
        for family in PAST_THE_CEILING {
            assert_eq!(
                certified_decode_width(family, BackendKind::Cuda),
                CUDA_ASR_MAX_WIDTH
            );
        }
        assert_eq!(
            asr_engine_width(BackendKind::Cuda, 8, true),
            CUDA_ASR_MAX_WIDTH
        );
    }

    #[test]
    fn the_tts_engine_width_is_the_tensor_width_on_metal_only() {
        assert_eq!(tts_engine_width(BackendKind::Metal, 2, 8, true), 8);
        assert_eq!(tts_engine_width(BackendKind::Metal, 2, 1, true), 2);
        assert_eq!(tts_engine_width(BackendKind::Cpu, 2, 8, true), 2);
        assert_eq!(
            tts_engine_width(BackendKind::Cuda, 8, 8, true),
            CUDA_MAX_WIDTH
        );
        assert_eq!(tts_engine_width(BackendKind::Cuda, 8, 8, false), 8);
    }

    #[test]
    fn ming_tts_widens_on_metal_only() {
        let width = |backend, engine| tts_decode_width(ModelFamily::MingTts, backend, 2, engine);
        assert_eq!(width(BackendKind::Metal, 8), MING_TTS_METAL_WIDTH);
        // An engine narrower than the certified width bounds it.
        assert_eq!(width(BackendKind::Metal, 4), 4);
        assert_eq!(width(BackendKind::Metal, 1), 2);
        assert_eq!(width(BackendKind::Cpu, 8), 2);
        assert_eq!(width(BackendKind::Cuda, 32), CUDA_MAX_WIDTH);
        // Other TTS families keep the non-chat rows on Metal.
        assert_eq!(
            tts_decode_width(ModelFamily::Maya2Tts, BackendKind::Metal, 2, 8),
            2
        );
    }

    #[test]
    fn portable_widths_are_certified_per_family() {
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            assert_eq!(certified_decode_width(ModelFamily::Lfm2Chat, backend), 8);
            for family in [
                ModelFamily::Qwen3Chat,
                ModelFamily::Gemma3Chat,
                ModelFamily::Qwen35MoeChat,
                ModelFamily::Qwen38Chat,
                ModelFamily::Lfm25Audio,
            ] {
                assert_eq!(
                    certified_decode_width(family, backend),
                    PORTABLE_BASELINE_WIDTH,
                    "{family:?} {backend:?}"
                );
            }
        }
        assert_eq!(
            certified_decode_width(ModelFamily::Qwen35Chat, BackendKind::Metal),
            8
        );
        assert_eq!(
            certified_decode_width(ModelFamily::Qwen35Chat, BackendKind::Cpu),
            PORTABLE_BASELINE_WIDTH
        );
        // On CUDA the families with batched state kernels take the ceiling;
        // every other family keeps the engine's eight.
        for family in [
            ModelFamily::Qwen35Chat,
            ModelFamily::Qwen35MoeChat,
            ModelFamily::Qwen38Chat,
            ModelFamily::Lfm2Chat,
            ModelFamily::Lfm3Chat,
        ] {
            assert_eq!(
                certified_decode_width(family, BackendKind::Cuda),
                CUDA_MAX_WIDTH,
                "{family:?}"
            );
        }
        assert_eq!(
            certified_decode_width(ModelFamily::Gemma3Chat, BackendKind::Cuda),
            CUDA_DEFAULT_WIDTH
        );
    }

    #[test]
    fn cuda_chat_takes_the_ceiling_only_when_no_width_is_fixed() {
        assert_eq!(
            chat_engine_width(BackendKind::Cuda, 8, true),
            CUDA_MAX_WIDTH
        );
        assert_eq!(chat_engine_width(BackendKind::Cuda, 16, false), 16);
        assert_eq!(chat_engine_width(BackendKind::Metal, 8, true), 8);
        assert_eq!(chat_engine_width(BackendKind::Cpu, 8, true), 8);
    }

    /// The eleven ASR families whose decode steps every row per launch take
    /// the CUDA ceiling (three of them the ASR ceiling past it); every other
    /// speech family keeps the engine rows, and none changes on CPU or Metal
    /// but Cohere Transcribe 2 on the CPU.
    #[test]
    fn batched_asr_decode_families_take_the_cuda_ceiling() {
        const WIDE: [ModelFamily; 11] = [
            ModelFamily::Qwen3Asr,
            ModelFamily::VibeVoiceAsr,
            ModelFamily::ParakeetAsr,
            ModelFamily::NemotronAsr,
            ModelFamily::WhisperAsr,
            ModelFamily::CohereTranscribe2Asr,
            ModelFamily::Voxtral,
            ModelFamily::GraniteSpeechAsr,
            ModelFamily::GraniteSpeech5Asr,
            ModelFamily::SovTranscribeAsr,
            ModelFamily::RumbleAsr,
        ];
        for family in WIDE {
            assert_eq!(
                certified_decode_width(family, BackendKind::Cuda),
                if PAST_THE_CEILING.contains(&family) {
                    CUDA_ASR_MAX_WIDTH
                } else {
                    CUDA_MAX_WIDTH
                },
                "{family:?}"
            );
            for backend in [BackendKind::Cpu, BackendKind::Metal] {
                // Cohere Transcribe 2's encoder fills the CPU alone.
                let portable =
                    if (family, backend) == (ModelFamily::CohereTranscribe2Asr, BackendKind::Cpu) {
                        1
                    } else {
                        PORTABLE_BASELINE_WIDTH
                    };
                assert_eq!(
                    certified_decode_width(family, backend),
                    portable,
                    "{family:?} {backend:?}"
                );
            }
        }
        for family in [
            ModelFamily::NemotronTranscribeAsr,
            ModelFamily::Lfm25Audio,
            ModelFamily::Lfm3Audio,
            ModelFamily::Qwen3Tts,
        ] {
            assert_eq!(
                certified_decode_width(family, BackendKind::Cuda),
                CUDA_DEFAULT_WIDTH,
                "{family:?}"
            );
        }
    }

    #[test]
    fn asr_decode_widens_only_on_automatic_cuda() {
        let decode = |family, backend, non_chat, automatic| {
            asr_decode_width(
                family,
                backend,
                non_chat,
                asr_engine_width(backend, non_chat, automatic),
            )
        };
        // Automatic CUDA: certified families take the ceiling, the rest the
        // engine rows.
        assert_eq!(
            decode(ModelFamily::Qwen3Asr, BackendKind::Cuda, 8, true),
            CUDA_MAX_WIDTH
        );
        assert_eq!(
            decode(ModelFamily::ParakeetAsr, BackendKind::Cuda, 8, true),
            CUDA_MAX_WIDTH
        );
        assert_eq!(
            decode(ModelFamily::GraniteSpeechAsr, BackendKind::Cuda, 8, true),
            CUDA_MAX_WIDTH
        );
        assert_eq!(
            decode(ModelFamily::GraniteSpeech5Asr, BackendKind::Cuda, 8, true),
            CUDA_MAX_WIDTH
        );
        for family in PAST_THE_CEILING {
            assert_eq!(
                decode(family, BackendKind::Cuda, 8, true),
                CUDA_ASR_MAX_WIDTH
            );
        }
        // Every other ASR family stays at its certified 32 under the wider
        // ASR engine width, and TTS at its own.
        for variant in crate::model::ModelVariant::all() {
            let family = variant.family();
            if !PAST_THE_CEILING.contains(&family) {
                assert!(
                    decode(family, BackendKind::Cuda, 8, true) <= CUDA_MAX_WIDTH,
                    "{family:?}"
                );
                assert!(
                    tts_decode_width(
                        family,
                        BackendKind::Cuda,
                        8,
                        tts_engine_width(BackendKind::Cuda, 8, 8, true)
                    ) <= CUDA_MAX_WIDTH,
                    "{family:?}"
                );
            }
        }
        assert_eq!(
            decode(ModelFamily::RumbleAsr, BackendKind::Metal, 2, true),
            2
        );
        assert_eq!(
            decode(
                ModelFamily::NemotronTranscribeAsr,
                BackendKind::Cuda,
                8,
                true
            ),
            8
        );
        // An explicit or `max_num_seqs` width applies as it always has, above
        // or below a family's certified width.
        for family in [ModelFamily::Qwen3Asr, ModelFamily::WhisperAsr] {
            for width in [4, 16, 32] {
                assert_eq!(decode(family, BackendKind::Cuda, width, false), width);
            }
        }
        // CPU and Metal keep the portable rows (or an explicit width).
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            for family in [
                ModelFamily::Qwen3Asr,
                ModelFamily::NemotronAsr,
                ModelFamily::WhisperAsr,
            ] {
                assert_eq!(decode(family, backend, 2, true), 2);
                assert_eq!(decode(family, backend, 8, false), 8);
            }
        }
    }

    #[test]
    fn asr_decode_fits_the_widest_width_half_the_headroom_holds() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // Qwen3-ASR 1.7B rows (about 149 MiB each).
        let row = 149 * 1024 * 1024;
        assert_eq!(fit_asr_decode_width(32, 8, row, 70 * GIB), 32);
        assert_eq!(fit_asr_decode_width(32, 8, row, 6 * GIB), 16);
        assert_eq!(fit_asr_decode_width(32, 8, row, 3 * GIB), 8);
        // Below even the floor's rows the model keeps the rows it ran at.
        assert_eq!(fit_asr_decode_width(32, 8, row, GIB), 8);
        assert_eq!(fit_asr_decode_width(32, 8, row, 0), 8);
        // Rumble's 64-row ceiling takes 64 rows where half the headroom
        // holds them, else the widest narrower width.
        assert_eq!(fit_asr_decode_width(64, 8, row, 70 * GIB), 64);
        assert_eq!(fit_asr_decode_width(64, 8, row, 12 * GIB), 32);
        // The fit never exceeds the ceiling, and never drops below a floor
        // that is not one of its widths.
        assert_eq!(fit_asr_decode_width(16, 8, row, 70 * GIB), 16);
        assert_eq!(fit_asr_decode_width(32, 12, row, 3 * GIB), 12);
        assert_eq!(fit_asr_decode_width(8, 8, row, 70 * GIB), 8);
        assert_eq!(fit_asr_decode_width(32, 8, u64::MAX, u64::MAX), 8);
    }

    #[test]
    fn cohere_transcribe2_serves_one_row_on_the_cpu() {
        let family = ModelFamily::CohereTranscribe2Asr;
        assert_eq!(asr_encoder_width(family, BackendKind::Cpu, 2), 1);
        assert_eq!(asr_decode_width(family, BackendKind::Cpu, 2, 2), 1);
        assert_eq!(asr_encoder_width(family, BackendKind::Metal, 2), 2);
        assert_eq!(asr_decode_width(family, BackendKind::Metal, 2, 2), 2);
        assert_eq!(asr_encoder_width(family, BackendKind::Cuda, 8), 8);
        assert_eq!(asr_decode_width(family, BackendKind::Cuda, 8, 64), 64);
        // Every other ASR family keeps the non-chat rows.
        assert_eq!(
            asr_encoder_width(ModelFamily::WhisperAsr, BackendKind::Cpu, 2),
            2
        );
        assert_eq!(
            asr_decode_width(ModelFamily::WhisperAsr, BackendKind::Cpu, 2, 2),
            2
        );
    }

    #[test]
    fn fish_drama3_serves_one_row_on_cpu_and_metal() {
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            assert_eq!(
                certified_decode_width(ModelFamily::FishDrama3Tts, backend),
                1
            );
        }
        assert_eq!(
            certified_decode_width(ModelFamily::FishDrama3Tts, BackendKind::Cuda),
            CUDA_DEFAULT_WIDTH
        );
    }
}
