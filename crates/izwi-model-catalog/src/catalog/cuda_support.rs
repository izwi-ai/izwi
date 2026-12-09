//! CUDA support contract for model variants.
//!
//! This is intentionally descriptive in its first pass: it records the current
//! execution surface without changing backend routing or model loading.

use serde::{Deserialize, Serialize};

use super::{ModelFamily, ModelVariant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaSupportLevel {
    NativeCuda,
    CandleCudaGeneric,
    CpuOnly,
    Disabled,
    Unknown,
}

impl CudaSupportLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NativeCuda => "native_cuda",
            Self::CandleCudaGeneric => "candle_cuda_generic",
            Self::CpuOnly => "cpu_only",
            Self::Disabled => "disabled",
            Self::Unknown => "unknown",
        }
    }
}

/// Runtime maturity of the CUDA execution path advertised for a model.
///
/// This is intentionally independent from [`CudaSupportLevel`]. The legacy
/// level describes what kind of implementation exists, while this status says
/// how far that implementation has progressed through validation and rollout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaExecutionStatus {
    Unsupported,
    /// Portable Candle CUDA tensor graph; this is a provider class, not proof
    /// that CUDA compilation or execution was observed on the current host.
    Portable,
    /// An optimized provider is source-eligible but lacks runtime validation.
    EligibleUnverified,
    CandleOptimized,
    CustomOptimized,
    Certified,
}

impl CudaExecutionStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::Portable => "portable",
            Self::EligibleUnverified => "eligible_unverified",
            Self::CandleOptimized => "candle_optimized",
            Self::CustomOptimized => "custom_optimized",
            Self::Certified => "certified",
        }
    }

    pub const fn is_optimized(self) -> bool {
        matches!(
            self,
            Self::CandleOptimized | Self::CustomOptimized | Self::Certified
        )
    }
}

/// Highest CUDA evidence state actually observed for a support claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaEvidenceLevel {
    NotObserved,
    SourceReviewed,
    PortableVerified,
    CudaCompiled,
    CudaRuntimeValidated,
    CudaPerformanceCertified,
}

impl CudaEvidenceLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotObserved => "not_observed",
            Self::SourceReviewed => "source_reviewed",
            Self::PortableVerified => "portable_verified",
            Self::CudaCompiled => "cuda_compiled",
            Self::CudaRuntimeValidated => "cuda_runtime_validated",
            Self::CudaPerformanceCertified => "cuda_performance_certified",
        }
    }

    pub const fn proves_cuda_runtime(self) -> bool {
        matches!(
            self,
            Self::CudaRuntimeValidated | Self::CudaPerformanceCertified
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CudaSupportInfo {
    /// Legacy implementation classification retained for API compatibility.
    pub level: CudaSupportLevel,
    pub execution_status: CudaExecutionStatus,
    pub evidence: CudaEvidenceLevel,
    pub reason: &'static str,
}

impl CudaSupportInfo {
    pub const fn new(level: CudaSupportLevel, reason: &'static str) -> Self {
        let (execution_status, evidence) = match level {
            CudaSupportLevel::NativeCuda | CudaSupportLevel::CandleCudaGeneric => (
                CudaExecutionStatus::EligibleUnverified,
                CudaEvidenceLevel::SourceReviewed,
            ),
            CudaSupportLevel::CpuOnly | CudaSupportLevel::Disabled => (
                CudaExecutionStatus::Unsupported,
                CudaEvidenceLevel::SourceReviewed,
            ),
            CudaSupportLevel::Unknown => (
                CudaExecutionStatus::Unsupported,
                CudaEvidenceLevel::NotObserved,
            ),
        };
        Self {
            level,
            execution_status,
            evidence,
            reason,
        }
    }

    pub const fn try_with_evidence(
        level: CudaSupportLevel,
        execution_status: CudaExecutionStatus,
        evidence: CudaEvidenceLevel,
        reason: &'static str,
    ) -> Option<Self> {
        let info = Self {
            level,
            execution_status,
            evidence,
            reason,
        };
        if info.evidence_is_sufficient() {
            Some(info)
        } else {
            None
        }
    }

    pub const fn evidence_is_sufficient(self) -> bool {
        match self.execution_status {
            CudaExecutionStatus::Unsupported => true,
            CudaExecutionStatus::Portable | CudaExecutionStatus::EligibleUnverified => {
                !matches!(self.evidence, CudaEvidenceLevel::NotObserved)
            }
            CudaExecutionStatus::CandleOptimized | CudaExecutionStatus::CustomOptimized => {
                self.evidence.proves_cuda_runtime()
            }
            CudaExecutionStatus::Certified => {
                matches!(self.evidence, CudaEvidenceLevel::CudaPerformanceCertified)
            }
        }
    }
}

impl Default for CudaSupportInfo {
    fn default() -> Self {
        Self::new(
            CudaSupportLevel::Unknown,
            "CUDA support was not recorded in serialized model metadata",
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaOperatorKind {
    DenseGemm,
    QuantizedGemm,
    Convolution,
    Attention,
    PagedAttention,
    Rope,
    Normalization,
    Sampling,
    State,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaProviderClass {
    NotApplicable,
    HostOrchestration,
    CandleTensor,
    CandleCudnnEligible,
    CandleFlashAttentionEligible,
    IzwiCudaEligible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CudaOperatorCapability {
    pub operator: CudaOperatorKind,
    pub provider: CudaProviderClass,
    pub evidence: CudaEvidenceLevel,
    pub reason: &'static str,
}

impl CudaOperatorCapability {
    const fn source_reviewed(
        operator: CudaOperatorKind,
        provider: CudaProviderClass,
        reason: &'static str,
    ) -> Self {
        Self {
            operator,
            provider,
            evidence: CudaEvidenceLevel::SourceReviewed,
            reason,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaQuantizationSupportLevel {
    Dense,
    CandleQuantizedGeneric,
    DenseDequantizedFallback,
    CpuOnly,
    Disabled,
    Unknown,
}

impl CudaQuantizationSupportLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::CandleQuantizedGeneric => "candle_quantized_generic",
            Self::DenseDequantizedFallback => "dense_dequantized_fallback",
            Self::CpuOnly => "cpu_only",
            Self::Disabled => "disabled",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CudaQuantizationInfo {
    pub level: CudaQuantizationSupportLevel,
    pub reason: &'static str,
}

impl CudaQuantizationInfo {
    pub const fn new(level: CudaQuantizationSupportLevel, reason: &'static str) -> Self {
        Self { level, reason }
    }

    pub fn is_allowed_for_cuda(self) -> bool {
        !matches!(
            self.level,
            CudaQuantizationSupportLevel::CpuOnly
                | CudaQuantizationSupportLevel::Disabled
                | CudaQuantizationSupportLevel::Unknown
        )
    }

    pub fn uses_dense_dequantized_fallback(self) -> bool {
        matches!(
            self.level,
            CudaQuantizationSupportLevel::DenseDequantizedFallback
        )
    }
}

impl Default for CudaQuantizationInfo {
    fn default() -> Self {
        Self::new(
            CudaQuantizationSupportLevel::Unknown,
            "CUDA quantization support was not recorded in serialized model metadata",
        )
    }
}

impl ModelVariant {
    pub fn cuda_operator_capabilities(&self) -> [CudaOperatorCapability; 9] {
        use CudaOperatorKind as Operator;
        use CudaProviderClass as Provider;

        if !self.is_enabled() {
            return std::array::from_fn(|index| {
                let operator = CUDA_OPERATOR_ORDER[index];
                CudaOperatorCapability::source_reviewed(
                    operator,
                    Provider::NotApplicable,
                    "variant is disabled in the application catalog",
                )
            });
        }

        let family = self.family();
        let convolution = match family {
            ModelFamily::Qwen3Tts
            | ModelFamily::KokoroTts
            | ModelFamily::VoxtralTts
            | ModelFamily::VibeVoiceTts
            | ModelFamily::FishS2Tts
            | ModelFamily::Audio8Tts
            | ModelFamily::ChatterboxTts
            | ModelFamily::MingTts
            | ModelFamily::Maya1Tts
            | ModelFamily::Maya2Tts
            | ModelFamily::ParakeetAsr
            | ModelFamily::WhisperAsr
            | ModelFamily::Qwen3Asr
            | ModelFamily::VibeVoiceAsr
            | ModelFamily::NemotronAsr
            | ModelFamily::GraniteSpeechAsr
            | ModelFamily::GraniteSpeech5Asr
            | ModelFamily::RumbleAsr
            | ModelFamily::CohereTranscribe2Asr
            | ModelFamily::SortformerDiarization
            | ModelFamily::Lfm2Chat
            | ModelFamily::Lfm3Chat
            | ModelFamily::Lfm25Audio
            | ModelFamily::Lfm3Audio
            | ModelFamily::Qwen3ForcedAligner
            | ModelFamily::Voxtral
            | ModelFamily::Tokenizer => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::CandleCudnnEligible,
                "convolution uses Candle tensor operators and is eligible for cuDNN only when build, layout, dtype, and grouping constraints match",
            ),
            ModelFamily::FishDrama3Tts => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::IzwiCudaEligible,
                "Fish Audio Drama 3's Gated DeltaNet causal convolutions run on Izwi's CUDA causal-convolution provider with a Candle fallback; the Fish DAC codec's convolutions are Candle tensor operators; evidence for this family is collected at its certification, not inherited",
            ),
            ModelFamily::SovTranscribeAsr => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::CandleTensor,
                "SOV-Transcribe-1's two Whisper stem convolutions run in F32 on Candle tensor operators before the encoder's BF16 blocks",
            ),
            ModelFamily::NemotronTranscribeAsr => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::CandleTensor,
                "Nemotron 3.5 Transcribe's Mamba2 causal convolutions (four taps with bias and SiLU) and the Sortformer subpixel convolution are composed from Candle tensor operators",
            ),
            ModelFamily::Qwen35Chat => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::IzwiCudaEligible,
                "Qwen3.5 recurrent blocks have an existing Izwi CUDA causal-convolution provider with a Candle fallback",
            ),
            ModelFamily::Qwen35MoeChat => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::IzwiCudaEligible,
                "Qwen3.5 MoE recurrent blocks reuse the Qwen3.5 causal-convolution provider shape; per-family CUDA evidence is collected at activation, not before",
            ),
            ModelFamily::Qwen38Chat => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::IzwiCudaEligible,
                "Qwen3.8 DeltaNet blocks require independently verified Izwi CUDA causal-convolution coverage with a Candle fallback; Qwen3.5 evidence is not inherited",
            ),
            ModelFamily::Inkling2Chat => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::CandleTensor,
                "Inkling 2's four-tap causal convolutions (keys, values, attention and MLP outputs) are composed from Candle tensor operators over a ring of the last three inputs",
            ),
            ModelFamily::Qwen4Chat => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::IzwiCudaEligible,
                "Qwen4's DeltaNet four-tap causal convolutions run in Izwi's fused gated DeltaNet CUDA kernels over device rings of the last inputs (SM80 and newer; the host trunk serves older GPUs), and the n-gram memory's short convolution is composed from Candle tensor operators",
            ),
            ModelFamily::SovOmniChat => CudaOperatorCapability::source_reviewed(
                Operator::Convolution,
                Provider::CandleTensor,
                "SOV-Omni's only convolutions are the two of the Whisper encoder's stem, run in F32 on Candle CUDA once per 30 s window",
            ),
            ModelFamily::Qwen3MoeChat | ModelFamily::Qwen3Chat | ModelFamily::Gemma3Chat => {
                CudaOperatorCapability::source_reviewed(
                    Operator::Convolution,
                    Provider::NotApplicable,
                    "text decoder graph has no convolutional hot path",
                )
            }
        };
        let attention_provider = match family {
            ModelFamily::KokoroTts
            | ModelFamily::ParakeetAsr
            | ModelFamily::NemotronAsr
            | ModelFamily::SortformerDiarization
            | ModelFamily::Lfm25Audio
            // Scores add a per-query position bias and a sink logit, which
            // FlashAttention does not take.
            | ModelFamily::Inkling2Chat => Provider::CandleTensor,
            // Dense paged attention up to the indexer's budget, then
            // attention over the blocks the indexer selects: scores and
            // attention on the device, the block choice on the host.
            ModelFamily::Qwen4Chat => Provider::CandleTensor,
            _ => Provider::CandleFlashAttentionEligible,
        };
        let paged_provider = match family {
            ModelFamily::Qwen3MoeChat
            | ModelFamily::Qwen3Chat
            | ModelFamily::Qwen35Chat
            | ModelFamily::Qwen35MoeChat
            | ModelFamily::Qwen38Chat
            | ModelFamily::Inkling2Chat
            | ModelFamily::SovOmniChat
            | ModelFamily::Qwen4Chat
            | ModelFamily::Lfm2Chat
            | ModelFamily::Lfm3Chat
            | ModelFamily::Gemma3Chat
            | ModelFamily::Qwen3Tts
            | ModelFamily::VoxtralTts
            | ModelFamily::VibeVoiceTts
            | ModelFamily::FishS2Tts
            | ModelFamily::Audio8Tts
            | ModelFamily::FishDrama3Tts
            | ModelFamily::ChatterboxTts
            | ModelFamily::MingTts
            | ModelFamily::Maya1Tts
            | ModelFamily::Maya2Tts
            | ModelFamily::WhisperAsr
            | ModelFamily::Qwen3Asr
            | ModelFamily::VibeVoiceAsr
            | ModelFamily::NemotronAsr
            | ModelFamily::GraniteSpeechAsr
            | ModelFamily::GraniteSpeech5Asr
            | ModelFamily::RumbleAsr
            | ModelFamily::CohereTranscribe2Asr
            | ModelFamily::NemotronTranscribeAsr
            | ModelFamily::SovTranscribeAsr
            | ModelFamily::Lfm25Audio
            | ModelFamily::Lfm3Audio
            | ModelFamily::Voxtral => Provider::IzwiCudaEligible,
            // The forced aligner runs one cacheless forward per request.
            ModelFamily::KokoroTts
            | ModelFamily::ParakeetAsr
            | ModelFamily::SortformerDiarization
            | ModelFamily::Qwen3ForcedAligner
            | ModelFamily::Tokenizer => Provider::NotApplicable,
        };
        let rope_provider = match family {
            ModelFamily::KokoroTts
            | ModelFamily::ParakeetAsr
            | ModelFamily::NemotronAsr
            | ModelFamily::SortformerDiarization => Provider::NotApplicable,
            _ => Provider::CandleTensor,
        };
        let sampling_provider = match family {
            ModelFamily::KokoroTts
            | ModelFamily::SortformerDiarization
            | ModelFamily::Tokenizer => Provider::NotApplicable,
            _ => Provider::CandleTensor,
        };
        let quantization_provider = match self.cuda_quantization().level {
            CudaQuantizationSupportLevel::CandleQuantizedGeneric => Provider::CandleTensor,
            CudaQuantizationSupportLevel::DenseDequantizedFallback => Provider::HostOrchestration,
            CudaQuantizationSupportLevel::Dense => Provider::NotApplicable,
            CudaQuantizationSupportLevel::CpuOnly
            | CudaQuantizationSupportLevel::Disabled
            | CudaQuantizationSupportLevel::Unknown => Provider::NotApplicable,
        };

        [
            CudaOperatorCapability::source_reviewed(
                Operator::DenseGemm,
                Provider::CandleTensor,
                "dense projections use Candle matmul/linear dispatch on the selected device",
            ),
            CudaOperatorCapability::source_reviewed(
                Operator::QuantizedGemm,
                quantization_provider,
                "provider reflects the checkpoint loading and quantized projection path; it is not CUDA runtime proof",
            ),
            convolution,
            CudaOperatorCapability::source_reviewed(
                Operator::Attention,
                attention_provider,
                "FlashAttention eligibility remains conditional on explicit policy, build, device, dtype, shape, and mask semantics",
            ),
            CudaOperatorCapability::source_reviewed(
                Operator::PagedAttention,
                paged_provider,
                "iterative decoders use the shared physical paged-attention contract; other graphs mark this operator not applicable",
            ),
            CudaOperatorCapability::source_reviewed(
                Operator::Rope,
                rope_provider,
                "RoPE uses Candle tensor kernels where the architecture has rotary position encoding",
            ),
            CudaOperatorCapability::source_reviewed(
                Operator::Normalization,
                Provider::CandleTensor,
                "normalization has a Candle tensor reference path on the selected device",
            ),
            CudaOperatorCapability::source_reviewed(
                Operator::Sampling,
                sampling_provider,
                "autoregressive selection uses Candle reductions where implemented and explicit host orchestration otherwise",
            ),
            CudaOperatorCapability::source_reviewed(
                Operator::State,
                paged_provider,
                "state provider reflects load-sealed physical/invocation ownership, not observed CUDA execution",
            ),
        ]
    }

    pub fn cuda_support(&self) -> CudaSupportInfo {
        if !self.is_enabled() {
            return CudaSupportInfo::new(
                CudaSupportLevel::Disabled,
                "variant is disabled in the application catalog",
            );
        }

        if self.is_granite_speech5_gguf() {
            return CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Granite Speech 5.0 GGUF runs its Q8_0 YaRN Granite decoder on Candle quantized CUDA kernels and the F16 audio encoder and Q-Former projector on dense Candle CUDA kernels; its RoPE tables are built on the host",
            );
        }

        if self.is_qwen38_fp8() {
            return CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Qwen3.8 block-scaled FP8 projections run natively on Candle CUDA by default: raw block-FP8 weights on the compact FP8 kernels (16-bit activations, software FP8 decode), enabled only after device gates and load-time checks against the checkpoint bytes, with a scale-aware Q8_0 fallback; source review is not runtime validation",
            );
        }

        match self.family() {
            ModelFamily::Qwen4Chat => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Qwen4 keeps its paged attention keys, values and index keys and its recurrent and convolution state in Candle CUDA tensors, and runs its trunk (gated residual streams, DeltaNet, sparse attention, FP8 experts) on the device in BF16 on SM80 and newer GPUs, with token embeddings and n-gram rows gathered on the host from the mapped files each step; older GPUs serve the host trunk; source review is not runtime validation",
            ),
            ModelFamily::Inkling2Chat => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Inkling 2 runs its attention, depth-residual reads and convolutions on Candle CUDA tensor kernels over paged keys and values; the packed NVFP4/MXFP8 experts run on the host from the mapped checkpoint; source review is not runtime validation",
            ),
            ModelFamily::SovOmniChat => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "SOV-Omni-1-Mini runs on CUDA only, in the checkpoint's BF16 on Candle CUDA tensor kernels: the Whisper large-v3-turbo encoder batches 30 s windows across clips, the dense Gemma 4 decoder attends over paged KV in two domains (full layers, and sliding-window layers whose old pages are released), norms compute in F32, and fused kernels for the MLP activation and the q/k norm and rotation serve after a load-time check; source review is not runtime validation",
            ),
            ModelFamily::Tokenizer => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Qwen3 TTS tokenizer is a neural speech codec whose encoder, RVQ, transformer, and decoder use Candle CUDA tensor kernels when selected",
            ),
            ModelFamily::SortformerDiarization => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Sortformer uses Candle CUDA tensor kernels for inference when selected; preprocessing/postprocessing remain host-side orchestration",
            ),
            ModelFamily::VoxtralTts => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Voxtral TTS uses dense Candle CUDA tensor kernels for the LM, flow-matching acoustic transformer, and codec; progressive streaming remains final-only until CUDA-only chunked decode is proven",
            ),
            ModelFamily::ChatterboxTts => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Chatterbox uses dense Candle CUDA tensor kernels for the T3 Llama decoder (both guidance branches on izwi's paged KV), the S3Gen Conformer encoder and flow-matching U-Net, and the HiFT vocoder; the vocoder's harmonic source and the request noise are synthesised on the host; a stream renders windows while T3 runs, each re-running the S3Gen flow over the reference prompt",
            ),
            ModelFamily::Maya1Tts => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Maya1 uses dense Candle CUDA tensor kernels for its Llama 3.2-3B decoder (BF16, GQA on izwi's paged KV) and SNAC's convolutional decoder (F32); sampling and the codec noise are drawn on the host; audio decodes in windows while the decoder runs, streamed or not",
            ),
            ModelFamily::MingTts => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Ming-3.0-tts uses dense Candle CUDA tensor kernels for its Qwen2.5 language model (BF16, GQA on izwi's paged KV), its aggregator and flow-matching head (BF16, ten Euler steps a latent, both guidance branches in one batch) and its transformer VAE (F32); each latent's starting noise is drawn on the host and the inverse STFT runs on the host; audio decodes in windows while the decoder runs, streamed or not",
            ),
            ModelFamily::Maya2Tts => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Maya 2 Native uses dense Candle CUDA tensor kernels for its Qwen3-1.7B backbone (BF16, GQA on izwi's paged KV), its depth decoder (F16, rows in lockstep, Gumbel draws on the device from host noise) and Mimi's streaming decoder (F32); codebook-0 draws and the stop rule run on the host",
            ),
            ModelFamily::VibeVoiceTts => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "VibeVoice TTS uses dense Candle CUDA tensor kernels for the Qwen decoder, continuous tokenizers, and diffusion head; long-form generation is final-only until chunked decode is proven",
            ),
            ModelFamily::NemotronAsr => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Nemotron ASR uses dense Candle CUDA tensor kernels once the native FastConformer-RNNT loader is selected; cache-aware streaming remains disabled until encoder cache state is proven",
            ),
            ModelFamily::GraniteSpeechAsr => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Granite Speech ASR uses dense Candle CUDA tensor kernels for the audio encoder, Q-Former projector, and Granite decoder once the native loader is selected",
            ),
            ModelFamily::GraniteSpeech5Asr => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Granite Speech 5.0 ASR uses dense Candle CUDA tensor kernels for the audio encoder, Q-Former projector, and YaRN Granite decoder once the native loader is selected; its RoPE tables are built on the host",
            ),
            ModelFamily::RumbleAsr => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Rumble ASR runs its audio tower and projector on dense Candle CUDA tensor kernels in F32 and its Qwen3 text trunk in BF16 over paged KV once the native loader is selected; the mel front end runs on the host",
            ),
            ModelFamily::CohereTranscribe2Asr => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Cohere Transcribe 2 runs its Conformer encoder and cross-attending decoder on dense Candle CUDA tensor kernels in F32, with the decoder's self-attention over paged KV, once the native loader is selected; the mel front end runs on the host; source review is not runtime validation",
            ),
            ModelFamily::NemotronTranscribeAsr => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Nemotron 3.5 Transcribe runs on Candle CUDA tensor kernels: its ModelOpt FP8 projections stay resident as raw E4M3 on the compact FP8 kernels (BF16 activations, W8A16, SM80+), runs the Mamba2 selective scan in an Izwi CUDA kernel with F32 state, routes the sigmoid MoE in F32 on the host and attends over paged KV; the mel front end, window plan and Sortformer cache bookkeeping run on the host; source review is not runtime validation",
            ),
            ModelFamily::SovTranscribeAsr => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "SOV-Transcribe-1 runs on CUDA only, in the checkpoint's BF16 on Candle CUDA tensor kernels: the Whisper large-v3 encoder batches 30 s windows across requests, the Gemma 4 decoder attends over paged KV with two key geometries and a sliding window, norms and the expert routers compute in F32, and the 128 experts of each layer are routed on the host; source review is not runtime validation",
            ),
            ModelFamily::FishDrama3Tts => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "Fish Audio Drama 3 needs SM80 or newer and is refused on older GPUs: its routed experts stay resident as raw block-scaled FP8 on the fused MoE kernels (BF16 activations, W8A16), its trunk, codebook tower and heads run BF16 on Candle CUDA tensor kernels with Izwi's Gated DeltaNet kernels and paged KV for both attention stacks, and the Fish DAC codec decodes in F32; source review is not runtime validation",
            ),
            ModelFamily::Lfm3Audio => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "LFM3-Audio uses Candle CUDA tensor kernels for the quantized LFM3 language model (paged KV with sliding-window layers), the speech encoder, the MaskGIT depth decoder and the LiquidCodec decoder; the mel features, sampling and the inverse FFT run on the host",
            ),
            ModelFamily::Qwen3Tts
            | ModelFamily::KokoroTts
            | ModelFamily::FishS2Tts
            | ModelFamily::Audio8Tts
            | ModelFamily::ParakeetAsr
            | ModelFamily::WhisperAsr
            | ModelFamily::Qwen3Asr
            | ModelFamily::VibeVoiceAsr
            | ModelFamily::Qwen3MoeChat
            | ModelFamily::Qwen3Chat
            | ModelFamily::Qwen35Chat
            | ModelFamily::Qwen35MoeChat
            | ModelFamily::Qwen38Chat
            | ModelFamily::Lfm2Chat
            | ModelFamily::Lfm3Chat
            | ModelFamily::Lfm25Audio
            | ModelFamily::Gemma3Chat
            | ModelFamily::Qwen3ForcedAligner
            | ModelFamily::Voxtral => CudaSupportInfo::new(
                CudaSupportLevel::CandleCudaGeneric,
                "model uses Candle CUDA tensor kernels, with CUDA-only Candle FlashAttention fast paths when shape and dtype support them",
            ),
        }
    }

    pub fn cuda_support_level(&self) -> CudaSupportLevel {
        self.cuda_support().level
    }

    pub fn cuda_quantization(&self) -> CudaQuantizationInfo {
        if !self.is_enabled() {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Disabled,
                "variant is disabled in the application catalog",
            );
        }

        if self.is_granite_speech5_gguf() {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Granite Speech 5.0 GGUF keeps its Q8_0 decoder projections, head and token table quantized (QMatMul); the F16 audio encoder and projector load dense",
            );
        }

        if self.is_qwen38_fp8() {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Qwen3.8 stores 128x128 block-scaled FP8 Safetensors weights; with CUDA performance optimizations on (the default) projections stay resident as raw block FP8 and the fp8 projection kernel applies weight_scale_inv per GEMM once the device gates and load-time checks pass; projection_backend = \"q8\", IZWI_QWEN38_FP8_PROJECTIONS=legacy or a failed check falls back to applying weight_scale_inv and requantizing projections to resident Q8_0",
            );
        }

        if self.is_qwen35_moe_fp8() {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Qwen3.5/3.6 MoE stores 128x128 block-scaled FP8 Safetensors weights; with CUDA performance optimizations on (the default) projections stay resident as raw block FP8 and the fp8 projection kernel applies weight_scale_inv per GEMM (per-tensor Q8_0 fallback for kernel-incompatible geometry); projection_backend = \"q8\" or disabled optimizations expand them to resident BF16 at load",
            );
        }

        if self.is_qwen4() {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Qwen4 stores its routed experts and n-gram memory table as FP8 with F32 scales and everything else as BF16; on SM80 and newer GPUs the experts stay FP8 on the device and are decoded in the kernels, and on older GPUs the host trunk requantizes experts and large projections to Q8_0 at load behind a precision check against the original bytes; the n-gram table stays FP8 in the mapped files, read row by row",
            );
        }

        if self.is_inkling2() {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Inkling 2 stores its experts as NVFP4 (4-bit E2M1 codes, one FP8 scale per 16 values, one factor per expert) and MXFP8 (FP8 values, one power-of-two scale per 32); they stay packed and are multiplied straight from the mapped bytes on the host, never expanded; dense tensors load as stored",
            );
        }

        if self.family() == ModelFamily::NemotronTranscribeAsr {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Nemotron 3.5 Transcribe stores ModelOpt FP8 linears with one F32 scale per tensor; CUDA keeps them as raw E4M3 with the scalar broadcast to the kernels' 128x128 scale grid (exact), zero-padded to the provider's 64x128 alignment, and computes W8A16; embeddings stay BF16 on the host and the head is BF16",
            );
        }

        if self.family() == ModelFamily::FishDrama3Tts {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Fish Audio Drama 3 stores its routed experts as FP8 with an F32 scale per 128x128 block; CUDA keeps them resident as raw E4M3 for the fused MoE kernels and computes W8A16 on SM80 or newer, with no dequantized fallback; the dense trunk, tower and heads load as BF16 and the codec as F32",
            );
        }

        if self.is_maya1_gguf() {
            return CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Maya1's GGUF release keeps its decoder's projections, token table and head in Q8_0 for Candle's quantized matmuls, with F32 activations and KV; SNAC stays dense F32",
            );
        }

        match self.family() {
            ModelFamily::Tokenizer => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Qwen3 TTS tokenizer is a dense neural speech codec; CUDA dtype policy, not text-tokenizer orchestration, controls its execution",
            ),
            ModelFamily::SortformerDiarization => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Sortformer checkpoint is dense F32 when loaded on CUDA",
            ),
            ModelFamily::VoxtralTts => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Voxtral TTS checkpoint is dense safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::NemotronAsr => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Nemotron ASR ships a dense .nemo checkpoint; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::GraniteSpeechAsr | ModelFamily::GraniteSpeech5Asr => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Granite Speech ships dense BF16 safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::RumbleAsr => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Rumble ships dense BF16 safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::CohereTranscribe2Asr => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Cohere Transcribe 2 ships dense BF16 safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::ChatterboxTts => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Chatterbox ships dense F32 safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::Maya1Tts => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Maya1 ships dense BF16 safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::MingTts => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Ming-3.0-tts ships dense BF16 safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::Maya2Tts => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "Maya 2 Native ships dense BF16 safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            ModelFamily::VibeVoiceTts | ModelFamily::VibeVoiceAsr => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "VibeVoice checkpoint is dense safetensors; CUDA dtype policy, not quantization, controls memory/performance tradeoffs",
            ),
            _ if self.is_qwen_chat_gguf()
                || self.is_qwen35_chat_gguf()
                || self.is_lfm2_chat_gguf()
                || self.is_lfm3_chat_gguf() =>
            {
                CudaQuantizationInfo::new(
                    CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                    "GGUF text model uses Candle quantized weights on the selected device",
                )
            }
            _ if self.is_qwen_asr_gguf() => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                "Qwen3-ASR uses quantized GGUF QMatMul text projections while the audio tower and bridge remain dense",
            ),
            _ if self.is_lfm25_audio_gguf() => {
                CudaQuantizationInfo::new(
                    CudaQuantizationSupportLevel::CandleQuantizedGeneric,
                    "LFM2.5 Audio uses quantized GGUF QMatMul backbone and audio-output projections while the audio encoder and other audio components remain dense F32",
                )
            }
            _ if self.is_quantized() => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::DenseDequantizedFallback,
                "quantized safetensors are dequantized into dense tensors before CUDA execution",
            ),
            _ => CudaQuantizationInfo::new(
                CudaQuantizationSupportLevel::Dense,
                "dense checkpoint uses the selected CUDA dtype policy",
            ),
        }
    }
}

const CUDA_OPERATOR_ORDER: [CudaOperatorKind; 9] = [
    CudaOperatorKind::DenseGemm,
    CudaOperatorKind::QuantizedGemm,
    CudaOperatorKind::Convolution,
    CudaOperatorKind::Attention,
    CudaOperatorKind::PagedAttention,
    CudaOperatorKind::Rope,
    CudaOperatorKind::Normalization,
    CudaOperatorKind::Sampling,
    CudaOperatorKind::State,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_support_inventory_covers_every_variant() {
        for variant in ModelVariant::all() {
            let info = variant.cuda_support();
            assert!(
                !info.reason.trim().is_empty(),
                "{variant} must include a CUDA support reason"
            );
        }
    }

    #[test]
    fn cuda_operator_inventory_is_complete_and_source_reviewed() {
        use std::collections::HashSet;

        for variant in ModelVariant::all() {
            let capabilities = variant.cuda_operator_capabilities();
            assert_eq!(capabilities.len(), CUDA_OPERATOR_ORDER.len());
            assert_eq!(
                capabilities
                    .iter()
                    .map(|capability| capability.operator)
                    .collect::<HashSet<_>>()
                    .len(),
                CUDA_OPERATOR_ORDER.len(),
                "{variant} has duplicate CUDA operator records"
            );
            for capability in capabilities {
                assert_eq!(capability.evidence, CudaEvidenceLevel::SourceReviewed);
                assert!(!capability.reason.trim().is_empty());
            }
        }
    }

    #[test]
    fn neural_tokenizer_reports_codec_operator_coverage() {
        let capabilities = ModelVariant::Qwen3TtsTokenizer12Hz.cuda_operator_capabilities();
        let convolution = capabilities
            .iter()
            .find(|capability| capability.operator == CudaOperatorKind::Convolution)
            .expect("convolution capability");
        assert_eq!(convolution.provider, CudaProviderClass::CandleCudnnEligible);
        let sampling = capabilities
            .iter()
            .find(|capability| capability.operator == CudaOperatorKind::Sampling)
            .expect("sampling capability");
        assert_eq!(sampling.provider, CudaProviderClass::NotApplicable);
    }

    #[test]
    fn disabled_variants_are_reported_as_disabled() {
        for variant in ModelVariant::all()
            .iter()
            .copied()
            .filter(|variant| !variant.is_enabled())
        {
            assert_eq!(
                variant.cuda_support_level(),
                CudaSupportLevel::Disabled,
                "{variant} should be marked disabled for CUDA support"
            );
        }
    }

    #[test]
    fn neural_speech_tokenizer_is_cuda_eligible_but_unverified() {
        let support = ModelVariant::Qwen3TtsTokenizer12Hz.cuda_support();
        assert_eq!(support.level, CudaSupportLevel::CandleCudaGeneric);
        assert_eq!(
            support.execution_status,
            CudaExecutionStatus::EligibleUnverified
        );
        assert_eq!(support.evidence, CudaEvidenceLevel::SourceReviewed);
    }

    #[test]
    fn enabled_model_families_are_not_unknown() {
        for variant in ModelVariant::all()
            .iter()
            .copied()
            .filter(ModelVariant::is_enabled)
        {
            assert_ne!(
                variant.cuda_support_level(),
                CudaSupportLevel::Unknown,
                "{variant} should have an explicit CUDA support level"
            );
        }
    }

    #[test]
    fn enabled_inference_families_report_source_reviewed_unverified_cuda() {
        for variant in ModelVariant::all()
            .iter()
            .copied()
            .filter(ModelVariant::is_enabled)
        {
            let info = variant.cuda_support();
            assert_eq!(
                info.execution_status,
                CudaExecutionStatus::EligibleUnverified,
                "{variant} must not claim CUDA validation from source review"
            );
            assert_eq!(
                info.evidence,
                CudaEvidenceLevel::SourceReviewed,
                "{variant} should not claim unobserved CUDA runtime evidence"
            );
            assert!(
                info.reason.contains("Candle CUDA"),
                "{variant} CUDA reason should name Candle CUDA coverage: {}",
                info.reason
            );
        }
    }

    #[test]
    fn support_metadata_serializes_execution_and_evidence_independently() {
        let value = serde_json::to_value(ModelVariant::Qwen354BGguf.cuda_support())
            .expect("serialize CUDA support");

        assert_eq!(value["level"], "candle_cuda_generic");
        assert_eq!(value["execution_status"], "eligible_unverified");
        assert_eq!(value["evidence"], "source_reviewed");
    }

    #[test]
    fn default_support_metadata_does_not_invent_cuda_evidence() {
        let info = CudaSupportInfo::default();
        assert_eq!(info.execution_status, CudaExecutionStatus::Unsupported);
        assert_eq!(info.evidence, CudaEvidenceLevel::NotObserved);
        assert!(!info.evidence.proves_cuda_runtime());
    }

    #[test]
    fn qwen38_fp8_cuda_metadata_reports_native_block_fp8_with_q8_0_fallback() {
        let variant = ModelVariant::Qwen3827BFp8;
        let support = variant.cuda_support();
        let quantization = variant.cuda_quantization();

        assert_eq!(support.level, CudaSupportLevel::CandleCudaGeneric);
        assert_eq!(variant.family(), ModelFamily::Qwen38Chat);
        assert_eq!(
            support.execution_status,
            CudaExecutionStatus::EligibleUnverified
        );
        assert!(support.reason.contains("block-scaled"));
        assert!(support
            .reason
            .contains("run natively on Candle CUDA by default"));
        assert!(support.reason.contains("load-time checks"));
        assert!(support.reason.contains("scale-aware Q8_0 fallback"));
        assert!(support.reason.contains("not runtime validation"));
        assert_eq!(
            quantization.level,
            CudaQuantizationSupportLevel::CandleQuantizedGeneric
        );
        assert!(quantization.reason.contains("raw block FP8"));
        assert!(quantization.reason.contains("weight_scale_inv"));
        assert!(quantization
            .reason
            .contains("IZWI_QWEN38_FP8_PROJECTIONS=legacy"));
        assert!(quantization.reason.contains("Q8_0"));

        let quantized_gemm = variant
            .cuda_operator_capabilities()
            .into_iter()
            .find(|capability| capability.operator == CudaOperatorKind::QuantizedGemm)
            .expect("Qwen3.8 quantized GEMM capability");
        assert_eq!(quantized_gemm.provider, CudaProviderClass::CandleTensor);

        let convolution = variant
            .cuda_operator_capabilities()
            .into_iter()
            .find(|capability| capability.operator == CudaOperatorKind::Convolution)
            .expect("Qwen3.8 convolution capability");
        assert_eq!(convolution.provider, CudaProviderClass::IzwiCudaEligible);
        assert!(convolution.reason.contains("Qwen3.8"));
        assert!(convolution.reason.contains("not inherited"));
    }

    #[test]
    fn fish_drama3_cuda_metadata_requires_sm80_and_raw_fp8_experts() {
        let variant = ModelVariant::FishAudioDrama3;
        let support = variant.cuda_support();
        assert_eq!(support.level, CudaSupportLevel::CandleCudaGeneric);
        assert!(
            support.reason.contains("SM80 or newer"),
            "{}",
            support.reason
        );
        assert!(support.reason.contains("refused on older GPUs"));
        let quantization = variant.cuda_quantization();
        assert_eq!(
            quantization.level,
            CudaQuantizationSupportLevel::CandleQuantizedGeneric
        );
        assert!(!quantization.uses_dense_dequantized_fallback());
        assert!(quantization.reason.contains("raw E4M3"));
        let convolution = variant
            .cuda_operator_capabilities()
            .into_iter()
            .find(|capability| capability.operator == CudaOperatorKind::Convolution)
            .expect("Drama 3 convolution capability");
        assert_eq!(convolution.provider, CudaProviderClass::IzwiCudaEligible);
    }

    /// ADM-9: the forced aligner and the diarizers keep no paged cache.
    #[test]
    fn cacheless_audio_models_report_no_paged_or_state_provider() {
        for variant in [
            ModelVariant::Qwen3ForcedAligner06B,
            ModelVariant::DiarStreamingSortformer4SpkV21,
        ] {
            for capability in variant.cuda_operator_capabilities() {
                if matches!(
                    capability.operator,
                    CudaOperatorKind::PagedAttention | CudaOperatorKind::State
                ) {
                    assert_eq!(
                        capability.provider,
                        CudaProviderClass::NotApplicable,
                        "{variant} {:?}",
                        capability.operator
                    );
                }
            }
        }
    }

    #[test]
    fn optimized_status_requires_runtime_evidence_by_contract() {
        for status in [
            CudaExecutionStatus::CandleOptimized,
            CudaExecutionStatus::CustomOptimized,
            CudaExecutionStatus::Certified,
        ] {
            assert!(status.is_optimized());
        }
        assert!(!CudaExecutionStatus::EligibleUnverified.is_optimized());
        assert!(CudaEvidenceLevel::CudaRuntimeValidated.proves_cuda_runtime());
        assert!(CudaEvidenceLevel::CudaPerformanceCertified.proves_cuda_runtime());
        assert!(!CudaEvidenceLevel::CudaCompiled.proves_cuda_runtime());

        let invalid = CudaSupportInfo::try_with_evidence(
            CudaSupportLevel::NativeCuda,
            CudaExecutionStatus::CandleOptimized,
            CudaEvidenceLevel::CudaCompiled,
            "compile-only evidence",
        );
        assert!(invalid.is_none());

        let certified = CudaSupportInfo::try_with_evidence(
            CudaSupportLevel::NativeCuda,
            CudaExecutionStatus::Certified,
            CudaEvidenceLevel::CudaPerformanceCertified,
            "runtime and performance evidence",
        )
        .expect("performance evidence should permit a certified claim");
        assert!(certified.evidence_is_sufficient());
    }

    #[test]
    fn cuda_quantization_inventory_covers_every_variant() {
        for variant in ModelVariant::all() {
            let info = variant.cuda_quantization();
            assert!(
                !info.reason.trim().is_empty(),
                "{variant} must include a CUDA quantization reason"
            );
        }
    }

    #[test]
    fn cuda_quantization_marks_dequantized_and_candle_paths() {
        assert_eq!(
            ModelVariant::Qwen354BGguf.cuda_quantization().level,
            CudaQuantizationSupportLevel::CandleQuantizedGeneric
        );
        assert_eq!(
            ModelVariant::Qwen3Asr06BGguf.cuda_quantization().level,
            CudaQuantizationSupportLevel::CandleQuantizedGeneric
        );
        assert!(ModelVariant::Qwen3Asr06BGguf
            .cuda_quantization()
            .reason
            .contains("QMatMul"));
        assert_eq!(
            ModelVariant::Voxtral4BTts2603.cuda_quantization().level,
            CudaQuantizationSupportLevel::Dense
        );
        assert_eq!(
            ModelVariant::Nemotron35AsrStreaming06B
                .cuda_quantization()
                .level,
            CudaQuantizationSupportLevel::Dense
        );
    }

    #[test]
    fn lfm_audio_cuda_quantization_reports_mixed_components() {
        let info = ModelVariant::Lfm25Audio15BGguf.cuda_quantization();
        assert_eq!(
            info.level,
            CudaQuantizationSupportLevel::CandleQuantizedGeneric
        );
        assert!(info.reason.contains("QMatMul"));
        assert!(info.reason.contains("dense F32"));
    }

    #[test]
    fn cuda_quantization_policy_distinguishes_allowed_and_fallback_modes() {
        let dense = ModelVariant::WhisperLargeV3Turbo.cuda_quantization();
        assert!(dense.is_allowed_for_cuda());
        assert!(!dense.uses_dense_dequantized_fallback());

        let dequant = CudaQuantizationInfo::new(
            CudaQuantizationSupportLevel::DenseDequantizedFallback,
            "quantized safetensors are dequantized into dense tensors before CUDA execution",
        );
        assert!(dequant.is_allowed_for_cuda());
        assert!(dequant.uses_dense_dequantized_fallback());

        let tokenizer = ModelVariant::Qwen3TtsTokenizer12Hz.cuda_quantization();
        assert!(tokenizer.is_allowed_for_cuda());
        assert_eq!(tokenizer.level, CudaQuantizationSupportLevel::Dense);
    }
}
