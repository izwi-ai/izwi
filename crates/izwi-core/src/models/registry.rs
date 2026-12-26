//! Model registry to ensure models are loaded once and shared across the app.

use izwi_asr_toolkit::{plan_audio_chunks, AsrLongFormConfig, TranscriptAssembler};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{Notify, OnceCell, RwLock};
use tracing::info;

use crate::backends::state::PhysicalStateTransactionId;
use crate::backends::{BackendKind, DTypeSelectionRequest, DeviceProfile, DeviceThread};
use crate::catalog::{prefix_reuse_engages, ModelFamily, PrefixReuseMode};
use crate::engine::{
    InvocationStaticAttentionLease, InvocationTensorLease, ReplayCapability,
    RetainedStaticAttentionRuntimeV2, RetainedStaticAttentionSequenceId,
    RetainedTensorStateRuntimeV2, StageDescriptor, WorkCost,
};
use crate::error::{Error, Result};
use crate::kernels::numeric_check::{with_precision_reload_gate, PrecisionReloadGate};
use crate::kv::v2::{InvocationStateBackingKindV2, InvocationWorkspaceLeaseSetV2};
use crate::kv::{InferenceStateCapability, InferenceStateContractProvider};
use crate::model::ModelVariant;
use crate::models::architectures::chatterbox::ChatterboxTtsModel;
use crate::models::architectures::cohere_transcribe2::{
    CohereTranscribe2AsrModel, CohereTranscribe2AudioPreparationStageSeal,
    CohereTranscribe2DecodeCheckpoint, CohereTranscribe2DecodeState,
    CohereTranscribe2GenerationOptions, CohereTranscribe2HostFeatures,
    CohereTranscribe2PhysicalStateSpec, CohereTranscribe2PreparedWindow,
    CohereTranscribe2RequestOptions, CohereTranscribe2Transcription,
    CohereTranscribe2WindowBatchGeometry, CohereTranscribe2WindowGeometry,
    COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS,
};
use crate::models::architectures::fish_drama3::FishDrama3Model;
use crate::models::architectures::fish_s2::FishS2TtsModel;
use crate::models::architectures::audio8::Audio8TtsModel;
use crate::models::architectures::inkling2::{
    Inkling2ChatDecodeState, Inkling2ChatModel, Inkling2PreparedPrompt,
};
use crate::models::architectures::sov_omni::chat::{
    caches as sov_omni_caches, ChatDecodeState as SovOmniChatDecodeState,
};
use crate::models::architectures::sov_omni::{SovOmniChatModel, SovOmniPreparedPrompt};
use crate::models::architectures::gemma3::chat::{
    ChatDecodeCheckpoint as Gemma3ChatDecodeCheckpoint, ChatDecodeState as Gemma3ChatDecodeState,
    Gemma3ChatModel,
};
use crate::models::architectures::granite_speech::asr::granite_speech_request_plan;
use crate::models::architectures::granite_speech::asr::{
    GraniteSpeechAsrGenerationOptions, GraniteSpeechAsrModel, GraniteSpeechAsrTranscriptionOutput,
    GraniteSpeechAudioFeatures, GraniteSpeechDecodeCheckpoint, GraniteSpeechDecodeState,
    GraniteSpeechDecodeStep, GraniteSpeechFeatureRow, GraniteSpeechPhysicalStateSpec,
    GraniteSpeechPreparationBatchGeometry, GraniteSpeechPreparationBatchRow,
    GraniteSpeechPreparedGeometry, GraniteSpeechPreparedPromptArtifact, GraniteSpeechTask,
};
use crate::models::architectures::granite_speech5::asr::{
    GraniteSpeech5AsrModel, GraniteSpeech5AudioFeatures, GraniteSpeech5DecodeCheckpoint,
    GraniteSpeech5DecodeState, GraniteSpeech5DecodeStep, GraniteSpeech5FeatureRow,
    GraniteSpeech5GenerationOptions, GraniteSpeech5PhysicalStateSpec,
    GraniteSpeech5PreparationBatchGeometry, GraniteSpeech5PreparationBatchRow,
    GraniteSpeech5PreparedGeometry, GraniteSpeech5PreparedPromptArtifact,
    GraniteSpeech5RequestOptions, GraniteSpeech5Transcription, GRANITE_SPEECH5_MAX_AUDIO_SECONDS,
};
use crate::models::architectures::kokoro::KokoroTtsModel;
use crate::models::architectures::rumble::{
    RumbleAsrModel, RumbleAudioFeatures, RumbleDecodeCheckpoint, RumbleDecodeState,
    RumbleDecodeStep, RumbleGenerationOptions, RumblePhysicalStateSpec, RumblePreparedGeometry,
    RumblePreparedPromptArtifact, RumbleRequestOptions, RumbleTranscription,
    RUMBLE_MAX_AUDIO_SECONDS,
};
use crate::models::architectures::lfm2::chat::{
    ChatDecodeState as Lfm2ChatDecodeState, ChatDecodeStep as Lfm2ChatDecodeStep,
    Lfm2ChatDecodeCheckpoint, Lfm2ChatModel, MixedPrefillRow as Lfm2MixedPrefillRow,
};
use crate::models::architectures::lfm25_audio::{
    asr_retained::{
        Lfm25AudioAsrDecodeStep, Lfm25AudioAsrPrefillBatch, Lfm25AudioAsrPrefillStep,
        Lfm25AudioAsrQuantumCheckpoint, Lfm25AudioAsrRetainedState,
    },
    model::{
        Lfm25AudioAsrPreparationResourceEnvelope, Lfm25AudioAsrPreparationStageCeiling,
        Lfm25AudioAsrStepResourceEnvelope, Lfm25AudioPreparedAsrArtifact,
        Lfm25AudioTtsPreparationEnvelope, Lfm25AudioTtsStageCeiling,
        Lfm25AudioTtsStepResourceEnvelope,
    },
    physical::{
        Lfm25AudioPhysicalStateSpec, Lfm25AudioRetainedStateSpec, Lfm25AudioStateMode,
        LFM25_DEPTHFORMER_STATE_DOMAIN, LFM25_MAIN_ATTENTION_STATE_DOMAIN,
        LFM25_MAIN_SHORTCONV_STATE_DOMAIN,
    },
    state::Lfm25AudioRetainedMode,
    tts_retained::{
        Lfm25AudioPreparedTtsArtifact, Lfm25AudioTtsDecodeBatch, Lfm25AudioTtsDecodeStep,
        Lfm25AudioTtsPrefillBatch, Lfm25AudioTtsPrefillStep, Lfm25AudioTtsQuantumCheckpoint,
        Lfm25AudioTtsRetainedState,
    },
    Lfm25AudioGenerationConfig, Lfm25AudioModel, Lfm25AudioStreamConfig,
};
use crate::models::architectures::lfm3_audio::model::{InvocationLmState, Lfm3AudioModel};
use crate::models::architectures::lfm3_audio::physical::{lfm3_audio_kv_dtype, Lfm3AudioWorkload};
use crate::models::architectures::maya1::Maya1TtsModel;
use crate::models::architectures::ming_tts::MingTtsModel;
use crate::models::architectures::maya2::Maya2TtsModel;
use crate::models::architectures::nemotron::asr::{
    NemotronAsrDecodeStep, NemotronAsrModel, NemotronAsrTranscriptionOutput,
    NemotronEncoderBatchRow, NemotronHostFeatures, NemotronOfflinePhysicalStateSpec,
    NemotronPreparedEncoderArtifact, NemotronRealtimeBatchInput, NemotronRealtimeBatchRow,
    NemotronRealtimePhysicalStateSpec, NemotronRealtimeResourceReservation,
    NemotronRealtimeStreamEvent, NemotronStreamingState,
};
use crate::models::architectures::parakeet::asr::{
    ParakeetAsrModel, ParakeetAsrTranscriptionOutput, ParakeetEncoderBatchRow,
    ParakeetHostFeatures, ParakeetPhysicalStateSpec, ParakeetPreparedEncoderArtifact,
    ParakeetWindowedEncode,
};
pub(crate) use crate::models::architectures::qwen3::asr::AlignmentUnit;
use crate::models::architectures::qwen3::asr::{
    AsrDecodeCheckpoint as Qwen3AsrDecodeCheckpoint, AsrDecodeState as Qwen3AsrDecodeState,
    AsrDecodeStep as Qwen3AsrDecodeStep, AsrTranscriptionOutput as Qwen3AsrTranscriptionOutput,
    Qwen3AsrAudioBatchRow, Qwen3AsrContextBound, Qwen3AsrHostFeatures, Qwen3AsrModel,
    Qwen3AsrPhysicalStateSpec, Qwen3AsrPreparedAudio,
};
use crate::models::architectures::qwen3::chat::{
    ChatDecodeCheckpoint as Qwen3ChatDecodeCheckpoint, ChatDecodeState as Qwen3ChatDecodeState,
    ChatGenerationOutput, MixedPrefillRow as Qwen3MixedPrefillRow, Qwen3ChatModel,
};
use crate::models::architectures::qwen3::tts::Qwen3TtsModel;
use crate::models::architectures::qwen35::chat::{
    ChatDecodeState as Qwen35ChatDecodeState, Qwen35ChatModel, Qwen35PreparedPrompt,
    Qwen35SharedStepCheckpoint,
};
use crate::models::architectures::qwen36moe::chat::Qwen36MoeChatModel;
use crate::models::architectures::qwen36moe::exec::{
    ChatDecodeState as Qwen36MoeChatDecodeState, Qwen36PreparedPrompt, Qwen36SharedStepCheckpoint,
};
use crate::models::architectures::qwen38::chat::{
    ChatDecodeState as Qwen38ChatDecodeState, Qwen38ChatModel, Qwen38PreparedPrompt,
    Qwen38SharedStepCheckpoint,
};
use crate::models::architectures::qwen4::{
    Qwen4ChatDecodeState, Qwen4ChatModel, Qwen4PreparedPrompt,
};
use crate::models::architectures::sortformer::diarization::{
    SortformerDiarizerModel, SortformerPhysicalStateSpec, SortformerStream,
    SortformerWorkspaceEstimate, SortformerWorkspaceEvent,
};
use crate::models::architectures::vibevoice::asr::{
    VibeVoiceAsrDecodeCheckpoint, VibeVoiceAsrDecodeState, VibeVoiceAsrDecodeStep,
    VibeVoiceAsrGenerationOptions, VibeVoiceAsrHostAudio, VibeVoiceAsrModel,
    VibeVoiceAsrPreparationDecision, VibeVoiceAsrPreparationStageSeal,
    VibeVoiceAsrPreparedArtifact, VibeVoiceAsrPreparedTokenizerSpan,
    VibeVoiceAsrRetainedPrefillBatchRow, VibeVoiceAsrRetainedTokenizerQuantum,
    VibeVoiceAsrTranscriptionOutput,
};
use crate::models::architectures::vibevoice::tts::VibeVoiceTtsModel;
use crate::models::architectures::vibevoice::VibeVoicePhysicalStateSpec;
use crate::models::architectures::voxtral::realtime::model::{
    VoxtralRealtimePreparationBatchGeometry, VoxtralRealtimePreparationBatchRow,
    VoxtralRealtimePreparationGeometry, VoxtralRealtimePreparationMode,
    VoxtralRealtimePreparationStageSeal, VoxtralRealtimePreparedAudio,
    VoxtralRealtimePreparedResourceUsage, VoxtralRealtimeStreamPeakReservation,
};
use crate::models::architectures::voxtral::realtime::{
    VoxtralRealtimeCheckpoint, VoxtralRealtimeDecodeBatchRow, VoxtralRealtimeModel,
    VoxtralRealtimeResourceUsage, VoxtralRealtimeState, VoxtralRealtimeStep,
};
use crate::models::architectures::voxtral::tts::VoxtralTtsModel;
use crate::models::architectures::whisper::asr::{
    AsrTranscriptionOutput as WhisperAsrTranscriptionOutput, WhisperAudioBatchRow,
    WhisperAudioPreparationStageSeal, WhisperDecodeCheckpoint, WhisperDecodeState,
    WhisperHostFeatures, WhisperPreparedWindow, WhisperTerminalTransition, WhisperTurboAsrModel,
    WhisperWindowPreparationBatchGeometry, WhisperWindowPreparationGeometry,
};
use crate::models::architectures::whisper::WhisperPhysicalStateSpec;
use crate::models::shared::attention::physical::PhysicalPagedKvCache;
use crate::models::shared::chat::{ChatGenerationConfig, ChatMessage};
use crate::runtime::{DiarizationConfig, DiarizationResult};

/// ASR loaders also take the engine's Granite overrides (only Granite reads
/// them).
type AsrLoaderFn = fn(
    &Path,
    ModelVariant,
    DeviceProfile,
    &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel>;
type AudioChatLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<NativeAudioChatModel>;
type ChatLoaderFn = fn(
    &Path,
    ModelVariant,
    DeviceProfile,
    &crate::performance::PerformanceConfig,
    crate::catalog::PrefixReuseMode,
) -> Result<NativeChatModel>;
type DiarizationLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<NativeDiarizationModel>;
type VoxtralLoaderFn = fn(
    &Path,
    ModelVariant,
    DeviceProfile,
    crate::catalog::PrefixReuseMode,
) -> Result<VoxtralRealtimeModel>;
type VoxtralTtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<VoxtralTtsModel>;
type ChatterboxTtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<ChatterboxTtsModel>;
type Maya1TtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<Maya1TtsModel>;
type MingTtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<MingTtsModel>;
type Maya2TtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<Maya2TtsModel>;
type VibeVoiceTtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<VibeVoiceTtsModel>;
type FishS2TtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<FishS2TtsModel>;
type Audio8TtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<Audio8TtsModel>;
type FishDrama3TtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<FishDrama3Model>;
type QwenTtsLoaderFn = fn(&Path, ModelVariant, DeviceProfile, usize, &str) -> Result<Qwen3TtsModel>;
type KokoroLoaderFn = fn(&Path, ModelVariant, DeviceProfile) -> Result<KokoroTtsModel>;

pub(crate) const LFM25_AUDIO_ASR_DEFAULT_MAX_NEW_TOKENS: usize = 1024;
const LFM25_AUDIO_ASR_MIN_CHUNK_NEW_TOKENS: usize = 128;
const LFM25_AUDIO_ASR_MAX_CHUNK_NEW_TOKENS: usize = 256;
const LFM25_AUDIO_ASR_TOKENS_PER_SECOND: f32 = 8.0;

struct AsrLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: AsrLoaderFn,
}

struct AudioChatLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: AudioChatLoaderFn,
}

struct ChatLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: ChatLoaderFn,
}

struct DiarizationLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: DiarizationLoaderFn,
}

struct VoxtralLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: VoxtralLoaderFn,
}

struct VoxtralTtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: VoxtralTtsLoaderFn,
}

struct ChatterboxTtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: ChatterboxTtsLoaderFn,
}

struct Maya1TtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: Maya1TtsLoaderFn,
}

struct MingTtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: MingTtsLoaderFn,
}

struct Maya2TtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: Maya2TtsLoaderFn,
}

struct VibeVoiceTtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: VibeVoiceTtsLoaderFn,
}

struct FishS2TtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: FishS2TtsLoaderFn,
}
struct Audio8TtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: Audio8TtsLoaderFn,
}

struct FishDrama3TtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: FishDrama3TtsLoaderFn,
}

struct QwenTtsLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: QwenTtsLoaderFn,
}

struct KokoroLoaderRegistration {
    name: &'static str,
    family: ModelFamily,
    loader: KokoroLoaderFn,
}

fn load_qwen_forced_aligner_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::Qwen3(Qwen3AsrModel::load(
        model_dir, variant, device,
    )?))
}

fn load_qwen_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::Qwen3(Qwen3AsrModel::load(
        model_dir, variant, device,
    )?))
}

fn load_parakeet_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::Parakeet(ParakeetAsrModel::load(
        model_dir, variant, device,
    )?))
}

fn load_nemotron_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::Nemotron(NemotronAsrModel::load(
        model_dir, variant, device,
    )?))
}

fn load_whisper_asr_model(
    model_dir: &Path,
    _variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::WhisperTurbo(WhisperTurboAsrModel::load(
        model_dir, device,
    )?))
}

fn load_vibevoice_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::VibeVoice(VibeVoiceAsrModel::load(
        model_dir, variant, device,
    )?))
}

fn load_granite_speech_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::GraniteSpeech(GraniteSpeechAsrModel::load(
        model_dir, variant, device, granite,
    )?))
}

fn load_granite_speech5_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::GraniteSpeech5(
        GraniteSpeech5AsrModel::load(model_dir, variant, device)?,
    ))
}

fn load_rumble_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::Rumble(RumbleAsrModel::load(
        model_dir, variant, device,
    )?))
}

fn load_cohere_transcribe2_asr_model(
    model_dir: &Path,
    _variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::CohereTranscribe2(
        CohereTranscribe2AsrModel::load(model_dir, device)?,
    ))
}

fn load_nemotron_transcribe_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::NemotronTranscribe(
        crate::models::architectures::nemotron_transcribe::NemotronTranscribeModel::load(
            model_dir,
            Some(variant),
            &device,
        )?,
    ))
}

fn load_sov_transcribe_asr_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _granite: &crate::config::GraniteSpeechOptions,
) -> Result<NativeAsrModel> {
    Ok(NativeAsrModel::SovTranscribe(
        crate::models::architectures::sov_transcribe::SovTranscribeModel::load(
            model_dir,
            Some(variant),
            &device,
        )?,
    ))
}

fn load_qwen_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    Ok(NativeChatModel::Qwen3(Qwen3ChatModel::load(
        model_dir,
        variant,
        device,
        prefix_reuse,
    )?))
}

fn load_qwen3_moe_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    Ok(NativeChatModel::Qwen3(Qwen3ChatModel::load(
        model_dir,
        variant,
        device,
        prefix_reuse,
    )?))
}

fn load_gemma_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    Ok(NativeChatModel::Gemma3(Gemma3ChatModel::load(
        model_dir,
        variant,
        device,
        prefix_reuse,
    )?))
}

fn load_inkling2_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    let mut model = Inkling2ChatModel::load(model_dir, variant, device)?;
    model.set_prefix_caching(prefix_reuse);
    Ok(NativeChatModel::Inkling2(model))
}

fn load_sov_omni_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    let mut model = SovOmniChatModel::load(model_dir, variant, device)?;
    model.set_prefix_caching(prefix_reuse);
    Ok(NativeChatModel::SovOmni(model))
}

fn load_qwen4_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    let mut model = Qwen4ChatModel::load(model_dir, variant, device)?;
    model.set_prefix_caching(prefix_reuse);
    Ok(NativeChatModel::Qwen4(model))
}

fn load_sortformer_diarization_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<NativeDiarizationModel> {
    Ok(NativeDiarizationModel::Sortformer(
        SortformerDiarizerModel::load(model_dir, variant, device)?,
    ))
}

fn load_lfm2_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    _performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    let mut model = Lfm2ChatModel::load(model_dir, variant, device)?;
    model.set_prefix_caching(prefix_reuse);
    Ok(NativeChatModel::Lfm2(model))
}

fn load_qwen35_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    let mut model =
        Qwen35ChatModel::load_with_performance(model_dir, variant, device, performance)?;
    model.set_prefix_caching(prefix_reuse);
    Ok(NativeChatModel::Qwen35(model))
}

fn load_qwen38_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    Ok(NativeChatModel::Qwen38(
        Qwen38ChatModel::load_with_performance(
            model_dir,
            variant,
            device,
            performance,
            prefix_reuse,
        )?,
    ))
}

fn load_qwen35_moe_chat_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    performance: &crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
) -> Result<NativeChatModel> {
    // Hybrid-recurrent prefix reuse is unproven for this family (the DS1
    // catalog cell is excluded), so the mode is deliberately not engaged.
    let backend = BackendKind::from(device.kind);
    Ok(NativeChatModel::Qwen36Moe(
        Qwen36MoeChatModel::load_with_performance(
            model_dir,
            variant,
            device,
            performance,
            prefix_reuse_engages(variant, backend, prefix_reuse),
        )?,
    ))
}

fn load_lfm25_audio_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<NativeAudioChatModel> {
    Ok(NativeAudioChatModel::Lfm25Audio(Lfm25AudioModel::load(
        model_dir, variant, device,
    )?))
}

fn load_lfm3_audio_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<NativeAudioChatModel> {
    Ok(NativeAudioChatModel::Lfm3Audio(Lfm3AudioModel::load(
        model_dir, variant, device,
    )?))
}

fn load_voxtral_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
    prefix_reuse: PrefixReuseMode,
) -> Result<VoxtralRealtimeModel> {
    let prefix_reuse = prefix_reuse_engages(variant, BackendKind::from(device.kind), prefix_reuse);
    VoxtralRealtimeModel::load(model_dir, device, prefix_reuse)
}

fn load_voxtral_tts_model(
    model_dir: &Path,
    _variant: ModelVariant,
    device: DeviceProfile,
) -> Result<VoxtralTtsModel> {
    VoxtralTtsModel::load(model_dir, device)
}

fn load_chatterbox_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<ChatterboxTtsModel> {
    ChatterboxTtsModel::load(model_dir, variant, device)
}

fn load_maya1_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<Maya1TtsModel> {
    Maya1TtsModel::load(model_dir, variant, device)
}

fn load_ming_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<MingTtsModel> {
    MingTtsModel::load(model_dir, variant, device)
}

fn load_maya2_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<Maya2TtsModel> {
    Maya2TtsModel::load(model_dir, variant, device)
}

fn load_vibevoice_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<VibeVoiceTtsModel> {
    VibeVoiceTtsModel::load(model_dir, variant, device)
}

fn load_fish_s2_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<FishS2TtsModel> {
    FishS2TtsModel::load(model_dir, variant, device)
}
fn load_audio8_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<Audio8TtsModel> {
    Audio8TtsModel::load(model_dir, variant, device)
}

/// What a Fish Audio Drama 3 load checks before it reads a weight: the
/// backend's forms run on the device (a CUDA load needs compute capability
/// 8.0 or newer), and a published checkpoint is the pinned one (sizes and
/// the `config.json` hash, never a re-hash of 41.5 GB). It then logs the
/// licence once per load. Test checkpoints (`Synthetic`) have no pinned
/// manifest.
fn prepare_fish_drama3_tts_load(
    model_dir: &Path,
    variant: ModelVariant,
    device: &DeviceProfile,
    policy: crate::models::architectures::fish_drama3::FishDrama3ConfigPolicy,
) -> Result<()> {
    use crate::models::architectures::fish_drama3::{
        artifacts, FishDrama3ConfigPolicy, FishDrama3Residency,
    };
    if device.kind == crate::backends::DeviceKind::Cuda {
        FishDrama3Residency::Cuda.require_supported(&device.device)?;
    }
    if policy == FishDrama3ConfigPolicy::Published {
        artifacts::verify_identity(model_dir)?;
    }
    info!(
        model = %variant,
        license = variant.license_label().unwrap_or("unknown"),
        "{variant} weights: {}",
        variant
            .license_notice()
            .unwrap_or("see the model card for the licence terms")
    );
    Ok(())
}

/// The load options of a Fish Audio Drama 3 load on `device`: the family's
/// defaults with `IZWI_FISH_DRAMA3_DTYPE`, `_MOE_BACKEND` and
/// `_PREFILL_SPAN` over them.
fn fish_drama3_load_options(
    device: &DeviceProfile,
) -> Result<crate::models::architectures::fish_drama3::FishDrama3ModelOptions> {
    use crate::models::architectures::fish_drama3::{FishDrama3ModelOptions, FishDrama3Residency};
    let backend = crate::backends::BackendKind::from(device.kind);
    FishDrama3ModelOptions::from_env(
        FishDrama3Residency::of(&device.device),
        crate::runtime::fish_drama3_capacity::default_prefill_span_rows(backend),
    )
}

/// Loads the published Fish Audio Drama 3 in its backend's residency: CPU
/// (Q8_0 weights, F32 numerics), Metal (raw FP8 and F16 weights, F32
/// residual) or CUDA (raw FP8 and BF16 weights, BF16 residual).
fn load_fish_drama3_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<FishDrama3Model> {
    use crate::models::architectures::fish_drama3::FishDrama3ConfigPolicy;
    // A test build loads a synthetic checkpoint marked for the lifecycle
    // as a test would; a release build has no such path.
    #[cfg(any(test, feature = "test-support"))]
    if crate::models::architectures::fish_drama3::config::lifecycle_policy(model_dir)
        == FishDrama3ConfigPolicy::Synthetic
    {
        return load_synthetic_fish_drama3_tts_model(model_dir, variant, device);
    }
    prepare_fish_drama3_tts_load(
        model_dir,
        variant,
        &device,
        FishDrama3ConfigPolicy::Published,
    )?;
    let options = fish_drama3_load_options(&device)?;
    Ok(
        FishDrama3Model::load(model_dir, &device.device, options)?.with_artifact_fingerprint(
            crate::models::architectures::fish_drama3::artifacts::pinned_fingerprint(),
        ),
    )
}

fn load_qwen_tts_model(
    model_dir: &Path,
    _variant: ModelVariant,
    device: DeviceProfile,
    kv_page_size: usize,
    kv_cache_dtype: &str,
) -> Result<Qwen3TtsModel> {
    Qwen3TtsModel::load(model_dir, device, kv_page_size, kv_cache_dtype)
}

fn load_kokoro_model(
    model_dir: &Path,
    _variant: ModelVariant,
    device: DeviceProfile,
) -> Result<KokoroTtsModel> {
    KokoroTtsModel::load(model_dir, device)
}

const ASR_LOADER_REGISTRY: &[AsrLoaderRegistration] = &[
    AsrLoaderRegistration {
        name: "parakeet_asr",
        family: ModelFamily::ParakeetAsr,
        loader: load_parakeet_asr_model,
    },
    AsrLoaderRegistration {
        name: "nemotron_asr",
        family: ModelFamily::NemotronAsr,
        loader: load_nemotron_asr_model,
    },
    AsrLoaderRegistration {
        name: "whisper_asr",
        family: ModelFamily::WhisperAsr,
        loader: load_whisper_asr_model,
    },
    AsrLoaderRegistration {
        name: "qwen_asr",
        family: ModelFamily::Qwen3Asr,
        loader: load_qwen_asr_model,
    },
    AsrLoaderRegistration {
        name: "qwen_forced_aligner",
        family: ModelFamily::Qwen3ForcedAligner,
        loader: load_qwen_forced_aligner_model,
    },
    AsrLoaderRegistration {
        name: "vibevoice_asr",
        family: ModelFamily::VibeVoiceAsr,
        loader: load_vibevoice_asr_model,
    },
    AsrLoaderRegistration {
        name: "granite_speech_asr",
        family: ModelFamily::GraniteSpeechAsr,
        loader: load_granite_speech_asr_model,
    },
    AsrLoaderRegistration {
        name: "granite_speech5_asr",
        family: ModelFamily::GraniteSpeech5Asr,
        loader: load_granite_speech5_asr_model,
    },
    AsrLoaderRegistration {
        name: "rumble_asr",
        family: ModelFamily::RumbleAsr,
        loader: load_rumble_asr_model,
    },
    AsrLoaderRegistration {
        name: "cohere_transcribe2_asr",
        family: ModelFamily::CohereTranscribe2Asr,
        loader: load_cohere_transcribe2_asr_model,
    },
    AsrLoaderRegistration {
        name: "nemotron_transcribe_asr",
        family: ModelFamily::NemotronTranscribeAsr,
        loader: load_nemotron_transcribe_asr_model,
    },
    AsrLoaderRegistration {
        name: "sov_transcribe_asr",
        family: ModelFamily::SovTranscribeAsr,
        loader: load_sov_transcribe_asr_model,
    },
];

const AUDIO_CHAT_LOADER_REGISTRY: &[AudioChatLoaderRegistration] = &[
    AudioChatLoaderRegistration {
        name: "lfm25_audio",
        family: ModelFamily::Lfm25Audio,
        loader: load_lfm25_audio_model,
    },
    AudioChatLoaderRegistration {
        name: "lfm3_audio",
        family: ModelFamily::Lfm3Audio,
        loader: load_lfm3_audio_model,
    },
];

const CHAT_LOADER_REGISTRY: &[ChatLoaderRegistration] = &[
    ChatLoaderRegistration {
        name: "qwen_chat",
        family: ModelFamily::Qwen3Chat,
        loader: load_qwen_chat_model,
    },
    ChatLoaderRegistration {
        name: "qwen3_moe_chat",
        family: ModelFamily::Qwen3MoeChat,
        loader: load_qwen3_moe_chat_model,
    },
    ChatLoaderRegistration {
        name: "qwen35_chat",
        family: ModelFamily::Qwen35Chat,
        loader: load_qwen35_chat_model,
    },
    ChatLoaderRegistration {
        name: "qwen38_chat",
        family: ModelFamily::Qwen38Chat,
        loader: load_qwen38_chat_model,
    },
    ChatLoaderRegistration {
        name: "qwen35_moe_chat",
        family: ModelFamily::Qwen35MoeChat,
        loader: load_qwen35_moe_chat_model,
    },
    ChatLoaderRegistration {
        name: "inkling2_chat",
        family: ModelFamily::Inkling2Chat,
        loader: load_inkling2_chat_model,
    },
    ChatLoaderRegistration {
        name: "sov_omni_chat",
        family: ModelFamily::SovOmniChat,
        loader: load_sov_omni_chat_model,
    },
    ChatLoaderRegistration {
        name: "qwen4_chat",
        family: ModelFamily::Qwen4Chat,
        loader: load_qwen4_chat_model,
    },
    ChatLoaderRegistration {
        name: "gemma_chat",
        family: ModelFamily::Gemma3Chat,
        loader: load_gemma_chat_model,
    },
    ChatLoaderRegistration {
        name: "lfm2_chat",
        family: ModelFamily::Lfm2Chat,
        loader: load_lfm2_chat_model,
    },
    // LFM3 runs on the same model with its own dialect.
    ChatLoaderRegistration {
        name: "lfm3_chat",
        family: ModelFamily::Lfm3Chat,
        loader: load_lfm2_chat_model,
    },
];

const DIARIZATION_LOADER_REGISTRY: &[DiarizationLoaderRegistration] =
    &[DiarizationLoaderRegistration {
        name: "sortformer_diarization",
        family: ModelFamily::SortformerDiarization,
        loader: load_sortformer_diarization_model,
    }];

const VOXTRAL_LOADER_REGISTRY: &[VoxtralLoaderRegistration] = &[VoxtralLoaderRegistration {
    name: "voxtral_realtime",
    family: ModelFamily::Voxtral,
    loader: load_voxtral_model,
}];

const VOXTRAL_TTS_LOADER_REGISTRY: &[VoxtralTtsLoaderRegistration] =
    &[VoxtralTtsLoaderRegistration {
        name: "voxtral_tts",
        family: ModelFamily::VoxtralTts,
        loader: load_voxtral_tts_model,
    }];

const CHATTERBOX_TTS_LOADER_REGISTRY: &[ChatterboxTtsLoaderRegistration] =
    &[ChatterboxTtsLoaderRegistration {
        name: "chatterbox_tts",
        family: ModelFamily::ChatterboxTts,
        loader: load_chatterbox_tts_model,
    }];

const MAYA1_TTS_LOADER_REGISTRY: &[Maya1TtsLoaderRegistration] = &[Maya1TtsLoaderRegistration {
    name: "maya1_tts",
    family: ModelFamily::Maya1Tts,
    loader: load_maya1_tts_model,
}];

const MING_TTS_LOADER_REGISTRY: &[MingTtsLoaderRegistration] = &[MingTtsLoaderRegistration {
    name: "ming_tts",
    family: ModelFamily::MingTts,
    loader: load_ming_tts_model,
}];

const MAYA2_TTS_LOADER_REGISTRY: &[Maya2TtsLoaderRegistration] = &[Maya2TtsLoaderRegistration {
    name: "maya2_tts",
    family: ModelFamily::Maya2Tts,
    loader: load_maya2_tts_model,
}];

const VIBEVOICE_TTS_LOADER_REGISTRY: &[VibeVoiceTtsLoaderRegistration] =
    &[VibeVoiceTtsLoaderRegistration {
        name: "vibevoice_tts",
        family: ModelFamily::VibeVoiceTts,
        loader: load_vibevoice_tts_model,
    }];

const FISH_S2_TTS_LOADER_REGISTRY: &[FishS2TtsLoaderRegistration] =
    &[FishS2TtsLoaderRegistration {
        name: "fish_s2_tts",
        family: ModelFamily::FishS2Tts,
        loader: load_fish_s2_tts_model,
    }];
const AUDIO8_TTS_LOADER_REGISTRY: &[Audio8TtsLoaderRegistration] =
    &[Audio8TtsLoaderRegistration {
        name: "audio8_tts",
        family: ModelFamily::Audio8Tts,
        loader: load_audio8_tts_model,
    }];

/// A synthetic Fish Audio Drama 3 checkpoint
/// (`fish_drama3::test_support::write_lifecycle_synthetic_model`), loaded as
/// the published loader loads but under the synthetic config policy, with
/// the family's stub codec.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn load_synthetic_fish_drama3_tts_model(
    model_dir: &Path,
    variant: ModelVariant,
    device: DeviceProfile,
) -> Result<FishDrama3Model> {
    use crate::models::architectures::fish_drama3::test_support::StubCodec;
    use crate::models::architectures::fish_drama3::{
        FishDrama3ConfigPolicy, FishDrama3ModelOptions,
    };
    prepare_fish_drama3_tts_load(
        model_dir,
        variant,
        &device,
        FishDrama3ConfigPolicy::Synthetic,
    )?;
    let config = std::fs::read(model_dir.join("config.json"))?;
    Ok(FishDrama3Model::load_with_codec(
        model_dir,
        &device.device,
        FishDrama3ModelOptions {
            config_policy: FishDrama3ConfigPolicy::Synthetic,
            ..fish_drama3_load_options(&device)?
        },
        Arc::new(StubCodec),
    )?
    .with_artifact_fingerprint(format!(
        "synthetic-{}",
        hex::encode(<sha2::Sha256 as sha2::Digest>::digest(config))
    )))
}

const FISH_DRAMA3_TTS_LOADER_REGISTRY: &[FishDrama3TtsLoaderRegistration] =
    &[FishDrama3TtsLoaderRegistration {
        name: "fish_drama3_tts",
        family: ModelFamily::FishDrama3Tts,
        loader: load_fish_drama3_tts_model,
    }];

const QWEN_TTS_LOADER_REGISTRY: &[QwenTtsLoaderRegistration] = &[QwenTtsLoaderRegistration {
    name: "qwen3_tts",
    family: ModelFamily::Qwen3Tts,
    loader: load_qwen_tts_model,
}];

const KOKORO_LOADER_REGISTRY: &[KokoroLoaderRegistration] = &[KokoroLoaderRegistration {
    name: "kokoro_tts",
    family: ModelFamily::KokoroTts,
    loader: load_kokoro_model,
}];

fn resolve_asr_loader_registration(
    variant: ModelVariant,
) -> Option<&'static AsrLoaderRegistration> {
    let family = match variant.family() {
        ModelFamily::Qwen3Asr => ModelFamily::Qwen3Asr,
        ModelFamily::Qwen3ForcedAligner => ModelFamily::Qwen3ForcedAligner,
        ModelFamily::ParakeetAsr => ModelFamily::ParakeetAsr,
        ModelFamily::NemotronAsr => ModelFamily::NemotronAsr,
        ModelFamily::WhisperAsr => ModelFamily::WhisperAsr,
        ModelFamily::VibeVoiceAsr => ModelFamily::VibeVoiceAsr,
        ModelFamily::GraniteSpeechAsr => ModelFamily::GraniteSpeechAsr,
        ModelFamily::GraniteSpeech5Asr => ModelFamily::GraniteSpeech5Asr,
        ModelFamily::RumbleAsr => ModelFamily::RumbleAsr,
        ModelFamily::CohereTranscribe2Asr => ModelFamily::CohereTranscribe2Asr,
        ModelFamily::NemotronTranscribeAsr => ModelFamily::NemotronTranscribeAsr,
        ModelFamily::SovTranscribeAsr => ModelFamily::SovTranscribeAsr,
        _ => return None,
    };

    ASR_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_chat_loader_registration(
    variant: ModelVariant,
) -> Option<&'static ChatLoaderRegistration> {
    let family = variant.family();
    CHAT_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_audio_chat_loader_registration(
    variant: ModelVariant,
) -> Option<&'static AudioChatLoaderRegistration> {
    let family = variant.family();
    AUDIO_CHAT_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_diarization_loader_registration(
    variant: ModelVariant,
) -> Option<&'static DiarizationLoaderRegistration> {
    let family = variant.family();
    DIARIZATION_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_voxtral_loader_registration(
    variant: ModelVariant,
) -> Option<&'static VoxtralLoaderRegistration> {
    let family = variant.family();
    VOXTRAL_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_voxtral_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static VoxtralTtsLoaderRegistration> {
    let family = variant.family();
    VOXTRAL_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_chatterbox_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static ChatterboxTtsLoaderRegistration> {
    let family = variant.family();
    CHATTERBOX_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_maya1_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static Maya1TtsLoaderRegistration> {
    let family = variant.family();
    MAYA1_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_ming_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static MingTtsLoaderRegistration> {
    let family = variant.family();
    MING_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_maya2_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static Maya2TtsLoaderRegistration> {
    let family = variant.family();
    MAYA2_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_vibevoice_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static VibeVoiceTtsLoaderRegistration> {
    let family = variant.family();
    VIBEVOICE_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_fish_s2_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static FishS2TtsLoaderRegistration> {
    let family = variant.family();
    FISH_S2_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}
fn resolve_audio8_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static Audio8TtsLoaderRegistration> {
    let family = variant.family();
    AUDIO8_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_fish_drama3_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static FishDrama3TtsLoaderRegistration> {
    let family = variant.family();
    FISH_DRAMA3_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_qwen_tts_loader_registration(
    variant: ModelVariant,
) -> Option<&'static QwenTtsLoaderRegistration> {
    let family = variant.family();
    QWEN_TTS_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

fn resolve_kokoro_loader_registration(
    variant: ModelVariant,
) -> Option<&'static KokoroLoaderRegistration> {
    let family = variant.family();
    KOKORO_LOADER_REGISTRY
        .iter()
        .find(|registration| registration.family == family)
}

pub enum NativeAsrModel {
    Qwen3(Qwen3AsrModel),
    Parakeet(ParakeetAsrModel),
    Nemotron(NemotronAsrModel),
    WhisperTurbo(WhisperTurboAsrModel),
    VibeVoice(VibeVoiceAsrModel),
    GraniteSpeech(GraniteSpeechAsrModel),
    GraniteSpeech5(GraniteSpeech5AsrModel),
    Rumble(RumbleAsrModel),
    /// Cohere Transcribe 2: one atomic invocation per piece of up to 35 s,
    /// decoder self-attention on leased pages.
    CohereTranscribe2(CohereTranscribe2AsrModel),
    /// Nemotron 3.5 Transcribe: retained continuous rows (its own state
    /// contract and row handler), never the scalar transcribe paths.
    NemotronTranscribe(crate::models::architectures::nemotron_transcribe::NemotronTranscribeModel),
    /// SOV-Transcribe-1: retained continuous rows (its own state contract
    /// and row handler), never the scalar transcribe paths. CUDA only.
    SovTranscribe(crate::models::architectures::sov_transcribe::SovTranscribeModel),
}

pub(crate) fn reject_foreign_whisper_prefill(
    cross_runtime: Arc<RetainedStaticAttentionRuntimeV2>,
    cross_sequence: RetainedStaticAttentionSequenceId,
) -> Result<NativeAsrDecodeState> {
    cross_runtime.release_sequence(cross_sequence)?;
    Err(Error::InvalidInput(
        "prepared Whisper window was supplied to another ASR model".into(),
    ))
}

pub(crate) fn reject_foreign_cohere_transcribe2_prefill(
    cross_runtime: Arc<RetainedStaticAttentionRuntimeV2>,
    cross_sequence: RetainedStaticAttentionSequenceId,
) -> Result<NativeAsrDecodeState> {
    cross_runtime.release_sequence(cross_sequence)?;
    Err(Error::InvalidInput(
        "prepared Cohere Transcribe 2 window was supplied to another ASR model".into(),
    ))
}

impl InferenceStateContractProvider for NativeAsrModel {
    fn inference_state_contract(&self) -> Result<InferenceStateCapability> {
        match self {
            Self::Qwen3(model) => model.inference_state_contract(),
            Self::Parakeet(_)
            | Self::Nemotron(_)
            | Self::WhisperTurbo(_)
            | Self::VibeVoice(_)
            | Self::GraniteSpeech(_)
            | Self::GraniteSpeech5(_)
            | Self::Rumble(_)
            | Self::CohereTranscribe2(_)
            | Self::NemotronTranscribe(_)
            | Self::SovTranscribe(_) => Ok(InferenceStateCapability::Stateless),
        }
    }
}

pub enum NativeAudioChatModel {
    Lfm25Audio(Lfm25AudioModel),
    Lfm3Audio(Lfm3AudioModel),
}

#[derive(Debug, Clone)]
pub struct NativeAudioChatGeneration {
    pub text: String,
    pub prompt_tokens: usize,
    pub tokens_generated: usize,
    pub audio_frames_generated: usize,
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub diagnostics: Option<serde_json::Value>,
}

#[allow(private_interfaces)]
pub enum NativeAsrDecodeState {
    Qwen3(Qwen3AsrDecodeState),
    Whisper(WhisperDecodeState),
    VibeVoice(VibeVoiceAsrDecodeState),
    GraniteSpeech(GraniteSpeechDecodeState),
    GraniteSpeech5(GraniteSpeech5DecodeState),
    Rumble(RumbleDecodeState),
    CohereTranscribe2(CohereTranscribe2DecodeState),
    Nemotron(NemotronStreamingState),
}

pub(crate) enum NativeAsrDecodeCheckpoint {
    Qwen3(Qwen3AsrDecodeCheckpoint),
    Whisper(WhisperDecodeCheckpoint),
    VibeVoice(VibeVoiceAsrDecodeCheckpoint),
    GraniteSpeech(GraniteSpeechDecodeCheckpoint),
    GraniteSpeech5(GraniteSpeech5DecodeCheckpoint),
    Rumble(RumbleDecodeCheckpoint),
    CohereTranscribe2(CohereTranscribe2DecodeCheckpoint),
}

impl NativeAsrDecodeState {
    /// The family's own diagnostics for a row that ends on the retained
    /// route, where it publishes any.
    pub(crate) fn retained_terminal_diagnostics(&self) -> Option<serde_json::Value> {
        match self {
            Self::Qwen3(state) => Some(state.retained_terminal_diagnostics()),
            Self::VibeVoice(state) => Some(state.retained_terminal_diagnostics()),
            Self::Rumble(state) => Some(state.retained_terminal_diagnostics()),
            _ => None,
        }
    }

    pub(crate) fn vibevoice_prepared_artifact(&self) -> Option<Arc<VibeVoiceAsrPreparedArtifact>> {
        match self {
            Self::VibeVoice(state) => state.prepared_artifact(),
            _ => None,
        }
    }

    pub(crate) fn uses_managed_qwen3_kv(&self) -> bool {
        match self {
            Self::Qwen3(state) => state.uses_managed_kv(),
            Self::Whisper(state) => state.uses_managed_kv(),
            Self::VibeVoice(_) => true,
            Self::GraniteSpeech(state) => state.uses_managed_kv(),
            Self::GraniteSpeech5(state) => state.uses_managed_kv(),
            Self::Rumble(state) => state.uses_managed_kv(),
            Self::CohereTranscribe2(_) => true,
            Self::Nemotron(_) => false,
        }
    }

    pub(crate) fn take_managed_write_completions(
        &mut self,
    ) -> Vec<Arc<crate::backends::kv::KvWriteBatchCompletion>> {
        match self {
            Self::Qwen3(state) => state.take_managed_write_completions(),
            Self::Whisper(state) => state.take_managed_write_completions(),
            Self::VibeVoice(state) => state.take_managed_write_completions(),
            Self::GraniteSpeech(state) => state.take_managed_write_completions(),
            Self::GraniteSpeech5(state) => state.take_managed_write_completions(),
            Self::Rumble(state) => state.take_managed_write_completions(),
            Self::CohereTranscribe2(state) => state.take_managed_write_completions(),
            Self::Nemotron(_) => Vec::new(),
        }
    }

    pub(crate) fn sequence_position(&self) -> Option<usize> {
        match self {
            Self::Qwen3(state) => Some(state.sequence_position()),
            Self::Whisper(state) => Some(state.self_context_len()),
            Self::VibeVoice(state) => Some(state.sequence_position()),
            Self::GraniteSpeech(state) => Some(state.sequence_position()),
            Self::GraniteSpeech5(state) => Some(state.sequence_position()),
            Self::Rumble(state) => Some(state.sequence_position()),
            Self::CohereTranscribe2(state) => Some(state.self_context_len()),
            Self::Nemotron(_) => None,
        }
    }

    pub(crate) fn begin_managed_quantum(
        &mut self,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeCheckpoint> {
        match self {
            Self::Qwen3(state) => state
                .begin_managed_quantum(cache)
                .map(NativeAsrDecodeCheckpoint::Qwen3),
            Self::Whisper(state) => state
                .begin_managed_quantum(cache)
                .map(NativeAsrDecodeCheckpoint::Whisper),
            Self::VibeVoice(state) => state
                .begin_managed_quantum(cache)
                .map(NativeAsrDecodeCheckpoint::VibeVoice),
            Self::GraniteSpeech(state) => state
                .begin_managed_quantum(cache)
                .map(NativeAsrDecodeCheckpoint::GraniteSpeech),
            Self::GraniteSpeech5(state) => state
                .begin_managed_quantum(cache)
                .map(NativeAsrDecodeCheckpoint::GraniteSpeech5),
            Self::Rumble(state) => state
                .begin_managed_quantum(cache)
                .map(NativeAsrDecodeCheckpoint::Rumble),
            Self::CohereTranscribe2(state) => state
                .begin_managed_quantum(cache)
                .map(NativeAsrDecodeCheckpoint::CohereTranscribe2),
            Self::Nemotron(_) => Err(Error::InvalidInput(
                "managed Qwen3 KV cache was supplied to a non-Qwen3 ASR state".to_string(),
            )),
        }
    }

    pub(crate) fn begin_whisper_managed_generation(
        &mut self,
        cache: PhysicalPagedKvCache,
        new_generation: crate::engine::ManagedSessionGeneration,
    ) -> Result<NativeAsrDecodeCheckpoint> {
        let new_generation = new_generation.get();
        let expected_generation = new_generation.checked_sub(1).ok_or_else(|| {
            Error::InferenceError(
                "Whisper managed restart received an invalid zero session generation".into(),
            )
        })?;
        match self {
            Self::Whisper(state) => state
                .begin_managed_generation(cache, expected_generation, new_generation)
                .map(NativeAsrDecodeCheckpoint::Whisper),
            Self::Qwen3(_)
            | Self::VibeVoice(_)
            | Self::GraniteSpeech(_)
            | Self::GraniteSpeech5(_)
            | Self::Rumble(_)
            | Self::CohereTranscribe2(_)
            | Self::Nemotron(_) => Err(Error::InvalidInput(
                "Whisper managed generation was supplied to another ASR state".into(),
            )),
        }
    }

    pub(crate) fn rollback_managed_quantum(
        &mut self,
        checkpoint: NativeAsrDecodeCheckpoint,
    ) -> Result<()> {
        match (self, checkpoint) {
            (Self::Qwen3(state), NativeAsrDecodeCheckpoint::Qwen3(checkpoint)) => {
                state.rollback_managed_quantum(checkpoint);
                Ok(())
            }
            (Self::Whisper(state), NativeAsrDecodeCheckpoint::Whisper(mut checkpoint)) => {
                state.rollback_managed_quantum(&mut checkpoint)
            }
            (Self::VibeVoice(state), NativeAsrDecodeCheckpoint::VibeVoice(mut checkpoint)) => {
                state.rollback_managed_quantum(&mut checkpoint)
            }
            (
                Self::GraniteSpeech(state),
                NativeAsrDecodeCheckpoint::GraniteSpeech(mut checkpoint),
            ) => state.rollback_managed_quantum(&mut checkpoint),
            (
                Self::GraniteSpeech5(state),
                NativeAsrDecodeCheckpoint::GraniteSpeech5(mut checkpoint),
            ) => state.rollback_managed_quantum(&mut checkpoint),
            (Self::Rumble(state), NativeAsrDecodeCheckpoint::Rumble(mut checkpoint)) => {
                state.rollback_managed_quantum(&mut checkpoint)
            }
            (
                Self::CohereTranscribe2(state),
                NativeAsrDecodeCheckpoint::CohereTranscribe2(mut checkpoint),
            ) => state.rollback_managed_quantum(&mut checkpoint),
            _ => Err(Error::InvalidInput(
                "ASR managed checkpoint was supplied to a different decoder state".to_string(),
            )),
        }
    }

    pub(crate) fn commit_managed_quantum(
        &mut self,
        checkpoint: NativeAsrDecodeCheckpoint,
    ) -> Result<()> {
        match (self, checkpoint) {
            (Self::Whisper(state), NativeAsrDecodeCheckpoint::Whisper(mut checkpoint)) => {
                state.commit_managed_quantum(&mut checkpoint)
            }
            (Self::VibeVoice(state), NativeAsrDecodeCheckpoint::VibeVoice(mut checkpoint)) => {
                state.commit_managed_quantum(&mut checkpoint)
            }
            (
                Self::GraniteSpeech(state),
                NativeAsrDecodeCheckpoint::GraniteSpeech(mut checkpoint),
            ) => state.commit_managed_quantum(&mut checkpoint),
            (
                Self::GraniteSpeech5(state),
                NativeAsrDecodeCheckpoint::GraniteSpeech5(mut checkpoint),
            ) => state.commit_managed_quantum(&mut checkpoint),
            (Self::Rumble(state), NativeAsrDecodeCheckpoint::Rumble(mut checkpoint)) => {
                state.commit_managed_quantum(&mut checkpoint)
            }
            (
                Self::CohereTranscribe2(state),
                NativeAsrDecodeCheckpoint::CohereTranscribe2(mut checkpoint),
            ) => state.commit_managed_quantum(&mut checkpoint),
            (Self::Qwen3(_), NativeAsrDecodeCheckpoint::Qwen3(_)) => Ok(()),
            _ => Err(Error::InvalidInput(
                "ASR managed checkpoint does not match its decoder state".into(),
            )),
        }
    }

    pub(crate) fn bind_qwen3_tensor_sequence(&mut self, sequence: u64) -> Result<()> {
        match self {
            Self::Qwen3(state) => state.bind_tensor_sequence(sequence),
            Self::Whisper(_)
            | Self::VibeVoice(_)
            | Self::GraniteSpeech(_)
            | Self::GraniteSpeech5(_)
            | Self::Rumble(_)
            | Self::CohereTranscribe2(_)
            | Self::Nemotron(_) => Err(Error::InvalidInput(
                "Qwen3 ASR tensor-state reservation was supplied to a non-Qwen3 state".to_string(),
            )),
        }
    }

    pub(crate) fn restore_qwen3_prepared_tensor_state(
        &mut self,
        arena: &crate::backends::state::TensorStateArena,
    ) -> Result<()> {
        match self {
            Self::Qwen3(state) => state.restore_prepared_tensor_state(arena),
            Self::Whisper(_)
            | Self::VibeVoice(_)
            | Self::GraniteSpeech(_)
            | Self::GraniteSpeech5(_)
            | Self::Rumble(_)
            | Self::CohereTranscribe2(_)
            | Self::Nemotron(_) => Err(Error::InvalidInput(
                "Qwen3 ASR tensor-state arena was supplied to a non-Qwen3 state".to_string(),
            )),
        }
    }

    pub(crate) fn stage_qwen3_prepared_tensor_state(
        &mut self,
        arena: &crate::backends::state::TensorStateArena,
        transaction: u64,
    ) -> Result<()> {
        match self {
            Self::Qwen3(state) => state.stage_prepared_tensor_state(arena, transaction),
            Self::Whisper(_)
            | Self::VibeVoice(_)
            | Self::GraniteSpeech(_)
            | Self::GraniteSpeech5(_)
            | Self::Rumble(_)
            | Self::CohereTranscribe2(_)
            | Self::Nemotron(_) => Err(Error::InvalidInput(
                "Qwen3 ASR tensor-state arena was supplied to a non-Qwen3 state".to_string(),
            )),
        }
    }

    pub(crate) fn prefill_progress(&self) -> Option<usize> {
        match self {
            Self::Qwen3(state) => Some(state.prefill_progress()),
            Self::Whisper(state) => Some(state.prefill_progress()),
            Self::VibeVoice(state) => Some(state.prefill_progress()),
            Self::GraniteSpeech(state) => Some(state.prefill_progress()),
            Self::GraniteSpeech5(state) => Some(state.prefill_progress()),
            Self::Rumble(state) => Some(state.prefill_progress()),
            Self::CohereTranscribe2(state) => Some(state.prefill_progress()),
            Self::Nemotron(_) => None,
        }
    }

    pub(crate) fn prefill_token_count(&self) -> Option<usize> {
        match self {
            Self::Qwen3(state) => Some(state.prefill_token_count()),
            Self::Whisper(state) => Some(state.prefill_token_count()),
            Self::VibeVoice(state) => Some(state.prefill_token_count()),
            Self::GraniteSpeech(state) => Some(state.prefill_token_count()),
            Self::GraniteSpeech5(state) => Some(state.prefill_token_count()),
            Self::Rumble(state) => Some(state.prefill_token_count()),
            Self::CohereTranscribe2(state) => Some(state.prefill_token_count()),
            Self::Nemotron(_) => None,
        }
    }

    pub(crate) fn take_staged_asr_decode_step(&mut self) -> Option<NativeAsrDecodeStep> {
        match self {
            Self::VibeVoice(state) => {
                state
                    .take_staged_decode_step()
                    .map(|step| NativeAsrDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        finished: step.finished,
                    })
            }
            Self::Qwen3(_)
            | Self::Whisper(_)
            | Self::GraniteSpeech(_)
            | Self::GraniteSpeech5(_)
            | Self::Rumble(_)
            | Self::CohereTranscribe2(_)
            | Self::Nemotron(_) => None,
        }
    }
}

pub enum NativeAsrRealtimeState {
    Nemotron(NemotronStreamingState),
}

fn native_realtime_events(events: Vec<NemotronRealtimeStreamEvent>) -> Vec<NativeAsrRealtimeEvent> {
    events
        .into_iter()
        .map(|event| NativeAsrRealtimeEvent {
            delta: event.delta,
            text: event.text,
            is_final: event.is_final,
            chunk_index: event.chunk_index,
        })
        .collect()
}

impl NativeAsrRealtimeState {
    pub fn resource_usage(&self) -> Option<(u64, u64)> {
        match self {
            Self::Nemotron(state) => {
                let usage = state.session_resource_usage()?;
                Some((usage.host_bytes, usage.tensor_bytes))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAsrRealtimeResourceReservation {
    Nemotron(NemotronRealtimeResourceReservation),
}

impl NativeAsrRealtimeResourceReservation {
    pub fn max_samples(self) -> usize {
        match self {
            Self::Nemotron(reservation) => reservation.max_samples,
        }
    }

    pub fn host_bytes(self) -> u64 {
        match self {
            Self::Nemotron(reservation) => reservation.host_bytes,
        }
    }

    pub fn tensor_bytes(self) -> u64 {
        match self {
            Self::Nemotron(reservation) => reservation.tensor_bytes,
        }
    }
}

pub enum NativeDiarizationModel {
    Sortformer(SortformerDiarizerModel),
}

#[derive(Debug, Clone)]
pub struct NativeAsrDecodeStep {
    pub delta: String,
    pub text: String,
    pub tokens_generated: usize,
    pub finished: bool,
}

#[derive(Debug, Clone)]
pub struct NativeAsrRealtimeEvent {
    pub delta: String,
    pub text: String,
    pub is_final: bool,
    pub chunk_index: usize,
}

/// Audio one ASR invocation may cover for a request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AsrInvocationWindow {
    /// The model's window; `None` when the model sets none.
    pub(crate) max_audio_seconds: Option<f32>,
    /// Cap on a planned chunk, below the window.
    pub(crate) max_chunk_seconds: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAsrGenerationOptions {
    pub max_new_tokens: usize,
    pub stop_token_ids: Vec<u32>,
    pub stop_sequences: Vec<String>,
}

impl Default for NativeAsrGenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 768,
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NativeAsrTranscription {
    pub text: String,
    pub language: Option<String>,
    pub diagnostics: Option<serde_json::Value>,
}

fn vibevoice_asr_options(options: NativeAsrGenerationOptions) -> VibeVoiceAsrGenerationOptions {
    VibeVoiceAsrGenerationOptions {
        max_new_tokens: options.max_new_tokens,
        stop_token_ids: options.stop_token_ids,
        stop_sequences: options.stop_sequences,
    }
}

fn granite_speech_asr_options(
    options: NativeAsrGenerationOptions,
) -> GraniteSpeechAsrGenerationOptions {
    GraniteSpeechAsrGenerationOptions {
        max_new_tokens: options.max_new_tokens,
        stop_token_ids: options.stop_token_ids,
        stop_sequences: options.stop_sequences,
    }
}

impl NativeAsrModel {
    /// The CUDA decode graphs of the Qwen3 trunk (Qwen3-ASR, VibeVoice-ASR
    /// and Rumble) and the Whisper and Cohere Transcribe 2 decoders, `None`
    /// for every other family.
    pub(crate) fn decode_graph_diagnostics(&self) -> Option<serde_json::Value> {
        match self {
            Self::Qwen3(model) => Some(model.decode_graph_diagnostics()),
            Self::VibeVoice(model) => Some(model.decode_graph_diagnostics()),
            Self::WhisperTurbo(model) => Some(model.decode_graph_diagnostics()),
            Self::Rumble(model) => Some(model.decode_graph_diagnostics()),
            Self::CohereTranscribe2(model) => Some(model.decoder().decode_graph_diagnostics()),
            _ => None,
        }
    }

    /// Encodes Granite Speech prompt rows whose audio features a host worker
    /// computed.
    pub(crate) fn prepare_granite_speech_prompt_artifact_batch_from_features(
        &self,
        rows: Vec<GraniteSpeechFeatureRow<'_>>,
    ) -> Result<Vec<Arc<GraniteSpeechPreparedPromptArtifact>>> {
        match self {
            Self::GraniteSpeech(model) => model.prepare_prompt_artifact_batch_from_features(rows),
            _ => Err(Error::InvalidInput(
                "Granite Speech batch preparation was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn prepare_granite_speech_prompt_artifact_batch(
        &self,
        rows: &[GraniteSpeechPreparationBatchRow<'_>],
    ) -> Result<Vec<Arc<GraniteSpeechPreparedPromptArtifact>>> {
        match self {
            Self::GraniteSpeech(model) => model.prepare_prompt_artifact_batch(rows),
            _ => Err(Error::InvalidInput(
                "Granite Speech batch preparation was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn granite_speech_preparation_batch_geometry(
        &self,
        rows: &[GraniteSpeechPreparedGeometry],
    ) -> Result<GraniteSpeechPreparationBatchGeometry> {
        match self {
            Self::GraniteSpeech(model) => model.preparation_batch_geometry(rows),
            _ => Err(Error::InvalidInput(
                "Granite Speech batch geometry was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn granite_speech_preparation_row_cost_for_batch(
        &self,
        index: usize,
        rows: &[GraniteSpeechPreparedGeometry],
        batch: GraniteSpeechPreparationBatchGeometry,
    ) -> Result<WorkCost> {
        match self {
            Self::GraniteSpeech(model) => model.preparation_row_cost_for_batch(index, rows, batch),
            _ => Err(Error::InvalidInput(
                "Granite Speech batch cost was requested from another ASR model".into(),
            )),
        }
    }

    /// Encodes Granite Speech 5.0 rows whose audio features a host worker
    /// computed.
    pub(crate) fn prepare_granite_speech5_prompt_artifact_batch_from_features(
        &self,
        rows: Vec<GraniteSpeech5FeatureRow<'_>>,
    ) -> Result<Vec<Arc<GraniteSpeech5PreparedPromptArtifact>>> {
        match self {
            Self::GraniteSpeech5(model) => model.prepare_prompt_artifact_batch_from_features(rows),
            _ => Err(Error::InvalidInput(
                "Granite Speech 5.0 batch preparation was supplied to another ASR model".into(),
            )),
        }
    }

    /// One Granite Speech 5.0 request's audio features, computed on the
    /// host, and the retained geometry they give.
    pub(crate) fn granite_speech5_retained_preparation_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
        request: &GraniteSpeech5RequestOptions,
    ) -> Result<(GraniteSpeech5AudioFeatures, GraniteSpeech5PreparedGeometry)> {
        match self {
            Self::GraniteSpeech5(model) => {
                model.retained_preparation_features(audio, sample_rate, request)
            }
            _ => Err(Error::InvalidInput(
                "Granite Speech 5.0 features were requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn prepare_granite_speech5_prompt_artifact_batch(
        &self,
        rows: &[GraniteSpeech5PreparationBatchRow<'_>],
    ) -> Result<Vec<Arc<GraniteSpeech5PreparedPromptArtifact>>> {
        match self {
            Self::GraniteSpeech5(model) => model.prepare_prompt_artifact_batch(rows),
            _ => Err(Error::InvalidInput(
                "Granite Speech 5.0 batch preparation was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn granite_speech5_retained_preparation_geometry(
        &self,
        audio: &[f32],
        sample_rate: u32,
        request: &GraniteSpeech5RequestOptions,
    ) -> Result<GraniteSpeech5PreparedGeometry> {
        match self {
            Self::GraniteSpeech5(model) => {
                model.retained_preparation_geometry(audio, sample_rate, request)
            }
            _ => Err(Error::InvalidInput(
                "Granite Speech 5.0 preparation geometry was requested from another ASR model"
                    .into(),
            )),
        }
    }

    pub(crate) fn granite_speech5_preparation_batch_geometry(
        &self,
        rows: &[GraniteSpeech5PreparedGeometry],
    ) -> Result<GraniteSpeech5PreparationBatchGeometry> {
        match self {
            Self::GraniteSpeech5(model) => model.preparation_batch_geometry(rows),
            _ => Err(Error::InvalidInput(
                "Granite Speech 5.0 batch geometry was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn granite_speech5_preparation_row_cost_for_batch(
        &self,
        index: usize,
        rows: &[GraniteSpeech5PreparedGeometry],
        batch: GraniteSpeech5PreparationBatchGeometry,
    ) -> Result<WorkCost> {
        match self {
            Self::GraniteSpeech5(model) => model.preparation_row_cost_for_batch(index, rows, batch),
            _ => Err(Error::InvalidInput(
                "Granite Speech 5.0 batch cost was requested from another ASR model".into(),
            )),
        }
    }

    /// Resamples and turns one Qwen3-ASR request's audio into its log-mel on
    /// the host.
    pub(crate) fn prepare_qwen3_host_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<Qwen3AsrHostFeatures> {
        match self {
            Self::Qwen3(model) => model.prepare_host_features(audio, sample_rate),
            _ => Err(Error::InvalidInput(
                "Qwen3 ASR features were requested from another ASR model".to_string(),
            )),
        }
    }

    /// Runs the Qwen3-ASR audio tower over host-computed features.
    pub(crate) fn prepare_qwen3_audio_tower_from_features(
        &self,
        rows: &[&Qwen3AsrHostFeatures],
    ) -> Result<Vec<Qwen3AsrPreparedAudio>> {
        match self {
            Self::Qwen3(model) => model.prepare_audio_tower_from_features(rows),
            _ => Err(Error::InvalidInput(
                "Qwen3 ASR audio-tower preparation was supplied to another ASR model".to_string(),
            )),
        }
    }

    pub(crate) fn prepare_qwen3_audio_tower_batch(
        &self,
        rows: &[Qwen3AsrAudioBatchRow<'_>],
    ) -> Result<Vec<Qwen3AsrPreparedAudio>> {
        match self {
            Self::Qwen3(model) => model.prepare_audio_tower_batch(rows),
            _ => Err(Error::InvalidInput(
                "Qwen3 ASR audio-tower preparation was supplied to another ASR model".to_string(),
            )),
        }
    }

    pub(crate) fn whisper_window_preparation_geometry(
        &self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<WhisperWindowPreparationGeometry> {
        match self {
            Self::WhisperTurbo(model) => model.window_preparation_geometry(audio, sample_rate),
            _ => Err(Error::InvalidInput(
                "Whisper window geometry was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn whisper_window_preparation_stage_seal(
        &self,
        backend: crate::backends::BackendKind,
        width: usize,
    ) -> Result<WhisperAudioPreparationStageSeal> {
        match self {
            Self::WhisperTurbo(model) => model.window_preparation_stage_seal(backend, width),
            _ => Err(Error::InvalidInput(
                "Whisper preparation seal was requested from another ASR model".into(),
            )),
        }
    }

    /// Trims, resamples and turns one Whisper request's audio into its
    /// window's log-mel on the host.
    pub(crate) fn prepare_whisper_host_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<WhisperHostFeatures> {
        match self {
            Self::WhisperTurbo(model) => model.prepare_host_features(audio, sample_rate),
            _ => Err(Error::InvalidInput(
                "Whisper features were requested from another ASR model".into(),
            )),
        }
    }

    /// Encodes Whisper windows whose log-mel a host worker computed.
    pub(crate) fn prepare_whisper_window_batch_from_features(
        &self,
        rows: &[&WhisperHostFeatures],
    ) -> Result<Vec<WhisperPreparedWindow>> {
        match self {
            Self::WhisperTurbo(model) => model.prepare_window_batch_from_features(rows),
            _ => Err(Error::InvalidInput(
                "Whisper window preparation was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn prepare_whisper_window_batch(
        &self,
        rows: &[WhisperAudioBatchRow<'_>],
    ) -> Result<Vec<WhisperPreparedWindow>> {
        match self {
            Self::WhisperTurbo(model) => model.prepare_window_batch(rows),
            _ => Err(Error::InvalidInput(
                "Whisper window preparation was supplied to another ASR model".into(),
            )),
        }
    }

    /// Resamples and turns one Parakeet request's audio into its log-mel on
    /// the host.
    pub(crate) fn prepare_parakeet_host_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<ParakeetHostFeatures> {
        match self {
            Self::Parakeet(model) => model.prepare_host_features(audio, sample_rate),
            _ => Err(Error::InvalidInput(
                "Parakeet features were requested from another ASR model".into(),
            )),
        }
    }

    /// Continues one long Parakeet row's encode; see
    /// [`ParakeetAsrModel::encode_host_features_in_parts`].
    pub(crate) fn encode_parakeet_row_in_parts(
        &self,
        row: &ParakeetEncoderBatchRow<'_>,
        encode: &mut ParakeetWindowedEncode,
        pause: &dyn Fn() -> bool,
    ) -> Result<Option<ParakeetPreparedEncoderArtifact>> {
        match self {
            Self::Parakeet(model) => model.encode_host_features_in_parts(
                row.features,
                row.language,
                row.checkpoint,
                encode,
                pause,
            ),
            _ => Err(Error::InvalidInput(
                "Parakeet encoder rows were supplied to another ASR model".into(),
            )),
        }
    }

    /// Encodes one Parakeet preparation batch; see
    /// [`ParakeetAsrModel::prepare_retained_encoder_batch`].
    pub(crate) fn prepare_parakeet_encoder_batch(
        &self,
        rows: &[ParakeetEncoderBatchRow<'_>],
    ) -> Result<Vec<Result<ParakeetPreparedEncoderArtifact>>> {
        match self {
            Self::Parakeet(model) => model.prepare_retained_encoder_batch(rows),
            _ => Err(Error::InvalidInput(
                "Parakeet encoder rows were supplied to another ASR model".into(),
            )),
        }
    }

    /// Resolves one Nemotron request's prompt and turns its audio into its
    /// log-mel on the host.
    pub(crate) fn prepare_nemotron_host_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<NemotronHostFeatures> {
        match self {
            Self::Nemotron(model) => {
                model.prepare_host_features(audio, sample_rate, language, prompt)
            }
            _ => Err(Error::InvalidInput(
                "Nemotron features were requested from another ASR model".into(),
            )),
        }
    }

    /// Encodes one Nemotron preparation batch; see
    /// [`NemotronAsrModel::prepare_retained_encoder_batch`].
    pub(crate) fn prepare_nemotron_encoder_batch(
        &self,
        rows: &[NemotronEncoderBatchRow<'_>],
    ) -> Result<Vec<Result<NemotronPreparedEncoderArtifact>>> {
        match self {
            Self::Nemotron(model) => model.prepare_retained_encoder_batch(rows),
            _ => Err(Error::InvalidInput(
                "Nemotron encoder rows were supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn whisper_incremental_prompt_token_count(
        &self,
        prepared: &WhisperPreparedWindow,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<usize> {
        match self {
            Self::WhisperTurbo(model) => model
                .incremental_prompt_token_count_from_prepared_window(prepared, language, prompt),
            _ => Err(Error::InvalidInput(
                "prepared Whisper window was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn start_whisper_resumable_prefill(
        &self,
        prepared: &WhisperPreparedWindow,
        language: Option<&str>,
        prompt: Option<&str>,
        max_new_tokens: Option<usize>,
        cache: PhysicalPagedKvCache,
        cross_runtime: Arc<RetainedStaticAttentionRuntimeV2>,
        cross_sequence: RetainedStaticAttentionSequenceId,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::WhisperTurbo(model) => Ok(NativeAsrDecodeState::Whisper(
                model.begin_resumable_prefill_managed_from_prepared_window(
                    prepared,
                    language,
                    prompt,
                    max_new_tokens,
                    cache,
                    cross_runtime,
                    cross_sequence,
                )?,
            )),
            _ => reject_foreign_whisper_prefill(cross_runtime, cross_sequence),
        }
    }

    pub(crate) fn continue_whisper_resumable_prefill(
        &self,
        state: &mut NativeAsrDecodeState,
        start: usize,
        end: usize,
    ) -> Result<bool> {
        match (self, state) {
            (Self::WhisperTurbo(model), NativeAsrDecodeState::Whisper(state)) => {
                model.continue_resumable_prefill(state, start, end)
            }
            _ => Err(Error::InvalidInput(
                "Whisper prefill state was routed to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn decode_whisper_retained_step(
        &self,
        state: &mut NativeAsrDecodeState,
    ) -> Result<NativeAsrDecodeStep> {
        match (self, state) {
            (Self::WhisperTurbo(model), NativeAsrDecodeState::Whisper(state)) => {
                let step = model.decode_step_retained(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            _ => Err(Error::InvalidInput(
                "Whisper decode state was routed to another ASR model".into(),
            )),
        }
    }

    /// One continuous decode step of retained Whisper rows together.
    pub(crate) fn decode_whisper_retained_step_batch(
        &self,
        states: &mut [&mut NativeAsrDecodeState],
    ) -> Result<Vec<NativeAsrDecodeStep>> {
        let Self::WhisperTurbo(model) = self else {
            return Err(Error::InvalidInput(
                "Whisper decode batch was routed to another ASR model".into(),
            ));
        };
        let mut typed = states
            .iter_mut()
            .map(|state| match &mut **state {
                NativeAsrDecodeState::Whisper(state) => Ok(state),
                _ => Err(Error::InvalidInput(
                    "continuous Whisper ASR batch contains a foreign state".into(),
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(model
            .decode_step_retained_batch(&mut typed)?
            .into_iter()
            .map(|step| NativeAsrDecodeStep {
                delta: step.delta,
                text: step.text,
                tokens_generated: step.tokens_generated,
                finished: step.finished,
            })
            .collect())
    }

    pub(crate) fn resolve_whisper_terminal_transition(
        &self,
        state: &mut NativeAsrDecodeState,
    ) -> Result<WhisperTerminalTransition> {
        match (self, state) {
            (Self::WhisperTurbo(model), NativeAsrDecodeState::Whisper(state)) => {
                model.resolve_terminal_transition(state)
            }
            _ => Err(Error::InvalidInput(
                "Whisper terminal state was routed to another ASR model".into(),
            )),
        }
    }

    /// Diagnostics of a retained Whisper sequence once its terminal policy
    /// has accepted or skipped an attempt.
    pub(crate) fn whisper_terminal_diagnostics(
        &self,
        state: &NativeAsrDecodeState,
    ) -> Result<Option<serde_json::Value>> {
        match (self, state) {
            (Self::WhisperTurbo(model), NativeAsrDecodeState::Whisper(state)) => {
                Ok(model.retained_terminal_diagnostics(state))
            }
            _ => Err(Error::InvalidInput(
                "Whisper terminal state was routed to another ASR model".into(),
            )),
        }
    }

    /// Execute an atomic ASR operation through its complete lifecycle-owned
    /// invocation workspace. This is the model-adapter boundary used by direct
    /// runtime pipelines; callers never select or omit physical domains.
    pub(crate) fn transcribe_with_details_and_prompt_and_options_from_invocation_workspace(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        options: NativeAsrGenerationOptions,
        leases: &mut InvocationWorkspaceLeaseSetV2,
    ) -> Result<NativeAsrTranscription> {
        match self {
            Self::NemotronTranscribe(_) => Err(Error::InvalidInput(
                "Nemotron 3.5 Transcribe runs as retained engine rows, not a scalar transcription"
                    .into(),
            )),
            Self::SovTranscribe(_) => Err(Error::InvalidInput(
                "SOV-Transcribe-1 runs as retained engine rows, not a scalar transcription".into(),
            )),
            Self::Qwen3(_) => {
                let cache = leases
                    .lease_exact_kind_mut(InvocationStateBackingKindV2::PagedAttention)?
                    .paged_cache_mut()?;
                self.transcribe_qwen3_with_details_and_prompt_physical(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    cache,
                )
            }
            Self::WhisperTurbo(_) => {
                let (self_attention, cross_attention) = leases.lease_exact_kind_pair_mut(
                    InvocationStateBackingKindV2::PagedAttention,
                    InvocationStateBackingKindV2::StaticAttention,
                )?;
                let self_kv = self_attention.paged_cache_mut()?;
                let cross_kv = cross_attention.typed_mut::<InvocationStaticAttentionLease>()?;
                self.transcribe_whisper_with_details_and_prompt_physical(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    self_kv,
                    cross_kv,
                )
            }
            Self::VibeVoice(_) => self
                .transcribe_vibevoice_with_details_and_prompt_and_options_physical(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    options,
                    leases,
                ),
            Self::GraniteSpeech(_) => {
                let cache = leases
                    .lease_exact_kind_mut(InvocationStateBackingKindV2::PagedAttention)?
                    .paged_cache_mut()?;
                self.transcribe_granite_speech_with_details_and_prompt_and_options_physical(
                    audio,
                    sample_rate,
                    language,
                    GraniteSpeechTask::Asr,
                    prompt,
                    options,
                    cache,
                )
            }
            Self::GraniteSpeech5(_) => {
                let cache = leases
                    .lease_exact_kind_mut(InvocationStateBackingKindV2::PagedAttention)?
                    .paged_cache_mut()?;
                self.transcribe_granite_speech5_physical(
                    audio,
                    sample_rate,
                    &GraniteSpeech5RequestOptions {
                        language: language.map(str::to_string),
                        prompt: prompt.map(str::to_string),
                        ..GraniteSpeech5RequestOptions::default()
                    },
                    options,
                    cache,
                    None,
                )
            }
            Self::Rumble(_) => {
                let cache = leases
                    .lease_exact_kind_mut(InvocationStateBackingKindV2::PagedAttention)?
                    .paged_cache_mut()?;
                self.transcribe_rumble_physical(
                    audio,
                    sample_rate,
                    &RumbleRequestOptions {
                        language: language.map(str::to_string),
                        prompt: prompt.map(str::to_string),
                        ..RumbleRequestOptions::default()
                    },
                    options,
                    cache,
                    None,
                )
            }
            Self::CohereTranscribe2(_) => {
                let cache = leases
                    .lease_exact_kind_mut(InvocationStateBackingKindV2::PagedAttention)?
                    .paged_cache_mut()?;
                self.transcribe_cohere_transcribe2_physical(
                    audio,
                    sample_rate,
                    &CohereTranscribe2RequestOptions {
                        language: language.map(str::to_string),
                        ..CohereTranscribe2RequestOptions::default()
                    },
                    options,
                    false,
                    cache,
                    None,
                )
            }
            Self::Parakeet(_) => {
                let state = leases
                    .lease_exact_kind_mut(InvocationStateBackingKindV2::Tensor)?
                    .typed_mut::<InvocationTensorLease>()?;
                self.transcribe_parakeet_with_details_physical(audio, sample_rate, language, state)
            }
            Self::Nemotron(_) => {
                let (predictor, acoustic) = leases.lease_exact_kind_pair_mut(
                    InvocationStateBackingKindV2::Tensor,
                    InvocationStateBackingKindV2::StaticTensor,
                )?;
                self.transcribe_nemotron_with_details_and_prompt_physical(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    predictor.typed_mut::<InvocationTensorLease>()?,
                    acoustic.typed_mut::<InvocationTensorLease>()?,
                )
            }
        }
    }

    pub(crate) fn cohere_transcribe2_window_preparation_geometry(
        &self,
        input_samples: usize,
        sample_rate: u32,
        word_timestamps: bool,
    ) -> Result<CohereTranscribe2WindowGeometry> {
        match self {
            Self::CohereTranscribe2(model) => {
                model.window_preparation_geometry(input_samples, sample_rate, word_timestamps)
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 window geometry was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn cohere_transcribe2_window_preparation_batch_geometry(
        &self,
        rows: &[CohereTranscribe2WindowGeometry],
    ) -> Result<CohereTranscribe2WindowBatchGeometry> {
        match self {
            Self::CohereTranscribe2(model) => model.window_preparation_batch_geometry(rows),
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 preparation geometry was requested from another ASR model"
                    .into(),
            )),
        }
    }

    pub(crate) fn cohere_transcribe2_window_preparation_row_cost_for_batch(
        &self,
        index: usize,
        rows: &[CohereTranscribe2WindowGeometry],
        batch: &CohereTranscribe2WindowBatchGeometry,
    ) -> Result<WorkCost> {
        match self {
            Self::CohereTranscribe2(model) => {
                model.window_preparation_row_cost_for_batch(index, rows, batch)
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 preparation cost was requested from another ASR model".into(),
            )),
        }
    }

    /// Seconds of audio `mel_frames` of a Cohere Transcribe 2 clip cover;
    /// zero for another model.
    pub(crate) fn cohere_transcribe2_mel_frames_seconds(&self, mel_frames: usize) -> f64 {
        match self {
            Self::CohereTranscribe2(model) => model.mel_frames_seconds(mel_frames),
            _ => 0.0,
        }
    }

    /// The most rows of an encoder-batch bucket one pass carries.
    pub(crate) fn cohere_transcribe2_encoder_pass_rows_for_bucket(
        &self,
        bucket: usize,
        max_rows: usize,
        max_workspace_bytes: u64,
    ) -> Result<usize> {
        match self {
            Self::CohereTranscribe2(model) => {
                model.encoder_pass_rows_for_bucket(bucket, max_rows, max_workspace_bytes)
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 pass width was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn cohere_transcribe2_window_preparation_stage_seal(
        &self,
        backend: crate::backends::BackendKind,
        width: usize,
        pass_rows: usize,
    ) -> Result<CohereTranscribe2AudioPreparationStageSeal> {
        match self {
            Self::CohereTranscribe2(model) => {
                model.window_preparation_stage_seal(backend, width, pass_rows)
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 preparation seal was requested from another ASR model".into(),
            )),
        }
    }

    /// Turns one Cohere Transcribe 2 window's audio into its log-mel on the
    /// host.
    pub(crate) fn prepare_cohere_transcribe2_host_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
        word_timestamps: bool,
    ) -> Result<CohereTranscribe2HostFeatures> {
        match self {
            Self::CohereTranscribe2(model) => {
                model.prepare_host_features(audio, sample_rate, word_timestamps)
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 features were requested from another ASR model".into(),
            )),
        }
    }

    /// Encodes Cohere Transcribe 2 windows whose log-mel a host worker
    /// computed, as one padded and masked batch.
    pub(crate) fn prepare_cohere_transcribe2_window_batch_from_features(
        &self,
        rows: &[&CohereTranscribe2HostFeatures],
    ) -> Result<Vec<CohereTranscribe2PreparedWindow>> {
        match self {
            Self::CohereTranscribe2(model) => model.prepare_window_batch_from_features(rows),
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 window preparation was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn cohere_transcribe2_incremental_prompt_token_count(
        &self,
        prepared: &CohereTranscribe2PreparedWindow,
        options: &CohereTranscribe2RequestOptions,
    ) -> Result<usize> {
        match self {
            Self::CohereTranscribe2(model) => {
                model.incremental_prompt_token_count_from_prepared_window(prepared, options)
            }
            _ => Err(Error::InvalidInput(
                "prepared Cohere Transcribe 2 window was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn start_cohere_transcribe2_resumable_prefill(
        &self,
        prepared: &CohereTranscribe2PreparedWindow,
        options: &CohereTranscribe2RequestOptions,
        max_new_tokens: Option<usize>,
        cache: PhysicalPagedKvCache,
        cross_runtime: Arc<RetainedStaticAttentionRuntimeV2>,
        cross_sequence: RetainedStaticAttentionSequenceId,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::CohereTranscribe2(model) => Ok(NativeAsrDecodeState::CohereTranscribe2(
                model.begin_resumable_prefill_from_prepared_window(
                    prepared,
                    options,
                    // A window keeps its timestamp taps only when its
                    // request times words.
                    &CohereTranscribe2GenerationOptions {
                        max_new_tokens,
                        word_timestamps: prepared.times_words(),
                    },
                    cache,
                    cross_runtime,
                    cross_sequence,
                )?,
            )),
            _ => reject_foreign_cohere_transcribe2_prefill(cross_runtime, cross_sequence),
        }
    }

    pub(crate) fn continue_cohere_transcribe2_resumable_prefill(
        &self,
        state: &mut NativeAsrDecodeState,
        start: usize,
        end: usize,
    ) -> Result<bool> {
        match (self, state) {
            (Self::CohereTranscribe2(model), NativeAsrDecodeState::CohereTranscribe2(state)) => {
                model.continue_resumable_prefill(state, start, end)
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 prefill state was routed to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn decode_cohere_transcribe2_retained_step(
        &self,
        state: &mut NativeAsrDecodeState,
    ) -> Result<NativeAsrDecodeStep> {
        match (self, state) {
            (Self::CohereTranscribe2(model), NativeAsrDecodeState::CohereTranscribe2(state)) => {
                let step = model.decode_step_retained(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 decode state was routed to another ASR model".into(),
            )),
        }
    }

    /// Positions a retained Cohere Transcribe 2 row's self-attention cache
    /// holds, and the family's decode quantum; `None` for another family.
    pub(crate) fn cohere_transcribe2_retained_positions(
        &self,
        state: &NativeAsrDecodeState,
    ) -> Option<usize> {
        match (self, state) {
            (Self::CohereTranscribe2(model), NativeAsrDecodeState::CohereTranscribe2(state)) => {
                Some(model.retained_positions(state))
            }
            _ => None,
        }
    }

    /// `ExecutionProfile::prefill_service_decode_steps` of this model (0:
    /// the engine's bound).
    pub(crate) fn prefill_service_decode_steps(&self) -> usize {
        match self {
            Self::WhisperTurbo(model) => model.prefill_service_decode_steps(),
            Self::CohereTranscribe2(model) => model.prefill_service_decode_steps(),
            _ => 0,
        }
    }

    pub(crate) fn cohere_transcribe2_decode_quantum(&self) -> Option<usize> {
        match self {
            Self::CohereTranscribe2(model) => Some(model.decode_quantum()),
            _ => None,
        }
    }

    /// Up to `steps[i]` continuous decode steps of retained Cohere
    /// Transcribe 2 row `i`, the rows stepping together.
    pub(crate) fn decode_cohere_transcribe2_retained_step_batch(
        &self,
        states: &mut [&mut NativeAsrDecodeState],
        steps: &[usize],
    ) -> Result<Vec<NativeAsrDecodeStep>> {
        let Self::CohereTranscribe2(model) = self else {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 decode batch was routed to another ASR model".into(),
            ));
        };
        let mut typed = states
            .iter_mut()
            .map(|state| match &mut **state {
                NativeAsrDecodeState::CohereTranscribe2(state) => Ok(state),
                _ => Err(Error::InvalidInput(
                    "continuous Cohere Transcribe 2 batch contains a foreign state".into(),
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(model
            .decode_quantum_retained_batch(&mut typed, steps)?
            .into_iter()
            .map(|step| NativeAsrDecodeStep {
                delta: step.delta,
                text: step.text,
                tokens_generated: step.tokens_generated,
                finished: step.finished,
            })
            .collect())
    }

    /// Diagnostics of a finished retained Cohere Transcribe 2 row: its word
    /// times when the request asked for them.
    pub(crate) fn cohere_transcribe2_terminal_diagnostics(
        &self,
        state: &NativeAsrDecodeState,
    ) -> Result<Option<serde_json::Value>> {
        match (self, state) {
            (Self::CohereTranscribe2(model), NativeAsrDecodeState::CohereTranscribe2(state)) => {
                model.retained_terminal_diagnostics(state).map(Some)
            }
            _ => Err(Error::InvalidInput(
                "Cohere Transcribe 2 terminal state was routed to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn cohere_transcribe2_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<CohereTranscribe2PhysicalStateSpec> {
        match self {
            Self::CohereTranscribe2(model) => model.physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "another ASR model cannot author Cohere Transcribe 2's physical state".to_string(),
            )),
        }
    }

    /// One Cohere Transcribe 2 invocation (a piece of up to 35 s) on its
    /// lifecycle-owned paged cache; with `on_delta`, text streams as it
    /// decodes, and with `word_timestamps` its diagnostics time each word.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transcribe_cohere_transcribe2_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        request: &CohereTranscribe2RequestOptions,
        options: NativeAsrGenerationOptions,
        word_timestamps: bool,
        cache: &mut PhysicalPagedKvCache,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<NativeAsrTranscription> {
        let Self::CohereTranscribe2(model) = self else {
            return Err(Error::InferenceError(
                "Cohere Transcribe 2 physical ASR pages were routed to a different model"
                    .to_string(),
            ));
        };
        let CohereTranscribe2Transcription {
            text,
            language,
            diagnostics,
        } = model.transcribe_physical(
            audio,
            sample_rate,
            request,
            &CohereTranscribe2GenerationOptions {
                max_new_tokens: Some(options.max_new_tokens),
                word_timestamps,
            },
            cache,
            on_delta,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn rumble_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<RumblePhysicalStateSpec> {
        match self {
            Self::Rumble(model) => model.physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "non-Rumble ASR model cannot author Rumble's physical state".to_string(),
            )),
        }
    }

    /// One Rumble invocation on its lifecycle-owned paged cache; with
    /// `on_delta`, text streams as it decodes.
    pub(crate) fn transcribe_rumble_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        request: &RumbleRequestOptions,
        options: NativeAsrGenerationOptions,
        cache: &mut PhysicalPagedKvCache,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<NativeAsrTranscription> {
        let Self::Rumble(model) = self else {
            return Err(Error::InferenceError(
                "Rumble physical ASR pages were routed to a different model".to_string(),
            ));
        };
        let RumbleTranscription {
            text,
            language,
            diagnostics,
        } = model.transcribe_physical(
            audio,
            sample_rate,
            request,
            RumbleGenerationOptions {
                max_new_tokens: options.max_new_tokens,
                stop_token_ids: options.stop_token_ids,
                stop_sequences: options.stop_sequences,
            },
            cache,
            on_delta,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn granite_speech5_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<GraniteSpeech5PhysicalStateSpec> {
        match self {
            Self::GraniteSpeech5(model) => model.physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "non-Granite-Speech-5.0 ASR model cannot author its physical state".to_string(),
            )),
        }
    }

    /// One Granite Speech 5.0 invocation on its lifecycle-owned paged cache;
    /// with `on_delta`, text streams as it decodes.
    pub(crate) fn transcribe_granite_speech5_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        request: &GraniteSpeech5RequestOptions,
        options: NativeAsrGenerationOptions,
        cache: &mut PhysicalPagedKvCache,
        on_delta: Option<&mut dyn FnMut(&str)>,
    ) -> Result<NativeAsrTranscription> {
        let Self::GraniteSpeech5(model) = self else {
            return Err(Error::InferenceError(
                "Granite Speech 5.0 physical ASR pages were routed to a different model"
                    .to_string(),
            ));
        };
        let GraniteSpeech5Transcription {
            text,
            language,
            diagnostics,
        } = model.transcribe_physical(
            audio,
            sample_rate,
            request,
            GraniteSpeech5GenerationOptions {
                max_new_tokens: options.max_new_tokens,
                stop_token_ids: options.stop_token_ids,
                stop_sequences: options.stop_sequences,
            },
            cache,
            on_delta,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn nemotron_offline_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<NemotronOfflinePhysicalStateSpec> {
        match self {
            Self::Nemotron(model) => model.offline_physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "non-Nemotron ASR model cannot author offline Nemotron physical state".to_string(),
            )),
        }
    }

    pub(crate) fn transcribe_nemotron_with_details_and_prompt_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        predictor: &mut InvocationTensorLease,
        acoustic: &mut InvocationTensorLease,
    ) -> Result<NativeAsrTranscription> {
        let Self::Nemotron(model) = self else {
            return Err(Error::InferenceError(
                "Nemotron offline physical state was routed to a different model".to_string(),
            ));
        };
        let NemotronAsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_and_prompt_physical(
            audio,
            sample_rate,
            language,
            prompt,
            predictor,
            acoustic,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transcribe_nemotron_with_callback_and_prompt_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        predictor: &mut InvocationTensorLease,
        acoustic: &mut InvocationTensorLease,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let Self::Nemotron(model) = self else {
            return Err(Error::InferenceError(
                "Nemotron offline physical state was routed to a different model".to_string(),
            ));
        };
        model.transcribe_with_callback_and_prompt_physical(
            audio,
            sample_rate,
            language,
            prompt,
            predictor,
            acoustic,
            on_delta,
        )
    }

    pub(crate) fn parakeet_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<ParakeetPhysicalStateSpec> {
        match self {
            Self::Parakeet(model) => model.physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "non-Parakeet ASR model cannot author Parakeet physical state".to_string(),
            )),
        }
    }

    pub(crate) fn transcribe_parakeet_with_details_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        state: &mut InvocationTensorLease,
    ) -> Result<NativeAsrTranscription> {
        let Self::Parakeet(model) = self else {
            return Err(Error::InferenceError(
                "Parakeet physical ASR state was routed to a different model".to_string(),
            ));
        };
        let ParakeetAsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_physical(audio, sample_rate, language, state)?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn transcribe_parakeet_with_callback_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        state: &mut InvocationTensorLease,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let Self::Parakeet(model) = self else {
            return Err(Error::InferenceError(
                "Parakeet physical ASR state was routed to a different model".to_string(),
            ));
        };
        model.transcribe_with_callback_physical(audio, sample_rate, language, state, on_delta)
    }

    pub(crate) fn whisper_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<WhisperPhysicalStateSpec> {
        match self {
            Self::WhisperTurbo(model) => model.physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "non-Whisper ASR model cannot author Whisper physical state".to_string(),
            )),
        }
    }

    pub(crate) fn transcribe_whisper_with_details_and_prompt_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        self_kv: &mut PhysicalPagedKvCache,
        cross_kv: &mut InvocationStaticAttentionLease,
    ) -> Result<NativeAsrTranscription> {
        let Self::WhisperTurbo(model) = self else {
            return Err(Error::InferenceError(
                "Whisper physical ASR state was routed to a different model".to_string(),
            ));
        };
        let WhisperAsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_and_prompt_physical(
            audio,
            sample_rate,
            language,
            prompt,
            self_kv,
            cross_kv,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transcribe_whisper_with_callback_and_prompt_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        self_kv: &mut PhysicalPagedKvCache,
        cross_kv: &mut InvocationStaticAttentionLease,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let Self::WhisperTurbo(model) = self else {
            return Err(Error::InferenceError(
                "Whisper physical ASR state was routed to a different model".to_string(),
            ));
        };
        model.transcribe_with_callback_and_prompt_physical(
            audio,
            sample_rate,
            language,
            prompt,
            self_kv,
            cross_kv,
            on_delta,
        )
    }

    pub(crate) fn granite_speech_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<GraniteSpeechPhysicalStateSpec> {
        match self {
            Self::GraniteSpeech(model) => model.physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "non-Granite ASR model cannot author Granite Speech physical state".to_string(),
            )),
        }
    }

    pub(crate) fn prepare_granite_speech_prompt_artifact(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<Arc<GraniteSpeechPreparedPromptArtifact>> {
        match self {
            Self::GraniteSpeech(model) => {
                let audio = model.prepare_audio_retained(audio, sample_rate)?;
                model.prepare_prompt_artifact(
                    audio.as_ref(),
                    language,
                    GraniteSpeechTask::Asr,
                    prompt,
                    None,
                )
            }
            _ => Err(Error::InvalidInput(
                "Granite Speech preparation was requested from another ASR model".into(),
            )),
        }
    }

    /// One Granite Speech request's audio features, computed on the host,
    /// and the retained geometry they give.
    pub(crate) fn granite_speech_retained_preparation_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<(GraniteSpeechAudioFeatures, GraniteSpeechPreparedGeometry)> {
        match self {
            Self::GraniteSpeech(model) => {
                let features = model.prepare_audio_features(audio, sample_rate)?;
                let geometry = model.retained_preparation_geometry_for_features(
                    &features,
                    audio.len(),
                    language,
                    prompt,
                )?;
                Ok((features, geometry))
            }
            _ => Err(Error::InvalidInput(
                "Granite Speech features were requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn granite_speech_retained_preparation_geometry(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<GraniteSpeechPreparedGeometry> {
        match self {
            Self::GraniteSpeech(model) => {
                model.retained_preparation_geometry(audio, sample_rate, language, prompt)
            }
            _ => Err(Error::InvalidInput(
                "Granite Speech geometry was requested from another ASR model".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transcribe_granite_speech_with_details_and_prompt_and_options_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        task: GraniteSpeechTask,
        prompt: Option<&str>,
        options: NativeAsrGenerationOptions,
        cache: &mut PhysicalPagedKvCache,
    ) -> Result<NativeAsrTranscription> {
        let Self::GraniteSpeech(model) = self else {
            return Err(Error::InferenceError(
                "Granite Speech physical ASR pages were routed to a different model".to_string(),
            ));
        };
        let GraniteSpeechAsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_and_prompt_and_options_physical(
            audio,
            sample_rate,
            language,
            task,
            prompt,
            granite_speech_asr_options(options),
            cache,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn transcribe_granite_speech_with_details_prompt_prefix_and_options_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        task: GraniteSpeechTask,
        prompt: Option<&str>,
        prefix_text: Option<&str>,
        options: NativeAsrGenerationOptions,
        cache: &mut PhysicalPagedKvCache,
    ) -> Result<NativeAsrTranscription> {
        let Self::GraniteSpeech(model) = self else {
            return Err(Error::InferenceError(
                "Granite Speech physical ASR pages were routed to a different model".to_string(),
            ));
        };
        let GraniteSpeechAsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_and_prompt_prefix_and_options_physical(
            audio,
            sample_rate,
            language,
            task,
            prompt,
            prefix_text,
            granite_speech_asr_options(options),
            cache,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn transcribe_granite_speech_with_callback_and_prompt_and_options_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        options: NativeAsrGenerationOptions,
        cache: &mut PhysicalPagedKvCache,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let Self::GraniteSpeech(model) = self else {
            return Err(Error::InferenceError(
                "Granite Speech physical ASR pages were routed to a different model".to_string(),
            ));
        };
        model
            .transcribe_with_callback_and_prompt_and_options_physical(
                audio,
                sample_rate,
                language,
                prompt,
                granite_speech_asr_options(options),
                cache,
                on_delta,
            )
            .map(|output| output.text)
    }

    pub(crate) fn transcribe_granite_speech_task_and_options_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        task: GraniteSpeechTask,
        prefix_text: Option<&str>,
        options: NativeAsrGenerationOptions,
        cache: &mut PhysicalPagedKvCache,
    ) -> Result<NativeAsrTranscription> {
        let Self::GraniteSpeech(model) = self else {
            return Err(Error::InferenceError(
                "Granite Speech physical ASR pages were routed to a different model".to_string(),
            ));
        };
        let GraniteSpeechAsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_task_prefix_and_options_physical(
            audio,
            sample_rate,
            language,
            task,
            prefix_text,
            granite_speech_asr_options(options),
            cache,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn vibevoice_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<VibeVoicePhysicalStateSpec> {
        match self {
            Self::VibeVoice(model) => model.physical_state_spec(stage_graphs),
            _ => Err(Error::ModelLoadError(
                "non-VibeVoice ASR model cannot author VibeVoice physical state".to_string(),
            )),
        }
    }

    pub(crate) fn vibevoice_retained_sequence_ceiling(&self) -> Result<usize> {
        match self {
            Self::VibeVoice(model) => model.retained_sequence_ceiling(),
            _ => Err(Error::ModelLoadError(
                "non-VibeVoice ASR model has no VibeVoice retained ceiling".to_string(),
            )),
        }
    }

    pub(crate) fn vibevoice_scalar_preparation_stage_seal(
        &self,
        backend: BackendKind,
    ) -> Result<VibeVoiceAsrPreparationStageSeal> {
        match self {
            Self::VibeVoice(model) => model.scalar_preparation_stage_seal(backend),
            _ => Err(Error::ModelLoadError(
                "non-VibeVoice ASR model cannot seal VibeVoice preparation".into(),
            )),
        }
    }

    pub(crate) fn vibevoice_retained_preparation_decision(
        &self,
        input_samples: usize,
        input_sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<VibeVoiceAsrPreparationDecision> {
        match self {
            Self::VibeVoice(model) => model.retained_preparation_decision(
                input_samples,
                input_sample_rate,
                language,
                prompt,
            ),
            _ => Err(Error::InvalidInput(
                "VibeVoice preparation route was requested from another ASR model".into(),
            )),
        }
    }

    /// Resamples, normalizes and pads one VibeVoice request's audio on the
    /// host.
    pub(crate) fn prepare_vibevoice_retained_host_audio(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<VibeVoiceAsrHostAudio> {
        match self {
            Self::VibeVoice(model) => {
                model.prepare_retained_host_audio(audio, sample_rate, language, prompt)
            }
            _ => Err(Error::InvalidInput(
                "VibeVoice audio was requested from another ASR model".into(),
            )),
        }
    }

    /// Builds one VibeVoice request's retained artifact from its host audio.
    pub(crate) fn prepare_vibevoice_retained_artifact_from_host_audio(
        &self,
        host: VibeVoiceAsrHostAudio,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<VibeVoiceAsrPreparedArtifact> {
        match self {
            Self::VibeVoice(model) => {
                model.prepare_retained_artifact_from_host_audio(host, language, prompt)
            }
            _ => Err(Error::InvalidInput(
                "VibeVoice preparation was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn prepare_vibevoice_retained_artifact(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<VibeVoiceAsrPreparedArtifact> {
        match self {
            Self::VibeVoice(model) => {
                model.prepare_retained_artifact(audio, sample_rate, language, prompt)
            }
            _ => Err(Error::InvalidInput(
                "VibeVoice preparation was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn validate_vibevoice_retained_artifact(
        &self,
        artifact: &VibeVoiceAsrPreparedArtifact,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<()> {
        match self {
            Self::VibeVoice(model) => {
                model.validate_retained_artifact(artifact, audio, sample_rate, language, prompt)
            }
            _ => Err(Error::InvalidInput(
                "VibeVoice artifact validation was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn transcribe_vibevoice_with_details_and_prompt_and_options_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        options: NativeAsrGenerationOptions,
        leases: &mut InvocationWorkspaceLeaseSetV2,
    ) -> Result<NativeAsrTranscription> {
        let Self::VibeVoice(model) = self else {
            return Err(Error::InferenceError(
                "VibeVoice physical ASR pages were routed to a different model".to_string(),
            ));
        };
        let VibeVoiceAsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_and_prompt_and_options_physical(
            audio,
            sample_rate,
            language,
            prompt,
            vibevoice_asr_options(options),
            leases,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn transcribe_vibevoice_with_callback_and_prompt_and_options_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        options: NativeAsrGenerationOptions,
        leases: &mut InvocationWorkspaceLeaseSetV2,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        let Self::VibeVoice(model) = self else {
            return Err(Error::InferenceError(
                "VibeVoice physical ASR pages were routed to a different model".to_string(),
            ));
        };
        model.transcribe_with_callback_and_prompt_and_options_physical(
            audio,
            sample_rate,
            language,
            prompt,
            vibevoice_asr_options(options),
            leases,
            on_delta,
        )
    }

    pub(crate) fn qwen3_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
        bound: Qwen3AsrContextBound,
    ) -> Result<Qwen3AsrPhysicalStateSpec> {
        match self {
            Self::Qwen3(model) => model.physical_state_spec(stage_graphs, bound),
            _ => Err(Error::ModelLoadError(
                "non-Qwen ASR model cannot author Qwen3 physical state".to_string(),
            )),
        }
    }

    pub(crate) fn transcribe_qwen3_with_details_and_prompt_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        cache: &mut PhysicalPagedKvCache,
    ) -> Result<NativeAsrTranscription> {
        let Self::Qwen3(model) = self else {
            return Err(Error::InferenceError(
                "Qwen3 physical ASR pages were routed to a non-Qwen model".to_string(),
            ));
        };
        let Qwen3AsrTranscriptionOutput {
            text,
            language,
            diagnostics,
        } = model.transcribe_with_details_and_prompt_physical(
            audio,
            sample_rate,
            language,
            prompt,
            cache,
        )?;
        Ok(NativeAsrTranscription {
            text,
            language,
            diagnostics,
        })
    }

    pub(crate) fn transcribe_qwen3_with_callback_and_prompt_physical(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        on_delta: &mut dyn FnMut(&str),
        cache: &mut PhysicalPagedKvCache,
    ) -> Result<String> {
        let Self::Qwen3(model) = self else {
            return Err(Error::InferenceError(
                "Qwen3 physical ASR pages were routed to a non-Qwen model".to_string(),
            ));
        };
        model.transcribe_with_callback_and_prompt_physical(
            audio,
            sample_rate,
            language,
            prompt,
            on_delta,
            cache,
        )
    }

    pub fn transcribe(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
    ) -> Result<String> {
        self.transcribe_with_prompt(audio, sample_rate, language, None)
    }

    pub fn transcribe_with_prompt(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<String> {
        let mut no_op = |_delta: &str| {};
        self.transcribe_with_callback_and_prompt(audio, sample_rate, language, prompt, &mut no_op)
    }

    pub fn transcribe_with_callback(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        self.transcribe_with_callback_and_prompt(audio, sample_rate, language, None, on_delta)
    }

    pub fn transcribe_with_callback_and_prompt(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        match self {
            Self::Qwen3(model) => model.transcribe_with_callback_and_prompt(
                audio,
                sample_rate,
                language,
                prompt,
                on_delta,
            ),
            Self::Parakeet(model) => {
                model.transcribe_with_callback(audio, sample_rate, language, on_delta)
            }
            Self::Nemotron(model) => model.transcribe_with_callback_and_prompt(
                audio,
                sample_rate,
                language,
                prompt,
                on_delta,
            ),
            Self::WhisperTurbo(model) => model.transcribe_with_callback_and_prompt(
                audio,
                sample_rate,
                language,
                prompt,
                on_delta,
            ),
            Self::VibeVoice(model) => model.transcribe_with_callback_and_prompt(
                audio,
                sample_rate,
                language,
                prompt,
                on_delta,
            ),
            Self::NemotronTranscribe(_) => Err(Error::InvalidInput(
                "Nemotron 3.5 Transcribe runs as retained engine rows, not a scalar transcription"
                    .into(),
            )),
            Self::SovTranscribe(_) => Err(Error::InvalidInput(
                "SOV-Transcribe-1 runs as retained engine rows, not a scalar transcription".into(),
            )),
            Self::GraniteSpeech5(_) => Err(Error::InferenceError(
                "Granite Speech 5.0 ASR requires a lifecycle-owned physical invocation cache"
                    .into(),
            )),
            Self::Rumble(_) => Err(Error::InferenceError(
                "Rumble ASR requires a lifecycle-owned physical invocation cache".into(),
            )),
            Self::CohereTranscribe2(_) => Err(Error::InferenceError(
                "Cohere Transcribe 2 ASR requires a lifecycle-owned physical invocation cache"
                    .into(),
            )),
            Self::GraniteSpeech(model) => model.transcribe_with_callback_and_prompt(
                audio,
                sample_rate,
                language,
                prompt,
                on_delta,
            ),
        }
    }

    pub fn transcribe_with_callback_and_prompt_and_options(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        options: NativeAsrGenerationOptions,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String> {
        match self {
            Self::VibeVoice(model) => model.transcribe_with_callback_and_prompt_and_options(
                audio,
                sample_rate,
                language,
                prompt,
                vibevoice_asr_options(options),
                on_delta,
            ),
            Self::GraniteSpeech(model) => model
                .transcribe_with_callback_and_prompt_and_options(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    granite_speech_asr_options(options),
                    on_delta,
                )
                .map(|output| output.text),
            _ => self.transcribe_with_callback_and_prompt(
                audio,
                sample_rate,
                language,
                prompt,
                on_delta,
            ),
        }
    }

    pub fn transcribe_with_details(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
    ) -> Result<NativeAsrTranscription> {
        self.transcribe_with_details_and_prompt(audio, sample_rate, language, None)
    }

    pub fn transcribe_with_details_and_prompt(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<NativeAsrTranscription> {
        match self {
            Self::NemotronTranscribe(_) => Err(Error::InvalidInput(
                "Nemotron 3.5 Transcribe runs as retained engine rows, not a scalar transcription"
                    .into(),
            )),
            Self::SovTranscribe(_) => Err(Error::InvalidInput(
                "SOV-Transcribe-1 runs as retained engine rows, not a scalar transcription".into(),
            )),
            Self::GraniteSpeech5(_) => Err(Error::InferenceError(
                "Granite Speech 5.0 ASR requires a lifecycle-owned physical invocation cache"
                    .into(),
            )),
            Self::Rumble(_) => Err(Error::InferenceError(
                "Rumble ASR requires a lifecycle-owned physical invocation cache".into(),
            )),
            Self::CohereTranscribe2(_) => Err(Error::InferenceError(
                "Cohere Transcribe 2 ASR requires a lifecycle-owned physical invocation cache"
                    .into(),
            )),
            Self::Qwen3(model) => {
                let Qwen3AsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            Self::Parakeet(model) => {
                let ParakeetAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details(audio, sample_rate, language)?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            Self::Nemotron(model) => {
                let NemotronAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            Self::WhisperTurbo(model) => {
                let WhisperAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            Self::VibeVoice(model) => {
                let VibeVoiceAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            Self::GraniteSpeech(model) => {
                let GraniteSpeechAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
        }
    }

    pub fn transcribe_with_details_and_prompt_and_options(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        options: NativeAsrGenerationOptions,
    ) -> Result<NativeAsrTranscription> {
        match self {
            Self::VibeVoice(model) => {
                let VibeVoiceAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt_and_options(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    vibevoice_asr_options(options),
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            Self::GraniteSpeech(model) => {
                let GraniteSpeechAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt_and_options(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    granite_speech_asr_options(options),
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            _ => self.transcribe_with_details_and_prompt(audio, sample_rate, language, prompt),
        }
    }

    pub fn transcribe_with_details_prompt_prefix_and_options(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        prefix_text: Option<&str>,
        options: NativeAsrGenerationOptions,
    ) -> Result<NativeAsrTranscription> {
        match self {
            Self::GraniteSpeech(model) => {
                let GraniteSpeechAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_and_prompt_prefix_and_options(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    prefix_text,
                    granite_speech_asr_options(options),
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            _ => self.transcribe_with_details_and_prompt_and_options(
                audio,
                sample_rate,
                language,
                prompt,
                options,
            ),
        }
    }

    pub fn transcribe_with_granite_speech_task_and_options(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        task: GraniteSpeechTask,
        prefix_text: Option<&str>,
        options: NativeAsrGenerationOptions,
    ) -> Result<NativeAsrTranscription> {
        match self {
            Self::GraniteSpeech(model) => {
                let GraniteSpeechAsrTranscriptionOutput {
                    text,
                    language,
                    diagnostics,
                } = model.transcribe_with_details_task_prefix_and_options(
                    audio,
                    sample_rate,
                    language,
                    task,
                    prefix_text,
                    granite_speech_asr_options(options),
                )?;
                Ok(NativeAsrTranscription {
                    text,
                    language,
                    diagnostics,
                })
            }
            _ => Err(Error::InvalidInput(
                "Granite Speech task transcription requires a Granite Speech model".to_string(),
            )),
        }
    }

    /// Forced alignment of `reference_text`, split into word units for
    /// `language`: each unit's source text with its start and end in ms.
    pub fn force_align(
        &self,
        audio: &[f32],
        sample_rate: u32,
        reference_text: &str,
        language: Option<&str>,
    ) -> Result<Vec<(String, u32, u32)>> {
        self.forced_aligner()?
            .force_align(audio, sample_rate, reference_text, language)
    }

    /// Forced alignment of word units: one `(start_ms, end_ms)` per unit.
    pub(crate) fn force_align_units(
        &self,
        audio: &[f32],
        sample_rate: u32,
        units: &[AlignmentUnit],
    ) -> Result<Vec<(u32, u32)>> {
        self.forced_aligner()?
            .force_align_units(audio, sample_rate, units)
    }

    fn forced_aligner(&self) -> Result<&Qwen3AsrModel> {
        match self {
            Self::Qwen3(model) => Ok(model),
            _ => Err(Error::InvalidInput(
                "Forced alignment is only available for Qwen3-ForcedAligner models".to_string(),
            )),
        }
    }

    /// Tokens per row and engine step a transducer's retained decode asks
    /// the scheduler for (Parakeet and Nemotron ASR on CUDA with their
    /// device dispatches); one for every other model.
    pub(crate) fn transducer_decode_quantum(&self) -> usize {
        match self {
            Self::Parakeet(model) => model.decode_quantum(),
            Self::Nemotron(model) => model.decode_quantum(),
            _ => 1,
        }
    }

    /// The loaded Nemotron 3.5 Transcribe model.
    pub(crate) fn nemotron_transcribe(
        &self,
    ) -> Result<&crate::models::architectures::nemotron_transcribe::NemotronTranscribeModel> {
        match self {
            Self::NemotronTranscribe(model) => Ok(model),
            _ => Err(Error::InvalidInput(
                "the loaded ASR model is not Nemotron 3.5 Transcribe".into(),
            )),
        }
    }

    /// The loaded SOV-Transcribe-1 model.
    pub(crate) fn sov_transcribe(
        &self,
    ) -> Result<&crate::models::architectures::sov_transcribe::SovTranscribeModel> {
        match self {
            Self::SovTranscribe(model) => Ok(model),
            _ => Err(Error::InvalidInput(
                "the loaded ASR model is not SOV-Transcribe-1".into(),
            )),
        }
    }

    pub fn supports_incremental_decode(&self) -> bool {
        match self {
            Self::Qwen3(_) => true,
            Self::NemotronTranscribe(_) | Self::SovTranscribe(_) => true,
            Self::GraniteSpeech(model) => model.supports_incremental_decode(),
            Self::GraniteSpeech5(model) => model.supports_incremental_decode(),
            Self::Rumble(model) => model.supports_incremental_decode(),
            _ => false,
        }
    }

    pub fn supports_resumable_prefill(&self) -> bool {
        match self {
            Self::Qwen3(model) => model.supports_resumable_prefill(),
            Self::VibeVoice(_) => true,
            Self::GraniteSpeech(model) => model.supports_resumable_prefill(),
            Self::GraniteSpeech5(model) => model.supports_resumable_prefill(),
            Self::Rumble(model) => model.supports_resumable_prefill(),
            Self::NemotronTranscribe(_) | Self::SovTranscribe(_) => true,
            _ => false,
        }
    }

    pub fn supports_continuous_decode_batch(&self) -> bool {
        match self {
            Self::Qwen3(model) => model.supports_continuous_decode_batch(),
            Self::Parakeet(_) | Self::Nemotron(_) => true,
            Self::VibeVoice(model) => model.supports_continuous_decode_batch(),
            Self::GraniteSpeech(model) => model.supports_continuous_decode_batch(),
            Self::GraniteSpeech5(model) => model.supports_continuous_decode_batch(),
            Self::Rumble(model) => model.supports_continuous_decode_batch(),
            Self::CohereTranscribe2(_) => true,
            Self::NemotronTranscribe(_) | Self::SovTranscribe(_) => true,
            Self::WhisperTurbo(model) => model.supports_continuous_decode_batch(),
        }
    }

    pub fn supports_static_prefill_batch(&self) -> bool {
        matches!(
            self,
            Self::Parakeet(_)
                | Self::Nemotron(_)
                | Self::VibeVoice(_)
                | Self::NemotronTranscribe(_)
                | Self::SovTranscribe(_)
                | Self::CohereTranscribe2(_)
        ) || matches!(self, Self::Rumble(model) if model.supports_static_prefill_batch())
            || matches!(self, Self::WhisperTurbo(model) if model.supports_static_prefill_batch())
    }

    pub fn continuous_decode_is_tensor_batched(&self) -> bool {
        matches!(self, Self::Qwen3(model) if model.continuous_decode_is_tensor_batched())
            || matches!(
                self,
                Self::VibeVoice(_)
                    | Self::GraniteSpeech(_)
                    | Self::GraniteSpeech5(_)
                    | Self::Rumble(_)
                    | Self::NemotronTranscribe(_)
                    | Self::SovTranscribe(_)
                    | Self::WhisperTurbo(_)
                    | Self::CohereTranscribe2(_)
            )
    }

    pub fn continuous_decode_batch_workspace_per_row_bytes(&self) -> Result<u64> {
        match self {
            Self::Qwen3(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Parakeet(_) => Ok(
                crate::models::architectures::parakeet::asr::PARAKEET_RETAINED_WORKSPACE_PER_ROW_BYTES,
            ),
            Self::VibeVoice(model) => model.continuous_decode_workspace_per_row_bytes(),
            Self::GraniteSpeech(model) => model.continuous_decode_workspace_per_row_bytes(),
            Self::GraniteSpeech5(model) => model.continuous_decode_workspace_per_row_bytes(),
            Self::Rumble(model) => model.continuous_decode_workspace_per_row_bytes(),
            Self::NemotronTranscribe(model) => Ok(model.decode_workspace_per_row_bytes()),
            Self::SovTranscribe(model) => Ok(model.decode_workspace_per_row_bytes()),
            Self::WhisperTurbo(model) => model.continuous_decode_workspace_per_row_bytes(),
            Self::CohereTranscribe2(model) => model.continuous_decode_workspace_per_row_bytes(),
            _ => Err(Error::InvalidInput(
                "Loaded ASR model does not expose continuous tensor decode".to_string(),
            )),
        }
    }

    pub fn supports_realtime_stream_decode(&self) -> bool {
        matches!(self, Self::Nemotron(_))
    }

    pub fn conservative_realtime_stream_resource_reservation(
        variant: ModelVariant,
        language: Option<&str>,
        prompt: Option<&str>,
        right_context_frames: Option<usize>,
    ) -> Result<NativeAsrRealtimeResourceReservation> {
        if variant.family() != ModelFamily::NemotronAsr {
            return Err(Error::InvalidInput(
                "Realtime resource reservation is not available for this ASR model".to_string(),
            ));
        }
        Ok(NativeAsrRealtimeResourceReservation::Nemotron(
            NemotronAsrModel::conservative_realtime_stream_resource_reservation(
                language,
                prompt,
                right_context_frames,
            )?,
        ))
    }

    pub fn realtime_stream_resource_reservation(
        &self,
        language: Option<&str>,
        prompt: Option<&str>,
        right_context_frames: Option<usize>,
    ) -> Result<NativeAsrRealtimeResourceReservation> {
        match self {
            Self::Nemotron(model) => Ok(NativeAsrRealtimeResourceReservation::Nemotron(
                model.realtime_stream_resource_reservation(
                    language,
                    prompt,
                    right_context_frames,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "Realtime resource reservation is not available for this ASR model".to_string(),
            )),
        }
    }

    pub fn start_realtime_stream_state(
        &self,
        language: Option<&str>,
        prompt: Option<&str>,
        right_context_frames: Option<usize>,
    ) -> Result<NativeAsrRealtimeState> {
        match self {
            Self::Nemotron(model) => Ok(NativeAsrRealtimeState::Nemotron(
                model.start_stream_state(language, prompt, right_context_frames)?,
            )),
            _ => Err(Error::InvalidInput(
                "Realtime audio stream state is not available for this ASR model".to_string(),
            )),
        }
    }

    pub(crate) fn realtime_physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<NemotronRealtimePhysicalStateSpec> {
        match self {
            Self::Nemotron(model) => model.realtime_physical_state_spec(stage_graphs),
            _ => Err(Error::InvalidInput(
                "Realtime physical state is not available for this ASR model".into(),
            )),
        }
    }

    pub(crate) fn hydrate_realtime_physical_state(
        &self,
        state: &mut NativeAsrRealtimeState,
        runtime: &RetainedTensorStateRuntimeV2,
        transaction: PhysicalStateTransactionId,
    ) -> Result<()> {
        match (self, state) {
            (Self::Nemotron(model), NativeAsrRealtimeState::Nemotron(state)) => {
                model.hydrate_realtime_physical_state(state, runtime, transaction)
            }
            _ => Err(Error::InvalidInput(
                "ASR realtime physical state does not match the loaded model".into(),
            )),
        }
    }

    pub(crate) fn stage_realtime_physical_state(
        &self,
        state: &mut NativeAsrRealtimeState,
        runtime: &RetainedTensorStateRuntimeV2,
        transaction: PhysicalStateTransactionId,
        target_cursor: u64,
    ) -> Result<()> {
        match (self, state) {
            (Self::Nemotron(model), NativeAsrRealtimeState::Nemotron(state)) => {
                model.stage_realtime_physical_state(state, runtime, transaction, target_cursor)
            }
            _ => Err(Error::InvalidInput(
                "ASR realtime physical state does not match the loaded model".into(),
            )),
        }
    }

    pub(crate) fn clear_realtime_tensor_handles(
        &self,
        state: &mut NativeAsrRealtimeState,
    ) -> Result<()> {
        match (self, state) {
            (Self::Nemotron(model), NativeAsrRealtimeState::Nemotron(state)) => {
                model.clear_realtime_tensor_handles(state)
            }
            _ => Err(Error::InvalidInput(
                "ASR realtime physical state does not match the loaded model".into(),
            )),
        }
    }

    pub fn start_realtime_stream_state_with_reservation(
        &self,
        language: Option<&str>,
        prompt: Option<&str>,
        right_context_frames: Option<usize>,
        reservation: NativeAsrRealtimeResourceReservation,
    ) -> Result<NativeAsrRealtimeState> {
        match (self, reservation) {
            (
                Self::Nemotron(model),
                NativeAsrRealtimeResourceReservation::Nemotron(reservation),
            ) => Ok(NativeAsrRealtimeState::Nemotron(
                model.start_stream_state_with_reservation(
                    language,
                    prompt,
                    right_context_frames,
                    reservation,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "Realtime resource reservation does not match the loaded ASR model".to_string(),
            )),
        }
    }

    pub fn push_realtime_stream_samples(
        &self,
        state: &mut NativeAsrRealtimeState,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<Vec<NativeAsrRealtimeEvent>> {
        match (self, state) {
            (Self::Nemotron(model), NativeAsrRealtimeState::Nemotron(state)) => Ok(
                native_realtime_events(model.push_stream_samples(state, samples, sample_rate)?),
            ),
            _ => Err(Error::InvalidInput(
                "ASR realtime stream state does not match loaded ASR model".to_string(),
            )),
        }
    }

    /// Pushes audio into several realtime streams of this model in one model
    /// call, one `(state, samples, sample_rate)` per row; the result holds
    /// each row's events, in row order.
    pub fn push_realtime_stream_samples_batch(
        &self,
        rows: &mut [(&mut NativeAsrRealtimeState, &[f32], u32)],
    ) -> Result<Vec<Vec<NativeAsrRealtimeEvent>>> {
        let Self::Nemotron(model) = self else {
            return Err(Error::InvalidInput(
                "ASR realtime stream state does not match loaded ASR model".to_string(),
            ));
        };
        let mut batch = rows
            .iter_mut()
            .map(|(state, samples, sample_rate)| {
                let NativeAsrRealtimeState::Nemotron(state) = &mut **state;
                NemotronRealtimeBatchRow {
                    state,
                    input: NemotronRealtimeBatchInput::Push {
                        samples,
                        sample_rate: *sample_rate,
                    },
                }
            })
            .collect::<Vec<_>>();
        Ok(model
            .run_realtime_batch(&mut batch)?
            .into_iter()
            .map(native_realtime_events)
            .collect())
    }

    pub fn finish_realtime_stream(
        &self,
        state: &mut NativeAsrRealtimeState,
    ) -> Result<Vec<NativeAsrRealtimeEvent>> {
        match (self, state) {
            (Self::Nemotron(model), NativeAsrRealtimeState::Nemotron(state)) => {
                Ok(native_realtime_events(model.finish_stream(state)?))
            }
            _ => Err(Error::InvalidInput(
                "ASR realtime stream state does not match loaded ASR model".to_string(),
            )),
        }
    }

    pub fn max_audio_seconds_hint(&self) -> Option<f32> {
        match self {
            Self::Qwen3(model) => model.max_audio_seconds_hint(),
            // Parakeet encodes long audio in bounded windows itself, up to the
            // global decoded-audio cap. A hint here would also re-chunk the
            // diarization pipeline's transcription.
            Self::Parakeet(_) => None,
            Self::Nemotron(model) => model.max_audio_seconds_hint(),
            Self::WhisperTurbo(model) => model.max_audio_seconds_hint(),
            Self::VibeVoice(model) => model.max_audio_seconds_hint(),
            Self::GraniteSpeech(model) => model.max_audio_seconds_hint(),
            Self::GraniteSpeech5(model) => model.max_audio_seconds_hint(),
            Self::Rumble(model) => model.max_audio_seconds_hint(),
            Self::CohereTranscribe2(model) => model.max_audio_seconds_hint(),
            Self::NemotronTranscribe(_) => {
                Some(crate::models::architectures::nemotron_transcribe::MAX_AUDIO_SECONDS)
            }
            Self::SovTranscribe(model) => Some(model.window_seconds()),
        }
    }

    /// Audio one invocation may cover for a request, and a cap on each
    /// planned chunk below it. Granite's window depends on the task the
    /// request selects (native word timestamps run a shorter task).
    pub(crate) fn asr_invocation_window(
        &self,
        variant: ModelVariant,
        native_word_timestamps: bool,
    ) -> AsrInvocationWindow {
        match self {
            Self::GraniteSpeech(_) => {
                let plan = granite_speech_request_plan(variant, native_word_timestamps);
                AsrInvocationWindow {
                    max_audio_seconds: Some(plan.max_audio_seconds),
                    max_chunk_seconds: plan.max_chunk_seconds,
                }
            }
            // One pass over up to an hour: the model windows its encoders
            // itself, so the route never chunks.
            Self::NemotronTranscribe(_) => AsrInvocationWindow {
                max_audio_seconds: Some(
                    crate::models::architectures::nemotron_transcribe::MAX_AUDIO_SECONDS,
                ),
                max_chunk_seconds: None,
            },
            // One 30 s window a request: longer audio is cut on speech
            // boundaries and its chunks run as concurrent rows. Every window
            // costs the same 375 audio tokens, so nothing is gained by
            // packing several windows into one row, and uniform rows batch.
            Self::SovTranscribe(model) => AsrInvocationWindow {
                max_audio_seconds: Some(model.window_seconds()),
                max_chunk_seconds: None,
            },
            // IBM decodes segments of up to about two minutes; longer audio
            // is cut by the generic chunk planner.
            Self::GraniteSpeech5(_) => AsrInvocationWindow {
                max_audio_seconds: Some(GRANITE_SPEECH5_MAX_AUDIO_SECONDS),
                max_chunk_seconds: None,
            },
            // One 30 s feature window per invocation; longer audio is cut by
            // the generic chunk planner.
            Self::Rumble(_) => AsrInvocationWindow {
                max_audio_seconds: Some(RUMBLE_MAX_AUDIO_SECONDS),
                max_chunk_seconds: None,
            },
            // Up to 35 s a pass, as the reference splitter allows; longer
            // audio is cut by the generic chunk planner.
            Self::CohereTranscribe2(_) => AsrInvocationWindow {
                max_audio_seconds: Some(COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS),
                max_chunk_seconds: Some(COHERE_TRANSCRIBE2_MAX_CHUNK_SECONDS),
            },
            Self::Qwen3(_)
            | Self::Parakeet(_)
            | Self::Nemotron(_)
            | Self::WhisperTurbo(_)
            | Self::VibeVoice(_) => AsrInvocationWindow {
                max_audio_seconds: self.max_audio_seconds_hint(),
                max_chunk_seconds: None,
            },
        }
    }

    /// Decoder-prompt tokens added per second of audio for families whose
    /// audio is embedded into the autoregressive prompt. `None` means audio
    /// never reaches decoder self-attention (encoder-only, cross-attention,
    /// or stateless families), so context fitting needs no audio budget.
    pub(crate) fn audio_token_rate(&self) -> Option<f32> {
        match self {
            Self::Qwen3(model) => Some(model.audio_token_rate()),
            // Transducer: audio never enters a decoder prompt.
            Self::Parakeet(_) => None,
            Self::Nemotron(_) => None,
            Self::WhisperTurbo(_) => None,
            Self::VibeVoice(model) => Some(model.audio_token_rate()),
            Self::GraniteSpeech(model) => Some(model.audio_token_rate()),
            Self::GraniteSpeech5(model) => Some(model.audio_token_rate()),
            Self::Rumble(model) => Some(model.audio_token_rate()),
            // The decoder reads audio through cross-attention only.
            Self::CohereTranscribe2(_) => None,
            // One token per 80 ms (eight 10 ms mel frames).
            Self::NemotronTranscribe(_) => Some(12.5),
            // 375 tokens per 30 s window (four 20 ms encoder frames each).
            Self::SovTranscribe(model) => Some(model.audio_token_rate()),
        }
    }

    /// The decoder context the checkpoint was built for, before memory
    /// narrows what a load can hold; `None` for families without a
    /// decoder prompt bound.
    pub(crate) fn nominal_decoder_context(&self) -> Option<usize> {
        match self {
            Self::GraniteSpeech(model) => Some(model.nominal_decoder_context()),
            Self::GraniteSpeech5(model) => Some(model.nominal_decoder_context()),
            Self::NemotronTranscribe(model) => Some(model.max_context_tokens()),
            Self::SovTranscribe(model) => Some(model.max_context_tokens()),
            _ => None,
        }
    }

    pub(crate) fn incremental_prompt_token_count(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<usize> {
        match self {
            Self::Qwen3(model) => {
                model.incremental_prompt_token_count(audio, sample_rate, language, prompt)
            }
            _ => Err(Error::InvalidInput(
                "Loaded ASR model does not expose multimodal sequence shape preparation"
                    .to_string(),
            )),
        }
    }

    pub fn start_decode_state(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        max_new_tokens: usize,
    ) -> Result<NativeAsrDecodeState> {
        self.start_decode_state_with_prompt(audio, sample_rate, language, None, max_new_tokens)
    }

    pub fn start_decode_state_with_prompt(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        max_new_tokens: usize,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::NemotronTranscribe(_) => Err(Error::InvalidInput(
                "Nemotron 3.5 Transcribe runs as retained engine rows, not a scalar transcription"
                    .into(),
            )),
            Self::SovTranscribe(_) => Err(Error::InvalidInput(
                "SOV-Transcribe-1 runs as retained engine rows, not a scalar transcription".into(),
            )),
            Self::Qwen3(_) => Err(Error::InvalidInput(
                "Incremental Qwen3 ASR requires scheduler-owned physical state".to_string(),
            )),
            Self::Parakeet(_) => Err(Error::InvalidInput(
                "Incremental decode state is not available for this ASR model".to_string(),
            )),
            Self::Nemotron(model) => Ok(NativeAsrDecodeState::Nemotron(
                model.start_decode_with_prompt(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    max_new_tokens,
                )?,
            )),
            Self::WhisperTurbo(_) => Err(Error::InvalidInput(
                "Incremental decode state is not available for this ASR model".to_string(),
            )),
            Self::VibeVoice(_) => Err(Error::InvalidInput(
                "Incremental decode state is not available for this ASR model".to_string(),
            )),
            Self::GraniteSpeech(_)
            | Self::GraniteSpeech5(_)
            | Self::Rumble(_)
            | Self::CohereTranscribe2(_) => Err(Error::InvalidInput(
                "Incremental decode state is not available for this ASR model".to_string(),
            )),
        }
    }

    /// Prepare Qwen3 ASR's immutable multimodal decoder input while leaving
    /// its scheduler-owned physical KV empty. Exact prompt spans are committed
    /// later through [`Self::continue_resumable_prefill`].
    pub(crate) fn start_resumable_prefill_state_with_prompt_managed(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        max_new_tokens: usize,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::Qwen3(model) => Ok(NativeAsrDecodeState::Qwen3(
                model.begin_resumable_prefill_managed(
                    audio,
                    sample_rate,
                    language,
                    prompt,
                    max_new_tokens,
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "resumable Qwen3 KV prefill was supplied to a non-Qwen3 ASR model".to_string(),
            )),
        }
    }

    pub(crate) fn start_resumable_prefill_from_prepared_audio_managed(
        &self,
        prepared: &Qwen3AsrPreparedAudio,
        language: Option<&str>,
        prompt: Option<&str>,
        max_new_tokens: usize,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::Qwen3(model) => Ok(NativeAsrDecodeState::Qwen3(
                model.begin_resumable_prefill_managed_from_prepared_audio(
                    prepared,
                    language,
                    prompt,
                    max_new_tokens,
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "prepared Qwen3 ASR audio was supplied to another ASR model".to_string(),
            )),
        }
    }

    pub(crate) fn start_decode_state_from_prepared_audio_managed(
        &self,
        prepared: &Qwen3AsrPreparedAudio,
        language: Option<&str>,
        prompt: Option<&str>,
        max_new_tokens: usize,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::Qwen3(model) => Ok(NativeAsrDecodeState::Qwen3(
                model.start_decode_with_prompt_managed_from_prepared_audio(
                    prepared,
                    language,
                    prompt,
                    max_new_tokens,
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "prepared Qwen3 ASR audio was supplied to another ASR model".to_string(),
            )),
        }
    }

    pub(crate) fn start_vibevoice_resumable_prefill_managed(
        &self,
        prepared: Arc<VibeVoiceAsrPreparedArtifact>,
        options: NativeAsrGenerationOptions,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::VibeVoice(model) => Ok(NativeAsrDecodeState::VibeVoice(
                model.begin_resumable_prefill_managed(
                    prepared,
                    vibevoice_asr_options(options),
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "prepared VibeVoice ASR input was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn start_granite_speech_resumable_prefill_managed(
        &self,
        prepared: Arc<GraniteSpeechPreparedPromptArtifact>,
        options: NativeAsrGenerationOptions,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::GraniteSpeech(model) => Ok(NativeAsrDecodeState::GraniteSpeech(
                model.begin_resumable_prefill_managed(
                    prepared,
                    granite_speech_asr_options(options),
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "prepared Granite Speech input was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn start_granite_speech5_resumable_prefill_managed(
        &self,
        prepared: Arc<GraniteSpeech5PreparedPromptArtifact>,
        options: NativeAsrGenerationOptions,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::GraniteSpeech5(model) => Ok(NativeAsrDecodeState::GraniteSpeech5(
                model.begin_resumable_prefill_managed(
                    prepared,
                    GraniteSpeech5GenerationOptions {
                        max_new_tokens: options.max_new_tokens,
                        stop_token_ids: options.stop_token_ids,
                        stop_sequences: options.stop_sequences,
                    },
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "prepared Granite Speech 5.0 input was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn start_rumble_resumable_prefill_managed(
        &self,
        prepared: Arc<RumblePreparedPromptArtifact>,
        options: NativeAsrGenerationOptions,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeAsrDecodeState> {
        match self {
            Self::Rumble(model) => Ok(NativeAsrDecodeState::Rumble(
                model.begin_resumable_prefill_managed(
                    prepared,
                    RumbleGenerationOptions {
                        max_new_tokens: options.max_new_tokens,
                        stop_token_ids: options.stop_token_ids,
                        stop_sequences: options.stop_sequences,
                    },
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "prepared Rumble input was supplied to another ASR model".into(),
            )),
        }
    }

    /// One Rumble request's audio features, computed on the host, and the
    /// retained geometry they give.
    pub(crate) fn rumble_retained_preparation_features(
        &self,
        audio: &[f32],
        sample_rate: u32,
        request: &RumbleRequestOptions,
    ) -> Result<(RumbleAudioFeatures, RumblePreparedGeometry)> {
        match self {
            Self::Rumble(model) => model.retained_preparation_features(audio, sample_rate, request),
            _ => Err(Error::InvalidInput(
                "Rumble features were requested from another ASR model".into(),
            )),
        }
    }

    /// Encodes one Rumble request whose audio features a host worker
    /// computed.
    pub(crate) fn prepare_rumble_prompt_artifact_from_features(
        &self,
        features: &RumbleAudioFeatures,
        request: &RumbleRequestOptions,
    ) -> Result<Arc<RumblePreparedPromptArtifact>> {
        match self {
            Self::Rumble(model) => model.prepare_prompt_artifact_from_features(features, request),
            _ => Err(Error::InvalidInput(
                "Rumble preparation was supplied to another ASR model".into(),
            )),
        }
    }

    /// Encodes several Rumble requests' features in one tower pass.
    pub(crate) fn prepare_rumble_prompt_artifact_batch_from_features(
        &self,
        rows: &[(&RumbleAudioFeatures, &RumbleRequestOptions)],
    ) -> Result<Vec<Arc<RumblePreparedPromptArtifact>>> {
        match self {
            Self::Rumble(model) => model.prepare_prompt_artifact_batch_from_features(rows),
            _ => Err(Error::InvalidInput(
                "Rumble preparation was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn continue_resumable_prefill(
        &self,
        state: &mut NativeAsrDecodeState,
        span_start: usize,
        span_end: usize,
    ) -> Result<bool> {
        match (self, state) {
            (Self::Rumble(model), NativeAsrDecodeState::Rumble(state)) => {
                model.continue_resumable_prefill(state, span_start, span_end)
            }
            (Self::Qwen3(model), NativeAsrDecodeState::Qwen3(state)) => {
                model.continue_resumable_prefill(state, span_start, span_end)
            }
            (Self::VibeVoice(model), NativeAsrDecodeState::VibeVoice(state)) => {
                model.continue_resumable_prefill(state, span_start, span_end)
            }
            (Self::GraniteSpeech(model), NativeAsrDecodeState::GraniteSpeech(state)) => {
                model.continue_resumable_prefill(state, span_start, span_end)
            }
            (Self::GraniteSpeech5(model), NativeAsrDecodeState::GraniteSpeech5(state)) => {
                model.continue_resumable_prefill(state, span_start, span_end)
            }
            _ => Err(Error::InvalidInput(
                "ASR resumable-prefill state does not match loaded ASR model".to_string(),
            )),
        }
    }

    /// Prefill several retained rows' spans `(state, start, end)` in one
    /// model call (Rumble on CUDA); whether each row's prefill is complete.
    pub(crate) fn continue_resumable_prefill_batch(
        &self,
        rows: &mut [(&mut NativeAsrDecodeState, usize, usize)],
    ) -> Result<Vec<bool>> {
        match self {
            Self::Rumble(model) => {
                let mut typed = rows
                    .iter_mut()
                    .map(|(state, start, end)| match &mut **state {
                        NativeAsrDecodeState::Rumble(state) => Ok((state, *start, *end)),
                        _ => Err(Error::InvalidInput(
                            "Rumble prefill batch contains a foreign state".to_string(),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.continue_resumable_prefill_batch(&mut typed)
            }
            _ => Err(Error::InvalidInput(
                "Loaded ASR model does not prefill rows together".to_string(),
            )),
        }
    }

    pub(crate) fn continue_vibevoice_resumable_prefill_retained(
        &self,
        state: &mut NativeAsrDecodeState,
        span_start: usize,
        span_end: usize,
        tokenizer_quantum: Option<VibeVoiceAsrRetainedTokenizerQuantum>,
    ) -> Result<bool> {
        match (self, state) {
            (Self::VibeVoice(model), NativeAsrDecodeState::VibeVoice(state)) => model
                .continue_resumable_prefill_retained(
                    state,
                    span_start,
                    span_end,
                    tokenizer_quantum,
                ),
            _ => Err(Error::InvalidInput(
                "retained VibeVoice prefill state does not match the loaded ASR model".into(),
            )),
        }
    }

    pub(crate) fn prepare_vibevoice_retained_tokenizer_batch(
        &self,
        rows: &[VibeVoiceAsrRetainedPrefillBatchRow],
    ) -> Result<Vec<VibeVoiceAsrPreparedTokenizerSpan>> {
        match self {
            Self::VibeVoice(model) => model.prepare_retained_tokenizer_batch(rows),
            _ => Err(Error::InvalidInput(
                "VibeVoice tokenizer batch was supplied to another ASR model".into(),
            )),
        }
    }

    pub(crate) fn continue_vibevoice_resumable_prefill_prepared(
        &self,
        state: &mut NativeAsrDecodeState,
        span_start: usize,
        span_end: usize,
        tokenizer_quantum: VibeVoiceAsrRetainedTokenizerQuantum,
        prepared: &VibeVoiceAsrPreparedTokenizerSpan,
    ) -> Result<bool> {
        match (self, state) {
            (Self::VibeVoice(model), NativeAsrDecodeState::VibeVoice(state)) => model
                .continue_resumable_prefill_prepared(
                    state,
                    span_start,
                    span_end,
                    tokenizer_quantum,
                    prepared,
                ),
            _ => Err(Error::InvalidInput(
                "prepared VibeVoice tokenizer span does not match the loaded ASR model".into(),
            )),
        }
    }

    pub fn decode_step(&self, state: &mut NativeAsrDecodeState) -> Result<NativeAsrDecodeStep> {
        match (self, state) {
            (Self::Qwen3(model), NativeAsrDecodeState::Qwen3(state)) => {
                let step: Qwen3AsrDecodeStep = model.decode_step(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            (Self::Nemotron(model), NativeAsrDecodeState::Nemotron(state)) => {
                let step: NemotronAsrDecodeStep = model.decode_step(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            (Self::VibeVoice(model), NativeAsrDecodeState::VibeVoice(state)) => {
                let step: VibeVoiceAsrDecodeStep = model.decode_step(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            (Self::GraniteSpeech(model), NativeAsrDecodeState::GraniteSpeech(state)) => {
                let step: GraniteSpeechDecodeStep = model.decode_step(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            (Self::GraniteSpeech5(model), NativeAsrDecodeState::GraniteSpeech5(state)) => {
                let step: GraniteSpeech5DecodeStep = model.decode_step(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            (Self::Rumble(model), NativeAsrDecodeState::Rumble(state)) => {
                let step: RumbleDecodeStep = model.decode_step(state)?;
                Ok(NativeAsrDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    finished: step.finished,
                })
            }
            _ => Err(Error::InvalidInput(
                "ASR decode state does not match loaded ASR model".to_string(),
            )),
        }
    }

    pub(crate) fn decode_step_batch(
        &self,
        states: &mut [&mut NativeAsrDecodeState],
    ) -> Result<Vec<NativeAsrDecodeStep>> {
        match self {
            Self::Qwen3(model) => {
                let mut typed = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        NativeAsrDecodeState::Qwen3(state) => Ok(state),
                        _ => Err(Error::InvalidInput(
                            "continuous Qwen3 ASR batch contains a foreign state".to_string(),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.decode_step_batch(&mut typed).map(|steps| {
                    steps
                        .into_iter()
                        .map(|step| NativeAsrDecodeStep {
                            delta: step.delta,
                            text: step.text,
                            tokens_generated: step.tokens_generated,
                            finished: step.finished,
                        })
                        .collect()
                })
            }
            Self::VibeVoice(model) => {
                let mut typed = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        NativeAsrDecodeState::VibeVoice(state) => Ok(state),
                        _ => Err(Error::InvalidInput(
                            "continuous VibeVoice ASR batch contains a foreign state".to_string(),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.decode_step_batch(&mut typed).map(|steps| {
                    steps
                        .into_iter()
                        .map(|step| NativeAsrDecodeStep {
                            delta: step.delta,
                            text: step.text,
                            tokens_generated: step.tokens_generated,
                            finished: step.finished,
                        })
                        .collect()
                })
            }
            Self::GraniteSpeech(model) => {
                let mut typed = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        NativeAsrDecodeState::GraniteSpeech(state) => Ok(state),
                        _ => Err(Error::InvalidInput(
                            "continuous Granite Speech ASR batch contains a foreign state"
                                .to_string(),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.decode_step_batch(&mut typed).map(|steps| {
                    steps
                        .into_iter()
                        .map(|step| NativeAsrDecodeStep {
                            delta: step.delta,
                            text: step.text,
                            tokens_generated: step.tokens_generated,
                            finished: step.finished,
                        })
                        .collect()
                })
            }
            Self::Rumble(model) => {
                let mut typed = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        NativeAsrDecodeState::Rumble(state) => Ok(state),
                        _ => Err(Error::InvalidInput(
                            "continuous Rumble ASR batch contains a foreign state".to_string(),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.decode_step_batch(&mut typed).map(|steps| {
                    steps
                        .into_iter()
                        .map(|step| NativeAsrDecodeStep {
                            delta: step.delta,
                            text: step.text,
                            tokens_generated: step.tokens_generated,
                            finished: step.finished,
                        })
                        .collect()
                })
            }
            Self::GraniteSpeech5(model) => {
                let mut typed = states
                    .iter_mut()
                    .map(|state| match &mut **state {
                        NativeAsrDecodeState::GraniteSpeech5(state) => Ok(state),
                        _ => Err(Error::InvalidInput(
                            "continuous Granite Speech 5.0 ASR batch contains a foreign state"
                                .to_string(),
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                model.decode_step_batch(&mut typed).map(|steps| {
                    steps
                        .into_iter()
                        .map(|step| NativeAsrDecodeStep {
                            delta: step.delta,
                            text: step.text,
                            tokens_generated: step.tokens_generated,
                            finished: step.finished,
                        })
                        .collect()
                })
            }
            _ => Err(Error::InvalidInput(
                "Loaded ASR model does not expose continuous tensor decode".to_string(),
            )),
        }
    }
}

/// The error of an LFM2.5-Audio retained or interleaved path called on
/// LFM3-Audio, which runs atomic invocations only.
fn lfm25_audio_only() -> Error {
    Error::InvalidInput("this audio-chat path serves LFM2.5-Audio only".into())
}

fn lfm25_audio_asr_long_form_config() -> AsrLongFormConfig {
    static CONFIG: crate::env::ReadOnce<AsrLongFormConfig> =
        crate::env::ReadOnce::new(lfm25_audio_asr_long_form_config_from_env);
    CONFIG.get()
}

fn lfm25_audio_asr_long_form_config_from_env() -> AsrLongFormConfig {
    let mut cfg = AsrLongFormConfig::default();
    if let Some(value) = env_positive_f32("IZWI_ASR_CHUNK_TARGET_SECS") {
        cfg.target_chunk_secs = value;
    }
    if let Some(value) = env_positive_f32("IZWI_ASR_CHUNK_MAX_SECS") {
        cfg.hard_max_chunk_secs = value;
    }
    if let Some(value) = env_positive_f32("IZWI_ASR_CHUNK_OVERLAP_SECS") {
        cfg.overlap_secs = value;
    }
    if let Some(value) = env_positive_f32("IZWI_LFM25_ASR_CHUNK_TARGET_SECS") {
        cfg.target_chunk_secs = value;
    }
    if let Some(value) = env_positive_f32("IZWI_LFM25_ASR_CHUNK_MAX_SECS") {
        cfg.hard_max_chunk_secs = value;
    }
    if let Some(value) = env_positive_f32("IZWI_LFM25_ASR_CHUNK_OVERLAP_SECS") {
        cfg.overlap_secs = value;
    }
    if cfg.hard_max_chunk_secs < cfg.min_chunk_secs {
        cfg.hard_max_chunk_secs = cfg.min_chunk_secs;
    }
    cfg.target_chunk_secs = cfg
        .target_chunk_secs
        .max(cfg.min_chunk_secs.max(1.0))
        .min(cfg.hard_max_chunk_secs);
    cfg.overlap_secs = cfg.overlap_secs.clamp(0.0, cfg.target_chunk_secs * 0.45);
    cfg
}

fn lfm25_audio_asr_single_pass_max_new_tokens(max_tokens: Option<usize>) -> usize {
    static ENV_MAX_NEW_TOKENS: crate::env::ReadOnce<Option<usize>> =
        crate::env::ReadOnce::new(|| env_positive_usize("IZWI_LFM25_ASR_MAX_NEW_TOKENS"));
    max_tokens
        .or_else(|| ENV_MAX_NEW_TOKENS.get())
        .unwrap_or(LFM25_AUDIO_ASR_DEFAULT_MAX_NEW_TOKENS)
        .max(1)
}

fn lfm25_audio_asr_chunk_max_new_tokens(duration_secs: f32, max_tokens: Option<usize>) -> usize {
    if let Some(max_tokens) = max_tokens {
        return max_tokens.max(1);
    }
    static ENV_CHUNK_MAX_NEW_TOKENS: crate::env::ReadOnce<Option<usize>> =
        crate::env::ReadOnce::new(|| env_positive_usize("IZWI_LFM25_ASR_CHUNK_MAX_NEW_TOKENS"));
    if let Some(max_tokens) = ENV_CHUNK_MAX_NEW_TOKENS.get() {
        return max_tokens;
    }

    let duration_budget = if duration_secs.is_finite() && duration_secs > 0.0 {
        (duration_secs * LFM25_AUDIO_ASR_TOKENS_PER_SECOND).ceil() as usize
    } else {
        0
    };
    duration_budget.clamp(
        LFM25_AUDIO_ASR_MIN_CHUNK_NEW_TOKENS,
        LFM25_AUDIO_ASR_MAX_CHUNK_NEW_TOKENS,
    )
}

fn audio_duration_secs(audio: &[f32], sample_rate: u32) -> f32 {
    if sample_rate > 0 {
        audio.len() as f32 / sample_rate as f32
    } else {
        0.0
    }
}

fn samples_to_seconds_f64(samples: usize, sample_rate: u32) -> f64 {
    if sample_rate > 0 {
        samples as f64 / sample_rate as f64
    } else {
        0.0
    }
}

fn env_positive_f32(key: &str) -> Option<f32> {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.trim().parse::<f32>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
}

fn env_positive_usize(key: &str) -> Option<usize> {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
}

impl NativeAudioChatModel {
    pub(crate) fn retained_asr_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<Lfm25AudioRetainedStateSpec> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_state_spec(Lfm25AudioRetainedMode::Asr, stage_graphs)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn retained_tts_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<Lfm25AudioRetainedStateSpec> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_state_spec(Lfm25AudioRetainedMode::Tts, stage_graphs)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn prepare_lfm25_audio_tts_artifact(
        &self,
        messages: &[ChatMessage],
    ) -> Result<Arc<Lfm25AudioPreparedTtsArtifact>> {
        match self {
            Self::Lfm25Audio(model) => model.prepare_lfm25_audio_tts_artifact(messages),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_stage_ceiling(&self) -> Result<Lfm25AudioTtsStageCeiling> {
        match self {
            Self::Lfm25Audio(model) => model.tts_stage_ceiling(),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_preparation_envelope(
        &self,
        messages: &[ChatMessage],
    ) -> Result<Lfm25AudioTtsPreparationEnvelope> {
        match self {
            Self::Lfm25Audio(model) => model.tts_preparation_envelope(messages),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_prefill_resource_envelope(
        &self,
        start: usize,
        tokens: usize,
        prompt_tokens: usize,
    ) -> Result<Lfm25AudioTtsStepResourceEnvelope> {
        match self {
            Self::Lfm25Audio(model) => {
                model.tts_prefill_resource_envelope(start, tokens, prompt_tokens)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_decode_resource_envelope(
        &self,
        position: usize,
        include_depthformer: bool,
    ) -> Result<Lfm25AudioTtsStepResourceEnvelope> {
        match self {
            Self::Lfm25Audio(model) => {
                model.tts_decode_resource_envelope(position, include_depthformer)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn new_lfm25_audio_retained_tts_state(
        &self,
        artifact: Arc<Lfm25AudioPreparedTtsArtifact>,
        requested_max_new_tokens: usize,
        generation: Lfm25AudioGenerationConfig,
    ) -> Result<Lfm25AudioTtsRetainedState> {
        match self {
            Self::Lfm25Audio(model) => {
                model.new_retained_tts_state(artifact, requested_max_new_tokens, generation)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_prefill_step(
        &self,
        state: &mut Lfm25AudioTtsRetainedState,
        main: &mut PhysicalPagedKvCache,
        checkpoint: &Lfm25AudioTtsQuantumCheckpoint,
        max_tokens: usize,
    ) -> Result<Lfm25AudioTtsPrefillStep> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_tts_prefill_step(state, main, checkpoint, max_tokens)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_prefill_batch(
        &self,
        states: &mut [&mut Lfm25AudioTtsRetainedState],
        mains: &mut [&mut PhysicalPagedKvCache],
        checkpoints: &[&Lfm25AudioTtsQuantumCheckpoint],
        max_tokens: &[usize],
    ) -> Result<Lfm25AudioTtsPrefillBatch> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_tts_prefill_batch(states, mains, checkpoints, max_tokens)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_decode_step(
        &self,
        state: &mut Lfm25AudioTtsRetainedState,
        main: &mut PhysicalPagedKvCache,
        depthformer: Option<&mut PhysicalPagedKvCache>,
        checkpoint: &Lfm25AudioTtsQuantumCheckpoint,
    ) -> Result<Lfm25AudioTtsDecodeStep> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_tts_decode_step(state, main, depthformer, checkpoint)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_audio_decode_batch(
        &self,
        states: &mut [&mut Lfm25AudioTtsRetainedState],
        mains: &mut [&mut PhysicalPagedKvCache],
        depthformers: &mut [&mut PhysicalPagedKvCache],
        checkpoints: &[&Lfm25AudioTtsQuantumCheckpoint],
    ) -> Result<Lfm25AudioTtsDecodeBatch> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_tts_audio_decode_batch(states, mains, depthformers, checkpoints)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_text_decode_batch(
        &self,
        states: &mut [&mut Lfm25AudioTtsRetainedState],
        mains: &mut [&mut PhysicalPagedKvCache],
        checkpoints: &[&Lfm25AudioTtsQuantumCheckpoint],
    ) -> Result<Lfm25AudioTtsDecodeBatch> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_tts_text_decode_batch(states, mains, checkpoints)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn detokenize_lfm25_audio_retained_tts_state(
        &self,
        state: &Lfm25AudioTtsRetainedState,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Lfm25Audio(model) => model.detokenize_retained_tts_state(state),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    /// The audio of the codes committed since the last call (LFT-5), for a
    /// streamed request in place of the whole-utterance detokenize.
    pub(crate) fn stream_lfm25_audio_retained_tts_audio(
        &self,
        state: &mut Lfm25AudioTtsRetainedState,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Lfm25Audio(model) => model.stream_retained_tts_audio(state),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_tts_output_sample_rate(&self) -> u32 {
        match self {
            Self::Lfm25Audio(model) => model.decoder_config().output_sample_rate,
            Self::Lfm3Audio(_) => 24_000,
        }
    }

    /// ASR route capabilities: LFM2.5 Audio sets no invocation window and
    /// chunks long audio with its own long-form config; LFM3-Audio
    /// transcribes one clip of at most 30 s per invocation.
    pub(crate) fn asr_route_capabilities(&self) -> crate::engine::AsrRouteCapabilities {
        match self {
            Self::Lfm25Audio(_) => {
                crate::engine::AsrRouteCapabilities::for_family(ModelFamily::Lfm25Audio, None)
                    .with_chunk_config(lfm25_audio_asr_long_form_config())
            }
            Self::Lfm3Audio(_) => crate::engine::AsrRouteCapabilities::for_family(
                ModelFamily::Lfm3Audio,
                Some(crate::models::architectures::lfm3_audio::model::LFM3_AUDIO_MAX_CLIP_SECS),
            ),
        }
    }

    /// Decode budget for one long-form chunk of `duration_secs` audio, or the
    /// caller's limit.
    pub(crate) fn lfm25_audio_asr_chunk_max_new_tokens(
        &self,
        duration_secs: f32,
        max_tokens: Option<usize>,
    ) -> usize {
        lfm25_audio_asr_chunk_max_new_tokens(duration_secs, max_tokens)
    }

    pub(crate) fn prepare_lfm25_audio_asr_artifact(
        &self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<Arc<Lfm25AudioPreparedAsrArtifact>> {
        match self {
            Self::Lfm25Audio(model) => model.prepare_asr_artifact(audio, sample_rate),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_preparation_stage_ceiling(
        &self,
    ) -> Result<Lfm25AudioAsrPreparationStageCeiling> {
        match self {
            Self::Lfm25Audio(model) => model.asr_preparation_stage_ceiling(),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_preparation_resource_envelope(
        &self,
        source_samples: usize,
        source_sample_rate: u32,
    ) -> Result<Lfm25AudioAsrPreparationResourceEnvelope> {
        match self {
            Self::Lfm25Audio(model) => {
                model.asr_preparation_resource_envelope(source_samples, source_sample_rate)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn new_lfm25_audio_retained_asr_state(
        &self,
        artifact: Arc<Lfm25AudioPreparedAsrArtifact>,
        requested_max_new_tokens: usize,
    ) -> Result<Lfm25AudioAsrRetainedState> {
        match self {
            Self::Lfm25Audio(model) => {
                model.new_retained_asr_state(artifact, requested_max_new_tokens)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_prefill_resource_envelope(
        &self,
        start: usize,
        tokens: usize,
        prompt_tokens: usize,
    ) -> Result<Lfm25AudioAsrStepResourceEnvelope> {
        match self {
            Self::Lfm25Audio(model) => {
                model.asr_prefill_resource_envelope(start, tokens, prompt_tokens)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_decode_resource_envelope(
        &self,
        position: usize,
    ) -> Result<Lfm25AudioAsrStepResourceEnvelope> {
        match self {
            Self::Lfm25Audio(model) => model.asr_decode_resource_envelope(position),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_prefill_step(
        &self,
        state: &mut Lfm25AudioAsrRetainedState,
        cache: &mut PhysicalPagedKvCache,
        checkpoint: &Lfm25AudioAsrQuantumCheckpoint,
        max_tokens: usize,
    ) -> Result<Lfm25AudioAsrPrefillStep> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_asr_prefill_step(state, cache, checkpoint, max_tokens)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_prefill_batch(
        &self,
        states: &mut [&mut Lfm25AudioAsrRetainedState],
        caches: &mut [&mut PhysicalPagedKvCache],
        checkpoints: &[&Lfm25AudioAsrQuantumCheckpoint],
        max_tokens: &[usize],
    ) -> Result<Lfm25AudioAsrPrefillBatch> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_asr_prefill_batch(states, caches, checkpoints, max_tokens)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_decode_step(
        &self,
        state: &mut Lfm25AudioAsrRetainedState,
        cache: &mut PhysicalPagedKvCache,
        checkpoint: &Lfm25AudioAsrQuantumCheckpoint,
    ) -> Result<Lfm25AudioAsrDecodeStep> {
        match self {
            Self::Lfm25Audio(model) => model.retained_asr_decode_step(state, cache, checkpoint),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_decode_will_append(
        &self,
        state: &Lfm25AudioAsrRetainedState,
    ) -> Result<bool> {
        match self {
            Self::Lfm25Audio(model) => model.retained_asr_decode_will_append(state),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn lfm25_audio_asr_decode_append_batch(
        &self,
        states: &mut [&mut Lfm25AudioAsrRetainedState],
        caches: &mut [&mut PhysicalPagedKvCache],
        checkpoints: &[&Lfm25AudioAsrQuantumCheckpoint],
    ) -> Result<Vec<Lfm25AudioAsrDecodeStep>> {
        match self {
            Self::Lfm25Audio(model) => {
                model.retained_asr_decode_append_batch(states, caches, checkpoints)
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    pub(crate) fn physical_state_spec(
        &self,
        mode: Lfm25AudioStateMode,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<Lfm25AudioPhysicalStateSpec> {
        match self {
            Self::Lfm25Audio(model) => model.physical_state_spec(mode, stage_graphs),
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    /// LFM3-Audio speech or transcription as retained rows (see
    /// [`lfm3_audio_retained_state_spec`]).
    pub(crate) fn lfm3_audio_retained_state_spec(
        &self,
        workload: Lfm3AudioWorkload,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<crate::models::architectures::lfm25_audio::physical::Lfm25AudioRetainedStateSpec>
    {
        let model = self.lfm3_audio()?;
        crate::models::architectures::lfm3_audio::physical::lfm3_audio_retained_state_spec(
            model.lm_config(),
            workload,
            lfm3_audio_kv_dtype(BackendKind::from(model.device().kind)),
            stage_graphs,
        )
    }

    /// The LFM3-Audio model, for its retained rows.
    pub(crate) fn lfm3_audio(
        &self,
    ) -> Result<&crate::models::architectures::lfm3_audio::model::Lfm3AudioModel> {
        match self {
            Self::Lfm3Audio(model) => Ok(model),
            Self::Lfm25Audio(_) => Err(Error::InvalidInput(
                "LFM2.5-Audio is not an LFM3-Audio model".into(),
            )),
        }
    }

    pub(crate) fn generate_sequential_with_callback_from_invocation_workspace(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        leases: &mut InvocationWorkspaceLeaseSetV2,
        on_text_delta: &mut dyn FnMut(&str),
    ) -> Result<NativeAudioChatGeneration> {
        match self {
            Self::Lfm25Audio(model) => {
                let (attention, shortconv, depthformer) = leases.lease_triplet_mut(
                    LFM25_MAIN_ATTENTION_STATE_DOMAIN,
                    LFM25_MAIN_SHORTCONV_STATE_DOMAIN,
                    LFM25_DEPTHFORMER_STATE_DOMAIN,
                )?;
                let output = model.generate_sequential_with_config_and_callback_physical(
                    messages,
                    max_new_tokens,
                    &Lfm25AudioGenerationConfig::default(),
                    attention.paged_cache_mut()?,
                    shortconv.typed_mut::<InvocationTensorLease>()?,
                    depthformer.paged_cache_mut()?,
                    on_text_delta,
                )?;
                Ok(NativeAudioChatGeneration {
                    text: output.text,
                    prompt_tokens: output.prompt_tokens,
                    tokens_generated: output.tokens_generated,
                    audio_frames_generated: output.audio_frames_generated,
                    samples: output.samples,
                    sample_rate: output.sample_rate,
                    diagnostics: output.diagnostics,
                })
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_interleaved_with_config_and_callback_from_invocation_workspace(
        &self,
        history_messages: &[ChatMessage],
        audio: &[f32],
        sample_rate: u32,
        max_new_tokens: usize,
        system_prompt: Option<&str>,
        generation_config: &Lfm25AudioGenerationConfig,
        stream_config: &Lfm25AudioStreamConfig,
        decode_partial_audio: bool,
        leases: &mut InvocationWorkspaceLeaseSetV2,
        should_stop: &mut dyn FnMut() -> bool,
        on_text_delta: &mut dyn FnMut(&str),
        on_audio_samples: &mut dyn FnMut(&[f32]),
    ) -> Result<NativeAudioChatGeneration> {
        match self {
            Self::Lfm25Audio(model) => {
                let (attention, shortconv, depthformer) = leases.lease_triplet_mut(
                    LFM25_MAIN_ATTENTION_STATE_DOMAIN,
                    LFM25_MAIN_SHORTCONV_STATE_DOMAIN,
                    LFM25_DEPTHFORMER_STATE_DOMAIN,
                )?;
                let output = model.generate_interleaved_with_config_and_callback_physical(
                    history_messages,
                    audio,
                    sample_rate,
                    max_new_tokens,
                    system_prompt,
                    generation_config,
                    stream_config,
                    decode_partial_audio,
                    attention.paged_cache_mut()?,
                    shortconv.typed_mut::<InvocationTensorLease>()?,
                    depthformer.paged_cache_mut()?,
                    should_stop,
                    on_text_delta,
                    on_audio_samples,
                )?;
                Ok(NativeAudioChatGeneration {
                    text: output.text,
                    prompt_tokens: output.prompt_tokens,
                    tokens_generated: output.tokens_generated,
                    audio_frames_generated: output.audio_frames_generated,
                    samples: output.samples,
                    sample_rate: output.sample_rate,
                    diagnostics: output.diagnostics,
                })
            }
            Self::Lfm3Audio(_) => Err(lfm25_audio_only()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn transcribe_with_callback_and_max_tokens_from_invocation_workspace(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        max_tokens: Option<usize>,
        leases: &mut InvocationWorkspaceLeaseSetV2,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<NativeAsrTranscription> {
        if let Self::Lfm3Audio(model) = self {
            let (attention, shortconv) = leases.lease_pair_mut(
                LFM25_MAIN_ATTENTION_STATE_DOMAIN,
                LFM25_MAIN_SHORTCONV_STATE_DOMAIN,
            )?;
            let mut state = InvocationLmState {
                cache: attention.paged_cache_mut()?,
                shortconv: shortconv.typed_mut::<InvocationTensorLease>()?,
            };
            let (text, diagnostics) = model.transcribe(
                audio,
                sample_rate,
                language,
                max_tokens,
                &mut state,
                &mut || false,
                on_delta,
            )?;
            return Ok(NativeAsrTranscription {
                text,
                language: None,
                diagnostics: Some(diagnostics),
            });
        }
        self.transcribe_long_form_with_callback_from_invocation_workspace(
            audio,
            sample_rate,
            max_tokens,
            leases,
            on_delta,
        )
    }

    /// One LFM3-Audio clip (at most 30 s), greedy, on the main backbone's
    /// invocation workspace: at most `max_tokens` text tokens (from the
    /// clip's length when `None`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lfm3_audio_transcribe_clip_from_invocation_workspace(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        max_tokens: Option<usize>,
        leases: &mut InvocationWorkspaceLeaseSetV2,
        should_stop: &mut dyn FnMut() -> bool,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<NativeAsrTranscription> {
        let model = self.lfm3_audio()?;
        let (attention, shortconv) = leases.lease_pair_mut(
            LFM25_MAIN_ATTENTION_STATE_DOMAIN,
            LFM25_MAIN_SHORTCONV_STATE_DOMAIN,
        )?;
        let mut state = InvocationLmState {
            cache: attention.paged_cache_mut()?,
            shortconv: shortconv.typed_mut::<InvocationTensorLease>()?,
        };
        let seconds = audio.len() as f32 / sample_rate.max(1) as f32;
        let budget = max_tokens.unwrap_or_else(|| {
            crate::models::architectures::lfm3_audio::model::lfm3_audio_asr_max_tokens(seconds)
        });
        let output = model.transcribe_clip(
            audio,
            sample_rate,
            language,
            budget,
            &mut state,
            should_stop,
            on_delta,
        )?;
        if output.stop_reason == "cancelled" {
            return Err(Error::Cancelled(
                "LFM3-Audio transcription cancelled".into(),
            ));
        }
        Ok(NativeAsrTranscription {
            text: output.text.trim().to_string(),
            language: None,
            diagnostics: Some(serde_json::json!({
                "model": "lfm3_audio",
                "task": "asr",
                "max_new_tokens": budget,
                "stop_reason": output.stop_reason,
            })),
        })
    }

    pub(crate) fn transcribe_single_pass_with_callback_and_options_from_invocation_workspace(
        &self,
        audio: &[f32],
        sample_rate: u32,
        options: NativeAsrGenerationOptions,
        leases: &mut InvocationWorkspaceLeaseSetV2,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<NativeAsrTranscription> {
        match self {
            Self::Lfm25Audio(model) => {
                let (attention, shortconv) = leases.lease_pair_mut(
                    LFM25_MAIN_ATTENTION_STATE_DOMAIN,
                    LFM25_MAIN_SHORTCONV_STATE_DOMAIN,
                )?;
                let output = model.transcribe_to_output_with_callback_physical(
                    audio,
                    sample_rate,
                    options.max_new_tokens.max(1),
                    attention.paged_cache_mut()?,
                    shortconv.typed_mut::<InvocationTensorLease>()?,
                    on_delta,
                )?;
                Ok(NativeAsrTranscription {
                    text: output.text,
                    language: None,
                    diagnostics: output.diagnostics,
                })
            }
            Self::Lfm3Audio(model) => {
                let (attention, shortconv) = leases.lease_pair_mut(
                    LFM25_MAIN_ATTENTION_STATE_DOMAIN,
                    LFM25_MAIN_SHORTCONV_STATE_DOMAIN,
                )?;
                let mut state = InvocationLmState {
                    cache: attention.paged_cache_mut()?,
                    shortconv: shortconv.typed_mut::<InvocationTensorLease>()?,
                };
                let output = model.transcribe_clip(
                    audio,
                    sample_rate,
                    None,
                    options.max_new_tokens.max(1),
                    &mut state,
                    &mut || false,
                    on_delta,
                )?;
                Ok(NativeAsrTranscription {
                    text: output.text.trim().to_string(),
                    language: None,
                    diagnostics: None,
                })
            }
        }
    }

    pub(crate) fn transcribe_long_form_with_callback_from_invocation_workspace(
        &self,
        audio: &[f32],
        sample_rate: u32,
        max_tokens: Option<usize>,
        leases: &mut InvocationWorkspaceLeaseSetV2,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<NativeAsrTranscription> {
        if let Self::Lfm3Audio(_) = self {
            return self.transcribe_with_callback_and_max_tokens_from_invocation_workspace(
                audio,
                sample_rate,
                None,
                max_tokens,
                leases,
                on_delta,
            );
        }
        let duration_secs = audio_duration_secs(audio, sample_rate);
        let chunk_cfg = lfm25_audio_asr_long_form_config();
        let chunks = plan_audio_chunks(audio, sample_rate, &chunk_cfg, None);
        if chunks.len() <= 1 {
            return self
                .transcribe_single_pass_with_callback_and_options_from_invocation_workspace(
                    audio,
                    sample_rate,
                    NativeAsrGenerationOptions {
                        max_new_tokens: lfm25_audio_asr_single_pass_max_new_tokens(max_tokens),
                        ..NativeAsrGenerationOptions::default()
                    },
                    leases,
                    on_delta,
                );
        }

        let mut assembler = TranscriptAssembler::new(chunk_cfg.clone());
        let mut chunk_diagnostics = Vec::with_capacity(chunks.len());
        for (idx, chunk) in chunks.iter().enumerate() {
            if chunk.end_sample <= chunk.start_sample || chunk.end_sample > audio.len() {
                chunk_diagnostics.push(serde_json::json!({
                    "index": idx,
                    "skipped": true,
                    "skip_reason": "invalid_bounds",
                    "start_sample": chunk.start_sample,
                    "end_sample": chunk.end_sample
                }));
                continue;
            }

            let chunk_audio = &audio[chunk.start_sample..chunk.end_sample];
            let chunk_duration_secs = audio_duration_secs(chunk_audio, sample_rate);
            let chunk_max_tokens =
                lfm25_audio_asr_chunk_max_new_tokens(chunk_duration_secs, max_tokens);
            let output = self
                .transcribe_single_pass_with_callback_and_options_from_invocation_workspace(
                    chunk_audio,
                    sample_rate,
                    NativeAsrGenerationOptions {
                        max_new_tokens: chunk_max_tokens,
                        ..NativeAsrGenerationOptions::default()
                    },
                    leases,
                    &mut |_delta| {},
                )?;
            let delta = assembler.push_chunk_text(&output.text);
            if !delta.is_empty() {
                on_delta(&delta);
            }

            chunk_diagnostics.push(serde_json::json!({
                "index": idx,
                "start_sample": chunk.start_sample,
                "end_sample": chunk.end_sample,
                "start_seconds": samples_to_seconds_f64(chunk.start_sample, sample_rate),
                "end_seconds": samples_to_seconds_f64(chunk.end_sample, sample_rate),
                "duration_seconds": chunk_duration_secs,
                "max_new_tokens": chunk_max_tokens,
                "text_chars": output.text.len(),
                "model_diagnostics": output.diagnostics
            }));
        }

        Ok(NativeAsrTranscription {
            text: assembler.text().to_string(),
            language: None,
            diagnostics: Some(serde_json::json!({
                "model": "lfm25_audio",
                "task": "asr",
                "chunking": {
                    "enabled": true,
                    "planner": "duration",
                    "input_samples": audio.len(),
                    "input_sample_rate": sample_rate,
                    "duration_seconds": duration_secs,
                    "target_chunk_seconds": chunk_cfg.target_chunk_secs,
                    "hard_max_chunk_seconds": chunk_cfg.hard_max_chunk_secs,
                    "overlap_seconds": chunk_cfg.overlap_secs,
                    "chunks": chunks.iter().map(|chunk| serde_json::json!({
                        "start_sample": chunk.start_sample,
                        "end_sample": chunk.end_sample,
                        "start_seconds": samples_to_seconds_f64(chunk.start_sample, sample_rate),
                        "end_seconds": samples_to_seconds_f64(chunk.end_sample, sample_rate),
                    })).collect::<Vec<_>>(),
                    "chunk_transcriptions": chunk_diagnostics
                },
                "decode": {
                    "requested_max_tokens": max_tokens,
                    "default_single_pass_max_tokens": LFM25_AUDIO_ASR_DEFAULT_MAX_NEW_TOKENS,
                    "chunk_tokens_per_second": LFM25_AUDIO_ASR_TOKENS_PER_SECOND,
                    "chunk_min_new_tokens": LFM25_AUDIO_ASR_MIN_CHUNK_NEW_TOKENS,
                    "chunk_max_new_tokens": LFM25_AUDIO_ASR_MAX_CHUNK_NEW_TOKENS
                }
            })),
        })
    }
}

impl NativeDiarizationModel {
    pub fn family_diagnostics(&self) -> Value {
        match self {
            Self::Sortformer(model) => model.family_diagnostics(),
        }
    }

    pub(crate) fn physical_state_spec(
        &self,
        stage_graphs: &[&[StageDescriptor]],
    ) -> Result<SortformerPhysicalStateSpec> {
        match self {
            Self::Sortformer(model) => model.physical_state_spec(stage_graphs),
        }
    }

    pub fn diarize(
        &self,
        audio: &[f32],
        sample_rate: u32,
        config: &DiarizationConfig,
    ) -> Result<DiarizationResult> {
        match self {
            Self::Sortformer(model) => model.diarize(audio, sample_rate, config),
        }
    }

    pub fn workspace_estimate(
        &self,
        target_sample_count: usize,
    ) -> Result<SortformerWorkspaceEstimate> {
        match self {
            Self::Sortformer(model) => model.workspace_estimate(target_sample_count),
        }
    }

    pub fn diarize_with_workspace_observer<F>(
        &self,
        audio: &[f32],
        sample_rate: u32,
        config: &DiarizationConfig,
        observer: F,
    ) -> Result<DiarizationResult>
    where
        F: FnMut(SortformerWorkspaceEvent) -> Result<()>,
    {
        match self {
            Self::Sortformer(model) => {
                model.diarize_with_workspace_observer(audio, sample_rate, config, observer)
            }
        }
    }

    /// Start a diarization that runs in steps of about `step_audio_secs`
    /// of audio each (PIPE-8).
    pub(crate) fn begin_stream(
        &self,
        audio: &[f32],
        config: &DiarizationConfig,
        step_audio_secs: f32,
    ) -> Result<SortformerStream> {
        match self {
            Self::Sortformer(model) => model.begin_stream(audio, config, step_audio_secs),
        }
    }

    pub(crate) fn advance_stream<F>(
        &self,
        stream: &mut SortformerStream,
        audio: &[f32],
        observer: F,
    ) -> Result<()>
    where
        F: FnMut(SortformerWorkspaceEvent) -> Result<()>,
    {
        match self {
            Self::Sortformer(model) => model.advance_stream(stream, audio, observer),
        }
    }

    pub(crate) fn finish_stream_physical<F>(
        &self,
        stream: SortformerStream,
        audio: &[f32],
        config: &DiarizationConfig,
        state: &mut InvocationTensorLease,
        observer: F,
    ) -> Result<DiarizationResult>
    where
        F: FnMut(SortformerWorkspaceEvent) -> Result<()>,
    {
        match self {
            Self::Sortformer(model) => {
                model.finish_stream_physical(stream, audio, config, state, observer)
            }
        }
    }
}

pub enum NativeChatModel {
    Qwen3(Qwen3ChatModel),
    Qwen35(Qwen35ChatModel),
    Qwen36Moe(Qwen36MoeChatModel),
    Qwen38(Qwen38ChatModel),
    Gemma3(Gemma3ChatModel),
    Inkling2(Inkling2ChatModel),
    SovOmni(SovOmniChatModel),
    Qwen4(Qwen4ChatModel),
    Lfm2(Lfm2ChatModel),
}

impl NativeChatModel {
    /// Native context carried by the exact loaded checkpoint. This deliberately
    /// excludes optional rope-scaling modes that the local adapter has not
    /// implemented.
    pub fn max_context_tokens(&self) -> Result<usize> {
        match self {
            Self::Qwen3(model) => model.max_context_tokens(),
            Self::Qwen35(model) => model.max_context_tokens(),
            Self::Qwen36Moe(model) => model.max_context_tokens(),
            Self::Qwen38(model) => model.max_context_tokens(),
            Self::Gemma3(model) => model.max_context_tokens(),
            Self::Inkling2(model) => model.max_context_tokens(),
            Self::SovOmni(model) => model.max_context_tokens(),
            Self::Qwen4(model) => model.max_context_tokens(),
            Self::Lfm2(model) => model.max_context_tokens(),
        }
    }

    /// Prefill span the loaded model prefers for an isolated request (see
    /// [`crate::engine::ExecutionProfile::preferred_prefill_tokens`]); 0 for
    /// the engine's chunk threshold.
    pub fn preferred_prefill_tokens(&self) -> usize {
        match self {
            Self::Qwen35(model) => model.preferred_prefill_tokens(),
            Self::Qwen36Moe(model) => model.preferred_prefill_tokens(),
            Self::Qwen38(model) => model.preferred_prefill_tokens(),
            Self::Lfm2(model) => model.preferred_prefill_tokens(),
            Self::Inkling2(model) => model.preferred_prefill_tokens(),
            Self::SovOmni(model) => model.preferred_prefill_tokens(),
            Self::Qwen4(model) => model.preferred_prefill_tokens(),
            Self::Qwen3(_) | Self::Gemma3(_) => 0,
        }
    }

    /// `(per_token_bytes, max_span_tokens)` for a model that bounds and
    /// prices its prefill activations; `None` keeps the chat adapter's
    /// unbounded, unpriced prefill stage.
    pub fn prefill_workspace(&self) -> Result<Option<(u64, u64)>> {
        match self {
            Self::Lfm2(model) => Ok(Some((
                model.prefill_workspace_per_token_bytes()?,
                model.preferred_prefill_tokens() as u64,
            ))),
            // The host trunk's activations for a span, priced per token.
            Self::Qwen4(model) => Ok(Some((
                model.prefill_workspace_per_token_bytes(),
                model.preferred_prefill_tokens() as u64,
            ))),
            _ => Ok(None),
        }
    }

    /// Executor scheduler profile for multi-token decode quanta:
    /// `(preferred_decode_tokens, sustained_decode_quantum,
    /// speculative_decode_batch)`. Families whose decode step always consumes
    /// exactly one token per row return the scalar default; a family opts
    /// into wider quanta (e.g. MTP speculative decoding) by overriding these
    /// values.
    pub fn speculative_decode_profile(&self) -> (usize, bool, bool) {
        match self {
            // The MTP quantum (solo, plus the DS9.4 continuous envelope) or
            // the graph-decode quantum (no MTP head); either is sustained
            // past the soft SLA on CUDA.
            Self::Qwen38(model) => (
                model.preferred_decode_tokens(),
                model.sustained_decode_quantum(),
                model.mtp_in_continuous_enabled(),
            ),
            // Solo speculative quanta plus, with a loaded head, the DS9.4
            // continuous envelope; the graph-decode quantum (no MTP head) is
            // sustained past the soft SLA.
            Self::Qwen36Moe(model) => (
                model.preferred_decode_tokens(),
                model.sustained_decode_quantum(),
                model.speculative_batch_enabled(),
            ),
            // Isolated multi-token quanta run through the scalar handler's
            // decode loop; Qwen3.5 has no speculative batch envelope.
            Self::Qwen35(model) => (
                model.preferred_decode_tokens(),
                model.sustained_decode_quantum(),
                false,
            ),
            Self::Lfm2(model) => (
                model.preferred_decode_tokens(),
                model.sustained_decode_quantum(),
                false,
            ),
            // With its drafter served, Inkling 2 takes the anchor and the
            // drafted tokens per quantum when decoding alone; otherwise one.
            Self::Inkling2(model) => (model.preferred_decode_tokens(), false, false),
            Self::SovOmni(model) => (model.preferred_decode_tokens(), false, false),
            // With its MTP head served, Qwen4 takes the pending token and
            // the drafts per quantum when decoding alone, past the soft SLA.
            Self::Qwen4(model) => (
                model.preferred_decode_tokens(),
                model.sustained_decode_quantum(),
                false,
            ),
            Self::Qwen3(_) | Self::Gemma3(_) => (1, false, false),
        }
    }
}

impl InferenceStateContractProvider for NativeChatModel {
    fn inference_state_contract(&self) -> Result<InferenceStateCapability> {
        match self {
            Self::Qwen3(model) => model.inference_state_contract(),
            Self::Qwen35(model) => model.inference_state_contract(),
            Self::Qwen36Moe(model) => model.inference_state_contract(),
            Self::Qwen38(model) => model.inference_state_contract(),
            Self::Gemma3(model) => model.inference_state_contract(),
            Self::Inkling2(model) => model.inference_state_contract(),
            Self::SovOmni(model) => model.inference_state_contract(),
            Self::Qwen4(model) => model.inference_state_contract(),
            Self::Lfm2(model) => model.inference_state_contract(),
        }
    }
}

#[derive(Default)]
struct ModelUseState {
    active: AtomicUsize,
    idle: Notify,
}

impl ModelUseState {
    fn acquire(self: &Arc<Self>) -> Option<Arc<ModelUseGuard>> {
        self.active
            .try_update(Ordering::AcqRel, Ordering::Acquire, |active| {
                active.checked_add(1)
            })
            .ok()?;
        Some(Arc::new(ModelUseGuard {
            state: self.clone(),
        }))
    }

    async fn wait_until_idle(&self) {
        loop {
            let notified = self.idle.notified();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct ModelUseGuard {
    state: Arc<ModelUseState>,
}

impl Drop for ModelUseGuard {
    fn drop(&mut self) {
        if self.state.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            // `notify_one` retains a permit when an unload waiter has not yet
            // reached its await, avoiding a lost zero-use transition.
            self.state.idle.notify_one();
        }
    }
}

struct TrackedModelEntry<T> {
    model: OnceCell<Arc<T>>,
    uses: Arc<ModelUseState>,
    ready: AtomicBool,
}

impl<T> Default for TrackedModelEntry<T> {
    fn default() -> Self {
        Self {
            model: OnceCell::new(),
            uses: Arc::new(ModelUseState::default()),
            ready: AtomicBool::new(false),
        }
    }
}

impl<T> TrackedModelEntry<T> {
    fn acquire(&self) -> Option<TrackedModelLease<T>> {
        let guard = self.uses.acquire()?;
        let model = self.model.get()?.clone();
        Some(TrackedModelLease {
            model,
            _guard: guard,
        })
    }

    fn ready_model(&self) -> Option<Arc<T>> {
        self.ready
            .load(Ordering::Acquire)
            .then(|| self.model.get().cloned())
            .flatten()
    }

    fn acquire_ready(&self) -> Option<TrackedModelLease<T>> {
        if !self.ready.load(Ordering::Acquire) {
            return None;
        }
        self.acquire()
    }

    fn publish_ready(&self) -> Result<()> {
        if self.model.get().is_none() {
            return Err(Error::ModelLoadError(
                "cannot publish an uninitialized model entry".into(),
            ));
        }
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    fn reset_ready(&self) {
        self.ready.store(false, Ordering::Release);
    }
}

struct TrackedModelLease<T> {
    model: Arc<T>,
    _guard: Arc<ModelUseGuard>,
}

impl<T> Clone for TrackedModelLease<T> {
    fn clone(&self) -> Self {
        Self {
            model: self.model.clone(),
            _guard: self._guard.clone(),
        }
    }
}

impl<T> Deref for TrackedModelLease<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.model.as_ref()
    }
}

/// A loaded chat model handle that keeps lifecycle/resource residency active.
///
/// Clones share one use guard. The registry removes the model from discovery
/// first during unload, then waits for the last lease clone before allowing the
/// runtime's physical resource authorization to be released.
#[derive(Clone)]
pub struct ChatModelLease {
    inner: TrackedModelLease<NativeChatModel>,
}

impl ChatModelLease {
    #[cfg(test)]
    pub(crate) fn for_test(model: NativeChatModel) -> Self {
        let uses = Arc::new(ModelUseState::default());
        Self {
            inner: TrackedModelLease {
                model: Arc::new(model),
                _guard: uses.acquire().expect("fresh test model lease"),
            },
        }
    }

    pub(crate) fn model_arc(&self) -> Arc<NativeChatModel> {
        self.inner.model.clone()
    }
}

impl Deref for ChatModelLease {
    type Target = NativeChatModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded ASR model handle that fences registry unload for its exact model
/// instance until the final clone is dropped.
#[derive(Clone)]
pub struct AsrModelLease {
    inner: TrackedModelLease<NativeAsrModel>,
}

/// A loaded LFM2.5 Audio model handle that fences registry unload for its
/// exact model instance until the final retained ASR/TTS lease clone drops.
///
/// The legacy audio-chat discovery APIs continue to return `Arc` handles so
/// existing AudioChat and SpeechToSpeech call sites retain their public
/// behavior. Retained sequence routes must acquire this lease instead.
#[derive(Clone)]
pub struct Lfm25AudioModelLease {
    inner: TrackedModelLease<NativeAudioChatModel>,
}

impl Lfm25AudioModelLease {
    pub(crate) fn model_arc(&self) -> Arc<NativeAudioChatModel> {
        self.inner.model.clone()
    }
}

impl Deref for Lfm25AudioModelLease {
    type Target = NativeAudioChatModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded Voxtral realtime handle that fences registry unload for its exact
/// model instance until the final offline or realtime operation releases it.
#[derive(Clone)]
pub struct VoxtralModelLease {
    inner: TrackedModelLease<VoxtralRealtimeModel>,
}

impl VoxtralModelLease {
    #[cfg(test)]
    pub(crate) fn for_test(model: VoxtralRealtimeModel) -> Self {
        let uses = Arc::new(ModelUseState::default());
        Self {
            inner: TrackedModelLease {
                model: Arc::new(model),
                _guard: uses.acquire().expect("fresh test model lease"),
            },
        }
    }

    pub(crate) fn model_arc(&self) -> Arc<VoxtralRealtimeModel> {
        self.inner.model.clone()
    }

    /// Offline ASR route capabilities: Voxtral sets no invocation window and
    /// chunks long audio with the shared long-form config.
    pub(crate) fn asr_route_capabilities(&self) -> crate::engine::AsrRouteCapabilities {
        crate::engine::AsrRouteCapabilities::for_family(ModelFamily::Voxtral, None)
    }

    pub(crate) fn start_realtime_state(&self, language: Option<&str>) -> VoxtralRealtimeState {
        self.inner.model.start_realtime_state(language)
    }

    pub(crate) fn realtime_max_output_steps(&self) -> Result<usize> {
        self.inner.model.realtime_max_output_steps()
    }

    pub(crate) fn realtime_stream_resource_usage(
        &self,
        state: &VoxtralRealtimeState,
    ) -> Result<VoxtralRealtimeResourceUsage> {
        self.inner.model.realtime_stream_resource_usage(state)
    }

    pub(crate) fn begin_realtime_quantum(
        &self,
        state: &mut VoxtralRealtimeState,
        cache: &PhysicalPagedKvCache,
    ) -> Result<VoxtralRealtimeCheckpoint> {
        self.inner.model.begin_realtime_quantum(state, cache)
    }

    pub(crate) fn commit_realtime_quantum(
        &self,
        state: &mut VoxtralRealtimeState,
        cache: &PhysicalPagedKvCache,
        checkpoint: &mut VoxtralRealtimeCheckpoint,
    ) -> Result<()> {
        self.inner
            .model
            .commit_realtime_quantum(state, cache, checkpoint)
    }

    pub(crate) fn rollback_realtime_quantum(
        &self,
        state: &mut VoxtralRealtimeState,
        cache: &mut PhysicalPagedKvCache,
        checkpoint: &mut VoxtralRealtimeCheckpoint,
    ) -> Result<()> {
        self.inner
            .model
            .rollback_realtime_quantum(state, cache, checkpoint)
    }

    pub(crate) fn apply_realtime_push_physical(
        &self,
        state: &mut VoxtralRealtimeState,
        cache: &mut PhysicalPagedKvCache,
        samples: &[f32],
        sample_rate: u32,
        max_output_steps: usize,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<VoxtralRealtimeStep>> {
        self.inner.model.apply_realtime_push_physical(
            state,
            cache,
            samples,
            sample_rate,
            max_output_steps,
            should_cancel,
        )
    }

    pub(crate) fn apply_realtime_finish_physical(
        &self,
        state: &mut VoxtralRealtimeState,
        cache: &mut PhysicalPagedKvCache,
        max_output_steps: usize,
        should_cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<VoxtralRealtimeStep>> {
        self.inner.model.apply_realtime_finish_physical(
            state,
            cache,
            max_output_steps,
            should_cancel,
        )
    }

    pub(crate) fn realtime_preparation_geometry(
        &self,
        state: &VoxtralRealtimeState,
        appended_samples: usize,
        sample_rate: u32,
        mode: VoxtralRealtimePreparationMode,
    ) -> Result<VoxtralRealtimePreparationGeometry> {
        self.inner
            .model
            .realtime_preparation_geometry(state, appended_samples, sample_rate, mode)
    }

    pub(crate) fn realtime_preparation_batch_geometry(
        &self,
        rows: &[VoxtralRealtimePreparationGeometry],
    ) -> Result<VoxtralRealtimePreparationBatchGeometry> {
        self.inner.model.realtime_preparation_batch_geometry(rows)
    }

    pub(crate) fn realtime_preparation_stage_seal(
        &self,
    ) -> Result<VoxtralRealtimePreparationStageSeal> {
        self.inner.model.realtime_preparation_stage_seal()
    }

    pub(crate) fn realtime_stream_peak_reservation(
        &self,
    ) -> Result<VoxtralRealtimeStreamPeakReservation> {
        self.inner.model.realtime_stream_peak_reservation()
    }

    pub(crate) fn realtime_preparation_geometry_for_source_samples(
        &self,
        source_samples: usize,
        sample_rate: u32,
        mode: VoxtralRealtimePreparationMode,
    ) -> Result<VoxtralRealtimePreparationGeometry> {
        self.inner
            .model
            .realtime_preparation_geometry_for_source_samples(source_samples, sample_rate, mode)
    }

    pub(crate) fn realtime_prepared_resource_usage(
        &self,
        geometry: VoxtralRealtimePreparationGeometry,
    ) -> Result<VoxtralRealtimePreparedResourceUsage> {
        self.inner.model.realtime_prepared_resource_usage(geometry)
    }

    pub(crate) fn prepare_realtime_audio_batch(
        &self,
        rows: &[VoxtralRealtimePreparationBatchRow<'_>],
    ) -> Result<Vec<VoxtralRealtimePreparedAudio>> {
        self.inner.model.prepare_realtime_audio_batch(rows)
    }

    pub(crate) fn install_realtime_audio_preparation(
        &self,
        state: &mut VoxtralRealtimeState,
        prepared: VoxtralRealtimePreparedAudio,
    ) -> Result<usize> {
        self.inner
            .model
            .install_realtime_audio_preparation(state, prepared)
    }

    pub(crate) fn decode_realtime_step_batch(
        &self,
        rows: &mut [VoxtralRealtimeDecodeBatchRow<'_>],
    ) -> Result<Vec<VoxtralRealtimeStep>> {
        self.inner.model.decode_realtime_step_batch(rows)
    }

    pub(crate) fn realtime_prompt_cache_append(
        &self,
        state: &VoxtralRealtimeState,
    ) -> Result<Option<usize>> {
        self.inner.model.realtime_prompt_cache_append(state)
    }

    pub(crate) fn realtime_decode_ready(&self, state: &VoxtralRealtimeState) -> bool {
        self.inner.model.realtime_decode_ready(state)
    }

    pub(crate) fn prefill_realtime_in_quantum(
        &self,
        state: &mut VoxtralRealtimeState,
        cache: &mut PhysicalPagedKvCache,
    ) -> Result<VoxtralRealtimeStep> {
        self.inner.model.prefill_realtime_in_quantum(state, cache)
    }

    pub(crate) fn complete_realtime_in_quantum(
        &self,
        state: &mut VoxtralRealtimeState,
        cache: &PhysicalPagedKvCache,
    ) -> Result<VoxtralRealtimeStep> {
        self.inner.model.complete_realtime_in_quantum(state, cache)
    }
}

impl Deref for VoxtralModelLease {
    type Target = VoxtralRealtimeModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl AsrModelLease {
    pub(crate) fn model_arc(&self) -> Arc<NativeAsrModel> {
        self.inner.model.clone()
    }

    pub(crate) fn granite_speech_preparation_batch_geometry(
        &self,
        rows: &[GraniteSpeechPreparedGeometry],
    ) -> Result<GraniteSpeechPreparationBatchGeometry> {
        self.inner
            .model
            .granite_speech_preparation_batch_geometry(rows)
    }

    pub(crate) fn granite_speech_preparation_row_cost_for_batch(
        &self,
        index: usize,
        rows: &[GraniteSpeechPreparedGeometry],
        batch: GraniteSpeechPreparationBatchGeometry,
    ) -> Result<WorkCost> {
        self.inner
            .model
            .granite_speech_preparation_row_cost_for_batch(index, rows, batch)
    }

    pub(crate) fn audio_preparation_batch_geometry(
        &self,
        rows: &[crate::models::architectures::qwen3::asr::Qwen3AsrAudioPreparationGeometry],
    ) -> Result<crate::models::architectures::qwen3::asr::Qwen3AsrAudioPreparationBatchGeometry>
    {
        match self.inner.model.as_ref() {
            NativeAsrModel::Qwen3(model) => model.audio_preparation_batch_geometry(rows),
            _ => Err(Error::InvalidInput(
                "Qwen3 ASR preparation geometry was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn audio_preparation_row_geometry(
        &self,
        input_samples: usize,
        input_sample_rate: u32,
    ) -> Result<crate::models::architectures::qwen3::asr::Qwen3AsrAudioPreparationGeometry> {
        match self.inner.model.as_ref() {
            NativeAsrModel::Qwen3(model) => {
                model.audio_preparation_row_geometry(input_samples, input_sample_rate)
            }
            _ => Err(Error::InvalidInput(
                "Qwen3 ASR preparation geometry was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn audio_preparation_row_cost_for_batch(
        &self,
        row_index: usize,
        rows: &[crate::models::architectures::qwen3::asr::Qwen3AsrAudioPreparationGeometry],
        batch: &crate::models::architectures::qwen3::asr::Qwen3AsrAudioPreparationBatchGeometry,
    ) -> Result<WorkCost> {
        match self.inner.model.as_ref() {
            NativeAsrModel::Qwen3(model) => {
                model.audio_preparation_row_cost_for_batch(row_index, rows, batch)
            }
            _ => Err(Error::InvalidInput(
                "Qwen3 ASR preparation cost was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn whisper_window_preparation_geometry(
        &self,
        audio: &[f32],
        sample_rate: u32,
    ) -> Result<WhisperWindowPreparationGeometry> {
        self.inner
            .model
            .whisper_window_preparation_geometry(audio, sample_rate)
    }

    pub(crate) fn whisper_window_preparation_batch_geometry(
        &self,
        rows: &[WhisperWindowPreparationGeometry],
    ) -> Result<WhisperWindowPreparationBatchGeometry> {
        match self.inner.model.as_ref() {
            NativeAsrModel::WhisperTurbo(model) => model.window_preparation_batch_geometry(rows),
            _ => Err(Error::InvalidInput(
                "Whisper preparation geometry was requested from another ASR model".into(),
            )),
        }
    }

    pub(crate) fn whisper_window_preparation_row_cost_for_batch(
        &self,
        index: usize,
        rows: &[WhisperWindowPreparationGeometry],
        batch: &WhisperWindowPreparationBatchGeometry,
    ) -> Result<WorkCost> {
        match self.inner.model.as_ref() {
            NativeAsrModel::WhisperTurbo(model) => {
                model.window_preparation_row_cost_for_batch(index, rows, batch)
            }
            _ => Err(Error::InvalidInput(
                "Whisper preparation cost was requested from another ASR model".into(),
            )),
        }
    }
}

impl Deref for AsrModelLease {
    type Target = NativeAsrModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded Qwen TTS model handle that fences registry unload for its exact
/// model instance until the final clone is dropped.
#[derive(Clone)]
pub struct QwenTtsModelLease {
    inner: TrackedModelLease<Qwen3TtsModel>,
}

impl QwenTtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<Qwen3TtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for QwenTtsModelLease {
    type Target = Qwen3TtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded VibeVoice TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct VibeVoiceTtsModelLease {
    inner: TrackedModelLease<VibeVoiceTtsModel>,
}

/// A loaded Fish S2 TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct FishS2TtsModelLease {
    inner: TrackedModelLease<FishS2TtsModel>,
}
/// A loaded Audio8 TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct Audio8TtsModelLease {
    inner: TrackedModelLease<Audio8TtsModel>,
}

/// A loaded Fish Audio Drama 3 handle that fences unload for the exact
/// model instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct FishDrama3TtsModelLease {
    inner: TrackedModelLease<FishDrama3Model>,
}

impl FishDrama3TtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<FishDrama3Model> {
        self.inner.model.clone()
    }
}

impl Deref for FishDrama3TtsModelLease {
    type Target = FishDrama3Model;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded Voxtral TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct VoxtralTtsModelLease {
    inner: TrackedModelLease<VoxtralTtsModel>,
}

impl VoxtralTtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<VoxtralTtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for VoxtralTtsModelLease {
    type Target = VoxtralTtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded Chatterbox TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct ChatterboxTtsModelLease {
    inner: TrackedModelLease<ChatterboxTtsModel>,
}

impl ChatterboxTtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<ChatterboxTtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for ChatterboxTtsModelLease {
    type Target = ChatterboxTtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded Maya1 TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct Maya1TtsModelLease {
    inner: TrackedModelLease<Maya1TtsModel>,
}

/// A loaded Ming TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct MingTtsModelLease {
    inner: TrackedModelLease<MingTtsModel>,
}

impl Maya1TtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<Maya1TtsModel> {
        self.inner.model.clone()
    }
}

impl MingTtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<MingTtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for Maya1TtsModelLease {
    type Target = Maya1TtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl Deref for MingTtsModelLease {
    type Target = MingTtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// A loaded Maya2 TTS handle that fences unload for the exact model
/// instance retained by an admitted incremental request.
#[derive(Clone)]
pub struct Maya2TtsModelLease {
    inner: TrackedModelLease<Maya2TtsModel>,
}

impl Maya2TtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<Maya2TtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for Maya2TtsModelLease {
    type Target = Maya2TtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl FishS2TtsModelLease {
    #[cfg(test)]
    pub(crate) fn for_test(model: FishS2TtsModel) -> Self {
        let uses = Arc::new(ModelUseState::default());
        Self {
            inner: TrackedModelLease {
                model: Arc::new(model),
                _guard: uses.acquire().expect("fresh Fish S2 test model lease"),
            },
        }
    }

    pub(crate) fn model_arc(&self) -> Arc<FishS2TtsModel> {
        self.inner.model.clone()
    }
}
impl Audio8TtsModelLease {
    #[cfg(test)]
    pub(crate) fn for_test(model: Audio8TtsModel) -> Self {
        let uses = Arc::new(ModelUseState::default());
        Self {
            inner: TrackedModelLease {
                model: Arc::new(model),
                _guard: uses.acquire().expect("fresh Audio8 test model lease"),
            },
        }
    }

    pub(crate) fn model_arc(&self) -> Arc<Audio8TtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for FishS2TtsModelLease {
    type Target = FishS2TtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
impl Deref for Audio8TtsModelLease {
    type Target = Audio8TtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Exact Kokoro model instance retained by a prepared static batch row.
#[derive(Clone)]
pub struct KokoroTtsModelLease {
    inner: TrackedModelLease<KokoroTtsModel>,
}

impl KokoroTtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<KokoroTtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for KokoroTtsModelLease {
    type Target = KokoroTtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl VibeVoiceTtsModelLease {
    pub(crate) fn model_arc(&self) -> Arc<VibeVoiceTtsModel> {
        self.inner.model.clone()
    }
}

impl Deref for VibeVoiceTtsModelLease {
    type Target = VibeVoiceTtsModel;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub enum NativeChatDecodeState {
    Qwen3(Qwen3ChatDecodeState),
    Qwen35(Qwen35ChatDecodeState),
    Qwen36Moe(Qwen36MoeChatDecodeState),
    Qwen38(Qwen38ChatDecodeState),
    Gemma3(Gemma3ChatDecodeState),
    Inkling2(Inkling2ChatDecodeState),
    SovOmni(SovOmniChatDecodeState),
    Qwen4(Qwen4ChatDecodeState),
    Lfm2(Lfm2ChatDecodeState),
}

impl NativeChatDecodeState {
    /// DS9.3: take the logprob entries produced by the last decode step.
    pub(crate) fn drain_pending_logprobs(&mut self) -> Vec<crate::engine::TokenLogprob> {
        match self {
            Self::Qwen3(state) => std::mem::take(&mut state.pending_logprobs),
            Self::Qwen35(state) => std::mem::take(&mut state.pending_logprobs),
            Self::Qwen36Moe(state) => std::mem::take(&mut state.pending_logprobs),
            Self::Qwen38(state) => std::mem::take(&mut state.pending_logprobs),
            Self::Gemma3(state) => std::mem::take(&mut state.pending_logprobs),
            Self::Inkling2(state) => std::mem::take(&mut state.pending_logprobs),
            Self::SovOmni(state) => std::mem::take(&mut state.pending_logprobs),
            Self::Qwen4(state) => std::mem::take(&mut state.pending_logprobs),
            Self::Lfm2(state) => std::mem::take(&mut state.pending_logprobs),
        }
    }
}

pub(crate) enum NativeChatDecodeCheckpoint {
    Qwen3(Qwen3ChatDecodeCheckpoint),
    Qwen35(Qwen35SharedStepCheckpoint),
    Qwen36Moe(Qwen36SharedStepCheckpoint),
    Gemma3(Gemma3ChatDecodeCheckpoint),
    Inkling2(crate::models::architectures::inkling2::chat::ChatDecodeCheckpoint),
    SovOmni(crate::models::architectures::sov_omni::chat::ChatDecodeCheckpoint),
    Qwen4(crate::models::architectures::qwen4::chat::ChatDecodeCheckpoint),
    Qwen38(Qwen38SharedStepCheckpoint),
    Lfm2(Lfm2ChatDecodeCheckpoint),
}

/// Family-typed CPU continuation record of a chat session suspended for
/// capacity: everything needed to rebuild its released physical state by
/// replaying tokens. It owns no tensors, cache views or device events.
pub(crate) enum NativeChatReplayCheckpoint {
    Qwen3(crate::models::architectures::qwen3::chat::ChatReplayCheckpoint),
    Gemma3(crate::models::architectures::gemma3::chat::ChatReplayCheckpoint),
    Inkling2(crate::models::architectures::inkling2::chat::ChatReplayCheckpoint),
    SovOmni(crate::models::architectures::sov_omni::chat::ChatReplayCheckpoint),
    Qwen4(crate::models::architectures::qwen4::chat::ChatReplayCheckpoint),
    Lfm2(crate::models::architectures::lfm2::chat::Lfm2ChatReplayCheckpoint),
    Qwen35(crate::models::architectures::qwen35::chat::Qwen35ReplayCheckpoint),
    Qwen38(crate::models::architectures::qwen38::chat::Qwen38ReplayCheckpoint),
    Qwen36Moe(crate::models::architectures::qwen36moe::exec::Qwen36ReplayCheckpoint),
}

impl NativeChatReplayCheckpoint {
    /// Tokens the replay writes back: everything the released state held.
    pub(crate) fn replay_tokens(&self) -> usize {
        match self {
            Self::Qwen3(checkpoint) => checkpoint.replay_tokens(),
            Self::Gemma3(checkpoint) => checkpoint.replay_tokens(),
            Self::Inkling2(checkpoint) => checkpoint.replay_tokens(),
            Self::SovOmni(checkpoint) => checkpoint.replay_tokens(),
            Self::Qwen4(checkpoint) => checkpoint.replay_tokens(),
            Self::Lfm2(checkpoint) => checkpoint.replay_tokens(),
            Self::Qwen35(checkpoint) => checkpoint.replay_tokens(),
            Self::Qwen38(checkpoint) => checkpoint.replay_tokens(),
            Self::Qwen36Moe(checkpoint) => checkpoint.replay_tokens(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum NativeChatPreparedPrompt {
    Qwen35(Qwen35PreparedPrompt),
    Qwen36Moe(Qwen36PreparedPrompt),
    Qwen38(Qwen38PreparedPrompt),
    /// A prompt with images; a text prompt has no artifact.
    Inkling2(Inkling2PreparedPrompt),
    /// A prompt with audio; a text prompt has no artifact.
    SovOmni(SovOmniPreparedPrompt),
    /// A prompt with images; a text prompt has no artifact.
    Qwen4(Qwen4PreparedPrompt),
}

/// The end of a prompt's first turn (the system turn, with any tools, when
/// there is one): what requests sharing a system prompt share. The history
/// boundary opens the final turn on an `<|im_start|>`, so the first turn ends
/// at that token's first later occurrence. `None` when no turn ends before
/// the history boundary.
pub(crate) fn managed_preamble_boundary(ids: &[u32], history: usize) -> Option<usize> {
    let turn_start = *ids.get(history)?;
    ids.get(1..history)?
        .iter()
        .position(|id| *id == turn_start)
        .map(|offset| offset + 1)
}

impl NativeChatPreparedPrompt {
    pub fn prompt_ids(&self) -> &[u32] {
        match self {
            Self::Qwen35(prepared) => prepared.prompt_ids(),
            Self::Qwen36Moe(prepared) => prepared.prompt_ids(),
            Self::Qwen38(prepared) => prepared.prompt_ids(),
            Self::Inkling2(prepared) => prepared.prompt_ids(),
            Self::SovOmni(prepared) => prepared.prompt_ids(),
            Self::Qwen4(prepared) => prepared.prompt_ids(),
        }
    }

    pub fn family(&self) -> ModelFamily {
        match self {
            Self::Qwen35(_) => ModelFamily::Qwen35Chat,
            Self::Qwen36Moe(_) => ModelFamily::Qwen35MoeChat,
            Self::Qwen38(_) => ModelFamily::Qwen38Chat,
            Self::Inkling2(_) => ModelFamily::Inkling2Chat,
            Self::SovOmni(_) => ModelFamily::SovOmniChat,
            Self::Qwen4(_) => ModelFamily::Qwen4Chat,
        }
    }

    /// Whether the prompt's tokens name the media behind them, so two
    /// prompts share a token prefix only where they share the media: a
    /// SOV-Omni audio slot's id is derived from its clip.
    pub fn names_its_media(&self) -> bool {
        matches!(self, Self::SovOmni(_))
    }

    /// Phase 5a: token count of the prompt's stable history (what the next
    /// turn of the conversation shares), when the family declares one.
    pub fn managed_snapshot_boundary(&self) -> Option<usize> {
        match self {
            Self::Qwen35(prepared) => prepared.history_boundary(),
            Self::Qwen36Moe(prepared) => prepared.history_boundary(),
            Self::Qwen38(prepared) => prepared.history_boundary(),
            // Prompts with images share no prefix.
            Self::Inkling2(_) | Self::Qwen4(_) => None,
            // A prompt with audio names its audio in its tokens, so it
            // shares a prefix like a text prompt.
            Self::SovOmni(prepared) => prepared.history_boundary(),
        }
    }

    /// The end of the prompt's first turn (the system turn, with any tools,
    /// when there is one): what requests sharing a system prompt share. The
    /// history boundary opens the final turn on an `<|im_start|>`, so the
    /// first turn ends at that token's first later occurrence. `None` when no
    /// turn ends before the history boundary.
    pub fn managed_preamble_boundary(&self) -> Option<usize> {
        managed_preamble_boundary(self.prompt_ids(), self.managed_snapshot_boundary()?)
    }

    pub(crate) fn as_qwen35(&self) -> Option<&Qwen35PreparedPrompt> {
        match self {
            Self::Qwen35(prepared) => Some(prepared),
            Self::Qwen36Moe(_)
            | Self::Qwen38(_)
            | Self::Inkling2(_)
            | Self::SovOmni(_)
            | Self::Qwen4(_) => None,
        }
    }

    pub(crate) fn as_inkling2(&self) -> Option<&Inkling2PreparedPrompt> {
        match self {
            Self::Inkling2(prepared) => Some(prepared),
            _ => None,
        }
    }

    pub(crate) fn as_sov_omni(&self) -> Option<&SovOmniPreparedPrompt> {
        match self {
            Self::SovOmni(prepared) => Some(prepared),
            _ => None,
        }
    }

    pub(crate) fn as_qwen4(&self) -> Option<&Qwen4PreparedPrompt> {
        match self {
            Self::Qwen4(prepared) => Some(prepared),
            _ => None,
        }
    }

    pub(crate) fn as_qwen36_moe(&self) -> Option<&Qwen36PreparedPrompt> {
        match self {
            Self::Qwen36Moe(prepared) => Some(prepared),
            Self::Qwen35(_)
            | Self::Qwen38(_)
            | Self::Inkling2(_)
            | Self::SovOmni(_)
            | Self::Qwen4(_) => None,
        }
    }

    pub(crate) fn as_qwen38(&self) -> Option<&Qwen38PreparedPrompt> {
        match self {
            Self::Qwen38(prepared) => Some(prepared),
            Self::Qwen35(_)
            | Self::Qwen36Moe(_)
            | Self::Inkling2(_)
            | Self::SovOmni(_)
            | Self::Qwen4(_) => None,
        }
    }
}

impl NativeChatDecodeState {
    /// DS1.5: the state's logical prefill cursor, which begins at an
    /// attached managed prefix cursor for resumable prefill families.
    pub(crate) fn prefill_progress(&self) -> Option<usize> {
        match self {
            Self::Qwen3(state) => Some(state.prefill_progress()),
            Self::Qwen35(state) => Some(state.prefill_progress()),
            Self::Qwen36Moe(state) => Some(state.prefill_progress()),
            Self::Qwen38(state) => Some(state.prefill_progress()),
            Self::Gemma3(state) => Some(state.prefill_progress()),
            Self::Inkling2(state) => Some(state.prefill_progress()),
            Self::SovOmni(state) => Some(state.prefill_progress()),
            Self::Qwen4(state) => Some(state.prefill_progress()),
            Self::Lfm2(state) => Some(state.prefill_progress()),
        }
    }

    /// Capture the CPU continuation record of a session whose physical state
    /// is about to be released for capacity; `None` when the family cannot
    /// replay. The caller fences the last completed step first.
    pub(crate) fn replay_checkpoint(&self) -> Result<NativeChatReplayCheckpoint> {
        Ok(match self {
            Self::Qwen3(state) => NativeChatReplayCheckpoint::Qwen3(state.replay_checkpoint()?),
            Self::Gemma3(state) => NativeChatReplayCheckpoint::Gemma3(state.replay_checkpoint()?),
            Self::Inkling2(state) => {
                NativeChatReplayCheckpoint::Inkling2(state.replay_checkpoint()?)
            }
            Self::SovOmni(state) => NativeChatReplayCheckpoint::SovOmni(state.replay_checkpoint()?),
            Self::Qwen4(state) => NativeChatReplayCheckpoint::Qwen4(state.replay_checkpoint()?),
            Self::Lfm2(state) => NativeChatReplayCheckpoint::Lfm2(state.replay_checkpoint()?),
            Self::Qwen35(state) => NativeChatReplayCheckpoint::Qwen35(state.replay_checkpoint()?),
            Self::Qwen38(state) => NativeChatReplayCheckpoint::Qwen38(state.replay_checkpoint()?),
            Self::Qwen36Moe(state) => {
                NativeChatReplayCheckpoint::Qwen36Moe(state.replay_checkpoint()?)
            }
        })
    }

    /// Length of the replay still being rebuilt, or `None` once the state
    /// decodes normally.
    pub(crate) fn replay_tokens(&self) -> Option<usize> {
        match self {
            Self::Qwen3(state) => state.replay_tokens(),
            Self::Gemma3(state) => state.replay_tokens(),
            Self::Inkling2(state) => state.replay_tokens(),
            Self::SovOmni(state) => state.replay_tokens(),
            Self::Qwen4(state) => state.replay_tokens(),
            Self::Lfm2(state) => state.replay_tokens(),
            Self::Qwen35(state) => state.replay_tokens(),
            Self::Qwen38(state) => state.replay_tokens(),
            Self::Qwen36Moe(state) => state.replay_tokens(),
        }
    }

    pub(crate) fn begin_continuous_quantum(
        &mut self,
        cache: PhysicalPagedKvCache,
        mtp_cache: Option<PhysicalPagedKvCache>,
    ) -> Result<NativeChatDecodeCheckpoint> {
        match self {
            Self::Qwen3(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to a Qwen3 state".into(),
                    ));
                }
                state
                    .begin_managed_quantum(cache)
                    .map(NativeChatDecodeCheckpoint::Qwen3)
            }
            Self::Gemma3(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to a Gemma3 state".into(),
                    ));
                }
                state
                    .begin_managed_quantum(cache)
                    .map(NativeChatDecodeCheckpoint::Gemma3)
            }
            Self::Qwen38(state) => state
                .begin_shared_step_quantum(cache, mtp_cache)
                .map(NativeChatDecodeCheckpoint::Qwen38),
            Self::Qwen35(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to a Qwen3.5 state".into(),
                    ));
                }
                state
                    .begin_shared_step_quantum(cache)
                    .map(NativeChatDecodeCheckpoint::Qwen35)
            }
            Self::Qwen36Moe(state) => state
                .begin_shared_step_quantum_with_mtp(cache, mtp_cache)
                .map(NativeChatDecodeCheckpoint::Qwen36Moe),
            Self::Lfm2(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to an LFM2 state".into(),
                    ));
                }
                state
                    .begin_managed_quantum(cache)
                    .map(NativeChatDecodeCheckpoint::Lfm2)
            }
            // Inkling 2's second cache is its sliding-window domain's.
            Self::Inkling2(state) => state
                .begin_managed_quantum(cache, mtp_cache)
                .map(NativeChatDecodeCheckpoint::Inkling2),
            // SOV-Omni's second cache is its sliding-window domain's.
            Self::SovOmni(state) => state
                .begin_managed_quantum(cache, mtp_cache)
                .map(NativeChatDecodeCheckpoint::SovOmni),
            // Qwen4 has one paged domain; a second cache is refused.
            Self::Qwen4(state) => state
                .begin_managed_quantum(cache, mtp_cache)
                .map(NativeChatDecodeCheckpoint::Qwen4),
        }
    }

    pub(crate) fn rollback_continuous_quantum(
        &mut self,
        checkpoint: NativeChatDecodeCheckpoint,
    ) -> Result<()> {
        match (self, checkpoint) {
            (Self::Qwen3(state), NativeChatDecodeCheckpoint::Qwen3(checkpoint)) => {
                state.rollback_managed_quantum(checkpoint);
                Ok(())
            }
            (Self::Gemma3(state), NativeChatDecodeCheckpoint::Gemma3(checkpoint)) => {
                state.rollback_managed_quantum(checkpoint);
                Ok(())
            }
            (Self::Qwen38(state), NativeChatDecodeCheckpoint::Qwen38(checkpoint)) => {
                state.rollback_shared_step_quantum(checkpoint);
                Ok(())
            }
            (Self::Qwen35(state), NativeChatDecodeCheckpoint::Qwen35(checkpoint)) => {
                state.rollback_shared_step_quantum(checkpoint);
                Ok(())
            }
            (Self::Qwen36Moe(state), NativeChatDecodeCheckpoint::Qwen36Moe(checkpoint)) => {
                state.rollback_shared_step_quantum(checkpoint);
                Ok(())
            }
            (Self::Lfm2(state), NativeChatDecodeCheckpoint::Lfm2(checkpoint)) => {
                state.rollback_managed_quantum(checkpoint);
                Ok(())
            }
            (Self::Inkling2(state), NativeChatDecodeCheckpoint::Inkling2(checkpoint)) => {
                state.rollback_managed_quantum(checkpoint);
                Ok(())
            }
            (Self::SovOmni(state), NativeChatDecodeCheckpoint::SovOmni(checkpoint)) => {
                state.rollback_managed_quantum(checkpoint);
                Ok(())
            }
            (Self::Qwen4(state), NativeChatDecodeCheckpoint::Qwen4(checkpoint)) => {
                state.rollback_managed_quantum(checkpoint);
                Ok(())
            }
            _ => Err(Error::InferenceError(
                "continuous chat rollback checkpoint changed model family".into(),
            )),
        }
    }

    pub(crate) fn install_managed_reservations(
        &mut self,
        cache: PhysicalPagedKvCache,
        mtp_cache: Option<PhysicalPagedKvCache>,
    ) -> Result<()> {
        match self {
            Self::Qwen38(state) => {
                if state.uses_mtp_physical_kv() != mtp_cache.is_some() {
                    return Err(Error::InferenceError(
                        "Qwen3.8 managed MTP reservation does not match the decode state policy"
                            .into(),
                    ));
                }
                state.install_physical_reservation(cache)?;
                if let Some(mtp_cache) = mtp_cache {
                    state.install_mtp_physical_reservation(mtp_cache)?;
                }
                Ok(())
            }
            Self::Qwen3(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to a Qwen3 state".into(),
                    ));
                }
                state.install_managed_reservation(cache)
            }
            Self::Qwen35(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to a Qwen3.5 state".into(),
                    ));
                }
                state.install_physical_reservation(cache)
            }
            Self::Qwen36Moe(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to a Qwen3.5 state".into(),
                    ));
                }
                state.install_physical_reservation(cache)
            }
            Self::Gemma3(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to a Gemma3 state".into(),
                    ));
                }
                state.install_physical_reservation(cache)
            }
            Self::Lfm2(state) => {
                if mtp_cache.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.8 MTP reservation was routed to LFM2".into(),
                    ));
                }
                state.install_managed_reservation(cache)
            }
            Self::Inkling2(state) => state.install_managed_reservation(cache, mtp_cache),
            Self::SovOmni(state) => state.install_managed_reservation(cache, mtp_cache),
            Self::Qwen4(state) => state.install_managed_reservation(cache, mtp_cache),
        }
    }

    pub(crate) fn uses_managed_kv(&self) -> bool {
        match self {
            Self::Qwen3(state) => state.uses_managed_kv(),
            Self::Qwen35(state) => state.uses_physical_kv(),
            Self::Qwen36Moe(state) => state.uses_physical_kv(),
            Self::Qwen38(state) => state.uses_physical_kv(),
            Self::Gemma3(_) => true,
            Self::Lfm2(_) => true,
            Self::Inkling2(_) => true,
            Self::SovOmni(_) => true,
            Self::Qwen4(_) => true,
        }
    }

    pub(crate) fn take_managed_write_completions(
        &mut self,
    ) -> Vec<Arc<crate::backends::kv::KvWriteBatchCompletion>> {
        match self {
            Self::Qwen3(state) => state.take_managed_write_completions(),
            Self::Qwen35(state) => state.take_physical_write_completions(),
            Self::Qwen36Moe(state) => state.take_physical_write_completions(),
            Self::Qwen38(state) => state.take_physical_write_completions(),
            Self::Gemma3(state) => state.take_physical_write_completions(),
            Self::Lfm2(state) => state.take_physical_write_completions(),
            Self::Inkling2(state) => state.take_physical_write_completions(),
            Self::SovOmni(state) => state.take_physical_write_completions(),
            Self::Qwen4(state) => state.take_physical_write_completions(),
        }
    }

    pub(crate) fn bind_hybrid_tensor_sequence(&mut self, sequence: u64) -> Result<()> {
        match self {
            Self::Qwen35(state) => state.bind_tensor_sequence(sequence),
            Self::Qwen36Moe(state) => state.bind_tensor_sequence(sequence),
            Self::Qwen38(state) => state.bind_tensor_sequence(sequence),
            Self::Lfm2(state) => state.bind_tensor_sequence(sequence),
            Self::Inkling2(state) => state.bind_tensor_sequence(sequence),
            Self::Qwen4(state) => state.bind_tensor_sequence(sequence),
            Self::SovOmni(_) => Err(Error::InvalidInput(
                "tensor-state reservation was routed to a SOV-Omni model".into(),
            )),
            Self::Qwen3(_) => Err(Error::InvalidInput(
                "tensor-state reservation was routed to a dense Qwen3 model".into(),
            )),
            Self::Gemma3(_) => Err(Error::InvalidInput(
                "tensor-state reservation was routed to a Gemma3 model".into(),
            )),
        }
    }

    pub(crate) fn restore_hybrid_tensor_state(
        &mut self,
        arena: &crate::backends::state::TensorStateArena,
    ) -> Result<()> {
        match self {
            Self::Qwen35(state) => state.restore_tensor_state(arena),
            Self::Qwen36Moe(state) => state.restore_tensor_state(arena),
            Self::Qwen38(state) => state.restore_tensor_state(arena),
            Self::Lfm2(state) => state.restore_tensor_state(arena),
            Self::Inkling2(state) => state.restore_tensor_state(arena),
            Self::Qwen4(state) => state.restore_tensor_state(arena),
            Self::SovOmni(_) => Err(Error::InvalidInput(
                "tensor-state arena was routed to a SOV-Omni model".into(),
            )),
            Self::Qwen3(_) => Err(Error::InvalidInput(
                "tensor-state arena was routed to a dense Qwen3 model".into(),
            )),
            Self::Gemma3(_) => Err(Error::InvalidInput(
                "tensor-state arena was routed to a Gemma3 model".into(),
            )),
        }
    }

    pub(crate) fn stage_hybrid_tensor_state(
        &mut self,
        arena: &crate::backends::state::TensorStateArena,
        transaction: u64,
    ) -> Result<()> {
        match self {
            Self::Qwen35(state) => state.stage_tensor_state(arena, transaction),
            Self::Qwen36Moe(state) => state.stage_tensor_state(arena, transaction),
            Self::Qwen38(state) => state.stage_tensor_state(arena, transaction),
            Self::Lfm2(state) => state.stage_tensor_state(arena, transaction),
            Self::Inkling2(state) => state.stage_tensor_state(arena, transaction),
            Self::Qwen4(state) => state.stage_tensor_state(arena, transaction),
            Self::SovOmni(_) => Err(Error::InvalidInput(
                "tensor-state arena was routed to a SOV-Omni model".into(),
            )),
            Self::Qwen3(_) => Err(Error::InvalidInput(
                "tensor-state arena was routed to a dense Qwen3 model".into(),
            )),
            Self::Gemma3(_) => Err(Error::InvalidInput(
                "tensor-state arena was routed to a Gemma3 model".into(),
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NativeChatDecodeStep {
    pub delta: String,
    pub text: String,
    pub tokens_generated: usize,
    pub input_tokens_committed: usize,
    pub finished: bool,
    /// DS9.3: per-token logprob entries produced by this step. Empty unless
    /// the request asked for logprobs.
    pub logprobs: Vec<crate::engine::TokenLogprob>,
}

/// What one row of a mixed step feeds the model.
pub(crate) enum MixedInput<'a> {
    /// One decode token: the row's pending sampled token.
    Decode,
    /// The prompt span `[span_start, span_end)` of a resumable prefill.
    Prefill {
        prompt: &'a [u32],
        prepared: Option<&'a NativeChatPreparedPrompt>,
        span_start: usize,
        span_end: usize,
    },
}

/// One row of a mixed step: decode rows come before prefill rows.
pub(crate) struct MixedRow<'a> {
    pub(crate) state: &'a mut NativeChatDecodeState,
    pub(crate) input: MixedInput<'a>,
}

/// What one row of a mixed step produced.
#[derive(Debug)]
pub(crate) enum MixedRowStep {
    /// A non-final prefill span committed `input_tokens` prompt tokens.
    Progress { input_tokens: usize },
    /// A decode row's token, or a final prefill span's bootstrap token.
    Token(NativeChatDecodeStep),
}

impl NativeChatModel {
    /// Prepare the exact prompt consumed by execution. Hybrid Qwen families
    /// return their independently typed reusable artifacts.
    pub fn prepare_prompt_for_execution(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
    ) -> Result<(Vec<u32>, Option<NativeChatPreparedPrompt>)> {
        match self {
            Self::Qwen35(model) => {
                let prepared = model.prepare_prompt_for_execution(messages, config)?;
                Ok((
                    prepared.prompt_ids().to_vec(),
                    Some(NativeChatPreparedPrompt::Qwen35(prepared)),
                ))
            }
            Self::Qwen36Moe(model) => {
                let prepared = model.prepare_prompt_for_execution(messages, config)?;
                Ok((
                    prepared.prompt_ids().to_vec(),
                    Some(NativeChatPreparedPrompt::Qwen36Moe(prepared)),
                ))
            }
            Self::Qwen38(model) => {
                let prepared = model.prepare_prompt_for_execution(messages, config)?;
                Ok((
                    prepared.prompt_ids().to_vec(),
                    Some(NativeChatPreparedPrompt::Qwen38(prepared)),
                ))
            }
            Self::Inkling2(model) if !config.request.media_inputs.is_empty() => {
                let prepared = model.prepare_prompt(messages, config)?;
                Ok((
                    prepared.prompt_ids().to_vec(),
                    Some(NativeChatPreparedPrompt::Inkling2(prepared)),
                ))
            }
            Self::SovOmni(model) if !config.request.media_inputs.is_empty() => {
                let prepared = model.prepare_prompt(messages, config)?;
                Ok((
                    prepared.prompt_ids().to_vec(),
                    Some(NativeChatPreparedPrompt::SovOmni(prepared)),
                ))
            }
            Self::Qwen4(model) if !config.request.media_inputs.is_empty() => {
                let prepared = model.prepare_prompt(messages, config)?;
                Ok((
                    prepared.prompt_ids().to_vec(),
                    Some(NativeChatPreparedPrompt::Qwen4(prepared)),
                ))
            }
            _ => Ok((self.prompt_token_ids_with_config(messages, config)?, None)),
        }
    }

    pub fn prompt_token_ids(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
        self.prompt_token_ids_with_config(messages, &ChatGenerationConfig::default())
    }

    pub fn prompt_token_ids_with_config(
        &self,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Qwen3(model) => {
                model.prompt_token_ids_for_request(messages, &config.request)
            }
            Self::Qwen35(model) => model.prompt_token_ids_with_config(messages, config),
            Self::Qwen36Moe(model) => model.prompt_token_ids_with_config(messages, config),
            Self::Qwen38(model) => model.prompt_token_ids_with_config(messages, config),
            Self::Gemma3(model) => model.prompt_token_ids(messages),
            Self::Lfm2(model) => model.prompt_token_ids_for_request(messages, &config.request),
            Self::Inkling2(model) => model.prompt_token_ids(messages, config),
            Self::SovOmni(model) => model.prompt_token_ids(messages, config),
            Self::Qwen4(model) => model.prompt_token_ids(messages, config),
        }
    }

    pub fn generate(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
    ) -> Result<ChatGenerationOutput> {
        let config = ChatGenerationConfig::default();
        self.generate_with_config(messages, max_new_tokens, &config)
    }

    pub fn generate_with_config(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        _config: &ChatGenerationConfig,
    ) -> Result<ChatGenerationOutput> {
        match self {
            Self::Qwen3(model) => model.generate(messages, max_new_tokens),
            Self::Qwen35(_) => Err(Error::InvalidInput(
                "Qwen3.5 chat requires scheduler-owned physical state".to_string(),
            )),
            Self::Qwen36Moe(_) => Err(Error::InvalidInput(
                "Qwen3.5-MoE chat requires scheduler-owned physical state".to_string(),
            )),
            Self::Qwen38(_) => Err(Error::InvalidInput(
                "Qwen3.8 chat requires scheduler-owned physical state".to_string(),
            )),
            Self::Gemma3(model) => {
                let output = model.generate(messages, max_new_tokens)?;
                Ok(ChatGenerationOutput {
                    text: output.text,
                    tokens_generated: output.tokens_generated,
                })
            }
            Self::Lfm2(_) => Err(Error::InvalidInput(
                "LFM2 chat requires invocation-owned physical state".into(),
            )),
            Self::Inkling2(_) => Err(Error::InvalidInput(
                "Inkling 2 chat requires scheduler-owned physical state".into(),
            )),
            Self::SovOmni(_) => Err(Error::InvalidInput(
                "SOV-Omni chat requires scheduler-owned physical state".into(),
            )),
            Self::Qwen4(_) => Err(Error::InvalidInput(
                "Qwen4 chat requires scheduler-owned physical state".into(),
            )),
        }
    }

    pub fn generate_with_callback(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ChatGenerationOutput> {
        let config = ChatGenerationConfig::default();
        self.generate_with_callback_and_config(messages, max_new_tokens, &config, on_delta)
    }

    pub fn generate_with_callback_and_config(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        _config: &ChatGenerationConfig,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<ChatGenerationOutput> {
        match self {
            Self::Qwen3(model) => model.generate_with_callback(messages, max_new_tokens, on_delta),
            Self::Qwen35(_) => Err(Error::InvalidInput(
                "Qwen3.5 chat requires scheduler-owned physical state".to_string(),
            )),
            Self::Qwen36Moe(_) => Err(Error::InvalidInput(
                "Qwen3.5-MoE chat requires scheduler-owned physical state".to_string(),
            )),
            Self::Qwen38(_) => Err(Error::InvalidInput(
                "Qwen3.8 chat requires scheduler-owned physical state".to_string(),
            )),
            Self::Gemma3(model) => {
                let output = model.generate_with_callback(messages, max_new_tokens, on_delta)?;
                Ok(ChatGenerationOutput {
                    text: output.text,
                    tokens_generated: output.tokens_generated,
                })
            }
            Self::Lfm2(_) => Err(Error::InvalidInput(
                "LFM2 chat requires invocation-owned physical state".into(),
            )),
            Self::Inkling2(_) => Err(Error::InvalidInput(
                "Inkling 2 chat requires scheduler-owned physical state".into(),
            )),
            Self::SovOmni(_) => Err(Error::InvalidInput(
                "SOV-Omni chat requires scheduler-owned physical state".into(),
            )),
            Self::Qwen4(_) => Err(Error::InvalidInput(
                "Qwen4 chat requires scheduler-owned physical state".into(),
            )),
        }
    }

    pub fn supports_incremental_decode(&self) -> bool {
        match self {
            Self::Qwen3(model) => model.supports_incremental_decode(),
            Self::Qwen35(model) => model.supports_incremental_decode(),
            Self::Qwen36Moe(model) => model.supports_incremental_decode(),
            Self::Qwen38(model) => model.supports_incremental_decode(),
            Self::Gemma3(model) => model.supports_incremental_decode(),
            Self::Lfm2(model) => model.supports_incremental_decode(),
            Self::Inkling2(model) => model.supports_incremental_decode(),
            Self::SovOmni(model) => model.supports_incremental_decode(),
            Self::Qwen4(model) => model.supports_incremental_decode(),
        }
    }

    /// Whether this loaded model runs prefill spans and one-token decode rows
    /// in one model call ([`Self::step_mixed`]). Each family joins in its own
    /// trunk once its mixed forward matches the split path; whether a loaded
    /// model publishes the mixed stage is `catalog::mixed_step`'s call.
    pub fn supports_mixed_step(&self) -> bool {
        matches!(self, Self::Qwen3(_) | Self::Lfm2(_))
    }

    /// Run `rows` (decode rows first, then prefill spans) in one forward and
    /// one sampling readback.
    pub(crate) fn step_mixed(&self, rows: &mut [MixedRow<'_>]) -> Result<Vec<MixedRowStep>> {
        let decode_rows = rows
            .iter()
            .take_while(|row| matches!(row.input, MixedInput::Decode))
            .count();
        if rows[decode_rows..]
            .iter()
            .any(|row| matches!(row.input, MixedInput::Decode))
        {
            return Err(Error::InvalidInput(
                "mixed chat rows must list decode rows before prefill spans".into(),
            ));
        }
        let crossed = || {
            Error::InvalidInput("mixed chat step crossed model family or prepared prompt".into())
        };
        match self {
            Self::Qwen3(model) => {
                let mut decode = Vec::with_capacity(decode_rows);
                let mut prefill = Vec::with_capacity(rows.len() - decode_rows);
                for row in rows.iter_mut() {
                    match (&mut *row.state, &row.input) {
                        (NativeChatDecodeState::Qwen3(state), MixedInput::Decode) => {
                            decode.push(state)
                        }
                        (
                            NativeChatDecodeState::Qwen3(state),
                            MixedInput::Prefill {
                                prompt,
                                prepared: None,
                                span_start,
                                span_end,
                            },
                        ) => prefill.push(Qwen3MixedPrefillRow {
                            state,
                            prompt,
                            span_start: *span_start,
                            span_end: *span_end,
                        }),
                        _ => return Err(crossed()),
                    }
                }
                let (decode_steps, prefill_steps) = model.step_mixed(&mut decode, &mut prefill)?;
                let decoded = decode_steps.into_iter().zip(decode).map(|(step, state)| {
                    MixedRowStep::Token(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: 1,
                        finished: step.finished,
                        logprobs: std::mem::take(&mut state.pending_logprobs),
                    })
                });
                let prefilled =
                    prefill_steps
                        .into_iter()
                        .zip(prefill)
                        .map(|(step, row)| match step {
                            Some(step) => MixedRowStep::Token(NativeChatDecodeStep {
                                delta: step.delta,
                                text: step.text,
                                tokens_generated: step.tokens_generated,
                                input_tokens_committed: 1,
                                finished: step.finished,
                                logprobs: std::mem::take(&mut row.state.pending_logprobs),
                            }),
                            None => MixedRowStep::Progress {
                                input_tokens: row.span_end - row.span_start,
                            },
                        });
                Ok(decoded.chain(prefilled).collect())
            }
            Self::Lfm2(model) => {
                let mut decode = Vec::with_capacity(decode_rows);
                let mut prefill = Vec::with_capacity(rows.len() - decode_rows);
                for row in rows.iter_mut() {
                    match (&mut *row.state, &row.input) {
                        (NativeChatDecodeState::Lfm2(state), MixedInput::Decode) => {
                            decode.push(state)
                        }
                        (
                            NativeChatDecodeState::Lfm2(state),
                            MixedInput::Prefill {
                                prompt,
                                prepared: None,
                                span_start,
                                span_end,
                            },
                        ) => prefill.push(Lfm2MixedPrefillRow {
                            state,
                            prompt,
                            span_start: *span_start,
                            span_end: *span_end,
                        }),
                        _ => return Err(crossed()),
                    }
                }
                let (decode_steps, prefill_steps) = model.step_mixed(&mut decode, &mut prefill)?;
                let token = |step: Lfm2ChatDecodeStep, logprobs| {
                    MixedRowStep::Token(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    })
                };
                let decoded = decode_steps
                    .into_iter()
                    .zip(decode)
                    .map(|(step, state)| token(step, std::mem::take(&mut state.pending_logprobs)));
                let prefilled =
                    prefill_steps
                        .into_iter()
                        .zip(prefill)
                        .map(|(step, row)| match step {
                            Some(step) => {
                                token(step, std::mem::take(&mut row.state.pending_logprobs))
                            }
                            None => MixedRowStep::Progress {
                                input_tokens: row.span_end - row.span_start,
                            },
                        });
                Ok(decoded.chain(prefilled).collect())
            }
            _ => Err(Error::InvalidInput(
                "loaded chat model does not run mixed prefill and decode steps".into(),
            )),
        }
    }

    pub fn supports_continuous_decode_batch(&self) -> bool {
        match self {
            Self::Qwen3(model) => model.supports_continuous_decode_batch(),
            Self::Qwen35(model) => model.supports_continuous_decode_batch(),
            Self::Qwen36Moe(model) => model.supports_continuous_decode_batch(),
            Self::Gemma3(model) => model.supports_continuous_decode_batch(),
            Self::Qwen38(model) => model.supports_continuous_decode_batch(),
            Self::Lfm2(model) => model.supports_continuous_decode_batch(),
            Self::Inkling2(model) => model.supports_continuous_decode_batch(),
            Self::SovOmni(model) => model.supports_continuous_decode_batch(),
            Self::Qwen4(model) => model.supports_continuous_decode_batch(),
        }
    }

    /// The history boundary of a prompt prepared without a prompt artifact:
    /// LFM chat sharing prefixes snapshots before its final `<|im_start|>`.
    /// `None` for every model that does not share prefixes this way.
    pub(crate) fn managed_history_boundary(&self, prompt_ids: &[u32]) -> Option<usize> {
        match self {
            Self::Lfm2(model) if model.prefix_caching() => model.history_boundary(prompt_ids),
            Self::Inkling2(model) if model.prefix_caching() => model.history_boundary(prompt_ids),
            Self::SovOmni(model) if model.prefix_caching() => model.history_boundary(prompt_ids),
            Self::Qwen4(model) if model.prefix_caching() => model.history_boundary(prompt_ids),
            _ => None,
        }
    }

    /// Whether this load shares committed hybrid prefixes at a declared
    /// history boundary. Such a prompt attaches a shared prefix only when it
    /// prefills in resumable spans, so its requests always do.
    pub(crate) fn shares_history_prefixes(&self) -> bool {
        match self {
            Self::Qwen35(model) => model.shares_prefixes(),
            Self::Qwen36Moe(model) => model.shares_prefixes(),
            Self::Qwen38(model) => model.shares_prefixes(),
            Self::Lfm2(model) => model.prefix_caching(),
            Self::Inkling2(model) => model.prefix_caching(),
            Self::SovOmni(model) => model.prefix_caching(),
            Self::Qwen4(model) => model.prefix_caching(),
            _ => false,
        }
    }

    /// Whether every prompt of this model prefills in resumable spans,
    /// whatever the engine's chunked-prefill switch says
    /// (`ModelFamily::requires_prefill_spans`).
    pub(crate) fn requires_prefill_spans(&self) -> bool {
        match self {
            Self::SovOmni(_) => crate::catalog::ModelFamily::SovOmniChat.requires_prefill_spans(),
            Self::Qwen4(_) => crate::catalog::ModelFamily::Qwen4Chat.requires_prefill_spans(),
            _ => false,
        }
    }

    /// Whether scheduler-authored prompt spans can be committed and resumed
    /// on the same managed decode state. Incremental decode alone does not
    /// imply this stronger prefill safe-point contract.
    pub fn supports_resumable_prefill(&self) -> bool {
        matches!(
            self,
            Self::Qwen3(_)
            | Self::Qwen35(_)
            | Self::Qwen36Moe(_)
            | Self::Qwen38(_)
            | Self::Gemma3(_)
            | Self::Lfm2(_)
            | Self::Inkling2(_)
            | Self::SovOmni(_)
            | Self::Qwen4(_)
        )
    }

    /// How this loaded model rebuilds a session released for capacity.
    /// Qwen3.6-MoE keeps a replay checkpoint, but its replay waits for CUDA
    /// validation, so it does not declare one.
    pub fn replay_capability(&self) -> ReplayCapability {
        match self {
            Self::Qwen3(_)
            | Self::Qwen35(_)
            | Self::Gemma3(_)
            | Self::Lfm2(_)
            | Self::Qwen38(_)
            | Self::Inkling2(_)
            | Self::SovOmni(_)
            | Self::Qwen4(_) => ReplayCapability::TokenReplay,
            Self::Qwen36Moe(_) => ReplayCapability::None,
        }
    }

    /// Whether CUDA incremental admission (a claim of exactly the next
    /// scheduled span, including projected speculative spans) is validated
    /// for this family.
    pub fn admits_incrementally_on_cuda(&self) -> bool {
        matches!(self, Self::Qwen38(_))
    }

    /// Start rebuilding a suspended session in a fresh context-0 reservation.
    /// The returned state replays before it decodes again.
    pub(crate) fn begin_replay_state_managed(
        &self,
        checkpoint: &NativeChatReplayCheckpoint,
        cache: PhysicalPagedKvCache,
        mtp_cache: Option<PhysicalPagedKvCache>,
    ) -> Result<NativeChatDecodeState> {
        match (self, checkpoint) {
            (Self::Qwen3(model), NativeChatReplayCheckpoint::Qwen3(checkpoint))
                if mtp_cache.is_none() =>
            {
                Ok(NativeChatDecodeState::Qwen3(
                    model.begin_replay_managed(checkpoint, cache)?,
                ))
            }
            (Self::Gemma3(model), NativeChatReplayCheckpoint::Gemma3(checkpoint))
                if mtp_cache.is_none() =>
            {
                Ok(NativeChatDecodeState::Gemma3(
                    model.begin_replay_managed(checkpoint, cache)?,
                ))
            }
            (Self::Lfm2(model), NativeChatReplayCheckpoint::Lfm2(checkpoint))
                if mtp_cache.is_none() =>
            {
                Ok(NativeChatDecodeState::Lfm2(
                    model.begin_replay_managed(checkpoint, cache)?,
                ))
            }
            (Self::Inkling2(model), NativeChatReplayCheckpoint::Inkling2(checkpoint)) => {
                Ok(NativeChatDecodeState::Inkling2(model.begin_replay_managed(
                    checkpoint,
                    crate::models::architectures::inkling2::state::Inkling2Caches::new(cache, mtp_cache)?,
                )?))
            }
            (Self::SovOmni(model), NativeChatReplayCheckpoint::SovOmni(checkpoint)) => {
                Ok(NativeChatDecodeState::SovOmni(model.begin_replay_managed(
                    checkpoint,
                    sov_omni_caches(cache, mtp_cache)?,
                )?))
            }
            (Self::Qwen4(model), NativeChatReplayCheckpoint::Qwen4(checkpoint))
                if mtp_cache.is_none() =>
            {
                Ok(NativeChatDecodeState::Qwen4(
                    model.begin_replay_managed(checkpoint, cache)?,
                ))
            }
            (Self::Qwen35(model), NativeChatReplayCheckpoint::Qwen35(checkpoint))
                if mtp_cache.is_none() =>
            {
                Ok(NativeChatDecodeState::Qwen35(
                    model.begin_replay_state_physical(checkpoint, cache)?,
                ))
            }
            (Self::Qwen38(model), NativeChatReplayCheckpoint::Qwen38(checkpoint)) => {
                Ok(NativeChatDecodeState::Qwen38(
                    model.begin_replay_state_physical(checkpoint, cache, mtp_cache)?,
                ))
            }
            (Self::Qwen36Moe(model), NativeChatReplayCheckpoint::Qwen36Moe(checkpoint)) => {
                Ok(NativeChatDecodeState::Qwen36Moe(
                    model.begin_replay_state_physical(checkpoint, cache, mtp_cache)?,
                ))
            }
            _ => Err(Error::InferenceError(
                "replay model does not match session".into(),
            )),
        }
    }

    /// Replay `[span_start, span_end)` of a suspended session's journal (its
    /// prompt, then its generated tokens) into its state without sampling or
    /// emitting output. Returns whether the replay is complete.
    pub(crate) fn continue_replay(
        &self,
        state: &mut NativeChatDecodeState,
        prompt_ids: &[u32],
        prepared: Option<&NativeChatPreparedPrompt>,
        span_start: usize,
        span_end: usize,
    ) -> Result<bool> {
        match (self, state) {
            (Self::Qwen35(model), NativeChatDecodeState::Qwen35(state)) => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_qwen35)
                    .filter(|prepared| prepared.prompt_ids() == prompt_ids)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "Qwen3.5 replay requires its sealed prepared prompt".into(),
                        )
                    })?;
                model.continue_replay(state, prepared, span_start, span_end)
            }
            (Self::Qwen3(model), NativeChatDecodeState::Qwen3(state)) => {
                model.continue_replay(state, prompt_ids, span_start, span_end)
            }
            (Self::Gemma3(model), NativeChatDecodeState::Gemma3(state)) => {
                model.continue_replay(state, prompt_ids, span_start, span_end)
            }
            (Self::Inkling2(model), NativeChatDecodeState::Inkling2(state)) => {
                model.continue_replay(state, prompt_ids, span_start, span_end)
            }
            (Self::SovOmni(model), NativeChatDecodeState::SovOmni(state)) => {
                model.continue_replay(state, prompt_ids, span_start, span_end)
            }
            (Self::Qwen4(model), NativeChatDecodeState::Qwen4(state)) => {
                model.continue_replay(state, prompt_ids, span_start, span_end)
            }
            (Self::Lfm2(model), NativeChatDecodeState::Lfm2(state)) => {
                model.continue_replay(state, prompt_ids, span_start, span_end)
            }
            (Self::Qwen38(model), NativeChatDecodeState::Qwen38(state)) => {
                model.continue_replay_physical(state, span_start, span_end)
            }
            (Self::Qwen36Moe(model), NativeChatDecodeState::Qwen36Moe(state)) => {
                model.continue_replay_physical(state, span_start, span_end)
            }
            _ => Err(Error::InferenceError(
                "chat replay crossed model family".into(),
            )),
        }
    }

    /// Whether one continuous model call executes all live rows through a
    /// single tensor-batched forward path. This is intentionally stricter than
    /// continuous scheduler membership.
    pub fn continuous_decode_is_tensor_batched(&self) -> bool {
        matches!(
            self,
            Self::Qwen3(_)
            | Self::Qwen35(_)
            | Self::Qwen36Moe(_)
            | Self::Gemma3(_)
            | Self::Qwen38(_)
            | Self::Lfm2(_)
            | Self::SovOmni(_)
            | Self::Qwen4(_)
        )
    }

    pub fn continuous_decode_batch_workspace_per_row_bytes(&self) -> Result<u64> {
        match self {
            Self::Qwen3(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Qwen35(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Qwen36Moe(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Gemma3(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Qwen38(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Lfm2(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Inkling2(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::SovOmni(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
            Self::Qwen4(model) => model.continuous_decode_batch_workspace_per_row_bytes(),
        }
    }

    pub fn start_decode_state(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
    ) -> Result<NativeChatDecodeState> {
        let config = ChatGenerationConfig::default();
        self.start_decode_state_with_config(messages, max_new_tokens, &config)
    }

    /// Native Qwen3 entry point used once the engine has reserved a physical
    /// block table. Other families remain on their existing compatibility
    /// cache until they publish an equivalent managed adapter.
    pub fn start_qwen3_decode_state_managed(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Qwen3(model) => Ok(NativeChatDecodeState::Qwen3(model.start_decode_managed(
                prompt_ids,
                max_new_tokens,
                config,
                cache,
            )?)),
            _ => Err(Error::InvalidInput(
                "managed Qwen3 KV cache was routed to another model family".to_string(),
            )),
        }
    }

    pub(crate) fn start_qwen35_decode_state_managed(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        prepared: Option<&Qwen35PreparedPrompt>,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Qwen35(model) => Ok(NativeChatDecodeState::Qwen35(
                model.start_decode_state_physical(
                    messages,
                    max_new_tokens,
                    config,
                    prepared,
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "managed Qwen3.5 state was routed to another model family".into(),
            )),
        }
    }

    pub(crate) fn start_qwen36_moe_decode_state_managed(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        prepared: Option<&Qwen36PreparedPrompt>,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Qwen36Moe(model) => Ok(NativeChatDecodeState::Qwen36Moe(
                model.start_decode_state_physical(
                    messages,
                    max_new_tokens,
                    config,
                    prepared,
                    cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "managed Qwen3.5-MoE state was routed to another model family".into(),
            )),
        }
    }

    pub(crate) fn start_lfm2_decode_state_managed(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Lfm2(model) => {
                let mut state = model.begin_resumable_prefill_state_managed(
                    prompt_ids,
                    max_new_tokens,
                    config,
                    cache,
                )?;
                let complete = model.continue_resumable_prefill_managed(
                    &mut state,
                    prompt_ids,
                    0,
                    prompt_ids.len(),
                )?;
                if !complete {
                    return Err(Error::InferenceError(
                        "LFM2 full managed prefill did not complete".into(),
                    ));
                }
                Ok(NativeChatDecodeState::Lfm2(state))
            }
            _ => Err(Error::InvalidInput(
                "managed LFM2 state was routed to another model family".into(),
            )),
        }
    }

    pub(crate) fn start_qwen38_decode_state_managed(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        prepared: Option<&Qwen38PreparedPrompt>,
        target_cache: PhysicalPagedKvCache,
        mtp_cache: Option<PhysicalPagedKvCache>,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Qwen38(model) => Ok(NativeChatDecodeState::Qwen38(
                model.start_decode_state_physical(
                    messages,
                    max_new_tokens,
                    config,
                    prepared,
                    target_cache,
                    mtp_cache,
                )?,
            )),
            _ => Err(Error::InvalidInput(
                "managed Qwen3.8 state was routed to another model family".into(),
            )),
        }
    }

    pub(crate) fn start_resumable_prefill_state_managed(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        prepared: Option<&NativeChatPreparedPrompt>,
        prompt_ids: &[u32],
        target_cache: PhysicalPagedKvCache,
        mtp_cache: Option<PhysicalPagedKvCache>,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Qwen3(model) if prepared.is_none() && mtp_cache.is_none() => Ok(
                NativeChatDecodeState::Qwen3(model.begin_resumable_prefill_managed(
                    prompt_ids,
                    max_new_tokens,
                    config,
                    target_cache,
                )?),
            ),
            Self::Qwen35(model) if mtp_cache.is_none() => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_qwen35)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "Qwen3.5 resumable prefill requires its prepared prompt artifact"
                                .into(),
                        )
                    })?;
                if prepared.prompt_ids() != prompt_ids {
                    return Err(Error::InvalidInput(
                        "Qwen3.5 prepared artifact disagrees with sealed prompt tokens".into(),
                    ));
                }
                Ok(NativeChatDecodeState::Qwen35(
                    model.begin_resumable_prefill_state_physical(
                        prepared,
                        max_new_tokens,
                        config,
                        target_cache,
                    )?,
                ))
            }
            Self::Qwen36Moe(model) => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_qwen36_moe)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "Qwen3.5-MoE resumable prefill requires its prepared prompt artifact"
                                .into(),
                        )
                    })?;
                if prepared.prompt_ids() != prompt_ids {
                    return Err(Error::InvalidInput(
                        "Qwen3.5-MoE prepared artifact disagrees with sealed prompt tokens".into(),
                    ));
                }
                Ok(NativeChatDecodeState::Qwen36Moe(
                    model.begin_resumable_prefill_state_physical(
                        prepared,
                        max_new_tokens,
                        config,
                        target_cache,
                        mtp_cache,
                    )?,
                ))
            }
            Self::Qwen38(model) => {
                let prepared = match prepared {
                    Some(prepared) => Some(prepared.as_qwen38().ok_or_else(|| {
                        Error::InvalidInput(
                            "resumable prefill prepared artifact belongs to another model family"
                                .into(),
                        )
                    })?),
                    None => None,
                };
                if prepared.is_some_and(|prepared| prepared.prompt_ids() != prompt_ids) {
                    return Err(Error::InvalidInput(
                        "resumable prefill prepared artifact disagrees with sealed prompt tokens"
                            .into(),
                    ));
                }
                Ok(NativeChatDecodeState::Qwen38(
                    model.begin_chunked_prefill_state_physical(
                        messages,
                        max_new_tokens,
                        config,
                        prepared,
                        target_cache,
                        mtp_cache,
                    )?,
                ))
            }
            Self::Gemma3(model) if prepared.is_none() && mtp_cache.is_none() => Ok(
                NativeChatDecodeState::Gemma3(model.begin_resumable_prefill_managed(
                    prompt_ids,
                    max_new_tokens,
                    config,
                    target_cache,
                )?),
            ),
            Self::Inkling2(model) if prepared.is_none() => Ok(NativeChatDecodeState::Inkling2(
                model.begin_resumable_prefill_managed(
                    prompt_ids,
                    max_new_tokens,
                    config,
                    crate::models::architectures::inkling2::state::Inkling2Caches::new(target_cache, mtp_cache)?,
                )?,
            )),
            Self::Inkling2(model) => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_inkling2)
                    .filter(|prepared| prepared.prompt_ids() == prompt_ids)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "Inkling 2 prefill was given another prompt's prepared artifact".into(),
                        )
                    })?;
                Ok(NativeChatDecodeState::Inkling2(
                    model.begin_prepared_prefill_managed(
                        prepared,
                        max_new_tokens,
                        config,
                        crate::models::architectures::inkling2::state::Inkling2Caches::new(target_cache, mtp_cache)?,
                    )?,
                ))
            }
            Self::SovOmni(model) if prepared.is_none() => Ok(NativeChatDecodeState::SovOmni(
                model.begin_resumable_prefill_managed(
                    prompt_ids,
                    max_new_tokens,
                    config,
                    sov_omni_caches(target_cache, mtp_cache)?,
                )?,
            )),
            Self::Qwen4(model) if prepared.is_none() && mtp_cache.is_none() => Ok(
                NativeChatDecodeState::Qwen4(model.begin_resumable_prefill_managed(
                    prompt_ids,
                    max_new_tokens,
                    config,
                    target_cache,
                )?),
            ),
            Self::Qwen4(model) if mtp_cache.is_none() => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_qwen4)
                    .filter(|prepared| prepared.prompt_ids() == prompt_ids)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "Qwen4 prefill was given another prompt's prepared artifact".into(),
                        )
                    })?;
                Ok(NativeChatDecodeState::Qwen4(
                    model.begin_prepared_prefill_managed(
                        prepared,
                        max_new_tokens,
                        config,
                        target_cache,
                    )?,
                ))
            }
            Self::SovOmni(model) => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_sov_omni)
                    .filter(|prepared| prepared.prompt_ids() == prompt_ids)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "SOV-Omni prefill was given another prompt's prepared artifact".into(),
                        )
                    })?;
                Ok(NativeChatDecodeState::SovOmni(
                    model.begin_prepared_prefill_managed(
                        prepared,
                        max_new_tokens,
                        config,
                        sov_omni_caches(target_cache, mtp_cache)?,
                    )?,
                ))
            }
            Self::Lfm2(model) if prepared.is_none() && mtp_cache.is_none() => Ok(
                NativeChatDecodeState::Lfm2(model.begin_resumable_prefill_state_managed(
                    prompt_ids,
                    max_new_tokens,
                    config,
                    target_cache,
                )?),
            ),
            _ => Err(Error::InvalidInput(
                "chat model or prepared state does not support resumable managed prefill".into(),
            )),
        }
    }

    pub(crate) fn continue_resumable_prefill(
        &self,
        state: &mut NativeChatDecodeState,
        messages: &[ChatMessage],
        config: &ChatGenerationConfig,
        prepared: Option<&NativeChatPreparedPrompt>,
        prompt_ids: &[u32],
        span_start: usize,
        span_end: usize,
        prompt_tokens: usize,
    ) -> Result<bool> {
        if prompt_ids.len() != prompt_tokens {
            return Err(Error::InvalidInput(format!(
                "resumable prefill sealed {} prompt ids but scheduled {prompt_tokens}",
                prompt_ids.len()
            )));
        }
        let complete = match (self, state) {
            (Self::Qwen3(model), NativeChatDecodeState::Qwen3(state)) if prepared.is_none() => {
                let complete =
                    model.continue_resumable_prefill(state, prompt_ids, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            (Self::Qwen35(model), NativeChatDecodeState::Qwen35(state)) => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_qwen35)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "Qwen3.5 resumable prefill requires its prepared prompt artifact"
                                .into(),
                        )
                    })?;
                if prepared.prompt_ids() != prompt_ids {
                    return Err(Error::InvalidInput(
                        "Qwen3.5 prepared artifact disagrees with sealed prompt tokens".into(),
                    ));
                }
                let complete = model
                    .continue_resumable_prefill_physical(state, prepared, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            (Self::Qwen36Moe(model), NativeChatDecodeState::Qwen36Moe(state)) => {
                let prepared = prepared
                    .and_then(NativeChatPreparedPrompt::as_qwen36_moe)
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "Qwen3.5-MoE resumable prefill requires its prepared prompt artifact"
                                .into(),
                        )
                    })?;
                if prepared.prompt_ids() != prompt_ids {
                    return Err(Error::InvalidInput(
                        "Qwen3.5-MoE prepared artifact disagrees with sealed prompt tokens".into(),
                    ));
                }
                let complete = model
                    .continue_resumable_prefill_physical(state, prepared, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            (Self::Qwen38(model), NativeChatDecodeState::Qwen38(state)) => {
                let prepared = match prepared {
                    Some(prepared) => Some(prepared.as_qwen38().ok_or_else(|| {
                        Error::InvalidInput(
                            "resumable prefill prepared artifact belongs to another model family"
                                .into(),
                        )
                    })?),
                    None => None,
                };
                if prepared.is_some_and(|prepared| prepared.prompt_ids() != prompt_ids) {
                    return Err(Error::InvalidInput(
                        "resumable prefill prepared artifact disagrees with sealed prompt tokens"
                            .into(),
                    ));
                }
                let complete = model.continue_chunked_prefill_physical(
                    state,
                    messages,
                    config,
                    prepared,
                    span_start,
                    span_end,
                    prompt_tokens,
                )?;
                (complete, state.prefill_progress())
            }
            (Self::Gemma3(model), NativeChatDecodeState::Gemma3(state)) if prepared.is_none() => {
                let complete =
                    model.continue_resumable_prefill(state, prompt_ids, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            // A prompt with images: the state took the features when it
            // began, so the artifact only has to be this prompt's.
            (Self::Inkling2(model), NativeChatDecodeState::Inkling2(state))
                if prepared.is_none_or(|prepared| {
                    prepared
                        .as_inkling2()
                        .is_some_and(|prepared| prepared.prompt_ids() == prompt_ids)
                }) =>
            {
                let complete =
                    model.continue_resumable_prefill(state, prompt_ids, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            // A prompt with audio: the state took the embeddings when it
            // began, so the artifact only has to be this prompt's.
            (Self::SovOmni(model), NativeChatDecodeState::SovOmni(state))
                if prepared.is_none_or(|prepared| {
                    prepared
                        .as_sov_omni()
                        .is_some_and(|prepared| prepared.prompt_ids() == prompt_ids)
                }) =>
            {
                let complete =
                    model.continue_resumable_prefill(state, prompt_ids, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            (Self::Lfm2(model), NativeChatDecodeState::Lfm2(state)) if prepared.is_none() => {
                let complete = model
                    .continue_resumable_prefill_managed(state, prompt_ids, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            // A prompt with images: the state took them when it began, so
            // the artifact only has to be this prompt's.
            (Self::Qwen4(model), NativeChatDecodeState::Qwen4(state))
                if prepared.is_none_or(|prepared| {
                    prepared
                        .as_qwen4()
                        .is_some_and(|prepared| prepared.prompt_ids() == prompt_ids)
                }) =>
            {
                let complete =
                    model.continue_resumable_prefill(state, prompt_ids, span_start, span_end)?;
                (complete, state.prefill_progress())
            }
            _ => {
                return Err(Error::InvalidInput(
                    "resumable prefill state does not match the loaded chat model".into(),
                ))
            }
        };
        if complete.1 != span_end {
            return Err(Error::InferenceError(format!(
                "resumable prefill committed cursor {} instead of {span_end}",
                complete.1
            )));
        }
        if complete.0 != (span_end == prompt_tokens) {
            return Err(Error::InferenceError(
                "resumable prefill completion disagrees with the sealed prompt length".into(),
            ));
        }
        Ok(complete.0)
    }

    pub(crate) fn start_gemma3_decode_state_managed(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Gemma3(model) => Ok(NativeChatDecodeState::Gemma3(model.start_decode_managed(
                prompt_ids,
                max_new_tokens,
                config,
                cache,
            )?)),
            _ => Err(Error::InvalidInput(
                "managed Gemma3 state was routed to another model family".into(),
            )),
        }
    }

    pub(crate) fn start_inkling2_decode_state_managed(
        &self,
        prompt_ids: &[u32],
        prepared: Option<&Inkling2PreparedPrompt>,
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
        windowed: Option<PhysicalPagedKvCache>,
    ) -> Result<NativeChatDecodeState> {
        let cache = crate::models::architectures::inkling2::state::Inkling2Caches::new(cache, windowed)?;
        match (self, prepared) {
            (Self::Inkling2(model), Some(prepared)) if prepared.prompt_ids() == prompt_ids => {
                Ok(NativeChatDecodeState::Inkling2(
                    model.start_prepared_decode_managed(prepared, max_new_tokens, config, cache)?,
                ))
            }
            (Self::Inkling2(_), Some(_)) => Err(Error::InvalidInput(
                "Inkling 2 was given another prompt's prepared artifact".into(),
            )),
            (Self::Inkling2(model), None) => Ok(NativeChatDecodeState::Inkling2(
                model.start_decode_managed(prompt_ids, max_new_tokens, config, cache)?,
            )),
            _ => Err(Error::InvalidInput(
                "managed Inkling 2 state was routed to another model family".into(),
            )),
        }
    }

    pub(crate) fn start_sov_omni_decode_state_managed(
        &self,
        prompt_ids: &[u32],
        prepared: Option<&SovOmniPreparedPrompt>,
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
        windowed: Option<PhysicalPagedKvCache>,
    ) -> Result<NativeChatDecodeState> {
        let cache = sov_omni_caches(cache, windowed)?;
        match (self, prepared) {
            (Self::SovOmni(model), Some(prepared)) if prepared.prompt_ids() == prompt_ids => {
                Ok(NativeChatDecodeState::SovOmni(
                    model.start_prepared_decode_managed(prepared, max_new_tokens, config, cache)?,
                ))
            }
            (Self::SovOmni(_), Some(_)) => Err(Error::InvalidInput(
                "SOV-Omni was given another prompt's prepared artifact".into(),
            )),
            (Self::SovOmni(model), None) => Ok(NativeChatDecodeState::SovOmni(
                model.start_decode_managed(prompt_ids, max_new_tokens, config, cache)?,
            )),
            _ => Err(Error::InvalidInput(
                "managed SOV-Omni state was routed to another model family".into(),
            )),
        }
    }

    pub(crate) fn start_qwen4_decode_state_managed(
        &self,
        prompt_ids: &[u32],
        prepared: Option<&Qwen4PreparedPrompt>,
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
        cache: PhysicalPagedKvCache,
    ) -> Result<NativeChatDecodeState> {
        match (self, prepared) {
            (Self::Qwen4(model), Some(prepared)) if prepared.prompt_ids() == prompt_ids => {
                Ok(NativeChatDecodeState::Qwen4(
                    model.start_prepared_decode_managed(prepared, max_new_tokens, config, cache)?,
                ))
            }
            (Self::Qwen4(_), Some(_)) => Err(Error::InvalidInput(
                "Qwen4 was given another prompt's prepared artifact".into(),
            )),
            (Self::Qwen4(model), None) => Ok(NativeChatDecodeState::Qwen4(
                model.start_decode_managed(prompt_ids, max_new_tokens, config, cache)?,
            )),
            _ => Err(Error::InvalidInput(
                "managed Qwen4 state was routed to another model family".into(),
            )),
        }
    }

    pub fn start_decode_state_with_config(
        &self,
        messages: &[ChatMessage],
        max_new_tokens: usize,
        config: &ChatGenerationConfig,
    ) -> Result<NativeChatDecodeState> {
        self.start_decode_state_with_prepared(messages, max_new_tokens, config, None)
    }

    pub fn start_decode_state_with_prepared(
        &self,
        _messages: &[ChatMessage],
        _max_new_tokens: usize,
        _config: &ChatGenerationConfig,
        prepared: Option<&NativeChatPreparedPrompt>,
    ) -> Result<NativeChatDecodeState> {
        match self {
            Self::Qwen3(_) => {
                if prepared.is_some() {
                    return Err(Error::InvalidInput(
                        "Qwen3.5 prepared prompt was routed to a Qwen3 model".to_string(),
                    ));
                }
                Err(Error::InvalidInput(
                    "incremental Qwen3 chat requires scheduler-owned physical state".to_string(),
                ))
            }
            Self::Qwen35(_) => Err(Error::InvalidInput(
                "incremental Qwen3.5 chat requires scheduler-owned physical state".into(),
            )),
            Self::Qwen36Moe(_) => Err(Error::InvalidInput(
                "incremental Qwen3.5-MoE chat requires scheduler-owned physical state".into(),
            )),
            Self::Qwen38(_) => Err(Error::InvalidInput(
                "incremental Qwen3.8 chat requires scheduler-owned physical state".into(),
            )),
            Self::Gemma3(_) => Err(Error::InvalidInput(
                "Incremental decode state is not available for this chat model".to_string(),
            )),
            Self::Lfm2(_) | Self::Inkling2(_) | Self::SovOmni(_) | Self::Qwen4(_) => {
                Err(Error::InvalidInput(
                    "Incremental decode state is not available for this chat model".to_string(),
                ))
            }
        }
    }

    pub fn decode_step(&self, state: &mut NativeChatDecodeState) -> Result<NativeChatDecodeStep> {
        match (self, state) {
            (Self::Qwen4(model), NativeChatDecodeState::Qwen4(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::SovOmni(model), NativeChatDecodeState::SovOmni(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::Inkling2(model), NativeChatDecodeState::Inkling2(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::Qwen3(model), NativeChatDecodeState::Qwen3(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: 1,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::Qwen35(model), NativeChatDecodeState::Qwen35(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::Qwen36Moe(model), NativeChatDecodeState::Qwen36Moe(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::Qwen38(model), NativeChatDecodeState::Qwen38(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::Gemma3(model), NativeChatDecodeState::Gemma3(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: 1,
                    finished: step.finished,
                    logprobs,
                })
            }
            (Self::Lfm2(model), NativeChatDecodeState::Lfm2(state)) => {
                let step = model.decode_step(state)?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                })
            }
            _ => Err(Error::InvalidInput(
                "Chat decode state does not match loaded chat model".to_string(),
            )),
        }
    }

    pub(crate) fn decode_quantum(
        &self,
        state: &mut NativeChatDecodeState,
        input_budget: usize,
    ) -> Result<NativeChatDecodeStep> {
        if let (Self::Qwen38(model), NativeChatDecodeState::Qwen38(state)) = (self, &mut *state) {
            let step = model.decode_quantum(state, input_budget.max(1))?;
            let logprobs = std::mem::take(&mut state.pending_logprobs);
            return Ok(NativeChatDecodeStep {
                delta: step.delta,
                text: step.text,
                tokens_generated: step.tokens_generated,
                input_tokens_committed: step.input_tokens_committed,
                finished: step.finished,
                logprobs,
            });
        }
        if let (Self::Qwen36Moe(model), NativeChatDecodeState::Qwen36Moe(state)) = (self, &mut *state) {
            let step = model.decode_quantum(state, input_budget.max(1))?;
            let logprobs = std::mem::take(&mut state.pending_logprobs);
            return Ok(NativeChatDecodeStep {
                delta: step.delta,
                text: step.text,
                tokens_generated: step.tokens_generated,
                input_tokens_committed: step.input_tokens_committed,
                finished: step.finished,
                logprobs,
            });
        }
        if let (Self::Qwen4(model), NativeChatDecodeState::Qwen4(state)) = (self, &mut *state) {
            // Speculative rounds through the budget where the MTP head is
            // served; the scalar loop below else.
            if model.serves_mtp() {
                let step = model.decode_quantum(state, input_budget.max(1))?;
                let logprobs = std::mem::take(&mut state.pending_logprobs);
                return Ok(NativeChatDecodeStep {
                    delta: step.delta,
                    text: step.text,
                    tokens_generated: step.tokens_generated,
                    input_tokens_committed: step.input_tokens_committed,
                    finished: step.finished,
                    logprobs,
                });
            }
        }
        if let (Self::Inkling2(model), NativeChatDecodeState::Inkling2(state)) = (self, &mut *state) {
            // A speculative round where the drafter is served; one step else.
            let mut delta = String::new();
            let mut text = String::new();
            let mut tokens_generated = 0usize;
            let mut input_tokens_committed = 0usize;
            let mut finished = false;
            let mut logprobs = Vec::new();
            let mut budget = input_budget.max(1);
            while budget > 0 {
                let step = model.decode_quantum(state, budget)?;
                logprobs.extend(std::mem::take(&mut state.pending_logprobs));
                delta.push_str(&step.delta);
                text = step.text;
                tokens_generated = step.tokens_generated;
                input_tokens_committed += step.input_tokens_committed;
                finished = step.finished;
                budget = budget.saturating_sub(step.input_tokens_committed.max(1));
                if finished {
                    break;
                }
            }
            return Ok(NativeChatDecodeStep {
                delta,
                text,
                tokens_generated,
                input_tokens_committed,
                finished,
                logprobs,
            });
        }
        let mut delta = String::new();
        let mut text = String::new();
        let mut tokens_generated = 0usize;
        let mut input_tokens_committed = 0usize;
        let mut finished = false;
        let mut logprobs = Vec::new();
        for _ in 0..input_budget.max(1) {
            let step = self.decode_step(state)?;
            delta.push_str(&step.delta);
            text = step.text;
            tokens_generated = step.tokens_generated;
            input_tokens_committed =
                input_tokens_committed.saturating_add(step.input_tokens_committed);
            finished = step.finished;
            logprobs.extend(step.logprobs);
            if finished {
                break;
            }
        }
        Ok(NativeChatDecodeStep {
            delta,
            text,
            tokens_generated,
            input_tokens_committed,
            finished,
            logprobs,
        })
    }

    /// DS9.4: one shared speculative envelope over continuous rows. The
    /// Qwen3.8 and qwen3.6-MoE MTP models support it; other families reject
    /// the route.
    pub(crate) fn decode_speculative_batch(
        &self,
        states: &mut [&mut NativeChatDecodeState],
        input_budget: usize,
    ) -> Result<Vec<NativeChatDecodeStep>> {
        match self {
            Self::Qwen38(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Qwen38(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Qwen3.8 speculative envelope received another model's state"
                                    .into(),
                            ))
                        }
                    }
                }
                let steps = model.decode_speculative_batch(&mut typed, input_budget)?;
                let mut out = Vec::with_capacity(steps.len());
                for (step, state) in steps.into_iter().zip(typed.iter_mut()) {
                    let logprobs = std::mem::take(&mut state.pending_logprobs);
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Qwen36Moe(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Qwen36Moe(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Qwen3.6-MoE speculative envelope received another model's state"
                                    .into(),
                            ))
                        }
                    }
                }
                let steps = model.decode_speculative_batch(&mut typed, input_budget)?;
                let mut out = Vec::with_capacity(steps.len());
                for (step, state) in steps.into_iter().zip(typed.iter_mut()) {
                    let logprobs = std::mem::take(&mut state.pending_logprobs);
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            _ => Err(Error::InvalidInput(
                "speculative envelopes require an MTP speculative model".into(),
            )),
        }
    }

    pub fn decode_step_batch(
        &self,
        states: &mut [&mut NativeChatDecodeState],
    ) -> Result<Vec<NativeChatDecodeStep>> {
        match self {
            Self::Qwen4(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Qwen4(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Qwen4 continuous batch received another model's state".into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Qwen3(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Qwen3(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Qwen3 continuous batch received another model's state".into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: 1,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::SovOmni(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::SovOmni(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "SOV-Omni continuous batch received another model's state"
                                    .into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Inkling2(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Inkling2(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Inkling 2 continuous batch received another model's state"
                                    .into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Gemma3(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Gemma3(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Gemma3 continuous batch received another model's state".into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: 1,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Qwen38(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Qwen38(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Qwen3.8 continuous batch received another model's state".into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: 1,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Qwen35(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Qwen35(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Qwen3.5 continuous batch received another model's state".into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Qwen36Moe(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Qwen36Moe(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "Qwen3.5-MoE continuous batch received another model's state".into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
            Self::Lfm2(model) => {
                let mut typed = Vec::with_capacity(states.len());
                for state in states.iter_mut() {
                    match &mut **state {
                        NativeChatDecodeState::Lfm2(state) => typed.push(state),
                        _ => {
                            return Err(Error::InvalidInput(
                                "LFM2 continuous batch received another model's state".into(),
                            ))
                        }
                    }
                }
                let typed_steps = model.decode_step_batch(&mut typed)?;
                let mut out = Vec::with_capacity(typed_steps.len());
                for (step, state) in typed_steps.into_iter().zip(states.iter_mut()) {
                    let logprobs = state.drain_pending_logprobs();
                    out.push(NativeChatDecodeStep {
                        delta: step.delta,
                        text: step.text,
                        tokens_generated: step.tokens_generated,
                        input_tokens_committed: step.input_tokens_committed,
                        finished: step.finished,
                        logprobs,
                    });
                }
                Ok(out)
            }
        }
    }
}

#[derive(Clone)]
pub struct ModelRegistry {
    performance: crate::performance::PerformanceConfig,
    prefix_reuse: PrefixReuseMode,
    granite_speech: crate::config::GraniteSpeechOptions,
    models_dir: PathBuf,
    device: DeviceProfile,
    asr_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<NativeAsrModel>>>>>,
    audio_chat_models:
        Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<NativeAudioChatModel>>>>>,
    diarization_models:
        Arc<RwLock<HashMap<ModelVariant, Arc<OnceCell<Arc<NativeDiarizationModel>>>>>>,
    chat_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<NativeChatModel>>>>>,
    voxtral_models:
        Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<VoxtralRealtimeModel>>>>>,
    voxtral_tts_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<VoxtralTtsModel>>>>>,
    chatterbox_tts_models:
        Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<ChatterboxTtsModel>>>>>,
    maya1_tts_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<Maya1TtsModel>>>>>,
    ming_tts_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<MingTtsModel>>>>>,
    maya2_tts_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<Maya2TtsModel>>>>>,
    vibevoice_tts_models:
        Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<VibeVoiceTtsModel>>>>>,
    fish_s2_tts_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<FishS2TtsModel>>>>>,
    audio8_tts_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<Audio8TtsModel>>>>>,
    fish_drama3_tts_models:
        Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<FishDrama3Model>>>>>,
    qwen_tts_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<Qwen3TtsModel>>>>>,
    kokoro_models: Arc<RwLock<HashMap<ModelVariant, Arc<TrackedModelEntry<KokoroTtsModel>>>>>,
    effective_contexts: Arc<std::sync::RwLock<HashMap<ModelVariant, usize>>>,
    /// The continuous decode width each loaded ASR model fitted at load.
    asr_decode_widths: Arc<std::sync::RwLock<HashMap<ModelVariant, usize>>>,
    kv_storage: Arc<std::sync::RwLock<HashMap<ModelVariant, Vec<KvStorageReport>>>>,
    /// Which loaded variant owns each managed KV model instance (metric labels).
    kv_instances: Arc<std::sync::RwLock<HashMap<crate::engine::ModelInstanceId, ModelVariant>>>,
    /// Per loaded model: what admission priced for its weights and what the
    /// device observer saw them occupy (TADM-13).
    weight_residency: Arc<std::sync::RwLock<HashMap<ModelVariant, WeightResidency>>>,
}

/// Explicit name for the in-memory registry of loaded native model handles.
///
/// `ModelRegistry` remains the compatibility name used throughout the current
/// runtime. New architecture work should prefer `LoadedModelRegistry` when the
/// distinction from catalog and artifact registries matters.
pub type LoadedModelRegistry = ModelRegistry;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct LoadedModelDiagnostics {
    pub variant_id: String,
    pub variant: String,
    pub family: &'static str,
    pub task: &'static str,
    pub handle_kind: &'static str,
    pub loaded_model_kind: &'static str,
    pub backend_kind: String,
    pub device_kind: String,
    pub actual_device_kind: Option<String>,
    pub actual_compute_dtype: Option<String>,
    pub default_compute_dtype: String,
    pub default_dtype_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_context_tokens: Option<usize>,
    /// Rows the model's ASR decode batches, as its load fitted them to
    /// memory (on CUDA with an automatic width, up to 32 for the families
    /// certified wider; its encoders and prefill run at the engine rows).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_decode_width: Option<usize>,
    /// The KV page size and storage dtype each managed paged domain actually
    /// uses. The process-wide cache policy reports the requested dtype, but a
    /// family may store wider KV (Qwen3.5 stores F32 on CPU/Metal).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_storage: Option<Vec<KvStorageReport>>,
    /// Priced vs actual weights (TADM-13): what load admission authorized
    /// for the weights and what the device observer (Metal
    /// `currentAllocatedSize`, CUDA `mem_get_info`) saw them take.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_residency: Option<WeightResidency>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_incremental_decode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_realtime_stream_decode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family_diagnostics: Option<Value>,
}

/// One managed paged domain's physical KV geometry, as resolved at load.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct KvStorageReport {
    pub domain: u32,
    pub page_tokens: u32,
    pub dtype: String,
}

/// A loaded model's weights, priced and observed, in the load domain's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct WeightResidency {
    /// The load peak admission authorized.
    pub priced_bytes: u64,
    /// The device growth observed over the weight load (after the fence).
    pub observed_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct LoadedModelActualRuntime {
    device_kind: Option<String>,
    compute_dtype: Option<String>,
}

impl LoadedModelActualRuntime {
    fn from_values(device_kind: Option<&str>, compute_dtype: Option<&str>) -> Self {
        Self {
            device_kind: device_kind.and_then(normalize_observed_runtime_value),
            compute_dtype: compute_dtype.and_then(normalize_observed_runtime_value),
        }
    }

    fn from_diagnostics(diagnostics: &Value, device_pointer: &str, dtype_pointer: &str) -> Self {
        Self::from_values(
            diagnostics.pointer(device_pointer).and_then(Value::as_str),
            diagnostics.pointer(dtype_pointer).and_then(Value::as_str),
        )
    }
}

fn normalize_observed_runtime_value(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_ascii_lowercase())
}

/// Process-wide TTS fast-path counters for a loaded model's diagnostics:
/// each one counts a path that replaced a slower one, so a live server
/// shows whether it ran.
fn tts_fast_path_counters(family: ModelFamily) -> Option<Value> {
    use crate::models::architectures::{audio8, fish_s2, kokoro, qwen3, voxtral};
    match family {
        ModelFamily::Qwen3Tts => Some(serde_json::json!({
            "codec_stream_frames_total": qwen3::tts::qwen3_tts_codec_stream_frames(),
        })),
        ModelFamily::VoxtralTts => Some(serde_json::json!({
            "lm_rope_uploads_total": voxtral::lm::voxtral_lm_rope_uploads(),
            "acoustic_step_uploads_total": voxtral::tts::acoustic::voxtral_acoustic_step_uploads(),
        })),
        ModelFamily::KokoroTts => Some(serde_json::json!({
            "fused_lstm_steps_total": kokoro::kokoro_fused_lstm_steps(),
            "checkpoint_parses_total": kokoro::kokoro_checkpoint_parses(),
        })),
        ModelFamily::FishS2Tts => Some(serde_json::json!({
            "resident_fast_frames_total": fish_s2::fast::fish_s2_resident_fast_frames(),
        })),
        ModelFamily::Audio8Tts => Some(serde_json::json!({
            "resident_fast_frames_total": audio8::fast::audio8_resident_fast_frames(),
        })),
        ModelFamily::FishDrama3Tts => {
            use crate::models::architectures::fish_drama3::device::{self, sampling as resident};
            let mut counters = serde_json::json!({
                "resident_frames_total": resident::fish_drama3_resident_frames(),
                "resident_readbacks_total": resident::fish_drama3_resident_readbacks(),
                "resident_host_fallbacks_total": resident::fish_drama3_resident_host_fallbacks(),
            });
            if let (Some(fields), serde_json::Value::Object(paths)) =
                (counters.as_object_mut(), device::fast_path_counters())
            {
                fields.extend(paths);
            }
            Some(counters)
        }
        _ => None,
    }
}

/// `diagnostics` with `variant`'s fast-path counters added beside its own
/// fields.
fn with_tts_fast_path_counters(variant: ModelVariant, diagnostics: Option<Value>) -> Option<Value> {
    let Some(counters) = tts_fast_path_counters(variant.family()) else {
        return diagnostics;
    };
    let mut merged = diagnostics.unwrap_or_else(|| Value::Object(Default::default()));
    if let (Some(fields), Value::Object(counters)) = (merged.as_object_mut(), counters) {
        fields.extend(counters);
    }
    Some(merged)
}

fn loaded_model_diagnostics_entry(
    device: &DeviceProfile,
    variant: ModelVariant,
    handle_kind: &'static str,
    loaded_model_kind: &'static str,
    actual_runtime: LoadedModelActualRuntime,
    supports_incremental_decode: Option<bool>,
    supports_realtime_stream_decode: Option<bool>,
    family_diagnostics: Option<Value>,
) -> LoadedModelDiagnostics {
    let family = variant.family();
    let dtype_selection =
        device.resolve_dtype(DTypeSelectionRequest::new(None).with_model_family(family));

    LoadedModelDiagnostics {
        variant_id: variant.dir_name().to_string(),
        variant: variant.to_string(),
        family: model_family_name(family),
        task: variant.primary_task().as_str(),
        handle_kind,
        loaded_model_kind,
        backend_kind: format!("{:?}", device.kind).to_ascii_lowercase(),
        device_kind: format!("{:?}", device.kind),
        actual_device_kind: actual_runtime.device_kind,
        actual_compute_dtype: actual_runtime.compute_dtype,
        default_compute_dtype: format!("{:?}", dtype_selection.dtype).to_ascii_lowercase(),
        default_dtype_reason: dtype_selection.reason.into_owned(),
        effective_context_tokens: None,
        asr_decode_width: None,
        kv_storage: None,
        weight_residency: None,
        supports_incremental_decode,
        supports_realtime_stream_decode,
        family_diagnostics,
    }
}

fn model_family_name(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::Qwen3Tts => "qwen3_tts",
        ModelFamily::KokoroTts => "kokoro_tts",
        ModelFamily::VoxtralTts => "voxtral_tts",
        ModelFamily::ChatterboxTts => "chatterbox_tts",
        ModelFamily::Maya1Tts => "maya1_tts",
        ModelFamily::MingTts => "ming_tts",
        ModelFamily::Maya2Tts => "maya2_tts",
        ModelFamily::VibeVoiceTts => "vibevoice_tts",
        ModelFamily::FishS2Tts => "fish_s2_tts",
        ModelFamily::Audio8Tts => "audio8_tts",
        ModelFamily::FishDrama3Tts => "fish_drama3_tts",
        ModelFamily::ParakeetAsr => "parakeet_asr",
        ModelFamily::WhisperAsr => "whisper_asr",
        ModelFamily::Qwen3Asr => "qwen3_asr",
        ModelFamily::VibeVoiceAsr => "vibevoice_asr",
        ModelFamily::NemotronAsr => "nemotron_asr",
        ModelFamily::GraniteSpeechAsr => "granite_speech_asr",
        ModelFamily::GraniteSpeech5Asr => "granite_speech5_asr",
        ModelFamily::RumbleAsr => "rumble_asr",
        ModelFamily::CohereTranscribe2Asr => "cohere_transcribe2_asr",
        ModelFamily::NemotronTranscribeAsr => "nemotron_transcribe_asr",
        ModelFamily::SovTranscribeAsr => "sov_transcribe_asr",
        ModelFamily::SortformerDiarization => "sortformer_diarization",
        ModelFamily::Qwen3Chat => "qwen3_chat",
        ModelFamily::Qwen3MoeChat => "qwen3_moe_chat",
        ModelFamily::Qwen35Chat => "qwen35_chat",
        ModelFamily::Qwen35MoeChat => "qwen35_moe_chat",
        ModelFamily::Qwen38Chat => "qwen38_chat",
        ModelFamily::Lfm2Chat => "lfm2_chat",
        ModelFamily::Lfm3Chat => "lfm3_chat",
        ModelFamily::Lfm25Audio => "lfm25_audio",
        ModelFamily::Lfm3Audio => "lfm3_audio",
        ModelFamily::Gemma3Chat => "gemma3_chat",
        ModelFamily::Inkling2Chat => "inkling2_chat",
        ModelFamily::SovOmniChat => "sov_omni_chat",
        ModelFamily::Qwen4Chat => "qwen4_chat",
        ModelFamily::Qwen3ForcedAligner => "qwen3_forced_aligner",
        ModelFamily::Voxtral => "voxtral",
        ModelFamily::Tokenizer => "tokenizer",
    }
}

fn native_asr_model_kind(model: &NativeAsrModel) -> &'static str {
    match model {
        NativeAsrModel::Qwen3(_) => "qwen3_asr",
        NativeAsrModel::Parakeet(_) => "parakeet_asr",
        NativeAsrModel::Nemotron(_) => "nemotron_asr",
        NativeAsrModel::WhisperTurbo(_) => "whisper_turbo_asr",
        NativeAsrModel::VibeVoice(_) => "vibevoice_asr",
        NativeAsrModel::GraniteSpeech(_) => "granite_speech_asr",
        NativeAsrModel::GraniteSpeech5(_) => "granite_speech5_asr",
        NativeAsrModel::Rumble(_) => "rumble_asr",
        NativeAsrModel::CohereTranscribe2(_) => "cohere_transcribe2_asr",
        NativeAsrModel::NemotronTranscribe(_) => "nemotron_transcribe_asr",
        NativeAsrModel::SovTranscribe(_) => "sov_transcribe_asr",
    }
}

fn native_asr_runtime_diagnostics(
    model: &NativeAsrModel,
) -> (LoadedModelActualRuntime, Option<Value>) {
    match model {
        NativeAsrModel::Nemotron(model) => {
            let diagnostics = model.diagnostics();
            let actual_runtime = LoadedModelActualRuntime::from_diagnostics(
                &diagnostics,
                "/device",
                "/dtype_plan/activations",
            );
            (actual_runtime, Some(diagnostics))
        }
        NativeAsrModel::GraniteSpeech(model) => {
            let diagnostics = model.diagnostics_summary();
            let actual_runtime =
                LoadedModelActualRuntime::from_diagnostics(&diagnostics, "/device_kind", "/dtype");
            (actual_runtime, Some(diagnostics))
        }
        NativeAsrModel::Rumble(model) => {
            let diagnostics = model.diagnostics_summary();
            let actual_runtime =
                LoadedModelActualRuntime::from_diagnostics(&diagnostics, "/device_kind", "/dtype");
            (actual_runtime, Some(diagnostics))
        }
        NativeAsrModel::GraniteSpeech5(model) => {
            let diagnostics = model.diagnostics_summary();
            let actual_runtime =
                LoadedModelActualRuntime::from_diagnostics(&diagnostics, "/device_kind", "/dtype");
            (actual_runtime, Some(diagnostics))
        }
        NativeAsrModel::NemotronTranscribe(model) => {
            let diagnostics = model.diagnostics_summary();
            let actual_runtime =
                LoadedModelActualRuntime::from_diagnostics(&diagnostics, "/device_kind", "/dtype");
            (actual_runtime, Some(diagnostics))
        }
        NativeAsrModel::SovTranscribe(model) => {
            let diagnostics = model.diagnostics_summary();
            let actual_runtime =
                LoadedModelActualRuntime::from_diagnostics(&diagnostics, "/device_kind", "/dtype");
            (actual_runtime, Some(diagnostics))
        }
        _ => (LoadedModelActualRuntime::default(), None),
    }
}

fn native_audio_chat_model_kind(model: &NativeAudioChatModel) -> &'static str {
    match model {
        NativeAudioChatModel::Lfm25Audio(_) => "lfm25_audio",
        NativeAudioChatModel::Lfm3Audio(_) => "lfm3_audio",
    }
}

fn native_diarization_model_kind(model: &NativeDiarizationModel) -> &'static str {
    match model {
        NativeDiarizationModel::Sortformer(_) => "sortformer_diarization",
    }
}

fn native_chat_model_kind(model: &NativeChatModel) -> &'static str {
    match model {
        NativeChatModel::Qwen3(_) => "qwen3_chat",
        NativeChatModel::Qwen35(_) => "qwen35_chat",
        NativeChatModel::Qwen36Moe(_) => "qwen35_moe_chat",
        NativeChatModel::Qwen38(_) => "qwen38_chat",
        NativeChatModel::Gemma3(_) => "gemma3_chat",
        NativeChatModel::Inkling2(_) => "inkling2_chat",
        NativeChatModel::SovOmni(_) => "sov_omni_chat",
        NativeChatModel::Qwen4(_) => "qwen4_chat",
        NativeChatModel::Lfm2(_) => "lfm2_chat",
    }
}

impl ModelRegistry {
    pub fn new(models_dir: PathBuf, device: DeviceProfile) -> Self {
        Self::new_with_performance(models_dir, device, Default::default())
    }

    /// Capture policy once for this registry. Invalid configuration is reported
    /// at load, preserving the infallible legacy constructor API.
    pub fn new_with_performance(
        models_dir: PathBuf,
        device: DeviceProfile,
        performance: crate::performance::PerformanceConfig,
    ) -> Self {
        Self {
            performance: performance.snapshot_env(),
            prefix_reuse: PrefixReuseMode::default(),
            granite_speech: crate::config::GraniteSpeechOptions::default().with_env_fallback(),
            models_dir,
            device,
            asr_models: Arc::new(RwLock::new(HashMap::new())),
            audio_chat_models: Arc::new(RwLock::new(HashMap::new())),
            diarization_models: Arc::new(RwLock::new(HashMap::new())),
            chat_models: Arc::new(RwLock::new(HashMap::new())),
            voxtral_models: Arc::new(RwLock::new(HashMap::new())),
            voxtral_tts_models: Arc::new(RwLock::new(HashMap::new())),
            chatterbox_tts_models: Arc::new(RwLock::new(HashMap::new())),
            maya1_tts_models: Arc::new(RwLock::new(HashMap::new())),
            ming_tts_models: Arc::new(RwLock::new(HashMap::new())),
            maya2_tts_models: Arc::new(RwLock::new(HashMap::new())),
            vibevoice_tts_models: Arc::new(RwLock::new(HashMap::new())),
            fish_s2_tts_models: Arc::new(RwLock::new(HashMap::new())),
            audio8_tts_models: Arc::new(RwLock::new(HashMap::new())),
            fish_drama3_tts_models: Arc::new(RwLock::new(HashMap::new())),
            qwen_tts_models: Arc::new(RwLock::new(HashMap::new())),
            kokoro_models: Arc::new(RwLock::new(HashMap::new())),
            effective_contexts: Arc::new(std::sync::RwLock::new(HashMap::new())),
            asr_decode_widths: Arc::new(std::sync::RwLock::new(HashMap::new())),
            kv_storage: Arc::new(std::sync::RwLock::new(HashMap::new())),
            kv_instances: Arc::new(std::sync::RwLock::new(HashMap::new())),
            weight_residency: Arc::new(std::sync::RwLock::new(HashMap::new())),
        }
    }

    /// Immutable policy captured for this registry's model loads.
    pub fn performance(&self) -> &crate::performance::PerformanceConfig {
        &self.performance
    }

    /// Pin the prefix-reuse decision mode for every model this registry
    /// loads. The registry default is fail-closed; the serving layer resolves
    /// the catalog-auto default before handing the registry out.
    pub fn with_prefix_reuse_mode(mut self, prefix_reuse: PrefixReuseMode) -> Self {
        self.prefix_reuse = prefix_reuse;
        self
    }

    /// The prefix-reuse decision mode this registry's loads apply.
    pub(crate) fn prefix_reuse_mode(&self) -> PrefixReuseMode {
        self.prefix_reuse
    }

    /// Pin the Granite speech overrides (already resolved against the
    /// environment) for every Granite model this registry loads.
    pub fn with_granite_speech(
        mut self,
        granite_speech: crate::config::GraniteSpeechOptions,
    ) -> Self {
        self.granite_speech = granite_speech;
        self
    }

    /// Record the page size and storage dtype of every paged domain a loaded
    /// managed runtime resolved, for `/v1/health` model diagnostics.
    pub(crate) fn publish_kv_storage(
        &self,
        variant: ModelVariant,
        runtime: &crate::engine::ManagedKvModelRuntime,
    ) {
        let reports = runtime
            .plan()
            .groups
            .iter()
            .map(|group| KvStorageReport {
                domain: group.domain.get(),
                page_tokens: group.page_tokens,
                dtype: format!("{:?}", group.storage.dtype()).to_ascii_lowercase(),
            })
            .collect::<Vec<_>>();
        let mut storage = self
            .kv_storage
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        let entry = storage.entry(variant).or_default();
        for report in reports {
            if !entry.contains(&report) {
                entry.push(report);
            }
        }
        self.kv_instances
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(runtime.plan().model_instance, variant);
    }

    /// The loaded variant that owns a managed KV model instance, if any.
    pub(crate) fn kv_instance_variant(
        &self,
        model_instance: crate::engine::ModelInstanceId,
    ) -> Option<ModelVariant> {
        self.kv_instances
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&model_instance)
            .copied()
    }

    pub(crate) fn publish_effective_context(
        &self,
        variant: ModelVariant,
        tokens: u64,
    ) -> Result<()> {
        let tokens = usize::try_from(tokens)
            .map_err(|_| Error::ModelLoadError("effective context exceeds usize".into()))?;
        if tokens == 0 {
            return Err(Error::ModelLoadError(
                "effective context must be greater than zero".into(),
            ));
        }
        self.effective_contexts
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .entry(variant)
            .and_modify(|current| *current = (*current).min(tokens))
            .or_insert(tokens);
        Ok(())
    }

    /// Record the continuous decode width a loaded ASR model fitted, for
    /// `/v1/health` model diagnostics.
    pub(crate) fn publish_asr_decode_width(&self, variant: ModelVariant, rows: usize) {
        self.asr_decode_widths
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(variant, rows);
    }

    /// The continuous decode width `variant` loaded with, when its load
    /// fitted one.
    pub(crate) fn asr_decode_width(&self, variant: ModelVariant) -> Option<usize> {
        self.asr_decode_widths
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&variant)
            .copied()
    }

    pub(crate) fn effective_context(&self, variant: ModelVariant) -> Option<usize> {
        self.effective_contexts
            .read()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(&variant)
            .copied()
    }

    /// Record what admission priced for `variant`'s weights and what the
    /// device observer saw the load allocate.
    pub(crate) fn publish_weight_residency(
        &self,
        variant: ModelVariant,
        residency: WeightResidency,
    ) {
        self.weight_residency
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(variant, residency);
    }

    pub(crate) fn clear_weight_residency(&self, variant: ModelVariant) {
        self.weight_residency
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(&variant);
    }

    pub(crate) fn clear_effective_context(&self, variant: ModelVariant) {
        self.effective_contexts
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(&variant);
        self.asr_decode_widths
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(&variant);
        self.kv_storage
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(&variant);
        self.kv_instances
            .write()
            .unwrap_or_else(|poison| poison.into_inner())
            .retain(|_, owner| *owner != variant);
    }

    pub fn device(&self) -> &DeviceProfile {
        &self.device
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub async fn loaded_model_diagnostics(&self) -> Vec<LoadedModelDiagnostics> {
        let mut diagnostics = Vec::new();

        {
            let guard = self.asr_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.ready_model() else {
                    continue;
                };
                let (actual_runtime, family_diagnostics) = native_asr_runtime_diagnostics(&model);
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "native_asr",
                    native_asr_model_kind(&model),
                    actual_runtime,
                    Some(model.supports_incremental_decode()),
                    Some(model.supports_realtime_stream_decode()),
                    family_diagnostics,
                ));
            }
        }

        {
            let guard = self.audio_chat_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.model.get() else {
                    continue;
                };
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "native_audio_chat",
                    native_audio_chat_model_kind(model),
                    match model.as_ref() {
                        NativeAudioChatModel::Lfm25Audio(model) => {
                            LoadedModelActualRuntime::from_values(
                                Some(&format!("{:?}", model.device().kind)),
                                None,
                            )
                        }
                        NativeAudioChatModel::Lfm3Audio(model) => {
                            LoadedModelActualRuntime::from_values(
                                Some(&format!("{:?}", model.device().kind)),
                                None,
                            )
                        }
                    },
                    None,
                    None,
                    None,
                ));
            }
        }

        {
            let guard = self.diarization_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.get() else {
                    continue;
                };
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "native_diarization",
                    native_diarization_model_kind(model),
                    LoadedModelActualRuntime::default(),
                    None,
                    None,
                    Some(model.family_diagnostics()),
                ));
            }
        }

        {
            let guard = self.chat_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.model.get() else {
                    continue;
                };
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "native_chat",
                    native_chat_model_kind(model),
                    match model.as_ref() {
                        NativeChatModel::Qwen3(model) => LoadedModelActualRuntime::from_values(
                            Some(model.runtime_device_kind().as_str()),
                            model.runtime_compute_dtype().as_deref(),
                        ),
                        NativeChatModel::Qwen38(model) => LoadedModelActualRuntime::from_values(
                            Some(model.device_kind().as_str()),
                            model.runtime_compute_dtype(),
                        ),
                        NativeChatModel::Qwen4(model) => LoadedModelActualRuntime::from_values(
                            Some(model.runtime_device_kind().as_str()),
                            model.runtime_compute_dtype().as_deref(),
                        ),
                        _ => LoadedModelActualRuntime::default(),
                    },
                    Some(model.supports_incremental_decode()),
                    None,
                    match model.as_ref() {
                        NativeChatModel::Qwen35(model) => Some(model.runtime_diagnostics()),
                        NativeChatModel::Qwen38(model) => Some(model.runtime_diagnostics()),
                        NativeChatModel::Qwen36Moe(model) => Some(model.runtime_diagnostics()),
                        NativeChatModel::Lfm2(model) => Some(model.runtime_diagnostics()),
                        NativeChatModel::Inkling2(model) => Some(model.runtime_diagnostics()),
                        NativeChatModel::SovOmni(model) => Some(model.runtime_diagnostics()),
                        NativeChatModel::Qwen4(model) => Some(model.runtime_diagnostics()),
                        _ => None,
                    },
                ));
            }
        }

        {
            let guard = self.voxtral_models.read().await;
            for (variant, entry) in guard.iter() {
                if entry.ready_model().is_some() {
                    diagnostics.push(loaded_model_diagnostics_entry(
                        &self.device,
                        *variant,
                        "voxtral_realtime",
                        "voxtral_realtime",
                        LoadedModelActualRuntime::default(),
                        None,
                        Some(true),
                        None,
                    ));
                }
            }
        }

        {
            let guard = self.voxtral_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                if let Some(model) = entry.ready_model() {
                    let precision = serde_json::json!({
                        "precision": model
                            .precision()
                            .map(crate::kernels::numeric_check::PrecisionLoad::diagnostics),
                        "flow_graphs": model.flow_graphs_diagnostics(),
                    });
                    diagnostics.push(loaded_model_diagnostics_entry(
                        &self.device,
                        *variant,
                        "voxtral_tts",
                        "voxtral_tts",
                        LoadedModelActualRuntime::default(),
                        None,
                        None,
                        with_tts_fast_path_counters(*variant, Some(precision)),
                    ));
                }
            }
        }

        {
            let guard = self.chatterbox_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                if let Some(model) = entry.ready_model() {
                    diagnostics.push(loaded_model_diagnostics_entry(
                        &self.device,
                        *variant,
                        "chatterbox_tts",
                        "chatterbox_tts",
                        LoadedModelActualRuntime::default(),
                        None,
                        None,
                        serde_json::to_value(model.diagnostics()).ok(),
                    ));
                }
            }
        }

        {
            let guard = self.maya1_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                if let Some(model) = entry.ready_model() {
                    diagnostics.push(loaded_model_diagnostics_entry(
                        &self.device,
                        *variant,
                        "maya1_tts",
                        "maya1_tts",
                        LoadedModelActualRuntime::default(),
                        None,
                        None,
                        serde_json::to_value(model.diagnostics()).ok(),
                    ));
                }
            }
        }

        {
            let guard = self.ming_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                if let Some(model) = entry.ready_model() {
                    let model_diagnostics = model.diagnostics();
                    let device_kind = format!("{:?}", self.device.kind);
                    diagnostics.push(loaded_model_diagnostics_entry(
                        &self.device,
                        *variant,
                        "ming_tts",
                        "ming_tts",
                        // The language model's dtype: what the device runs
                        // after the load's precision probe.
                        LoadedModelActualRuntime::from_values(
                            Some(&device_kind),
                            Some(&model_diagnostics.dtype),
                        ),
                        None,
                        None,
                        serde_json::to_value(model_diagnostics).ok(),
                    ));
                }
            }
        }

        {
            let guard = self.maya2_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                if let Some(model) = entry.ready_model() {
                    diagnostics.push(loaded_model_diagnostics_entry(
                        &self.device,
                        *variant,
                        "maya2_tts",
                        "maya2_tts",
                        LoadedModelActualRuntime::default(),
                        None,
                        None,
                        serde_json::to_value(model.diagnostics()).ok(),
                    ));
                }
            }
        }

        {
            let guard = self.vibevoice_tts_models.read().await;
            for (variant, cell) in guard.iter() {
                let Some(model) = cell.model.get() else {
                    continue;
                };
                let model_diagnostics = model.diagnostics();
                let actual_runtime = LoadedModelActualRuntime::from_values(
                    Some(&model_diagnostics.device_kind),
                    Some(&model_diagnostics.dtype),
                );
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "vibevoice_tts",
                    "vibevoice_tts",
                    actual_runtime,
                    None,
                    None,
                    serde_json::to_value(model_diagnostics).ok(),
                ));
            }
        }

        {
            let guard = self.fish_s2_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.model.get() else {
                    continue;
                };
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "fish_s2_tts",
                    "fish_s2_tts",
                    LoadedModelActualRuntime::default(),
                    None,
                    None,
                    with_tts_fast_path_counters(
                        *variant,
                        serde_json::to_value(model.diagnostics()).ok(),
                    ),
                ));
            }
        }
        {
            let guard = self.audio8_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.model.get() else {
                    continue;
                };
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "audio8_tts",
                    "audio8_tts",
                    LoadedModelActualRuntime::default(),
                    None,
                    None,
                    with_tts_fast_path_counters(
                        *variant,
                        serde_json::to_value(model.diagnostics()).ok(),
                    ),
                ));
            }
        }

        {
            let guard = self.fish_drama3_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.model.get() else {
                    continue;
                };
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "fish_drama3_tts",
                    "fish_drama3_tts",
                    LoadedModelActualRuntime::default(),
                    None,
                    None,
                    with_tts_fast_path_counters(*variant, Some(model.diagnostics_summary())),
                ));
            }
        }

        {
            let guard = self.qwen_tts_models.read().await;
            for (variant, entry) in guard.iter() {
                let Some(model) = entry.model.get() else {
                    continue;
                };
                let model_diagnostics = model.diagnostics();
                let actual_runtime = LoadedModelActualRuntime::from_values(
                    Some(&model_diagnostics.device_kind),
                    Some(&model_diagnostics.talker_dtype),
                );
                diagnostics.push(loaded_model_diagnostics_entry(
                    &self.device,
                    *variant,
                    "qwen3_tts",
                    "qwen3_tts",
                    actual_runtime,
                    None,
                    None,
                    with_tts_fast_path_counters(
                        *variant,
                        serde_json::to_value(model_diagnostics).ok(),
                    ),
                ));
            }
        }

        {
            let guard = self.kokoro_models.read().await;
            for (variant, entry) in guard.iter() {
                if entry.model.get().is_some() {
                    diagnostics.push(loaded_model_diagnostics_entry(
                        &self.device,
                        *variant,
                        "kokoro_tts",
                        "kokoro_tts",
                        LoadedModelActualRuntime::default(),
                        None,
                        None,
                        with_tts_fast_path_counters(*variant, None),
                    ));
                }
            }
        }

        for entry in &mut diagnostics {
            entry.weight_residency = self
                .weight_residency
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .iter()
                .find_map(|(variant, residency)| {
                    (variant.dir_name() == entry.variant_id).then_some(*residency)
                });
            entry.kv_storage = self
                .kv_storage
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .iter()
                .find_map(|(variant, storage)| {
                    (variant.dir_name() == entry.variant_id).then(|| storage.clone())
                });
            entry.effective_context_tokens = self
                .effective_contexts
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .iter()
                .find_map(|(variant, tokens)| {
                    (variant.dir_name() == entry.variant_id).then_some(*tokens)
                });
            entry.asr_decode_width = self
                .asr_decode_widths
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .iter()
                .find_map(|(variant, rows)| {
                    (variant.dir_name() == entry.variant_id).then_some(*rows)
                });
        }
        diagnostics.sort_by(|left, right| {
            left.variant_id
                .cmp(&right.variant_id)
                .then_with(|| left.handle_kind.cmp(right.handle_kind))
        });
        diagnostics
    }

    /// Loads an ASR or forced-aligner model. With `reload_gate`, a component
    /// whose lowered precision fails its load-time probe reloads only once
    /// the gate admits it (the model lifecycle's load authorization).
    pub async fn load_asr(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
        reload_gate: Option<PrecisionReloadGate>,
    ) -> Result<Arc<NativeAsrModel>> {
        let registration = resolve_asr_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Unsupported ASR/ForcedAligner model variant: {variant}"
            ))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.asr_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "ASR model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading native ASR/ForcedAligner model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                let granite_speech = self.granite_speech.clone();
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || {
                        let load = || loader(&model_dir, variant, device, &granite_speech);
                        let model = match reload_gate {
                            Some(gate) => with_precision_reload_gate(gate, load),
                            None => load(),
                        }?;
                        Ok::<NativeAsrModel, Error>(model)
                    })
                    .await
                    .map_err(|e| Error::ModelLoadError(e.to_string()))?
                    .map(Arc::new)
                }
            })
            .await?;

        let model = {
            let guard = self.asr_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "ASR model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_audio_chat(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<NativeAudioChatModel>> {
        let registration = resolve_audio_chat_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported audio-chat model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.audio_chat_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "LFM2.5 Audio model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading native audio-chat model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || {
                        let model = loader(&model_dir, variant, device)?;
                        Ok::<NativeAudioChatModel, Error>(model)
                    })
                    .await
                    .map_err(|e| Error::ModelLoadError(e.to_string()))?
                    .map(Arc::new)
                }
            })
            .await?;

        let model = {
            let guard = self.audio_chat_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "LFM2.5 Audio model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_chat(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<ChatModelLease> {
        self.performance.validate()?;
        let registration = resolve_chat_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported chat model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.chat_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Chat model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading native chat model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                let performance = self.performance.clone();
                let prefix_reuse = self.prefix_reuse;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || {
                        let model =
                            loader(&model_dir, variant, device, &performance, prefix_reuse)?;
                        Ok::<NativeChatModel, Error>(model)
                    })
                    .await
                    .map_err(|e| Error::ModelLoadError(e.to_string()))?
                    .map(Arc::new)
                }
            })
            .await?;

        // Acquire the published handle while holding the registry read lock.
        // If an unload removed or superseded this entry while loading, fail
        // rather than returning an untracked model handle.
        let lease = {
            let guard = self.chat_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.acquire())
                .map(|inner| ChatModelLease { inner })
        };
        drop(loading_guard);
        lease.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Chat model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_diarization(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<NativeDiarizationModel>> {
        let registration = resolve_diarization_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported diarization model variant: {variant}"))
        })?;

        let cell = {
            let mut guard = self.diarization_models.write().await;
            guard
                .entry(variant)
                .or_insert_with(|| Arc::new(OnceCell::new()))
                .clone()
        };

        info!(
            "Loading native diarization model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        let model = cell
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || {
                        let model = loader(&model_dir, variant, device)?;
                        Ok::<NativeDiarizationModel, Error>(model)
                    })
                    .await
                    .map_err(|e| Error::ModelLoadError(e.to_string()))?
                    .map(Arc::new)
                }
            })
            .await?;

        Ok(model.clone())
    }

    pub async fn load_voxtral(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<VoxtralModelLease> {
        let registration = resolve_voxtral_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Voxtral model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.voxtral_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Voxtral model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading native Voxtral model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                let prefix_reuse = self.prefix_reuse;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || {
                        loader(&model_dir, variant, device, prefix_reuse)
                    })
                    .await
                    .map_err(|e| Error::ModelLoadError(e.to_string()))?
                    .map(Arc::new)
                }
            })
            .await?;
        let lease = {
            let guard = self.voxtral_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.acquire())
                .map(|inner| VoxtralModelLease { inner })
        };
        drop(loading_guard);
        lease.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Voxtral model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_qwen_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
        kv_page_size: usize,
        kv_cache_dtype: &str,
    ) -> Result<Arc<Qwen3TtsModel>> {
        let registration = resolve_qwen_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Qwen TTS model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.qwen_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Qwen TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Qwen TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                let kv_cache_dtype = kv_cache_dtype.to_string();
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || {
                        loader(
                            &model_dir,
                            variant,
                            device,
                            kv_page_size.max(1),
                            &kv_cache_dtype,
                        )
                    })
                    .await
                    .map_err(|e| Error::ModelLoadError(e.to_string()))?
                    .map(Arc::new)
                }
            })
            .await?;

        let model = {
            let guard = self.qwen_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Qwen TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_voxtral_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<VoxtralTtsModel>> {
        let registration = resolve_voxtral_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Voxtral TTS model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.voxtral_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Voxtral TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Voxtral TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.voxtral_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Voxtral TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_chatterbox_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<ChatterboxTtsModel>> {
        let registration =
            resolve_chatterbox_tts_loader_registration(variant).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Unsupported Chatterbox TTS model variant: {variant}"
                ))
            })?;

        let (entry, loading_guard) = {
            let mut guard = self.chatterbox_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Chatterbox TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Chatterbox TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?
                        .submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.chatterbox_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Chatterbox TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_maya1_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<Maya1TtsModel>> {
        let registration = resolve_maya1_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Maya1 TTS model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.maya1_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Maya1 TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Maya1 TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?
                        .submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.maya1_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Maya1 TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_ming_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<MingTtsModel>> {
        let registration = resolve_ming_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Ming TTS model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.ming_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Ming TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Ming TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?
                        .submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.ming_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Ming TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_maya2_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<Maya2TtsModel>> {
        let registration = resolve_maya2_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Maya2 TTS model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.maya2_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Maya2 TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Maya2 TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?
                        .submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.maya2_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Maya2 TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_vibevoice_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<VibeVoiceTtsModel>> {
        let registration = resolve_vibevoice_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Unsupported VibeVoice TTS model variant: {variant}"
            ))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.vibevoice_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "VibeVoice TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading VibeVoice TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.vibevoice_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "VibeVoice TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_fish_s2_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<FishS2TtsModel>> {
        let registration = resolve_fish_s2_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Fish S2 TTS model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.fish_s2_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Fish S2 TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Fish S2 TTS model metadata {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.fish_s2_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Fish S2 TTS model {variant} load was superseded before publication"
            ))
        })
    }
    pub async fn load_audio8_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<Audio8TtsModel>> {
        let registration = resolve_audio8_tts_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Audio8 TTS model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.audio8_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Audio8 TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Audio8 TTS model metadata {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.audio8_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Audio8 TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_fish_drama3_tts(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<FishDrama3Model>> {
        let registration =
            resolve_fish_drama3_tts_loader_registration(variant).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Unsupported Fish Audio Drama 3 TTS model variant: {variant}"
                ))
            })?;
        info!(
            "Loading Fish Audio Drama 3 TTS model {variant} ({}) from {model_dir:?}",
            registration.name
        );
        self.load_fish_drama3_tts_with(variant, model_dir, registration.loader)
            .await
    }

    /// [`Self::load_fish_drama3_tts`] through `loader` (tests load a
    /// synthetic checkpoint with it).
    pub(crate) async fn load_fish_drama3_tts_with(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
        loader: FishDrama3TtsLoaderFn,
    ) -> Result<Arc<FishDrama3Model>> {
        let (entry, loading_guard) = {
            let mut guard = self.fish_drama3_tts_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Fish Audio Drama 3 TTS model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                move || async move {
                    DeviceThread::for_device(&device.device)?
                        .submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.fish_drama3_tts_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Fish Audio Drama 3 TTS model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn load_kokoro(
        &self,
        variant: ModelVariant,
        model_dir: &Path,
    ) -> Result<Arc<KokoroTtsModel>> {
        let registration = resolve_kokoro_loader_registration(variant).ok_or_else(|| {
            Error::InvalidInput(format!("Unsupported Kokoro model variant: {variant}"))
        })?;

        let (entry, loading_guard) = {
            let mut guard = self.kokoro_models.write().await;
            let entry = guard
                .entry(variant)
                .or_insert_with(|| Arc::new(TrackedModelEntry::default()))
                .clone();
            let loading_guard = entry.uses.acquire().ok_or_else(|| {
                Error::ModelLoadError(format!(
                    "Kokoro model {variant} exceeded its active-use accounting capacity"
                ))
            })?;
            (entry, loading_guard)
        };

        info!(
            "Loading Kokoro model {variant} ({}) from {model_dir:?}",
            registration.name
        );

        entry
            .model
            .get_or_try_init({
                let model_dir = model_dir.to_path_buf();
                let device = self.device.clone();
                let loader = registration.loader;
                move || async move {
                    DeviceThread::for_device(&device.device)?.submit(move || loader(&model_dir, variant, device))
                        .await
                        .map_err(|e| Error::ModelLoadError(e.to_string()))?
                        .map(Arc::new)
                }
            })
            .await?;
        let model = {
            let guard = self.kokoro_models.read().await;
            guard
                .get(&variant)
                .filter(|current| Arc::ptr_eq(current, &entry))
                .and_then(|current| current.model.get().cloned())
        };
        drop(loading_guard);
        model.ok_or_else(|| {
            Error::ModelLoadError(format!(
                "Kokoro model {variant} load was superseded before publication"
            ))
        })
    }

    pub async fn get_asr(&self, variant: ModelVariant) -> Option<Arc<NativeAsrModel>> {
        let guard = self.asr_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_asr(&self, variant: ModelVariant) -> Option<Arc<NativeAsrModel>> {
        let guard = self.asr_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_asr_lease(&self, variant: ModelVariant) -> Option<AsrModelLease> {
        let guard = self.asr_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| AsrModelLease { inner })
    }

    pub fn try_get_asr_lease(&self, variant: ModelVariant) -> Option<AsrModelLease> {
        let guard = self.asr_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| AsrModelLease { inner })
    }

    /// Internal lifecycle view of a fully instantiated ASR handle that has not
    /// crossed the external Ready publication barrier yet.
    pub(crate) async fn get_loading_asr(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<NativeAsrModel>> {
        let guard = self.asr_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    /// Publish an instantiated ASR handle only after adapter sealing, backend
    /// synchronization, and physical state planning have all committed.
    pub(crate) async fn publish_asr_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.asr_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing ASR model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_diarization(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<NativeDiarizationModel>> {
        let guard = self.diarization_models.read().await;
        guard.get(&variant).and_then(|cell| cell.get().cloned())
    }

    pub fn try_get_diarization(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<NativeDiarizationModel>> {
        let guard = self.diarization_models.try_read().ok()?;
        guard.get(&variant).and_then(|cell| cell.get().cloned())
    }

    pub async fn get_chat(&self, variant: ModelVariant) -> Option<ChatModelLease> {
        let guard = self.chat_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire())
            .map(|inner| ChatModelLease { inner })
    }

    /// Resolve a loaded chat model from a dedicated blocking worker.
    ///
    /// Callers must not invoke this on an async runtime thread. Runtime prompt
    /// preparation uses it from `spawn_blocking` so transient registry lock
    /// contention cannot be misreported as a missing model.
    pub(crate) fn blocking_get_chat(&self, variant: ModelVariant) -> Option<ChatModelLease> {
        let guard = self.chat_models.blocking_read();
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire())
            .map(|inner| ChatModelLease { inner })
    }

    pub async fn get_audio_chat(&self, variant: ModelVariant) -> Option<Arc<NativeAudioChatModel>> {
        let guard = self.audio_chat_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub async fn get_lfm25_audio_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<Lfm25AudioModelLease> {
        let guard = self.audio_chat_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Lfm25AudioModelLease { inner })
    }

    /// Internal lifecycle view of an instantiated LFM2.5 Audio model before
    /// its adapter, physical-state, and bundle publications have committed.
    /// Retained inference must use `get_lfm25_audio_lease` instead.
    pub(crate) async fn get_loading_lfm25_audio_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<Lfm25AudioModelLease> {
        let guard = self.audio_chat_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire())
            .map(|inner| Lfm25AudioModelLease { inner })
    }

    /// Publish retained LFM2.5 Audio or LFM3-Audio discovery only after
    /// lifecycle sealing and authoritative slot publication have both
    /// committed.
    pub(crate) async fn publish_lfm25_audio_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.audio_chat_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing audio model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub fn try_get_chat(&self, variant: ModelVariant) -> Option<ChatModelLease> {
        let guard = self.chat_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire())
            .map(|inner| ChatModelLease { inner })
    }

    pub fn try_get_audio_chat(&self, variant: ModelVariant) -> Option<Arc<NativeAudioChatModel>> {
        let guard = self.audio_chat_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub fn try_get_lfm25_audio_lease(&self, variant: ModelVariant) -> Option<Lfm25AudioModelLease> {
        let guard = self.audio_chat_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Lfm25AudioModelLease { inner })
    }

    pub async fn get_voxtral_lease(&self, variant: ModelVariant) -> Option<VoxtralModelLease> {
        let guard = self.voxtral_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| VoxtralModelLease { inner })
    }

    pub fn try_get_voxtral_lease(&self, variant: ModelVariant) -> Option<VoxtralModelLease> {
        let guard = self.voxtral_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| VoxtralModelLease { inner })
    }

    /// Internal lifecycle view before the external Ready publication barrier.
    pub(crate) async fn get_loading_voxtral(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<VoxtralRealtimeModel>> {
        let guard = self.voxtral_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_voxtral_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.voxtral_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Voxtral model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_voxtral_tts(&self, variant: ModelVariant) -> Option<Arc<VoxtralTtsModel>> {
        let guard = self.voxtral_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_voxtral_tts(&self, variant: ModelVariant) -> Option<Arc<VoxtralTtsModel>> {
        let guard = self.voxtral_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_voxtral_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<VoxtralTtsModelLease> {
        let guard = self.voxtral_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| VoxtralTtsModelLease { inner })
    }

    pub fn try_get_voxtral_tts_lease(&self, variant: ModelVariant) -> Option<VoxtralTtsModelLease> {
        let guard = self.voxtral_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| VoxtralTtsModelLease { inner })
    }

    pub(crate) async fn get_loading_voxtral_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<VoxtralTtsModel>> {
        let guard = self.voxtral_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_voxtral_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.voxtral_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Voxtral TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_chatterbox_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<ChatterboxTtsModel>> {
        let guard = self.chatterbox_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_chatterbox_tts(&self, variant: ModelVariant) -> Option<Arc<ChatterboxTtsModel>> {
        let guard = self.chatterbox_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_chatterbox_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<ChatterboxTtsModelLease> {
        let guard = self.chatterbox_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| ChatterboxTtsModelLease { inner })
    }

    pub fn try_get_chatterbox_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<ChatterboxTtsModelLease> {
        let guard = self.chatterbox_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| ChatterboxTtsModelLease { inner })
    }

    pub(crate) async fn get_loading_chatterbox_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<ChatterboxTtsModel>> {
        let guard = self.chatterbox_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_chatterbox_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.chatterbox_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Chatterbox TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_maya1_tts(&self, variant: ModelVariant) -> Option<Arc<Maya1TtsModel>> {
        let guard = self.maya1_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_ming_tts(&self, variant: ModelVariant) -> Option<Arc<MingTtsModel>> {
        let guard = self.ming_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_maya1_tts(&self, variant: ModelVariant) -> Option<Arc<Maya1TtsModel>> {
        let guard = self.maya1_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_ming_tts(&self, variant: ModelVariant) -> Option<Arc<MingTtsModel>> {
        let guard = self.ming_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_maya1_tts_lease(&self, variant: ModelVariant) -> Option<Maya1TtsModelLease> {
        let guard = self.maya1_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Maya1TtsModelLease { inner })
    }

    pub async fn get_ming_tts_lease(&self, variant: ModelVariant) -> Option<MingTtsModelLease> {
        let guard = self.ming_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| MingTtsModelLease { inner })
    }

    pub fn try_get_maya1_tts_lease(&self, variant: ModelVariant) -> Option<Maya1TtsModelLease> {
        let guard = self.maya1_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Maya1TtsModelLease { inner })
    }

    pub fn try_get_ming_tts_lease(&self, variant: ModelVariant) -> Option<MingTtsModelLease> {
        let guard = self.ming_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| MingTtsModelLease { inner })
    }

    pub(crate) async fn get_loading_maya1_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<Maya1TtsModel>> {
        let guard = self.maya1_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn get_loading_ming_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<MingTtsModel>> {
        let guard = self.ming_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_maya1_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.maya1_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Maya1 TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub(crate) async fn publish_ming_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.ming_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Ming TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_maya2_tts(&self, variant: ModelVariant) -> Option<Arc<Maya2TtsModel>> {
        let guard = self.maya2_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_maya2_tts(&self, variant: ModelVariant) -> Option<Arc<Maya2TtsModel>> {
        let guard = self.maya2_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_maya2_tts_lease(&self, variant: ModelVariant) -> Option<Maya2TtsModelLease> {
        let guard = self.maya2_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Maya2TtsModelLease { inner })
    }

    pub fn try_get_maya2_tts_lease(&self, variant: ModelVariant) -> Option<Maya2TtsModelLease> {
        let guard = self.maya2_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Maya2TtsModelLease { inner })
    }

    pub(crate) async fn get_loading_maya2_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<Maya2TtsModel>> {
        let guard = self.maya2_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_maya2_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.maya2_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Maya2 TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_vibevoice_tts(&self, variant: ModelVariant) -> Option<Arc<VibeVoiceTtsModel>> {
        let guard = self.vibevoice_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_vibevoice_tts(&self, variant: ModelVariant) -> Option<Arc<VibeVoiceTtsModel>> {
        let guard = self.vibevoice_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_vibevoice_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<VibeVoiceTtsModelLease> {
        let guard = self.vibevoice_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| VibeVoiceTtsModelLease { inner })
    }

    pub fn try_get_vibevoice_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<VibeVoiceTtsModelLease> {
        let guard = self.vibevoice_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| VibeVoiceTtsModelLease { inner })
    }

    pub(crate) async fn get_loading_vibevoice_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<VibeVoiceTtsModel>> {
        let guard = self.vibevoice_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_vibevoice_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.vibevoice_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing VibeVoice TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_fish_s2_tts(&self, variant: ModelVariant) -> Option<Arc<FishS2TtsModel>> {
        let guard = self.fish_s2_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }
    pub async fn get_audio8_tts(&self, variant: ModelVariant) -> Option<Arc<Audio8TtsModel>> {
        let guard = self.audio8_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_fish_s2_tts(&self, variant: ModelVariant) -> Option<Arc<FishS2TtsModel>> {
        let guard = self.fish_s2_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }
    pub fn try_get_audio8_tts(&self, variant: ModelVariant) -> Option<Arc<Audio8TtsModel>> {
        let guard = self.audio8_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_fish_s2_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<FishS2TtsModelLease> {
        let guard = self.fish_s2_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| FishS2TtsModelLease { inner })
    }
    pub async fn get_audio8_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<Audio8TtsModelLease> {
        let guard = self.audio8_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Audio8TtsModelLease { inner })
    }

    pub fn try_get_fish_s2_tts_lease(&self, variant: ModelVariant) -> Option<FishS2TtsModelLease> {
        let guard = self.fish_s2_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| FishS2TtsModelLease { inner })
    }
    pub fn try_get_audio8_tts_lease(&self, variant: ModelVariant) -> Option<Audio8TtsModelLease> {
        let guard = self.audio8_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| Audio8TtsModelLease { inner })
    }

    pub(crate) async fn get_loading_fish_s2_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<FishS2TtsModel>> {
        let guard = self.fish_s2_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }
    pub(crate) async fn get_loading_audio8_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<Audio8TtsModel>> {
        let guard = self.audio8_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_fish_s2_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.fish_s2_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Fish S2 TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }
    pub(crate) async fn publish_audio8_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.audio8_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Audio8 TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub(crate) async fn publish_fish_drama3_tts_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.fish_drama3_tts_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Fish Audio Drama 3 TTS model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    pub async fn get_fish_drama3_tts(&self, variant: ModelVariant) -> Option<Arc<FishDrama3Model>> {
        let guard = self.fish_drama3_tts_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_fish_drama3_tts(&self, variant: ModelVariant) -> Option<Arc<FishDrama3Model>> {
        let guard = self.fish_drama3_tts_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_fish_drama3_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<FishDrama3TtsModelLease> {
        let guard = self.fish_drama3_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| FishDrama3TtsModelLease { inner })
    }

    pub fn try_get_fish_drama3_tts_lease(
        &self,
        variant: ModelVariant,
    ) -> Option<FishDrama3TtsModelLease> {
        let guard = self.fish_drama3_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| FishDrama3TtsModelLease { inner })
    }

    /// The model a load is still instantiating, before it is published.
    pub(crate) async fn get_loading_fish_drama3_tts(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<FishDrama3Model>> {
        let guard = self.fish_drama3_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub async fn get_qwen_tts(&self, variant: ModelVariant) -> Option<Arc<Qwen3TtsModel>> {
        let guard = self.qwen_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub fn try_get_qwen_tts(&self, variant: ModelVariant) -> Option<Arc<Qwen3TtsModel>> {
        let guard = self.qwen_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub async fn get_qwen_tts_lease(&self, variant: ModelVariant) -> Option<QwenTtsModelLease> {
        let guard = self.qwen_tts_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire())
            .map(|inner| QwenTtsModelLease { inner })
    }

    pub fn try_get_qwen_tts_lease(&self, variant: ModelVariant) -> Option<QwenTtsModelLease> {
        let guard = self.qwen_tts_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire())
            .map(|inner| QwenTtsModelLease { inner })
    }

    pub async fn get_kokoro(&self, variant: ModelVariant) -> Option<Arc<KokoroTtsModel>> {
        let guard = self.kokoro_models.read().await;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub fn try_get_kokoro(&self, variant: ModelVariant) -> Option<Arc<KokoroTtsModel>> {
        let guard = self.kokoro_models.try_read().ok()?;
        guard.get(&variant).and_then(|entry| entry.ready_model())
    }

    pub async fn get_kokoro_lease(&self, variant: ModelVariant) -> Option<KokoroTtsModelLease> {
        let guard = self.kokoro_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| KokoroTtsModelLease { inner })
    }

    pub fn try_get_kokoro_lease(&self, variant: ModelVariant) -> Option<KokoroTtsModelLease> {
        let guard = self.kokoro_models.try_read().ok()?;
        guard
            .get(&variant)
            .and_then(|entry| entry.acquire_ready())
            .map(|inner| KokoroTtsModelLease { inner })
    }

    pub(crate) async fn get_loading_kokoro(
        &self,
        variant: ModelVariant,
    ) -> Option<Arc<KokoroTtsModel>> {
        let guard = self.kokoro_models.read().await;
        guard
            .get(&variant)
            .and_then(|entry| entry.model.get().cloned())
    }

    pub(crate) async fn publish_kokoro_ready(&self, variant: ModelVariant) -> Result<()> {
        let guard = self.kokoro_models.read().await;
        let entry = guard.get(&variant).ok_or_else(|| {
            Error::ModelLoadError(format!(
                "cannot publish missing Kokoro model {variant} as ready"
            ))
        })?;
        entry.publish_ready()
    }

    /// The thread that loads, runs and frees this registry's models.
    pub(crate) fn device_thread(&self) -> Result<Arc<DeviceThread>> {
        DeviceThread::for_device(&self.device.device)
    }

    /// Free a retired model's weights on the device thread. A lease that
    /// outlives the unload frees them where it is dropped.
    async fn drop_on_device<T: Send + 'static>(&self, retired: T) {
        match self.device_thread() {
            Ok(device) => {
                let _ = device.submit(move || drop(retired)).await;
            }
            Err(_) => drop(retired),
        }
    }

    pub async fn unload_asr(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.asr_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_diarization(&self, variant: ModelVariant) {
        let entry = self.diarization_models.write().await.remove(&variant);
        if let Some(entry) = entry {
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_chat(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.chat_models.write().await;
            guard.remove(&variant)
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_audio_chat(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.audio_chat_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_voxtral(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.voxtral_models.write().await;
            guard.remove(&variant)
        };
        if let Some(entry) = entry {
            entry.reset_ready();
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_voxtral_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.voxtral_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_chatterbox_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.chatterbox_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_maya1_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.maya1_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_ming_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.ming_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_maya2_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.maya2_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_vibevoice_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.vibevoice_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_fish_s2_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.fish_s2_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }
    pub async fn unload_audio8_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.audio8_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_fish_drama3_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.fish_drama3_tts_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_qwen_tts(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.qwen_tts_models.write().await;
            guard.remove(&variant)
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }

    pub async fn unload_kokoro(&self, variant: ModelVariant) {
        let entry = {
            let mut guard = self.kokoro_models.write().await;
            let entry = guard.remove(&variant);
            if let Some(entry) = &entry {
                entry.reset_ready();
            }
            entry
        };
        if let Some(entry) = entry {
            entry.uses.wait_until_idle().await;
            self.drop_on_device(entry).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    fn env_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    #[test]
    fn loaded_model_diagnostics_entry_reports_backend_family_and_dtype_policy() {
        let diagnostics = loaded_model_diagnostics_entry(
            &DeviceProfile::cpu(),
            ModelVariant::Qwen314BGguf,
            "native_chat",
            "qwen3_chat",
            LoadedModelActualRuntime::default(),
            Some(true),
            None,
            None,
        );

        assert_eq!(diagnostics.variant_id, "Qwen3-14B-GGUF");
        assert_eq!(diagnostics.family, "qwen3_chat");
        assert_eq!(diagnostics.task, "chat");
        assert_eq!(diagnostics.handle_kind, "native_chat");
        assert_eq!(diagnostics.loaded_model_kind, "qwen3_chat");
        assert_eq!(diagnostics.backend_kind, "cpu");
        assert_eq!(diagnostics.device_kind, "Cpu");
        assert_eq!(diagnostics.actual_device_kind, None);
        assert_eq!(diagnostics.actual_compute_dtype, None);
        assert_eq!(diagnostics.default_compute_dtype, "f32");
        assert_eq!(diagnostics.supports_incremental_decode, Some(true));
        assert!(diagnostics.default_dtype_reason.contains("CPU"));
    }

    #[test]
    fn tts_diagnostics_carry_each_familys_fast_path_counters() {
        let counters = |variant: ModelVariant, own: Option<Value>| {
            let merged = with_tts_fast_path_counters(variant, own).expect("diagnostics");
            let mut keys = merged
                .as_object()
                .expect("object")
                .keys()
                .cloned()
                .collect::<Vec<_>>();
            keys.sort();
            keys
        };
        assert_eq!(
            counters(
                ModelVariant::Voxtral4BTts2603,
                Some(serde_json::json!({ "precision": null }))
            ),
            [
                "acoustic_step_uploads_total",
                "lm_rope_uploads_total",
                "precision"
            ]
        );
        assert_eq!(
            counters(ModelVariant::Kokoro82M, None),
            ["checkpoint_parses_total", "fused_lstm_steps_total"]
        );
        assert_eq!(
            counters(ModelVariant::FishAudioS2Pro, Some(serde_json::json!({}))),
            ["resident_fast_frames_total"]
        );
        assert_eq!(
            counters(ModelVariant::Audio8TtsRealisticAir, Some(serde_json::json!({}))),
            ["resident_fast_frames_total"]
        );
        assert_eq!(
            counters(ModelVariant::FishAudioDrama3, Some(serde_json::json!({}))),
            [
                "chunked_deltanet_spans_total",
                "grouped_moe_spans_total",
                "recurrent_deltanet_spans_total",
                "resident_frames_total",
                "resident_host_fallbacks_total",
                "resident_readbacks_total",
                "step_main_draw_ms_total",
                "step_row_gemv_calls_total",
                "step_row_loop_calls_total",
                "step_tower_ms_total",
                "step_trunk_ms_total",
                "step_uploads_total"
            ]
        );
        assert_eq!(
            counters(ModelVariant::Qwen3Tts12Hz06BBase, None),
            ["codec_stream_frames_total"]
        );
        assert_eq!(
            with_tts_fast_path_counters(ModelVariant::VibeVoice15BTts, None),
            None
        );
    }

    #[test]
    fn weight_residency_is_published_per_model_and_cleared_on_unload() {
        let registry = ModelRegistry::new(PathBuf::new(), DeviceProfile::cpu());
        let variant = ModelVariant::Qwen3Tts12Hz06BCustomVoice;
        let residency = WeightResidency {
            priced_bytes: 5_950_000_000,
            observed_bytes: 4_080_000_000,
        };
        registry.publish_weight_residency(variant, residency);
        assert_eq!(
            registry
                .weight_residency
                .read()
                .unwrap()
                .get(&variant)
                .copied(),
            Some(residency)
        );
        assert_eq!(
            serde_json::to_value(residency).unwrap(),
            serde_json::json!({"priced_bytes": 5_950_000_000u64, "observed_bytes": 4_080_000_000u64})
        );
        registry.clear_weight_residency(variant);
        assert!(registry.weight_residency.read().unwrap().is_empty());
    }

    #[test]
    fn effective_context_only_narrows_within_a_loaded_generation() {
        let registry = ModelRegistry::new(PathBuf::new(), DeviceProfile::cpu());
        let variant = ModelVariant::Lfm25Audio15BGguf;

        registry
            .publish_effective_context(variant, 128_000)
            .unwrap();
        registry.publish_effective_context(variant, 65_536).unwrap();
        registry.publish_effective_context(variant, 96_000).unwrap();

        assert_eq!(registry.effective_context(variant), Some(65_536));
    }

    #[test]
    fn loaded_model_diagnostics_keeps_observed_runtime_separate_from_policy() {
        let diagnostics = loaded_model_diagnostics_entry(
            &DeviceProfile::cpu(),
            ModelVariant::Qwen314BGguf,
            "native_chat",
            "qwen3_chat",
            LoadedModelActualRuntime::from_values(Some("CUDA"), Some("BF16")),
            Some(true),
            None,
            None,
        );

        assert_eq!(diagnostics.actual_device_kind.as_deref(), Some("cuda"));
        assert_eq!(diagnostics.actual_compute_dtype.as_deref(), Some("bf16"));
        assert_eq!(diagnostics.default_compute_dtype, "f32");
    }

    #[tokio::test]
    async fn loaded_model_diagnostics_empty_until_handles_are_initialized() {
        let registry = ModelRegistry::new(PathBuf::from("/tmp/models"), DeviceProfile::cpu());

        assert!(registry.loaded_model_diagnostics().await.is_empty());
    }

    #[tokio::test]
    async fn model_use_state_fences_unload_until_last_shared_lease_drops() {
        let state = Arc::new(ModelUseState::default());
        let lease = state.acquire().expect("first model-use lease");
        let lease_clone = lease.clone();
        let waiter_state = state.clone();
        let waiter = tokio::spawn(async move {
            waiter_state.wait_until_idle().await;
        });

        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());
        drop(lease);
        tokio::task::yield_now().await;
        assert!(
            !waiter.is_finished(),
            "shared lease clone must retain usage"
        );
        drop(lease_clone);

        tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
            .await
            .expect("unload fence should observe the final lease drop")
            .expect("unload fence task should complete");
        assert_eq!(state.active.load(Ordering::Acquire), 0);
    }

    #[test]
    fn asr_registry_publication_barrier_gates_direct_handles_and_leases() {
        let entry = TrackedModelEntry::<&'static str>::default();
        entry
            .model
            .set(Arc::new("loaded-asr"))
            .expect("seed loading ASR handle");

        assert!(entry.ready_model().is_none());
        assert!(entry.acquire_ready().is_none());

        entry.publish_ready().expect("publish ASR ready");
        assert_eq!(entry.ready_model().as_deref().copied(), Some("loaded-asr"));
        assert_eq!(
            entry.acquire_ready().as_deref().copied(),
            Some("loaded-asr")
        );

        entry.reset_ready();
        assert!(entry.ready_model().is_none());
        assert!(entry.acquire_ready().is_none());
    }

    #[test]
    fn lfm25_loading_lease_is_tracked_but_retained_discovery_is_ready_gated() {
        let entry = TrackedModelEntry::<&'static str>::default();
        entry
            .model
            .set(Arc::new("loading-lfm25-audio"))
            .expect("seed loading LFM2.5 Audio handle");

        let loading = entry.acquire().expect("lifecycle loading lease");
        assert_eq!(*loading, "loading-lfm25-audio");
        assert!(entry.acquire_ready().is_none());

        entry
            .publish_ready()
            .expect("publish retained LFM2.5 Audio discovery");
        let retained = entry.acquire_ready().expect("ready retained lease");
        assert_eq!(*retained, "loading-lfm25-audio");

        entry.reset_ready();
        assert!(entry.acquire_ready().is_none());
        assert_eq!(*loading, "loading-lfm25-audio");
        assert_eq!(*retained, "loading-lfm25-audio");
    }

    #[tokio::test]
    async fn failed_asr_initialization_never_crosses_publication_barrier() {
        let entry = TrackedModelEntry::<&'static str>::default();
        let error = entry
            .model
            .get_or_try_init(|| async {
                Err::<Arc<&'static str>, Error>(Error::ModelLoadError(
                    "injected ASR load failure".into(),
                ))
            })
            .await
            .expect_err("injected ASR load must fail");

        assert!(error.to_string().contains("injected ASR load failure"));
        assert!(entry.ready_model().is_none());
        assert!(entry.acquire_ready().is_none());
        assert!(entry.publish_ready().is_err());
    }

    async fn assert_session_lease_survives_concurrent_reload(old: &'static str, new: &'static str) {
        let models = Arc::new(RwLock::new(HashMap::<
            &'static str,
            Arc<TrackedModelEntry<&'static str>>,
        >::new()));
        let old_entry = Arc::new(TrackedModelEntry::default());
        old_entry.model.set(Arc::new(old)).expect("seed old model");
        models.write().await.insert("model", old_entry.clone());
        let session_lease = old_entry.acquire().expect("acquire old session lease");

        let (removed_tx, removed_rx) = tokio::sync::oneshot::channel();
        let unload_models = models.clone();
        let unload = tokio::spawn(async move {
            let removed = unload_models
                .write()
                .await
                .remove("model")
                .expect("old entry remains discoverable until unload");
            removed_tx.send(()).expect("signal registry removal");
            removed.uses.wait_until_idle().await;
        });
        removed_rx.await.expect("observe registry removal");

        let replacement = Arc::new(TrackedModelEntry::default());
        replacement
            .model
            .set(Arc::new(new))
            .expect("seed replacement model");
        models.write().await.insert("model", replacement.clone());
        let replacement_lease = replacement.acquire().expect("acquire replacement lease");

        assert_eq!(*session_lease, old);
        assert_eq!(*replacement_lease, new);
        assert!(
            !unload.is_finished(),
            "old unload must wait for its session"
        );
        drop(session_lease);
        tokio::time::timeout(std::time::Duration::from_secs(1), unload)
            .await
            .expect("old unload should finish after its exact session drops")
            .expect("unload task should complete");
    }

    #[tokio::test]
    async fn retained_model_sessions_keep_exact_identity_across_unload_reload() {
        assert_session_lease_survives_concurrent_reload("old-asr", "new-asr").await;
        assert_session_lease_survives_concurrent_reload("old-qwen-tts", "new-qwen-tts").await;
        assert_session_lease_survives_concurrent_reload("old-lfm25-audio", "new-lfm25-audio").await;
    }

    #[test]
    fn resolves_vibevoice_asr_loader_registration() {
        let registration = resolve_asr_loader_registration(ModelVariant::VibeVoiceAsr)
            .expect("VibeVoice-ASR loader should be registered");

        assert_eq!(registration.name, "vibevoice_asr");
        assert_eq!(registration.family, ModelFamily::VibeVoiceAsr);
    }

    #[test]
    fn resolves_nemotron_asr_loader_registration() {
        let registration = resolve_asr_loader_registration(ModelVariant::Nemotron35AsrStreaming06B)
            .expect("Nemotron ASR loader should be registered");

        assert_eq!(registration.name, "nemotron_asr");
        assert_eq!(registration.family, ModelFamily::NemotronAsr);
    }

    #[test]
    fn resolves_granite_speech_asr_loader_registration() {
        for variant in [
            ModelVariant::GraniteSpeech412B,
            ModelVariant::GraniteSpeech412BPlus,
        ] {
            let registration = resolve_asr_loader_registration(variant)
                .expect("Granite Speech ASR loader should be registered");

            assert_eq!(registration.name, "granite_speech_asr");
            assert_eq!(registration.family, ModelFamily::GraniteSpeechAsr);
        }
    }

    #[test]
    fn vibevoice_tts_is_not_registered_as_asr() {
        assert!(resolve_asr_loader_registration(ModelVariant::VibeVoice15BTts).is_none());
    }

    #[test]
    fn resolves_vibevoice_tts_loader_registration() {
        let registration = resolve_vibevoice_tts_loader_registration(ModelVariant::VibeVoice15BTts)
            .expect("VibeVoice TTS loader should be registered");

        assert_eq!(registration.name, "vibevoice_tts");
        assert_eq!(registration.family, ModelFamily::VibeVoiceTts);
    }

    #[test]
    fn resolves_fish_s2_tts_loader_registration() {
        let registration = resolve_fish_s2_tts_loader_registration(ModelVariant::FishAudioS2Pro)
            .expect("Fish S2 TTS loader should be registered");

        assert_eq!(registration.name, "fish_s2_tts");
        assert_eq!(registration.family, ModelFamily::FishS2Tts);
    }
    #[test]
    fn resolves_audio8_tts_loader_registration() {
        let registration = resolve_audio8_tts_loader_registration(ModelVariant::Audio8TtsRealisticAir)
            .expect("Audio8 TTS loader should be registered");

        assert_eq!(registration.name, "audio8_tts");
        assert_eq!(registration.family, ModelFamily::Audio8Tts);
    }

    #[test]
    fn resolves_fish_drama3_tts_loader_registration() {
        let registration =
            resolve_fish_drama3_tts_loader_registration(ModelVariant::FishAudioDrama3)
                .expect("Fish Audio Drama 3 TTS loader should be registered");

        assert_eq!(registration.name, "fish_drama3_tts");
        assert_eq!(registration.family, ModelFamily::FishDrama3Tts);
        assert!(
            resolve_fish_drama3_tts_loader_registration(ModelVariant::FishAudioS2Pro).is_none()
        );
        assert!(resolve_fish_s2_tts_loader_registration(ModelVariant::FishAudioDrama3).is_none());
    }

    /// The synthetic checkpoint loads into the registry on the CPU and reads
    /// back as the same instance; it stays unpublished (no adapter yet) and
    /// unloads.
    #[tokio::test]
    async fn fish_drama3_loads_a_synthetic_checkpoint_into_the_registry_on_cpu() {
        let synthetic =
            crate::models::architectures::fish_drama3::model::tests::write_synthetic_model(5);
        let registry = ModelRegistry::new(PathBuf::new(), DeviceProfile::cpu());
        let variant = ModelVariant::FishAudioDrama3;
        assert!(registry
            .get_loading_fish_drama3_tts(variant)
            .await
            .is_none());

        let loaded = registry
            .load_fish_drama3_tts_with(
                variant,
                synthetic.path(),
                load_synthetic_fish_drama3_tts_model,
            )
            .await
            .expect("synthetic Drama 3 load");
        let read_back = registry
            .get_loading_fish_drama3_tts(variant)
            .await
            .expect("the loading instance");
        assert!(Arc::ptr_eq(&loaded, &read_back));
        assert_eq!(read_back.config().trunk.full_attention_layers(), vec![3, 7]);
        assert!(read_back.device().is_cpu());
        assert_eq!(
            read_back.state_geometry().tower.layers,
            (8..21).collect::<Vec<u32>>()
        );
        // A second load reuses the instance.
        let again = registry
            .load_fish_drama3_tts_with(
                variant,
                synthetic.path(),
                load_synthetic_fish_drama3_tts_model,
            )
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&loaded, &again));
        // Never ready before its engine route publishes it.
        assert!(registry.get_fish_drama3_tts(variant).await.is_none());
        assert!(registry.try_get_fish_drama3_tts(variant).is_none());
        assert!(registry.get_fish_drama3_tts_lease(variant).await.is_none());
        let diagnostics = registry.loaded_model_diagnostics().await;
        assert!(diagnostics.iter().any(|entry| serde_json::to_value(entry)
            .unwrap()
            .to_string()
            .contains("fish_drama3_tts")));

        drop((loaded, read_back, again));
        registry.unload_fish_drama3_tts(variant).await;
        assert!(registry
            .get_loading_fish_drama3_tts(variant)
            .await
            .is_none());
    }

    /// The published loader checks the backend (CUDA needs an SM80 CUDA
    /// device; the CPU and Metal load) and the pinned identity before it
    /// reads a weight.
    #[tokio::test]
    async fn the_published_drama3_loader_checks_the_device_and_the_checkpoint() {
        use crate::backends::DeviceKind;
        use crate::models::architectures::fish_drama3::FishDrama3ConfigPolicy;
        let synthetic =
            crate::models::architectures::fish_drama3::model::tests::write_synthetic_model(6);
        let variant = ModelVariant::FishAudioDrama3;
        let on = |kind| DeviceProfile {
            kind,
            ..DeviceProfile::cpu()
        };
        let prepare = |kind| {
            prepare_fish_drama3_tts_load(
                synthetic.path(),
                variant,
                &on(kind),
                FishDrama3ConfigPolicy::Synthetic,
            )
        };
        // A CUDA profile whose device is not an SM80 CUDA device.
        let error = prepare(DeviceKind::Cuda).unwrap_err().to_string();
        assert!(error.contains("compute capability 8.0"), "{error}");
        prepare(DeviceKind::Metal).expect("Metal has a residency");
        prepare(DeviceKind::Cpu).expect("the CPU has a residency");
        // The synthetic checkpoint is not the pinned revision.
        let registry = ModelRegistry::new(PathBuf::new(), DeviceProfile::cpu());
        let error = registry
            .load_fish_drama3_tts(variant, synthetic.path())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("is not fishaudio/drama-3@78e5ab79"),
            "{error}"
        );
        assert!(registry
            .get_loading_fish_drama3_tts(variant)
            .await
            .is_none());
    }

    #[test]
    fn lfm_audio_asr_chunk_budget_scales_and_caps() {
        let _guard = env_lock().lock().expect("env lock poisoned");
        let previous = std::env::var("IZWI_LFM25_ASR_CHUNK_MAX_NEW_TOKENS").ok();
        std::env::remove_var("IZWI_LFM25_ASR_CHUNK_MAX_NEW_TOKENS");

        assert_eq!(
            lfm25_audio_asr_chunk_max_new_tokens(0.0, None),
            LFM25_AUDIO_ASR_MIN_CHUNK_NEW_TOKENS
        );
        assert_eq!(lfm25_audio_asr_chunk_max_new_tokens(24.0, None), 192);
        assert_eq!(
            lfm25_audio_asr_chunk_max_new_tokens(60.0, None),
            LFM25_AUDIO_ASR_MAX_CHUNK_NEW_TOKENS
        );
        assert_eq!(lfm25_audio_asr_chunk_max_new_tokens(24.0, Some(42)), 42);

        if let Some(previous) = previous {
            std::env::set_var("IZWI_LFM25_ASR_CHUNK_MAX_NEW_TOKENS", previous);
        }
    }

    #[test]
    fn lfm_audio_asr_route_decision_uses_the_authoritative_chunk_planner() {
        let _guard = env_lock().lock().expect("env lock poisoned");
        let cfg = lfm25_audio_asr_long_form_config();
        let sample_rate = 100_u32;
        let one_chunk_samples = (cfg.hard_max_chunk_secs * sample_rate as f32)
            .floor()
            .max(1.0) as usize;
        let multi_chunk_samples = one_chunk_samples
            .checked_mul(2)
            .and_then(|value| value.checked_add(1))
            .expect("test audio length");

        let capabilities =
            crate::engine::AsrRouteCapabilities::for_family(ModelFamily::Lfm25Audio, None)
                .with_chunk_config(cfg.clone());
        let requires_long_form = |audio: &[f32]| {
            crate::engine::asr_route_plan(audio, sample_rate, &capabilities, false)
                .requires_chunk_path()
        };
        let one_chunk = vec![0.0; one_chunk_samples];
        assert_eq!(
            requires_long_form(&one_chunk),
            plan_audio_chunks(&one_chunk, sample_rate, &cfg, None).len() > 1
        );
        let multi_chunk = vec![0.0; multi_chunk_samples];
        assert!(requires_long_form(&multi_chunk));
    }

    #[test]
    fn lfm_audio_asr_single_pass_preserves_legacy_default_cap() {
        let _guard = env_lock().lock().expect("env lock poisoned");
        let previous = std::env::var("IZWI_LFM25_ASR_MAX_NEW_TOKENS").ok();
        std::env::remove_var("IZWI_LFM25_ASR_MAX_NEW_TOKENS");

        assert_eq!(
            lfm25_audio_asr_single_pass_max_new_tokens(None),
            LFM25_AUDIO_ASR_DEFAULT_MAX_NEW_TOKENS
        );
        assert_eq!(lfm25_audio_asr_single_pass_max_new_tokens(Some(64)), 64);

        if let Some(previous) = previous {
            std::env::set_var("IZWI_LFM25_ASR_MAX_NEW_TOKENS", previous);
        }
    }

    #[test]
    fn registry_preserves_a_resolved_policy_without_env_reapplication() {
        let mut cli = crate::ServeRuntimeConfigOverrides::default();
        cli.performance.cuda.mode = Some(crate::OptimizationMode::Off);
        cli.performance.cuda.mtp_adaptive = Some(false);
        cli.performance.loading.workers = Some(0);
        let config =
            crate::ServeRuntimeConfig::from_sources(&Default::default(), &Default::default(), &cli);
        let registry = ModelRegistry::new_with_performance(
            PathBuf::new(),
            DeviceProfile::cpu(),
            config.performance.clone(),
        );
        assert_eq!(registry.performance, config.performance);
        assert!(!registry.performance.cuda.enabled());
        assert!(!registry.performance.cuda.mtp_adaptive);
    }
}
