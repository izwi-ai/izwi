import { MING_TTS_SPEAKERS } from "@/mingTtsSpeakers";

export type ViewMode =
  | "custom-voice"
  | "voice-clone"
  | "voice-design"
  | "transcription"
  | "chat";

export interface ViewConfig {
  id: ViewMode;
  label: string;
  description: string;
  icon: string;
  modelFilter: (variant: string) => boolean;
  emptyStateTitle: string;
  emptyStateDescription: string;
  disabled?: boolean;
}

export function isKokoroVariant(variant: string): boolean {
  const normalized = variant.toLowerCase();
  return normalized === "kokoro-82m" || normalized.includes("kokoro-82m");
}

export function isLfm25AudioVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "lfm2.5-audio-1.5b-gguf" ||
    normalized === "liquidai/lfm2.5-audio-1.5b-gguf" ||
    normalized === "liquidai/lfm2.5-audio-1.5b"
  );
}

/** LFM3-Audio: one model for transcription, text to speech and voice chat. */
export function isLfm3AudioVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "lfm3-audio-2b-gguf" ||
    normalized === "lfm3-audio-2b-q8_0-gguf" ||
    normalized === "liquidai/lfm3-audio-2b-gguf" ||
    normalized === "liquidai/lfm3-audio-2b"
  );
}

export function isVoxtralTtsVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "voxtral-4b-tts-2603" ||
    normalized === "mistralai/voxtral-4b-tts-2603" ||
    normalized === "voxtral 4b tts 2603"
  );
}

export function isVibeVoiceTtsVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "vibevoice-1.5b" ||
    normalized === "microsoft/vibevoice-1.5b" ||
    normalized === "vibevoice 1.5b" ||
    normalized === "vibevoice 1.5b tts"
  );
}

export function isFishS2TtsVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "fishaudio-s2-pro" ||
    normalized === "fishaudio/s2-pro" ||
    normalized === "fish audio s2 pro" ||
    normalized === "s2-pro"
  );
}

/** Fish Audio Drama 3: a seeded or reference voice, and dialogue of several
 * speakers in one request. */
export function isFishDrama3Variant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "fishaudio-drama-3" ||
    normalized === "fishaudio/drama-3" ||
    normalized === "fish-audio-drama-3" ||
    normalized === "fish audio drama 3" ||
    normalized === "drama-3" ||
    normalized === "drama3"
  );
}

/** Audio8 TTS Realistic Air: a voice the seed sets, or one cloned from a
 * reference clip and its transcript. */
export function isAudio8Variant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "audio8-tts-realistic-air" ||
    normalized === "edge0/audio8-tts-realistic-air" ||
    normalized === "audio8 tts realistic air" ||
    normalized === "audio8-realistic-air" ||
    normalized === "audio8"
  );
}

export function isChatterboxVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "chatterbox-500m" ||
    normalized === "chatterbox-multilingual-500m" ||
    normalized === "resembleai/chatterbox" ||
    normalized === "chatterbox"
  );
}

export function isMaya1Variant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "maya1-3b" ||
    normalized === "maya1-3b-gguf" ||
    normalized === "maya-research/maya1" ||
    normalized === "maya1" ||
    normalized === "maya-1"
  );
}

export function isMaya2Variant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "maya2-native-2.5b" ||
    normalized === "maya-research/maya2-native" ||
    normalized === "maya2-native" ||
    normalized === "maya2"
  );
}

export function isMingTtsVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "ming-3.0-tts-0.5b" ||
    normalized === "inclusionai/ming-3.0-tts-0.5b" ||
    normalized === "ming-3.0-tts"
  );
}

function isVoxtralAsrVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "voxtral-mini-4b-realtime-2602" ||
    normalized === "mistralai/voxtral-mini-4b-realtime-2602"
  );
}

function isVibeVoiceAsrVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "vibevoice-asr" ||
    normalized === "microsoft/vibevoice-asr"
  );
}

function isNemotronAsrVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "nemotron-3.5-asr-streaming-0.6b" ||
    normalized === "nvidia/nemotron-3.5-asr-streaming-0.6b" ||
    normalized === "nemotron 3.5 asr streaming 0.6b"
  );
}

/** Nemotron 3.5 Transcribe: offline only, with speaker tags and translation. */
function isNemotronTranscribeVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "nemotron-3.5-transcribe-30b-a4b-fp8" ||
    normalized === "nvidia/nvidia-nemotron-3.5-transcribe-30b-a4b-fp8" ||
    normalized === "nemotron 3.5 transcribe 30b-a4b fp8"
  );
}

/** SOV-Transcribe-1: offline only, CUDA only (the catalog marks it so elsewhere). */
function isSovTranscribeVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "sov-transcribe-1" ||
    normalized === "salesforce-sovereign-intelligence/sov-transcribe-1"
  );
}

function isGraniteSpeechAsrVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "granite-speech-4.1-2b" ||
    normalized === "ibm-granite/granite-speech-4.1-2b" ||
    normalized === "granite-speech-4.1-2b-plus" ||
    normalized === "ibm-granite/granite-speech-4.1-2b-plus"
  );
}

function isGraniteSpeech5AsrVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "granite-speech-5.0-2b" ||
    normalized === "ibm-granite/granite-speech-5.0-2b" ||
    normalized === "granite-speech-5.0-2b-gguf" ||
    normalized === "ibm-granite/granite-speech-5.0-2b-gguf"
  );
}

function isRumbleAsrVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return normalized === "rumble-2-flash" || normalized === "reson8/rumble-2-flash";
}

/** Cohere Transcribe 2.0 and 2.0 Nano, by catalog name or repository id. */
export function isCohereTranscribe2Variant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "cohere-transcribe-2.0" ||
    normalized === "coherelabs/cohere-transcribe-2.0" ||
    normalized === "cohere-transcribe-2.0-nano" ||
    normalized === "coherelabs/cohere-transcribe-2.0-nano"
  );
}

function isQwenAsrVariant(variant: string): boolean {
  const normalized = variant.trim().toLowerCase();
  return (
    normalized === "qwen3-asr-0.6b-gguf" ||
    normalized === "qwen3-asr-1.7b-gguf" ||
    normalized === "qwen3-asr-0.6b" ||
    normalized === "qwen3-asr-1.7b" ||
    normalized === "qwen3_asr_0.6b_q8_0.gguf" ||
    normalized === "qwen3_asr_1.7b_q8_0.gguf"
  );
}

export function getSpeakerProfilesForVariant(variant: string | null): SpeakerProfile[] {
  if (!variant) {
    return QWEN_SPEAKERS;
  }
  if (isLfm25AudioVariant(variant)) {
    return LFM25_AUDIO_SPEAKERS;
  }
  if (isLfm3AudioVariant(variant)) {
    return LFM3_AUDIO_SPEAKERS;
  }
  if (isVoxtralTtsVariant(variant)) {
    return VOXTRAL_TTS_SPEAKERS;
  }
  if (isVibeVoiceTtsVariant(variant)) {
    return [];
  }
  if (isFishS2TtsVariant(variant)) {
    return [];
  }
  // No built-in voices: the seed or a reference voice sets the voice.
  if (isFishDrama3Variant(variant) || isAudio8Variant(variant)) {
    return [];
  }
  if (isChatterboxVariant(variant)) {
    return CHATTERBOX_SPEAKERS;
  }
  if (isMaya1Variant(variant)) {
    return MAYA1_SPEAKERS;
  }
  if (isMaya2Variant(variant)) {
    return MAYA2_SPEAKERS;
  }
  if (isMingTtsVariant(variant)) {
    return MING_TTS_SPEAKERS;
  }
  if (isKokoroVariant(variant)) {
    return KOKORO_SPEAKERS;
  }
  return QWEN_SPEAKERS;
}

export const VIEW_CONFIGS: Record<ViewMode, ViewConfig> = {
  "custom-voice": {
    id: "custom-voice",
    label: "Text to Speech",
    description:
      "Generate speech with built-in voice profiles (Qwen3, Kokoro, Voxtral, Chatterbox, Maya1, Maya 2 Native, Ming 3.0 TTS, LFM3 Audio)",
    icon: "Volume2",
    modelFilter: (variant) =>
      variant.includes("CustomVoice") ||
      isKokoroVariant(variant) ||
      isVoxtralTtsVariant(variant) ||
      isChatterboxVariant(variant) ||
      isMaya1Variant(variant) ||
      isMaya2Variant(variant) ||
      isMingTtsVariant(variant) ||
      isLfm3AudioVariant(variant),
    emptyStateTitle: "No TTS Model Loaded",
    emptyStateDescription:
      "Load a CustomVoice, Kokoro, Voxtral, Chatterbox, Maya1, Maya 2 Native, Ming 3.0 TTS, or LFM3 Audio TTS model to generate speech",
  },
  "voice-clone": {
    id: "voice-clone",
    label: "Voice Cloning",
    description: "Clone any voice with a reference audio sample",
    icon: "Users",
    modelFilter: (variant) =>
      (variant.includes("Base") && !variant.includes("Tokenizer")) ||
      isVibeVoiceTtsVariant(variant) ||
      isFishS2TtsVariant(variant) ||
      isFishDrama3Variant(variant) ||
      isAudio8Variant(variant) ||
      isMaya2Variant(variant) ||
      isMingTtsVariant(variant),
    emptyStateTitle: "No Base Model Loaded",
    emptyStateDescription:
      "Load a Base, VibeVoice, Fish S2, Fish Drama 3, Audio8, Maya 2 Native, or Ming 3.0 TTS model to clone voices from reference audio",
  },
  "voice-design": {
    id: "voice-design",
    label: "Voice Design",
    description: "Create unique voices from text descriptions",
    icon: "Wand2",
    modelFilter: (variant) =>
      variant.includes("VoiceDesign") ||
      isMaya1Variant(variant) ||
      isMingTtsVariant(variant),
    emptyStateTitle: "No Voice Design Model Loaded",
    emptyStateDescription:
      "Load a VoiceDesign, Maya1, or Ming 3.0 TTS model to create voices from descriptions",
  },
  transcription: {
    id: "transcription",
    label: "Transcription",
    description:
      "Speech-to-text with Qwen3-ASR, Rumble, Cohere Transcribe, Granite Speech, Nemotron ASR, Nemotron 3.5 Transcribe, SOV-Transcribe-1, VibeVoice-ASR, Whisper, Parakeet-TDT, Voxtral, LFM2.5 Audio, and LFM3 Audio models",
    icon: "FileText",
    modelFilter: (variant) =>
      isQwenAsrVariant(variant) ||
      isRumbleAsrVariant(variant) ||
      isCohereTranscribe2Variant(variant) ||
      isGraniteSpeechAsrVariant(variant) ||
      isGraniteSpeech5AsrVariant(variant) ||
      isNemotronAsrVariant(variant) ||
      isNemotronTranscribeVariant(variant) ||
      isSovTranscribeVariant(variant) ||
      isVibeVoiceAsrVariant(variant) ||
      variant.includes("Whisper-Large-v3-Turbo") ||
      variant.includes("Parakeet-TDT") ||
      isVoxtralAsrVariant(variant) ||
      isLfm25AudioVariant(variant) ||
      isLfm3AudioVariant(variant),
    emptyStateTitle: "No ASR Model Loaded",
    emptyStateDescription:
      "Download and load a Qwen3-ASR, Rumble, Cohere Transcribe, Granite Speech, Nemotron ASR, Nemotron 3.5 Transcribe, SOV-Transcribe-1, VibeVoice-ASR, Whisper, Parakeet-TDT, Voxtral, LFM2.5 Audio, or LFM3 Audio model for speech transcription",
  },
  chat: {
    id: "chat",
    label: "Chat",
    description:
      "Text and multimodal chat with Qwen3, Qwen3.5, Qwen3.8, Qwen4, Inkling 2, SOV-Omni, LFM2.5, LFM3, and Gemma 3",
    icon: "MessageSquare",
    modelFilter: (variant) =>
      variant === "Qwen3.5-0.8B" ||
      variant === "Qwen3.5-2B" ||
      variant === "Qwen3.5-4B" ||
      variant === "Qwen3.5-9B" ||
      variant === "Qwen3.8-27B-FP8" ||
      variant === "Qwen3.6-35B-A3B-FP8" ||
      variant === "Qwen4-35B-A3B-FP8" ||
      variant === "Inkling-2-Mini" ||
      variant === "SOV-Omni-1-Mini" ||
      variant === "LFM2.5-1.2B-Instruct-GGUF" ||
      variant === "LFM2.5-1.2B-Thinking-GGUF" ||
      variant === "LFM3-1.7B-GGUF" ||
      variant === "LFM3-1.7B-Q8_0-GGUF" ||
      variant === "Gemma-3-4b-it",
    emptyStateTitle: "No Chat Model Loaded",
    emptyStateDescription:
      "Load a Qwen3, Qwen3.5, Qwen3.8, Qwen4, Inkling 2, SOV-Omni, LFM2.5, LFM3, or Gemma chat model (including GGUF variants) to start chatting",
  },
};

export interface SpeakerProfile {
  id: string;
  name: string;
  language: string;
  description: string;
  /** The deliveries the voice exists in, when it has more than one (Ming
   * 3.0 TTS); the first is its default. */
  emotions?: string[];
}

const QWEN_SPEAKERS: SpeakerProfile[] = [
  {
    id: "Vivian",
    name: "Vivian",
    language: "Chinese",
    description: "Warm and expressive female voice",
  },
  {
    id: "Serena",
    name: "Serena",
    language: "English",
    description: "Clear and professional female voice",
  },
  {
    id: "Ryan",
    name: "Ryan",
    language: "English",
    description: "Confident and friendly male voice",
  },
  {
    id: "Aiden",
    name: "Aiden",
    language: "English",
    description: "Young and energetic male voice",
  },
  {
    id: "Dylan",
    name: "Dylan",
    language: "English",
    description: "Deep and authoritative male voice",
  },
  {
    id: "Eric",
    name: "Eric",
    language: "English",
    description: "Calm and measured male voice",
  },
  {
    id: "Sohee",
    name: "Sohee",
    language: "Korean",
    description: "Gentle and melodic female voice",
  },
  {
    id: "Ono_anna",
    name: "Anna",
    language: "Japanese",
    description: "Soft and pleasant female voice",
  },
  {
    id: "Uncle_fu",
    name: "Uncle Fu",
    language: "Chinese",
    description: "Mature and wise male voice",
  },
];

const LFM25_AUDIO_SPEAKERS: SpeakerProfile[] = [
  {
    id: "US Female",
    name: "US Female",
    language: "English",
    description: "US female preset voice",
  },
  {
    id: "US Male",
    name: "US Male",
    language: "English",
    description: "US male preset voice",
  },
  {
    id: "UK Female",
    name: "UK Female",
    language: "English",
    description: "UK female preset voice",
  },
  {
    id: "UK Male",
    name: "UK Male",
    language: "English",
    description: "UK male preset voice",
  },
];

// LFM3-Audio's two built-in voices speak any of its languages; the
// request's `language` picks the locale.
const LFM3_AUDIO_SPEAKERS: SpeakerProfile[] = [
  {
    id: "female",
    name: "Female",
    language: "Multilingual",
    description: "Female built-in voice (LFM3 Audio)",
  },
  {
    id: "male",
    name: "Male",
    language: "Multilingual",
    description: "Male built-in voice (LFM3 Audio)",
  },
];

const CHATTERBOX_SPEAKERS: SpeakerProfile[] = [
  {
    id: "default",
    name: "Default",
    language: "English",
    description: "Chatterbox's bundled voice",
  },
];

// Maya1's built-in voices are named descriptions (the server holds the
// text); a voice description of the user's own replaces them.
const MAYA1_SPEAKERS: SpeakerProfile[] = [
  {
    id: "ava",
    name: "Ava",
    language: "English",
    description: "Warm American woman in her 30s, podcast host",
  },
  {
    id: "leo",
    name: "Leo",
    language: "English",
    description: "Warm American man in his 30s, podcast host",
  },
  {
    id: "nora",
    name: "Nora",
    language: "English",
    description: "Smooth British woman in her 30s, formal explainer",
  },
  {
    id: "james",
    name: "James",
    language: "English",
    description: "Deep, slow British man in his 40s, storyteller",
  },
  {
    id: "priya",
    name: "Priya",
    language: "English",
    description: "Smooth Indian-accented woman in her 30s, support agent",
  },
  {
    id: "arjun",
    name: "Arjun",
    language: "English",
    description: "Energetic Indian-accented man in his 20s, instructor",
  },
  {
    id: "zoe",
    name: "Zoe",
    language: "English",
    description: "Bright, brisk American woman in her 20s, vlogger",
  },
  {
    id: "omar",
    name: "Omar",
    language: "English",
    description: "Deep Middle Eastern-accented man in his 30s, event host",
  },
  {
    id: "robot",
    name: "Robot",
    language: "English",
    description: "Robotic AI voice",
  },
];

// Maya 2 Native's built-in voices: synthetic personas trained in the
// languages listed (any of its 12 languages can be asked of any voice; the
// rest are spoken cross-lingually).
const MAYA2_SPEAKERS: SpeakerProfile[] = [
  {
    id: "Ahana",
    name: "Ahana",
    language: "11 languages",
    description: "Young female voice, bright, youthful",
  },
  {
    id: "Vaidehi",
    name: "Vaidehi",
    language: "11 languages",
    description: "Adult female voice, calm, gentle",
  },
  {
    id: "Malini",
    name: "Malini",
    language: "11 languages",
    description: "Mature female voice, steady narrator",
  },
  {
    id: "Charvi",
    name: "Charvi",
    language: "11 languages",
    description: "Young female voice, energetic, upbeat",
  },
  {
    id: "Jahnavi",
    name: "Jahnavi",
    language: "10 languages",
    description: "Adult female voice, warm, friendly",
  },
  {
    id: "Anirban",
    name: "Anirban",
    language: "11 languages",
    description: "Adult male voice, steady narrator",
  },
  {
    id: "Nakul",
    name: "Nakul",
    language: "11 languages",
    description: "Young male voice, bright, youthful",
  },
  {
    id: "Vasant",
    name: "Vasant",
    language: "10 languages",
    description: "Mature male voice, steady narrator",
  },
  {
    id: "Siddhant",
    name: "Siddhant",
    language: "11 languages",
    description: "Adult male voice, clear, professional",
  },
  {
    id: "Satvik",
    name: "Satvik",
    language: "11 languages",
    description: "Young male voice, warm, friendly",
  },
  {
    id: "Abhay",
    name: "Abhay",
    language: "English, Hindi",
    description: "Adult male voice, natural conversational style",
  },
  {
    id: "Nivedita",
    name: "Nivedita",
    language: "English, Hindi",
    description: "Adult female voice, natural conversational style",
  },
  {
    id: "Ishwari",
    name: "Ishwari",
    language: "Hindi",
    description: "Adult female voice, natural conversational style",
  },
  {
    id: "Ritvik",
    name: "Ritvik",
    language: "Hindi",
    description: "Adult male voice, natural conversational style",
  },
  {
    id: "Vrinda",
    name: "Vrinda",
    language: "Hindi",
    description: "Young female voice, natural conversational style",
  },
  {
    id: "Sreekar",
    name: "Sreekar",
    language: "English, Hindi, Telugu",
    description: "Adult male voice, natural conversational style",
  },
  {
    id: "Kayal",
    name: "Kayal",
    language: "English, Tamil",
    description: "Adult female voice, natural conversational style",
  },
  {
    id: "Shaunak",
    name: "Shaunak",
    language: "English, Hindi",
    description: "Young male voice, natural conversational style",
  },
  {
    id: "Akshat",
    name: "Akshat",
    language: "English, Hindi",
    description: "Adult male voice, natural conversational style",
  },
  {
    id: "Tanushree",
    name: "Tanushree",
    language: "English, Hindi",
    description: "Adult female voice, natural conversational style",
  },
];

const VOXTRAL_TTS_SPEAKERS: SpeakerProfile[] = [
  {
    id: "casual_female",
    name: "Casual Female",
    language: "English",
    description: "Casual English female preset voice (Voxtral)",
  },
  {
    id: "casual_male",
    name: "Casual Male",
    language: "English",
    description: "Casual English male preset voice (Voxtral)",
  },
  {
    id: "cheerful_female",
    name: "Cheerful Female",
    language: "English",
    description: "Cheerful English female preset voice (Voxtral)",
  },
  {
    id: "neutral_female",
    name: "Neutral Female",
    language: "English",
    description: "Neutral English female preset voice (Voxtral)",
  },
  {
    id: "neutral_male",
    name: "Neutral Male",
    language: "English",
    description: "Neutral English male preset voice (Voxtral)",
  },
  {
    id: "pt_male",
    name: "Portuguese Male",
    language: "Portuguese",
    description: "Portuguese male preset voice (Voxtral)",
  },
  {
    id: "pt_female",
    name: "Portuguese Female",
    language: "Portuguese",
    description: "Portuguese female preset voice (Voxtral)",
  },
  {
    id: "nl_male",
    name: "Dutch Male",
    language: "Dutch",
    description: "Dutch male preset voice (Voxtral)",
  },
  {
    id: "nl_female",
    name: "Dutch Female",
    language: "Dutch",
    description: "Dutch female preset voice (Voxtral)",
  },
  {
    id: "it_male",
    name: "Italian Male",
    language: "Italian",
    description: "Italian male preset voice (Voxtral)",
  },
  {
    id: "it_female",
    name: "Italian Female",
    language: "Italian",
    description: "Italian female preset voice (Voxtral)",
  },
  {
    id: "fr_male",
    name: "French Male",
    language: "French",
    description: "French male preset voice (Voxtral)",
  },
  {
    id: "fr_female",
    name: "French Female",
    language: "French",
    description: "French female preset voice (Voxtral)",
  },
  {
    id: "es_male",
    name: "Spanish Male",
    language: "Spanish",
    description: "Spanish male preset voice (Voxtral)",
  },
  {
    id: "es_female",
    name: "Spanish Female",
    language: "Spanish",
    description: "Spanish female preset voice (Voxtral)",
  },
  {
    id: "de_male",
    name: "German Male",
    language: "German",
    description: "German male preset voice (Voxtral)",
  },
  {
    id: "de_female",
    name: "German Female",
    language: "German",
    description: "German female preset voice (Voxtral)",
  },
  {
    id: "ar_male",
    name: "Arabic Male",
    language: "Arabic",
    description: "Arabic male preset voice (Voxtral)",
  },
  {
    id: "hi_male",
    name: "Hindi Male",
    language: "Hindi",
    description: "Hindi male preset voice (Voxtral)",
  },
  {
    id: "hi_female",
    name: "Hindi Female",
    language: "Hindi",
    description: "Hindi female preset voice (Voxtral)",
  },
];

// The voices the server speaks: Kokoro's Japanese (j*) and Mandarin (z*)
// voices have no G2P yet, so the server hides them and refuses them.
const KOKORO_VOICE_IDS = [
  "af_alloy",
  "af_aoede",
  "af_bella",
  "af_heart",
  "af_jessica",
  "af_kore",
  "af_nicole",
  "af_nova",
  "af_river",
  "af_sarah",
  "af_sky",
  "am_adam",
  "am_echo",
  "am_eric",
  "am_fenrir",
  "am_liam",
  "am_michael",
  "am_onyx",
  "am_puck",
  "am_santa",
  "bf_alice",
  "bf_emma",
  "bf_isabella",
  "bf_lily",
  "bm_daniel",
  "bm_fable",
  "bm_george",
  "bm_lewis",
  "ef_dora",
  "em_alex",
  "em_santa",
  "ff_siwis",
  "hf_alpha",
  "hf_beta",
  "hm_omega",
  "hm_psi",
  "if_sara",
  "im_nicola",
  "pf_dora",
  "pm_alex",
  "pm_santa",
] as const;

function kokoroLanguageForVoice(voiceId: string): string {
  const prefix = voiceId.slice(0, 1);
  switch (prefix) {
    case "a":
      return "American English";
    case "b":
      return "British English";
    case "e":
      return "Spanish";
    case "f":
      return "French";
    case "h":
      return "Hindi";
    case "i":
      return "Italian";
    case "p":
      return "Brazilian Portuguese";
    default:
      return "Multilingual";
  }
}

function kokoroDisplayName(voiceId: string): string {
  const [, rawName = voiceId] = voiceId.split("_", 2);
  return rawName
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function kokoroGenderLabel(voiceId: string): string {
  const genderCode = voiceId.slice(1, 2);
  if (genderCode === "f") return "Female";
  if (genderCode === "m") return "Male";
  return "Voice";
}

const KOKORO_SPEAKERS: SpeakerProfile[] = KOKORO_VOICE_IDS.map((id) => ({
  id,
  name: kokoroDisplayName(id),
  language: kokoroLanguageForVoice(id),
  description: `${kokoroLanguageForVoice(id)} ${kokoroGenderLabel(id)} voice (Kokoro)`,
}));

export const LANGUAGES = [
  { id: "Auto", name: "Auto Detect" },
  { id: "Chinese", name: "Chinese" },
  { id: "English", name: "English" },
  { id: "Japanese", name: "Japanese" },
  { id: "Korean", name: "Korean" },
  { id: "German", name: "German" },
  { id: "French", name: "French" },
  { id: "Russian", name: "Russian" },
  { id: "Portuguese", name: "Portuguese" },
  { id: "Spanish", name: "Spanish" },
  { id: "Italian", name: "Italian" },
];

export const VOICE_DESIGN_PRESETS = [
  {
    name: "Professional Female",
    description:
      "A clear, confident, professional female voice with neutral accent. Suitable for business presentations and narration.",
  },
  {
    name: "Warm Storyteller",
    description:
      "A warm, gentle male voice with a storytelling quality. Perfect for audiobooks and bedtime stories.",
  },
  {
    name: "Energetic Youth",
    description:
      "A young, energetic voice full of enthusiasm. Great for advertisements and exciting content.",
  },
  {
    name: "Wise Elder",
    description:
      "A mature, thoughtful voice conveying wisdom and experience. Ideal for documentaries and educational content.",
  },
  {
    name: "Playful Character",
    description:
      "A playful, animated voice with expressive range. Perfect for character voices and entertainment.",
  },
  {
    name: "Calm Meditation",
    description:
      "A soft, soothing voice that promotes relaxation. Ideal for meditation guides and ASMR content.",
  },
];
