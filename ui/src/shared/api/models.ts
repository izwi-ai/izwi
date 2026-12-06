import { ApiHttpClient } from "@/shared/api/http";

export interface SpeechModelCapabilities {
  supports_builtin_voices: boolean;
  built_in_voice_count: number | null;
  supports_reference_voice: boolean;
  /** Whether a reference voice needs its transcript (every reference model
   * but Chatterbox, which clones from the audio alone). */
  reference_transcript_required?: boolean;
  supports_voice_description: boolean;
  supports_streaming: boolean;
  supports_speed_control: boolean;
  supports_auto_long_form: boolean;
  /** Whether an unfinished text-to-speech record of this model can be played
   * from its start (Fish S2 Pro journals each segment's audio). */
  supports_in_progress_replay?: boolean;
  /** Whether the model speaks without any voice input: a request with no
   * reference gets a voice its `seed` sets, so a reference is optional
   * (Fish Audio Drama 3). Present only when true. */
  supports_seeded_voice?: boolean;
  /** Whether one request may voice several speakers through `script` and
   * `references` (Fish Audio Drama 3). Present only when true. */
  supports_speaker_dialogue?: boolean;
  /** Speakers a dialogue may voice, numbered from 0; only with
   * `supports_speaker_dialogue`. */
  max_speakers?: number;
  /** Reference voices a dialogue request may carry; only with
   * `supports_speaker_dialogue`. */
  max_references?: number;
  /** Model-specific controls a request may set (Chatterbox). */
  controls?: SpeechControlRange[];
  /** The only languages a request may name, for a model that refuses
   * others (Chatterbox, Maya 2 Native); absent, `language` is a hint. */
  languages?: SpeechLanguage[];
  /** Whether `language` may be left out and is then read from the text's
   * script (Maya 2 Native). */
  /** The `languages` code a request without `language` speaks. */
  default_language?: string;
  language_auto_detect?: boolean;
  /** Whether a reference voice may name the language it is spoken in
   * (`reference_language`), as the model clones a voice into another
   * language (Maya 2 Native). */
  cross_lingual_reference?: boolean;
  /** Inline tags the text may carry, each a vocal event or delivery the
   * model performs where it stands (Maya1: `<laugh>`, `<sigh>`, …; Maya 2
   * Native: `[laughs]`, `[sighs]`, …). */
  inline_tags?: string[];
  /** Whether a tag `inline_tags` lacks is refused (Maya1); otherwise the
   * list is a suggestion. */
  inline_tags_strict?: boolean;
  /** The emotions a request may name (Ming 3.0 TTS): on a cloned voice any
   * of them; a built-in voice speaks only the ones it was recorded in. */
  emotions?: string[];
}

export interface SpeechLanguage {
  code: string;
  name: string;
}

export type SpeechControlId = "exaggeration" | "cfg_weight" | "min_p";

export interface SpeechControlRange {
  control: SpeechControlId;
  min: number;
  max: number;
  /** The model's own value when the request leaves the control unset. */
  default: number;
}

export type ChatReasoningEffort = "xhigh" | "high" | "medium" | "low" | "off";

export interface ChatModelCapabilities {
  supports_thinking: boolean;
  /** False when the model always reasons (LFM2.5 Thinking): no switch. */
  thinking_toggleable?: boolean;
  default_thinking_enabled: boolean;
  reasoning_efforts: ChatReasoningEffort[];
  default_reasoning_effort: ChatReasoningEffort | null;
  supports_preserve_thinking: boolean;
}

export interface ModelRouteCapabilities {
  openai_chat_completions: boolean;
  openai_responses: boolean;
  openai_audio_speech: boolean;
  openai_audio_transcriptions: boolean;
  speech_to_text_jobs: boolean;
  /** The diarization pipeline may use the model as its ASR stage. */
  diarization_pipeline_asr?: boolean;
  speech_to_text_realtime: boolean;
  /** The model translates speech into another language on request. */
  speech_translation?: boolean;
  /** The model accepts a keyword list to bias recognition toward. */
  keyword_biasing?: boolean;
  /** Transcription requests may set `digits`, `filler` and `verbatim`. */
  transcript_style?: boolean;
  /** The model writes speaker turns itself (speaker-attributed ASR jobs). */
  speaker_attributed_asr?: boolean;
  /** The model times words itself: word timestamps need no aligner. */
  native_word_timestamps?: boolean;
  diarization_records: boolean;
  /** A diarization job may name the model alone: it transcribes, tags
   * speakers and times words itself, with no pipeline ASR or aligner. */
  one_model_diarization?: boolean;
  text_to_speech_records: boolean;
  voice_design_records: boolean;
  voice_clone_records: boolean;
  saved_voice_reuse: boolean;
  studio_projects: boolean;
  voice_realtime_text_model: boolean;
  voice_realtime_modular_asr: boolean;
  voice_realtime_modular_tts: boolean;
  voice_realtime_unified: boolean;
  forced_alignment: boolean;
  tokenizer: boolean;
}

export interface ModelInfo {
  variant: string;
  /** Catalog display name, e.g. "Qwen3-TTS 0.6B CustomVoice". */
  display_name?: string;
  /** Primary task: tts, asr, diarization, chat, forced_align, audio_chat, tokenizer. */
  task?: string;
  /** Expected download size, for models not yet on disk. */
  estimated_size_bytes?: number;
  /** Catalog estimate of memory needed to run the model, in GB. */
  memory_required_gb?: number;
  /** Memory the model needs to load, from the catalog. */
  estimated_memory_bytes?: number;
  /** Whether the model can load on this device at all:
   * `unsupported_backend` when it runs only on `required_backend` and this
   * server is another backend. */
  device_fit?: "fits" | "too_large" | "unsupported_backend" | "unknown";
  /** The one backend the model runs on ("cuda"), for a model that cannot
   * run on the others; null or absent for a model that runs everywhere. */
  required_backend?: "cuda" | "metal" | "cpu" | null;
  /** Free disk a download needs (0 once downloaded). */
  disk_required_bytes?: number;
  enabled?: boolean;
  /** The weights' licence label, when the catalog surfaces one
   * ("Fish Audio Research License"). */
  license?: string | null;
  /** What that licence permits, when the label alone does not say it
   * (Fish Audio Drama 3). Informational: nothing is refused on it. */
  license_notice?: string | null;
  status:
    | "not_downloaded"
    | "downloading"
    | "downloaded"
    | "loading"
    | "ready"
    | "error";
  local_path: string | null;
  size_bytes: number | null;
  download_progress: number | null;
  error_message: string | null;
  /** "Keep loaded": other loads cannot evict it until it is unloaded. */
  pinned?: boolean;
  modalities?: string[];
  route_capabilities?: ModelRouteCapabilities;
  chat_capabilities?: ChatModelCapabilities | null;
  speech_capabilities?: SpeechModelCapabilities | null;
}

export interface ModelResidencySummary {
  resident_count: number;
  max_loaded_models: number | null;
  model_keep_alive_secs: number;
}

/** A download of a variant whose support was removed, still on disk. */
export interface RemovedModelInfo {
  variant: string;
  display_name: string;
  status: "removed";
  local_path: string;
  size_bytes: number;
  /** The supported variant to use instead. */
  replacement: string;
  reason: string;
}

/** Where models are stored and the room left on that volume. */
export interface ModelStorage {
  models_dir: string;
  free_bytes: number | null;
  total_bytes: number | null;
  models_bytes: number;
}

export interface ModelActionResponse {
  status: string;
  message: string;
  /** Why the action may be slow (a load larger than free memory). */
  warning?: string;
}

export interface ModelsResponse {
  models: ModelInfo[];
  removed_models?: RemovedModelInfo[];
  residency?: ModelResidencySummary;
}

export class ModelApiClient {
  constructor(private readonly http: ApiHttpClient) {}

  async listModels(): Promise<ModelsResponse> {
    return this.http.request("/admin/models");
  }

  async getModelInfo(variant: string): Promise<ModelInfo> {
    return this.http.request(`/admin/models/${variant}`);
  }

  async downloadModel(
    variant: string,
  ): Promise<{ status: string; message: string }> {
    return this.http.request(`/admin/models/${variant}/download`, {
      method: "POST",
    });
  }

  /**
   * Loads a model. The app loads without a pin: the model stays loaded
   * while idle, but a load that needs its room evicts it ("Keep loaded"
   * pins it).
   */
  async loadModel(
    variant: string,
    options?: { signal?: AbortSignal },
  ): Promise<ModelActionResponse> {
    return this.http.request(`/admin/models/${variant}/load?pin=false`, {
      method: "POST",
      signal: options?.signal,
    });
  }

  async unloadModel(variant: string): Promise<ModelActionResponse> {
    return this.http.request(`/admin/models/${variant}/unload`, {
      method: "POST",
    });
  }

  /** Keep a loaded model loaded until it is unloaded. */
  async pinModel(variant: string): Promise<ModelActionResponse> {
    return this.http.request(`/admin/models/${variant}/pin`, {
      method: "POST",
    });
  }

  async unpinModel(variant: string): Promise<ModelActionResponse> {
    return this.http.request(`/admin/models/${variant}/unpin`, {
      method: "POST",
    });
  }

  async getModelStorage(): Promise<ModelStorage> {
    return this.http.request("/admin/storage");
  }

  async deleteModel(
    variant: string,
  ): Promise<{ status: string; message: string }> {
    return this.http.request(`/admin/models/${variant}`, {
      method: "DELETE",
    });
  }

  async cancelDownload(
    variant: string,
  ): Promise<{ status: string; message: string }> {
    return this.http.request(`/admin/models/${variant}/download/cancel`, {
      method: "POST",
    });
  }
}
