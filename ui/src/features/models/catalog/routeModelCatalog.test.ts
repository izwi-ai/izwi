import { describe, expect, it } from "vitest";

import type { ModelInfo } from "@/api";
import {
  CHAT_PREFERRED_MODELS,
  DIARIZATION_PREFERRED_ASR_MODELS,
  DIARIZATION_PREFERRED_MODELS,
  DIARIZATION_PREFERRED_SUMMARY_MODELS,
  SPEAKER_ATTRIBUTED_ASR_PREFERRED_MODELS,
  TRANSCRIPTION_PREFERRED_MODELS,
  VOICE_CLONING_PREFERRED_MODELS,
  REMOVED_MODEL_REPLACEMENTS,
  TEXT_TO_SPEECH_PREFERRED_MODELS,
  VOICE_DESIGN_PREFERRED_MODELS,
  diarizationSpeakerUpperBound,
  getChatRouteModelLabel,
  normalizeStoredModelId,
  resolvePreferredRouteModel,
} from "./routeModelCatalog";
import { getModelProviderLabel, MODEL_DETAILS } from "./modelMetadata";

describe("route model catalog", () => {
  it("keeps Qwen3.8 discoverable without making the 27B model the default", () => {
    expect(CHAT_PREFERRED_MODELS).toContain("Qwen3.8-27B-FP8");
    expect(CHAT_PREFERRED_MODELS[0]).toBe("Qwen3.5-4B");
  });

  it("describes Qwen3.8 as a text-only Qwen chat model", () => {
    expect(getModelProviderLabel("Qwen3.8-27B-FP8")).toBe("Qwen");
    expect(MODEL_DETAILS["Qwen3.8-27B-FP8"]?.category).toBe("chat");
    expect(MODEL_DETAILS["Qwen3.8-27B-FP8"]?.capabilities).not.toContain(
      "Multimodal",
    );
    expect(MODEL_DETAILS["Qwen3.8-27B-FP8"]?.capabilities).toContain(
      "Reasoning Effort",
    );
    expect(MODEL_DETAILS["Qwen3.8-27B-FP8"]?.description).not.toContain(
      "Qwen3.5",
    );
  });

  it("prefers a downloaded higher preference only when no preferred model is ready", () => {
    const selected = resolvePreferredRouteModel({
      models: [
        { variant: "Qwen3.5-9B", status: "downloaded" },
        { variant: "Qwen3.5-4B", status: "ready" },
        { variant: "Gemma-3-4b-it", status: "downloaded" },
      ],
      selectedModel: null,
      preferredVariants: CHAT_PREFERRED_MODELS,
      preferAnyPreferredBeforeReadyAny: true,
    });

    expect(selected).toBe("Qwen3.5-4B");
  });

  it("keeps an explicitly selected model when it is present", () => {
    const selected = resolvePreferredRouteModel({
      models: [
        { variant: "Qwen3.5-9B", status: "downloaded" },
        { variant: "Qwen3.5-4B", status: "ready" },
      ],
      selectedModel: "Qwen3.5-9B",
      preferredVariants: CHAT_PREFERRED_MODELS,
      preferAnyPreferredBeforeReadyAny: true,
    });

    expect(selected).toBe("Qwen3.5-9B");
  });

  it("picks a ready Qwen3.5 model before an unloaded older preference", () => {
    const selected = resolvePreferredRouteModel({
      models: [
        { variant: "Qwen3.8-27B-FP8", status: "downloaded" },
        { variant: "Qwen3.5-4B", status: "ready" },
      ],
      selectedModel: null,
      preferredVariants: CHAT_PREFERRED_MODELS,
      preferAnyPreferredBeforeReadyAny: true,
    });

    expect(selected).toBe("Qwen3.5-4B");
  });

  it("keeps diarization defaults anchored to the preferred pipeline variants", () => {
    const selected = resolvePreferredRouteModel({
      models: [
        { variant: "diar_streaming_sortformer_4spk-v2.1", status: "downloaded" },
        { variant: "diar_general_sortformer", status: "ready" },
      ],
      selectedModel: null,
      preferredVariants: DIARIZATION_PREFERRED_MODELS,
      preferAnyPreferredBeforeReadyAny: true,
    });

    expect(selected).toBe("diar_streaming_sortformer_4spk-v2.1");
  });

  it("bounds the speaker draft by the selected checkpoint's channel count", () => {
    expect(diarizationSpeakerUpperBound("diar_streaming_sortformer_4spk-v2.1")).toBe(4);
    expect(diarizationSpeakerUpperBound("Nemotron-3-Diarization")).toBe(8);
    // Diarizing alone, Nemotron 3.5 Transcribe is capped at 8 by the server.
    expect(
      diarizationSpeakerUpperBound("Nemotron-3.5-Transcribe-30B-A4B-FP8"),
    ).toBe(8);
    expect(diarizationSpeakerUpperBound(null)).toBe(4);
    expect(diarizationSpeakerUpperBound(undefined)).toBe(4);
    // The Nemotron-3 metadata row carries the 8-speaker capability pin.
    expect(MODEL_DETAILS["Nemotron-3-Diarization"].capabilities).toContain(
      "Up to 8 speakers",
    );
    expect(MODEL_DETAILS["Nemotron-3-Diarization"] && getModelProviderLabel("Nemotron-3-Diarization")).toBe(
      "NVIDIA",
    );
  });

  it("falls back to the ready diarization summary model when it is available", () => {
    const selected = resolvePreferredRouteModel({
      models: [
        { variant: "SomeOtherLLM", status: "downloaded" },
        { variant: "Qwen3.5-4B", status: "ready" },
        { variant: "Parakeet-TDT-0.6B-v3", status: "ready" },
      ],
      selectedModel: null,
      preferredVariants: DIARIZATION_PREFERRED_SUMMARY_MODELS,
      preferAnyPreferredBeforeReadyAny: true,
    });

    expect(selected).toBe("Qwen3.5-4B");
  });

  it("resolves a ready ASR for the diarization stack over a downloaded default", () => {
    // The stack resolves roles ready-first: the preferred list orders
    // defaults, it never makes a loaded model count as not loaded.
    const selected = resolvePreferredRouteModel({
      models: [
        { variant: "Whisper-Large-v3-Turbo", status: "downloaded" },
        { variant: "Parakeet-TDT-0.6B-v3", status: "ready" },
      ],
      selectedModel: null,
      preferredVariants: DIARIZATION_PREFERRED_ASR_MODELS,
      preferAnyPreferredBeforeReadyAny: false,
    });

    expect(selected).toBe("Parakeet-TDT-0.6B-v3");
  });

  it("keeps larger ASR models discoverable without making them the default transcription pick", () => {
    expect(TRANSCRIPTION_PREFERRED_MODELS).toContain(
      "Nemotron-3.5-ASR-Streaming-0.6B",
    );
    expect(TRANSCRIPTION_PREFERRED_MODELS).not.toContain(
      "Granite-Speech-4.1-2B-Plus",
    );
    // The recommended Granite: translation and keyword biasing.
    expect(TRANSCRIPTION_PREFERRED_MODELS).toContain("Granite-Speech-5.0-2B");
    expect(TRANSCRIPTION_PREFERRED_MODELS[0]).toBe("Qwen3-ASR-0.6B-GGUF");
  });

  it("offers LFM3 Audio on its routes without making it a default pick", () => {
    for (const variant of ["LFM3-Audio-2B-GGUF", "LFM3-Audio-2B-Q8_0-GGUF"]) {
      expect(TEXT_TO_SPEECH_PREFERRED_MODELS).not.toContain(variant);
      expect(TRANSCRIPTION_PREFERRED_MODELS).not.toContain(variant);
      expect(MODEL_DETAILS[variant]?.categories).toEqual(["asr", "tts"]);
    }
    expect(
      resolvePreferredRouteModel({
        models: [
          { variant: "LFM3-Audio-2B-GGUF", status: "ready" },
          { variant: "Kokoro-82M", status: "ready" },
        ],
        selectedModel: null,
        preferredVariants: TEXT_TO_SPEECH_PREFERRED_MODELS,
      }),
    ).toBe("Kokoro-82M");
  });

  it("keeps Fish S2 discoverable in the voice cloning route", () => {
    expect(VOICE_CLONING_PREFERRED_MODELS[0]).toBe("FishAudio-S2-Pro");
  });

  it("offers Fish Audio Drama 3 on its routes without making it a default pick", () => {
    // About 40 GB of memory: listed and selectable, never preferred.
    const drama3 = "FishAudio-Drama-3";
    expect(TEXT_TO_SPEECH_PREFERRED_MODELS).not.toContain(drama3);
    expect(VOICE_CLONING_PREFERRED_MODELS).not.toContain(drama3);
    expect(VOICE_DESIGN_PREFERRED_MODELS).not.toContain(drama3);
    expect(
      resolvePreferredRouteModel({
        models: [
          { variant: drama3, status: "ready" },
          { variant: "FishAudio-S2-Pro", status: "downloaded" },
        ],
        selectedModel: null,
        preferredVariants: VOICE_CLONING_PREFERRED_MODELS,
      }),
    ).toBe(drama3);
    expect(
      resolvePreferredRouteModel({
        models: [
          { variant: drama3, status: "downloaded" },
          { variant: "FishAudio-S2-Pro", status: "downloaded" },
        ],
        selectedModel: null,
        preferredVariants: VOICE_CLONING_PREFERRED_MODELS,
      }),
    ).toBe("FishAudio-S2-Pro");
  });

  it("keeps Granite as the preferred speaker-attributed ASR model", () => {
    expect(SPEAKER_ATTRIBUTED_ASR_PREFERRED_MODELS).toEqual([
      "Granite-Speech-4.1-2B-Plus",
      "Nemotron-3.5-Transcribe-30B-A4B-FP8",
    ]);
    expect(DIARIZATION_PREFERRED_MODELS).not.toContain(
      "Granite-Speech-4.1-2B-Plus",
    );
  });

  it("lists SOV-Transcribe-1 as a Salesforce ASR model without making it a default", () => {
    const sov = "SOV-Transcribe-1";
    // CUDA only and about 52 GB of GPU memory: offered, never preselected.
    expect(TRANSCRIPTION_PREFERRED_MODELS).not.toContain(sov);
    expect(DIARIZATION_PREFERRED_ASR_MODELS).not.toContain(sov);
    expect(getModelProviderLabel(sov)).toBe("Salesforce");
    expect(
      getModelProviderLabel("salesforce-sovereign-intelligence/SOV-Transcribe-1"),
    ).toBe("Salesforce");
    expect(MODEL_DETAILS[sov]?.category).toBe("asr");
  });

  it("lists SOV-Omni-1-Mini as a Salesforce chat model without making it a default", () => {
    const omni = "SOV-Omni-1-Mini";
    // CUDA only and about 64 GB of GPU memory: offered, never preselected.
    expect(CHAT_PREFERRED_MODELS).not.toContain(omni);
    expect(getChatRouteModelLabel(omni)).toBe("SOV-Omni-1-Mini");
    expect(getModelProviderLabel(omni)).toBe("Salesforce");
    expect(MODEL_DETAILS[omni]?.category).toBe("chat");
  });

  it("offers Nemotron 3.5 Transcribe for speaker attribution without making it a default", () => {
    const transcribe = "Nemotron-3.5-Transcribe-30B-A4B-FP8";
    // About 32 GB of memory: never a default transcription pick, and the
    // server refuses it as the diarization pipeline's ASR.
    expect(TRANSCRIPTION_PREFERRED_MODELS).not.toContain(transcribe);
    expect(DIARIZATION_PREFERRED_ASR_MODELS).not.toContain(transcribe);
    expect(getModelProviderLabel(transcribe)).toBe("NVIDIA");
    expect(MODEL_DETAILS[transcribe]?.category).toBe("asr");
    expect(MODEL_DETAILS[transcribe]?.capabilities).toEqual(
      expect.arrayContaining(["Speaker attribution", "Word timestamps"]),
    );
    expect(MODEL_DETAILS[transcribe]?.description).toContain(
      "about 32 GB of GPU or unified memory",
    );

    // Granite stays the default unless only Nemotron is loaded.
    const pick = (
      models: Array<{ variant: string; status: ModelInfo["status"] }>,
    ) =>
      resolvePreferredRouteModel({
        models,
        selectedModel: null,
        preferredVariants: SPEAKER_ATTRIBUTED_ASR_PREFERRED_MODELS,
        preferAnyPreferredBeforeReadyAny: true,
      });
    expect(
      pick([
        { variant: "Granite-Speech-4.1-2B-Plus", status: "downloaded" },
        { variant: transcribe, status: "downloaded" },
      ]),
    ).toBe("Granite-Speech-4.1-2B-Plus");
    expect(
      pick([
        { variant: "Granite-Speech-4.1-2B-Plus", status: "not_downloaded" },
        { variant: transcribe, status: "ready" },
      ]),
    ).toBe(transcribe);
  });

  it("uses Qwen chat-route labels without injecting chat into the model name", () => {
    expect(getChatRouteModelLabel("Qwen3.5-4B")).toBe(
      "Qwen3.5 4B GGUF (Q4_K_M)",
    );
    expect(getChatRouteModelLabel("Qwen3.5-9B")).toBe(
      "Qwen3.5 9B GGUF (Q4_K_M)",
    );
    expect(getChatRouteModelLabel("Qwen3.8-27B-FP8")).toBe(
      "Qwen3.8 27B (FP8)",
    );
  });

  it("never prefers a removed or quantized Qwen3-TTS variant", () => {
    const preferred = [
      ...TEXT_TO_SPEECH_PREFERRED_MODELS,
      ...VOICE_CLONING_PREFERRED_MODELS,
      ...VOICE_DESIGN_PREFERRED_MODELS,
    ];
    for (const variant of preferred) {
      expect(REMOVED_MODEL_REPLACEMENTS[variant]).toBeUndefined();
      expect(variant).not.toMatch(/-(4bit|8bit|bf16)$/);
      expect(MODEL_DETAILS[variant]).toBeDefined();
    }
    for (const removed of Object.keys(REMOVED_MODEL_REPLACEMENTS)) {
      expect(MODEL_DETAILS[removed]).toBeUndefined();
    }
  });

  it("normalizes a stored removed model id to its dense counterpart", () => {
    expect(normalizeStoredModelId("Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit")).toBe(
      "Qwen3-TTS-12Hz-0.6B-CustomVoice",
    );
    expect(normalizeStoredModelId("Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit")).toBe(
      "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    );
    expect(normalizeStoredModelId("Qwen3-ForcedAligner-0.6B-4bit")).toBe(
      "Qwen3-ForcedAligner-0.6B",
    );
    expect(normalizeStoredModelId("Kokoro-82M")).toBe("Kokoro-82M");
    for (const replacement of Object.values(REMOVED_MODEL_REPLACEMENTS)) {
      expect(MODEL_DETAILS[replacement]).toBeDefined();
    }
  });
});
