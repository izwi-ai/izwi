import { describe, expect, it } from "vitest";

import {
  getModelDisplayName,
  getModelProviderLabel,
  resolveModelDetail,
} from "./modelMetadata";

describe("model display metadata", () => {
  it("prefers the curated short name", () => {
    expect(
      getModelDisplayName("Qwen3-TTS-12Hz-0.6B-CustomVoice", "Qwen3-TTS 0.6B CustomVoice"),
    ).toBe("Qwen3 0.6B CustomVoice");
  });

  it("falls back to the API display name, then the raw id", () => {
    expect(getModelDisplayName("New-Model-1B", "New Model 1B")).toBe("New Model 1B");
    expect(getModelDisplayName("New-Model-1B")).toBe("New-Model-1B");
  });

  it("builds details for models the curated table does not list", () => {
    const detail = resolveModelDetail({
      variant: "New-Chat-1B",
      display_name: "New Chat 1B",
      task: "chat",
    });
    expect(detail.shortName).toBe("New Chat 1B");
    expect(detail.category).toBe("chat");

    expect(
      resolveModelDetail({ variant: "New-Aligner", task: "forced_align" }).category,
    ).toBe("asr");
  });

  it("lists Ming 3.0 TTS as an inclusionAI speech model", () => {
    expect(getModelDisplayName("Ming-3.0-tts-0.5B", "Ming 3.0 TTS 0.5B")).toBe(
      "Ming 3.0 TTS 0.5B",
    );
    expect(getModelProviderLabel("Ming-3.0-tts-0.5B")).toBe("inclusionAI");
    const detail = resolveModelDetail({
      variant: "Ming-3.0-tts-0.5B",
      display_name: "Ming 3.0 TTS 0.5B",
      task: "tts",
    });
    expect(detail.category).toBe("tts");
    expect(detail.capabilities).toContain("Voice Cloning");
    expect(detail.capabilities).toContain("Voice Design");
  });

  it("lists Inkling 2 Mini as a Thinking Machines chat model", () => {
    expect(getModelDisplayName("Inkling-2-Mini", "Inkling 2 Mini")).toBe(
      "Inkling 2 Mini",
    );
    expect(getModelProviderLabel("Inkling-2-Mini")).toBe("Thinking Machines");
    const detail = resolveModelDetail({
      variant: "Inkling-2-Mini",
      display_name: "Inkling 2 Mini",
      task: "chat",
    });
    expect(detail.category).toBe("chat");
    expect(detail.capabilities).toContain("Reasoning Effort");
    expect(detail.capabilities).toContain("Tool Calling");
    expect(detail.size).toBe("18.21 GiB");
  });

  it("lists SOV-Omni-1-Mini as a Salesforce chat model that hears", () => {
    expect(getModelDisplayName("SOV-Omni-1-Mini", "SOV-Omni-1-Mini")).toBe(
      "SOV-Omni-1-Mini",
    );
    expect(getModelProviderLabel("SOV-Omni-1-Mini")).toBe("Salesforce");
    expect(
      getModelProviderLabel("salesforce-sovereign-intelligence/SOV-Omni-1-Mini"),
    ).toBe("Salesforce");
    const detail = resolveModelDetail({
      variant: "SOV-Omni-1-Mini",
      display_name: "SOV-Omni-1-Mini",
      task: "chat",
    });
    expect(detail.fullName).toBe("Salesforce SOV-Omni-1-Mini");
    expect(detail.category).toBe("chat");
    expect(detail.capabilities).toEqual(
      expect.arrayContaining([
        "Text Chat",
        "Audio Input",
        "Thinking",
        "Tool Calling",
      ]),
    );
    expect(detail.capabilities).not.toContain("Reasoning Effort");
    expect(detail.description).toMatch(/NVIDIA GPUs \(CUDA\) only/);
    expect(detail.description).toMatch(/64 GB of GPU memory/);
    expect(detail.description).not.toMatch(/experimental|beta|preview/i);
    expect(detail.size).toBe("58.5 GiB");
  });

  it("lists both LFM3 Audio variants as Liquid AI speech models", () => {
    expect(getModelDisplayName("LFM3-Audio-2B-GGUF", "LFM3 Audio 2B GGUF")).toBe(
      "LFM3 Audio 2B",
    );
    expect(
      getModelDisplayName("LFM3-Audio-2B-Q8_0-GGUF", "LFM3 Audio 2B Q8_0 GGUF"),
    ).toBe("LFM3 Audio 2B Q8_0");
    for (const [variant, size] of [
      ["LFM3-Audio-2B-GGUF", "1.46 GB"],
      ["LFM3-Audio-2B-Q8_0-GGUF", "2.20 GB"],
    ]) {
      const detail = resolveModelDetail({ variant, task: "audio_chat" });
      expect(detail.size).toBe(size);
      expect(detail.categories).toEqual(["asr", "tts"]);
      expect(detail.capabilities).toEqual(
        expect.arrayContaining(["Speech-to-speech", "Transcription", "Text to Speech"]),
      );
      expect(getModelProviderLabel(variant)).toBe("Liquid AI");
    }
    expect(getModelProviderLabel("LFM2.5-Audio-1.5B-GGUF")).toBe("Liquid AI");
    expect(getModelProviderLabel("LFM3-1.7B-GGUF")).toBe("Liquid AI");
  });

  it("lists Audio8 TTS Realistic Air under Edge0", () => {
    const detail = resolveModelDetail({
      variant: "Audio8-TTS-Realistic-Air",
      task: "tts",
    });
    expect(detail.fullName).toBe("Audio8 TTS Realistic Air");
    expect(detail.shortName).toBe("Audio8 Realistic Air");
    expect(detail.category).toBe("tts");
    expect(detail.size).toBe("2.57 GB");
    expect(detail.capabilities).toEqual(
      expect.arrayContaining(["Text to Speech", "Voice Cloning", "44.1 kHz"]),
    );
    expect(detail.description).toContain("23 languages");
    expect(getModelProviderLabel("Audio8-TTS-Realistic-Air")).toBe("Edge0");
    expect(getModelProviderLabel("Edge0/Audio8-TTS-Realistic-Air")).toBe(
      "Edge0",
    );
  });

  it("lists Fish Audio Drama 3 as its own Fish Audio model", () => {
    const detail = resolveModelDetail({
      variant: "FishAudio-Drama-3",
      task: "tts",
    });
    expect(detail.fullName).toBe("Fish Audio Drama 3");
    expect(detail.category).toBe("tts");
    expect(detail.size).toBe("41.5 GB");
    expect(detail.capabilities).toEqual(
      expect.arrayContaining([
        "Voice Cloning",
        "Dialogue",
        "Performance Tags",
        "44.1 kHz",
      ]),
    );
    expect(detail.description).toContain("40 GB");
    // The licence comes from the model's API record (`license`,
    // `license_notice`), shown by its row, not from this table.
    expect(detail.description).not.toContain("License");
    expect(detail).not.toEqual(
      resolveModelDetail({ variant: "FishAudio-S2-Pro", task: "tts" }),
    );
    expect(getModelProviderLabel("FishAudio-Drama-3")).toBe("Fish Audio");
    expect(getModelProviderLabel("fishaudio/drama-3")).toBe("Fish Audio");
  });
});
