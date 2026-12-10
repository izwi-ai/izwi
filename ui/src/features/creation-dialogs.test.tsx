import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { api, type ModelInfo } from "@/api";
import { NewDiarizationModal } from "@/features/diarization/components/NewDiarizationModal";
import { NewTextToSpeechModal } from "@/features/text-to-speech/components/NewTextToSpeechModal";
import { NewTranscriptionModal } from "@/features/transcription/components/NewTranscriptionModal";

const readyTtsModel = {
  variant: "Kokoro-82M",
  status: "ready",
  speech_capabilities: {
    supports_builtin_voices: true,
    supports_reference_voice: false,
    supports_voice_description: false,
    supports_streaming: true,
    supports_speed_control: false,
    supports_auto_long_form: false,
  },
} as ModelInfo;

describe("viewport-safe creation dialogs", () => {
  it("keeps the full text-to-speech flow inside the shared scroll contract", () => {
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={readyTtsModel.variant}
        selectedModelInfo={readyTtsModel}
        selectedModelReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={vi.fn()}
      />,
    );

    // CreationDialog frame: the viewport-capped dialog keeps its header and
    // footer in place while the body between them scrolls.
    const dialog = screen.getByRole("dialog", {
      name: "New text-to-speech job",
    });
    expect(dialog).toHaveClass("flex", "flex-col", "overflow-hidden");
    const body = screen.getByText("Stream results").closest(".overflow-y-auto");
    expect(body).not.toBeNull();
    expect(dialog).toContainElement(body as HTMLElement);
    const submit = screen.getByRole("button", { name: "Create generation" });
    expect(body).not.toContainElement(submit);
    expect(screen.getByRole("button", { name: "Close" })).toBeInTheDocument();
  });

  it("offers a final-only model's speech controls with streaming off", async () => {
    vi.spyOn(api, "listSavedVoices").mockResolvedValue([]);
    const chatterbox = {
      variant: "Chatterbox-500M",
      status: "ready",
      speech_capabilities: {
        supports_builtin_voices: true,
        supports_reference_voice: true,
        reference_transcript_required: false,
        supports_voice_description: false,
        supports_streaming: false,
        supports_speed_control: false,
        supports_auto_long_form: false,
        controls: [
          { control: "exaggeration", min: 0, max: 2, default: 0.5 },
          { control: "cfg_weight", min: 0, max: 1, default: 0.5 },
          { control: "min_p", min: 0, max: 1, default: 0.05 },
        ],
      },
    } as ModelInfo;
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={chatterbox.variant}
        selectedModelInfo={chatterbox}
        selectedModelReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={vi.fn()}
      />,
    );

    for (const [name, value] of [
      ["Exaggeration", "0.5"],
      ["Guidance", "0.5"],
      ["Min-p", "0.05"],
    ]) {
      expect(screen.getByRole("slider", { name })).toHaveAttribute(
        "aria-valuenow",
        value,
      );
    }
    const stream = screen.getByRole("switch", { name: /Stream results/i });
    expect(stream).not.toBeChecked();
    expect(stream).toBeDisabled();

    // The built-in voice speaks unless a saved one is chosen.
    expect(screen.getByText("Built-in voice")).toBeInTheDocument();
    expect(await screen.findByText("Saved voice (optional)")).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Saved voice" })).toHaveTextContent(
      "None (built-in voice)",
    );
  });

  it("offers Ming 3.0 TTS's voices, emotions and a voice of your own", async () => {
    vi.spyOn(api, "listSavedVoices").mockResolvedValue([]);
    const ming = {
      variant: "Ming-3.0-tts-0.5B",
      status: "ready",
      speech_capabilities: {
        supports_builtin_voices: true,
        built_in_voice_count: 85,
        supports_reference_voice: true,
        reference_transcript_required: false,
        supports_voice_description: true,
        supports_streaming: true,
        supports_speed_control: false,
        supports_auto_long_form: true,
        emotions: [
          "neutral",
          "happy",
          "sad",
          "angry",
          "fearful",
          "disgusted",
          "surprised",
        ],
      },
    } as ModelInfo;
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={ming.variant}
        selectedModelInfo={ming}
        selectedModelReady
        initialSpeaker="US_Emma"
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={vi.fn()}
      />,
    );

    expect(screen.getByRole("combobox", { name: "Built-in voice" })).toHaveTextContent(
      "US_Emma",
    );
    expect(await screen.findByText("Saved voice (optional)")).toBeInTheDocument();
    expect(screen.getByText("Your own voice (optional)")).toBeInTheDocument();
    // US_Emma has one delivery: no emotion to pick.
    expect(screen.queryByRole("combobox", { name: "Emotion" })).toBeNull();
  });

  it("offers a Ming 3.0 TTS voice only the emotions it was recorded in", async () => {
    vi.spyOn(api, "listSavedVoices").mockResolvedValue([]);
    const ming = {
      variant: "Ming-3.0-tts-0.5B",
      status: "ready",
      speech_capabilities: {
        supports_builtin_voices: true,
        supports_reference_voice: true,
        reference_transcript_required: false,
        supports_voice_description: true,
        supports_streaming: true,
        supports_speed_control: false,
        supports_auto_long_form: true,
        emotions: ["neutral", "happy", "sad", "angry"],
      },
    } as ModelInfo;
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={ming.variant}
        selectedModelInfo={ming}
        selectedModelReady
        initialSpeaker="灵风信"
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={vi.fn()}
      />,
    );

    expect(
      await screen.findByRole("combobox", { name: "Emotion" }),
    ).toHaveTextContent("Voice default");
    // A described voice replaces the built-in one, and its emotions with it.
    fireEvent.change(screen.getByLabelText("Your own voice (optional)"), {
      target: { value: "A calm, low narrator." },
    });
    await waitFor(() =>
      expect(screen.queryByRole("combobox", { name: "Emotion" })).toBeNull(),
    );
  });

  it("asks a multilingual model which language to speak", async () => {
    vi.spyOn(api, "listSavedVoices").mockResolvedValue([]);
    HTMLElement.prototype.scrollIntoView = vi.fn();
    const multilingual = {
      variant: "Chatterbox-Multilingual-500M",
      status: "ready",
      speech_capabilities: {
        supports_builtin_voices: true,
        supports_reference_voice: true,
        reference_transcript_required: false,
        supports_voice_description: false,
        supports_streaming: true,
        supports_speed_control: false,
        supports_auto_long_form: false,
        languages: [
          { code: "en", name: "English" },
          { code: "fr", name: "French" },
          { code: "sw", name: "Swahili" },
        ],
      },
    } as ModelInfo;
    const onCreateStream = vi.fn().mockResolvedValue({ id: "record" });
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={multilingual.variant}
        selectedModelInfo={multilingual}
        selectedModelReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={onCreateStream}
      />,
    );

    const picker = screen.getByRole("combobox", { name: "Language" });
    expect(picker).toHaveTextContent("English");
    fireEvent.keyDown(picker, { key: "Enter" });
    fireEvent.click(await screen.findByRole("option", { name: "French" }));
    expect(picker).toHaveTextContent("French");

    fireEvent.change(screen.getByRole("textbox", { name: "Script" }), {
      target: { value: "Bonjour à tous." },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create generation" }));
    await waitFor(() => expect(onCreateStream).toHaveBeenCalled());
    expect(onCreateStream.mock.calls[0][0]).toMatchObject({
      model_id: "Chatterbox-Multilingual-500M",
      language: "fr",
    });
  });

  it("lets a model that reads the script detect the language", async () => {
    vi.spyOn(api, "listSavedVoices").mockResolvedValue([]);
    HTMLElement.prototype.scrollIntoView = vi.fn();
    const maya2 = {
      variant: "Maya2-Native-2.5B",
      status: "ready",
      speech_capabilities: {
        supports_builtin_voices: true,
        supports_reference_voice: true,
        reference_transcript_required: true,
        supports_voice_description: false,
        supports_streaming: true,
        supports_speed_control: false,
        supports_auto_long_form: true,
        languages: [
          { code: "en", name: "English" },
          { code: "hi", name: "Hindi" },
        ],
        language_auto_detect: true,
        inline_tags: ["[laughs]", "[sighs]"],
      },
    } as ModelInfo;
    const onCreateStream = vi.fn().mockResolvedValue({ id: "record" });
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={maya2.variant}
        selectedModelInfo={maya2}
        selectedModelReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={onCreateStream}
      />,
    );

    const picker = screen.getByRole("combobox", { name: "Language" });
    expect(picker).toHaveTextContent("Auto-detect");
    expect(
      screen.getByRole("combobox", { name: "Insert an expression tag" }),
    ).toHaveTextContent("Insert a tag: [laughs], [sighs]…");

    fireEvent.change(screen.getByRole("textbox", { name: "Script" }), {
      target: { value: "नमस्ते, आप कैसे हैं?" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create generation" }));
    await waitFor(() => expect(onCreateStream).toHaveBeenCalled());
    expect(onCreateStream.mock.calls[0][0].language).toBeUndefined();

    fireEvent.keyDown(picker, { key: "Enter" });
    fireEvent.click(await screen.findByRole("option", { name: "Hindi" }));
    expect(picker).toHaveTextContent("Hindi");
  });

  it("gives LFM3 Audio its two voices, the server's locales and its default", async () => {
    HTMLElement.prototype.scrollIntoView = vi.fn();
    const lfm3Audio = {
      variant: "LFM3-Audio-2B-GGUF",
      status: "ready",
      speech_capabilities: {
        supports_builtin_voices: true,
        built_in_voice_count: 2,
        supports_reference_voice: false,
        supports_voice_description: false,
        supports_streaming: true,
        supports_speed_control: false,
        supports_auto_long_form: true,
        // The server names the default; it is not the first by name here,
        // so the picker must follow `default_language`, not the sort.
        default_language: "en-GB",
        languages: [
          { code: "en-US", name: "American English" },
          { code: "en-GB", name: "British English" },
          { code: "ar", name: "Arabic" },
          { code: "ja", name: "Japanese" },
          { code: "zh", name: "Chinese" },
        ],
      },
    } as ModelInfo;
    const onCreateStream = vi.fn().mockResolvedValue({ id: "record" });
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={lfm3Audio.variant}
        selectedModelInfo={lfm3Audio}
        selectedModelReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={onCreateStream}
      />,
    );

    expect(screen.getByRole("combobox", { name: "Built-in voice" })).toHaveTextContent(
      "Female",
    );
    expect(screen.queryByRole("combobox", { name: "Saved voice" })).toBeNull();
    expect(screen.queryByRole("slider", { name: "Speed" })).toBeNull();
    const picker = screen.getByRole("combobox", { name: "Language" });
    expect(picker).toHaveTextContent("British English");

    const script = screen.getByRole("textbox", { name: "Script" });
    fireEvent.change(script, { target: { value: "Hello there." } });
    fireEvent.click(screen.getByRole("button", { name: "Create generation" }));
    await waitFor(() => expect(onCreateStream).toHaveBeenCalledTimes(1));
    expect(onCreateStream.mock.calls[0][0]).toMatchObject({
      model_id: "LFM3-Audio-2B-GGUF",
      speaker: "female",
      language: "en-GB",
    });
  });

  it("sends the LFM3 Audio locale the user picks", async () => {
    HTMLElement.prototype.scrollIntoView = vi.fn();
    const lfm3Audio = {
      variant: "LFM3-Audio-2B-Q8_0-GGUF",
      status: "ready",
      speech_capabilities: {
        supports_builtin_voices: true,
        built_in_voice_count: 2,
        supports_reference_voice: false,
        supports_voice_description: false,
        supports_streaming: true,
        supports_speed_control: false,
        supports_auto_long_form: true,
        languages: [
          { code: "en-US", name: "American English" },
          { code: "ja", name: "Japanese" },
        ],
      },
    } as ModelInfo;
    const onCreateStream = vi.fn().mockResolvedValue({ id: "record" });
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={lfm3Audio.variant}
        selectedModelInfo={lfm3Audio}
        selectedModelReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={onCreateStream}
      />,
    );

    const picker = screen.getByRole("combobox", { name: "Language" });
    fireEvent.keyDown(picker, { key: "Enter" });
    fireEvent.click(await screen.findByRole("option", { name: "Japanese" }));
    expect(picker).toHaveTextContent("Japanese");
    const voice = screen.getByRole("combobox", { name: "Built-in voice" });
    fireEvent.keyDown(voice, { key: "Enter" });
    fireEvent.click(await screen.findByRole("option", { name: "Male" }));

    fireEvent.change(screen.getByRole("textbox", { name: "Script" }), {
      target: { value: "こんにちは。" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create generation" }));
    await waitFor(() => expect(onCreateStream).toHaveBeenCalledTimes(1));
    expect(onCreateStream.mock.calls[0][0]).toMatchObject({
      model_id: "LFM3-Audio-2B-Q8_0-GGUF",
      speaker: "male",
      language: "ja",
    });
  });

  it("offers no language to a model that speaks one", () => {
    render(
      <NewTextToSpeechModal
        isOpen
        onClose={vi.fn()}
        selectedModel={readyTtsModel.variant}
        selectedModelInfo={{
          ...readyTtsModel,
          speech_capabilities: {
            ...readyTtsModel.speech_capabilities!,
            languages: [{ code: "en", name: "English" }],
          },
        }}
        selectedModelReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onCreated={vi.fn()}
        onCreateStream={vi.fn()}
      />,
    );
    expect(screen.queryByRole("combobox", { name: "Language" })).toBeNull();
  });

  it("keeps the transcription title, upload action, and final setting reachable", () => {
    render(
      <NewTranscriptionModal
        isOpen
        onClose={vi.fn()}
        selectedModel="Parakeet-TDT-0.6B-v3"
        selectedModelReady
        timestampAlignerModelId={null}
        timestampAlignerReady={false}
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onTimestampAlignerRequired={vi.fn()}
        onCreated={vi.fn()}
      />,
    );

    // CreationDialog frame: the last setting sits in the scrolling body,
    // Cancel stays in the fixed footer.
    const dialog = screen.getByRole("dialog", { name: "New transcript" });
    expect(dialog).toHaveClass("flex", "flex-col", "overflow-hidden");
    const body = screen.getByText("Generate summary").closest(".overflow-y-auto");
    expect(body).not.toBeNull();
    expect(body).not.toContainElement(
      screen.getByRole("button", { name: "Cancel" }),
    );
    expect(screen.getByRole("button", { name: "Close" })).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Upload audio file" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Generate summary")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument();
  });

  it("turns streaming off when timestamps go on, and the reverse", () => {
    render(
      <NewTranscriptionModal
        isOpen
        onClose={vi.fn()}
        selectedModel="Parakeet-TDT-0.6B-v3"
        selectedModelReady
        timestampAlignerModelId="Qwen3-ForcedAligner-0.6B"
        timestampAlignerReady
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onTimestampAlignerRequired={vi.fn()}
        onCreated={vi.fn()}
      />,
    );

    const streamToggle = screen.getByRole("switch", { name: /Stream results/i });
    const timestampToggle = screen.getByRole("switch", {
      name: /Include timestamps/i,
    });

    // Streaming defaults on. Timestamps stay available and say what turning
    // them on will switch off.
    expect(streamToggle).toBeChecked();
    expect(timestampToggle).toBeEnabled();
    expect(timestampToggle).not.toBeChecked();
    expect(
      screen.getByText(/Turning this on turns streaming off/i),
    ).toBeInTheDocument();

    fireEvent.click(timestampToggle);
    expect(timestampToggle).toBeChecked();
    expect(streamToggle).not.toBeChecked();
    expect(streamToggle).toBeEnabled();
    expect(
      screen.getByText(/Turning this on turns timestamps off/i),
    ).toBeInTheDocument();

    fireEvent.click(streamToggle);
    expect(streamToggle).toBeChecked();
    expect(timestampToggle).not.toBeChecked();

    // Both may be off.
    fireEvent.click(streamToggle);
    expect(streamToggle).not.toBeChecked();
    expect(timestampToggle).not.toBeChecked();
    expect(screen.queryByText(/Turning this on/i)).not.toBeInTheDocument();
  });

  it("leaves streaming on when timestamps are refused for a missing aligner", () => {
    const onTimestampAlignerRequired = vi.fn();
    render(
      <NewTranscriptionModal
        isOpen
        onClose={vi.fn()}
        selectedModel="Parakeet-TDT-0.6B-v3"
        selectedModelReady
        timestampAlignerModelId="Qwen3-ForcedAligner-0.6B"
        timestampAlignerReady={false}
        onOpenModelManager={vi.fn()}
        onModelRequired={vi.fn()}
        onTimestampAlignerRequired={onTimestampAlignerRequired}
        onCreated={vi.fn()}
      />,
    );

    const timestampToggle = screen.getByRole("switch", {
      name: /Include timestamps/i,
    });
    fireEvent.click(timestampToggle);

    expect(onTimestampAlignerRequired).toHaveBeenCalled();
    expect(timestampToggle).not.toBeChecked();
    expect(screen.getByRole("switch", { name: /Stream results/i })).toBeChecked();
  });

  it("offers translation and keywords only to a model that takes them", () => {
    const props = {
      isOpen: true,
      onClose: vi.fn(),
      selectedModelReady: true,
      timestampAlignerModelId: "Qwen3-ForcedAligner-0.6B",
      timestampAlignerReady: true,
      onOpenModelManager: vi.fn(),
      onModelRequired: vi.fn(),
      onTimestampAlignerRequired: vi.fn(),
      onCreated: vi.fn(),
    };
    const { rerender } = render(
      <NewTranscriptionModal {...props} selectedModel="Parakeet-TDT-0.6B-v3" />,
    );
    expect(screen.queryByLabelText("Translate to")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Keywords")).not.toBeInTheDocument();

    rerender(
      <NewTranscriptionModal
        {...props}
        selectedModel="Granite-Speech-5.0-2B"
        selectedModelSupportsTranslation
        selectedModelSupportsKeywords
      />,
    );
    const translate = screen.getByRole("combobox", { name: "Translate to" });
    expect(translate).toBeEnabled();
    expect(screen.getByRole("textbox", { name: "Keywords" })).toBeEnabled();

    // Timestamps time the audio's own words, so turning them on disables
    // translation with an explanation.
    fireEvent.click(screen.getByRole("switch", { name: /Include timestamps/i }));
    expect(translate).toBeDisabled();
    expect(
      screen.getByText(/Translation is unavailable while timestamps are enabled/i),
    ).toBeInTheDocument();
  });

  it("offers transcript style options only to a model that takes them", () => {
    const props = {
      isOpen: true,
      onClose: vi.fn(),
      selectedModelReady: true,
      timestampAlignerModelId: "Qwen3-ForcedAligner-0.6B",
      timestampAlignerReady: true,
      onOpenModelManager: vi.fn(),
      onModelRequired: vi.fn(),
      onTimestampAlignerRequired: vi.fn(),
      onCreated: vi.fn(),
    };
    const { rerender } = render(
      <NewTranscriptionModal {...props} selectedModel="Qwen3-ASR-0.6B-GGUF" />,
    );
    expect(
      screen.queryByRole("switch", { name: /Numbers as digits/i }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("switch", { name: /Keep filler words/i }),
    ).not.toBeInTheDocument();

    rerender(
      <NewTranscriptionModal
        {...props}
        selectedModel="Rumble-2-Flash"
        selectedModelSupportsTranscriptStyle
      />,
    );
    // The switches start at the model's own defaults.
    expect(screen.getByRole("switch", { name: /Numbers as digits/i })).toBeChecked();
    expect(
      screen.getByRole("switch", { name: /Keep filler words/i }),
    ).not.toBeChecked();
    expect(
      screen.getByRole("switch", { name: /Keep repeated words/i }),
    ).toBeChecked();
    // Rumble takes no translation target or keyword list.
    expect(screen.queryByLabelText("Translate to")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Keywords")).not.toBeInTheDocument();

    // Cohere Transcribe 2 has one switch, off (verbatim) by default.
    rerender(
      <NewTranscriptionModal
        {...props}
        selectedModel="Cohere-Transcribe-2.0-Nano"
        selectedModelSupportsTranscriptStyle
      />,
    );
    expect(
      screen.getByRole("switch", { name: /Clean transcript/i }),
    ).not.toBeChecked();
    expect(
      screen.queryByRole("switch", { name: /Numbers as digits/i }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("switch", { name: /Keep filler words/i }),
    ).not.toBeInTheDocument();
  });

  it("keeps the diarization title, capture actions, and final setting reachable", () => {
    render(
      <NewDiarizationModal
        isOpen
        onClose={vi.fn()}
        selectedModel="diar_streaming_sortformer_4spk-v2.1"
        selectedModelReady
        diarizationModels={[
          {
            variant: "diar_streaming_sortformer_4spk-v2.1",
            status: "ready",
            local_path: "/models/diar",
            size_bytes: null,
            download_progress: null,
            error_message: null,
          },
        ]}
        onSelectModel={vi.fn()}
        onModelRequired={vi.fn()}
        onPipelineModelsRequired={vi.fn()}
        onOpenModelManager={vi.fn()}
        onUnloadAllManagedModels={vi.fn()}
        onCreated={vi.fn()}
      />,
    );

    // CreationDialog frame: the last setting sits in the scrolling body,
    // Cancel stays in the fixed footer.
    const dialog = screen.getByRole("dialog", { name: "New diarization" });
    expect(dialog).toHaveClass("flex", "flex-col", "overflow-hidden");
    const body = screen.getByText("Min silence (ms)").closest(".overflow-y-auto");
    expect(body).not.toBeNull();
    expect(body).not.toContainElement(
      screen.getByRole("button", { name: "Cancel" }),
    );
    expect(screen.getByRole("button", { name: "Close" })).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Upload audio file" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Min silence (ms)")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument();
  });
});
