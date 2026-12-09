import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { useState, type ComponentProps } from "react";
import type { ModelInfo } from "@/api";
import type { ModelRouteCapabilities } from "@/shared/api/models";
import { MemoryRouter, Route, Routes, useLocation } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { getModelDisplayName } from "@/features/models/catalog/modelMetadata";

import { NotificationProvider } from "@/app/providers/NotificationProvider";
import { TranscriptionPage } from "./route";

const apiMocks = vi.hoisted(() => ({
  listTranscriptionRecords: vi.fn(),
  listSpeechTextJobPage: vi.fn(),
  getTranscriptionRecord: vi.fn(),
  getSpeakerAttributedAsrRecord: vi.fn(),
  getDiarizationRecord: vi.fn(),
  transcriptionRecordAudioUrl: vi.fn(),
  speakerAttributedAsrRecordAudioUrl: vi.fn(),
  deleteTranscriptionRecord: vi.fn(),
  deleteSpeakerAttributedAsrRecord: vi.fn(),
  deleteDiarizationRecord: vi.fn(),
  regenerateTranscriptionSummary: vi.fn(),
  regenerateSpeakerAttributedAsrSummary: vi.fn(),
  createTranscriptionRecord: vi.fn(),
  createSpeakerAttributedAsrRecord: vi.fn(),
  createTranscriptionRecordStream: vi.fn(),
  createDiarizationRecord: vi.fn(),
}));

const hookMocks = vi.hoisted(() => ({
  useRouteModelSelection: vi.fn(),
}));

const componentMocks = vi.hoisted(() => ({
  routeModelModal: vi.fn(
    ({
      isOpen,
      title,
      zIndexClassName,
      onUseModel,
      onLoad,
      models = [],
      sections = [],
    }: {
      isOpen: boolean;
      title: string;
      zIndexClassName?: string;
      onUseModel?: (variant: string) => void;
      onLoad?: (variant: string) => void;
      models?: ModelInfo[];
      sections?: Array<{ title?: string }>;
    }) =>
      isOpen ? (
        <div
          data-testid="route-model-modal"
          data-z-index={zIndexClassName ?? ""}
          data-models={models.map((model) => model.variant).join(",")}
          data-sections={sections.map((section) => section.title ?? "").join(",")}
        >
          {title}
          <button
            type="button"
            onClick={() => onUseModel?.("Parakeet-TDT-0.6B-v3")}
          >
            Use mocked model
          </button>
          <button
            type="button"
            onClick={() => onLoad?.("Parakeet-TDT-0.6B-v3")}
          >
            Load mocked model
          </button>
        </div>
      ) : null,
  ),
}));

vi.mock("@/api", () => ({
  api: {
    listTranscriptionRecords: apiMocks.listTranscriptionRecords,
    listSpeechTextJobPage: apiMocks.listSpeechTextJobPage,
    getTranscriptionRecord: apiMocks.getTranscriptionRecord,
    getSpeakerAttributedAsrRecord: apiMocks.getSpeakerAttributedAsrRecord,
    getDiarizationRecord: apiMocks.getDiarizationRecord,
    transcriptionRecordAudioUrl: apiMocks.transcriptionRecordAudioUrl,
    speakerAttributedAsrRecordAudioUrl:
      apiMocks.speakerAttributedAsrRecordAudioUrl,
    deleteTranscriptionRecord: apiMocks.deleteTranscriptionRecord,
    deleteSpeakerAttributedAsrRecord: apiMocks.deleteSpeakerAttributedAsrRecord,
    deleteDiarizationRecord: apiMocks.deleteDiarizationRecord,
    regenerateTranscriptionSummary: apiMocks.regenerateTranscriptionSummary,
    regenerateSpeakerAttributedAsrSummary:
      apiMocks.regenerateSpeakerAttributedAsrSummary,
    createTranscriptionRecord: apiMocks.createTranscriptionRecord,
    createSpeakerAttributedAsrRecord: apiMocks.createSpeakerAttributedAsrRecord,
    createTranscriptionRecordStream: apiMocks.createTranscriptionRecordStream,
    createDiarizationRecord: apiMocks.createDiarizationRecord,
  },
}));

vi.mock("@/features/models/hooks/useRouteModelSelection", () => ({
  useRouteModelSelection: hookMocks.useRouteModelSelection,
}));

vi.mock("@/features/models/components/RouteModelModal", () => ({
  RouteModelModal: componentMocks.routeModelModal,
}));

type TranscriptionPageTestProps = ComponentProps<typeof TranscriptionPage>;

const baseProps: TranscriptionPageTestProps = {
  models: [],
  selectedModel: null,
  loading: false,
  downloadProgress: {},
  onDownload: vi.fn(),
  onCancelDownload: vi.fn(),
  onLoad: vi.fn(),
  onUnload: vi.fn(),
  onDelete: vi.fn(),
  onSelect: vi.fn(),
  onError: vi.fn(),
};

function LocationSearchProbe() {
  const location = useLocation();
  return <div data-testid="location-search">{location.search}</div>;
}

function renderRouteElement(
  initialEntry: string,
  props: TranscriptionPageTestProps = baseProps,
) {
  return (
    <NotificationProvider>
      <MemoryRouter initialEntries={[initialEntry]}>
        <LocationSearchProbe />
        <Routes>
          <Route
            path="/transcription"
            element={<TranscriptionPage {...props} />}
          />
          <Route
            path="/transcription/:recordId"
            element={<TranscriptionPage {...props} />}
          />
        </Routes>
      </MemoryRouter>
    </NotificationProvider>
  );
}

function renderRoute(initialEntry: string) {
  return render(renderRouteElement(initialEntry));
}

function deferredPromise<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}


/**
 * Full route-capability envelope for fixture models: every flag defaults to
 * false so tests opt in per role.
 */
function caps(
  overrides: Partial<ModelRouteCapabilities> = {},
): ModelRouteCapabilities {
  return {
    openai_chat_completions: false,
    openai_responses: false,
    openai_audio_speech: false,
    openai_audio_transcriptions: false,
    speech_to_text_jobs: false,
    speech_to_text_realtime: false,
    diarization_records: false,
    text_to_speech_records: false,
    voice_design_records: false,
    voice_clone_records: false,
    saved_voice_reuse: false,
    studio_projects: false,
    voice_realtime_text_model: false,
    voice_realtime_modular_asr: false,
    voice_realtime_modular_tts: false,
    voice_realtime_unified: false,
    forced_alignment: false,
    tokenizer: false,
    ...overrides,
  };
}

const DIARIZATION_STACK_CAPABILITIES: Record<
  string,
  Partial<ModelRouteCapabilities>
> = {
  "diar_streaming_sortformer_4spk-v2.1": { diarization_records: true },
  "Nemotron-3-Diarization": { diarization_records: true },
  "Whisper-Large-v3-Turbo": {
    openai_audio_transcriptions: true,
    speech_to_text_jobs: true,
    diarization_pipeline_asr: true,
  },
  "Granite-Speech-4.1-2B-Plus": {
    openai_audio_transcriptions: true,
    speech_to_text_jobs: true,
    diarization_pipeline_asr: true,
    speaker_attributed_asr: true,
  },
  "Granite-Speech-5.0-2B-GGUF": {
    openai_audio_transcriptions: true,
    speech_to_text_jobs: true,
    diarization_pipeline_asr: true,
  },
  "Parakeet-TDT-0.6B-v3": {
    openai_audio_transcriptions: true,
    speech_to_text_jobs: true,
    diarization_pipeline_asr: true,
  },
  // Tags speakers and times words itself, so it diarizes alone; never the
  // pipeline's ASR.
  "Nemotron-3.5-Transcribe-30B-A4B-FP8": {
    openai_audio_transcriptions: true,
    speech_to_text_jobs: true,
    speech_translation: true,
    keyword_biasing: true,
    speaker_attributed_asr: true,
    native_word_timestamps: true,
    one_model_diarization: true,
  },
  "Qwen3-ForcedAligner-0.6B": { forced_alignment: true },
  "Qwen3.5-4B": { openai_chat_completions: true, voice_realtime_text_model: true },
};

/** A diarization-stack fixture model in the given state. */
function stackModel(variant: string, status: ModelInfo["status"]): ModelInfo {
  return {
    variant,
    route_capabilities: caps(DIARIZATION_STACK_CAPABILITIES[variant]),
    status,
    local_path: `/models/${variant}`,
    size_bytes: null,
    download_progress: null,
    error_message: null,
  };
}

/**
 * Model selection whose manager really opens the model modal, so a test can
 * see what the diarization dialog's "Change" action shows.
 */
function useOpenableRouteModelSelection() {
  const [isModelModalOpen, setIsModelModalOpen] = useState(false);
  return {
    routeModels: [],
    resolvedSelectedModel: "Parakeet-TDT-0.6B-v3",
    selectedModelReady: true,
    isModelModalOpen,
    intentVariant: null,
    closeModelModal: () => setIsModelModalOpen(false),
    openModelManager: () => setIsModelModalOpen(true),
    requestModel: () => setIsModelModalOpen(true),
    handleModelSelect: () => undefined,
    modelOptions: [],
  };
}

/** "New transcript", switched to diarization. */
async function openNewDiarization() {
  await waitFor(() =>
    expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
  );
  fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
  fireEvent.click(await screen.findByRole("radio", { name: "Diarization" }));
  await screen.findByRole("heading", { name: "New diarization" });
}

describe("TranscriptionPage detail route", () => {
  beforeEach(() => {
    apiMocks.getTranscriptionRecord.mockReset();
    apiMocks.getSpeakerAttributedAsrRecord.mockReset();
    apiMocks.listTranscriptionRecords.mockReset();
    apiMocks.listSpeechTextJobPage.mockReset();
    apiMocks.getDiarizationRecord.mockReset();
    apiMocks.transcriptionRecordAudioUrl.mockReset();
    apiMocks.speakerAttributedAsrRecordAudioUrl.mockReset();
    apiMocks.deleteTranscriptionRecord.mockReset();
    apiMocks.deleteSpeakerAttributedAsrRecord.mockReset();
    apiMocks.deleteDiarizationRecord.mockReset();
    apiMocks.regenerateTranscriptionSummary.mockReset();
    apiMocks.regenerateSpeakerAttributedAsrSummary.mockReset();
    apiMocks.createTranscriptionRecord.mockReset();
    apiMocks.createSpeakerAttributedAsrRecord.mockReset();
    apiMocks.createTranscriptionRecordStream.mockReset();
    apiMocks.createDiarizationRecord.mockReset();
    hookMocks.useRouteModelSelection.mockReset();
    componentMocks.routeModelModal.mockClear();
    baseProps.models = [
      {
        variant: "Parakeet-TDT-0.6B-v3",
        route_capabilities: caps({
          openai_audio_transcriptions: true,
          speech_to_text_jobs: true,
          diarization_pipeline_asr: true,
        }),
        status: "ready",
        local_path: "/models/parakeet",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "diar_streaming_sortformer_4spk-v2.1",
        route_capabilities: caps({ diarization_records: true }),
        status: "ready",
        local_path: "/models/diar",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Whisper-Large-v3-Turbo",
        route_capabilities: caps({
          openai_audio_transcriptions: true,
          speech_to_text_jobs: true,
          diarization_pipeline_asr: true,
        }),
        status: "ready",
        local_path: "/models/whisper",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Qwen3-ForcedAligner-0.6B",
        route_capabilities: caps({ forced_alignment: true }),
        status: "ready",
        local_path: "/models/aligner",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Qwen3.5-4B",
        route_capabilities: caps({ openai_chat_completions: true, voice_realtime_text_model: true }),
        status: "ready",
        local_path: "/models/qwen",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
    ];
    baseProps.selectedModel = "Parakeet-TDT-0.6B-v3";
    baseProps.onDownload = vi.fn();
    baseProps.onCancelDownload = vi.fn();
    baseProps.onLoad = vi.fn();
    baseProps.onUnload = vi.fn();
    baseProps.onDelete = vi.fn();
    baseProps.onSelect = vi.fn();
    baseProps.onError = vi.fn();
    baseProps.rolePickFor = undefined;
    baseProps.onPickRoleModel = undefined;
    baseProps.onLoadForRole = undefined;

    apiMocks.transcriptionRecordAudioUrl.mockReturnValue("/audio/transcription.wav");
    apiMocks.speakerAttributedAsrRecordAudioUrl.mockReturnValue("/audio/saa.wav");
    apiMocks.listTranscriptionRecords.mockResolvedValue([]);
    apiMocks.listSpeechTextJobPage.mockImplementation(async () => ({
      items: await apiMocks.listTranscriptionRecords(),
      pagination: {
        next_cursor: null,
        has_more: false,
        limit: 25,
      },
    }));
    apiMocks.deleteTranscriptionRecord.mockResolvedValue(undefined);
    apiMocks.deleteSpeakerAttributedAsrRecord.mockResolvedValue(undefined);
    apiMocks.deleteDiarizationRecord.mockResolvedValue(undefined);
    apiMocks.createTranscriptionRecord.mockResolvedValue({
      id: "txr-created-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "pending",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "clip.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });
    apiMocks.createSpeakerAttributedAsrRecord.mockResolvedValue({
      id: "saa-created-1",
      created_at: 1,
      transcription_mode: "speaker_attributed_asr",
      model_id: "Granite-Speech-4.1-2B-Plus",
      aligner_model_id: null,
      language: "English",
      processing_status: "pending",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "clip.wav",
      transcription: "",
      segments: [],
      words: [],
      speaker_attributed_text: null,
      speaker_turns: [],
      saa_status: "not_requested",
      saa_warnings: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });
    apiMocks.createTranscriptionRecordStream.mockImplementation(
      (_request, callbacks) => {
        callbacks.onCreated?.({
          id: "txr-created-1",
          created_at: 1,
          model_id: "Parakeet-TDT-0.6B-v3",
          aligner_model_id: null,
          language: "English",
          processing_status: "pending",
          processing_error: null,
          duration_secs: null,
          processing_time_ms: 0,
          rtf: null,
          audio_mime_type: "audio/wav",
          audio_filename: "clip.wav",
          transcription: "",
          segments: [],
          words: [],
          summary_status: "not_requested",
          summary_model_id: null,
          summary_text: null,
          summary_error: null,
          summary_updated_at: null,
        });
        return new AbortController();
      },
    );
    apiMocks.createDiarizationRecord.mockResolvedValue({
      id: "diar-created-1",
    });
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: [],
      resolvedSelectedModel: "Parakeet-TDT-0.6B-v3",
      selectedModelReady: true,
      isModelModalOpen: false,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    HTMLElement.prototype.scrollIntoView = vi.fn();
    vi.spyOn(window.HTMLMediaElement.prototype, "pause").mockImplementation(
      () => {},
    );
  });

  it("renders the transcription history table on /transcription", async () => {
    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    expect(
      await screen.findByRole("heading", { name: "Transcription" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /New transcript/i }),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Models/i })).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "No transcripts yet" }),
    ).toBeInTheDocument();
  });

  it("loads more transcription history rows", async () => {
    apiMocks.listSpeechTextJobPage.mockReset();
    apiMocks.listSpeechTextJobPage
      .mockResolvedValueOnce({
        items: [
          {
            id: "txr-page-1",
            created_at: 1,
            model_id: "Parakeet-TDT-0.6B-v3",
            aligner_model_id: null,
            language: "English",
            processing_status: "ready",
            processing_error: null,
            duration_secs: 4,
            processing_time_ms: 120,
            rtf: 0.5,
            audio_mime_type: "audio/wav",
            audio_filename: "page-one.wav",
            transcription_preview: "Page one preview.",
            transcription_chars: 17,
            summary_status: "not_requested",
            summary_preview: null,
            summary_chars: 0,
          },
        ],
        pagination: {
          next_cursor: "txr-cursor-2",
          has_more: true,
          limit: 25,
        },
      })
      .mockResolvedValueOnce({
        items: [
          {
            id: "txr-page-2",
            created_at: 2,
            model_id: "Parakeet-TDT-0.6B-v3",
            aligner_model_id: null,
            language: "English",
            processing_status: "ready",
            processing_error: null,
            duration_secs: 5,
            processing_time_ms: 100,
            rtf: 0.4,
            audio_mime_type: "audio/wav",
            audio_filename: "page-two.wav",
            transcription_preview: "Page two preview.",
            transcription_chars: 17,
            summary_status: "not_requested",
            summary_preview: null,
            summary_chars: 0,
          },
        ],
        pagination: {
          next_cursor: null,
          has_more: false,
          limit: 25,
        },
      });

    renderRoute("/transcription");

    expect(await screen.findByText("page-one.wav")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Load more" }));
    expect(await screen.findByText("page-two.wav")).toBeInTheDocument();
    expect(await screen.findByText("page-one.wav")).toBeInTheDocument();

    expect(apiMocks.listSpeechTextJobPage).toHaveBeenNthCalledWith(1, {
      limit: 25,
      cursor: null,
      filters: {},
    });
    expect(apiMocks.listSpeechTextJobPage).toHaveBeenNthCalledWith(2, {
      limit: 25,
      cursor: "txr-cursor-2",
      filters: {},
    });
  });

  it("keeps history rows visible while transcription polling refreshes in the background", async () => {
    const intervalCallbacks: Array<() => void> = [];
    const setIntervalSpy = vi
      .spyOn(window, "setInterval")
      .mockImplementation((handler) => {
        if (typeof handler === "function") {
          intervalCallbacks.push(handler);
        }
        return 1 as unknown as ReturnType<typeof window.setInterval>;
      });
    const clearIntervalSpy = vi
      .spyOn(window, "clearInterval")
      .mockImplementation(() => {});
    const backgroundRefresh =
      deferredPromise<Awaited<ReturnType<typeof apiMocks.listTranscriptionRecords>>>();
    apiMocks.listTranscriptionRecords
      .mockResolvedValueOnce([
        {
          id: "txr-history-polling-1",
          created_at: 1,
          model_id: "Parakeet-TDT-0.6B-v3",
          aligner_model_id: null,
          language: "English",
          processing_status: "processing",
          processing_error: null,
          duration_secs: null,
          processing_time_ms: null,
          rtf: null,
          audio_mime_type: "audio/wav",
          audio_filename: "meeting.wav",
          transcription_preview: "Still transcribing...",
          transcription_chars: 20,
          summary_status: "pending",
          summary_preview: null,
          summary_chars: 0,
          summary_model_id: "Qwen3.5-4B",
        },
      ])
      .mockImplementationOnce(() => backgroundRefresh.promise);

    const view = renderRoute("/transcription");

    try {
      expect(
        await screen.findByText("Transcribing"),
      ).toBeInTheDocument();

      await waitFor(() => expect(setIntervalSpy).toHaveBeenCalled());
      if (intervalCallbacks.length === 0) {
        throw new Error("Expected transcription history polling to register an interval.");
      }

      intervalCallbacks.forEach((callback) => callback());

      await waitFor(() =>
        expect(apiMocks.listTranscriptionRecords).toHaveBeenCalledTimes(2),
      );

      expect(
        screen.getByText("Transcribing"),
      ).toBeInTheDocument();
      expect(
        screen.queryByText("Loading transcripts…"),
      ).not.toBeInTheDocument();

      backgroundRefresh.resolve([
        {
          id: "txr-history-polling-1",
          created_at: 1,
          model_id: "Parakeet-TDT-0.6B-v3",
          aligner_model_id: null,
          language: "English",
          processing_status: "ready",
          processing_error: null,
          duration_secs: 5,
          processing_time_ms: 120,
          rtf: 0.8,
          audio_mime_type: "audio/wav",
          audio_filename: "meeting.wav",
          transcription_preview: "Transcription complete.",
          transcription_chars: 23,
          summary_status: "ready",
          summary_preview: "Summary complete.",
          summary_chars: 17,
          summary_model_id: "Qwen3.5-4B",
        },
      ]);

      expect(await screen.findByText("Transcription complete.")).toBeInTheDocument();
    } finally {
      view.unmount();
      setIntervalSpy.mockRestore();
      clearIntervalSpy.mockRestore();
    }
  });

  it("shows standard row actions from the history menu", async () => {
    apiMocks.listTranscriptionRecords.mockResolvedValue([
      {
        id: "txr-history-1",
        created_at: 1,
        model_id: "Parakeet-TDT-0.6B-v3",
        language: "English",
        duration_secs: 4,
        processing_status: "ready",
        processing_error: null,
        processing_time_ms: 120,
        rtf: 0.5,
        audio_mime_type: "audio/wav",
        audio_filename: "meeting.wav",
        transcription_preview: "Hello there.",
        transcription_chars: 12,
        summary_status: "ready",
        summary_preview: "Short summary",
        summary_chars: 13,
      },
    ]);

    renderRoute("/transcription");

    expect(await screen.findByText("meeting.wav")).toBeInTheDocument();

    fireEvent.pointerDown(
      screen.getByRole("button", { name: /More actions for meeting\.wav/i }),
      { button: 0, ctrlKey: false },
    );

    expect(await screen.findByRole("menuitem", { name: /Open record/i })).toBeVisible();
    expect(screen.getByRole("menuitem", { name: /Copy transcript/i })).toBeVisible();
    expect(screen.getByRole("menuitem", { name: /^Export$/i })).toBeVisible();
    expect(screen.getByRole("menuitem", { name: /^Delete$/i })).toBeVisible();
  });

  it("opens the new transcript modal from the header action", async () => {
    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Transcription" })).toBeChecked();
    expect(screen.getByRole("radio", { name: "Diarization" })).not.toBeChecked();
    expect(
      screen.getByRole("button", { name: "Upload audio file" }),
    ).toHaveTextContent("Drop a recording here or browse");
    expect(screen.getByText("Transcription model")).toBeInTheDocument();
    expect(
      screen.getByText(getModelDisplayName("Parakeet-TDT-0.6B-v3")),
    ).toBeInTheDocument();
    expect(screen.getByText("Stream results")).toBeInTheDocument();
  });

  it("switches modal content when selecting diarization from the mode radios", async () => {
    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("radio", { name: "Diarization" }));

    expect(
      await screen.findByRole("heading", { name: "New diarization" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Diarization" })).toBeChecked();
    expect(screen.getByRole("button", { name: /Record audio/i })).toBeInTheDocument();
    expect(screen.getByText("Diarization stack")).toBeInTheDocument();
  });

  it("opens transcription creation from a create intent", async () => {
    renderRoute("/transcription?create=transcription");

    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Transcription" })).toBeChecked();
  });

  it("opens diarization creation directly from a deep-link intent", async () => {
    renderRoute("/transcription?create=diarization");

    expect(
      await screen.findByRole("heading", { name: "New diarization" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Diarization" })).toBeChecked();
    expect(screen.getByTestId("location-search")).toHaveTextContent(
      "?create=diarization",
    );

    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() =>
      expect(screen.getByTestId("location-search")).toBeEmptyDOMElement(),
    );
  });

  it("shows the missing-model state in transcription mode when no model is selected", async () => {
    baseProps.selectedModel = null;
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: [],
      resolvedSelectedModel: null,
      selectedModelReady: false,
      isModelModalOpen: false,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();

    expect(screen.getByText("Choose one in Models")).toBeInTheDocument();
    // The aligner row appears once timestamps are on (streaming off first).
    fireEvent.click(screen.getByRole("switch", { name: /Stream results/i }));
    fireEvent.click(screen.getByRole("switch", { name: /Include timestamps/i }));
    expect(screen.getByText("Timestamp aligner")).toBeInTheDocument();
    expect(
      screen.getByText(getModelDisplayName("Qwen3-ForcedAligner-0.6B")),
    ).toBeInTheDocument();
  });

  it("clears ASR requirement errors after a transcription model becomes ready", async () => {
    baseProps.selectedModel = null;
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: [],
      resolvedSelectedModel: null,
      selectedModelReady: false,
      isModelModalOpen: false,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    const view = renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();

    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "missing-model.wav", { type: "audio/wav" })],
      },
    });

    expect(
      await screen.findByText(
        "Select and load an ASR model before creating a transcription.",
      ),
    ).toBeInTheDocument();

    baseProps.selectedModel = "Parakeet-TDT-0.6B-v3";
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: baseProps.models,
      resolvedSelectedModel: "Parakeet-TDT-0.6B-v3",
      selectedModelReady: true,
      isModelModalOpen: false,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    view.rerender(renderRouteElement("/transcription"));

    await waitFor(() =>
      expect(
        screen.queryByText(
          "Select and load an ASR model before creating a transcription.",
        ),
      ).not.toBeInTheDocument(),
    );
  });

  it("shows LOADING readiness state in transcription mode when the selected model is loading", async () => {
    baseProps.models = [
      {
        variant: "Parakeet-TDT-0.6B-v3",
        route_capabilities: caps({
          openai_audio_transcriptions: true,
          speech_to_text_jobs: true,
          diarization_pipeline_asr: true,
        }),
        status: "loading",
        local_path: "/models/parakeet",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Qwen3-ForcedAligner-0.6B",
        route_capabilities: caps({ forced_alignment: true }),
        status: "ready",
        local_path: "/models/aligner",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Qwen3.5-4B",
        route_capabilities: caps({ openai_chat_completions: true, voice_realtime_text_model: true }),
        status: "ready",
        local_path: "/models/qwen",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
    ];
    baseProps.selectedModel = "Parakeet-TDT-0.6B-v3";
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: baseProps.models,
      resolvedSelectedModel: "Parakeet-TDT-0.6B-v3",
      selectedModelReady: false,
      isModelModalOpen: false,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();

    expect(screen.getByText("Loading…")).toBeInTheDocument();
  });

  it("opens model manager from the modal readiness button without raising an error toast", async () => {
    const openModelManager = vi.fn();
    const requestModel = vi.fn();
    baseProps.selectedModel = null;
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: [],
      resolvedSelectedModel: null,
      selectedModelReady: false,
      isModelModalOpen: false,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager,
      requestModel,
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Change transcription model" }));

    expect(openModelManager).toHaveBeenCalledTimes(1);
    expect(requestModel).not.toHaveBeenCalled();
    expect(baseProps.onError).not.toHaveBeenCalled();
  });

  it("raises the model modal above the new transcript modal", async () => {
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: [],
      resolvedSelectedModel: "Parakeet-TDT-0.6B-v3",
      selectedModelReady: true,
      isModelModalOpen: true,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    expect(screen.getByTestId("route-model-modal")).toHaveAttribute(
      "data-z-index",
      "z-50",
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();
    expect(screen.getByTestId("route-model-modal")).toHaveAttribute(
      "data-z-index",
      "z-70",
    );
  });

  it("keeps the new transcript modal open while interacting with the stacked model modal", async () => {
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: [],
      resolvedSelectedModel: "Parakeet-TDT-0.6B-v3",
      selectedModelReady: false,
      isModelModalOpen: true,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();

    const topModalButton =
      screen.getByTestId("route-model-modal").querySelector("button");
    expect(topModalButton).not.toBeNull();

    fireEvent.click(topModalButton!);

    expect(baseProps.onSelect).toHaveBeenCalledWith("Parakeet-TDT-0.6B-v3");
    expect(
      screen.getByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();
  });

  it("redirects to /transcription/:id after an upload creates a record", async () => {
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "txr-created-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "processing",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "clip.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    const generateSummary = screen.getByLabelText(
      /Generate summary/i,
    ) as HTMLInputElement;
    expect(generateSummary).not.toBeChecked();
    fireEvent.click(generateSummary);

    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "clip.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createTranscriptionRecordStream).toHaveBeenCalledWith(
        expect.objectContaining({
          generate_summary: true,
        }),
        expect.any(Object),
      ),
    );
    await waitFor(() =>
      expect(apiMocks.getTranscriptionRecord).toHaveBeenCalledWith(
        "txr-created-1",
      ),
    );

    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();
  });

  it("shows selected transcription file details and upload progress before navigation", async () => {
    const createdRecord = {
      id: "txr-progress-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "processing" as const,
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/mpeg",
      audio_filename: "Aliko Dangote.mp3",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested" as const,
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    };
    let streamCallbacks:
      | {
          onCreated?: (record: typeof createdRecord) => void;
          onUploadProgress?: (progress: {
            loadedBytes: number;
            totalBytes: number | null;
            percent: number | null;
            lengthComputable: boolean;
          }) => void;
        }
      | undefined;

    apiMocks.createTranscriptionRecordStream.mockImplementationOnce(
      (_request, callbacks) => {
        streamCallbacks = callbacks;
        callbacks.onUploadProgress?.({
          loadedBytes: 5,
          totalBytes: 10,
          percent: 50,
          lengthComputable: true,
        });
        return new AbortController();
      },
    );
    apiMocks.getTranscriptionRecord.mockResolvedValue(createdRecord);

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [
          new File(["0123456789"], "Aliko Dangote.mp3", {
            type: "audio/mpeg",
          }),
        ],
      },
    });

    expect(await screen.findByText("Aliko Dangote.mp3")).toBeInTheDocument();
    expect(screen.getByText("MP3")).toBeInTheDocument();
    expect(screen.getByText("10 B")).toBeInTheDocument();
    expect(screen.getByText("Uploading audio")).toBeInTheDocument();
    expect(screen.getByText("50%")).toBeInTheDocument();
    await waitFor(() =>
      expect(apiMocks.createTranscriptionRecordStream).toHaveBeenCalledWith(
        expect.objectContaining({
          audio_filename: "Aliko Dangote.mp3",
          generate_summary: false,
        }),
        expect.objectContaining({
          onUploadProgress: expect.any(Function),
        }),
      ),
    );

    await act(async () => {
      streamCallbacks?.onCreated?.(createdRecord);
    });

    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();
  });

  it("creates a diarization record when diarization mode is selected in the modal", async () => {
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "diar-created-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "processing",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "meeting.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    fireEvent.click(await screen.findByRole("radio", { name: "Diarization" }));

    await screen.findByRole("heading", { name: "New diarization" });
    const uploadButtons = screen.getAllByRole("button", {
      name: "Upload audio file",
    });
    const activeUploadButton = uploadButtons[uploadButtons.length - 1];
    const fileInput = activeUploadButton?.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "meeting.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createDiarizationRecord).toHaveBeenCalledWith(
        expect.objectContaining({
          audio_filename: "meeting.wav",
          model_id: "diar_streaming_sortformer_4spk-v2.1",
          asr_model_id: "Whisper-Large-v3-Turbo",
          aligner_model_id: "Qwen3-ForcedAligner-0.6B",
          llm_model_id: "Qwen3.5-4B",
          // A summary is only made when asked for, as in the other modes.
          generate_summary: false,
          language: undefined,
        }),
        expect.objectContaining({
          onUploadProgress: expect.any(Function),
          signal: expect.any(AbortSignal),
        }),
      ),
    );
    expect(apiMocks.createTranscriptionRecordStream).not.toHaveBeenCalled();
  });

  it("asks for a diarization summary and language only when chosen", async () => {
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "diar-created-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "processing",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "meeting.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    fireEvent.click(await screen.findByRole("radio", { name: "Diarization" }));

    await screen.findByRole("heading", { name: "New diarization" });
    const uploadButtons = screen.getAllByRole("button", {
      name: "Upload audio file",
    });
    const activeUploadButton = uploadButtons[uploadButtons.length - 1];
    const fileInput = activeUploadButton?.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();
    fireEvent.click(screen.getByRole("switch", { name: /Generate summary/ }));

    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "meeting.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createDiarizationRecord).toHaveBeenCalledWith(
        expect.objectContaining({
          audio_filename: "meeting.wav",
          model_id: "diar_streaming_sortformer_4spk-v2.1",
          asr_model_id: "Whisper-Large-v3-Turbo",
          aligner_model_id: "Qwen3-ForcedAligner-0.6B",
          llm_model_id: "Qwen3.5-4B",
          generate_summary: true,
        }),
        expect.objectContaining({
          onUploadProgress: expect.any(Function),
          signal: expect.any(AbortSignal),
        }),
      ),
    );
    expect(apiMocks.createTranscriptionRecordStream).not.toHaveBeenCalled();
  });

  it("shows selected diarization file details and upload progress before navigation", async () => {
    let resolveCreate: ((record: { id: string }) => void) | null = null;
    apiMocks.createDiarizationRecord.mockImplementationOnce(
      (_request, options) => {
        options.onUploadProgress?.({
          loadedBytes: 6,
          totalBytes: 12,
          percent: 50,
          lengthComputable: true,
        });
        return new Promise<{ id: string }>((resolve) => {
          resolveCreate = resolve;
        });
      },
    );
    // This harness mounts TranscriptionPage on the detail path; in the app,
    // SpeechTextPage shows DiarizationPage there for mode=diarization.
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "diar-created-1",
      created_at: 1,
      model_id: "diar_streaming_sortformer_4spk-v2.1",
      aligner_model_id: null,
      language: null,
      processing_status: "pending",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/mpeg",
      audio_filename: "meeting.mp3",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription");
    await openNewDiarization();

    const uploadButtons = screen.getAllByRole("button", {
      name: "Upload audio file",
    });
    const fileInput = uploadButtons[uploadButtons.length - 1]?.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [
          new File(["012345678901"], "meeting.mp3", { type: "audio/mpeg" }),
        ],
      },
    });

    expect(await screen.findByText("meeting.mp3")).toBeInTheDocument();
    expect(screen.getByText("MP3")).toBeInTheDocument();
    expect(screen.getByText("12 B")).toBeInTheDocument();
    expect(screen.getByText("Uploading audio")).toBeInTheDocument();
    expect(screen.getByText("50%")).toBeInTheDocument();
    expect(apiMocks.createDiarizationRecord).toHaveBeenCalledWith(
      expect.objectContaining({ audio_filename: "meeting.mp3" }),
      expect.objectContaining({
        onUploadProgress: expect.any(Function),
        signal: expect.any(AbortSignal),
      }),
    );
    expect(screen.getByTestId("location-search")).toBeEmptyDOMElement();

    await act(async () => {
      resolveCreate?.({ id: "diar-created-1" });
    });

    await waitFor(() =>
      expect(screen.getByTestId("location-search")).toHaveTextContent(
        "?mode=diarization",
      ),
    );
    await waitFor(() =>
      expect(apiMocks.getTranscriptionRecord).toHaveBeenCalledWith(
        "diar-created-1",
      ),
    );
    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: "New diarization" }),
    ).not.toBeInTheDocument();
  });

  it("surfaces a stale diarization selection instead of silently re-resolving", async () => {
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
    ];
    baseProps.rolePickFor = (role) =>
      role === "diarization" ? "Nemotron-3-Diarization" : null;

    renderRoute("/transcription");
    await openNewDiarization();
    expect(screen.getByText("Not loaded")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Record audio/i }));

    expect(
      await screen.findByText(
        "Select and load a diarization model before creating a run.",
      ),
    ).toBeInTheDocument();
    expect(baseProps.onError).toHaveBeenCalledWith(
      "Select and load a diarization model to start.",
    );
    expect(
      screen.queryByText(
        "Could not access microphone. Please grant permission.",
      ),
    ).not.toBeInTheDocument();
  });

  it("runs diarization with a loaded diarization model and no explicit selection", async () => {
    // The pipeline stack was loaded (the aligner last, so the global
    // selection is not a diarization variant) and the preferred v2.1 default
    // was never loaded. The ready Nemotron must satisfy the gate.
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "downloaded"),
      stackModel("Nemotron-3-Diarization", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
    ];
    baseProps.selectedModel = "Qwen3-ForcedAligner-0.6B";

    renderRoute("/transcription");
    await openNewDiarization();
    fireEvent.click(screen.getByRole("button", { name: /Record audio/i }));

    // The gates passed (recording started and jsdom denied the microphone);
    // neither model-required error may appear.
    expect(
      await screen.findByText(
        "Could not access microphone. Please grant permission.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(
        "Select and load a diarization model before creating a run.",
      ),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText(
        "Load ASR and forced aligner models before diarization.",
      ),
    ).not.toBeInTheDocument();
    expect(baseProps.onError).not.toHaveBeenCalled();
  });

  it("counts any loaded diarizer, ASR and aligner as the loaded stack", async () => {
    // Not the default trio: Nemotron, Granite 5.0 GGUF and the aligner are
    // loaded; the preferred Sortformer and Whisper are only on disk.
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "downloaded"),
      stackModel("Nemotron-3-Diarization", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "downloaded"),
      stackModel("Granite-Speech-5.0-2B-GGUF", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "downloaded"),
    ];

    renderRoute("/transcription");
    await openNewDiarization();

    expect(screen.getByText("Loaded")).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "ASR model" })).toHaveValue(
      "Granite-Speech-5.0-2B-GGUF",
    );
    expect(screen.getByRole("combobox", { name: "Aligner" })).toHaveValue(
      "Qwen3-ForcedAligner-0.6B",
    );

    const uploadButtons = screen.getAllByRole("button", {
      name: "Upload audio file",
    });
    const fileInput = uploadButtons[uploadButtons.length - 1]?.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "meeting.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createDiarizationRecord).toHaveBeenCalledWith(
        expect.objectContaining({
          model_id: "Nemotron-3-Diarization",
          asr_model_id: "Granite-Speech-5.0-2B-GGUF",
          aligner_model_id: "Qwen3-ForcedAligner-0.6B",
        }),
        expect.anything(),
      ),
    );
    expect(baseProps.onError).not.toHaveBeenCalled();
  });

  it("uses each role's pick and reports a picked model that is not loaded", async () => {
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Parakeet-TDT-0.6B-v3", "downloaded"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
    ];
    baseProps.rolePickFor = (role) =>
      role === "diarization-asr" ? "Parakeet-TDT-0.6B-v3" : null;

    renderRoute("/transcription");
    await openNewDiarization();

    expect(screen.getByRole("combobox", { name: "ASR model" })).toHaveValue(
      "Parakeet-TDT-0.6B-v3",
    );
    // The loaded Whisper is not swapped in for the user's pick.
    expect(screen.getByText("Not loaded")).toBeInTheDocument();
  });

  it("stores the dialog's model choices per stack role", async () => {
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Nemotron-3-Diarization", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Parakeet-TDT-0.6B-v3", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
    ];
    baseProps.onPickRoleModel = vi.fn();

    renderRoute("/transcription");
    await openNewDiarization();

    fireEvent.change(screen.getByRole("combobox", { name: "Diarization model" }), {
      target: { value: "Nemotron-3-Diarization" },
    });
    fireEvent.change(screen.getByRole("combobox", { name: "ASR model" }), {
      target: { value: "Parakeet-TDT-0.6B-v3" },
    });

    expect(baseProps.onPickRoleModel).toHaveBeenCalledWith(
      "diarization",
      "Nemotron-3-Diarization",
    );
    expect(baseProps.onPickRoleModel).toHaveBeenCalledWith(
      "diarization-asr",
      "Parakeet-TDT-0.6B-v3",
    );
    // The transcription page's own ASR choice is left alone.
    expect(baseProps.onSelect).not.toHaveBeenCalled();
  });

  it("makes a model loaded from the diarization models dialog its role's pick", async () => {
    hookMocks.useRouteModelSelection.mockImplementation(
      useOpenableRouteModelSelection,
    );
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Parakeet-TDT-0.6B-v3", "downloaded"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
    ];
    baseProps.onLoadForRole = vi.fn();

    renderRoute("/transcription");
    await openNewDiarization();
    fireEvent.click(
      screen.getByRole("button", { name: "Change diarization models" }),
    );
    fireEvent.click(
      await screen.findByRole("button", { name: "Load mocked model" }),
    );

    expect(baseProps.onLoadForRole).toHaveBeenCalledWith(
      "Parakeet-TDT-0.6B-v3",
      "diarization-asr",
    );
    expect(baseProps.onLoad).not.toHaveBeenCalled();
  });

  it("shows no bulk load action before the diarization stack is ready", async () => {
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "downloaded"),
      stackModel("Whisper-Large-v3-Turbo", "not_downloaded"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "downloaded"),
    ];
    baseProps.selectedModel = "diar_streaming_sortformer_4spk-v2.1";

    renderRoute("/transcription");
    await openNewDiarization();

    expect(screen.getByText("Not loaded")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Load Models" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Unload Models" }),
    ).not.toBeInTheDocument();
    expect(baseProps.onLoad).not.toHaveBeenCalled();
    expect(baseProps.onDownload).not.toHaveBeenCalled();
    expect(baseProps.onUnload).not.toHaveBeenCalled();
  });

  it("opens the configured diarization models from the new diarization readiness panel", async () => {
    hookMocks.useRouteModelSelection.mockImplementation(
      useOpenableRouteModelSelection,
    );
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "downloaded"),
      stackModel("Whisper-Large-v3-Turbo", "not_downloaded"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "downloaded"),
    ];
    baseProps.selectedModel = "diar_streaming_sortformer_4spk-v2.1";

    renderRoute("/transcription");
    await openNewDiarization();
    expect(screen.queryByTestId("route-model-modal")).not.toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: "Change diarization models" }),
    );

    const modelModal = await screen.findByTestId("route-model-modal");
    expect(modelModal).toHaveTextContent("Diarization models");
    expect(modelModal.getAttribute("data-models")).toBe(
      "diar_streaming_sortformer_4spk-v2.1,Whisper-Large-v3-Turbo,Qwen3-ForcedAligner-0.6B,Qwen3.5-4B",
    );
    expect(modelModal.getAttribute("data-sections")).toBe(
      "Diarization,ASR,Forced Aligner,Summary",
    );
    expect(baseProps.onError).not.toHaveBeenCalled();
  });

  it("offers Granite Speech 4.1 Plus as a diarization ASR model in order", async () => {
    hookMocks.useRouteModelSelection.mockImplementation(
      useOpenableRouteModelSelection,
    );
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Granite-Speech-5.0-2B-GGUF", "downloaded"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "ready"),
      stackModel("Granite-Speech-4.1-2B-Plus", "ready"),
    ];
    baseProps.selectedModel = "diar_streaming_sortformer_4spk-v2.1";

    renderRoute("/transcription");
    await openNewDiarization();
    expect(screen.getByText("Diarization stack")).toBeInTheDocument();
    expect(screen.getByText("Loaded")).toBeInTheDocument();
    // Sorted with the other ASR models, ahead of Granite Speech 5.0.
    const asrOptions = Array.from(
      (screen.getByRole("combobox", { name: "ASR model" }) as HTMLSelectElement)
        .options,
    ).map((option) => option.value);
    expect(asrOptions).toEqual([
      "Granite-Speech-4.1-2B-Plus",
      "Granite-Speech-5.0-2B-GGUF",
      "Whisper-Large-v3-Turbo",
    ]);

    fireEvent.click(
      screen.getByRole("button", { name: "Change diarization models" }),
    );

    const modelModal = await screen.findByTestId("route-model-modal");
    expect(modelModal.getAttribute("data-models")).toContain(
      "Granite-Speech-4.1-2B-Plus",
    );
    expect(modelModal.getAttribute("data-models")).toContain(
      "diar_streaming_sortformer_4spk-v2.1",
    );
    expect(modelModal.getAttribute("data-sections")).toBe(
      "Diarization,ASR,Forced Aligner,Summary",
    );
  });

  it("shows unload only after the full diarization stack is ready", async () => {
    renderRoute("/transcription");
    await openNewDiarization();

    expect(screen.getByText("Loaded")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Load Models" }),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Unload Models" }));

    // The diarization stack only: the ready transcription model stays.
    expect(baseProps.onUnload).toHaveBeenCalledTimes(4);
    expect(baseProps.onUnload).toHaveBeenCalledWith(
      "diar_streaming_sortformer_4spk-v2.1",
    );
    expect(baseProps.onUnload).toHaveBeenCalledWith("Whisper-Large-v3-Turbo");
    expect(baseProps.onUnload).toHaveBeenCalledWith("Qwen3-ForcedAligner-0.6B");
    expect(baseProps.onUnload).toHaveBeenCalledWith("Qwen3.5-4B");
  });

  it("shows a loading readiness state while diarization models are loading", async () => {
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "loading"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "ready"),
    ];
    baseProps.selectedModel = "diar_streaming_sortformer_4spk-v2.1";

    renderRoute("/transcription");
    await openNewDiarization();

    expect(screen.getByText("Loading")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Unload Models" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Load Models" }),
    ).not.toBeInTheDocument();
  });

  it("creates speaker-attributed ASR from the combined modal", async () => {
    baseProps.models = [
      {
        variant: "Parakeet-TDT-0.6B-v3",
        route_capabilities: caps({
          openai_audio_transcriptions: true,
          speech_to_text_jobs: true,
          diarization_pipeline_asr: true,
        }),
        status: "ready",
        local_path: "/models/parakeet",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "diar_streaming_sortformer_4spk-v2.1",
        route_capabilities: caps({ diarization_records: true }),
        status: "downloaded",
        local_path: "/models/diar",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Whisper-Large-v3-Turbo",
        route_capabilities: caps({
          openai_audio_transcriptions: true,
          speech_to_text_jobs: true,
          diarization_pipeline_asr: true,
        }),
        status: "not_downloaded",
        local_path: "/models/whisper",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Qwen3-ForcedAligner-0.6B",
        route_capabilities: caps({ forced_alignment: true }),
        status: "not_downloaded",
        local_path: "/models/aligner",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Qwen3.5-4B",
        route_capabilities: caps({ openai_chat_completions: true, voice_realtime_text_model: true }),
        status: "ready",
        local_path: "/models/qwen",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
      {
        variant: "Granite-Speech-4.1-2B-Plus",
        route_capabilities: caps({
          openai_audio_transcriptions: true,
          speech_to_text_jobs: true,
          diarization_pipeline_asr: true,
          speaker_attributed_asr: true,
        }),
        status: "ready",
        local_path: "/models/granite",
        size_bytes: null,
        download_progress: null,
        error_message: null,
      },
    ];

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    fireEvent.click(
      await screen.findByRole("radio", { name: "Speaker Attributed ASR" }),
    );

    await screen.findByRole("heading", { name: "New speaker-attributed ASR" });
    expect(screen.getByText("SAA model")).toBeInTheDocument();
    expect(screen.getByText("Expected speakers")).toBeInTheDocument();
    expect(screen.queryByText("Include timestamps")).not.toBeInTheDocument();
    expect(screen.queryByText("Stream results")).not.toBeInTheDocument();

    const uploadButtons = screen.getAllByRole("button", {
      name: "Upload audio file",
    });
    const activeUploadButton = uploadButtons[uploadButtons.length - 1];
    const fileInput = activeUploadButton?.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [
          new File(["audio"], "granite-meeting.wav", { type: "audio/wav" }),
        ],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createSpeakerAttributedAsrRecord).toHaveBeenCalledTimes(1),
    );
    const request = apiMocks.createSpeakerAttributedAsrRecord.mock.calls[0]?.[0];
    expect(request).toEqual(
      expect.objectContaining({
        audio_filename: "granite-meeting.wav",
        model_id: "Granite-Speech-4.1-2B-Plus",
        min_speakers: 2,
      }),
    );
    expect(apiMocks.createDiarizationRecord).not.toHaveBeenCalled();
    expect(apiMocks.createTranscriptionRecordStream).not.toHaveBeenCalled();
  });

  it("explains why Granite Speech 5.0 is not a speaker-attributed model", async () => {
    hookMocks.useRouteModelSelection.mockImplementation(
      useOpenableRouteModelSelection,
    );
    baseProps.models = [
      stackModel("Granite-Speech-4.1-2B-Plus", "downloaded"),
      stackModel("Granite-Speech-5.0-2B-GGUF", "ready"),
    ];

    renderRoute("/transcription");
    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );
    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    fireEvent.click(
      await screen.findByRole("radio", { name: "Speaker Attributed ASR" }),
    );
    await screen.findByRole("heading", { name: "New speaker-attributed ASR" });

    expect(
      screen.getByText(/has no speaker attribution\. For speakers with it, use Diarization/),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Change SAA model" }));
    const modelModal = await screen.findByTestId("route-model-modal");
    expect(modelModal.getAttribute("data-models")).toContain(
      "Granite-Speech-4.1-2B-Plus",
    );
    expect(modelModal.getAttribute("data-models")).not.toContain(
      "Granite-Speech-5.0-2B-GGUF",
    );
  });

  it("offers Nemotron 3.5 Transcribe for speaker attribution but not as the diarization ASR", async () => {
    hookMocks.useRouteModelSelection.mockImplementation(
      useOpenableRouteModelSelection,
    );
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "ready"),
      stackModel("Granite-Speech-4.1-2B-Plus", "downloaded"),
      stackModel("Nemotron-3.5-Transcribe-30B-A4B-FP8", "ready"),
    ];

    renderRoute("/transcription");
    await openNewDiarization();
    const asrOptions = Array.from(
      (screen.getByRole("combobox", { name: "ASR model" }) as HTMLSelectElement)
        .options,
    ).map((option) => option.value);
    expect(asrOptions).toEqual([
      "Granite-Speech-4.1-2B-Plus",
      "Whisper-Large-v3-Turbo",
    ]);

    fireEvent.click(
      await screen.findByRole("radio", { name: "Speaker Attributed ASR" }),
    );
    await screen.findByRole("heading", { name: "New speaker-attributed ASR" });
    // Loaded, it is the pick over a Granite that is only downloaded.
    expect(
      screen.getByText(getModelDisplayName("Nemotron-3.5-Transcribe-30B-A4B-FP8")),
    ).toBeInTheDocument();
    expect(screen.getByText("Loaded")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Change SAA model" }));
    const modelModal = await screen.findByTestId("route-model-modal");
    expect(modelModal.getAttribute("data-models")).toContain(
      "Granite-Speech-4.1-2B-Plus",
    );
    expect(modelModal.getAttribute("data-models")).toContain(
      "Nemotron-3.5-Transcribe-30B-A4B-FP8",
    );
  });

  it("offers a single-model diarizer only by its capability, and never as the default", async () => {
    const transcribe = "Nemotron-3.5-Transcribe-30B-A4B-FP8";
    hookMocks.useRouteModelSelection.mockImplementation(
      useOpenableRouteModelSelection,
    );
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "downloaded"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "ready"),
      stackModel("Granite-Speech-4.1-2B-Plus", "ready"),
      stackModel(transcribe, "ready"),
    ];
    baseProps.onPickRoleModel = vi.fn();

    renderRoute("/transcription");
    await openNewDiarization();

    const picker = screen.getByRole("combobox", {
      name: "Diarization model",
    }) as HTMLSelectElement;
    // Loaded, the single model still waits to be picked: Sortformer, only
    // on disk, stays the default.
    expect(picker).toHaveValue("diar_streaming_sortformer_4spk-v2.1");
    expect(Array.from(picker.options).map((option) => option.value)).toEqual([
      "diar_streaming_sortformer_4spk-v2.1",
      transcribe,
    ]);
    expect(
      Array.from(picker.querySelectorAll("optgroup")).map((group) => group.label),
    ).toEqual([
      "Diarization pipeline",
      "Single model (transcribes, tags speakers and times words itself)",
    ]);
    expect(screen.getByRole("combobox", { name: "ASR model" })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Aligner" })).toBeInTheDocument();
    expect(screen.getByLabelText("Min speech (ms)")).toBeInTheDocument();

    fireEvent.change(picker, { target: { value: transcribe } });
    expect(baseProps.onPickRoleModel).toHaveBeenCalledWith("diarization", transcribe);

    fireEvent.click(
      screen.getByRole("button", { name: "Change diarization models" }),
    );
    const modelModal = await screen.findByTestId("route-model-modal");
    expect(modelModal.getAttribute("data-sections")).toBe(
      "Diarization,Single model,ASR,Forced Aligner,Summary",
    );
  });

  it("diarizes with a picked single model alone", async () => {
    const transcribe = "Nemotron-3.5-Transcribe-30B-A4B-FP8";
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      // Not loaded: the pipeline would be blocked, the single model is not.
      stackModel("Qwen3-ForcedAligner-0.6B", "downloaded"),
      stackModel("Qwen3.5-4B", "ready"),
      stackModel(transcribe, "ready"),
    ];
    baseProps.rolePickFor = (role) => (role === "diarization" ? transcribe : null);

    renderRoute("/transcription");
    await openNewDiarization();

    expect(
      screen.getByRole("combobox", { name: "Diarization model" }),
    ).toHaveValue(transcribe);
    expect(
      screen.getByText(/^Transcribes, tags speakers and times words itself/),
    ).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "ASR model" })).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Aligner" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Min speech (ms)")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Max speakers")).toBeInTheDocument();
    expect(screen.getByText("Loaded")).toBeInTheDocument();

    // The stack is the model (and the summary model) alone.
    fireEvent.click(screen.getByRole("button", { name: "Unload Models" }));
    expect(baseProps.onUnload).toHaveBeenCalledTimes(2);
    expect(baseProps.onUnload).toHaveBeenCalledWith(transcribe);
    expect(baseProps.onUnload).toHaveBeenCalledWith("Qwen3.5-4B");

    const uploadButtons = screen.getAllByRole("button", {
      name: "Upload audio file",
    });
    const fileInput = uploadButtons[uploadButtons.length - 1]?.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "meeting.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createDiarizationRecord).toHaveBeenCalledTimes(1),
    );
    const request = apiMocks.createDiarizationRecord.mock.calls[0]?.[0];
    expect(request).toEqual(
      expect.objectContaining({
        audio_filename: "meeting.wav",
        model_id: transcribe,
        llm_model_id: "Qwen3.5-4B",
        min_speakers: 1,
        max_speakers: 4,
      }),
    );
    expect(request).not.toHaveProperty("asr_model_id");
    expect(request).not.toHaveProperty("aligner_model_id");
    expect(request).not.toHaveProperty("min_speech_duration_ms");
    expect(request).not.toHaveProperty("min_silence_duration_ms");
    expect(baseProps.onError).not.toHaveBeenCalled();
  });

  it("keeps the pipeline request when a single model is offered but not picked", async () => {
    baseProps.models = [
      stackModel("diar_streaming_sortformer_4spk-v2.1", "ready"),
      stackModel("Whisper-Large-v3-Turbo", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "ready"),
      stackModel("Qwen3.5-4B", "ready"),
      stackModel("Nemotron-3.5-Transcribe-30B-A4B-FP8", "ready"),
    ];

    renderRoute("/transcription");
    await openNewDiarization();

    const uploadButtons = screen.getAllByRole("button", {
      name: "Upload audio file",
    });
    const fileInput = uploadButtons[uploadButtons.length - 1]?.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "meeting.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createDiarizationRecord).toHaveBeenCalledWith(
        expect.objectContaining({
          model_id: "diar_streaming_sortformer_4spk-v2.1",
          asr_model_id: "Whisper-Large-v3-Turbo",
          aligner_model_id: "Qwen3-ForcedAligner-0.6B",
          min_speech_duration_ms: 240,
          min_silence_duration_ms: 200,
        }),
        expect.anything(),
      ),
    );
  });

  it("times words with a native-timestamp model without an aligner", async () => {
    const transcribe = "Nemotron-3.5-Transcribe-30B-A4B-FP8";
    baseProps.models = [
      stackModel(transcribe, "ready"),
      // On disk but not loaded: a model that times words never asks for it.
      stackModel("Qwen3-ForcedAligner-0.6B", "downloaded"),
      stackModel("Qwen3.5-4B", "ready"),
    ];
    baseProps.selectedModel = transcribe;
    hookMocks.useRouteModelSelection.mockReturnValue({
      routeModels: baseProps.models,
      resolvedSelectedModel: transcribe,
      selectedModelReady: true,
      isModelModalOpen: false,
      intentVariant: null,
      closeModelModal: vi.fn(),
      openModelManager: vi.fn(),
      requestModel: vi.fn(),
      handleModelSelect: vi.fn(),
      modelOptions: [],
    });
    apiMocks.createTranscriptionRecord.mockResolvedValueOnce({
      id: "txr-native-1",
      created_at: 1,
      model_id: transcribe,
      aligner_model_id: null,
      language: "English",
      processing_status: "pending",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "clip.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription");
    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );
    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    await screen.findByRole("heading", { name: "New transcript" });

    fireEvent.click(screen.getByRole("switch", { name: /Stream results/i }));
    const timestampToggle = screen.getByRole("switch", {
      name: /Include timestamps/i,
    });
    fireEvent.click(timestampToggle);

    expect(timestampToggle).toBeChecked();
    expect(screen.getByText(/This model times words itself/)).toBeInTheDocument();
    expect(screen.queryByText("Timestamp aligner")).not.toBeInTheDocument();
    expect(baseProps.onError).not.toHaveBeenCalled();

    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "clip.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.createTranscriptionRecord).toHaveBeenCalledTimes(1),
    );
    const request = apiMocks.createTranscriptionRecord.mock.calls[0]?.[0];
    expect(request).toEqual(
      expect.objectContaining({ model_id: transcribe, include_timestamps: true }),
    );
    expect(request.aligner_model_id).toBeUndefined();
    expect(baseProps.onError).not.toHaveBeenCalled();
  });

  it("still asks for a loaded aligner before timestamps from other models", async () => {
    baseProps.models = [
      stackModel("Parakeet-TDT-0.6B-v3", "ready"),
      stackModel("Qwen3-ForcedAligner-0.6B", "downloaded"),
      stackModel("Qwen3.5-4B", "ready"),
    ];

    renderRoute("/transcription");
    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );
    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    await screen.findByRole("heading", { name: "New transcript" });

    fireEvent.click(screen.getByRole("switch", { name: /Stream results/i }));
    const timestampToggle = screen.getByRole("switch", {
      name: /Include timestamps/i,
    });
    fireEvent.click(timestampToggle);

    expect(timestampToggle).not.toBeChecked();
    expect(baseProps.onError).toHaveBeenCalledWith(
      "Load the timestamp aligner model to enable timestamps.",
    );
    expect(
      screen.getByText("Load the timestamp aligner model to include timestamps."),
    ).toBeInTheDocument();
    expect(screen.queryByText(/This model times words itself/)).not.toBeInTheDocument();
  });

  it("shows streamed transcript deltas on the detail page while processing", async () => {
    let streamCallbacks:
      | {
          onStart?: () => void;
          onDelta?: (delta: string) => void;
          onProgress?: (progress: {
            phase: "chunk_started" | "chunk_finished";
            current_chunk: number;
            total_chunks: number;
            processed_audio_secs: number;
            total_audio_secs: number;
            percent: number;
          }) => void;
          onFinal?: (record: unknown) => void;
        }
      | undefined;

    apiMocks.createTranscriptionRecordStream.mockImplementationOnce(
      (_request, callbacks) => {
        streamCallbacks = callbacks;
        callbacks.onCreated?.({
          id: "txr-stream-1",
          created_at: 1,
          model_id: "Parakeet-TDT-0.6B-v3",
          aligner_model_id: null,
          language: "English",
          processing_status: "pending",
          processing_error: null,
          duration_secs: null,
          processing_time_ms: 0,
          rtf: null,
          audio_mime_type: "audio/wav",
          audio_filename: "streamed.wav",
          transcription: "",
          segments: [],
          words: [],
          summary_status: "not_requested",
          summary_model_id: null,
          summary_text: null,
          summary_error: null,
          summary_updated_at: null,
        });
        return new AbortController();
      },
    );
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "txr-stream-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "processing",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "streamed.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "streamed.wav", { type: "audio/wav" })],
      },
    });

    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();

    await act(async () => {
      streamCallbacks?.onStart?.();
      streamCallbacks?.onProgress?.({
        phase: "chunk_finished",
        current_chunk: 1,
        total_chunks: 3,
        processed_audio_secs: 4,
        total_audio_secs: 12,
        percent: 33,
      });
      streamCallbacks?.onDelta?.("Hello ");
      streamCallbacks?.onDelta?.("world");
    });

    expect(screen.getByText("Transcribing audio")).toBeInTheDocument();
    expect(screen.getByText("33%")).toBeInTheDocument();
    expect(screen.queryByText("Chunk 1 of 3")).not.toBeInTheDocument();
    expect(
      screen.getByRole("progressbar", { name: "ASR processing progress" }),
    ).toHaveAttribute("aria-valuenow", "33");
    expect(screen.getByText("Hello world")).toBeInTheDocument();
  });

  it("reconciles a streamed failure with the persisted record", async () => {
    const createdRecord = {
      id: "txr-stream-failed-1",
      created_at: 1,
      model_id: "Qwen3-ASR-0.6B",
      aligner_model_id: null,
      language: "English",
      processing_status: "pending" as const,
      processing_error: null,
      duration_secs: 3.6,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "fox.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested" as const,
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    };
    let streamCallbacks:
      | {
          onError?: (message: string) => void;
          onDone?: () => void;
        }
      | undefined;

    apiMocks.createTranscriptionRecordStream.mockImplementationOnce(
      (_request, callbacks) => {
        streamCallbacks = callbacks;
        callbacks.onCreated?.(createdRecord);
        return new AbortController();
      },
    );
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      ...createdRecord,
      processing_status: "processing",
    });

    renderRoute("/transcription");
    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );
    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));
    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement;
    fireEvent.change(fileInput, {
      target: {
        files: [new File(["audio"], "fox.wav", { type: "audio/wav" })],
      },
    });
    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();

    apiMocks.getTranscriptionRecord.mockResolvedValue({
      ...createdRecord,
      processing_status: "failed",
      processing_error: "Metal command buffer ran out of memory",
    });
    await act(async () => {
      streamCallbacks?.onError?.("Metal command buffer ran out of memory");
      streamCallbacks?.onDone?.();
    });

    expect(
      await screen.findByText("Metal command buffer ran out of memory"),
    ).toBeInTheDocument();
    await waitFor(() =>
      expect(apiMocks.getTranscriptionRecord).toHaveBeenCalledWith(
        "txr-stream-failed-1",
      ),
    );
  });

  it("keeps progress delivered in the same stream batch as the created event", async () => {
    const createdRecord = {
      id: "txr-early-progress-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "pending" as const,
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "early-progress.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested" as const,
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    };

    apiMocks.createTranscriptionRecordStream.mockImplementationOnce(
      (_request, callbacks) => {
        callbacks.onCreated?.(createdRecord);
        callbacks.onProgress?.({
          phase: "chunk_finished",
          current_chunk: 2,
          total_chunks: 4,
          processed_audio_secs: 8,
          total_audio_secs: 16,
          percent: 50,
        });
        return new AbortController();
      },
    );
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      ...createdRecord,
      processing_status: "processing",
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [
          new File(["audio"], "early-progress.wav", { type: "audio/wav" }),
        ],
      },
    });

    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Transcribing audio")).toBeInTheDocument();
    expect(screen.getByText("50%")).toBeInTheDocument();
    expect(screen.queryByText("Chunk 2 of 4")).not.toBeInTheDocument();
    expect(
      screen.getByRole("progressbar", { name: "ASR processing progress" }),
    ).toHaveAttribute("aria-valuenow", "50");
  });

  it("refreshes transcription history after creating a record", async () => {
    apiMocks.listTranscriptionRecords
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          id: "txr-created-1",
          created_at: 1,
          audio_filename: "clip.wav",
          duration_secs: null,
          processing_status: "pending",
          processing_error: null,
          transcription_preview: "",
          summary_status: "not_requested",
          summary_preview: null,
        },
      ]);
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "txr-created-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "processing",
      processing_error: null,
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "clip.wav",
      transcription: "",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalledTimes(1),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    const fileInput = document.querySelector(
      'input[type="file"]',
    ) as HTMLInputElement | null;
    expect(fileInput).not.toBeNull();

    fireEvent.change(fileInput!, {
      target: {
        files: [new File(["audio"], "clip.wav", { type: "audio/wav" })],
      },
    });

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalledTimes(2),
    );
    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();

    fireEvent.click(
      within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("link", { name: "Transcription" }),
    );

    expect(await screen.findByText("clip.wav")).toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: "No transcripts yet" }),
    ).not.toBeInTheDocument();
  });

  it("accepts drag and drop on the upload area", async () => {
    renderRoute("/transcription");

    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalled(),
    );

    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    const uploadArea = await screen.findByRole("button", {
      name: "Upload audio file",
    });
    const file = new File(["audio"], "dragged-clip.wav", {
      type: "audio/wav",
    });

    fireEvent.dragOver(uploadArea, {
      dataTransfer: { files: [file] },
    });
    fireEvent.drop(uploadArea, {
      dataTransfer: { files: [file] },
    });

    await waitFor(() =>
      expect(apiMocks.createTranscriptionRecordStream).toHaveBeenCalledWith(
        expect.objectContaining({
          audio_file: file,
          audio_filename: "dragged-clip.wav",
        }),
        expect.any(Object),
      ),
    );
  });

  it("loads an existing record directly from /transcription/:id", async () => {
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "txr-route-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "ready",
      processing_error: null,
      duration_secs: 4,
      processing_time_ms: 120,
      rtf: 0.5,
      audio_mime_type: "audio/wav",
      audio_filename: "meeting.wav",
      transcription: "Hello there.",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription/txr-route-1");

    await waitFor(() =>
      expect(apiMocks.getTranscriptionRecord).toHaveBeenCalledWith(
        "txr-route-1",
      ),
    );

    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "meeting.wav" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Hello there.")).toBeInTheDocument();
    expect(
      within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("link", { name: "Transcription" }),
    ).toBeInTheDocument();
    expect(screen.queryByText(/^Ready$/)).not.toBeInTheDocument();
    expect(screen.getByTestId("transcription-review-player")).toHaveClass(
      "fixed",
    );
  });

  it("offers New transcript on a record page", async () => {
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "txr-route-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "ready",
      processing_error: null,
      duration_secs: 4,
      processing_time_ms: 120,
      rtf: 0.5,
      audio_mime_type: "audio/wav",
      audio_filename: "meeting.wav",
      transcription: "Hello there.",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription/txr-route-1");

    await screen.findByRole("heading", { name: "meeting.wav" });
    fireEvent.click(screen.getByRole("button", { name: /New transcript/i }));

    expect(
      await screen.findByRole("heading", { name: "New transcript" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("switch", { name: /Stream results/i }),
    ).toBeInTheDocument();
  });

  it("shows SAA chunk progress on direct speaker-attributed routes", async () => {
    apiMocks.getSpeakerAttributedAsrRecord.mockResolvedValue({
      id: "saa-progress-1",
      created_at: 1,
      kind: "speaker_attributed_asr",
      transcription_mode: "speaker_attributed_asr",
      model_id: "Granite-Speech-4.1-2B-Plus",
      aligner_model_id: null,
      language: "English",
      processing_status: "processing",
      processing_error: null,
      processing_progress: {
        phase: "chunk_finished",
        current_chunk: 2,
        total_chunks: 7,
        processed_audio_secs: 480,
        total_audio_secs: 1556.5,
        percent: 31,
      },
      duration_secs: null,
      processing_time_ms: 0,
      rtf: null,
      audio_mime_type: "audio/wav",
      audio_filename: "long-saa.wav",
      transcription: "",
      segments: [],
      words: [],
      speaker_attributed_text: null,
      speaker_turns: [],
      saa_status: "not_requested",
      saa_warnings: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    render(
      renderRouteElement("/transcription/saa-progress-1", {
        ...baseProps,
        speechTextMode: "speaker_attributed_asr",
      }),
    );

    await waitFor(() =>
      expect(apiMocks.getSpeakerAttributedAsrRecord).toHaveBeenCalledWith(
        "saa-progress-1",
      ),
    );

    expect(
      await screen.findByRole("navigation", { name: "Breadcrumb" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Transcribing audio")).toBeInTheDocument();
    expect(screen.getByText("31%")).toBeInTheDocument();
    expect(
      screen.getByRole("progressbar", { name: "ASR processing progress" }),
    ).toHaveAttribute("aria-valuenow", "31");
    expect(
      within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("link", { name: "Transcription" }),
    ).toBeInTheDocument();
  });

  it("surfaces SAA quality warnings on completed speaker-attributed routes", async () => {
    apiMocks.getSpeakerAttributedAsrRecord.mockResolvedValue({
      id: "saa-warning-1",
      created_at: 1,
      kind: "speaker_attributed_asr",
      transcription_mode: "speaker_attributed_asr",
      model_id: "Granite-Speech-4.1-2B-Plus",
      aligner_model_id: null,
      language: "English",
      processing_status: "ready",
      processing_error: null,
      processing_progress: null,
      duration_secs: 1556.5,
      processing_time_ms: 240000,
      rtf: 0.15,
      audio_mime_type: "audio/wav",
      audio_filename: "long-saa.wav",
      transcription: "[Speaker 1]: hello [Speaker 2]: hi back",
      segments: [],
      words: [],
      speaker_attributed_text: "[Speaker 1]: hello [Speaker 2]: hi back",
      speaker_turns: [
        {
          speaker: "Speaker 1",
          text: "hello",
          start: null,
          end: null,
        },
        {
          speaker: "Speaker 2",
          text: "hi back",
          start: null,
          end: null,
        },
      ],
      saa_status: "warning",
      saa_warnings: [
        "Granite SAA processed long audio in 7 chunks.",
        "Speaker label continuity across chunks is best-effort.",
      ],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    render(
      renderRouteElement("/transcription/saa-warning-1", {
        ...baseProps,
        speechTextMode: "speaker_attributed_asr",
      }),
    );

    await waitFor(() =>
      expect(apiMocks.getSpeakerAttributedAsrRecord).toHaveBeenCalledWith(
        "saa-warning-1",
      ),
    );

    expect(
      await screen.findByRole("heading", { name: "long-saa.wav" }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Granite SAA processed long audio in 7 chunks/),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Speaker label continuity across chunks is best-effort/),
    ).toBeInTheDocument();
    expect(document.body).toHaveTextContent("hello");
    expect(document.body).toHaveTextContent("hi back");
  });

  it("confirms deletion before removing a transcription record", async () => {
    apiMocks.listTranscriptionRecords
      .mockResolvedValueOnce([
        {
          id: "txr-delete-1",
          created_at: 1,
          audio_filename: "meeting.wav",
          duration_secs: 4,
          processing_status: "ready",
          processing_error: null,
          transcription_preview: "Hello there.",
          summary_status: "not_requested",
          summary_preview: null,
        },
      ])
      .mockResolvedValueOnce([]);
    apiMocks.getTranscriptionRecord.mockResolvedValue({
      id: "txr-delete-1",
      created_at: 1,
      model_id: "Parakeet-TDT-0.6B-v3",
      aligner_model_id: null,
      language: "English",
      processing_status: "ready",
      processing_error: null,
      duration_secs: 4,
      processing_time_ms: 120,
      rtf: 0.5,
      audio_mime_type: "audio/wav",
      audio_filename: "meeting.wav",
      transcription: "Hello there.",
      segments: [],
      words: [],
      summary_status: "not_requested",
      summary_model_id: null,
      summary_text: null,
      summary_error: null,
      summary_updated_at: null,
    });

    renderRoute("/transcription/txr-delete-1");

    expect(
      await screen.findByRole("heading", { name: "meeting.wav" }),
    ).toBeInTheDocument();

    const recordMenu = await screen.findByRole("button", {
      name: /^More actions for /,
    });
    fireEvent.pointerDown(recordMenu, { button: 0, ctrlKey: false });
    fireEvent.click(recordMenu);
    fireEvent.click(await screen.findByRole("menuitem", { name: /^Delete$/i }));

    expect(
      await screen.findByText(
        /This permanently removes the saved audio and transcript from history\./i,
      ),
    ).toBeInTheDocument();
    expect(screen.getAllByText("meeting.wav").length).toBeGreaterThan(0);
    expect(apiMocks.deleteTranscriptionRecord).not.toHaveBeenCalled();

    fireEvent.click(
      screen.getByRole("button", { name: "Delete transcription" }),
    );

    await waitFor(() =>
      expect(apiMocks.deleteTranscriptionRecord).toHaveBeenCalledWith(
        "txr-delete-1",
      ),
    );
    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalledTimes(2),
    );

    expect(
      await screen.findByRole("heading", { name: "Transcription" }),
    ).toBeInTheDocument();
    expect(
      screen.queryByLabelText("Open transcription meeting.wav"),
    ).not.toBeInTheDocument();
  });

  it("confirms deletion from the history menu and refreshes the table", async () => {
    apiMocks.listTranscriptionRecords
      .mockResolvedValueOnce([
        {
          id: "txr-history-delete-1",
          created_at: 1,
          model_id: "Parakeet-TDT-0.6B-v3",
          language: "English",
          duration_secs: 4,
          processing_status: "ready",
          processing_error: null,
          processing_time_ms: 120,
          rtf: 0.5,
          audio_mime_type: "audio/wav",
          audio_filename: "meeting.wav",
          transcription_preview: "Hello there.",
          transcription_chars: 12,
          summary_status: "not_requested",
          summary_preview: null,
          summary_chars: 0,
        },
      ])
      .mockResolvedValueOnce([]);

    renderRoute("/transcription");

    expect(await screen.findByText("meeting.wav")).toBeInTheDocument();

    fireEvent.pointerDown(
      screen.getByRole("button", { name: /More actions for meeting\.wav/i }),
      { button: 0, ctrlKey: false },
    );
    fireEvent.click(await screen.findByRole("menuitem", { name: /^Delete$/i }));

    expect(
      await screen.findByText(
        /This permanently removes the saved audio and transcript from history\./i,
      ),
    ).toBeInTheDocument();
    expect(apiMocks.deleteTranscriptionRecord).not.toHaveBeenCalled();

    fireEvent.click(
      screen.getByRole("button", { name: "Delete transcription" }),
    );

    await waitFor(() =>
      expect(apiMocks.deleteTranscriptionRecord).toHaveBeenCalledWith(
        "txr-history-delete-1",
      ),
    );
    await waitFor(() =>
      expect(apiMocks.listTranscriptionRecords).toHaveBeenCalledTimes(2),
    );

    expect(
      screen.queryByLabelText("Open transcription meeting.wav"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "No transcripts yet" }),
    ).toBeInTheDocument();
  });

  it("opens diarization rows through the merged transcription route mode", async () => {
    apiMocks.listSpeechTextJobPage.mockResolvedValueOnce({
      items: [
        {
          id: "diar-route-1",
          kind: "diarization",
          created_at: 1,
          model_id: "nvidia-sortformer",
          processing_status: "ready",
          processing_error: null,
          duration_secs: 4,
          processing_time_ms: 120,
          rtf: 0.5,
          audio_mime_type: "audio/wav",
          audio_filename: "diar.wav",
          speaker_count: 2,
          corrected_speaker_count: 2,
          transcript_preview: "SPEAKER_00: Hello there.",
          transcript_chars: 23,
          summary_status: "not_requested",
          summary_preview: null,
          summary_chars: 0,
        },
      ],
      pagination: {
        next_cursor: null,
        has_more: false,
        limit: 25,
      },
    });

    renderRoute("/transcription");

    expect(await screen.findByText("diar.wav")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Open diarization diar.wav"));

    await waitFor(() =>
      expect(apiMocks.getTranscriptionRecord).toHaveBeenCalledWith("diar-route-1"),
    );
  });

  it("keeps the current detail view visible while polling in the background", async () => {
    const backgroundRefresh =
      deferredPromise<Awaited<ReturnType<typeof apiMocks.getTranscriptionRecord>>>();
    const intervalCallbacks: Array<() => void> = [];
    const setIntervalSpy = vi
      .spyOn(window, "setInterval")
      .mockImplementation((handler) => {
        if (typeof handler === "function") {
          intervalCallbacks.push(handler);
        }
        return 1 as unknown as ReturnType<typeof window.setInterval>;
      });
    const clearIntervalSpy = vi
      .spyOn(window, "clearInterval")
      .mockImplementation(() => {});

    try {
      apiMocks.getTranscriptionRecord
        .mockResolvedValueOnce({
          id: "txr-polling-1",
          created_at: 1,
          model_id: "Parakeet-TDT-0.6B-v3",
          aligner_model_id: null,
          language: "English",
          processing_status: "processing",
          processing_error: null,
          duration_secs: 4,
          processing_time_ms: 120,
          rtf: 0.5,
          audio_mime_type: "audio/wav",
          audio_filename: "meeting.wav",
          transcription: "",
          segments: [],
          words: [],
          summary_status: "not_requested",
          summary_model_id: null,
          summary_text: null,
          summary_error: null,
          summary_updated_at: null,
        })
        .mockImplementationOnce(() => backgroundRefresh.promise);

      renderRoute("/transcription/txr-polling-1");

      expect(
        await screen.findByRole("heading", { name: "meeting.wav" }),
      ).toBeInTheDocument();
      expect(screen.getByText("Transcription in progress")).toBeInTheDocument();
      expect(screen.queryByText("Loading transcript...")).not.toBeInTheDocument();

      await waitFor(() => expect(setIntervalSpy).toHaveBeenCalled());
      if (intervalCallbacks.length === 0) {
        throw new Error("Expected transcription polling to register an interval.");
      }

      intervalCallbacks.forEach((callback) => callback());

      await waitFor(() =>
        expect(apiMocks.getTranscriptionRecord).toHaveBeenCalledTimes(2),
      );

      expect(screen.getByText("Transcription in progress")).toBeInTheDocument();
      expect(screen.queryByText("Loading transcript...")).not.toBeInTheDocument();

      backgroundRefresh.resolve({
        id: "txr-polling-1",
        created_at: 1,
        model_id: "Parakeet-TDT-0.6B-v3",
        aligner_model_id: null,
        language: "English",
        processing_status: "ready",
        processing_error: null,
        duration_secs: 4,
        processing_time_ms: 120,
        rtf: 0.5,
        audio_mime_type: "audio/wav",
        audio_filename: "meeting.wav",
        transcription: "Hello there.",
        segments: [],
        words: [],
        summary_status: "not_requested",
        summary_model_id: null,
        summary_text: null,
        summary_error: null,
        summary_updated_at: null,
      });

      expect(await screen.findByText("Hello there.")).toBeInTheDocument();
    } finally {
      setIntervalSpy.mockRestore();
      clearIntervalSpy.mockRestore();
    }
  });

  it("shows route-level load errors for missing records", async () => {
    apiMocks.getTranscriptionRecord.mockRejectedValue(
      new Error("Transcription record not found"),
    );

    renderRoute("/transcription/missing");

    await waitFor(() =>
      expect(apiMocks.getTranscriptionRecord).toHaveBeenCalledWith("missing"),
    );

    expect(
      await screen.findByText("Transcription record not found"),
    ).toBeInTheDocument();
  });
});
