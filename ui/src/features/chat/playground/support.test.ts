import { afterEach, describe, expect, it, vi } from "vitest";
import {
  isSameCalendarDay,
  messageDayLabel,
  buildChatThreadMessagePayload,
  chatAudioFormat,
  chatAudioLimitError,
  DEFAULT_THREAD_TITLE,
  defaultThinkingEnabledForModel,
  displayThreadTitle,
  formatClipDuration,
  isQwen35ThinkingModel,
  isQwen38ThinkingModel,
  MAX_CHAT_AUDIO_BYTES,
  MAX_CHAT_RECORDING_SECS,
  parseAssistantContent,
  parseUserMessageDisplayFromContentParts,
  pendingAudioSource,
  readChatImage,
  stoppedReplyContent,
  summarizeChatStats,
  supportsAudioAttachmentsForModel,
  supportsImageAttachmentsForModel,
  stripMarkdown,
  supportsImplicitOpenThinkTagParsing,
  systemPromptForModel,
  threadHasAudioAttachments,
  threadPreviewFromContent,
} from "./support";

describe("chat playground support", () => {
  it("splits assistant reasoning and answer across explicit think tags", () => {
    expect(
      parseAssistantContent("before <think>reasoning</think> after"),
    ).toEqual({
      thinking: "reasoning",
      answer: "before  after",
      hasThink: true,
      hasIncompleteThink: false,
    });
  });

  it("supports implicit open-think parsing for matching models", () => {
    expect(supportsImplicitOpenThinkTagParsing("LFM2.5-1.2B-Thinking-GGUF")).toBe(
      true,
    );
    expect(supportsImplicitOpenThinkTagParsing("Qwen3.5-4B")).toBe(true);
    expect(supportsImplicitOpenThinkTagParsing("Qwen3.8-27B-FP8")).toBe(true);
    expect(supportsImplicitOpenThinkTagParsing("Qwen3.6-35B-A3B-FP8")).toBe(true);
    expect(supportsImplicitOpenThinkTagParsing("Qwen4-35B-A3B-FP8")).toBe(true);
    expect(supportsImplicitOpenThinkTagParsing("LFM2.5-1.2B-Instruct-GGUF")).toBe(
      false,
    );
    expect(supportsImplicitOpenThinkTagParsing("LFM3-1.7B-GGUF")).toBe(true);
    expect(supportsImplicitOpenThinkTagParsing("LFM3-1.7B-Q8_0-GGUF")).toBe(true);
    expect(
      parseAssistantContent("reasoning first</think>final answer", {
        implicitOpenThinkTag: true,
      }),
    ).toEqual({
      thinking: "reasoning first",
      answer: "final answer",
      hasThink: true,
      hasIncompleteThink: false,
    });
  });

  it("uses variant-aware thinking defaults for supported chat models", () => {
    expect(defaultThinkingEnabledForModel("Qwen3-14B-GGUF")).toBe(true);
    expect(defaultThinkingEnabledForModel("Qwen3.5-0.8B")).toBe(false);
    expect(defaultThinkingEnabledForModel("Inkling-2-Mini")).toBe(true);
    // Inkling 2 writes its own opener: its reply never starts inside a block.
    expect(supportsImplicitOpenThinkTagParsing("Inkling-2-Mini")).toBe(false);
    expect(defaultThinkingEnabledForModel("Qwen3.5-2B")).toBe(false);
    expect(defaultThinkingEnabledForModel("Qwen3.5-4B")).toBe(true);
    expect(defaultThinkingEnabledForModel("Qwen3.5-9B")).toBe(true);
    expect(defaultThinkingEnabledForModel("Qwen3.8-27B-FP8")).toBe(true);
    expect(defaultThinkingEnabledForModel("Qwen4-35B-A3B-FP8")).toBe(true);
    expect(defaultThinkingEnabledForModel("LFM2.5-1.2B-thinking-gguf")).toBe(
      true,
    );
    expect(defaultThinkingEnabledForModel("LFM3-1.7B-GGUF")).toBe(true);
  });

  it("uses Qwen3.8 thinking behavior without enabling image input", () => {
    expect(isQwen38ThinkingModel("Qwen3.8-27B-FP8")).toBe(true);
    expect(systemPromptForModel(true)).toBe(
      "You are a helpful assistant.",
    );
    expect(supportsImageAttachmentsForModel("Qwen3.8-27B-FP8")).toBe(false);
  });

  it("uses the neutral system prompt for Qwen3.5 thinking control", () => {
    expect(isQwen35ThinkingModel("Qwen3.5-4B")).toBe(true);
    expect(systemPromptForModel(true)).toBe("You are a helpful assistant.");
    expect(systemPromptForModel(false)).toBe(
      "You are a helpful assistant. Provide only the final answer and do not output <think> tags or internal reasoning.",
    );
  });

  it("recognizes the image-capable chat families", () => {
    expect(supportsImageAttachmentsForModel("Qwen3.5-4B")).toBe(true);
    expect(supportsImageAttachmentsForModel("Inkling-2-Mini")).toBe(true);
    expect(supportsImageAttachmentsForModel("Qwen4-35B-A3B-FP8")).toBe(true);
    expect(supportsImageAttachmentsForModel("Qwen3-14B-GGUF")).toBe(false);
  });

  it("recognizes the chat family that hears, with thinking off by default", () => {
    expect(supportsAudioAttachmentsForModel("SOV-Omni-1-Mini")).toBe(true);
    expect(supportsAudioAttachmentsForModel("sov-omni-1-mini")).toBe(true);
    expect(supportsAudioAttachmentsForModel("SOV-Transcribe-1")).toBe(false);
    expect(supportsAudioAttachmentsForModel("Qwen3.5-4B")).toBe(false);
    expect(supportsAudioAttachmentsForModel(null)).toBe(false);
    // It hears; it does not see.
    expect(supportsImageAttachmentsForModel("SOV-Omni-1-Mini")).toBe(false);
    expect(defaultThinkingEnabledForModel("SOV-Omni-1-Mini")).toBe(false);
    expect(supportsImplicitOpenThinkTagParsing("SOV-Omni-1-Mini")).toBe(false);
  });

  it("puts audio clips before the text as input_audio parts", () => {
    const clip = {
      id: "audio-1",
      label: "call.mp3",
      data: "QUJD",
      format: "mp3",
      byteLength: 3,
      durationSecs: 12,
    };
    const payload = buildChatThreadMessagePayload({
      text: " What is said here? ",
      images: [],
      audioClips: [clip, { ...clip, id: "audio-2", label: "memo.wav", format: "wav" }],
    });
    expect(payload).toEqual({
      content: "What is said here?",
      contentParts: [
        {
          type: "input_audio",
          input_audio: { data: "QUJD", format: "mp3", name: "call.mp3" },
        },
        {
          type: "input_audio",
          input_audio: { data: "QUJD", format: "wav", name: "memo.wav" },
        },
        { type: "text", text: "What is said here?" },
      ],
    });

    // The message as sent shows its clips, playable.
    const message = {
      id: "tmp-user-1",
      thread_id: "t",
      role: "user" as const,
      content: payload.content,
      content_parts: payload.contentParts,
      created_at: 1,
      tokens_generated: null,
      generation_time_ms: null,
    };
    expect(parseUserMessageDisplayFromContentParts(message)).toEqual({
      text: "What is said here?",
      attachments: [
        { kind: "audio", source: "data:audio/mpeg;base64,QUJD", label: "call.mp3" },
        { kind: "audio", source: "data:audio/wav;base64,QUJD", label: "memo.wav" },
      ],
    });
    expect(threadHasAudioAttachments([message])).toBe(true);
    expect(threadHasAudioAttachments([{ ...message, content_parts: null }])).toBe(
      false,
    );

    expect(
      buildChatThreadMessagePayload({ text: "", images: [], audioClips: [clip] })
        .content,
    ).toBe("Attached audio: call.mp3");
    expect(
      buildChatThreadMessagePayload({
        text: "",
        images: [],
        audioClips: [clip, clip],
      }).content,
    ).toBe("Attached 2 audio clips");
  });

  it("names the format of the audio files the server decodes", () => {
    const file = (name: string, type = "") => new File(["a"], name, { type });
    expect(chatAudioFormat(file("a.WAV", "audio/wav"))).toBe("wav");
    expect(chatAudioFormat(file("a.mp3", "audio/mpeg"))).toBe("mp3");
    expect(chatAudioFormat(file("a.m4a", "audio/mp4"))).toBe("m4a");
    expect(chatAudioFormat(file("a.aac"))).toBe("aac");
    expect(chatAudioFormat(file("a.flac"))).toBe("flac");
    expect(chatAudioFormat(file("a.ogg"))).toBe("ogg");
    expect(chatAudioFormat(file("voice", "audio/mpeg"))).toBe("mp3");
    expect(chatAudioFormat(file("a.opus", "audio/opus"))).toBeNull();
    expect(chatAudioFormat(file("a.webm", "audio/webm"))).toBeNull();
    expect(chatAudioFormat(file("a.png", "image/png"))).toBeNull();
  });

  it("enforces the audio clip limits with a message for each", () => {
    const clip = (overrides: Partial<{ byteLength: number; durationSecs: number | null }> = {}) => ({
      label: "clip.mp3",
      byteLength: 1024,
      durationSecs: 60 as number | null,
      ...overrides,
    });
    expect(chatAudioLimitError([], [clip()])).toBeNull();
    expect(chatAudioLimitError(Array(63).fill(clip()), [clip()])).toBeNull();
    expect(chatAudioLimitError(Array(63).fill(clip()), [clip(), clip()])).toBe(
      "A message takes at most 64 audio clips.",
    );

    expect(chatAudioLimitError([], [clip({ durationSecs: 30 * 60 })])).toBeNull();
    expect(chatAudioLimitError([], [clip({ durationSecs: 30 * 60 + 1 })])).toBe(
      "clip.mp3 is longer than 30 minutes. Attach a shorter clip.",
    );
    // A length the browser could not read is left to the server.
    expect(chatAudioLimitError([], [clip({ durationSecs: null })])).toBeNull();

    expect(
      chatAudioLimitError([], [clip({ byteLength: MAX_CHAT_AUDIO_BYTES })]),
    ).toBeNull();
    expect(
      chatAudioLimitError(
        [clip({ byteLength: MAX_CHAT_AUDIO_BYTES })],
        [clip({ byteLength: 1 })],
      ),
    ).toBe(
      "A message's audio clips can total at most 45 MiB. Use a compressed format such as MP3, or a shorter clip.",
    );
    // A recording stopped at its limit still fits as 16 kHz mono WAV.
    expect(44 + MAX_CHAT_RECORDING_SECS * 32_000).toBeLessThanOrEqual(
      MAX_CHAT_AUDIO_BYTES,
    );
  });

  it("formats clip lengths and plays a pending clip from its bytes", () => {
    expect(formatClipDuration(0)).toBe("0:00");
    expect(formatClipDuration(65.4)).toBe("1:05");
    expect(formatClipDuration(3725)).toBe("1:02:05");
    const clip = {
      id: "audio-1",
      label: "memo.m4a",
      data: "QUJD",
      format: "m4a",
      byteLength: 3,
      durationSecs: null,
    };
    expect(pendingAudioSource(clip)).toBe("data:audio/mp4;base64,QUJD");
    expect(pendingAudioSource({ ...clip, previewUrl: "blob:clip" })).toBe(
      "blob:clip",
    );
  });

  it("builds multimodal request content with image parts", () => {
    expect(
      buildChatThreadMessagePayload({
        text: "Describe this",
        images: [
          {
            id: "image-1",
            source: "data:image/png;base64,AAAA",
            label: "example.png",
          },
        ],
      }),
    ).toEqual({
      content: "Describe this",
      contentParts: [
        { type: "text", text: "Describe this" },
        {
          type: "input_image",
          input_image: {
            url: "data:image/png;base64,AAAA",
            name: "example.png",
          },
        },
      ],
    });
  });

  it("summarizes attachment-only prompts for previews and titles", () => {
    expect(
      buildChatThreadMessagePayload({
        text: "   ",
        images: [
          {
            id: "image-1",
            source: "data:image/png;base64,AAAA",
            label: "cat.png",
          },
        ],
      }),
    ).toEqual({
      content: "Attached image: cat.png",
      contentParts: [
        {
          type: "input_image",
          input_image: {
            url: "data:image/png;base64,AAAA",
            name: "cat.png",
          },
        },
      ],
    });
  });

  it("treats no-tag output as final answer when implicit no-tag thinking is disabled", () => {
    expect(
      parseAssistantContent("Plain final answer", {
        implicitOpenThinkTag: true,
        treatNoTagAsThinking: false,
      }),
    ).toEqual({
      thinking: "",
      answer: "Plain final answer",
      hasThink: false,
      hasIncompleteThink: false,
    });
  });

  it("falls back to a default title when cleaned content is empty", () => {
    expect(displayThreadTitle("<think>hidden</think>")).toBe(
      DEFAULT_THREAD_TITLE,
    );
  });

  it("parses user content parts into display text and attachments", () => {
    expect(
      parseUserMessageDisplayFromContentParts({
        id: "message-1",
        thread_id: "thread-1",
        role: "user",
        content: "",
        created_at: Date.now(),
        tokens_generated: null,
        generation_time_ms: null,
        content_parts: [
          { type: "text", text: "Describe this" },
          {
            type: "input_image",
            input_image: {
              url: "https://example.com/example.png",
              name: "example.png",
            },
          },
        ],
      }),
    ).toEqual({
      text: "Describe this",
      attachments: [
        {
          kind: "image",
          source: "https://example.com/example.png",
          label: "example.png",
        },
      ],
    });
  });

  it("resolves relative media URLs to the API origin for desktop-safe rendering", () => {
    const expected = new URL(
      "/v1/media/images/example.png",
      window.location.origin,
    ).toString();

    expect(
      parseUserMessageDisplayFromContentParts({
        id: "message-2",
        thread_id: "thread-2",
        role: "user",
        content: "",
        created_at: Date.now(),
        tokens_generated: null,
        generation_time_ms: null,
        content_parts: [
          {
            type: "input_image",
            input_image: {
              url: "/v1/media/images/example.png",
              name: "example.png",
            },
          },
        ],
      }),
    ).toEqual({
      text: "",
      attachments: [
        {
          kind: "image",
          source: expected,
          label: "example.png",
        },
      ],
    });
  });

  it("parses audio parts into playable clips", () => {
    expect(
      parseUserMessageDisplayFromContentParts({
        id: "message-3",
        thread_id: "thread-3",
        role: "user",
        content: "What is said?",
        created_at: Date.now(),
        tokens_generated: null,
        generation_time_ms: null,
        content_parts: [
          { type: "text", text: "What is said?" },
          {
            type: "input_audio",
            input_audio: { data: "UklGRg==", format: "wav", name: "memo.wav" },
          },
          {
            type: "input_audio",
            input_audio: { data: "SUQz", format: "mp3" },
          },
          { type: "audio_url", audio_url: { url: "data:audio/flac;base64,ZkxhQw==" } },
          // The server never fetches audio, so a remote clip is not played.
          { type: "audio_url", audio_url: "https://example.com/talk.ogg" },
        ],
      }),
    ).toEqual({
      text: "What is said?",
      attachments: [
        {
          kind: "audio",
          source: "data:audio/wav;base64,UklGRg==",
          label: "memo.wav",
        },
        {
          kind: "audio",
          source: "data:audio/mpeg;base64,SUQz",
          label: "Attached audio",
        },
        {
          kind: "audio",
          source: "data:audio/flac;base64,ZkxhQw==",
          label: "Attached audio",
        },
        { kind: "audio", source: null, label: "talk.ogg" },
      ],
    });
  });

  it("reports decode speed and TTFT when the engine measured them", () => {
    expect(
      summarizeChatStats({
        tokens_generated: 41,
        generation_time_ms: 2_000,
        timing: {
          queue_wait_ms: 300,
          prefill_ms: 1_200,
          decode_ms: 380,
          decode_wall_ms: 400,
          decode_tokens: 40,
          ttft_ms: 1_550,
          total_ms: 2_000,
        },
      }),
    ).toEqual({
      tokens: 41,
      totalMs: 2_000,
      tokensPerSecond: 100,
      decodeOnly: true,
      ttftMs: 1_550,
    });
  });

  it("falls back to tokens over total time without decode timing", () => {
    expect(
      summarizeChatStats({ tokens_generated: 48, generation_time_ms: 240 }),
    ).toEqual({
      tokens: 48,
      totalMs: 240,
      tokensPerSecond: 200,
      decodeOnly: false,
      ttftMs: null,
    });
    expect(
      summarizeChatStats({
        tokens_generated: 1,
        generation_time_ms: 0,
        timing: {
          queue_wait_ms: 0,
          prefill_ms: 0,
          decode_ms: 0,
          ttft_ms: null,
          total_ms: 0,
        },
      }),
    ).toMatchObject({ tokensPerSecond: 0, decodeOnly: false, ttftMs: null });
  });

  it("strips markdown from thread previews", () => {
    expect(
      threadPreviewFromContent(
        "**MLOps** stands for **Machine Learning Operations**. See [the docs](https://x.test).",
      ),
    ).toBe("MLOps stands for Machine Learning Operations. See the docs.");
    expect(threadPreviewFromContent("## Steps\n- Use `npm ci`\n- Run *tests*")).toBe(
      "Steps Use npm ci Run tests",
    );
    expect(threadPreviewFromContent("<think>plan</think>> Quoted _answer_")).toBe(
      "Quoted answer",
    );
  });

  it("leaves underscores and asterisks inside words alone", () => {
    expect(stripMarkdown("snake_case_name and 2*3*4")).toBe(
      "snake_case_name and 2*3*4",
    );
  });

  it("strips emphasis without a lookbehind, which macOS 12 cannot parse", () => {
    expect(stripMarkdown("Use *this*, _that_ (or *a b*) and * spaced *.")).toBe(
      "Use this, that (or a b) and * spaced *.",
    );
    expect(stripMarkdown.toString()).not.toMatch(/\(\?<[=!]/);
  });

  it("keeps the opener of a reply stopped while it reasoned", () => {
    expect(stoppedReplyContent("Weighing it", true)).toBe("<think>Weighing it");
    expect(stoppedReplyContent("Weighing it</think>An answer", true)).toBe(
      "Weighing it</think>An answer",
    );
    expect(stoppedReplyContent("<think>Its own opener", true)).toBe(
      "<think>Its own opener",
    );
    expect(stoppedReplyContent("", true)).toBe("");
    expect(stoppedReplyContent("An answer", false)).toBe("An answer");
  });

  it("labels message days relative to now", () => {
    const now = new Date(2026, 9, 18, 9, 30).getTime();
    expect(messageDayLabel(new Date(2026, 9, 18, 0, 5).getTime(), now)).toBe(
      "Today",
    );
    expect(messageDayLabel(new Date(2026, 9, 17, 23, 59).getTime(), now)).toBe(
      "Yesterday",
    );
    const lastWeek = messageDayLabel(new Date(2026, 9, 12, 12).getTime(), now);
    expect(lastWeek).toMatch(/12/);
    expect(lastWeek).not.toMatch(/2026/);
    expect(messageDayLabel(new Date(2025, 11, 31, 12).getTime(), now)).toMatch(
      /2025/,
    );
  });

  it("compares calendar days, not 24-hour windows", () => {
    expect(
      isSameCalendarDay(
        new Date(2026, 9, 18, 0, 1).getTime(),
        new Date(2026, 9, 18, 23, 59).getTime(),
      ),
    ).toBe(true);
    expect(
      isSameCalendarDay(
        new Date(2026, 9, 17, 23, 59).getTime(),
        new Date(2026, 9, 18, 0, 1).getTime(),
      ),
    ).toBe(false);
  });
});

describe("readChatImage", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  const stubCanvas = () => {
    const context = { fillStyle: "", fillRect: vi.fn(), drawImage: vi.fn() };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(
      context as unknown as CanvasRenderingContext2D,
    );
    const toDataUrl = vi
      .spyOn(HTMLCanvasElement.prototype, "toDataURL")
      .mockImplementation(function (this: HTMLCanvasElement) {
        return `data:image/jpeg;base64,${this.width}x${this.height}`;
      });
    return { context, toDataUrl };
  };

  it("scales a large photo down to a 2048 px edge as JPEG", async () => {
    const close = vi.fn();
    vi.stubGlobal(
      "createImageBitmap",
      vi.fn().mockResolvedValue({ width: 4000, height: 3000, close }),
    );
    const { toDataUrl } = stubCanvas();
    const file = new File([new Uint8Array(10)], "photo.png", { type: "image/png" });

    await expect(readChatImage(file)).resolves.toBe(
      "data:image/jpeg;base64,2048x1536",
    );
    expect(toDataUrl).toHaveBeenCalledWith("image/jpeg", 0.9);
    expect(close).toHaveBeenCalled();
  });

  it("sends a small image as it is", async () => {
    vi.stubGlobal(
      "createImageBitmap",
      vi.fn().mockResolvedValue({ width: 800, height: 600, close: vi.fn() }),
    );
    const { toDataUrl } = stubCanvas();
    const file = new File([new Uint8Array([1, 2, 3])], "small.png", {
      type: "image/png",
    });

    await expect(readChatImage(file)).resolves.toBe("data:image/png;base64,AQID");
    expect(toDataUrl).not.toHaveBeenCalled();
  });
});
