import type {
  ChatGenerationStats,
  ChatModelCapabilities,
  ChatMessage,
  ChatThreadContentPart,
  ChatThreadMessageRecord,
  ModelInfo,
} from "@/api";
import { AUDIO_FILE_ACCEPT } from "@/shared/audioFileAccept";
import { API_BASE_URL } from "@/shared/config/runtime";

export interface ModelOption {
  value: string;
  label: string;
  statusLabel: string;
  isReady: boolean;
  status?: ModelInfo["status"];
}

export interface ChatPlaygroundProps {
  selectedModel: string | null;
  selectedModelReady: boolean;
  supportsThinking: boolean;
  chatCapabilities?: ChatModelCapabilities | null;
  modelLabel?: string | null;
  modelOptions: ModelOption[];
  /**
   * Catalog lookup for whether a model supports thinking; undefined when the
   * model is not in the catalog. Used for threads written by another model.
   */
  modelSupportsThinking?: (variant: string) => boolean | undefined;
  /** Catalog lookup for a model's chat capabilities, for Retry with…. */
  modelChatCapabilities?: (
    variant: string,
  ) => ChatModelCapabilities | null | undefined;
  /** Catalog lookup for image input (`image_input` modality); undefined when unknown. */
  modelSupportsImages?: (variant: string) => boolean | undefined;
  /** Catalog lookup for audio input (`audio_input` modality); undefined when unknown. */
  modelSupportsAudio?: (variant: string) => boolean | undefined;
  onSelectModel: (variant: string) => void;
  onOpenModelManager: () => void;
  onModelRequired: () => void;
  /** Loaded speech model and voice for Read aloud; null when none is ready. */
  readAloudVoice?: { modelId: string; speaker: string } | null;
  /** Opens the speech model manager when Read aloud has no model. */
  onOpenSpeechModels?: () => void;
}

export const DEFAULT_SYSTEM_PROMPT: ChatMessage = {
  role: "system",
  content:
    "You are a helpful assistant. Provide only the final answer and do not output <think> tags or internal reasoning.",
};

export const NEUTRAL_SYSTEM_PROMPT: ChatMessage = {
  role: "system",
  content: "You are a helpful assistant.",
};

export const DEFAULT_THREAD_TITLE = "New chat";
const MAX_THREAD_TITLE_CHARS = 80;

export interface ParsedAssistantContent {
  thinking: string;
  answer: string;
  hasThink: boolean;
  hasIncompleteThink: boolean;
}

interface ParseAssistantContentOptions {
  implicitOpenThinkTag?: boolean;
  treatNoTagAsThinking?: boolean;
}

type AttachmentKind = "image" | "video" | "audio";

interface ParsedUserAttachment {
  kind: AttachmentKind;
  source: string | null;
  label: string;
}

interface ParsedUserMessageDisplay {
  text: string;
  attachments: ParsedUserAttachment[];
}

export interface ImagePreviewState {
  source: string;
  label: string;
}

export interface PendingImageAttachment {
  id: string;
  source: string;
  label: string;
  previewUrl?: string;
}

/** An audio clip waiting in the composer. */
export interface PendingAudioAttachment {
  id: string;
  label: string;
  /** The clip's bytes, base64. */
  data: string;
  /** `input_audio.format`: wav, mp3, m4a, aac, flac or ogg. */
  format: string;
  /** Size of the clip's file, before base64. */
  byteLength: number;
  /** Null when the browser could not read the clip's length. */
  durationSecs: number | null;
  previewUrl?: string;
}

export interface GenerateTitleArgs {
  threadId: string;
  /** The model that answered, when the turn reported it. */
  modelId: string | null;
}

export function parseAssistantContent(
  content: string,
  options?: ParseAssistantContentOptions,
): ParsedAssistantContent {
  const openTag = "<think>";
  const closeTag = "</think>";
  const raw = content ?? "";
  const implicitOpenThinkTag = !!options?.implicitOpenThinkTag;
  const treatNoTagAsThinking = options?.treatNoTagAsThinking ?? true;
  const lowered = raw.toLowerCase();
  const firstOpen = lowered.indexOf(openTag);
  const firstClose = lowered.indexOf(closeTag);

  if (
    implicitOpenThinkTag &&
    firstClose >= 0 &&
    (firstOpen === -1 || firstClose < firstOpen)
  ) {
    const thinking = raw.slice(0, firstClose).trim();
    const answer = raw.slice(firstClose + closeTag.length).trim();
    return {
      thinking,
      answer,
      hasThink: thinking.length > 0,
      hasIncompleteThink: false,
    };
  }

  if (
    implicitOpenThinkTag &&
    treatNoTagAsThinking &&
    firstOpen === -1 &&
    firstClose === -1
  ) {
    const thinking = raw.trim();
    if (thinking.length > 0) {
      return {
        thinking,
        answer: "",
        hasThink: true,
        hasIncompleteThink: true,
      };
    }
  }

  const thinkingParts: string[] = [];
  const answerParts: string[] = [];
  let cursor = 0;
  let hasIncompleteThink = false;

  while (true) {
    const openIdx = raw.indexOf(openTag, cursor);
    if (openIdx === -1) {
      answerParts.push(raw.slice(cursor));
      break;
    }

    answerParts.push(raw.slice(cursor, openIdx));
    const thinkStart = openIdx + openTag.length;
    const closeIdx = raw.indexOf(closeTag, thinkStart);

    if (closeIdx === -1) {
      thinkingParts.push(raw.slice(thinkStart));
      hasIncompleteThink = true;
      break;
    }

    thinkingParts.push(raw.slice(thinkStart, closeIdx));
    cursor = closeIdx + closeTag.length;
  }

  return {
    thinking: thinkingParts.join("\n\n").trim(),
    answer: answerParts.join("").trim(),
    hasThink: thinkingParts.length > 0,
    hasIncompleteThink,
  };
}

export function getErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error && error.message.trim()) {
    return error.message;
  }
  return fallback;
}

export function formatThreadTimestamp(timestamp: number): string {
  const date = new Date(timestamp);
  const now = new Date();
  const isToday = date.toDateString() === now.toDateString();
  if (isToday) {
    return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }
  return date.toLocaleDateString([], { month: "short", day: "numeric" });
}

/** Clock time shown beside a message, e.g. "13:42" or "1:42 PM". */
export function formatMessageTime(timestamp: number): string {
  return new Date(timestamp).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

/** Full date and time for a message's tooltip. */
export function formatMessageDateTime(timestamp: number): string {
  return new Date(timestamp).toLocaleString([], {
    dateStyle: "full",
    timeStyle: "short",
  });
}

export function isSameCalendarDay(a: number, b: number): boolean {
  return new Date(a).toDateString() === new Date(b).toDateString();
}

/** Label for the separator above the first message of a day. */
export function messageDayLabel(timestamp: number, now = Date.now()): string {
  if (isSameCalendarDay(timestamp, now)) {
    return "Today";
  }
  const yesterday = new Date(now);
  yesterday.setDate(yesterday.getDate() - 1);
  if (isSameCalendarDay(timestamp, yesterday.getTime())) {
    return "Yesterday";
  }
  const date = new Date(timestamp);
  const sameYear = date.getFullYear() === new Date(now).getFullYear();
  return date.toLocaleDateString([], {
    weekday: "short",
    month: "short",
    day: "numeric",
    year: sameYear ? undefined : "numeric",
  });
}

/** Values for the stats row under a finished chat turn. */
export interface ChatStatsSummary {
  tokens: number;
  totalMs: number;
  tokensPerSecond: number;
  /** True when `tokensPerSecond` is decode speed: committed decode tokens
   * over decode wall time, excluding queue wait and prompt processing. */
  decodeOnly: boolean;
  ttftMs: number | null;
}

export function summarizeChatStats(stats: ChatGenerationStats): ChatStatsSummary {
  const timing = stats.timing;
  const decodeWallMs = timing?.decode_wall_ms;
  const decodeTokens = timing?.decode_tokens;
  const decodeOnly =
    typeof decodeWallMs === "number" &&
    typeof decodeTokens === "number" &&
    decodeWallMs > 0 &&
    decodeTokens > 0;
  const rate = (tokens: number, ms: number) =>
    ms > 0 && Number.isFinite(ms) ? tokens / (ms / 1000) : 0;
  return {
    tokens: stats.tokens_generated,
    totalMs: stats.generation_time_ms,
    tokensPerSecond: decodeOnly
      ? rate(decodeTokens, decodeWallMs)
      : rate(stats.tokens_generated, stats.generation_time_ms),
    decodeOnly,
    ttftMs:
      typeof timing?.ttft_ms === "number" && Number.isFinite(timing.ttft_ms)
        ? timing.ttft_ms
        : null,
  };
}

function truncateText(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text;
  }
  return `${text.slice(0, Math.max(0, maxChars - 3)).trim()}...`;
}

function normalizeWhitespace(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

export function stripThinkingArtifacts(text: string): string {
  let output = text;
  const openTag = "<think>";
  const closeTag = "</think>";
  const lowered = output.toLowerCase();
  const firstOpen = lowered.indexOf(openTag);
  const firstClose = lowered.indexOf(closeTag);
  if (firstClose >= 0 && (firstOpen === -1 || firstClose < firstOpen)) {
    output = output.slice(firstClose + closeTag.length);
  }

  return output
    .replace(/<think>[\s\S]*?<\/think>/gi, " ")
    .replace(/<think>[\s\S]*$/gi, " ")
    .replace(/<think>/gi, " ")
    .replace(/<\/think>/gi, " ");
}

export function displayThreadTitle(
  rawTitle: string | null | undefined,
): string {
  const cleaned = normalizeWhitespace(
    stripMarkdown(stripThinkingArtifacts(rawTitle ?? "")),
  );
  if (!cleaned) {
    return DEFAULT_THREAD_TITLE;
  }
  return truncateText(cleaned, MAX_THREAD_TITLE_CHARS);
}

/**
 * Reduce markdown to the text a reader sees, for one-line previews and
 * titles: drops code fences, emphasis, heading/list/quote markers and link
 * targets.
 */
export function stripMarkdown(text: string): string {
  return text
    .replace(/```[^\n]*\n?([\s\S]*?)```/g, " $1 ")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/(\*\*|__)(.+?)\1/g, "$2")
    // No lookbehind: macOS 12's WebKit cannot parse it, and the whole
    // module would fail to load.
    .replace(/(^|[\s(])([*_])(\S(?:.*?\S)?)\2(?=[\s).,!?:;]|$)/g, "$1$3")
    .replace(/~~(.+?)~~/g, "$1")
    .replace(/^\s{0,3}(#{1,6}\s+|>\s?|[-*+]\s+|\d+[.)]\s+)/gm, "")
    .replace(/^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*$/gm, " ")
    .replace(/\|/g, " ");
}

export function threadPreviewFromContent(
  content: string | null | undefined,
): string {
  const normalized = normalizeWhitespace(
    stripMarkdown(stripThinkingArtifacts(content ?? "")),
  );
  if (!normalized) {
    return "No messages yet";
  }
  return truncateText(normalized, 120);
}

export function isQwen35ThinkingModel(variant: string | null): boolean {
  if (!variant) {
    return false;
  }
  return variant.trim().toLowerCase().startsWith("qwen3.5-");
}

export function isQwen36ThinkingModel(variant: string | null): boolean {
  if (!variant) {
    return false;
  }
  return variant.trim().toLowerCase().startsWith("qwen3.6-");
}

export function isQwen38ThinkingModel(variant: string | null): boolean {
  if (!variant) {
    return false;
  }
  return variant.trim().toLowerCase().startsWith("qwen3.8-");
}

export function isQwen4ThinkingModel(variant: string | null): boolean {
  if (!variant) {
    return false;
  }
  return variant.trim().toLowerCase().startsWith("qwen4-");
}

export function defaultThinkingEnabledForModel(variant: string | null): boolean {
  if (!variant) {
    return false;
  }

  const normalized = variant.trim().toLowerCase();
  if (normalized === "qwen3.5-0.8b" || normalized === "qwen3.5-2b") {
    return false;
  }
  if (normalized === "qwen3.5-4b" || normalized === "qwen3.5-9b") {
    return true;
  }
  if (isQwen38ThinkingModel(variant) || isQwen4ThinkingModel(variant)) {
    return true;
  }
  if (isLfm25ThinkingModel(variant) || isLfm3Model(variant)) {
    return true;
  }
  // Inkling 2 thinks at its template's default effort unless told not to.
  if (normalized.startsWith("inkling-2-")) {
    return true;
  }
  return normalized.startsWith("qwen3-");
}

/** Whether any user turn in the thread carries an image attachment. */
export function threadHasImageAttachments(
  messages: ChatThreadMessageRecord[],
): boolean {
  return messages.some((message) =>
    parseUserMessageDisplayFromContentParts(message)?.attachments.some(
      (attachment) => attachment.kind === "image",
    ),
  );
}

/** Whether any user turn in the thread carries an audio clip. */
export function threadHasAudioAttachments(
  messages: ChatThreadMessageRecord[],
): boolean {
  return messages.some((message) =>
    parseUserMessageDisplayFromContentParts(message)?.attachments.some(
      (attachment) => attachment.kind === "audio",
    ),
  );
}

/** Name-based fallback for models missing from the catalog. */
export function supportsAudioAttachmentsForModel(
  variant: string | null,
): boolean {
  if (!variant) {
    return false;
  }
  return variant.trim().toLowerCase().startsWith("sov-omni-");
}

/** Name-based fallback for models missing from the catalog. */
export function supportsImageAttachmentsForModel(
  variant: string | null,
): boolean {
  if (!variant) {
    return false;
  }
  const name = variant.trim().toLowerCase();
  return (
    name.startsWith("qwen3.5-") ||
    name.startsWith("inkling-2-") ||
    name.startsWith("qwen4-")
  );
}

export function isLfm25ThinkingModel(variant: string | null): boolean {
  if (!variant) {
    return false;
  }
  return variant.trim().toLowerCase() === "lfm2.5-1.2b-thinking-gguf";
}

/** LFM3 chat reasons by default and its template opens `<think>`. */
export function isLfm3Model(variant: string | null): boolean {
  if (!variant) {
    return false;
  }
  return variant.trim().toLowerCase().startsWith("lfm3-1.7b");
}

/**
 * Name-based fallback for models missing from the catalog: the Qwen3.5/3.6/
 * 3.8, Qwen4, LFM2.5 Thinking and LFM3 templates pre-open `<think>` in the
 * generation prompt, so their output can start inside an unopened think
 * block.
 */
export function supportsImplicitOpenThinkTagParsing(
  variant: string | null,
): boolean {
  return (
    isLfm25ThinkingModel(variant) ||
    isLfm3Model(variant) ||
    isQwen35ThinkingModel(variant) ||
    isQwen36ThinkingModel(variant) ||
    isQwen38ThinkingModel(variant) ||
    isQwen4ThinkingModel(variant)
  );
}

/**
 * Models whose chat template controls thinking through `enable_thinking`
 * get a neutral prompt; others are asked to answer without reasoning tags.
 */
export function systemPromptForModel(supportsThinking: boolean): string {
  return supportsThinking
    ? NEUTRAL_SYSTEM_PROMPT.content
    : DEFAULT_SYSTEM_PROMPT.content;
}

export function buildChatThreadMessagePayload(options: {
  text: string;
  images: PendingImageAttachment[];
  audioClips?: PendingAudioAttachment[];
}): {
  content: string;
  contentParts?: ChatThreadContentPart[];
} {
  const trimmedText = options.text.trim();
  const audioClips = options.audioClips ?? [];
  if (options.images.length === 0 && audioClips.length === 0) {
    return {
      content: trimmedText,
    };
  }

  const contentParts: ChatThreadContentPart[] = [];
  // Clips come before the text that asks about them.
  for (const clip of audioClips) {
    contentParts.push({
      type: "input_audio",
      input_audio: {
        data: clip.data,
        format: clip.format,
        name: clip.label,
      },
    });
  }

  if (trimmedText) {
    contentParts.push({
      type: "text",
      text: trimmedText,
    });
  }

  for (const image of options.images) {
    contentParts.push({
      type: "input_image",
      input_image: {
        url: image.source,
        name: image.label,
      },
    });
  }

  return {
    content:
      trimmedText ||
      summarizePendingImages(options.images.length, options.images) ||
      summarizePendingAudioClips(audioClips),
    contentParts,
  };
}

/** Image formats the server decodes. */
export const CHAT_IMAGE_ACCEPT =
  "image/png,image/jpeg,image/gif,image/webp,image/bmp";

export function isChatImageFile(file: File): boolean {
  return CHAT_IMAGE_ACCEPT.split(",").includes(file.type);
}

/** Audio formats the server decodes. */
export const CHAT_AUDIO_ACCEPT = AUDIO_FILE_ACCEPT;

/** The most clips one message carries. */
export const MAX_CHAT_AUDIO_CLIPS = 64;
/** The longest clip a model that hears takes. */
export const MAX_CHAT_AUDIO_CLIP_SECS = 30 * 60;
/**
 * The most audio one message carries, as file bytes. A chat request is capped
 * at 64 MiB and base64 adds a third.
 */
export const MAX_CHAT_AUDIO_BYTES = 45 * 1024 * 1024;

const CHAT_RECORDING_SAMPLE_RATE = 16_000;
/** Recording stops here: the longest 16 kHz mono 16-bit WAV that fits. */
export const MAX_CHAT_RECORDING_SECS = Math.min(
  MAX_CHAT_AUDIO_CLIP_SECS,
  Math.floor((MAX_CHAT_AUDIO_BYTES - 44) / (CHAT_RECORDING_SAMPLE_RATE * 2)),
);

const CHAT_AUDIO_FORMATS_BY_MIME: Record<string, string> = {
  "audio/wav": "wav",
  "audio/x-wav": "wav",
  "audio/wave": "wav",
  "audio/mpeg": "mp3",
  "audio/mp3": "mp3",
  "audio/mp4": "m4a",
  "audio/x-m4a": "m4a",
  "audio/m4a": "m4a",
  "audio/aac": "aac",
  "audio/flac": "flac",
  "audio/x-flac": "flac",
  "audio/ogg": "ogg",
};
const CHAT_AUDIO_FORMATS = ["wav", "mp3", "m4a", "aac", "flac", "ogg"];

/**
 * The `input_audio.format` of an attached file, by its extension and then its
 * type; null for a format the server does not decode.
 */
export function chatAudioFormat(file: File): string | null {
  const extension = file.name.trim().toLowerCase().split(".").pop() ?? "";
  if (file.name.includes(".") && CHAT_AUDIO_FORMATS.includes(extension)) {
    return extension;
  }
  const mimeType = file.type.trim().toLowerCase().split(";")[0];
  return CHAT_AUDIO_FORMATS_BY_MIME[mimeType] ?? null;
}

/** A clip's length as m:ss, or h:mm:ss from an hour. */
export function formatClipDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = String(total % 60).padStart(2, "0");
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, "0")}:${secs}`
    : `${minutes}:${secs}`;
}

/**
 * Why these clips cannot join the ones already pending, as a message for the
 * user; null when they fit.
 */
export function chatAudioLimitError(
  pending: Pick<PendingAudioAttachment, "byteLength">[],
  added: Pick<PendingAudioAttachment, "label" | "byteLength" | "durationSecs">[],
): string | null {
  if (pending.length + added.length > MAX_CHAT_AUDIO_CLIPS) {
    return `A message takes at most ${MAX_CHAT_AUDIO_CLIPS} audio clips.`;
  }
  const tooLong = added.find(
    (clip) =>
      clip.durationSecs !== null && clip.durationSecs > MAX_CHAT_AUDIO_CLIP_SECS,
  );
  if (tooLong) {
    return `${tooLong.label} is longer than 30 minutes. Attach a shorter clip.`;
  }
  const totalBytes = [...pending, ...added].reduce(
    (sum, clip) => sum + clip.byteLength,
    0,
  );
  if (totalBytes > MAX_CHAT_AUDIO_BYTES) {
    return "A message's audio clips can total at most 45 MiB. Use a compressed format such as MP3, or a shorter clip.";
  }
  return null;
}

/** A pending clip as a URL an `<audio>` element plays. */
export function pendingAudioSource(clip: PendingAudioAttachment): string {
  return clip.previewUrl ?? audioDataUrl(clip.data, clip.format);
}

// A browser that never reports a clip's length must not hold the attach up.
const AUDIO_DURATION_TIMEOUT_MS = 10_000;

/**
 * The length of the audio at `url`, read from its header by the browser; null
 * when the browser cannot tell.
 */
export function readAudioDurationSecs(url: string): Promise<number | null> {
  if (typeof Audio !== "function") {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    const audio = new Audio();
    const timeout = setTimeout(() => finish(null), AUDIO_DURATION_TIMEOUT_MS);
    const finish = (duration: number | null) => {
      clearTimeout(timeout);
      audio.onloadedmetadata = null;
      audio.onerror = null;
      resolve(duration);
    };
    audio.preload = "metadata";
    audio.onloadedmetadata = () => {
      finish(Number.isFinite(audio.duration) ? audio.duration : null);
    };
    audio.onerror = () => finish(null);
    audio.src = url;
  });
}

/** A file's bytes as base64, without a `data:` prefix. */
export async function readFileAsBase64(file: Blob): Promise<string> {
  const dataUrl = await readImageFileAsDataUrl(file);
  return dataUrl.slice(dataUrl.indexOf(",") + 1);
}

// Vision models read at most about 0.7 megapixels, so a longer edge only
// makes the request bigger.
const MAX_CHAT_IMAGE_EDGE = 2048;
const MAX_CHAT_IMAGE_BYTES = 2 * 1024 * 1024;

/**
 * An attached image as a data URL. One larger than a vision model reads is
 * scaled down and re-encoded as JPEG; without canvas support it is sent as
 * it is.
 */
export async function readChatImage(file: File): Promise<string> {
  if (
    typeof createImageBitmap !== "function" ||
    typeof document === "undefined"
  ) {
    return readImageFileAsDataUrl(file);
  }
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    return readImageFileAsDataUrl(file);
  }
  try {
    const longEdge = Math.max(bitmap.width, bitmap.height);
    if (longEdge <= MAX_CHAT_IMAGE_EDGE && file.size <= MAX_CHAT_IMAGE_BYTES) {
      return readImageFileAsDataUrl(file);
    }
    const scale = Math.min(1, MAX_CHAT_IMAGE_EDGE / longEdge);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext("2d");
    if (!context) {
      return readImageFileAsDataUrl(file);
    }
    // JPEG has no transparency.
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.9);
  } finally {
    bitmap.close();
  }
}

/**
 * A stopped reply as the server stores it: a reply stopped before
 * `</think>`, after a prompt that opened the block, keeps the opener so its
 * reasoning is not read as the answer.
 */
export function stoppedReplyContent(
  content: string,
  reasoningOpenedInPrompt: boolean,
): string {
  return reasoningOpenedInPrompt &&
    content.length > 0 &&
    !content.includes("<think>") &&
    !content.includes("</think>")
    ? `<think>${content}`
    : content;
}

export async function readImageFileAsDataUrl(file: Blob): Promise<string> {
  const mimeType = file.type?.trim() || "application/octet-stream";
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  const chunkSize = 0x8000;

  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    const chunk = bytes.subarray(offset, offset + chunkSize);
    binary += String.fromCharCode(...chunk);
  }

  return `data:${mimeType};base64,${window.btoa(binary)}`;
}

function summarizePendingImages(
  imageCount: number,
  images: PendingImageAttachment[],
): string {
  if (imageCount <= 0) {
    return "";
  }
  if (imageCount === 1) {
    return `Attached image: ${images[0]?.label || "image"}`;
  }
  return `Attached ${imageCount} images`;
}

function summarizePendingAudioClips(clips: PendingAudioAttachment[]): string {
  if (clips.length === 0) {
    return "";
  }
  if (clips.length === 1) {
    return `Attached audio: ${clips[0].label || "audio clip"}`;
  }
  return `Attached ${clips.length} audio clips`;
}

function extractMarkdownImageSource(value: string): string | null {
  const match = value.match(/^!\[[^\]]*\]\((.+)\)$/);
  if (!match) {
    return null;
  }
  const source = match[1]?.trim();
  return source ? source : null;
}

function resolveAttachmentSource(
  value: string,
  kind: "image" | "video",
): string | null {
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }

  const source = extractMarkdownImageSource(trimmed) ?? trimmed;
  const lowered = source.toLowerCase();
  const resolvedRelativeSource = resolveRelativeSourceToApiOrigin(source);
  if (kind === "image") {
    if (lowered.startsWith("data:image/")) {
      return source;
    }
    if (
      lowered.startsWith("https://") ||
      lowered.startsWith("http://") ||
      lowered.startsWith("blob:") ||
      lowered.startsWith("/")
    ) {
      return lowered.startsWith("/") ? resolvedRelativeSource : source;
    }
    return null;
  }

  if (
    lowered.startsWith("data:video/") ||
    lowered.startsWith("https://") ||
    lowered.startsWith("http://") ||
    lowered.startsWith("blob:") ||
    lowered.startsWith("/")
  ) {
    return lowered.startsWith("/") ? resolvedRelativeSource : source;
  }
  return null;
}

function resolveRelativeSourceToApiOrigin(source: string): string {
  if (!source.startsWith("/") || typeof window === "undefined") {
    return source;
  }

  try {
    const apiBase = new URL(API_BASE_URL, window.location.origin);
    return new URL(source, apiBase.origin).toString();
  } catch {
    return source;
  }
}

function fallbackAttachmentLabel(kind: AttachmentKind): string {
  return `Attached ${kind}`;
}

function attachmentLabel(value: string, kind: AttachmentKind): string {
  const fallback = fallbackAttachmentLabel(kind);
  const trimmed = value.trim();
  if (!trimmed) {
    return fallback;
  }

  const candidate = extractMarkdownImageSource(trimmed) ?? trimmed;
  if (candidate.toLowerCase().startsWith("data:")) {
    return fallback;
  }

  try {
    const url = new URL(candidate);
    const pathSegments = url.pathname.split("/").filter(Boolean);
    const lastSegment = decodeURIComponent(
      pathSegments[pathSegments.length - 1] || "",
    ).trim();
    if (lastSegment) {
      return lastSegment;
    }
  } catch {
    // Ignore invalid URLs and keep original string fallback below.
  }

  return trimmed;
}

function readObjectField(value: unknown, keys: string[]): string | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  const record = value as Record<string, unknown>;
  for (const key of keys) {
    const entry = record[key];
    if (typeof entry === "string" && entry.trim()) {
      return entry.trim();
    }
  }
  return null;
}

function extractMediaSourceForDisplay(value: unknown): string | null {
  if (typeof value === "string" && value.trim()) {
    return value.trim();
  }

  return readObjectField(value, ["url", "src", "uri", "source"]);
}

function extractMediaLabel(value: unknown, kind: AttachmentKind): string {
  if (typeof value === "string" && value.trim()) {
    return attachmentLabel(value, kind);
  }

  const explicitName = readObjectField(value, [
    "name",
    "file_name",
    "filename",
  ]);
  if (explicitName) {
    return explicitName;
  }

  const source = extractMediaSourceForDisplay(value);
  if (source) {
    return attachmentLabel(source, kind);
  }

  return fallbackAttachmentLabel(kind);
}

/** A clip as a URL an `<audio>` element plays. */
function audioDataUrl(data: string, format: string): string {
  const normalized = format.trim().toLowerCase() || "wav";
  const mime =
    normalized === "mp3" || normalized === "mpeg"
      ? "audio/mpeg"
      : normalized === "m4a"
        ? "audio/mp4"
        : `audio/${normalized}`;
  return `data:${mime};base64,${data}`;
}

/**
 * An audio part's clip as a playable `data:audio/` URL: base64 `data` with
 * its `format` from `input_audio`, or a `data:` URL in `audio_url`/`audio`.
 * The server never fetches audio, so other URLs are not played either.
 */
function extractAudioSourceForDisplay(
  part: ChatThreadContentPart,
): string | null {
  const data = readObjectField(part.input_audio, ["data"]);
  let source: string | null;
  if (!data) {
    source = extractMediaSourceForDisplay(part.audio_url ?? part.audio);
  } else if (data.toLowerCase().startsWith("data:")) {
    source = data;
  } else {
    const format = readObjectField(part.input_audio, ["format"]) ?? "wav";
    source = audioDataUrl(data, format);
  }
  return source?.toLowerCase().startsWith("data:audio/") ? source : null;
}

export function parseUserMessageDisplayFromContentParts(
  message: ChatThreadMessageRecord,
): ParsedUserMessageDisplay | null {
  const parts = message.content_parts;
  if (!parts || parts.length === 0) {
    return null;
  }

  const textSegments: string[] = [];
  const attachments: ParsedUserAttachment[] = [];

  for (const part of parts) {
    const type = (part.type || "").toLowerCase();
    if (type === "text" || type === "input_text") {
      const textCandidate =
        (typeof part.text === "string" && part.text.trim()
          ? part.text
          : null) ||
        (typeof part.input_text === "string" && part.input_text.trim()
          ? part.input_text
          : null);
      if (textCandidate) {
        textSegments.push(textCandidate.trim());
      }
      continue;
    }

    if (
      type === "input_image" ||
      type === "image_url" ||
      type === "image" ||
      part.input_image
    ) {
      const payload = part.input_image ?? part.image_url ?? part.image ?? null;
      const source = extractMediaSourceForDisplay(payload);
      attachments.push({
        kind: "image",
        source: source ? resolveAttachmentSource(source, "image") : null,
        label: extractMediaLabel(payload, "image"),
      });
      continue;
    }

    if (
      type === "input_video" ||
      type === "video_url" ||
      type === "video" ||
      part.input_video
    ) {
      const payload = part.input_video ?? part.video_url ?? part.video ?? null;
      const source = extractMediaSourceForDisplay(payload);
      attachments.push({
        kind: "video",
        source: source ? resolveAttachmentSource(source, "video") : null,
        label: extractMediaLabel(payload, "video"),
      });
      continue;
    }

    if (
      type === "input_audio" ||
      type === "audio_url" ||
      type === "audio" ||
      part.input_audio ||
      part.audio_url
    ) {
      attachments.push({
        kind: "audio",
        source: extractAudioSourceForDisplay(part),
        label: extractMediaLabel(
          part.input_audio ?? part.audio_url ?? part.audio ?? null,
          "audio",
        ),
      });
      continue;
    }
  }

  if (attachments.length === 0 && textSegments.length === 0) {
    return null;
  }

  return {
    text: textSegments.join("\n").trim(),
    attachments,
  };
}
