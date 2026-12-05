//! One response: a model turn over the conversation (or an out-of-band
//! input), streamed as OpenAI Realtime events.
//!
//! Event order per response follows what LiveKit and Pipecat rely on:
//! `response.created` (sent by the session before this runs), then for the
//! assistant message `response.output_item.added` → `conversation.item.added`
//! → `response.content_part.added` → transcript and audio deltas →
//! `.done` events → `response.output_item.done` → `conversation.item.done`;
//! then any function calls (`output_item.added`, `conversation.item.added`,
//! `function_call_arguments.delta/done`, `output_item.done`); then
//! `response.done`. Cancellation still closes every open part.
//!
//! The modular stack reuses the voice socket's `speak_reply` (sentence
//! segments, one segment of TTS lookahead, the spoken ledger) through
//! [`OpenAiReplySink`]; the unified stack streams an LFM-Audio round. A
//! response that calls functions ends there: the client answers with
//! `function_call_output` items and a new `response.create`.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::Message;
use izwi_agent::{
    AgentDefinition, AgentEngine, AgentError, AgentEvent, AgentSession, AgentSet, AgentTurnOptions,
    BackgroundResults, MemoryMessage, MemoryMessageRole, ReasoningFilter, ToolRegistry,
    TurnContext, TurnEvents, TurnFinish,
};
use izwi_core::{
    ChatMediaInput, ChatMediaKind, ChatMessage, ChatRole, GenerationParams, ModelFamily,
    RuntimeService, SessionModelLeases, CHAT_AUDIO_PLACEHOLDER,
};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tracing::warn;

use super::audio::{base64, wav, OutputEncoder};
use super::events::{server_event, Ids};
use super::items::{ContentPart, Item, ItemKind, ItemStatus, ItemStore, Position, Role};
use super::profiles::{ProfileMode, RealtimeProfile};
use super::session_config::{chat_tool, is_mcp_tool, mcp_requires_approval, AudioFormat, Modality};
use crate::api::openai::tool_calls::{
    parse_answer, ToolCall, ToolCallFormat, ToolCallFunction, ToolCallParser, ToolChoice, ToolPlan,
};
use crate::api::request_context::{InferenceUsage, UsageOutcome, UsageReporter};
use crate::app::agent_runtime::{
    cancel_with, drive_turn, finish_name, ChatAgentBackend, ThreadMemory, TurnTrace,
};
use crate::app::mcp::{McpAccess, McpServerConfig, McpTools};
use crate::app::realtime_transport::{
    OutboundClass, OutboundEnqueueError, OutboundItem, OutboundMailbox,
};
use crate::app::voice_realtime::{
    acquire_stage_permit, model_load_error, speak_reply, ReplySink, SegmentSynthesis, TtsVoice,
    TurnControl,
};
use crate::state::AppState;
use crate::tenancy::RecordScope;
use izwi_core::chat_tools::render_tool_calls;

/// A reply's token budget when the client leaves it at `"inf"`.
const DEFAULT_MODULAR_MAX_TOKENS: usize = 1_024;
const DEFAULT_UNIFIED_MAX_TOKENS: usize = 1_536;
/// How long a response waits for a user turn's transcript.
const TRANSCRIPT_WAIT: Duration = Duration::from_secs(60);
/// The silence a unified model hears when a response has no spoken input
/// (a text turn, a greeting): LFM-Audio always listens to a clip.
const SILENT_INPUT_MS: u32 = 200;

/// The session's outbound queue: JSON events, audio with credit backpressure.
#[derive(Clone)]
pub(crate) struct Outbound {
    pub(crate) mailbox: Arc<OutboundMailbox>,
    pub(crate) ids: Arc<Ids>,
}

impl Outbound {
    /// Queue a server event; `false` once the session is closing.
    pub(crate) fn event(&self, event_type: &str, fields: Value) -> bool {
        self.value(server_event(&self.ids, event_type, fields))
    }

    pub(crate) fn value(&self, value: Value) -> bool {
        self.mailbox
            .enqueue(OutboundItem {
                message: Message::Text(value.to_string().into()).into(),
                class: OutboundClass::Critical,
                turn_generation: None,
            })
            .is_ok()
    }

    /// Queue an audio event once the client has taken enough of the audio
    /// already queued. `generation` lets a cancelled response's queued audio
    /// be dropped at once.
    pub(crate) async fn audio(
        &self,
        generation: Option<u64>,
        value: Value,
        bytes: usize,
        duration_ms: u64,
    ) -> Result<(), OutboundEnqueueError> {
        self.mailbox
            .enqueue_audio(OutboundItem {
                message: Message::Text(value.to_string().into()).into(),
                class: OutboundClass::Audio { bytes, duration_ms },
                turn_generation: generation,
            })
            .await
    }
}

/// Token counts for `response.done.usage`. Text tokens are the chat model's
/// own (a speech-to-speech model's output text counts its streamed text
/// steps, one token each); audio tokens are estimated at OpenAI's documented
/// rates (user audio 1 token per 100 ms, assistant audio 1 per 50 ms), since
/// the modular stack has no audio tokens (D7).
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Usage {
    pub(crate) input_text_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) output_text_tokens: u64,
    pub(crate) input_audio_ms: u64,
    pub(crate) output_audio_ms: u64,
}

impl Usage {
    pub(crate) fn to_json(&self) -> Value {
        let input_audio = self.input_audio_ms / 100;
        let output_audio = self.output_audio_ms / 50;
        let input = self.input_text_tokens + input_audio;
        let output = self.output_text_tokens + output_audio;
        json!({
            "total_tokens": input + output,
            "input_tokens": input,
            "output_tokens": output,
            "input_token_details": {
                "text_tokens": self.input_text_tokens,
                "audio_tokens": input_audio,
                "image_tokens": 0,
                "cached_tokens": self.cached_tokens,
                "cached_tokens_details": {"text_tokens": self.cached_tokens, "audio_tokens": 0, "image_tokens": 0},
            },
            "output_token_details": {"text_tokens": self.output_text_tokens, "audio_tokens": output_audio},
        })
    }
}

/// What a finished response tells its session.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResponseSummary {
    pub(crate) spoke: bool,
    /// `completed`, `cancelled`, `failed` or `incomplete`.
    pub(crate) status: &'static str,
    /// The reply's text (its audio transcript), if it said anything.
    pub(crate) text: Option<String>,
}

/// How a response ended.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Outcome {
    Completed,
    /// Out of output tokens.
    Incomplete,
    /// `turn_detected` (barge-in) or `client_cancelled`.
    Cancelled(String),
    Failed(String),
}

/// What a response is asked to do.
#[derive(Debug, Clone)]
pub(crate) struct ResponsePlan {
    pub(crate) id: String,
    pub(crate) conversation_id: String,
    /// Whether it writes to the default conversation (`false`:
    /// `conversation: "none"`).
    pub(crate) default_conversation: bool,
    /// Its input when not the conversation (`input` items, references
    /// resolved).
    pub(crate) input: Option<Vec<Item>>,
    pub(crate) instructions: String,
    pub(crate) modality: Modality,
    pub(crate) tools: Vec<Value>,
    pub(crate) tool_choice: Value,
    pub(crate) max_output_tokens: Option<usize>,
    pub(crate) voice: TtsVoice,
    /// The voice and format echoed in the response object.
    pub(crate) voice_echo: Value,
    pub(crate) output_format: AudioFormat,
    pub(crate) metadata: Value,
    /// The cut-off generation of its audio (default-conversation responses).
    pub(crate) audio_generation: Option<u64>,
}

impl ResponsePlan {
    /// The response object of `response.created` and `response.done`.
    pub(crate) fn response_json(
        &self,
        status: &str,
        status_details: Value,
        output: Vec<Value>,
        usage: Value,
    ) -> Value {
        json!({
            "id": self.id,
            "object": "realtime.response",
            "status": status,
            "status_details": status_details,
            "output": output,
            "conversation_id": if self.default_conversation { json!(self.conversation_id) } else { Value::Null },
            "output_modalities": self.modality.to_json(),
            "max_output_tokens": self.max_output_tokens.map_or_else(|| json!("inf"), |tokens| json!(tokens)),
            "audio": {"output": {"format": self.output_format.to_json(), "voice": self.voice_echo}},
            "usage": usage,
            "metadata": self.metadata,
        })
    }
}

/// What a response works with.
#[derive(Clone)]
pub(crate) struct ResponseContext {
    pub(crate) state: AppState,
    pub(crate) correlation_id: String,
    /// Commits what the response used for the session's caller.
    pub(crate) usage: UsageReporter,
    pub(crate) out: Outbound,
    pub(crate) items: Arc<Mutex<ItemStore>>,
    pub(crate) profile: RealtimeProfile,
    pub(crate) model_leases: SessionModelLeases,
    /// User turns whose transcript the next unified response writes.
    pub(crate) pending_transcripts: PendingTranscripts,
    /// One LFM-Audio request at a time per session: a separate LFM3
    /// transcription beside a reply exceeds what Metal admits.
    pub(crate) lane: Arc<tokio::sync::Mutex<()>>,
    /// The session's connections to its MCP servers.
    pub(crate) mcp: SharedMcp,
    /// The records the caller that opened the socket reaches.
    pub(crate) scope: RecordScope,
}

/// A session's MCP servers and the tools last listed from them.
#[derive(Default)]
pub(crate) struct McpSession {
    configs: Vec<McpServerConfig>,
    tools: McpTools,
}

pub(crate) type SharedMcp = Arc<tokio::sync::Mutex<McpSession>>;

/// The MCP servers among `tools`.
pub(crate) fn mcp_configs(tools: &[Value]) -> Vec<McpServerConfig> {
    tools
        .iter()
        .filter(|tool| is_mcp_tool(tool))
        .filter_map(|tool| serde_json::from_value(tool.clone()).ok())
        .collect()
}

/// The tools of the MCP servers among `tools`, connecting when the session
/// is not already connected to exactly those servers.
pub(crate) async fn mcp_tools_for(shared: &SharedMcp, tools: &[Value]) -> Result<McpTools, String> {
    let configs = mcp_configs(tools);
    // Taken even with no servers to connect: a call the client has just
    // approved holds it until its result is in the conversation.
    let mut session = shared.lock().await;
    if configs.is_empty() {
        return Ok(McpTools::default());
    }
    if session.configs != configs {
        session.tools = McpTools::connect(&configs, &McpAccess::from_env()).await?;
        session.configs = configs;
    }
    Ok(session.tools.clone())
}

/// Run the MCP call the client approved, outside any response: an
/// `mcp_call` item joins the conversation in progress and is finished with
/// the tool's output or error (`response.mcp_call.in_progress`, then
/// `.completed` or `.failed`, and `response.output_item.done` naming the
/// response that asked). The session's MCP connection is held for the
/// call, so a response created meanwhile waits for the result. As with
/// OpenAI, no response follows by itself: the client sends
/// `response.create` to have the result read.
pub(crate) async fn run_approved_call(
    out: Outbound,
    items: Arc<Mutex<ItemStore>>,
    session: tokio::sync::OwnedMutexGuard<McpSession>,
    request_id: String,
) {
    let Some(ItemKind::McpApprovalRequest {
        server_label,
        name,
        arguments,
        response_id,
    }) = lock_items(&items)
        .get(&request_id)
        .map(|item| item.kind.clone())
    else {
        return;
    };
    let item_id = out.ids.next("item");
    let item = |output: Option<String>, error: Option<String>, status: ItemStatus| {
        Item::new(
            item_id.clone(),
            ItemKind::McpCall {
                server_label: server_label.clone(),
                name: name.clone(),
                arguments: arguments.clone(),
                output,
                error,
                approval_request_id: Some(request_id.clone()),
            },
            status,
        )
    };
    let started = item(None, None, ItemStatus::InProgress);
    let started_json = started.to_json();
    let previous = match lock_items(&items).insert(started, &Position::End) {
        Ok(previous) => previous,
        Err(err) => {
            warn!("realtime approved MCP call not stored: {}", err.message);
            return;
        }
    };
    out.event(
        "conversation.item.added",
        json!({"previous_item_id": previous, "item": started_json}),
    );
    let ids = json!({"response_id": response_id, "item_id": item_id, "output_index": 0});
    out.event("response.mcp_call.in_progress", ids.clone());
    let finished = match session.tools.call(&name, &arguments).await {
        Ok(output) => {
            out.event("response.mcp_call.completed", ids);
            item(Some(output), None, ItemStatus::Completed)
        }
        Err(error) => {
            out.event("response.mcp_call.failed", ids);
            item(None, Some(error), ItemStatus::Completed)
        }
    };
    let json = finished.to_json();
    if let Some(stored) = lock_items(&items).get_mut(&item_id) {
        *stored = finished;
    }
    // The result is in the conversation: a waiting response may read it.
    drop(session);
    out.event(
        "response.output_item.done",
        json!({"response_id": response_id, "output_index": 0, "item": json}),
    );
    out.event(
        "conversation.item.done",
        json!({"previous_item_id": previous, "item": json}),
    );
}

/// A user turn's transcription left to the response that hears it: LFM3-Audio
/// transcribes the turn inside its reply round, as the voice socket does,
/// rather than as a second request beside it.
pub(crate) struct PendingTranscript {
    pub(crate) ready: tokio::sync::watch::Sender<bool>,
    /// Whether the client asked for transcription events.
    pub(crate) emit: bool,
    pub(crate) audio_secs: f32,
}

pub(crate) type PendingTranscripts =
    Arc<Mutex<std::collections::HashMap<String, PendingTranscript>>>;

/// A response's claim on one pending transcript; dropped unfinished (the
/// response failed or was cancelled), it goes back for the session to run.
struct TranscriptClaim {
    pending: PendingTranscripts,
    entry: Option<(String, PendingTranscript)>,
}

impl TranscriptClaim {
    fn take(pending: &PendingTranscripts, item_id: &str) -> Option<Self> {
        let entry = pending
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(item_id)?;
        Some(Self {
            pending: pending.clone(),
            entry: Some((item_id.to_string(), entry)),
        })
    }

    fn finish(mut self) -> Option<(String, PendingTranscript)> {
        self.entry.take()
    }
}

impl Drop for TranscriptClaim {
    fn drop(&mut self) {
        if let Some((item_id, entry)) = self.entry.take() {
            self.pending
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .insert(item_id, entry);
        }
    }
}

pub(crate) fn lock_items(items: &Mutex<ItemStore>) -> std::sync::MutexGuard<'_, ItemStore> {
    items.lock().unwrap_or_else(|poison| poison.into_inner())
}

struct MessageState {
    item_id: String,
    output_index: usize,
    transcript: String,
    audio_ms: u64,
}

#[derive(Default)]
struct EmitterState {
    message: Option<MessageState>,
    next_output_index: usize,
    outputs: Vec<(usize, Value)>,
    usage: Usage,
}

/// Emits one response's output events and records its items.
#[derive(Clone)]
pub(crate) struct Emitter {
    out: Outbound,
    items: Arc<Mutex<ItemStore>>,
    plan: Arc<ResponsePlan>,
    control: TurnControl,
    runtime: Arc<RuntimeService>,
    state: Arc<Mutex<EmitterState>>,
}

impl Emitter {
    pub(crate) fn new(
        ctx: &ResponseContext,
        plan: Arc<ResponsePlan>,
        control: TurnControl,
    ) -> Self {
        Self {
            out: ctx.out.clone(),
            items: ctx.items.clone(),
            plan,
            control,
            runtime: ctx.state.runtime.clone(),
            state: Arc::default(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, EmitterState> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn audio_out(&self) -> bool {
        self.plan.modality == Modality::Audio
    }

    fn add_usage(&self, add: impl FnOnce(&mut Usage)) {
        add(&mut self.lock().usage);
    }

    /// Insert `item` at the end of the conversation and announce it.
    fn add_to_conversation(&self, item: Item) {
        let json = item.to_json();
        let previous = match lock_items(&self.items).insert(item, &Position::End) {
            Ok(previous) => previous,
            Err(err) => {
                warn!("realtime response item not stored: {}", err.message);
                return;
            }
        };
        self.out.event(
            "conversation.item.added",
            json!({"previous_item_id": previous, "item": json}),
        );
    }

    /// Store `item`'s final state and announce it done.
    fn finish_in_conversation(&self, item: Item) {
        let json = item.to_json();
        let previous = {
            let mut items = lock_items(&self.items);
            let ids: Vec<String> = items
                .items()
                .iter()
                .map(|stored| stored.id.clone())
                .collect();
            let previous = ids
                .iter()
                .position(|id| *id == item.id)
                .and_then(|index| index.checked_sub(1))
                .map(|index| ids[index].clone());
            if let Some(stored) = items.get_mut(&item.id) {
                *stored = item;
            }
            previous
        };
        self.out.event(
            "conversation.item.done",
            json!({"previous_item_id": previous, "item": json}),
        );
    }

    /// Open the assistant message, once: its output item, conversation item
    /// and content part.
    fn open_message(&self) -> (String, usize) {
        let mut state = self.lock();
        if let Some(message) = state.message.as_ref() {
            return (message.item_id.clone(), message.output_index);
        }
        let item_id = self.out.ids.next("item");
        let output_index = state.next_output_index;
        state.next_output_index += 1;
        state.message = Some(MessageState {
            item_id: item_id.clone(),
            output_index,
            transcript: String::new(),
            audio_ms: 0,
        });
        let mut item = Item::new(
            item_id.clone(),
            ItemKind::Message {
                role: Role::Assistant,
                content: Vec::new(),
            },
            ItemStatus::InProgress,
        );
        item.reply = Some(self.control.clone());
        self.out.event(
            "response.output_item.added",
            json!({"response_id": self.plan.id, "output_index": output_index, "item": item.to_json()}),
        );
        if self.plan.default_conversation {
            self.add_to_conversation(item);
        }
        let part = if self.audio_out() {
            json!({"type": "audio", "transcript": ""})
        } else {
            json!({"type": "text", "text": ""})
        };
        self.out.event(
            "response.content_part.added",
            json!({"response_id": self.plan.id, "item_id": item_id, "output_index": output_index,
                   "content_index": 0, "part": part}),
        );
        (item_id, output_index)
    }

    /// More of the reply's text: its audio transcript, or its text output.
    pub(crate) fn text_delta(&self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        let (item_id, output_index) = self.open_message();
        if let Some(message) = self.lock().message.as_mut() {
            message.transcript.push_str(delta);
        }
        let event_type = if self.audio_out() {
            "response.output_audio_transcript.delta"
        } else {
            "response.output_text.delta"
        };
        self.out.event(
            event_type,
            json!({"response_id": self.plan.id, "item_id": item_id, "output_index": output_index,
                   "content_index": 0, "delta": delta}),
        );
    }

    /// One encoded audio delta. `account` records it on the response's
    /// playback clock (the unified path; `speak_reply` does it itself).
    pub(crate) async fn audio_delta(
        &self,
        bytes: Vec<u8>,
        duration_ms: u64,
        account: bool,
    ) -> Result<(), String> {
        let (item_id, output_index) = self.open_message();
        let event = server_event(
            &self.out.ids,
            "response.output_audio.delta",
            json!({"response_id": self.plan.id, "item_id": item_id, "output_index": output_index,
                   "content_index": 0, "delta": base64(&bytes)}),
        );
        self.out
            .audio(self.plan.audio_generation, event, bytes.len(), duration_ms)
            .await
            .map_err(|err| format!("Outbound audio delivery failed: {err:?}"))?;
        {
            let mut state = self.lock();
            if let Some(message) = state.message.as_mut() {
                message.audio_ms += duration_ms;
            }
            state.usage.output_audio_ms += duration_ms;
        }
        if account {
            self.control
                .audio_sent(&self.runtime, Duration::from_millis(duration_ms));
        }
        Ok(())
    }

    /// Close the assistant message, if open: its `.done` events and final
    /// item. A message the client truncated keeps the heard transcript.
    fn close_message(&self, status: ItemStatus) {
        let Some(message) = self.lock().message.take() else {
            return;
        };
        let truncated = self.control.reply().heard_ms.is_some();
        let transcript = if truncated {
            lock_items(&self.items)
                .get(&message.item_id)
                .and_then(Item::text)
                .unwrap_or_default()
        } else {
            message.transcript.trim().to_string()
        };
        let ids = json!({"response_id": self.plan.id, "item_id": message.item_id,
                         "output_index": message.output_index, "content_index": 0});
        let with = |extra: Value| {
            let mut fields = ids.clone();
            if let (Value::Object(fields), Value::Object(extra)) = (&mut fields, extra) {
                fields.extend(extra);
            }
            fields
        };
        let (part, content) = if self.audio_out() {
            self.out.event("response.output_audio.done", ids.clone());
            self.out.event(
                "response.output_audio_transcript.done",
                with(json!({"transcript": transcript})),
            );
            (
                json!({"type": "audio", "transcript": transcript}),
                ContentPart::OutputAudio {
                    transcript: transcript.clone(),
                },
            )
        } else {
            self.out.event(
                "response.output_text.done",
                with(json!({"text": transcript})),
            );
            (
                json!({"type": "text", "text": transcript}),
                ContentPart::OutputText(transcript.clone()),
            )
        };
        self.out
            .event("response.content_part.done", with(json!({"part": part})));
        let mut item = Item::new(
            message.item_id.clone(),
            ItemKind::Message {
                role: Role::Assistant,
                content: vec![content],
            },
            status,
        );
        item.reply = Some(self.control.clone());
        item.audio_ms = message.audio_ms;
        let json = item.to_json();
        self.out.event(
            "response.output_item.done",
            json!({"response_id": self.plan.id, "output_index": message.output_index, "item": json}),
        );
        if self.plan.default_conversation {
            self.finish_in_conversation(item);
        }
        self.lock().outputs.push((message.output_index, json));
    }

    /// The function calls a reply made, after its message.
    pub(crate) fn function_calls(&self, calls: &[ToolCall]) {
        if calls.is_empty() {
            return;
        }
        self.close_message(ItemStatus::Completed);
        for call in calls {
            let item_id = self.out.ids.next("item");
            let call_id = if call.id.trim().is_empty() {
                self.out.ids.next("call")
            } else {
                call.id.clone()
            };
            let output_index = {
                let mut state = self.lock();
                state.next_output_index += 1;
                state.next_output_index - 1
            };
            let item = |arguments: &str, status: ItemStatus| {
                Item::new(
                    item_id.clone(),
                    ItemKind::FunctionCall {
                        call_id: call_id.clone(),
                        name: call.function.name.clone(),
                        arguments: arguments.to_string(),
                    },
                    status,
                )
            };
            let started = item("", ItemStatus::InProgress);
            self.out.event(
                "response.output_item.added",
                json!({"response_id": self.plan.id, "output_index": output_index, "item": started.to_json()}),
            );
            if self.plan.default_conversation {
                self.add_to_conversation(started);
            }
            let ids = json!({"response_id": self.plan.id, "item_id": item_id,
                             "output_index": output_index, "call_id": call_id});
            let mut delta = ids.clone();
            delta["delta"] = json!(call.function.arguments);
            self.out
                .event("response.function_call_arguments.delta", delta);
            let mut done = ids;
            done["name"] = json!(call.function.name);
            done["arguments"] = json!(call.function.arguments);
            self.out
                .event("response.function_call_arguments.done", done);
            let finished = item(&call.function.arguments, ItemStatus::Completed);
            let json = finished.to_json();
            self.out.event(
                "response.output_item.done",
                json!({"response_id": self.plan.id, "output_index": output_index, "item": json}),
            );
            if self.plan.default_conversation {
                self.finish_in_conversation(finished);
            }
            self.lock().outputs.push((output_index, json));
        }
    }

    /// The calls a reply made to MCP tools that wait for the client's
    /// approval, each as an `mcp_approval_request` output item. The client
    /// answers with an `mcp_approval_response` item, which runs the call or
    /// declines it.
    pub(crate) fn mcp_approval_requests(&self, calls: &[ToolCall], mcp: &McpTools) {
        if calls.is_empty() {
            return;
        }
        self.close_message(ItemStatus::Completed);
        for call in calls {
            let output_index = {
                let mut state = self.lock();
                state.next_output_index += 1;
                state.next_output_index - 1
            };
            let item = Item::new(
                self.out.ids.next("mcpr"),
                ItemKind::McpApprovalRequest {
                    server_label: mcp
                        .server_of(&call.function.name)
                        .unwrap_or_default()
                        .to_string(),
                    name: call.function.name.clone(),
                    arguments: call.function.arguments.clone(),
                    response_id: self.plan.id.clone(),
                },
                ItemStatus::Completed,
            );
            let json = item.to_json();
            self.out.event(
                "response.output_item.added",
                json!({"response_id": self.plan.id, "output_index": output_index, "item": json}),
            );
            if self.plan.default_conversation {
                self.add_to_conversation(item.clone());
            }
            self.out.event(
                "response.output_item.done",
                json!({"response_id": self.plan.id, "output_index": output_index, "item": json}),
            );
            if self.plan.default_conversation {
                self.finish_in_conversation(item);
            }
            self.lock().outputs.push((output_index, json));
        }
    }

    /// Run the calls a reply made to MCP tools, each as an `mcp_call`
    /// output item that ends with the tool's output or its error. The
    /// response ends after them: the client asks for the next one, which
    /// reads the results.
    pub(crate) async fn mcp_calls(&self, calls: &[ToolCall], mcp: &McpTools) {
        if calls.is_empty() {
            return;
        }
        self.close_message(ItemStatus::Completed);
        for call in calls {
            let item_id = self.out.ids.next("item");
            let output_index = {
                let mut state = self.lock();
                state.next_output_index += 1;
                state.next_output_index - 1
            };
            let item = |output: Option<String>, error: Option<String>, status: ItemStatus| {
                Item::new(
                    item_id.clone(),
                    ItemKind::McpCall {
                        server_label: mcp
                            .server_of(&call.function.name)
                            .unwrap_or_default()
                            .to_string(),
                        name: call.function.name.clone(),
                        arguments: call.function.arguments.clone(),
                        output,
                        error,
                        approval_request_id: None,
                    },
                    status,
                )
            };
            let started = item(None, None, ItemStatus::InProgress);
            self.out.event(
                "response.output_item.added",
                json!({"response_id": self.plan.id, "output_index": output_index, "item": started.to_json()}),
            );
            if self.plan.default_conversation {
                self.add_to_conversation(started);
            }
            let ids = json!({"response_id": self.plan.id, "item_id": item_id, "output_index": output_index});
            let mut delta = ids.clone();
            delta["delta"] = json!(call.function.arguments);
            self.out.event("response.mcp_call_arguments.delta", delta);
            let mut done = ids.clone();
            done["arguments"] = json!(call.function.arguments);
            self.out.event("response.mcp_call_arguments.done", done);
            self.out.event("response.mcp_call.in_progress", ids.clone());

            let result = mcp
                .call(&call.function.name, &call.function.arguments)
                .await;
            let finished = match result {
                Ok(output) => {
                    self.out.event("response.mcp_call.completed", ids);
                    item(Some(output), None, ItemStatus::Completed)
                }
                Err(error) => {
                    self.out.event("response.mcp_call.failed", ids);
                    item(None, Some(error), ItemStatus::Completed)
                }
            };
            let json = finished.to_json();
            self.out.event(
                "response.output_item.done",
                json!({"response_id": self.plan.id, "output_index": output_index, "item": json}),
            );
            if self.plan.default_conversation {
                self.finish_in_conversation(finished);
            }
            self.lock().outputs.push((output_index, json));
        }
    }

    /// What the response used so far.
    pub(crate) fn usage(&self) -> Usage {
        self.lock().usage.clone()
    }

    /// Close what is open and send `response.done`.
    pub(crate) fn finish(&self, outcome: &Outcome) -> ResponseSummary {
        let item_status = match outcome {
            Outcome::Completed => ItemStatus::Completed,
            _ => ItemStatus::Incomplete,
        };
        self.close_message(item_status);
        let (status, details) = match outcome {
            Outcome::Completed => ("completed", Value::Null),
            Outcome::Incomplete => (
                "incomplete",
                json!({"type": "incomplete", "reason": "max_output_tokens"}),
            ),
            Outcome::Cancelled(reason) => {
                ("cancelled", json!({"type": "cancelled", "reason": reason}))
            }
            Outcome::Failed(message) => (
                "failed",
                json!({"type": "failed", "error": {"type": "server_error", "code": "response_failed", "message": message}}),
            ),
        };
        let (output, usage, spoke) = {
            let mut state = self.lock();
            state.outputs.sort_by_key(|(index, _)| *index);
            (
                state
                    .outputs
                    .iter()
                    .map(|(_, item)| item.clone())
                    .collect::<Vec<_>>(),
                state.usage.clone(),
                state.usage.output_audio_ms > 0,
            )
        };
        let text = output
            .iter()
            .filter(|item| item["type"] == "message")
            .filter_map(|item| {
                let part = &item["content"][0];
                part.get("transcript")
                    .or_else(|| part.get("text"))
                    .and_then(Value::as_str)
            })
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        self.out.event(
            "response.done",
            json!({"response": self.plan.response_json(status, details, output, usage.to_json())}),
        );
        ResponseSummary {
            spoke,
            status,
            text: (!text.is_empty()).then_some(text),
        }
    }
}

/// `speak_reply`'s sink for OpenAI Realtime: speech as base64 deltas in the
/// session's output format, the visible reply text as transcript deltas.
pub(crate) struct OpenAiReplySink {
    emitter: Emitter,
    format: AudioFormat,
    encoder: Option<OutputEncoder>,
    sent_text: String,
}

impl OpenAiReplySink {
    pub(crate) fn new(emitter: Emitter, format: AudioFormat) -> Self {
        Self {
            emitter,
            format,
            encoder: None,
            sent_text: String::new(),
        }
    }
}

impl ReplySink for OpenAiReplySink {
    fn speech_started(&mut self, model_rate: u32) -> Result<(), String> {
        self.encoder = Some(OutputEncoder::new(self.format, model_rate)?);
        Ok(())
    }

    async fn speech(
        &mut self,
        samples: &[f32],
        _model_rate: u32,
        is_final: bool,
    ) -> Result<bool, String> {
        let Some(encoder) = self.encoder.as_mut() else {
            return Ok(false);
        };
        let deltas: Vec<(Vec<u8>, u64)> = encoder
            .push(samples, is_final)?
            .into_iter()
            .map(|delta| {
                let ms = encoder.duration_ms(delta.len());
                (delta, ms)
            })
            .collect();
        for (delta, ms) in deltas {
            self.emitter.audio_delta(delta, ms, false).await?;
        }
        Ok(!samples.is_empty())
    }

    fn text(&mut self, visible: &str) {
        if let Some(rest) = visible.strip_prefix(self.sent_text.as_str()) {
            if !rest.is_empty() {
                self.emitter.text_delta(rest);
                self.sent_text = visible.to_string();
            }
        }
    }

    fn speech_done(&mut self) {}
}

/// Wait until every user audio item in `items` has its transcript, then
/// take the items again with their transcripts. `heard` is a reply by a
/// chat model that hears: it reads the speech an item still holds, so only
/// items whose speech was dropped are waited for.
async fn with_transcripts(
    ctx: &ResponseContext,
    items: Vec<Item>,
    skip: Option<&str>,
    heard: bool,
) -> Vec<Item> {
    for item in &items {
        if Some(item.id.as_str()) == skip
            || !item.awaits_transcript()
            || (heard && item.audio.is_some())
        {
            continue;
        }
        if let Some(mut ready) = item.transcript_ready.clone() {
            if tokio::time::timeout(TRANSCRIPT_WAIT, ready.wait_for(|ready| *ready))
                .await
                .is_err()
            {
                warn!(item_id = %item.id, "realtime transcript did not arrive in time");
            }
        }
    }
    let store = lock_items(&ctx.items);
    items
        .into_iter()
        .map(|item| store.get(&item.id).cloned().unwrap_or(item))
        .collect()
}

/// The items a response reads: its `input`, or the conversation so far.
fn prompt_items(ctx: &ResponseContext, plan: &ResponsePlan) -> Vec<Item> {
    match &plan.input {
        Some(items) => items.clone(),
        None => lock_items(&ctx.items).items().to_vec(),
    }
}

/// The system prompt: the instructions, then the conversation's system
/// messages (chat templates take one system turn, at the start), then a
/// hint for a required or named tool when `hint_tool_choice` (the unified
/// audio model's reply cannot be opened with a call, so it is asked).
fn system_prompt(plan: &ResponsePlan, items: &[Item], hint_tool_choice: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !plan.instructions.trim().is_empty() {
        parts.push(plan.instructions.trim().to_string());
    }
    parts.extend(
        items
            .iter()
            .filter(|item| item.role() == Some(Role::System))
            .filter_map(Item::text),
    );
    if hint_tool_choice {
        match &plan.tool_choice {
            Value::String(choice) if choice == "required" => {
                parts.push("Answer by calling one of the available functions.".to_string())
            }
            Value::Object(choice) => {
                if let Some(name) = choice
                    .get("name")
                    .or_else(|| {
                        choice
                            .get("function")
                            .and_then(|function| function.get("name"))
                    })
                    .and_then(Value::as_str)
                {
                    parts.push(format!("Answer by calling the function `{name}`."));
                }
            }
            _ => {}
        }
    }
    parts.join("\n\n")
}

fn tools_for(plan: &ResponsePlan) -> Vec<Value> {
    if plan.tool_choice.as_str() == Some("none") {
        return Vec::new();
    }
    plan.tools
        .iter()
        .filter(|tool| !is_mcp_tool(tool))
        .map(chat_tool)
        .collect()
}

fn user_audio_ms(items: &[Item]) -> u64 {
    items
        .iter()
        .filter(|item| item.role() == Some(Role::User))
        .filter_map(|item| item.audio.as_ref())
        .map(|audio| audio.samples.len() as u64 * 1_000 / u64::from(audio.sample_rate.max(1)))
        .sum()
}

/// The most clips one reply by a chat model that hears is given: the
/// model's limit for a request.
const MAX_HEARD_CLIPS: usize = 64;

/// The conversation as the agent runtime's messages: the user's and the
/// assistant's words, the calls made and their results. System messages
/// are part of the instructions.
fn agent_conversation(items: &[Item]) -> Vec<MemoryMessage> {
    conversation_of(items, Item::text)
}

/// The conversation for a chat model that hears, and its clips in order.
/// A user item that still holds its speech is that speech (the newest
/// [`MAX_HEARD_CLIPS`] of them); every other message is its words, as in
/// [`agent_conversation`].
fn heard_conversation(items: &[Item]) -> Result<(Vec<MemoryMessage>, Vec<ChatMediaInput>), String> {
    let spoken = |item: &&Item| item.role() == Some(Role::User) && item.audio.is_some();
    let skipped = items
        .iter()
        .filter(spoken)
        .count()
        .saturating_sub(MAX_HEARD_CLIPS);
    let heard = items
        .iter()
        .filter(spoken)
        .skip(skipped)
        .map(|item| item.id.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut clips = Vec::with_capacity(heard.len());
    for item in items.iter().filter(|item| heard.contains(item.id.as_str())) {
        let Some(audio) = &item.audio else { continue };
        clips.push(ChatMediaInput {
            kind: ChatMediaKind::Audio,
            source: format!(
                "data:audio/wav;base64,{}",
                base64(&wav(&audio.samples, audio.sample_rate)?)
            ),
        });
    }
    let conversation = conversation_of(items, |item| {
        if heard.contains(item.id.as_str()) {
            Some(CHAT_AUDIO_PLACEHOLDER.to_string())
        } else {
            // Words never stand for a clip.
            item.text()
                .map(|text| text.replace(CHAT_AUDIO_PLACEHOLDER, "audio"))
        }
    });
    Ok((conversation, clips))
}

fn conversation_of(items: &[Item], words: impl Fn(&Item) -> Option<String>) -> Vec<MemoryMessage> {
    let mut conversation: Vec<MemoryMessage> = Vec::with_capacity(items.len() + 1);
    for item in items {
        match &item.kind {
            ItemKind::Message {
                role: Role::System, ..
            } => {}
            ItemKind::Message { role, .. } => {
                if let Some(text) = words(item) {
                    let role = match role {
                        Role::Assistant => MemoryMessageRole::Assistant,
                        _ => MemoryMessageRole::User,
                    };
                    conversation.push(MemoryMessage::new(role, text));
                }
            }
            ItemKind::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                let call = izwi_agent::ToolCall {
                    id: call_id.clone(),
                    name: name.clone(),
                    arguments: arguments.clone(),
                };
                // Consecutive calls are one assistant turn.
                match conversation.last_mut() {
                    Some(last)
                        if last.role == MemoryMessageRole::Assistant
                            && !last.tool_calls.is_empty() =>
                    {
                        last.tool_calls.push(call)
                    }
                    _ => conversation.push(MemoryMessage::assistant_calls("", vec![call])),
                }
            }
            ItemKind::FunctionCallOutput { call_id, output } => {
                conversation.push(MemoryMessage::tool(call_id.clone(), output.clone()));
            }
            // A call the client declined: the call and the refusal. An
            // approved one is its `mcp_call` item; one not yet answered
            // has not happened.
            ItemKind::McpApprovalRequest {
                name, arguments, ..
            } => {
                let declined = items.iter().find_map(|other| match &other.kind {
                    ItemKind::McpApprovalResponse {
                        approval_request_id,
                        approve: false,
                        reason,
                    } if *approval_request_id == item.id => Some(reason.clone()),
                    _ => None,
                });
                let Some(reason) = declined else {
                    continue;
                };
                conversation.push(MemoryMessage::assistant_calls(
                    "",
                    vec![izwi_agent::ToolCall {
                        id: item.id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                    }],
                ));
                conversation.push(MemoryMessage::tool(
                    item.id.clone(),
                    match reason.filter(|reason| !reason.trim().is_empty()) {
                        Some(reason) => format!("The user declined this call: {reason}"),
                        None => "The user declined this call.".to_string(),
                    },
                ));
            }
            ItemKind::McpApprovalResponse { .. } => {}
            // A call the server ran: the call and what came back.
            ItemKind::McpCall {
                name,
                arguments,
                output,
                error,
                ..
            } => {
                let Some(result) = output.clone().or_else(|| error.clone()) else {
                    continue;
                };
                conversation.push(MemoryMessage::assistant_calls(
                    "",
                    vec![izwi_agent::ToolCall {
                        id: item.id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                    }],
                ));
                conversation.push(MemoryMessage::tool(item.id.clone(), result));
            }
        }
    }
    // A response with no user turn yet (a greeting asked for with
    // `response.create` instructions) still needs one: chat templates
    // refuse a prompt without a user query.
    if !conversation
        .iter()
        .any(|message| message.role == MemoryMessageRole::User)
    {
        conversation.insert(0, MemoryMessage::user(OPENING_TURN));
    }
    conversation
}

/// The user turn of a conversation that has none yet.
const OPENING_TURN: &str = "(The user has joined the conversation.)";

/// Run one response to its end and send `response.done`.
pub(crate) async fn run_response(
    ctx: ResponseContext,
    plan: Arc<ResponsePlan>,
    control: TurnControl,
) -> ResponseSummary {
    let emitter = Emitter::new(&ctx, plan.clone(), control.clone());
    let timeout = Duration::from_secs(ctx.state.request_timeout_secs.max(1));
    let work = async {
        match &ctx.profile.mode {
            ProfileMode::Modular { .. } => run_modular(&ctx, &plan, &emitter, &control).await,
            ProfileMode::Unified { .. } => run_unified(&ctx, &plan, &emitter, &control).await,
        }
    };
    let outcome = tokio::select! {
        biased;
        _ = control.cancelled() => Outcome::Cancelled(control.reason().unwrap_or_else(|| "client_cancelled".to_string())),
        result = tokio::time::timeout(timeout, work) => match result {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(err)) => Outcome::Failed(err),
            Err(_) => Outcome::Failed(format!("The response timed out after {} seconds", timeout.as_secs())),
        },
    };
    let summary = emitter.finish(&outcome);
    ctx.usage.commit(&response_usage(
        &ctx.profile,
        &emitter.usage(),
        summary.status,
    ));
    summary
}

/// What a response used, as the quota hook is told it: the reply model's
/// text tokens and the audio it spoke. A unified model also heard the turn's
/// audio; a modular response's input audio is what its transcriptions
/// heard, and they commit it.
fn response_usage(profile: &RealtimeProfile, usage: &Usage, status: &str) -> InferenceUsage {
    let mut committed = InferenceUsage::tokens(
        izwi_hooks::usage_keys::route_class::REALTIME,
        profile.reply_model().dir_name(),
        usage.input_text_tokens,
        usage.output_text_tokens,
    )
    .with_audio_output(usage.output_audio_ms as f64 / 1000.0)
    .with_outcome(match status {
        "completed" | "incomplete" => UsageOutcome::Completed,
        "cancelled" => UsageOutcome::Cancelled,
        _ => UsageOutcome::Failed,
    });
    if profile.is_unified() {
        committed = committed.with_audio_input(usage.input_audio_ms as f64 / 1000.0);
    }
    committed
}

/// A modular response: the chat model writes, `speak_reply` speaks.
async fn run_modular(
    ctx: &ResponseContext,
    plan: &ResponsePlan,
    emitter: &Emitter,
    control: &TurnControl,
) -> Result<Outcome, String> {
    let ProfileMode::Modular { text, tts, .. } = &ctx.profile.mode else {
        return Err("Not a modular profile".to_string());
    };
    let (text, tts) = (*text, *tts);
    // The session's MCP connection first: a call the client has just
    // approved holds it until its result is in the conversation, so the
    // prompt read next carries that result.
    let mcp = if plan.tool_choice.as_str() == Some("none") {
        mcp_tools_for(&ctx.mcp, &[]).await?
    } else {
        mcp_tools_for(&ctx.mcp, &plan.tools).await?
    };
    // A chat model that hears is given the user's speech itself; the
    // transcripts are for the client and for turns whose speech is gone.
    let hears = crate::app::chat_content::variant_accepts_audio_input(text);
    let items = with_transcripts(ctx, prompt_items(ctx, plan), None, hears).await;
    let (conversation, clips) = if hears {
        heard_conversation(&items)?
    } else {
        (agent_conversation(&items), Vec::new())
    };
    // Tools for a model without a tool template are refused, as on the chat
    // routes, rather than dropped. A required or named tool opens the reply.
    let mut tools = tools_for(plan);
    for tool in mcp.function_definitions() {
        let name = &tool["function"]["name"];
        if tools.iter().any(|other| &other["function"]["name"] == name) {
            return Err(format!(
                "MCP tool {name} has the name of one of the session's function tools"
            ));
        }
        tools.push(tool);
    }
    let tool_plan = if tools.is_empty() {
        None
    } else {
        let dialect = ToolCallFormat::of(text).ok_or_else(|| {
            format!(
                "Model {} has no tool-calling chat template; remove `tools` or send `tool_choice: \"none\"`",
                text.dir_name()
            )
        })?;
        let choice = ToolChoice::parse(Some(&plan.tool_choice)).map_err(str::to_string)?;
        Some(ToolPlan::new(dialect, tools.clone(), choice, true)?)
    };
    let choice = match &tool_plan {
        Some(tool_plan) => tool_plan.choice.clone(),
        None => ToolChoice::Auto,
    };
    let system = system_prompt(plan, &items, false);
    emitter.add_usage(|usage| usage.input_audio_ms += user_audio_ms(&items));

    let audio_out = plan.modality == Modality::Audio;
    let (deltas, delta_rx) = mpsc::unbounded_channel::<String>();
    let state = &ctx.state;
    let max_tokens = plan
        .max_output_tokens
        .unwrap_or(DEFAULT_MODULAR_MAX_TOKENS)
        .clamp(1, 8_192);

    // The reply runs on the agent runtime. The client's function tools are
    // declared, not run: a reply that calls them ends with the calls
    // pending, which the client answers with `function_call_output` items
    // and a new `response.create`.
    let chat = async {
        ctx.model_leases
            .hold(&state.runtime, text)
            .await
            .map_err(|err| model_load_error("chat", err))?;
        let mut registry = ToolRegistry::new();
        for tool in &tools {
            registry.declare_external(tool.clone());
        }
        let agents = AgentSet::single(AgentDefinition::new(
            "realtime",
            "assistant",
            system,
            text.dir_name(),
        ));
        let session = AgentSession {
            id: ctx.correlation_id.clone(),
            agent_id: "realtime".to_string(),
            thread_id: ctx.correlation_id.clone(),
            created_at: 0,
            updated_at: 0,
        };
        // The session's items are the conversation; nothing is read from
        // or written to the chat store.
        let memory = ThreadMemory::new(state.chat_store.clone(), ctx.scope.clone(), None);
        let backend = ChatAgentBackend::new(state, ctx.correlation_id.clone())
            .with_tool_choice(choice)
            .with_clips(clips);
        let (cancel, _cancel_link) = cancel_with(control);
        let (events, heard) = mpsc::unbounded_channel();
        let turn = TurnContext {
            agents: &agents,
            memory: &memory,
            model: &backend,
            tools: &registry,
            events: TurnEvents::new(events),
            cancel,
            background: BackgroundResults::default(),
            confirmed: izwi_agent::TurnGate::opened(),
        };
        let run = AgentEngine.run_conversation(
            &turn,
            &session,
            Vec::new(),
            conversation,
            "",
            None,
            AgentTurnOptions {
                max_output_tokens: max_tokens,
                persist_assistant_reply: false,
                ..AgentTurnOptions::default()
            },
        );
        let mut reasoning = ReasoningFilter::default();
        let mut trace = TurnTrace::start("realtime", &ctx.correlation_id);
        let result = drive_turn(run, heard, |event| {
            trace.on_event(&event);
            let AgentEvent::TextDelta { text } = event else {
                return;
            };
            if audio_out {
                let _ = deltas.send(text);
            } else {
                emitter.text_delta(&reasoning.push(&text));
            }
        })
        .await;
        trace.finish(match &result {
            Ok(result) => finish_name(result.finish),
            Err(_) => "error",
        });
        let result = result.map_err(|err| match err {
            AgentError::Model(message) => format!("Chat failed: {message}"),
            other => other.to_string(),
        })?;
        if !audio_out {
            emitter.text_delta(&reasoning.finish());
        }
        drop(deltas);
        Ok::<_, String>((result, backend.usage()))
    };
    let speech = async {
        if !audio_out {
            return Ok(());
        }
        let mut sink = OpenAiReplySink::new(emitter.clone(), plan.output_format);
        speak_reply(
            state,
            &mut sink,
            control,
            delta_rx,
            Instant::now(),
            |text| {
                SegmentSynthesis::start(
                    state,
                    &ctx.correlation_id,
                    tts,
                    plan.voice.clone(),
                    &ctx.model_leases,
                    text,
                )
            },
        )
        .await
    };
    let ((result, used), ()) = tokio::try_join!(chat, speech)?;
    emitter.add_usage(|usage| {
        usage.input_text_tokens += used.prompt_tokens;
        usage.cached_tokens += used.cached_prompt_tokens;
        usage.output_text_tokens += used.output_tokens;
    });
    let calls: Vec<ToolCall> = result
        .pending_calls
        .into_iter()
        .map(|call| ToolCall {
            id: call.id,
            kind: "function",
            function: ToolCallFunction {
                name: call.name,
                arguments: call.arguments,
            },
        })
        .collect();
    let (mcp_calls, calls): (Vec<ToolCall>, Vec<ToolCall>) = calls
        .into_iter()
        .partition(|call| mcp.server_of(&call.function.name).is_some());
    // A call waits for approval unless its server's entry says it need not.
    let (asked, mcp_calls): (Vec<ToolCall>, Vec<ToolCall>) =
        mcp_calls.into_iter().partition(|call| {
            let label = mcp.server_of(&call.function.name);
            plan.tools
                .iter()
                .find(|tool| is_mcp_tool(tool) && tool["server_label"].as_str() == label)
                .is_none_or(|tool| mcp_requires_approval(tool, &call.function.name))
        });
    emitter.mcp_approval_requests(&asked, &mcp);
    emitter.mcp_calls(&mcp_calls, &mcp).await;
    emitter.function_calls(&calls);
    Ok(if result.finish == TurnFinish::MaxTokens {
        Outcome::Incomplete
    } else {
        Outcome::Completed
    })
}

/// A function call as LFM3-Audio's template writes one.
fn lfm3_call(name: &str, arguments: &str) -> String {
    let call = serde_json::json!({"function": {"name": name, "arguments": arguments}});
    render_tool_calls(ToolCallFormat::Lfm3Xml, &[call]).unwrap_or_default()
}

/// A unified response: one LFM-Audio round hears the latest user speech in
/// the context of the conversation and speaks its answer.
async fn run_unified(
    ctx: &ResponseContext,
    plan: &ResponsePlan,
    emitter: &Emitter,
    control: &TurnControl,
) -> Result<Outcome, String> {
    let ProfileMode::Unified { s2s, .. } = &ctx.profile.mode else {
        return Err("Not a unified profile".to_string());
    };
    let variant = *s2s;
    let lfm3 = variant.family() == ModelFamily::Lfm3Audio;
    let items = prompt_items(ctx, plan);
    // The latest user speech is heard as audio; earlier turns as text.
    let target = items
        .iter()
        .rposition(|item| item.role() == Some(Role::User) && item.audio.is_some());
    let skip = target.map(|index| items[index].id.clone());
    let claim = skip
        .as_deref()
        .filter(|_| lfm3)
        .and_then(|item_id| TranscriptClaim::take(&ctx.pending_transcripts, item_id));
    let items = with_transcripts(ctx, items, skip.as_deref(), false).await;
    if plan.tools.iter().any(is_mcp_tool) {
        return Err(
            "MCP tools need a profile with a chat model, not a speech-to-speech one".to_string(),
        );
    }
    let tools = if lfm3 { tools_for(plan) } else { Vec::new() };
    if !lfm3 && !plan.tools.is_empty() {
        warn!(model = %variant.dir_name(), "realtime tools ignored: only LFM3-Audio calls tools");
    }

    let mut messages = Vec::new();
    for (index, item) in items.iter().enumerate() {
        if Some(index) == target {
            if !lfm3 {
                // LFM2.5-Audio hears its clip last.
                break;
            }
            messages.push(ChatMessage {
                role: ChatRole::User,
                content: CHAT_AUDIO_PLACEHOLDER.to_string(),
            });
            continue;
        }
        let message = match &item.kind {
            ItemKind::Message {
                role: Role::System, ..
            } => None,
            ItemKind::Message { role, .. } => item.text().map(|text| ChatMessage {
                role: if *role == Role::User {
                    ChatRole::User
                } else {
                    ChatRole::Assistant
                },
                content: text,
            }),
            ItemKind::FunctionCall {
                name, arguments, ..
            } => Some(ChatMessage {
                role: ChatRole::Assistant,
                content: lfm3_call(name, arguments),
            }),
            ItemKind::FunctionCallOutput { output, .. } => Some(ChatMessage {
                role: ChatRole::Tool,
                content: output.clone(),
            }),
            ItemKind::McpCall { .. }
            | ItemKind::McpApprovalRequest { .. }
            | ItemKind::McpApprovalResponse { .. } => None,
        };
        messages.extend(message);
    }
    let (wav_bytes, heard_ms) = match target.and_then(|index| items[index].audio.as_ref()) {
        Some(audio) => (
            wav(&audio.samples, audio.sample_rate)?,
            audio.samples.len() as u64 * 1_000 / u64::from(audio.sample_rate.max(1)),
        ),
        None => (
            wav(&vec![0i16; (24 * SILENT_INPUT_MS) as usize], 24_000)?,
            0,
        ),
    };
    emitter.add_usage(|usage| usage.input_audio_ms += heard_ms);
    let system = system_prompt(plan, &items, !tools.is_empty());

    ctx.model_leases
        .hold(&ctx.state.runtime, variant)
        .await
        .map_err(|err| model_load_error("unified audio", err))?;
    let parser =
        Arc::new(Mutex::new((!tools.is_empty()).then(|| {
            ToolCallParser::new(ToolCallFormat::Lfm3Xml).with_tools(&tools)
        })));
    let encoder: Arc<Mutex<Option<OutputEncoder>>> = Arc::default();
    let audio_out = plan.modality == Modality::Audio;
    let output_format = plan.output_format;
    let sink_parser = parser.clone();
    let sink_encoder = encoder.clone();
    let sink_emitter = emitter.clone();
    let sink_control = control.clone();
    let on_chunk = move |chunk: izwi_core::StreamingOutput| -> futures::future::Either<
        std::future::Ready<izwi_core::Result<()>>,
        std::pin::Pin<Box<dyn std::future::Future<Output = izwi_core::Result<()>> + Send>>,
    > {
        let cancelled = || izwi_core::Error::Cancelled("realtime response cancelled".to_string());
        if sink_control.is_cancelled() {
            return futures::future::Either::Left(std::future::ready(Err(cancelled())));
        }
        if let Some(delta) = chunk.text.as_deref().filter(|delta| !delta.is_empty()) {
            // A step decodes at most one text token.
            sink_emitter.add_usage(|usage| usage.output_text_tokens += 1);
            let visible = match sink_parser
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .as_mut()
            {
                Some(parser) => parser.push(delta).content,
                None => delta.to_string(),
            };
            sink_emitter.text_delta(&visible);
        }
        // A text-only response on a speech model: the speech it generates
        // anyway is not sent (D13, emulated).
        if !audio_out || chunk.samples.is_empty() {
            return futures::future::Either::Left(std::future::ready(Ok(())));
        }
        let deltas = {
            let mut guard = sink_encoder
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if guard.is_none() {
                match OutputEncoder::new(output_format, chunk.sample_rate.max(1)) {
                    Ok(created) => *guard = Some(created),
                    Err(err) => {
                        warn!("realtime unified audio encoder failed: {err}");
                        return futures::future::Either::Left(std::future::ready(Err(cancelled())));
                    }
                }
            }
            let Some(encoder) = guard.as_mut() else {
                return futures::future::Either::Left(std::future::ready(Err(cancelled())));
            };
            match encoder.push(&chunk.samples, false) {
                Ok(deltas) => deltas
                    .into_iter()
                    .map(|delta| {
                        let ms = encoder.duration_ms(delta.len());
                        (delta, ms)
                    })
                    .collect::<Vec<_>>(),
                Err(err) => {
                    warn!("realtime unified audio encoding failed: {err}");
                    return futures::future::Either::Left(std::future::ready(Err(cancelled())));
                }
            }
        };
        let emitter = sink_emitter.clone();
        futures::future::Either::Right(Box::pin(async move {
            for (delta, ms) in deltas {
                emitter
                    .audio_delta(delta, ms, true)
                    .await
                    .map_err(|_| cancelled())?;
            }
            Ok(())
        }))
    };
    let max_tokens = plan
        .max_output_tokens
        .unwrap_or(DEFAULT_UNIFIED_MAX_TOKENS)
        .clamp(1, 4_096);
    let _lane = ctx.lane.lock().await;
    let permit = acquire_stage_permit(&ctx.state).await?;
    let generation = ctx
        .state
        .runtime
        .speech_to_speech_round_streaming_bytes(
            variant,
            &wav_bytes,
            messages,
            tools.clone(),
            claim.is_some(),
            GenerationParams {
                max_tokens,
                speaker: plan.voice.speaker.clone(),
                voice: plan.voice.speaker.clone(),
                ..Default::default()
            },
            Some(&system),
            Some(&ctx.correlation_id),
            permit.runtime_context(),
            |_: &str| {},
            on_chunk,
        )
        .await
        .map_err(|err| format!("Speech-to-speech failed: {err}"))?;
    drop(permit);
    if let Some((item_id, pending)) = claim.and_then(TranscriptClaim::finish) {
        let text = generation
            .input_transcription
            .as_deref()
            .unwrap_or_default()
            .trim()
            .to_string();
        if let Some(item) = lock_items(&ctx.items).get_mut(&item_id) {
            item.set_transcript(&text);
        }
        if pending.emit {
            ctx.out.event(
                "conversation.item.input_audio_transcription.completed",
                json!({"item_id": item_id, "content_index": 0, "transcript": text,
                       "usage": {"type": "duration", "seconds": pending.audio_secs}}),
            );
        }
        let _ = pending.ready.send(true);
    }

    let tail = parser
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .take()
        .map(|mut parser| parser.finish().content)
        .unwrap_or_default();
    emitter.text_delta(&tail);
    let remaining = {
        let mut encoder = encoder.lock().unwrap_or_else(|poison| poison.into_inner());
        match encoder.as_mut() {
            Some(encoder) => encoder
                .push(&[], true)?
                .into_iter()
                .map(|delta| {
                    let ms = encoder.duration_ms(delta.len());
                    (delta, ms)
                })
                .collect::<Vec<_>>(),
            None => Vec::new(),
        }
    };
    for (delta, ms) in remaining {
        emitter.audio_delta(delta, ms, true).await?;
    }
    if !tools.is_empty() {
        let parser = ToolCallParser::new(ToolCallFormat::Lfm3Xml).with_tools(&tools);
        let (_, calls) = parse_answer(parser, &generation.text);
        emitter.function_calls(&calls);
    }
    Ok(Outcome::Completed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_carries_function_and_mcp_calls_with_their_results() {
        let item =
            |id: &str, kind: ItemKind| Item::new(id.to_string(), kind, ItemStatus::Completed);
        let call = |id: &str, name: &str| {
            item(
                id,
                ItemKind::FunctionCall {
                    call_id: format!("call_{name}"),
                    name: name.to_string(),
                    arguments: "{}".to_string(),
                },
            )
        };
        let items = vec![
            call("i1", "a"),
            call("i2", "b"),
            item(
                "i3",
                ItemKind::FunctionCallOutput {
                    call_id: "call_a".to_string(),
                    output: "A".to_string(),
                },
            ),
            item(
                "i4",
                ItemKind::McpCall {
                    server_label: "docs".to_string(),
                    name: "search".to_string(),
                    arguments: r#"{"q":"x"}"#.to_string(),
                    output: None,
                    error: Some("it broke".to_string()),
                    approval_request_id: None,
                },
            ),
            // A call still running has nothing to read yet.
            item(
                "i5",
                ItemKind::McpCall {
                    server_label: "docs".to_string(),
                    name: "search".to_string(),
                    arguments: "{}".to_string(),
                    output: None,
                    error: None,
                    approval_request_id: None,
                },
            ),
        ];
        let conversation = agent_conversation(&items);
        // No user turn yet: the opening turn stands in.
        assert_eq!(conversation[0], MemoryMessage::user(OPENING_TURN));
        // Consecutive function calls are one assistant turn.
        assert_eq!(conversation[1].tool_calls.len(), 2);
        assert_eq!(conversation[2], MemoryMessage::tool("call_a", "A"));
        assert_eq!(conversation[3].tool_calls[0].name, "search");
        assert_eq!(conversation[4], MemoryMessage::tool("i4", "it broke"));
        assert_eq!(conversation.len(), 5);

        let json = items[3].to_json();
        assert_eq!(json["type"], "mcp_call");
        assert_eq!(json["error"]["type"], "tool_execution_error");
        assert!(json["output"].is_null());
    }

    #[test]
    fn a_model_that_hears_is_given_the_speech_an_item_still_holds() {
        let spoken = |id: &str, transcript: Option<&str>, held: bool| {
            let mut item = Item::new(
                id.to_string(),
                ItemKind::Message {
                    role: Role::User,
                    content: vec![ContentPart::InputAudio {
                        transcript: transcript.map(str::to_string),
                    }],
                },
                ItemStatus::Completed,
            );
            item.audio = held.then(|| super::super::items::ItemAudio {
                samples: std::sync::Arc::new(vec![7; 240]),
                sample_rate: 24_000,
            });
            item
        };
        let typed = Item::new(
            "u3".to_string(),
            ItemKind::Message {
                role: Role::User,
                content: vec![ContentPart::InputText(format!(
                    "what is {CHAT_AUDIO_PLACEHOLDER}?"
                ))],
            },
            ItemStatus::Completed,
        );
        let items = vec![
            // Speech the budget dropped is its transcript.
            spoken("u1", Some("hello there"), false),
            // Speech still held needs no transcript.
            spoken("u2", None, true),
            typed,
            spoken("u4", Some("and this"), true),
        ];
        let (conversation, clips) = heard_conversation(&items).expect("conversation");
        assert_eq!(
            conversation,
            vec![
                MemoryMessage::user("hello there"),
                MemoryMessage::user(CHAT_AUDIO_PLACEHOLDER),
                MemoryMessage::user("what is audio?"),
                MemoryMessage::user(CHAT_AUDIO_PLACEHOLDER),
            ]
        );
        // One clip for each placeholder, and no placeholder without one.
        assert_eq!(clips.len(), 2);
        assert!(clips.iter().all(|clip| clip.kind == ChatMediaKind::Audio
            && clip.source.starts_with("data:audio/wav;base64,")));
        // A model that does not hear reads the words only.
        assert_eq!(agent_conversation(&items).len(), 3);

        // Past the model's clip limit the oldest speech is its transcript.
        let many = (0..MAX_HEARD_CLIPS + 2)
            .map(|index| spoken(&format!("m{index}"), Some("said"), true))
            .collect::<Vec<_>>();
        let (conversation, clips) = heard_conversation(&many).expect("conversation");
        assert_eq!(clips.len(), MAX_HEARD_CLIPS);
        assert_eq!(conversation[1], MemoryMessage::user("said"));
        assert_eq!(conversation[2], MemoryMessage::user(CHAT_AUDIO_PLACEHOLDER));
    }

    #[tokio::test]
    async fn an_approved_call_runs_and_a_declined_one_is_told_to_the_model() {
        use crate::app::realtime_transport::{MailboxOutput, OutboundLimits, OutboundMailbox};

        let (url, _seen) = crate::app::mcp::tests::serve(false).await;
        let tools = McpTools::connect(
            &[crate::app::mcp::tests::config(&url)],
            &crate::app::mcp::tests::hosts("127.0.0.1"),
        )
        .await
        .unwrap();
        let shared: SharedMcp = Arc::new(tokio::sync::Mutex::new(McpSession {
            configs: Vec::new(),
            tools,
        }));
        let out = Outbound {
            mailbox: Arc::new(OutboundMailbox::new(OutboundLimits::items(64))),
            ids: Arc::new(Ids::new()),
        };
        let items = Arc::new(Mutex::new(ItemStore::default()));
        let request = |id: &str, name: &str| {
            Item::new(
                id.to_string(),
                ItemKind::McpApprovalRequest {
                    server_label: "calc".to_string(),
                    name: name.to_string(),
                    arguments: r#"{"a":2,"b":3}"#.to_string(),
                    response_id: "resp_1".to_string(),
                },
                ItemStatus::Completed,
            )
        };
        let answer = |id: &str, request: &str, approve: bool| {
            Item::new(
                id.to_string(),
                ItemKind::McpApprovalResponse {
                    approval_request_id: request.to_string(),
                    approve,
                    reason: (!approve).then(|| "not now".to_string()),
                },
                ItemStatus::Completed,
            )
        };
        for item in [
            request("mcpr_1", "add"),
            answer("i1", "mcpr_1", true),
            request("mcpr_2", "fail"),
            answer("i2", "mcpr_2", true),
            request("mcpr_3", "add"),
            answer("i3", "mcpr_3", false),
            request("mcpr_4", "add"),
        ] {
            lock_items(&items).insert(item, &Position::End).unwrap();
        }

        for request_id in ["mcpr_1", "mcpr_2"] {
            run_approved_call(
                out.clone(),
                items.clone(),
                shared.clone().lock_owned().await,
                request_id.to_string(),
            )
            .await;
        }
        let mut events = Vec::new();
        while let Ok(Some(MailboxOutput::Message(Message::Text(text)))) =
            tokio::time::timeout(Duration::from_millis(50), out.mailbox.next()).await
        {
            events.push(serde_json::from_str::<Value>(text.as_str()).unwrap());
        }
        let types: Vec<_> = events
            .iter()
            .map(|event| event["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            types,
            [
                "conversation.item.added",
                "response.mcp_call.in_progress",
                "response.mcp_call.completed",
                "response.output_item.done",
                "conversation.item.done",
                "conversation.item.added",
                "response.mcp_call.in_progress",
                "response.mcp_call.failed",
                "response.output_item.done",
                "conversation.item.done",
            ]
        );
        let done = &events[4]["item"];
        assert_eq!(done["type"], "mcp_call");
        assert_eq!(done["approval_request_id"], "mcpr_1");
        assert_eq!(done["output"], "5\n[image content]");
        assert_eq!(events[3]["response_id"], "resp_1");
        assert_eq!(events[9]["item"]["error"]["message"], "it broke");

        // The model reads the two calls that ran and the one declined; the
        // request nobody answered has not happened.
        let conversation = agent_conversation(lock_items(&items).items());
        let read: Vec<_> = conversation
            .iter()
            .filter(|message| message.role == MemoryMessageRole::Tool)
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            read,
            [
                "The user declined this call: not now",
                "5\n[image content]",
                "it broke"
            ]
        );
        assert_eq!(
            conversation
                .iter()
                .filter(|message| !message.tool_calls.is_empty())
                .count(),
            3
        );
    }

    #[test]
    fn mcp_servers_are_read_from_a_sessions_tools() {
        let tools = vec![
            json!({"type": "function", "name": "lookup"}),
            json!({"type": "mcp", "server_label": "docs", "server_url": "http://h/mcp",
                   "headers": {"Authorization": "Bearer t"}, "allowed_tools": null,
                   "require_approval": "never"}),
        ];
        let configs = mcp_configs(&tools);
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].label, "docs");
        assert_eq!(configs[0].url.as_deref(), Some("http://h/mcp"));
        // A label alone, and a connector: servers set up elsewhere.
        let named = mcp_configs(&[
            json!({"type": "mcp", "server_label": "files"}),
            json!({"type": "mcp", "server_label": "cal", "connector_id": "connector_calendar"}),
        ]);
        assert_eq!(
            (named[0].url.clone(), named[0].connector_id.clone()),
            (None, None)
        );
        assert_eq!(named[1].connector_id.as_deref(), Some("connector_calendar"));
        assert_eq!(configs[0].headers["Authorization"], "Bearer t");
        assert_eq!(configs[0].allowed_tools, None);
    }

    #[test]
    fn usage_counts_audio_at_openais_rates() {
        let usage = Usage {
            input_text_tokens: 100,
            cached_tokens: 40,
            output_text_tokens: 20,
            input_audio_ms: 3_000,
            output_audio_ms: 2_000,
        }
        .to_json();
        assert_eq!(usage["input_token_details"]["audio_tokens"], 30);
        assert_eq!(usage["output_token_details"]["audio_tokens"], 40);
        assert_eq!(usage["input_tokens"], 130);
        assert_eq!(usage["output_tokens"], 60);
        assert_eq!(usage["total_tokens"], 190);
        assert_eq!(usage["input_token_details"]["cached_tokens"], 40);
    }

    #[test]
    fn a_response_commits_its_reply_models_tokens_and_spoken_audio() {
        let usage = Usage {
            input_text_tokens: 100,
            cached_tokens: 40,
            output_text_tokens: 20,
            input_audio_ms: 3_000,
            output_audio_ms: 2_000,
        };
        let modular = super::super::profiles::resolve_profile(None).expect("default profile");
        assert!(!modular.is_unified());
        let committed = response_usage(&modular, &usage, "completed");
        let ProfileMode::Modular { text, .. } = &modular.mode else {
            unreachable!()
        };
        assert_eq!(committed.model, text.dir_name());
        assert_eq!(committed.route_class, "realtime");
        assert_eq!((committed.input_units, committed.output_units), (100, 20));
        assert_eq!(committed.audio_output_seconds, Some(2.0));
        // The turn's audio is what its transcription heard, and commits.
        assert_eq!(committed.audio_input_seconds, None);
        assert_eq!(
            response_usage(&modular, &usage, "cancelled").outcome,
            UsageOutcome::Cancelled
        );
        assert_eq!(
            response_usage(&modular, &usage, "failed").outcome,
            UsageOutcome::Failed
        );
        // A unified model heard the turn itself.
        let unified = super::super::profiles::resolve_profile(Some("izwi-voice-compact"))
            .expect("compact profile");
        let committed = response_usage(&unified, &usage, "completed");
        assert_eq!(committed.audio_input_seconds, Some(3.0));
        assert_eq!(committed.model, unified.speech_model().dir_name());
    }

    #[test]
    fn lfm3_tool_calls_render_in_its_xml() {
        assert_eq!(
            lfm3_call("get_weather", r#"{"city":"Harare","days":2}"#),
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nHarare\n</parameter>\n\
             <parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
        );
    }
}
