//! The Qwen4 chat protocol, ported from the published `Qwen4ChatEncoder`.
//!
//! A prompt is ChatML. It always opens with a system turn stating the
//! reasoning effort (`Reasoning effort is set to high.`), and the tool list
//! sits in that turn. Every past assistant turn carries exactly one tight
//! `<think>…</think>` block, then its text, then its calls as
//! `<tool_call>\n…</tool_call>`. Tool results are `tool` turns, in the order
//! of the calls they answer. The reply opens with `<think>`, closed at once
//! when thinking is off.
//!
//! The prompt is a list of [`Segment`]s. Scaffolding is encoded with the
//! protocol's control tokens; everything a client wrote (messages, tool
//! schemas, call arguments) is encoded as plain text, where a control token's
//! spelling is ordinary text (`tests/fixtures/qwen4/template_cases.json`).
//!
//! The server hands every family messages as text: a past assistant turn
//! carries its reasoning as a leading `<think>` block and its calls in the
//! Qwen XML form the reply parser reads (`chat::tools::render`). This module
//! turns both back into the protocol's own pieces. The server orders tool
//! results by call id before they get here, since the ids do not reach a
//! family.

use serde_json::Value;

use crate::error::{Error, Result};
use crate::models::shared::chat::{
    ChatMessage, ChatReasoningEffort, ChatRequestConfig, ChatRole, CHAT_IMAGE_PLACEHOLDER,
};
use crate::tokenizer::{PlainTextEncoder, Tokenizer};

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const END_OF_TEXT: &str = "<|endoftext|>";
pub(super) const VISION_START: &str = "<|vision_start|>";
pub(super) const VISION_END: &str = "<|vision_end|>";
pub(super) const IMAGE_PAD: &str = "<|image_pad|>";
pub(super) const VIDEO_PAD: &str = "<|video_pad|>";
/// Where a message's text holds a video, as the server writes it.
const VIDEO_PLACEHOLDER: &str = "<|vision_start|><|video_pad|><|vision_end|>";

/// Every control token the protocol writes. Each is one token.
pub const CONTROL_TOKENS: [&str; 11] = [
    IM_START,
    IM_END,
    THINK_OPEN,
    THINK_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    END_OF_TEXT,
    VISION_START,
    VISION_END,
    IMAGE_PAD,
    VIDEO_PAD,
];

const TOOLS_PREAMBLE: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_FORMAT: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

/// The reasoning effort a prompt states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4Effort {
    Xhigh,
    High,
    Low,
    Off,
}

impl Qwen4Effort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Xhigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    /// The template's `THINKING_MAPPING`. The model has no medium level;
    /// `medium` reads as `high`, the model's default.
    pub fn resolve(
        enable_thinking: Option<bool>,
        effort: Option<ChatReasoningEffort>,
    ) -> Result<Self> {
        use ChatReasoningEffort as E;
        let level = |effort: E| match effort {
            E::Xhigh => Self::Xhigh,
            E::High | E::Medium => Self::High,
            E::Low => Self::Low,
            E::Off => Self::Off,
        };
        match (enable_thinking, effort) {
            (None, None) | (Some(true), None) => Ok(Self::High),
            (None, Some(effort)) => Ok(level(effort)),
            (Some(false), None | Some(E::Off)) => Ok(Self::Off),
            (Some(true), Some(E::Off)) | (Some(false), Some(_)) => {
                Err(Error::InvalidInput(format!(
                    "Qwen4 cannot combine enable_thinking={} with reasoning_effort {:?}",
                    enable_thinking.unwrap_or_default(),
                    effort.map(level).map(Self::as_str).unwrap_or_default()
                )))
            }
            (Some(true), Some(effort)) => Ok(level(effort)),
        }
    }

    /// The effort of a request. A turn that must open with a tool call
    /// does not think first.
    pub fn of_request(request: &ChatRequestConfig) -> Result<Self> {
        let effort = Self::resolve(request.enable_thinking, request.reasoning_effort)?;
        Ok(if request.response_prefix.is_empty() {
            effort
        } else {
            Self::Off
        })
    }
}

/// A run of prompt text: scaffolding (`special`, control tokens recognised)
/// or data (plain text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub special: bool,
}

#[derive(Default)]
struct Segments(Vec<Segment>);

impl Segments {
    fn special(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.push(Segment {
                text: text.to_string(),
                special: true,
            });
        }
    }

    fn data(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.push(Segment {
                text: text.to_string(),
                special: false,
            });
        }
    }

    fn extend(&mut self, other: Segments) {
        self.0.extend(other.0);
    }
}

/// Python's `str.isspace`, which the template's `strip` uses: Unicode
/// white space plus the four separator controls U+001C..U+001F.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_space)
}

/// A message's text as content parts: text as data, each image or video
/// placeholder as its scaffolding.
fn content_segments(text: &str) -> Segments {
    let mut out = Segments::default();
    let mut rest = text;
    loop {
        let next = [CHAT_IMAGE_PLACEHOLDER, VIDEO_PLACEHOLDER]
            .into_iter()
            .filter_map(|marker| rest.find(marker).map(|at| (at, marker)))
            .min_by_key(|(at, _)| *at);
        let Some((at, marker)) = next else {
            out.data(rest);
            return out;
        };
        out.data(&rest[..at]);
        out.special(marker);
        rest = &rest[at + marker.len()..];
    }
}

/// A past assistant turn as the server stores it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PastAssistantTurn {
    pub reasoning: String,
    pub content: String,
    /// Each call's body: the text between `<tool_call>\n` and
    /// `</tool_call>`, `<function=…>\n…</function>\n`.
    pub tool_calls: Vec<String>,
}

/// The calls that make up all of `text` (white space between them aside),
/// or `None` when `text` is anything else.
fn trailing_calls(text: &str) -> Option<Vec<String>> {
    let mut calls = Vec::new();
    let mut rest = text;
    loop {
        rest = rest.trim_start_matches(is_py_space);
        if rest.is_empty() {
            return Some(calls);
        }
        let after = rest.strip_prefix(TOOL_CALL_OPEN)?;
        let after = after
            .strip_prefix("\r\n")
            .or_else(|| after.strip_prefix('\n'))?;
        let end = after.find(TOOL_CALL_CLOSE)?;
        let body = &after[..end];
        if !body.starts_with("<function=") || !body.ends_with("</function>\n") {
            return None;
        }
        calls.push(body.to_string());
        rest = &after[end + TOOL_CALL_CLOSE.len()..];
    }
}

/// Splits assistant text: an optional leading `<think>` block, the text,
/// then the calls that end it. Call markup anywhere else stays text.
pub fn parse_assistant_text(text: &str) -> PastAssistantTurn {
    let mut turn = PastAssistantTurn::default();
    let mut rest = text;
    if let Some(after) = text
        .trim_start_matches(is_py_space)
        .strip_prefix(THINK_OPEN)
    {
        if let Some(end) = after.find(THINK_CLOSE) {
            turn.reasoning = py_strip(&after[..end]).to_string();
            rest = &after[end + THINK_CLOSE.len()..];
        }
    }
    let mut search = 0;
    while let Some(found) = rest[search..].find(TOOL_CALL_OPEN) {
        let at = search + found;
        if let Some(calls) = trailing_calls(&rest[at..]) {
            turn.tool_calls = calls;
            rest = &rest[..at];
            break;
        }
        search = at + TOOL_CALL_OPEN.len();
    }
    turn.content = rest.to_string();
    turn
}

/// The template's `_normalize_tools`: every tool in the OpenAI wrapper.
fn normalized_tool(tool: &Value) -> Result<Value> {
    let Value::Object(map) = tool else {
        return Err(Error::InvalidInput(format!(
            "Qwen4 cannot read the tool {tool}"
        )));
    };
    Ok(match map.get("function") {
        Some(_) if map.get("type").and_then(Value::as_str) == Some("function") => tool.clone(),
        Some(function) => serde_json::json!({"type": "function", "function": function}),
        None => serde_json::json!({"type": "function", "function": tool}),
    })
}

fn render_tools(out: &mut Segments, tools: &[Value]) -> Result<()> {
    out.special(TOOLS_PREAMBLE);
    for tool in tools {
        out.data(&izwi_model_catalog::chat::tools::python_json(
            &normalized_tool(tool)?,
        ));
        out.special("\n");
    }
    out.special(TOOLS_FORMAT);
    out.special("<tool_call>\n");
    out.data(TOOLS_EXAMPLE);
    out.special(TOOL_CALL_CLOSE);
    Ok(())
}

/// The template's outer trim of a content block: leading white space of
/// its first text and trailing white space of its last, stopping at the
/// first media part from either end.
fn trim_outer(block: &mut [Segment]) {
    for segment in block.iter_mut() {
        if segment.special {
            break;
        }
        segment.text = segment.text.trim_start_matches(is_py_space).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    for segment in block.iter_mut().rev() {
        if segment.special {
            break;
        }
        segment.text = segment.text.trim_end_matches(is_py_space).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
}

fn render_assistant(out: &mut Segments, turn: &PastAssistantTurn, keep_reasoning: bool) {
    out.special("<|im_start|>assistant\n");
    let mut block = content_segments(&turn.content);
    trim_outer(&mut block.0);
    out.special(THINK_OPEN);
    if keep_reasoning {
        out.data(py_strip(&turn.reasoning));
    }
    out.special(THINK_CLOSE);
    for segment in block.0 {
        if segment.special {
            out.special(&segment.text);
        } else {
            out.data(&segment.text);
        }
    }
    for body in &turn.tool_calls {
        out.special("<tool_call>\n");
        out.data(body);
        out.special(TOOL_CALL_CLOSE);
    }
    out.special(IM_END);
    out.special("\n");
}

/// The prompt for `messages`, ending with the opening of the reply when
/// `add_generation_prompt` is set.
pub fn render_segments(
    messages: &[ChatMessage],
    request: &ChatRequestConfig,
    add_generation_prompt: bool,
) -> Result<Vec<Segment>> {
    let effort = Qwen4Effort::of_request(request)?;
    let preserve_thinking = request.preserve_thinking.unwrap_or(true);
    // Without it, reasoning before the last user turn is dropped; with no
    // user turn, all of it is kept.
    let last_user = messages
        .iter()
        .rposition(|message| message.role == ChatRole::User);

    let mut out = Segments::default();
    out.special("<|im_start|>system\n");
    out.data(&format!("Reasoning effort is set to {}.", effort.as_str()));
    if !request.tools.is_empty() {
        out.special("\n\n");
        render_tools(&mut out, &request.tools)?;
    }
    out.special("<|im_end|>\n");

    for (index, message) in messages.iter().enumerate() {
        match message.role {
            ChatRole::System | ChatRole::User => {
                out.special(if message.role == ChatRole::System {
                    "<|im_start|>system\n"
                } else {
                    "<|im_start|>user\n"
                });
                out.extend(content_segments(&message.content));
                out.special("<|im_end|>\n");
            }
            ChatRole::Tool => {
                out.special("<|im_start|>tool\n");
                out.extend(content_segments(&message.content));
                out.special("\n<|im_end|>\n");
            }
            ChatRole::Assistant => {
                let keep = preserve_thinking || last_user.is_none_or(|last| index > last);
                render_assistant(&mut out, &parse_assistant_text(&message.content), keep);
            }
        }
    }

    if add_generation_prompt {
        out.special("<|im_start|>assistant\n");
        out.special(THINK_OPEN);
        if effort == Qwen4Effort::Off {
            out.special(THINK_CLOSE);
        }
        // A forced call: the prompt opens it, and the model writes the rest.
        let prefix = request.response_prefix.as_str();
        match prefix.strip_prefix("<tool_call>\n") {
            Some(body) => {
                out.special("<tool_call>\n");
                out.data(body);
            }
            None => out.data(prefix),
        }
    }
    Ok(out.0)
}

/// The prompt's text, as the template renders it.
pub fn rendered(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect()
}

/// Encodes segments as the template's tokenizer does: control tokens in
/// scaffolding, plain text everywhere else.
#[derive(Clone)]
pub struct Qwen4PromptEncoder {
    controls: Vec<(&'static str, u32)>,
    plain: PlainTextEncoder,
}

impl Qwen4PromptEncoder {
    pub fn new(tokenizer: &Tokenizer) -> Result<Self> {
        let controls = CONTROL_TOKENS
            .iter()
            .map(|token| {
                tokenizer
                    .token_to_id(token)
                    .map(|id| (*token, id))
                    .ok_or_else(|| {
                        Error::ModelLoadError(format!(
                            "Qwen4 tokenizer has no control token {token}"
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            controls,
            plain: tokenizer.plain_text_encoder()?,
        })
    }

    /// The id of a control token.
    pub fn control_id(&self, token: &str) -> Option<u32> {
        self.controls
            .iter()
            .find(|(text, _)| *text == token)
            .map(|(_, id)| *id)
    }

    fn encode_special(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut rest = text;
        while !rest.is_empty() {
            let next = self
                .controls
                .iter()
                .filter_map(|(token, id)| rest.find(token).map(|at| (at, *token, *id)))
                .min_by_key(|(at, token, _)| (*at, usize::MAX - token.len()));
            let Some((at, token, id)) = next else {
                out.extend(self.plain.encode(rest)?);
                break;
            };
            if at > 0 {
                out.extend(self.plain.encode(&rest[..at])?);
            }
            out.push(id);
            rest = &rest[at + token.len()..];
        }
        Ok(())
    }

    pub fn encode(&self, segments: &[Segment]) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for segment in segments {
            if segment.special {
                self.encode_special(&segment.text, &mut out)?;
            } else {
                out.extend(self.plain.encode(&segment.text)?);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use izwi_model_catalog::chat::tools::{
        append_assistant_tool_calls, assistant_content_with_reasoning, tool_result_order,
        ToolDialect, ToolOrderItem,
    };

    use super::*;

    fn fixture() -> Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4/template_cases.json");
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    /// The published tokenizer (`tokenizer-compat/tokenizer.json` beside a
    /// `tokenizer_config.json`), when `IZWI_QWEN4_TOKENIZER_DIR` names it.
    fn published_tokenizer() -> Option<Tokenizer> {
        let dir = crate::env::value("IZWI_QWEN4_TOKENIZER_DIR")?;
        Some(Tokenizer::from_path(&PathBuf::from(dir)).expect("published Qwen4 tokenizer"))
    }

    /// A case's messages as the server hands them to the family: tool
    /// results in call order, content parts joined (an image as its
    /// placeholder), reasoning and calls folded into the assistant text.
    fn as_server_messages(case: &Value) -> Vec<ChatMessage> {
        let messages = case["messages"].as_array().unwrap();
        let items = messages
            .iter()
            .map(|message| match message["role"].as_str().unwrap() {
                "assistant" => ToolOrderItem::Calls(
                    message["tool_calls"]
                        .as_array()
                        .map(|calls| calls.iter().map(|call| call["id"].as_str()).collect())
                        .unwrap_or_default(),
                ),
                "tool" => ToolOrderItem::Result(message["tool_call_id"].as_str()),
                _ => ToolOrderItem::Other,
            })
            .collect::<Vec<_>>();
        tool_result_order(&items)
            .into_iter()
            .map(|index| {
                let message = &messages[index];
                let role = match message["role"].as_str().unwrap() {
                    "system" | "developer" => ChatRole::System,
                    "user" => ChatRole::User,
                    "assistant" => ChatRole::Assistant,
                    "tool" => ChatRole::Tool,
                    other => panic!("role {other}"),
                };
                let mut content = match &message["content"] {
                    Value::Null => String::new(),
                    Value::String(text) => text.clone(),
                    Value::Array(parts) => parts
                        .iter()
                        .map(|part| match part {
                            Value::String(text) => text.clone(),
                            part if part["type"] == "text" => {
                                part["text"].as_str().unwrap().to_string()
                            }
                            _ => CHAT_IMAGE_PLACEHOLDER.to_string(),
                        })
                        .collect(),
                    other => panic!("content {other}"),
                };
                if role == ChatRole::Assistant {
                    if let Some(calls) = message["tool_calls"].as_array() {
                        append_assistant_tool_calls(ToolDialect::QwenXml, &mut content, calls)
                            .unwrap();
                    }
                    let reasoning = message
                        .get("reasoning_content")
                        .or_else(|| message.get("reasoning"))
                        .and_then(Value::as_str);
                    content = assistant_content_with_reasoning(reasoning, &content);
                }
                ChatMessage { role, content }
            })
            .collect()
    }

    fn request_of(case: &Value) -> (ChatRequestConfig, bool) {
        let options = &case["options"];
        let effort = options["reasoning_effort"].as_str().map(|effort| {
            serde_json::from_value::<ChatReasoningEffort>(Value::String(effort.into())).unwrap()
        });
        let request = ChatRequestConfig {
            enable_thinking: options["enable_thinking"].as_bool(),
            reasoning_effort: effort,
            preserve_thinking: options["preserve_thinking"].as_bool(),
            tools: case["tools"].as_array().cloned().unwrap_or_default(),
            ..ChatRequestConfig::default()
        };
        (
            request,
            options["add_generation_prompt"].as_bool() == Some(true),
        )
    }

    fn expected_segments(case: &Value) -> Vec<Segment> {
        case["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| Segment {
                text: pair[0].as_str().unwrap().to_string(),
                special: pair[1].as_bool().unwrap(),
            })
            .collect()
    }

    #[test]
    fn the_renderer_matches_the_published_encoder() {
        let fixture = fixture();
        let encoder = published_tokenizer().map(|tokenizer| {
            for (token, ids) in fixture["control"].as_object().unwrap() {
                assert_eq!(
                    tokenizer.token_to_id(token),
                    ids[0].as_u64().map(|id| id as u32),
                    "{token}"
                );
            }
            Qwen4PromptEncoder::new(&tokenizer).unwrap()
        });
        let mut joined_parts = Vec::new();
        for case in fixture["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let (request, add_generation_prompt) = request_of(case);
            let segments =
                render_segments(&as_server_messages(case), &request, add_generation_prompt)
                    .unwrap();
            assert_eq!(rendered(&segments), case["rendered"], "case {name}");
            let expected = expected_segments(case);
            // The server joins a message's text parts, so two in a row
            // reach the family as one.
            if expected
                .windows(2)
                .any(|pair| !pair[0].special && !pair[1].special)
            {
                joined_parts.push(name);
                continue;
            }
            assert_eq!(segments, expected, "case {name}");
            if let Some(encoder) = &encoder {
                let ids = encoder.encode(&segments).unwrap();
                let want = case["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|id| id.as_u64().unwrap() as u32)
                    .collect::<Vec<_>>();
                assert_eq!(ids, want, "case {name} ids");
            }
        }
        assert_eq!(joined_parts, ["list_parts_and_unicode"]);
        if let Some(encoder) = &encoder {
            for (text, ids) in fixture["plain"].as_object().unwrap() {
                let want = ids
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|id| id.as_u64().unwrap() as u32)
                    .collect::<Vec<_>>();
                let segment = Segment {
                    text: text.clone(),
                    special: false,
                };
                assert_eq!(encoder.encode(&[segment]).unwrap(), want, "{text:?}");
            }
        }
    }

    #[test]
    fn efforts_follow_the_thinking_mapping() {
        use ChatReasoningEffort as E;
        use Qwen4Effort::*;
        for (enable, effort, want) in [
            (None, None, Some(High)),
            (None, Some(E::Off), Some(Off)),
            (None, Some(E::Low), Some(Low)),
            (None, Some(E::Medium), Some(High)),
            (None, Some(E::High), Some(High)),
            (None, Some(E::Xhigh), Some(Xhigh)),
            (Some(false), None, Some(Off)),
            (Some(false), Some(E::Off), Some(Off)),
            (Some(false), Some(E::Low), None),
            (Some(false), Some(E::High), None),
            (Some(false), Some(E::Xhigh), None),
            (Some(true), None, Some(High)),
            (Some(true), Some(E::Off), None),
            (Some(true), Some(E::Low), Some(Low)),
            (Some(true), Some(E::Xhigh), Some(Xhigh)),
        ] {
            assert_eq!(
                Qwen4Effort::resolve(enable, effort).ok(),
                want,
                "{enable:?} {effort:?}"
            );
        }
    }

    #[test]
    fn a_forced_call_opens_the_call_without_thinking() {
        let request = ChatRequestConfig {
            tools: vec![serde_json::json!({"name": "now", "parameters": {}})],
            response_prefix: "<tool_call>\n<function=now>\n".to_string(),
            ..ChatRequestConfig::default()
        };
        let messages = [ChatMessage {
            role: ChatRole::User,
            content: "Time?".to_string(),
        }];
        let segments = render_segments(&messages, &request, true).unwrap();
        assert_eq!(segments[1].text, "Reasoning effort is set to off.");
        let tail = &segments[segments.len() - 5..];
        assert_eq!(
            tail.iter()
                .map(|segment| (segment.text.as_str(), segment.special))
                .collect::<Vec<_>>(),
            [
                ("<|im_start|>assistant\n", true),
                ("<think>", true),
                ("</think>", true),
                ("<tool_call>\n", true),
                ("<function=now>\n", false),
            ]
        );
    }

    #[test]
    fn assistant_text_splits_into_reasoning_text_and_trailing_calls() {
        let call = "<function=now>\n</function>\n";
        let turn = parse_assistant_text(&format!(
            "<think>\n Thinking. \n</think>\n\nSee <tool_call> here.\n\n<tool_call>\n{call}</tool_call>\n<tool_call>\n{call}</tool_call>"
        ));
        assert_eq!(turn.reasoning, "Thinking.");
        assert_eq!(turn.content, "\n\nSee <tool_call> here.\n\n");
        assert_eq!(turn.tool_calls, [call, call]);
        // Call markup followed by text is text.
        let text = format!("<tool_call>\n{call}</tool_call> and more");
        let turn = parse_assistant_text(&text);
        assert!(turn.tool_calls.is_empty());
        assert_eq!(turn.content, text);
        // A `<think>` that is not the first thing is text too.
        let turn = parse_assistant_text("Hi <think>x</think>");
        assert_eq!(turn.reasoning, "");
        assert_eq!(turn.content, "Hi <think>x</think>");
    }

    #[test]
    fn media_take_their_placeholders_and_bound_the_trim() {
        let messages = [ChatMessage {
            role: ChatRole::Assistant,
            content: format!(" {CHAT_IMAGE_PLACEHOLDER} look {VIDEO_PLACEHOLDER}  "),
        }];
        let segments = render_segments(&messages, &ChatRequestConfig::default(), false).unwrap();
        let body = segments
            .iter()
            .skip_while(|segment| segment.text != THINK_CLOSE)
            .skip(1)
            .take(4)
            .map(|segment| (segment.text.as_str(), segment.special))
            .collect::<Vec<_>>();
        // Only the outer white space before the first media part and after
        // the last goes; that is all of the outer text here.
        assert_eq!(
            body,
            [
                (CHAT_IMAGE_PLACEHOLDER, true),
                (" look ", false),
                (VIDEO_PLACEHOLDER, true),
                (IM_END, true),
            ]
        );
    }
}
