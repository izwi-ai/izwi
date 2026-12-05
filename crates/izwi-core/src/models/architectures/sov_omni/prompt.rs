//! The SOV-Omni chat prompt, written by hand to match the published
//! `chat_template.jinja` (Gemma 4's canonical template).
//!
//! ```text
//! <bos><|turn>system\n[<|think|>\n]SYSTEM[<|tool>declaration:…<tool|>…]<turn|>\n
//! <|turn>user\nTEXT<|audio|>TEXT<turn|>\n
//! <|turn>model\n[<|channel>thought\nR\n<channel|>][<|tool_call>call:f{…}<tool_call|>…]
//!     [<|tool_response>response:f{value:<|"|>…<|"|>}<tool_response|>…]TEXT<turn|>\n
//! <|turn>model\n[<|channel>thought\n<channel|>]
//! ```
//!
//! With thinking off the prompt closes an empty thought channel so the
//! model answers at once; with it on, the system turn starts with
//! `<|think|>` and the model opens its own channel.
//!
//! The server hands every family messages as text. Past assistant turns
//! carry their reasoning as a leading `<think>` block and their tool calls
//! as `<tool_call>` JSON blocks (the Hermes form the reply parser also
//! writes, see `reply`); a user turn carries each audio clip as
//! [`CHAT_AUDIO_PLACEHOLDER`]. This module turns all three back into the
//! template's own forms. Tool declarations, call arguments and results are
//! not JSON in this template: strings sit between `<|"|>` tokens, keys are
//! bare and sorted without regard to case.
//!
//! `scripts/fixtures/generate_sov_omni_template_goldens.py` renders the
//! published template for the conversations in `template_cases.json`; the
//! test below compares this renderer with it byte for byte.

use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::models::shared::chat::{
    ChatGenerationConfig, ChatMessage, ChatRequestConfig, ChatRole, CHAT_AUDIO_PLACEHOLDER,
};
use crate::tokenizer::Tokenizer;

pub const BOS: &str = "<bos>";
pub const TURN_START: &str = "<|turn>";
pub const TURN_END: &str = "<turn|>";
pub const CHANNEL_OPEN: &str = "<|channel>";
pub const CHANNEL_CLOSE: &str = "<channel|>";
pub const THINK: &str = "<|think|>";
pub const TOOL_OPEN: &str = "<|tool>";
pub const TOOL_CLOSE: &str = "<tool|>";
pub const CALL_OPEN: &str = "<|tool_call>";
pub const CALL_CLOSE: &str = "<tool_call|>";
pub const RESPONSE_OPEN: &str = "<|tool_response>";
pub const RESPONSE_CLOSE: &str = "<tool_response|>";
/// The string delimiter of declarations, arguments and results.
pub const QUOTE: &str = "<|\"|>";
/// The channel the model reasons in.
pub const THOUGHT_CHANNEL: &str = "thought";

/// Markers of the text form past assistant turns arrive in.
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// One stretch of a prompt: text (control tokens spelled out in it, as the
/// template prints them), or the place of one audio clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptPiece {
    Text(String),
    Audio,
}

/// A rendered prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OmniPrompt {
    pub pieces: Vec<PromptPiece>,
}

impl OmniPrompt {
    fn text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.pieces.last_mut() {
            Some(PromptPiece::Text(last)) => last.push_str(text),
            _ => self.pieces.push(PromptPiece::Text(text.to_string())),
        }
    }

    /// The prompt as the template prints it, each clip as one `<|audio|>`.
    pub fn rendered(&self) -> String {
        self.pieces
            .iter()
            .map(|piece| match piece {
                PromptPiece::Text(text) => text.as_str(),
                PromptPiece::Audio => CHAT_AUDIO_PLACEHOLDER,
            })
            .collect()
    }

    /// Audio clips the prompt places.
    pub fn clips(&self) -> usize {
        self.pieces
            .iter()
            .filter(|piece| **piece == PromptPiece::Audio)
            .count()
    }

    /// Token ids. Text is encoded as the reference tokenizes the rendered
    /// template (control tokens are single ids); clip `n` becomes
    /// `clip_slots[n]`, one id per audio embedding.
    pub fn encode(&self, tokenizer: &Tokenizer, clip_slots: &[Vec<u32>]) -> Result<Vec<u32>> {
        if self.clips() != clip_slots.len() {
            return Err(Error::InvalidInput(format!(
                "the conversation places {} audio clips; the request carries {}",
                self.clips(),
                clip_slots.len()
            )));
        }
        let mut ids = Vec::new();
        let mut clips = clip_slots.iter();
        for piece in &self.pieces {
            match piece {
                PromptPiece::Text(text) => ids.extend(tokenizer.encode(text)?),
                PromptPiece::Audio => ids.extend(clips.next().into_iter().flatten()),
            }
        }
        Ok(ids)
    }
}

pub fn special_id(tokenizer: &Tokenizer, token: &str) -> Result<u32> {
    tokenizer.token_to_id(token).ok_or_else(|| {
        Error::TokenizationError(format!("the SOV-Omni tokenizer has no {token} token"))
    })
}

/// Whether the reply must be one JSON object (`response_format:
/// json_object`). A forced tool call comes first.
pub fn json_reply(config: &ChatGenerationConfig) -> bool {
    config.constrain_json_object && config.request.response_prefix.is_empty()
}

/// Whether the model reasons before it answers: only on request, and never
/// in a turn that must be a tool call or a JSON object.
pub fn thinking_enabled(request: &ChatRequestConfig, json_reply: bool) -> bool {
    request.enable_thinking == Some(true) && request.response_prefix.is_empty() && !json_reply
}

/// Jinja truthiness of a JSON value.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// A map's entries as `dictsort` yields them: by key, case ignored.
fn dictsort(map: &Map<String, Value>) -> Vec<(&String, &Value)> {
    let mut entries = map.iter().collect::<Vec<_>>();
    entries.sort_by_key(|(key, _)| key.to_lowercase());
    entries
}

/// A float as Python's `repr` prints it (the template prints numbers with
/// `str`).
fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .into();
    }
    // The shortest digits that round-trip, as `mantissa e exponent`.
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent = exponent.parse::<i32>().unwrap_or(0);
    if !(-4..16).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exponent.abs());
    }
    let (negative, digits) = match mantissa.strip_prefix('-') {
        Some(rest) => (true, rest.replace('.', "")),
        None => (false, mantissa.replace('.', "")),
    };
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if exponent < 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat((-exponent - 1) as usize));
        out.push_str(&digits);
    } else {
        let whole = exponent as usize + 1;
        if digits.len() <= whole {
            out.push_str(&digits);
            out.push_str(&"0".repeat(whole - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..whole]);
            out.push('.');
            out.push_str(&digits[whole..]);
        }
    }
    out
}

fn number_text(number: &serde_json::Number) -> String {
    if number.is_f64() {
        python_float(number.as_f64().unwrap_or(0.0))
    } else {
        number.to_string()
    }
}

fn quoted(text: &str, out: &mut String) {
    out.push_str(QUOTE);
    out.push_str(text);
    out.push_str(QUOTE);
}

/// The template's `format_argument`.
pub(crate) fn format_argument(argument: &Value, escape_keys: bool, out: &mut String) {
    match argument {
        Value::Null => out.push_str("null"),
        Value::String(text) => quoted(text, out),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => out.push_str(&number_text(number)),
        Value::Object(map) => {
            out.push('{');
            for (index, (key, value)) in dictsort(map).into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                if escape_keys {
                    quoted(key, out);
                } else {
                    out.push_str(key);
                }
                out.push(':');
                format_argument(value, escape_keys, out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                format_argument(item, escape_keys, out);
            }
            out.push(']');
        }
    }
}

/// `value | upper` of a schema's `type`: a string in upper case, a list as
/// Python prints one, nothing when absent.
fn type_upper(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(kind)) => kind.to_uppercase(),
        Some(Value::Array(kinds)) => {
            let names = kinds
                .iter()
                .map(|kind| match kind {
                    Value::String(kind) => format!("'{}'", kind.to_uppercase()),
                    other => other.to_string().to_uppercase(),
                })
                .collect::<Vec<_>>();
            format!("[{}]", names.join(", "))
        }
        _ => String::new(),
    }
}

fn required_list(required: Option<&Value>, out: &mut String) {
    out.push_str("required:[");
    if let Some(Value::Array(items)) = required {
        for (index, item) in items.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            match item {
                Value::String(name) => quoted(name, out),
                other => quoted(&other.to_string(), out),
            }
        }
    }
    out.push(']');
}

const STANDARD_KEYS: [&str; 5] = ["description", "type", "properties", "required", "nullable"];

/// The template's `format_parameters`.
fn format_parameters(properties: &Map<String, Value>, filter_keys: bool, out: &mut String) {
    let empty = Map::new();
    let mut first = true;
    for (key, value) in dictsort(properties) {
        if filter_keys && STANDARD_KEYS.contains(&key.as_str()) {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        // A schema that is not an object reads as one without keys.
        let schema = value.as_object().unwrap_or(&empty);
        out.push_str(key);
        out.push_str(":{");
        let mut comma = false;
        let mut separate = |out: &mut String| {
            if comma {
                out.push(',');
            }
            comma = true;
        };
        if truthy(schema.get("description")) {
            out.push_str("description:");
            match schema.get("description") {
                Some(Value::String(text)) => quoted(text, out),
                Some(other) => quoted(&other.to_string(), out),
                None => {}
            }
            separate(out);
        }
        let kind = type_upper(schema.get("type"));
        if kind == "STRING" {
            if truthy(schema.get("enum")) {
                separate(out);
                out.push_str("enum:");
                format_argument(&schema["enum"], true, out);
            }
        } else if kind == "ARRAY" {
            if let Some(Value::Object(items)) =
                schema.get("items").filter(|items| truthy(Some(items)))
            {
                separate(out);
                out.push_str("items:{");
                let mut first_item = true;
                for (item_key, item_value) in dictsort(items) {
                    if item_value.is_null() {
                        continue;
                    }
                    if !first_item {
                        out.push(',');
                    }
                    first_item = false;
                    match item_key.as_str() {
                        "properties" => {
                            out.push_str("properties:{");
                            if let Value::Object(nested) = item_value {
                                format_parameters(nested, false, out);
                            }
                            out.push('}');
                        }
                        "required" => required_list(Some(item_value), out),
                        "type" => {
                            out.push_str("type:");
                            let upper = match item_value {
                                Value::String(kind) => Value::String(kind.to_uppercase()),
                                Value::Array(kinds) => Value::Array(
                                    kinds
                                        .iter()
                                        .map(|kind| match kind {
                                            Value::String(kind) => {
                                                Value::String(kind.to_uppercase())
                                            }
                                            other => other.clone(),
                                        })
                                        .collect(),
                                ),
                                other => other.clone(),
                            };
                            format_argument(&upper, true, out);
                        }
                        _ => {
                            out.push_str(item_key);
                            out.push(':');
                            format_argument(item_value, true, out);
                        }
                    }
                }
                out.push('}');
            }
        }
        if truthy(schema.get("nullable")) {
            separate(out);
            out.push_str("nullable:true");
        }
        if kind == "OBJECT" {
            separate(out);
            out.push_str("properties:{");
            match schema.get("properties") {
                Some(Value::Object(nested)) => format_parameters(nested, false, out),
                // No `properties`: the schema's other keys are read as them.
                _ => format_parameters(schema, true, out),
            }
            out.push('}');
            if truthy(schema.get("required")) {
                separate(out);
                required_list(schema.get("required"), out);
            }
        }
        separate(out);
        out.push_str("type:");
        quoted(&kind, out);
        out.push('}');
    }
}

/// The template's `format_function_declaration`.
fn function_declaration(tool: &Value, out: &mut String) -> Result<()> {
    let function = tool.get("function").unwrap_or(tool);
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidInput("a tool definition has no name".into()))?;
    out.push_str("declaration:");
    out.push_str(name);
    out.push_str("{description:");
    quoted(
        function
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        out,
    );
    if let Some(parameters) = function.get("parameters").filter(|p| truthy(Some(p))) {
        out.push_str(",parameters:{");
        if let Some(Value::Object(properties)) =
            parameters.get("properties").filter(|p| truthy(Some(p)))
        {
            out.push_str("properties:{");
            format_parameters(properties, false, out);
            out.push_str("},");
        }
        if truthy(parameters.get("required")) {
            required_list(parameters.get("required"), out);
            out.push(',');
        }
        if truthy(parameters.get("type")) {
            out.push_str("type:");
            quoted(&type_upper(parameters.get("type")), out);
            out.push('}');
        }
    }
    out.push('}');
    Ok(())
}

/// A past tool call: its name and its arguments object.
#[derive(Debug, Clone, PartialEq)]
pub struct PastToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl PastToolCall {
    /// `<|tool_call>call:f{k:v,…}<tool_call|>`.
    fn native(&self, out: &mut String) {
        out.push_str(CALL_OPEN);
        out.push_str("call:");
        out.push_str(&self.name);
        out.push('{');
        for (index, (key, value)) in dictsort(&self.arguments).into_iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str(key);
            out.push(':');
            format_argument(value, false, out);
        }
        out.push('}');
        out.push_str(CALL_CLOSE);
    }
}

/// A past assistant turn split into the template's parts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PastAssistantTurn {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<PastToolCall>,
}

/// Splits assistant text as the server stores it: an optional leading
/// `<think>` block, text, and `<tool_call>` JSON blocks. A block that is
/// not a JSON object with a name stays in the text.
pub fn parse_assistant_text(text: &str) -> PastAssistantTurn {
    let mut turn = PastAssistantTurn::default();
    let mut rest = text;
    let trimmed = rest.trim_start();
    if let Some(after) = trimmed.strip_prefix(THINK_OPEN) {
        if let Some(end) = after.find(THINK_CLOSE) {
            turn.reasoning = after[..end].trim().to_string();
            rest = &after[end + THINK_CLOSE.len()..];
        }
    }
    let mut content = String::new();
    while let Some(start) = rest.find(TOOL_CALL_OPEN) {
        let after = &rest[start + TOOL_CALL_OPEN.len()..];
        let Some(end) = after.find(TOOL_CALL_CLOSE) else {
            break;
        };
        let call = serde_json::from_str::<Value>(after[..end].trim())
            .ok()
            .and_then(|value| {
                let name = value.get("name")?.as_str()?.to_string();
                let arguments = match value.get("arguments").or_else(|| value.get("args")) {
                    Some(Value::Object(map)) => map.clone(),
                    None | Some(Value::Null) => Map::new(),
                    // Arguments sent as a JSON string.
                    Some(Value::String(text)) => serde_json::from_str::<Value>(text)
                        .ok()?
                        .as_object()?
                        .clone(),
                    Some(_) => return None,
                };
                Some(PastToolCall { name, arguments })
            });
        match call {
            Some(call) => {
                content.push_str(&rest[..start]);
                turn.tool_calls.push(call);
            }
            None => content
                .push_str(&rest[..start + TOOL_CALL_OPEN.len() + end + TOOL_CALL_CLOSE.len()]),
        }
        rest = &after[end + TOOL_CALL_CLOSE.len()..];
    }
    content.push_str(rest);
    turn.content = strip_thinking(&content);
    turn
}

/// The template's `strip_thinking`: the text outside `<|channel>…<channel|>`
/// blocks, trimmed.
fn strip_thinking(text: &str) -> String {
    let mut out = String::new();
    for part in text.split(CHANNEL_CLOSE) {
        match part.split_once(CHANNEL_OPEN) {
            Some((before, _)) => out.push_str(before),
            None => out.push_str(part),
        }
    }
    out.trim().to_string()
}

/// A tool call the answer must make (`tool_choice`). The server states it
/// as the opening of a Hermes call it has already written for the client:
/// `<tool_call>\n{"name": "f", "arguments": ` for a named function, or
/// `<tool_call>\n{"name": "` when any function will do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForcedCall {
    /// The prompt opens `<|tool_call>call:NAME{`.
    Named(String),
    /// The prompt opens `<|tool_call>call:`.
    Any,
}

pub fn forced_call(request: &ChatRequestConfig) -> Option<ForcedCall> {
    let prefix = request.response_prefix.as_str();
    if prefix.is_empty() {
        return None;
    }
    let name = (|| {
        let after = prefix.split_once("\"name\"")?.1;
        let after = after.trim_start().strip_prefix(':')?.trim_start();
        let after = after.strip_prefix('"')?;
        let end = after.find('"')?;
        Some(after[..end].to_string())
    })();
    Some(match name {
        Some(name) => ForcedCall::Named(name),
        None => ForcedCall::Any,
    })
}

/// How the prompt leaves the model's turn, which is where the reply parser
/// starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyOpening {
    /// At the start of the answer (the model may open a thought channel).
    Answer,
    /// Inside a thought channel the prompt opened.
    Thought,
    /// Inside a tool call, after `call:NAME{`.
    CallArguments,
    /// Inside a tool call, after `call:`.
    CallName,
}

fn user_content(prompt: &mut OmniPrompt, content: &str, with_audio: bool) {
    if !with_audio || !content.contains(CHAT_AUDIO_PLACEHOLDER) {
        prompt.text(content.trim());
        return;
    }
    // The template prints a list of parts: each text part trimmed, each
    // clip its placeholder, nothing between them.
    let mut parts = content.split(CHAT_AUDIO_PLACEHOLDER).peekable();
    while let Some(part) = parts.next() {
        prompt.text(part.trim());
        if parts.peek().is_some() {
            prompt.pieces.push(PromptPiece::Audio);
        }
    }
}

/// Renders a conversation and says where the reply starts. With
/// `with_audio`, each [`CHAT_AUDIO_PLACEHOLDER`] of a user turn is a clip;
/// without, it is text.
pub fn render_prompt(
    messages: &[ChatMessage],
    request: &ChatRequestConfig,
    json_reply: bool,
    with_audio: bool,
) -> Result<(OmniPrompt, ReplyOpening)> {
    if messages.is_empty() {
        return Err(Error::InvalidInput(
            "Chat request must include at least one message".to_string(),
        ));
    }
    let thinking = thinking_enabled(request, json_reply);
    let mut prompt = OmniPrompt::default();
    prompt.text(BOS);
    let leading_system = messages[0].role == ChatRole::System;
    if thinking || !request.tools.is_empty() || leading_system {
        prompt.text(TURN_START);
        prompt.text("system\n");
        if thinking {
            prompt.text(THINK);
            prompt.text("\n");
        }
        if leading_system {
            prompt.text(messages[0].content.trim());
        }
        for tool in &request.tools {
            let mut declaration = String::new();
            function_declaration(tool, &mut declaration)?;
            prompt.text(TOOL_OPEN);
            prompt.text(declaration.trim());
            prompt.text(TOOL_CLOSE);
        }
        prompt.text(TURN_END);
        prompt.text("\n");
    }
    let messages = &messages[usize::from(leading_system)..];
    let last_user = messages
        .iter()
        .rposition(|message| message.role == ChatRole::User);
    #[derive(PartialEq)]
    enum Last {
        Other,
        ToolCall,
        ToolResponse,
    }
    let mut last = Last::Other;
    let mut previous_role: Option<&ChatRole> = None;
    for (index, message) in messages.iter().enumerate() {
        // A tool result is printed with the assistant turn it answers.
        if message.role == ChatRole::Tool {
            continue;
        }
        last = Last::Other;
        let model = message.role == ChatRole::Assistant;
        let continues = model && previous_role == Some(&ChatRole::Assistant);
        if !continues {
            prompt.text(TURN_START);
            prompt.text(if model {
                "model"
            } else {
                message.role.as_prompt_role()
            });
            prompt.text("\n");
        }
        let turn = if model {
            parse_assistant_text(&message.content)
        } else {
            PastAssistantTurn::default()
        };
        let after_last_user = last_user.is_none_or(|user| index > user);
        let keep_thinking = after_last_user
            || (request.preserve_thinking == Some(true) && !turn.tool_calls.is_empty());
        if !turn.reasoning.is_empty() && keep_thinking {
            prompt.text(CHANNEL_OPEN);
            prompt.text(THOUGHT_CHANNEL);
            prompt.text("\n");
            prompt.text(&turn.reasoning);
            prompt.text("\n");
            prompt.text(CHANNEL_CLOSE);
        }
        let mut responded = false;
        if !turn.tool_calls.is_empty() {
            let mut calls = String::new();
            for call in &turn.tool_calls {
                call.native(&mut calls);
            }
            prompt.text(&calls);
            last = Last::ToolCall;
            // The results that follow, each named after its call in order.
            let results = messages[index + 1..]
                .iter()
                .take_while(|next| next.role == ChatRole::Tool);
            for (result, body) in results.enumerate() {
                let name = turn
                    .tool_calls
                    .get(result)
                    .map_or("unknown", |call| call.name.as_str());
                let mut block = String::new();
                block.push_str(RESPONSE_OPEN);
                block.push_str("response:");
                block.push_str(name);
                block.push_str("{value:");
                quoted(&body.content, &mut block);
                block.push('}');
                block.push_str(RESPONSE_CLOSE);
                prompt.text(&block);
                responded = true;
                last = Last::ToolResponse;
            }
        }
        let has_content = if model {
            prompt.text(&turn.content);
            !turn.content.is_empty()
        } else {
            let before = prompt.rendered().len();
            user_content(
                &mut prompt,
                &message.content,
                with_audio && message.role == ChatRole::User,
            );
            prompt.rendered().len() > before
        };
        let next = messages[index + 1..]
            .iter()
            .find(|next| next.role != ChatRole::Tool);
        let continues_into_next = model
            && next.is_some_and(|next| next.role == ChatRole::Assistant)
            && (turn.tool_calls.is_empty() || responded);
        if last == Last::ToolCall && !responded {
            prompt.text(RESPONSE_OPEN);
        } else if continues_into_next {
        } else if !(responded && !has_content && next.is_none()) {
            prompt.text(TURN_END);
            prompt.text("\n");
        }
        previous_role = Some(&message.role);
    }
    let mut opening = ReplyOpening::Answer;
    if last == Last::Other {
        prompt.text(TURN_START);
        prompt.text("model\n");
        if !thinking {
            prompt.text(CHANNEL_OPEN);
            prompt.text(THOUGHT_CHANNEL);
            prompt.text("\n");
            prompt.text(CHANNEL_CLOSE);
        }
    } else if last == Last::ToolResponse && thinking {
        prompt.text(CHANNEL_OPEN);
        prompt.text(THOUGHT_CHANNEL);
        prompt.text("\n");
        opening = ReplyOpening::Thought;
    }
    match forced_call(request) {
        Some(ForcedCall::Named(name)) => {
            prompt.text(CALL_OPEN);
            prompt.text("call:");
            prompt.text(&name);
            prompt.text("{");
            opening = ReplyOpening::CallArguments;
        }
        Some(ForcedCall::Any) => {
            prompt.text(CALL_OPEN);
            prompt.text("call:");
            opening = ReplyOpening::CallName;
        }
        None => {}
    }
    Ok((prompt, opening))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: ChatRole, content: &str) -> ChatMessage {
        ChatMessage {
            role,
            content: content.to_string(),
        }
    }

    fn render(messages: &[ChatMessage], request: &ChatRequestConfig) -> (String, ReplyOpening) {
        let (prompt, opening) = render_prompt(messages, request, false, true).unwrap();
        (prompt.rendered(), opening)
    }

    #[test]
    fn renderer_matches_the_published_template() {
        let path = super::super::config::tests::fixture_dir().join("template_cases.json");
        let cases: Vec<Value> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert!(cases.len() >= 28);
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let messages: Vec<ChatMessage> =
                serde_json::from_value(case["messages"].clone()).unwrap();
            let request = ChatRequestConfig {
                enable_thinking: Some(case["enable_thinking"].as_bool().unwrap()),
                tools: case["tools"].as_array().unwrap().clone(),
                ..Default::default()
            };
            let (rendered, _) = render(&messages, &request);
            assert_eq!(rendered, case["rendered"].as_str().unwrap(), "case {name}");
        }
    }

    #[test]
    fn floats_print_as_python_prints_them() {
        for (value, text) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (-2.25, "-2.25"),
            (100.0, "100.0"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234567e19, "1.2345678901234567e+19"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (123.456, "123.456"),
            (0.0, "0.0"),
        ] {
            assert_eq!(python_float(value), text);
        }
    }

    #[test]
    fn the_reply_starts_where_the_prompt_leaves_the_turn() {
        use ChatRole::{Assistant, Tool, User};
        let call = "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>";
        let plain = [message(User, "Hi")];
        let looped = [
            message(User, "Hi"),
            message(Assistant, call),
            message(Tool, "ok"),
        ];
        let thinking = ChatRequestConfig {
            enable_thinking: Some(true),
            ..Default::default()
        };
        assert_eq!(render(&plain, &Default::default()).1, ReplyOpening::Answer);
        assert_eq!(render(&plain, &thinking).1, ReplyOpening::Answer);
        assert_eq!(render(&looped, &Default::default()).1, ReplyOpening::Answer);
        let (text, opening) = render(&looped, &thinking);
        assert_eq!(opening, ReplyOpening::Thought);
        assert!(text.ends_with("<tool_response|><|channel>thought\n"));
        // A forced call switches thinking off and opens the call.
        let named = ChatRequestConfig {
            enable_thinking: Some(true),
            response_prefix: "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ".into(),
            ..Default::default()
        };
        let (text, opening) = render(&plain, &named);
        assert_eq!(opening, ReplyOpening::CallArguments);
        assert!(
            text.ends_with(
                "<|turn>model\n<|channel>thought\n<channel|><|tool_call>call:get_weather{"
            ),
            "{text}"
        );
        assert!(!text.contains(THINK));
        let any = ChatRequestConfig {
            response_prefix: "<tool_call>\n{\"name\": \"".into(),
            ..Default::default()
        };
        let (text, opening) = render(&plain, &any);
        assert_eq!(opening, ReplyOpening::CallName);
        assert!(text.ends_with("<channel|><|tool_call>call:"));
    }

    #[test]
    fn clips_take_their_slots_and_must_match_the_request() {
        let tokenizer = Tokenizer::from_hf_json_bytes(
            &serde_json::to_vec(&super::super::synthetic::tokenizer_json()).unwrap(),
        )
        .unwrap();
        let messages = [message(ChatRole::User, "a<|audio|>b<|audio|>")];
        let (prompt, _) = render_prompt(&messages, &Default::default(), false, true).unwrap();
        assert_eq!(prompt.clips(), 2);
        let ids = prompt
            .encode(&tokenizer, &[vec![900, 901], vec![902]])
            .unwrap();
        let slots = ids
            .iter()
            .enumerate()
            .filter(|(_, id)| **id >= 900)
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        assert_eq!(slots.len(), 3);
        assert_eq!(slots[1], slots[0] + 1);
        assert_eq!(ids[slots[1] + 1], u32::from(b'b'));
        assert_eq!(ids[0], super::super::synthetic::BOS);
        assert!(prompt.encode(&tokenizer, &[vec![900]]).is_err());
        // Without audio the placeholder is text.
        let (prompt, _) = render_prompt(&messages, &Default::default(), false, false).unwrap();
        assert_eq!(prompt.clips(), 0);
        assert_eq!(prompt.rendered(), render(&messages, &Default::default()).0);
    }
}
