//! The model's reply, turned from its own tokens into the text the serving
//! stack reads.
//!
//! The model writes `<|channel>thought\n…<channel|>` to reason, plain text
//! to answer, and `<|tool_call>call:f{k:v,…}<tool_call|>` to call a tool; it
//! ends its turn with `<turn|>`, or with `<|tool_response>` after its calls.
//! The server splits reasoning and tool calls out of plain text by markers,
//! so this writes:
//!
//! * the thought channel as `<think>…</think>`;
//! * the answer as its text;
//! * a tool call as a `<tool_call>` block in the Hermes JSON form,
//!   `{"name": f, "arguments": {…}}`.
//!
//! Text streams as it is decoded. A tool call is held until it closes,
//! because its arguments are rewritten from the model's own notation (bare
//! keys, strings between `<|"|>` tokens) into JSON.
//!
//! Every token advances the state, whether or not it produces text.

use serde_json::{Map, Value};

use super::prompt::{
    special_id, ReplyOpening, CALL_CLOSE, CALL_OPEN, CHANNEL_CLOSE, CHANNEL_OPEN, QUOTE,
    RESPONSE_OPEN, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, TURN_END, TURN_START,
};
use crate::error::Result;
use crate::tokenizer::{IncrementalDecoder, Tokenizer};

/// The special tokens a reply is made of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmniReplyTokens {
    pub turn_start: u32,
    pub turn_end: u32,
    pub channel_open: u32,
    pub channel_close: u32,
    pub call_open: u32,
    pub call_close: u32,
    pub response_open: u32,
    /// The checkpoint's stop tokens (`generation_config.json`).
    pub eos: Vec<u32>,
}

impl OmniReplyTokens {
    pub fn load(tokenizer: &Tokenizer, eos: &[u32]) -> Result<Self> {
        let id = |token: &str| special_id(tokenizer, token);
        Ok(Self {
            turn_start: id(TURN_START)?,
            turn_end: id(TURN_END)?,
            channel_open: id(CHANNEL_OPEN)?,
            channel_close: id(CHANNEL_CLOSE)?,
            call_open: id(CALL_OPEN)?,
            call_close: id(CALL_CLOSE)?,
            response_open: id(RESPONSE_OPEN)?,
            eos: eos.to_vec(),
        })
    }

    /// Whether `token` ends the turn: a stop token, the end of the turn, the
    /// start of a tool result (the model's calls are done), or the start of
    /// another turn (the model must not write a turn that is not its own).
    pub fn ends_turn(&self, token: u32) -> bool {
        token == self.turn_end
            || token == self.response_open
            || token == self.turn_start
            || self.eos.contains(&token)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Section {
    Text,
    /// After `<|channel>`, before the newline that ends the channel's name.
    ChannelName(String),
    Thinking,
    /// The body of a tool call, held until it closes.
    ToolCall(String),
}

/// The part of a forced call the server's own opening leaves to the reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Owed {
    /// The server wrote `<tool_call>\n{"name": "f", "arguments": `.
    Arguments,
    /// The server wrote `<tool_call>\n{"name": "`. Until the call arrives,
    /// nothing else is shown: text there would land inside the call.
    Name,
}

/// Streaming state of one reply.
#[derive(Debug, Clone)]
pub struct OmniReply {
    tokens: OmniReplyTokens,
    section: Section,
    /// Decoder of the open section's text.
    decoder: IncrementalDecoder,
    /// Everything emitted so far.
    text: String,
    finished: bool,
    owed: Option<Owed>,
    /// The `<think>` of a thought channel the prompt opened, not shown yet.
    opener_owed: bool,
}

impl OmniReply {
    /// A reply that starts where the prompt left the model's turn.
    pub fn new(tokens: OmniReplyTokens, opening: ReplyOpening) -> Self {
        let mut reply = Self {
            tokens,
            section: Section::Text,
            decoder: IncrementalDecoder::new(false),
            text: String::new(),
            finished: false,
            owed: None,
            opener_owed: false,
        };
        match opening {
            ReplyOpening::Answer => {}
            ReplyOpening::Thought => {
                reply.section = Section::Thinking;
                reply.opener_owed = true;
            }
            ReplyOpening::CallArguments => {
                // The prompt wrote `call:NAME{`; the name is the server's.
                reply.section = Section::ToolCall("call:_{".to_string());
                reply.owed = Some(Owed::Arguments);
            }
            ReplyOpening::CallName => {
                reply.section = Section::ToolCall("call:".to_string());
                reply.owed = Some(Owed::Name);
            }
        }
        reply
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn finished(&self) -> bool {
        self.finished
    }

    fn emit(&mut self, delta: &str, out: &mut String) {
        self.text.push_str(delta);
        out.push_str(delta);
    }

    /// Closes the open section and leaves the reply in text.
    fn close_section(&mut self, tokenizer: &Tokenizer, out: &mut String) -> Result<()> {
        let tail = tokenizer.finish_incremental_decode(&mut self.decoder)?;
        self.decoder = IncrementalDecoder::new(false);
        let held = self.owed == Some(Owed::Name);
        match std::mem::replace(&mut self.section, Section::Text) {
            Section::Thinking if !held => {
                self.emit(&tail, out);
                self.emit(THINK_CLOSE, out);
            }
            Section::Text if !held => self.emit(&tail, out),
            Section::ToolCall(mut body) => {
                body.push_str(&tail);
                let block = match self.owed.take() {
                    Some(owed) => forced_call_rest(&body, owed),
                    None => tool_call_block(&body),
                };
                self.emit(&block, out);
            }
            Section::Thinking | Section::Text | Section::ChannelName(_) => {}
        }
        Ok(())
    }

    /// Consumes one generated token and returns the text it adds.
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> Result<String> {
        let mut out = String::new();
        if self.finished {
            return Ok(out);
        }
        if std::mem::take(&mut self.opener_owed) {
            self.emit(THINK_OPEN, &mut out);
        }
        let t = self.tokens.clone();
        if t.ends_turn(token) {
            self.close_section(tokenizer, &mut out)?;
            self.finished = true;
        } else if token == t.channel_open {
            self.close_section(tokenizer, &mut out)?;
            self.section = Section::ChannelName(String::new());
        } else if token == t.channel_close {
            self.close_section(tokenizer, &mut out)?;
        } else if token == t.call_open {
            self.close_section(tokenizer, &mut out)?;
            self.section = Section::ToolCall(String::new());
        } else if token == t.call_close {
            if matches!(self.section, Section::ToolCall(_)) {
                self.close_section(tokenizer, &mut out)?;
            }
        } else {
            let delta = tokenizer.decode_incrementally(&mut self.decoder, token)?;
            let held = self.owed == Some(Owed::Name);
            match &mut self.section {
                Section::ChannelName(name) => {
                    name.push_str(&delta);
                    // The name ends at the first newline; what follows is
                    // the channel's text.
                    if let Some((_, rest)) = name.split_once('\n') {
                        let rest = rest.to_string();
                        self.section = Section::Thinking;
                        if !held {
                            self.emit(THINK_OPEN, &mut out);
                            self.emit(&rest, &mut out);
                        }
                    }
                }
                Section::Thinking | Section::Text => {
                    if !held {
                        self.emit(&delta, &mut out);
                    }
                }
                Section::ToolCall(body) => body.push_str(&delta),
            }
        }
        Ok(out)
    }

    /// Ends a reply that stopped without its end token (a token limit).
    pub fn finish(&mut self, tokenizer: &Tokenizer) -> Result<String> {
        let mut out = String::new();
        if !self.finished {
            if std::mem::take(&mut self.opener_owed) {
                self.emit(THINK_OPEN, &mut out);
            }
            self.close_section(tokenizer, &mut out)?;
            self.finished = true;
        }
        Ok(out)
    }
}

/// A parser of the model's argument notation.
struct Notation<'a> {
    rest: &'a str,
}

impl<'a> Notation<'a> {
    fn skip_space(&mut self) {
        self.rest = self.rest.trim_start();
    }

    fn eat(&mut self, token: &str) -> bool {
        self.skip_space();
        match self.rest.strip_prefix(token) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }

    /// A string between two quote tokens, when one starts here.
    fn quoted(&mut self) -> Option<Option<String>> {
        self.skip_space();
        let after = self.rest.strip_prefix(QUOTE)?;
        Some(match after.split_once(QUOTE) {
            Some((text, rest)) => {
                self.rest = rest;
                Some(text.to_string())
            }
            None => None,
        })
    }

    fn key(&mut self) -> Option<String> {
        if let Some(quoted) = self.quoted() {
            return quoted;
        }
        let end = self.rest.find(':')?;
        let key = self.rest[..end].trim().to_string();
        self.rest = &self.rest[end..];
        (!key.is_empty()).then_some(key)
    }

    fn object(&mut self) -> Option<Map<String, Value>> {
        if !self.eat("{") {
            return None;
        }
        let mut map = Map::new();
        if self.eat("}") {
            return Some(map);
        }
        loop {
            let key = self.key()?;
            if !self.eat(":") {
                return None;
            }
            map.insert(key, self.value()?);
            if self.eat("}") {
                return Some(map);
            }
            if !self.eat(",") {
                return None;
            }
        }
    }

    fn value(&mut self) -> Option<Value> {
        if let Some(quoted) = self.quoted() {
            return quoted.map(Value::String);
        }
        self.skip_space();
        if self.rest.starts_with('{') {
            return self.object().map(Value::Object);
        }
        if self.eat("[") {
            let mut items = Vec::new();
            if self.eat("]") {
                return Some(Value::Array(items));
            }
            loop {
                items.push(self.value()?);
                if self.eat("]") {
                    return Some(Value::Array(items));
                }
                if !self.eat(",") {
                    return None;
                }
            }
        }
        // A bare scalar runs to the next separator.
        let end = self.rest.find([',', '}', ']']).unwrap_or(self.rest.len());
        let scalar = self.rest[..end].trim();
        self.rest = &self.rest[end..];
        Some(match scalar {
            "" => return None,
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "null" => Value::Null,
            other => serde_json::from_str::<Value>(other)
                .ok()
                .filter(Value::is_number)
                // A string the model left unquoted.
                .unwrap_or_else(|| Value::String(other.to_string())),
        })
    }
}

/// A native call body (`call:NAME{…}`) as its name and arguments.
pub(crate) fn native_call(native: &str) -> Option<(String, Map<String, Value>)> {
    let body = native.trim();
    let body = body.strip_prefix("call:").unwrap_or(body);
    let open = body.find('{')?;
    let name = body[..open].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut notation = Notation {
        rest: &body[open..],
    };
    let arguments = notation.object()?;
    notation.rest.trim().is_empty().then_some((name, arguments))
}

/// A native call body as a Hermes `<tool_call>` block. A body that is not
/// the expected notation is passed through unchanged inside the block, for
/// the server's parser to report.
pub fn tool_call_block(native: &str) -> String {
    let body = match native_call(native) {
        Some((name, arguments)) => format!(
            "{{\"name\":{},\"arguments\":{}}}",
            Value::String(name),
            Value::Object(arguments)
        ),
        None => native.trim().to_string(),
    };
    format!("{TOOL_CALL_OPEN}\n{body}\n{TOOL_CALL_CLOSE}")
}

/// The rest of a forced call after the opening the server already wrote.
fn forced_call_rest(native: &str, owed: Owed) -> String {
    let rest = match (native_call(native), owed) {
        (Some((_, arguments)), Owed::Arguments) => format!("{}}}", Value::Object(arguments)),
        (Some((name, arguments)), Owed::Name) => {
            // The opening ends inside the name's string.
            let quoted = Value::String(name).to_string();
            format!(
                "{}, \"arguments\": {}}}",
                &quoted[1..],
                Value::Object(arguments)
            )
        }
        (None, _) => native.trim().to_string(),
    };
    format!("{rest}\n{TOOL_CALL_CLOSE}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::architectures::sov_omni::synthetic;

    fn tokenizer() -> Tokenizer {
        Tokenizer::from_hf_json_bytes(&serde_json::to_vec(&synthetic::tokenizer_json()).unwrap())
            .unwrap()
    }

    fn tokens(tokenizer: &Tokenizer) -> OmniReplyTokens {
        OmniReplyTokens::load(
            tokenizer,
            &[
                synthetic::EOS,
                synthetic::TURN_END,
                synthetic::TOOL_RESPONSE,
            ],
        )
        .unwrap()
    }

    /// Feeds `text` (control tokens spelled out) one token at a time and
    /// returns the streamed deltas joined.
    fn run(opening: ReplyOpening, text: &str) -> (String, OmniReply) {
        let tokenizer = tokenizer();
        let mut reply = OmniReply::new(tokens(&tokenizer), opening);
        let mut streamed = String::new();
        for id in tokenizer.encode(text).unwrap() {
            streamed.push_str(&reply.push(&tokenizer, id).unwrap());
        }
        streamed.push_str(&reply.finish(&tokenizer).unwrap());
        assert_eq!(streamed, reply.text());
        (streamed, reply)
    }

    #[test]
    fn an_answer_streams_as_text_and_ends_at_the_turn() {
        let (text, reply) = run(ReplyOpening::Answer, "Hello there.<turn|>ignored");
        assert_eq!(text, "Hello there.");
        assert!(reply.finished());
    }

    #[test]
    fn the_thought_channel_becomes_a_think_block() {
        let (text, _) = run(
            ReplyOpening::Answer,
            "<|channel>thought\nGreet back.\n<channel|>Hello!<turn|>",
        );
        assert_eq!(text, "<think>Greet back.\n</think>Hello!");
        // A channel the prompt opened.
        let (text, _) = run(ReplyOpening::Thought, "It is clear.<channel|>24 C.<turn|>");
        assert_eq!(text, "<think>It is clear.</think>24 C.");
        // A reply cut inside its thoughts still closes the block.
        let (text, _) = run(ReplyOpening::Answer, "<|channel>thought\nHm");
        assert_eq!(text, "<think>Hm</think>");
    }

    #[test]
    fn a_native_call_becomes_a_hermes_block() {
        let (text, reply) = run(
            ReplyOpening::Answer,
            "Checking.<|tool_call>call:get_weather{city:<|\"|>Harare, ZW<|\"|>,days:3,\
             metric:true,tags:[<|\"|>a<|\"|>,2.5],where:{lat:-17.8,note:null}}<tool_call|>\
             <|tool_response>",
        );
        assert!(reply.finished());
        let (before, block) = text.split_once("<tool_call>\n").unwrap();
        assert_eq!(before, "Checking.");
        let json = block.strip_suffix("\n</tool_call>").unwrap();
        let value: Value = serde_json::from_str(json).unwrap();
        assert_eq!(
            value,
            serde_json::json!({"name": "get_weather", "arguments": {
                "city": "Harare, ZW", "days": 3, "metric": true, "tags": ["a", 2.5],
                "where": {"lat": -17.8, "note": null}}})
        );
        // Two calls, then the turn ends at the tool result marker.
        let (text, _) = run(
            ReplyOpening::Answer,
            "<|tool_call>call:a{}<tool_call|><|tool_call>call:b{x:1}<tool_call|><|tool_response>",
        );
        assert_eq!(text.matches("<tool_call>").count(), 2);
        assert!(text.contains("{\"name\":\"b\",\"arguments\":{\"x\":1}}"));
        // A body that is not the notation is passed through for the server.
        let (text, _) = run(ReplyOpening::Answer, "<|tool_call>nonsense<tool_call|>");
        assert_eq!(text, "<tool_call>\nnonsense\n</tool_call>");
    }

    #[test]
    fn a_forced_call_writes_only_what_the_server_has_not() {
        // The server wrote `<tool_call>\n{"name": "f", "arguments": `.
        let (text, _) = run(
            ReplyOpening::CallArguments,
            "city:<|\"|>Harare<|\"|>}<tool_call|><|tool_response>",
        );
        assert_eq!(text, "{\"city\":\"Harare\"}}\n</tool_call>");
        // The server wrote `<tool_call>\n{"name": "`.
        let (text, _) = run(
            ReplyOpening::CallName,
            "get_weather{city:<|\"|>Harare<|\"|>}<tool_call|><|tool_response>",
        );
        assert_eq!(
            text,
            "get_weather\", \"arguments\": {\"city\":\"Harare\"}}\n</tool_call>"
        );
    }

    #[test]
    fn past_calls_round_trip_through_the_prompt_notation() {
        let arguments = serde_json::json!({
            "query": "rain: heavy, {wet}", "Limit": 3, "exact": false,
            "filters": {"after": null, "scores": [0.5, 2]}, "empty": {}, "list": []
        });
        let mut native = String::from("call:search");
        super::super::prompt::format_argument(&arguments, false, &mut native);
        let (name, parsed) = native_call(&native).unwrap();
        assert_eq!(name, "search");
        assert_eq!(Value::Object(parsed), arguments);
    }
}
