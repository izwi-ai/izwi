use super::*;
use crate::api::openai::chat::stream::openai_chat_stream_interruption_payload;
use crate::api::openai::convert::{InboundContent, InboundContentPart};
use crate::api::openai::tool_calls::ToolCallFormat;
use crate::app::chat::ChatStreamEvent;
use crate::error::ErrorScope;
use axum::http::StatusCode;
use serde_json::json;

#[test]
fn closed_chat_stream_emits_explicit_error_without_terminal_event() {
    let payload = openai_chat_stream_interruption_payload(&ErrorScope::current(), false)
        .expect("an interrupted stream should emit an error");
    let json: serde_json::Value = serde_json::from_str(&payload).expect("valid error payload");

    // A server fault: outside a loopback server's scope the client sees
    // the generic message, not the internal one.
    assert!(json
        .pointer("/error/message")
        .and_then(|value| value.as_str())
        .is_some_and(|message| message.starts_with(crate::error::SERVER_FAULT_MESSAGE)));
    assert_eq!(
        json.pointer("/error/type").and_then(|value| value.as_str()),
        Some("server_error")
    );
    assert!(openai_chat_stream_interruption_payload(&ErrorScope::current(), true).is_none());
}

pub(super) fn generation(text: &str) -> ChatGeneration {
    ChatGeneration {
        latency_breakdown: None,
        finish_reason: None,
        text: text.to_string(),
        prompt_tokens: 3,
        tokens_generated: 5,
        generation_time_ms: 0.0,
        cached_prompt_tokens: None,
        logprobs: Vec::new(),
    }
}

/// The `data:` payloads of the SSE stream that `events` render to for
/// the request `body`.
pub(super) async fn sse_payloads(
    body: serde_json::Value,
    format: AnswerFormat,
    events: Vec<ChatStreamEvent>,
) -> Vec<String> {
    let req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let (tx, rx) = tokio::sync::mpsc::channel(events.len().max(1));
    for event in events {
        tx.try_send(event).unwrap();
    }
    drop(tx);
    let response = render_chat_stream(req, "fixture".into(), rx, format, ()).into_response();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

/// The text, assembled tool calls and finish reason a client reads from
/// a chat stream.
fn read_stream(payloads: &[String]) -> (String, Vec<serde_json::Value>, serde_json::Value) {
    let mut content = String::new();
    let mut calls: Vec<serde_json::Value> = Vec::new();
    let mut finish = serde_json::Value::Null;
    for payload in payloads.iter().filter(|payload| *payload != "[DONE]") {
        let chunk: serde_json::Value = serde_json::from_str(payload).unwrap();
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        if let Some(text) = choice["delta"]["content"].as_str() {
            content.push_str(text);
        }
        for delta in choice["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let index = delta["index"].as_u64().unwrap() as usize;
            let arguments = delta["function"]["arguments"].as_str().unwrap_or_default();
            if index == calls.len() {
                calls.push(json!({
                    "id": delta["id"],
                    "type": delta["type"],
                    "name": delta["function"]["name"],
                    "arguments": arguments,
                }));
            } else {
                let call = &mut calls[index]["arguments"];
                *call = json!(format!("{}{arguments}", call.as_str().unwrap()));
            }
        }
        if !choice["finish_reason"].is_null() {
            finish = choice["finish_reason"].clone();
        }
    }
    (content, calls, finish)
}

pub(super) fn deltas(text: &str, size: usize) -> Vec<ChatStreamEvent> {
    let chars: Vec<char> = text.chars().collect();
    std::iter::once(ChatStreamEvent::Started)
        .chain(chars.chunks(size).map(|piece| ChatStreamEvent::Delta {
            text: piece.iter().collect(),
            logprobs: Vec::new(),
        }))
        .chain(std::iter::once(ChatStreamEvent::Completed(Box::new(
            generation(text),
        ))))
        .collect()
}

pub(super) fn tool_format(tool_calls: Option<ToolCallFormat>) -> AnswerFormat {
    AnswerFormat {
        compat_profile: OpenAiCompatibilityProfile::Strict,
        parse_reasoning: false,
        reasoning_opened_in_prompt: false,
        tool_calls: tool_calls.map(|dialect| std::sync::Arc::new(ToolPlan::from(dialect))),
    }
}

/// Unparsed, a stream whose prompt opened `<think>` gets the opener back in
/// its first content delta, so `content` reads `<think>…</think>…`.
#[tokio::test]
async fn unparsed_stream_writes_back_the_opener_the_prompt_held() {
    let text = "r</think>\n\nA";
    let format = AnswerFormat {
        reasoning_opened_in_prompt: true,
        ..tool_format(None)
    };
    let body = json!({"model": "m", "messages": [], "stream": true});
    for size in [1, 3, text.len()] {
        let payloads = sse_payloads(body.clone(), format.clone(), deltas(text, size)).await;
        let (content, _, _) = read_stream(&payloads);
        assert_eq!(content, "<think>r</think>\n\nA", "split {size}");
    }
}

/// EDGE-F5: streamed tool calls arrive as `delta.tool_calls`, with no
/// markup in `delta.content`, however the deltas split the tags.
#[tokio::test]
async fn streamed_tool_calls_never_leak_markup_into_content() {
    let cases = [
        (
            ToolCallFormat::QwenXml,
            "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            ToolCallFormat::LfmPythonic,
            "Let me check.<|tool_call_start|>[get_weather(city='Paris')]<|tool_call_end|>",
        ),
    ];
    let body = json!({"model": "m", "messages": [], "stream": true});
    for (format, text) in cases {
        for size in [1, 2, 3, 5, 8, 13, text.len()] {
            let payloads =
                sse_payloads(body.clone(), tool_format(Some(format)), deltas(text, size)).await;
            let (content, calls, finish) = read_stream(&payloads);
            assert_eq!(content, "Let me check.", "{format:?} split {size}");
            assert_eq!(calls.len(), 1, "{format:?} split {size}");
            assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
            assert_eq!(calls[0]["type"], "function");
            assert_eq!(calls[0]["name"], "get_weather");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(calls[0]["arguments"].as_str().unwrap())
                    .unwrap(),
                json!({"city": "Paris"})
            );
            assert_eq!(finish, "tool_calls");
        }
    }
}

/// EDGE-F18: stream logprobs sit on the choice, usage comes in its own
/// final chunk with no choices (`null` before it), and ids are
/// `chatcmpl-` ids shared by every chunk.
#[tokio::test]
async fn stream_chunks_have_the_openai_wire_shape() {
    let entry = izwi_model_catalog::TokenLogprob {
        token: "Hi".to_string(),
        logprob: -0.5,
        bytes: b"Hi".to_vec(),
        top_logprobs: Vec::new(),
    };
    let events = vec![
        ChatStreamEvent::Started,
        ChatStreamEvent::Delta {
            text: "Hi".into(),
            logprobs: vec![entry],
        },
        ChatStreamEvent::Completed(Box::new(generation("Hi"))),
    ];
    let body = json!({
        "model": "m", "messages": [], "stream": true, "logprobs": true,
        "stream_options": {"include_usage": true}
    });
    let payloads = sse_payloads(body, tool_format(None), events).await;
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<serde_json::Value> = payloads[..payloads.len() - 1]
        .iter()
        .map(|payload| serde_json::from_str(payload).unwrap())
        .collect();
    assert_eq!(chunks.len(), 4, "role, text, finish, usage: {chunks:?}");
    let id = chunks[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"), "{id}");
    assert!(chunks.iter().all(|chunk| chunk["id"] == id));

    let text = &chunks[1]["choices"][0];
    assert_eq!(text["delta"]["content"], "Hi");
    assert!(text["delta"].get("logprobs").is_none());
    assert_eq!(text["logprobs"]["content"][0]["token"], "Hi");

    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "stop");
    for chunk in &chunks[..3] {
        assert!(chunk["usage"].is_null() && chunk.get("usage").is_some());
    }
    assert_eq!(chunks[3]["choices"], json!([]));
    assert_eq!(chunks[3]["usage"]["prompt_tokens"], 3);
    assert_eq!(chunks[3]["usage"]["completion_tokens"], 5);
    assert_eq!(chunks[3]["usage"]["total_tokens"], 8);

    // Without `include_usage` there is no usage field at all.
    let body = json!({"model": "m", "messages": [], "stream": true});
    let payloads = sse_payloads(body, tool_format(None), deltas("Hi", 1)).await;
    assert!(payloads
        .iter()
        .filter(|payload| *payload != "[DONE]")
        .all(|payload| !payload.contains("\"usage\"")));
}

/// Without offered tools the answer is text, markup and all.
#[tokio::test]
async fn tool_markup_is_text_when_no_tools_were_offered() {
    let text = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
    let body = json!({"model": "m", "messages": [], "stream": true});
    let payloads = sse_payloads(body, tool_format(None), deltas(text, 4)).await;
    let (content, calls, finish) = read_stream(&payloads);
    assert_eq!((content.as_str(), calls.len()), (text, 0));
    assert_eq!(finish, "stop");

    let response = render_completion_response(
        ModelVariant::Qwen359BGguf,
        generation(text),
        tool_format(None),
    );
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], text);
    assert!(body["choices"][0]["message"].get("tool_calls").is_none());
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[test]
fn tool_results_must_answer_a_call_of_the_preceding_turn() {
    let message = |role: &str, tool_calls, tool_call_id: Option<&str>| OpenAiInboundMessage {
        role: role.to_string(),
        content: Some(InboundContent::Text("x".to_string())),
        tool_calls,
        tool_call_id: tool_call_id.map(str::to_owned),
        reasoning_content: None,
        additional_tools: None,
    };
    let call = Some(vec![json!({
        "id": "call_a", "type": "function", "function": {"name": "f", "arguments": "{}"}
    })]);
    let conversation = |id| {
        vec![
            message("user", None, None),
            message("assistant", call.clone(), None),
            message("tool", None, Some(id)),
        ]
    };
    to_core_messages_with_media(ModelVariant::Qwen359BGguf, conversation("call_a"), &[])
        .expect("the result answers the call");
    let error =
        to_core_messages_with_media(ModelVariant::Qwen359BGguf, conversation("call_b"), &[])
            .expect_err("an unknown call id is refused");
    assert_eq!(error.status, StatusCode::BAD_REQUEST);
    assert!(error.message.contains("call_b"), "{}", error.message);
}

/// Qwen4's template reads tool results in the order of the calls they
/// answer, and the ids never reach the model: the server sorts them.
#[test]
fn qwen4_tool_results_follow_their_calls() {
    let message =
        |role: &str, content: &str, tool_calls, tool_call_id: Option<&str>| OpenAiInboundMessage {
            role: role.to_string(),
            content: Some(InboundContent::Text(content.to_string())),
            tool_calls,
            tool_call_id: tool_call_id.map(str::to_owned),
            reasoning_content: None,
            additional_tools: None,
        };
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}});
    let messages = vec![
        message("user", "go", None, None),
        message(
            "assistant",
            "",
            Some(vec![call("call_a"), call("call_b")]),
            None,
        ),
        message("tool", "result b", None, Some("call_b")),
        message("tool", "result a", None, Some("call_a")),
    ];
    let results = |variant| {
        let (core, _) = to_core_messages_with_media(variant, messages.clone(), &[]).unwrap();
        core.iter()
            .filter(|message| message.role == ChatRole::Tool)
            .map(|message| message.content.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        results(ModelVariant::Qwen4Moe35BA3BFp8),
        ["result a", "result b"]
    );
    // Other templates keep the order the client sent.
    assert_eq!(
        results(ModelVariant::Qwen36Moe35BA3BFp8),
        ["result b", "result a"]
    );
}

#[test]
fn lfm25_tool_turns_use_the_lfm_wire_format() {
    let text = |role: &str, content: &str| OpenAiInboundMessage {
        role: role.to_string(),
        content: Some(InboundContent::Text(content.to_string())),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
        additional_tools: None,
    };
    let messages = vec![
        text("user", "Weather in Paris?"),
        OpenAiInboundMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(vec![json!({
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
            })]),
            tool_call_id: None,
            reasoning_content: None,
            additional_tools: None,
        },
        text("tool", "{\"temperature_c\": 21}"),
    ];
    let (lfm, _) =
        to_core_messages_with_media(ModelVariant::Lfm2512BInstructGguf, messages.clone(), &[])
            .unwrap();
    assert_eq!(
        lfm[1].content,
        "<|tool_call_start|>[get_weather(city='Paris')]<|tool_call_end|>"
    );
    assert_eq!(lfm[2].role, ChatRole::Tool);
    assert_eq!(lfm[2].content, "{\"temperature_c\": 21}");

    // Qwen3 reads Hermes JSON calls, Qwen3.5 the XML form; both get the
    // result as a tool message their prompt builder wraps.
    let (qwen3, _) =
        to_core_messages_with_media(ModelVariant::Qwen314BGguf, messages.clone(), &[]).unwrap();
    assert!(qwen3[1].content.contains("{\"name\": \"get_weather\""));
    assert_eq!(qwen3[2].role, ChatRole::Tool);
    let (qwen35, _) =
        to_core_messages_with_media(ModelVariant::Qwen359BGguf, messages.clone(), &[]).unwrap();
    assert!(qwen35[1].content.contains("<function=get_weather>"));
    assert_eq!(qwen35[2].role, ChatRole::Tool);
    // A family without a tool template reads the result as a user turn.
    let (gemma, _) = to_core_messages_with_media(ModelVariant::Gemma34BIt, messages, &[]).unwrap();
    assert_eq!(gemma[2].role, ChatRole::User);
    assert!(gemma[2].content.starts_with("<tool_response>"));
}

#[test]
fn to_core_messages_collects_multimodal_parts() {
    let (messages, media_inputs) = to_core_messages_with_media(
        ModelVariant::Qwen314BGguf,
        vec![OpenAiInboundMessage {
            role: "user".to_string(),
            content: Some(InboundContent::Parts(vec![InboundContentPart {
                kind: Some("image_url".to_string()),
                text: None,
                input_text: None,
                image_url: Some(json!({"url":"https://example.com/cat.png"})),
                input_image: None,
                image: None,
                video: None,
                video_url: None,
                input_video: None,
                ..InboundContentPart::default()
            }])),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            additional_tools: None,
        }],
        &[],
    )
    .expect("multimodal parts should normalize");

    assert_eq!(messages.len(), 1);
    assert!(messages[0].content.contains("<|image_pad|>"));
    assert_eq!(media_inputs.len(), 1);
    assert!(
        validate_media_inputs_for_variant(ModelVariant::Qwen314BGguf, &media_inputs)
            .expect_err("non-qwen35 multimodal should fail")
            .contains("currently supported only for Qwen3.5")
    );
}

#[test]
fn validates_rejects_non_zero_frequency_penalty() {
    let req = ChatCompletionRequest {
        model: "Qwen3.5-4B".to_string(),
        messages: vec![OpenAiInboundMessage {
            role: "user".to_string(),
            content: Some(InboundContent::Text("hello".to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            additional_tools: None,
        }],
        max_tokens: None,
        max_completion_tokens: None,
        stream: None,
        stream_options: None,
        n: Some(1),
        temperature: None,
        top_p: None,
        top_k: None,
        repetition_penalty: None,
        frequency_penalty: Some(0.5),
        presence_penalty: None,
        seed: None,
        logprobs: None,
        top_logprobs: None,
        response_format: None,
        stop: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        enable_thinking: None,
        reasoning_effort: None,
        preserve_thinking: None,
        chat_template_kwargs: None,
        reasoning_format: None,
        truncation: None,
        skip_special_tokens: None,
        modalities: None,
        audio: None,
    };

    let err = validate_chat_request_compatibility(&req, OpenAiCompatibilityProfile::Strict)
        .expect_err("should reject");
    assert!(err.message.contains("frequency_penalty"));
}

/// EXE-F9 / EDGE-F4: `stop` is implemented, so strict mode accepts it.
#[test]
fn strict_profile_accepts_stop_sequences() {
    let req = ChatCompletionRequest {
        model: "Qwen3.5-4B".to_string(),
        messages: vec![OpenAiInboundMessage {
            role: "user".to_string(),
            content: Some(InboundContent::Text("hello".to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            additional_tools: None,
        }],
        max_tokens: None,
        max_completion_tokens: None,
        stream: None,
        stream_options: None,
        n: Some(1),
        temperature: None,
        top_p: None,
        top_k: None,
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: None,
        seed: None,
        logprobs: None,
        top_logprobs: None,
        response_format: None,
        stop: Some(json!(["END"])),
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        enable_thinking: None,
        reasoning_effort: None,
        preserve_thinking: None,
        chat_template_kwargs: None,
        reasoning_format: None,
        truncation: None,
        skip_special_tokens: None,
        modalities: None,
        audio: None,
    };

    validate_chat_request_compatibility(&req, OpenAiCompatibilityProfile::Strict)
        .expect("strict mode accepts stop");
}

#[test]
fn stop_accepts_a_string_or_up_to_four_strings() {
    let parse = |value: serde_json::Value| chat_stop_sequences(Some(&value));
    assert_eq!(parse(json!(null)).unwrap(), Vec::<String>::new());
    assert_eq!(chat_stop_sequences(None).unwrap(), Vec::<String>::new());
    assert_eq!(parse(json!("END")).unwrap(), ["END"]);
    assert_eq!(parse(json!([])).unwrap(), Vec::<String>::new());
    assert_eq!(
        parse(json!(["a", "b", "c", "d"])).unwrap(),
        ["a", "b", "c", "d"]
    );
    for invalid in [
        json!(["a", "b", "c", "d", "e"]),
        json!(""),
        json!(["ok", ""]),
        json!([1]),
        json!(7),
        json!({"stop": "x"}),
        json!("x".repeat(MAX_STOP_SEQUENCE_BYTES + 1)),
    ] {
        let error = parse(invalid.clone()).expect_err("invalid stop");
        assert_eq!(error.status, StatusCode::BAD_REQUEST, "{invalid}");
        assert!(error.message.contains("`stop`"), "{}", error.message);
    }
}

#[test]
fn relaxed_profile_allows_stop_and_frequency_penalty_passthrough() {
    let req = ChatCompletionRequest {
        model: "Qwen3.5-4B".to_string(),
        messages: vec![OpenAiInboundMessage {
            role: "user".to_string(),
            content: Some(InboundContent::Text("hello".to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            additional_tools: None,
        }],
        max_tokens: None,
        max_completion_tokens: None,
        stream: None,
        stream_options: None,
        n: Some(1),
        temperature: None,
        top_p: None,
        top_k: None,
        repetition_penalty: None,
        frequency_penalty: Some(1.0),
        presence_penalty: None,
        seed: None,
        logprobs: None,
        top_logprobs: None,
        response_format: None,
        stop: Some(json!(["END"])),
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        enable_thinking: None,
        reasoning_effort: None,
        preserve_thinking: None,
        chat_template_kwargs: None,
        reasoning_format: None,
        truncation: None,
        skip_special_tokens: None,
        modalities: None,
        audio: None,
    };

    validate_chat_request_compatibility(&req, OpenAiCompatibilityProfile::Relaxed)
        .expect("relaxed mode should allow passthrough");
}

fn inbound(message: serde_json::Value) -> OpenAiInboundMessage {
    serde_json::from_value(message).expect("valid inbound message")
}

#[test]
fn lfm3_tool_results_name_deferred_tools_as_the_template_does() {
    let tools = [
        json!({"type": "function", "function": {"name": "search_tools"}}),
        json!({"type": "function", "defer_loading": true,
               "function": {"name": "get_weather", "parameters": {}}}),
    ];
    let call = json!({"id": "call_1", "type": "function",
                      "function": {"name": "search_tools", "arguments": "{}"}});
    let messages = vec![
        inbound(json!({"role": "user", "content": "Weather?"})),
        inbound(json!({"role": "assistant", "content": "", "tool_calls": [call]})),
        inbound(json!({"role": "tool", "tool_call_id": "call_1", "content": "Found 1 tool."})),
        inbound(json!({"role": "tool", "tool_call_id": "call_1",
                       "content": [{"type": "tool_reference", "name": "get_weather"}]})),
    ];
    let (core, _) =
        to_core_messages_with_media(ModelVariant::Lfm317BGguf, messages.clone(), &tools).unwrap();
    // The two results answering one call are one turn.
    assert_eq!(core.len(), 3);
    assert_eq!(core[2].role, ChatRole::Tool);
    assert_eq!(
        core[2].content,
        "<tool_response>\nFound 1 tool.\n<additional_tools>\n\
         {\"name\": \"get_weather\", \"parameters\": {}}\n</additional_tools>\n</tool_response>"
    );

    // A reference the request's tools do not define, and the construct on
    // a model whose template has none, are refused.
    assert!(
        to_core_messages_with_media(ModelVariant::Lfm317BGguf, messages.clone(), &tools[..1])
            .is_err()
    );
    assert!(to_core_messages_with_media(ModelVariant::Qwen359BGguf, messages, &tools).is_err());
}

fn chat_request(
    mut body: serde_json::Value,
) -> Result<(ChatExecutionRequest, AnswerFormat), ApiError> {
    if body.get("model").is_none() {
        body["model"] = json!("Qwen3.5-4B");
    }
    let req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let ctx = RequestContext::new("audio".into(), izwi_hooks::Principal::local_anonymous());
    validate_chat_request_compatibility(&req, OpenAiCompatibilityProfile::Strict)?;
    prepare_execution_request(&req, &ctx, OpenAiCompatibilityProfile::Strict)
}

/// A forced tool call: the prompt opens the call, thinking is off for the
/// turn, and the answer the model continues parses as that call.
#[tokio::test]
async fn a_forced_tool_call_is_opened_in_the_prompt_and_parsed_from_it() {
    let tools = json!([
        {"type": "function", "function": {"name": "get_weather", "strict": false,
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "get_time"}}
    ]);
    let body = |choice: serde_json::Value, parallel: bool| {
        json!({"messages": [{"role": "user", "content": "Harare"}], "tools": tools,
               "tool_choice": choice, "parallel_tool_calls": parallel,
               "reasoning_format": "parsed", "stop": ["END"]})
    };
    let named = json!({"type": "function", "function": {"name": "get_weather"}});
    let (request, format) = chat_request(body(named, true)).unwrap();
    assert_eq!(
        request.chat_config.response_prefix,
        "<tool_call>\n<function=get_weather>\n"
    );
    // A named function is one call: generation ends at its close tag.
    assert_eq!(request.stop, ["END", "</tool_call>"]);
    assert!(!format.reasoning_opened_in_prompt);
    let response = render_completion_response(
        request.variant,
        generation("<parameter=city>\n4521\n</parameter>\n</function>\n</tool_call>"),
        format,
    );
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let call = &parsed["choices"][0]["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "get_weather");
    // The string parameter keeps its digits as text.
    assert_eq!(call["arguments"], "{\"city\":\"4521\"}");
    assert_eq!(parsed["choices"][0]["finish_reason"], "tool_calls");

    // "required" opens a call and leaves the name to the model; one call at
    // most ends generation at the call's close tag.
    let (request, _) = chat_request(body(json!("required"), false)).unwrap();
    assert_eq!(
        request.chat_config.response_prefix,
        "<tool_call>\n<function="
    );
    assert_eq!(request.stop, ["END", "</tool_call>"]);
    // Unforced, the prompt is the model's own.
    let (request, format) = chat_request(body(json!("auto"), true)).unwrap();
    assert!(request.chat_config.response_prefix.is_empty());
    assert!(format.reasoning_opened_in_prompt);
}

fn clip(format: &str) -> serde_json::Value {
    json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": format}})
}

/// A chat model that hears takes any number of clips in a user message,
/// each where the message places it.
#[test]
fn a_hearing_model_takes_audio_clips_in_user_messages() {
    use izwi_model_catalog::{ChatMediaKind, CHAT_AUDIO_PLACEHOLDER};
    let body = json!({"model": "SOV-Omni-1-Mini", "messages": [{"role": "user", "content": [
        clip("wav"),
        {"type": "text", "text": "What is said, and then in this one?"},
        clip("mp3"),
    ]}]});
    let (request, _) = chat_request(body).expect("audio clips");
    assert_eq!(
        request.variant,
        izwi_model_catalog::ModelVariant::SovOmni1Mini
    );
    let media = &request.chat_config.media_inputs;
    assert_eq!(media.len(), 2);
    assert!(media.iter().all(|input| input.kind == ChatMediaKind::Audio));
    assert!(media[0].source.starts_with("data:audio/wav;base64,"));
    assert!(media[1].source.starts_with("data:audio/mpeg;base64,"));
    let text = &request.messages.last().unwrap().content;
    assert_eq!(text.matches(CHAT_AUDIO_PLACEHOLDER).count(), 2);
    assert!(text.starts_with(CHAT_AUDIO_PLACEHOLDER));

    // It does not see: an image is refused by name.
    let body = json!({"model": "SOV-Omni-1-Mini", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    ]}]});
    let error = chat_request(body).expect_err("an image");
    assert!(
        error.message.contains("does not take images"),
        "{}",
        error.message
    );
}

/// A chat model that does not hear refuses clips: LFM3-Audio is not a chat
/// model (it serves voice mode, transcription and speech), audio clips are
/// refused rather than dropped, and spoken replies are refused by name.
#[test]
fn chat_refuses_audio_models_clips_and_spoken_replies() {
    let user =
        |content: serde_json::Value| json!({"messages": [{"role": "user", "content": content}]});
    for model in ["LFM3-Audio-2B-GGUF", "LFM3-Audio-2B-Q8_0-GGUF"] {
        let mut body = user(json!("Hello"));
        body["model"] = json!(model);
        let error = chat_request(body).expect_err(model);
        assert_eq!(error.status, StatusCode::BAD_REQUEST, "{}", error.message);
    }
    let refusals = [
        (user(json!([clip("wav")])), "does not hear audio clips"),
        (
            user(json!([{"type": "text", "text": "What is said?"}, clip("mp3")])),
            "does not hear audio clips",
        ),
        (
            user(json!([{"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}])),
            "does not fetch audio",
        ),
        (
            json!({"messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": [clip("wav")]}
            ]}),
            "Only user messages can carry audio",
        ),
        (
            user(json!([{"type": "input_audio", "input_audio": {}}])),
            "base64 `data`",
        ),
    ];
    for (body, expected) in refusals {
        let error = chat_request(body).expect_err(expected);
        assert!(error.message.contains(expected), "{}", error.message);
    }

    for (param, value) in [
        ("modalities", json!(["text", "audio"])),
        ("audio", json!({"voice": "alloy", "format": "wav"})),
    ] {
        let mut body = user(json!("Hello"));
        body[param] = value;
        let error = chat_request(body).expect_err(param);
        assert_eq!(
            error.detail.and_then(|detail| detail.param),
            Some(param),
            "{}",
            error.message
        );
    }
}
