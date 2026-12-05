#!/usr/bin/env python3
"""Render the published SOV-Omni-1-Mini chat template for a fixed set of conversations.

Izwi renders SOV-Omni prompts with a hand-written Rust renderer. Its input is
the server's own message form: text, with an assistant turn's reasoning as a
leading `<think>` block, its tool calls as Hermes `<tool_call>` JSON blocks,
and each audio clip as an `<|audio|>` placeholder in the text. This script
turns the same conversations into the messages the published
`chat_template.jinja` takes (reasoning, `tool_calls`, content parts), renders
them with jinja2, and writes input and output to `template_cases.json`. The
Rust test `sov_omni::prompt::tests::renderer_matches_the_published_template`
compares the two byte for byte.

Usage (needs jinja2 only):

    python3 scripts/fixtures/generate_sov_omni_template_goldens.py \
        crates/izwi-core/tests/fixtures/sov_omni
"""

import json
import re
import sys
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

AUDIO = "<|audio|>"


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def to_template_messages(messages):
    """The server's text messages as the template's structured ones."""
    out = []
    call_ids = []
    counter = 0
    for message in messages:
        role, content = message["role"], message["content"]
        if role == "assistant":
            entry = {"role": "assistant"}
            text = content
            match = re.match(r"\s*<think>(.*?)</think>", text, re.S)
            if match:
                entry["reasoning_content"] = match.group(1).strip()
                text = text[match.end():]
            calls = []
            for body in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
                call = json.loads(body)
                counter += 1
                calls.append(
                    {
                        "id": f"call_{counter}",
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call.get("arguments", {})},
                    }
                )
            text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
            entry["content"] = text
            if calls:
                entry["tool_calls"] = calls
                call_ids = [call["id"] for call in calls]
            else:
                call_ids = []
            out.append(entry)
        elif role == "tool":
            entry = {"role": "tool", "content": content}
            if call_ids:
                entry["tool_call_id"] = call_ids.pop(0)
            out.append(entry)
        elif role == "user" and AUDIO in content:
            parts = []
            pieces = content.split(AUDIO)
            for index, piece in enumerate(pieces):
                if piece.strip():
                    parts.append({"type": "text", "text": piece})
                if index + 1 < len(pieces):
                    parts.append({"type": "input_audio"})
            out.append({"role": "user", "content": parts})
        else:
            out.append({"role": role, "content": content})
    return out


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city's name."},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}

SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the notes.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "Limit": {"type": "integer", "description": "How many results."},
                "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}, "description": "Tags."},
                "filters": {
                    "type": "object",
                    "properties": {
                        "after": {"type": "string", "nullable": True},
                        "scores": {"type": "array", "items": {"type": "number"}},
                    },
                    "required": ["after"],
                },
                "people": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                        "required": ["name"],
                    },
                },
                "options": {"type": "object", "description": "Free-form.", "additionalProperties": True},
                "exact": {"type": "boolean"},
            },
            "required": ["query", "Limit"],
        },
    },
}

BARE = {"type": "function", "function": {"name": "ping", "description": "Check the service."}}
NO_PROPERTIES = {
    "type": "function",
    "function": {"name": "now", "description": "The time.", "parameters": {"type": "object", "properties": {}}},
}

CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Harare", "unit": "c"}}\n</tool_call>'
NESTED_CALL = (
    '<tool_call>\n{"name": "search", "arguments": {"query": "rain", "Limit": 3, "exact": true, '
    '"tags": ["a", "b"], "filters": {"after": null, "scores": [0.5, 2, 1.0, 1e-07, 12345678901234567890.0]}, '
    '"options": {}}}\n</tool_call>'
)


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def system(text):
    return {"role": "system", "content": text}


def tool(text):
    return {"role": "tool", "content": text}


CASES = [
    {"name": "one_user_turn", "messages": [user("Hello there")]},
    {"name": "user_turn_is_trimmed", "messages": [user("  Hello there \n")]},
    {"name": "thinking_on", "enable_thinking": True, "messages": [user("Why is the sky blue?")]},
    {"name": "system_and_user", "messages": [system(" Be brief. "), user("Hi")]},
    {"name": "system_thinking_on", "enable_thinking": True, "messages": [system("Be brief."), user("Hi")]},
    {
        "name": "multi_turn",
        "messages": [system("Be brief."), user("Hi"), assistant("Hello!"), user("Name a planet")],
    },
    {
        "name": "past_reasoning_is_dropped",
        "enable_thinking": True,
        "messages": [user("Hi"), assistant("<think>\nGreet back.\n</think>\n\nHello!"), user("Name a planet")],
    },
    {"name": "one_clip", "messages": [user(AUDIO)]},
    {"name": "text_then_clip", "messages": [user("Transcribe this: " + AUDIO)]},
    {"name": "clip_then_text", "messages": [user(AUDIO + "\nWhat language is this?")]},
    {
        "name": "clips_between_text",
        "messages": [user("First " + AUDIO + " then " + AUDIO + AUDIO + " which is louder?")],
    },
    {
        "name": "clips_across_turns",
        "messages": [system("You hear audio."), user(AUDIO), assistant("A dog barking."), user("And this? " + AUDIO)],
    },
    {"name": "tools_no_system", "tools": [WEATHER], "messages": [user("Weather in Harare?")]},
    {"name": "tools_and_system", "tools": [WEATHER, BARE], "messages": [system("Use tools."), user("Weather?")]},
    {
        "name": "tools_thinking_on",
        "enable_thinking": True,
        "tools": [WEATHER],
        "messages": [system("Use tools."), user("Weather?")],
    },
    {"name": "nested_tool_schema", "tools": [SEARCH, NO_PROPERTIES], "messages": [user("Find rain")]},
    {
        "name": "tool_call_awaiting_result",
        "tools": [WEATHER],
        "messages": [user("Weather in Harare?"), assistant(CALL)],
    },
    {
        "name": "tool_call_and_result",
        "tools": [WEATHER],
        "messages": [user("Weather in Harare?"), assistant(CALL), tool('{"temp": 24, "sky": "clear"}')],
    },
    {
        "name": "tool_result_thinking_on",
        "enable_thinking": True,
        "tools": [WEATHER],
        "messages": [
            user("Weather in Harare?"),
            assistant("<think>\nI need the weather.\n</think>\n\n" + CALL),
            tool("24 C and clear"),
        ],
    },
    {
        "name": "tool_loop_finished",
        "tools": [WEATHER],
        "messages": [
            user("Weather in Harare?"),
            assistant(CALL),
            tool("24 C and clear"),
            assistant("It is 24 C and clear."),
            user("Thanks. And Bulawayo?"),
        ],
    },
    {
        "name": "text_before_call",
        "tools": [WEATHER],
        "messages": [user("Weather?"), assistant("Let me check.\n" + CALL), tool("24 C"), user("ok")],
    },
    {
        "name": "two_calls_two_results",
        "tools": [WEATHER, SEARCH],
        "messages": [
            user("Weather and notes?"),
            assistant(CALL + "\n" + NESTED_CALL),
            tool("24 C"),
            tool("no notes"),
        ],
    },
    {
        "name": "two_tool_rounds",
        "tools": [WEATHER],
        "messages": [
            user("Weather in two cities?"),
            assistant(CALL),
            tool("24 C"),
            assistant(CALL.replace("Harare", "Bulawayo")),
            tool("27 C"),
        ],
    },
    {
        "name": "tool_result_then_user",
        "tools": [WEATHER],
        "messages": [user("Weather?"), assistant(CALL), tool("24 C"), user("Never mind.")],
    },
    {
        "name": "call_with_no_arguments",
        "tools": [BARE],
        "messages": [user("Ping"), assistant('<tool_call>\n{"name": "ping", "arguments": {}}\n</tool_call>'), tool("pong")],
    },
    {"name": "assistant_last", "messages": [user("Hi"), assistant("Hello!")]},
    {"name": "two_assistant_messages", "messages": [user("Hi"), assistant("Hello!"), assistant("Again."), user("ok")]},
    {"name": "system_only_later", "messages": [user("Hi"), system("Be brief."), user("Go on")]},
]


def main():
    fixture_dir = Path(sys.argv[1])
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    template = env.from_string((fixture_dir / "chat_template.jinja").read_text())
    cases = []
    for case in CASES:
        rendered = template.render(
            messages=to_template_messages(case["messages"]),
            tools=case.get("tools") or None,
            enable_thinking=case.get("enable_thinking", False),
            add_generation_prompt=True,
            bos_token="<bos>",
        )
        cases.append(
            {
                "name": case["name"],
                "messages": case["messages"],
                "tools": case.get("tools", []),
                "enable_thinking": case.get("enable_thinking", False),
                "rendered": rendered,
            }
        )
    out = fixture_dir / "template_cases.json"
    out.write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} cases to {out}")


if __name__ == "__main__":
    main()
