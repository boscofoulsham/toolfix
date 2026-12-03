from __future__ import annotations

import json

from helpers import calls_of, request, response
from toolfix.repair import repair_response
from toolfix.sse import assemble_stream, completion_to_chunks, encode_events, parse_sse


def repaired_completion():
    text = (
        "Checking two files.\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>'
        '<tool_call>{"name": "read_file", "arguments": {"path": "b"}}</tool_call>'
    )
    resp = response(text)
    resp["usage"] = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    resp["choices"][0]["message"]["reasoning_content"] = "thinking"
    return repair_response(request(), resp).response


def test_chunk_layout():
    chunks = completion_to_chunks(repaired_completion())
    assert all(c["object"] == "chat.completion.chunk" and c["id"] == "chatcmpl-x" for c in chunks)
    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert deltas[0] == {"role": "assistant", "content": ""}
    assert deltas[1] == {"reasoning_content": "thinking"}
    assert deltas[2] == {"content": "Checking two files."}
    first_tc = deltas[3]["tool_calls"][0]
    assert first_tc["index"] == 0 and first_tc["id"].startswith("call_") and first_tc["function"]["arguments"] == ""
    assert first_tc["function"]["name"] == "read_file" and first_tc["type"] == "function"
    assert deltas[4] == {"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "a"}'}}]}
    assert deltas[5]["tool_calls"][0]["index"] == 1
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls" and deltas[-1] == {}
    assert "usage" not in chunks[0]


def test_usage_chunk():
    chunks = completion_to_chunks(repaired_completion(), include_usage=True)
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["total_tokens"] == 3
    assert all(c["usage"] is None for c in chunks[:-1])


def test_round_trip_through_sse():
    original = repaired_completion()
    body = encode_events(completion_to_chunks(original, include_usage=True))
    assert body.endswith(b"data: [DONE]\n\n")
    events = parse_sse(body)
    assert events[-1] == "[DONE]"
    rebuilt = assemble_stream(body)
    assert calls_of(rebuilt) == calls_of(original)
    assert rebuilt["choices"][0]["message"]["content"] == "Checking two files."
    assert rebuilt["choices"][0]["finish_reason"] == "tool_calls"
    assert rebuilt["usage"]["total_tokens"] == 3
    assert [tc["id"] for tc in rebuilt["choices"][0]["message"]["tool_calls"]] == [
        tc["id"] for tc in original["choices"][0]["message"]["tool_calls"]
    ]


def test_function_call_and_refusal_chunks():
    comp = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, "function_call": {"name": "f", "arguments": "{}"}},
                "finish_reason": "function_call",
            },
            {"index": 1, "message": {"role": "assistant", "content": None, "refusal": "no"}, "finish_reason": None},
        ]
    }
    chunks = completion_to_chunks(comp)
    deltas = [(c["choices"][0]["index"], c["choices"][0]["delta"]) for c in chunks]
    assert (0, {"function_call": {"name": "f", "arguments": ""}}) in deltas
    assert (0, {"function_call": {"arguments": "{}"}}) in deltas
    assert (1, {"refusal": "no"}) in deltas
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[0]["id"] == "chatcmpl-toolfix" and chunks[0]["model"] == ""


def test_parse_sse_edge_cases():
    raw = ': comment\r\ndata: {"a": 1}\r\n\r\ndata:{"b":\ndata: 2}\n\nevent: x\ndata: not json\n\ndata: [DONE]\n\n'
    assert parse_sse(raw) == [{"a": 1}, {"b": 2}, "not json", "[DONE]"]


def test_assemble_stream_ignores_junk_and_merges_fragments():
    chunks = [
        {"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {"choices": [{"index": 0, "delta": {"content": "He"}}]},
        {"choices": [{"index": 0, "delta": {"content": "llo"}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [{"index": 0, "id": "c", "function": {"name": "read_", "arguments": '{"pa'}}]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": 'th": "a"}'}}]},
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: oops\n\ndata: [DONE]\n\n"
    comp = assemble_stream(body.encode())
    msg = comp["choices"][0]["message"]
    assert msg["content"] == "Hello"
    assert msg["tool_calls"] == [
        {"id": "c", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}
    ]
    assert comp["id"] == "1" and comp["model"] == "m"
