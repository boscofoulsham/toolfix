"""Server-sent events helpers for chat completions.

* :func:`completion_to_chunks` turns a complete ``chat.completion`` into the
  ``chat.completion.chunk`` sequence an OpenAI-compatible client expects.
* :func:`assemble_stream` does the reverse, for upstreams that stream even
  when asked not to.

Chunk layout follows the OpenAI streaming reference
(https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events): a first
delta with the role, content deltas, tool call deltas carrying ``index``,
``id``, ``type`` and ``function.name`` on the first fragment and
``function.arguments`` afterwards, a final chunk with ``finish_reason``, an
optional usage chunk with empty ``choices``, then ``data: [DONE]``.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from .jsontext import dumps, load_json

__all__ = ["assemble_stream", "completion_to_chunks", "encode_events", "parse_sse"]

_REASONING_KEYS = ("reasoning_content", "reasoning")


def completion_to_chunks(completion: dict[str, Any], include_usage: bool = False) -> list[dict[str, Any]]:
    base = {
        "id": completion.get("id") or "chatcmpl-toolfix",
        "object": "chat.completion.chunk",
        "created": completion.get("created") or int(time.time()),
        "model": completion.get("model") or "",
    }
    if completion.get("system_fingerprint") is not None:
        base["system_fingerprint"] = completion["system_fingerprint"]

    def chunk(choices: list[dict[str, Any]]) -> dict[str, Any]:
        c = dict(base, choices=choices)
        if include_usage:
            c["usage"] = None
        return c

    chunks: list[dict[str, Any]] = []
    for pos, choice in enumerate(completion.get("choices") or []):
        if not isinstance(choice, dict):
            continue
        index = choice.get("index", pos)
        message = choice.get("message") or {}

        def delta(d: dict[str, Any], finish: Any = None, index: int = index) -> dict[str, Any]:
            return chunk([{"index": index, "delta": d, "logprobs": None, "finish_reason": finish}])

        chunks.append(delta({"role": message.get("role") or "assistant", "content": ""}))
        for key in _REASONING_KEYS:
            if isinstance(message.get(key), str) and message[key]:
                chunks.append(delta({key: message[key]}))
        content = message.get("content")
        if isinstance(content, str) and content:
            chunks.append(delta({"content": content}))
        if isinstance(message.get("refusal"), str) and message["refusal"]:
            chunks.append(delta({"refusal": message["refusal"]}))
        for i, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            chunks.append(
                delta(
                    {
                        "tool_calls": [
                            {
                                "index": i,
                                "id": tc.get("id"),
                                "type": tc.get("type") or "function",
                                "function": {"name": fn.get("name"), "arguments": ""},
                            }
                        ]
                    }
                )
            )
            args = fn.get("arguments")
            if args:
                chunks.append(delta({"tool_calls": [{"index": i, "function": {"arguments": args}}]}))
        fc = message.get("function_call")
        if isinstance(fc, dict):
            chunks.append(delta({"function_call": {"name": fc.get("name"), "arguments": ""}}))
            if fc.get("arguments"):
                chunks.append(delta({"function_call": {"arguments": fc["arguments"]}}))
        chunks.append(delta({}, finish=choice.get("finish_reason") or "stop"))
    if include_usage:
        usage_chunk = dict(base, choices=[], usage=completion.get("usage"))
        chunks.append(usage_chunk)
    return chunks


def _dump(obj: Any) -> bytes:
    # numbers as they were written, at any depth (see jsontext)
    try:
        return dumps(obj).encode()
    except UnicodeEncodeError:  # lone surrogates: ASCII escapes are still valid JSON
        return dumps(obj, ensure_ascii=True).encode()


def encode_events(chunks: Iterable[dict[str, Any]]) -> bytes:
    parts = [b"data: " + _dump(c) + b"\n\n" for c in chunks]
    parts.append(b"data: [DONE]\n\n")
    return b"".join(parts)


def parse_sse(raw: bytes | str) -> list[Any]:
    """Return the decoded ``data:`` payloads of an SSE body (``[DONE]`` kept as a string)."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    events: list[Any] = []
    data_lines: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n") + [""]:
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                if payload.strip() == "[DONE]":
                    events.append("[DONE]")
                else:
                    try:
                        events.append(load_json(payload))
                    except ValueError:
                        events.append(payload)
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            value = line[5:]
            data_lines.append(value[1:] if value.startswith(" ") else value)
    return events


def assemble_stream(raw: bytes | str) -> dict[str, Any]:
    """Merge streamed ``chat.completion.chunk`` events into one ``chat.completion``."""
    completion: dict[str, Any] = {"object": "chat.completion", "choices": []}
    by_index: dict[int, dict[str, Any]] = {}
    for event in parse_sse(raw):
        if not isinstance(event, dict):
            continue
        for key in ("id", "created", "model", "system_fingerprint"):
            if event.get(key) is not None and key not in completion:
                completion[key] = event[key]
        if event.get("usage"):
            completion["usage"] = event["usage"]
        for ch in event.get("choices") or []:
            idx = ch.get("index", 0)
            slot = by_index.setdefault(
                idx,
                {"index": idx, "message": {"role": "assistant", "content": None}, "finish_reason": None, "_tc": {}},
            )
            msg = slot["message"]
            d = ch.get("delta") or {}
            if d.get("role"):
                msg["role"] = d["role"]
            for key in ("content", *_REASONING_KEYS):
                if isinstance(d.get(key), str):
                    msg[key] = (msg.get(key) or "") + d[key]
            for tc in d.get("tool_calls") or []:
                t = slot["_tc"].setdefault(
                    tc.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    t["id"] = tc["id"]
                if tc.get("type"):
                    t["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    t["function"]["name"] += fn["name"]
                if isinstance(fn.get("arguments"), str):
                    t["function"]["arguments"] += fn["arguments"]
            if ch.get("finish_reason"):
                slot["finish_reason"] = ch["finish_reason"]
    for idx in sorted(by_index):
        slot = by_index[idx]
        tcs = slot.pop("_tc")
        if tcs:
            slot["message"]["tool_calls"] = [tcs[k] for k in sorted(tcs)]
        completion["choices"].append(slot)
    return completion
