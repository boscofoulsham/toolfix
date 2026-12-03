from __future__ import annotations

import json
from typing import Any

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_seconds": {"type": "integer"},
                    "verbose": {"type": "boolean"},
                    "ratio": {"type": "number"},
                    "env": {"type": "object"},
                    "args": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {"name": "list-files", "parameters": {"type": "object", "properties": {}}},
    },
]


def request(**extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
    body.update(extra)
    return body


def response(content: Any, finish_reason: str = "stop", **message_extra: Any) -> dict[str, Any]:
    message = {"role": "assistant", "content": content}
    message.update(message_extra)
    return {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }


def calls_of(resp: dict[str, Any], choice: int = 0) -> list[tuple[str, Any]]:
    msg = resp["choices"][choice]["message"]
    return [(tc["function"]["name"], json.loads(tc["function"]["arguments"])) for tc in msg.get("tool_calls") or []]


# -- jobs for toolfix.worker.Offload tests (importable in spawned workers) -----


def pid_job(_: object) -> int:
    import os

    return os.getpid()


def slow_job(seconds: float) -> int:
    import os
    import time

    time.sleep(seconds)
    return os.getpid()


def memory_error_job(_: object) -> None:
    raise MemoryError("simulated")
