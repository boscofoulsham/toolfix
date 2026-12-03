"""Robustness: mutated model outputs never crash the repair and never yield invalid calls."""

from __future__ import annotations

import json
import random

from fake_upstream import SCENARIOS
from helpers import TOOLS, request, response
from toolfix.repair import repair_response

NAMES = {t["function"]["name"] for t in TOOLS}
PIECES = [
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "[TOOL_CALLS]",
    "[ARGS]",
    "{",
    "}",
    "[",
    "]",
    '"',
    "'",
    ",",
    ":",
    "\n",
    "```",
    "`",
    "<think>",
    "</think>",
    "<|message|>",
    "<|call|>",
    "<｜tool▁sep｜>",
    "<|tool_call>",
    '<|"|>',
    "\\",
    "read_file",
    "None",
    "True",
]


def seeds() -> list[str]:
    out = []
    for sc in SCENARIOS.values():
        msg = sc["message"]
        for key in ("content", "reasoning_content"):
            if isinstance(msg.get(key), str) and msg[key]:
                out.append(msg[key])
    return out


def mutate(rng: random.Random, text: str) -> str:
    for _ in range(rng.randint(1, 4)):
        op = rng.random()
        i = rng.randint(0, len(text))
        if op < 0.3 and text:
            j = min(len(text), i + rng.randint(1, 8))
            text = text[:i] + text[j:]
        elif op < 0.7:
            text = text[:i] + rng.choice(PIECES) + text[i:]
        else:
            text = text[:i]
    return text


def test_mutations_never_crash_or_emit_bad_calls():
    rng = random.Random(1234)
    base = seeds()
    statuses: dict[str, int] = {}
    for n in range(4000):
        text = mutate(rng, rng.choice(base))
        finish = "length" if n % 5 == 0 else "stop"
        out = repair_response(request(), response(text, finish_reason=finish))
        statuses[out.status] = statuses.get(out.status, 0) + 1
        if out.status == "repaired":
            msg = out.response["choices"][0]["message"]
            for tc in msg["tool_calls"]:
                assert tc["function"]["name"] in NAMES
                assert isinstance(json.loads(tc["function"]["arguments"]), dict)
            json.dumps(out.response, allow_nan=False)
        else:
            assert "tool_calls" not in out.response["choices"][0]["message"]
    # the corpus exercises every outcome
    assert {"repaired", "unparsed", "unchanged"} <= set(statuses)


def test_pathological_inputs_stay_linear():
    """Repeated broken markers must not make the repair quadratic (bounded time)."""
    import time

    n = 20000
    cases = [
        '<tool_call>{"name": "' * n,
        "[TOOL_CALLS]read_file[ARGS]{" * n,
        "to=functions.read_file <|message|>" * n,
        "<think> " * n,
        "`a`` " * n + '<tool_call>{"name": "read_file", "arguments": {}}</tool_call>',
        "<function=read_file>x " * n,
    ]
    for text in cases:
        started = time.perf_counter()
        repair_response(request(), response(text))
        assert time.perf_counter() - started < 10, text[:40]
