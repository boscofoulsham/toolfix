"""Labelled corpus: no false conversions, no content damage, recall reported."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from corpus import CALLS, EXPLAINS, KNOWN_LIMITS, ORDINARY, ORDINARY_WITH_REASONING
from toolfix.repair import repair_response

TOOLS = json.loads((Path(__file__).resolve().parent.parent / "examples" / "tools.json").read_text())
REQUEST = {"model": "m", "messages": [{"role": "user", "content": "help"}], "tools": TOOLS}


def respond(content, **extra):
    message = {"role": "assistant", "content": content, **extra}
    return {"object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


def test_corpus_size():
    assert len(ORDINARY) + len(ORDINARY_WITH_REASONING) >= 25
    assert len(EXPLAINS) >= 15
    assert len(CALLS) >= 20


@pytest.mark.parametrize("content", ORDINARY + EXPLAINS)
def test_no_false_conversion_and_no_content_damage(content):
    resp = respond(content)
    out = repair_response(REQUEST, resp)
    assert out.status in {"unchanged", "unparsed"}, out.status
    assert out.response is resp  # the very same object: nothing touched
    assert resp["choices"][0]["message"] == {"role": "assistant", "content": content}


@pytest.mark.parametrize(("content", "expected"), ORDINARY_WITH_REASONING)
def test_leading_reasoning_is_the_only_change(content, expected):
    out = repair_response(REQUEST, respond(content))
    assert out.status == "think-stripped"
    assert out.response["choices"][0]["message"]["content"] == expected


def test_recall_on_genuine_calls():
    hits = []
    for content, expected, extra in CALLS:
        out = repair_response(REQUEST, respond(content, **extra))
        got = [
            (tc["function"]["name"], json.loads(tc["function"]["arguments"]))
            for tc in out.response["choices"][0]["message"].get("tool_calls") or []
        ]
        hits.append(got == expected)
        if got:
            assert got == expected, content  # never a wrong call
    # README "Measured on a labelled corpus" quotes this number.
    assert sum(hits) == len(CALLS) == 25


@pytest.mark.parametrize(("content", "status"), KNOWN_LIMITS)
def test_known_limits_are_as_documented(content, status):
    assert repair_response(REQUEST, respond(content)).status == status


def test_response_format_json_disables_whole_reply_conversion():
    content = KNOWN_LIMITS[0][0]
    out = repair_response(dict(REQUEST, response_format={"type": "json_object"}), respond(content))
    assert out.status == "unchanged"
