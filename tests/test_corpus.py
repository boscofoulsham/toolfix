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


# -- case-format corpora: the reviewer's 105 replies plus 30 more -------------
# Grading follows the reviewer's run_corpus.py: "clean"/"explain" replies must
# not be converted and must keep their content (a leading <think> block may go
# when the case says so); "call" replies must give exactly the expected calls
# and the expected remaining content.

import re  # noqa: E402

import corpus_reviewer  # noqa: E402
import corpus_round2  # noqa: E402

CASE_REQUEST = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": corpus_reviewer.TOOLS}
ALL_CASES = [("reviewer", c) for c in corpus_reviewer.CASES] + [("round2", c) for c in corpus_round2.CASES]


def grade(content, kind, expected, opts):
    extra = {k: v for k, v in opts.items() if k == "reasoning_content"}
    resp = {
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, **extra},
                "finish_reason": opts.get("finish", "stop"),
            }
        ],
    }
    out = repair_response(CASE_REQUEST, resp)
    msg = out.response["choices"][0]["message"]
    got = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in msg.get("tool_calls") or []]
    if kind in ("clean", "explain"):
        want = content
        if opts.get("expect_think_strip"):
            want = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.S)
        if got:
            return "FALSE-CONVERSION"
        if (msg.get("content") or "").strip() != want.strip():
            return "CONTENT-DAMAGE"
        return "ok"
    if kind == "call":
        calls, rest = expected
        if not got:
            return "MISSED"
        if got != [(n, a) for n, a in calls]:
            return "ARG-DAMAGE"
        if (msg.get("content") or None) != rest:
            return "PROSE-DAMAGE"
        return "ok"
    return "converted" if got else "not-converted"


@pytest.mark.parametrize(("source", "case"), ALL_CASES, ids=[f"{s}-{c[0]}" for s, c in ALL_CASES])
def test_case_corpora(source, case):
    cid, kind, content, expected, opts = case
    verdict = grade(content, kind, expected, opts)
    if kind == "limit":
        # documented limits (README): "like this:" + call and whole-reply bare
        # JSON are converted; a call followed by prose is not
        assert verdict == {"L01": "converted", "L02": "converted", "L03": "not-converted"}[cid]
    else:
        assert verdict == "ok", (source, cid, verdict)


def test_case_corpora_totals():
    # README "Measured on labelled corpora" quotes these numbers.
    counts = {}
    for source, (_cid, kind, _c, _e, _o) in ALL_CASES:
        counts[(source, kind)] = counts.get((source, kind), 0) + 1
    assert counts == {
        ("reviewer", "clean"): 24,
        ("reviewer", "explain"): 27,
        ("reviewer", "call"): 51,
        ("reviewer", "limit"): 3,
        ("round2", "call"): 22,
        ("round2", "explain"): 5,
        ("round2", "clean"): 3,
    }


def test_lone_close_mode_corpus():
    from corpus import LONE_CLOSE_REASONING
    from toolfix.repair import Options

    for content, expected in LONE_CLOSE_REASONING:
        assert repair_response(REQUEST, respond(content)).status == "unchanged"
        out = repair_response(REQUEST, respond(content), Options(reasoning="lone-close"))
        assert out.response["choices"][0]["message"]["content"] == expected
